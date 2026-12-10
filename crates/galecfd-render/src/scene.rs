//! Unified 3D scene compositor (tunnel wireframe + 3D surface Cp mesh + cutting planes + GPU streamlines).

use crate::{
    MeshDrawConfig, MeshRenderer, MeshSurfaceMode, OrbitCamera, OverlayRenderer, ParticleRenderer,
    ParticleSettings, QCriterionRenderer, QCriterionSettings, SliceRenderer, SliceSettings,
    WireframeRenderer,
};
use galecfd_geo::Mesh;
use galecfd_gpu::OverlayPrimitive;
use galecfd_lbm::{scale_mesh_to_octree_level, Lbm3dSolver, SparseOctreeSolver};

/// Zero-copy view onto any 3D GPU field (`Lbm3dSolver` or composited [`SparseOctreeSolver`])
/// consumed by [`SceneRenderer`] (slices, 200k streamlines, volumetric Q-criterion, surface Cp).
#[derive(Clone, Copy)]
pub struct RenderFieldView<'a> {
    pub dims: [u32; 3],
    pub u_ref: f32,
    pub char_length_lb: f32,
    pub scalar_enabled: bool,
    pub macro_buf: &'a wgpu::Buffer,
    pub sdf_buf: &'a wgpu::Buffer,
    pub scalar_buf: &'a wgpu::Buffer,
}

impl<'a> RenderFieldView<'a> {
    #[must_use]
    pub fn from_lbm(solver: &'a Lbm3dSolver) -> Self {
        let cfg = solver.config();
        Self {
            dims: [cfg.nx, cfg.ny, cfg.nz],
            u_ref: solver.reference_velocity_lb(),
            char_length_lb: cfg.char_length_lb,
            scalar_enabled: solver.passive_scalar_enabled(),
            macro_buf: solver.macro_buffer(),
            sdf_buf: solver.sdf_buffer(),
            scalar_buf: solver.scalar_buffer(),
        }
    }

    #[must_use]
    pub fn from_octree(octree: &'a SparseOctreeSolver) -> Self {
        let base_cfg = octree.level(0).config();
        let vis = octree.vis_dims();
        let scale = (vis[0] as f32 / base_cfg.nx.max(1) as f32).max(1.0);
        Self {
            dims: vis,
            u_ref: base_cfg.u_lb.max(1.0e-5),
            char_length_lb: base_cfg.char_length_lb * scale,
            scalar_enabled: true, // Exposes live Octree Refinement Level heatmap via Scalar slice mode
            macro_buf: octree.vis_macro_buffer(),
            sdf_buf: octree.vis_sdf_buffer(),
            scalar_buf: octree.vis_level_scalar_buffer(),
        }
    }
}

#[derive(Clone, Copy)]
pub struct RenderTarget<'a> {
    pub view: &'a wgpu::TextureView,
    pub viewport: Option<[f32; 4]>,
}

pub use galecfd_project::ClipBox;

#[derive(Clone, Debug)]
pub struct SceneOptions {
    pub show_mesh: bool,
    pub show_wireframe: bool,
    pub cutaway_at_z_slice: bool,
    pub cutaway_y_frac: Option<f32>,
    pub clip_box: ClipBox,
    pub surface_mode: MeshSurfaceMode,
    pub slices: SliceSettings,
    pub particles: ParticleSettings,
    pub q_criterion: QCriterionSettings,
}

impl Default for SceneOptions {
    fn default() -> Self {
        Self {
            show_mesh: true,
            show_wireframe: true,
            cutaway_at_z_slice: false,
            cutaway_y_frac: None,
            clip_box: ClipBox::default(),
            surface_mode: MeshSurfaceMode::SurfaceCp,
            slices: SliceSettings::default(),
            particles: ParticleSettings::default(),
            q_criterion: QCriterionSettings::default(),
        }
    }
}

pub struct SceneRenderer {
    pub wireframe: WireframeRenderer,
    pub overlays: OverlayRenderer,
    pub mesh: MeshRenderer,
    pub slices: SliceRenderer,
    pub particles: ParticleRenderer,
    pub q_criterion: QCriterionRenderer,
    depth_texture: wgpu::Texture,
    depth_view: wgpu::TextureView,
    depth_width: u32,
    depth_height: u32,
}

impl SceneRenderer {
    #[must_use]
    pub fn new(
        device: &wgpu::Device,
        target_format: wgpu::TextureFormat,
        width: u32,
        height: u32,
        particle_count: u32,
    ) -> Self {
        let (depth_texture, depth_view) = Self::create_depth(device, width.max(1), height.max(1));
        Self {
            wireframe: WireframeRenderer::new(device, target_format),
            overlays: OverlayRenderer::new(device, target_format),
            mesh: MeshRenderer::new(device, target_format),
            slices: SliceRenderer::new(device, target_format),
            particles: ParticleRenderer::new(device, target_format, particle_count),
            q_criterion: QCriterionRenderer::new(device, target_format),
            depth_texture,
            depth_view,
            depth_width: width.max(1),
            depth_height: height.max(1),
        }
    }

    fn create_depth(
        device: &wgpu::Device,
        width: u32,
        height: u32,
    ) -> (wgpu::Texture, wgpu::TextureView) {
        let tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("scene-depth"),
            size: wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Depth32Float,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        let view = tex.create_view(&wgpu::TextureViewDescriptor::default());
        (tex, view)
    }

    pub fn ensure_size(&mut self, device: &wgpu::Device, width: u32, height: u32) {
        let w = width.max(1);
        let h = height.max(1);
        if w != self.depth_width || h != self.depth_height {
            let (tex, view) = Self::create_depth(device, w, h);
            self.depth_texture = tex;
            self.depth_view = view;
            self.depth_width = w;
            self.depth_height = h;
            self.q_criterion.update_depth_view(device, &self.depth_view);
        }
    }

    pub fn bind_scene(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        solver: &Lbm3dSolver,
        mesh: &Mesh,
    ) {
        let cfg = solver.config();
        self.wireframe.update_domain(device, cfg.nx, cfg.ny, cfg.nz);
        self.mesh.upload_mesh(device, mesh);
        self.mesh.bind_solver(device, solver);
        self.slices.bind_solver(device, solver);
        self.particles.bind_solver(device, solver, mesh);
        self.particles.reset_particles(queue);
        self.q_criterion
            .bind_solver(device, solver, &self.depth_view);
    }

    pub fn bind_octree_scene(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        octree: &SparseOctreeSolver,
        base_mesh: &Mesh,
    ) {
        let vis = octree.vis_dims();
        let base_nx = octree.level(0).config().nx.max(1);
        let vis_level = if vis[0] >= base_nx * 2 { 1 } else { 0 };
        let vis_mesh = scale_mesh_to_octree_level(base_mesh, vis_level);
        let view = RenderFieldView::from_octree(octree);

        self.wireframe.update_domain(device, vis[0], vis[1], vis[2]);
        self.mesh.upload_mesh(device, &vis_mesh);
        self.mesh.bind_buffers(device, view.macro_buf, view.sdf_buf);
        self.slices
            .bind_buffers(device, view.macro_buf, view.sdf_buf, view.scalar_buf);
        self.particles
            .bind_external_buffers(device, vis, view.macro_buf, view.sdf_buf, &vis_mesh);
        self.particles.reset_particles(queue);
        self.q_criterion
            .bind_buffers(device, vis, view.macro_buf, view.sdf_buf, &self.depth_view);
    }

    pub fn rebind_scalar(&mut self, device: &wgpu::Device, solver: &Lbm3dSolver) {
        self.slices.bind_solver(device, solver);
    }

    /// Uploads declarative overlays collected from all active [`galecfd_gpu::PhysicsModule`]s.
    pub fn set_overlays(
        &mut self,
        device: &wgpu::Device,
        primitives: &[OverlayPrimitive],
        dims: [u32; 3],
    ) {
        self.overlays.upload_overlays(device, primitives, dims);
    }

    pub fn advect_particles(
        &mut self,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        solver: &Lbm3dSolver,
        options: &SceneOptions,
        substeps: u32,
    ) {
        self.advect_particles_view(
            queue,
            encoder,
            RenderFieldView::from_lbm(solver),
            options,
            substeps,
        );
    }

    pub fn advect_particles_view(
        &mut self,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        view: RenderFieldView<'_>,
        options: &SceneOptions,
        substeps: u32,
    ) {
        self.particles.advect_dims(
            queue,
            encoder,
            view.dims,
            view.u_ref,
            &options.particles,
            substeps,
        );
    }

    pub fn render(
        &mut self,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        target: RenderTarget<'_>,
        solver: &Lbm3dSolver,
        camera: &OrbitCamera,
        options: &SceneOptions,
    ) {
        self.render_view(
            queue,
            encoder,
            target,
            RenderFieldView::from_lbm(solver),
            camera,
            options,
        );
    }

    pub fn render_view(
        &mut self,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        target: RenderTarget<'_>,
        view: RenderFieldView<'_>,
        camera: &OrbitCamera,
        options: &SceneOptions,
    ) {
        let viewport_rect = match target.viewport {
            Some([x, y, w, h]) => [x, y, w.max(1.0), h.max(1.0)],
            None => [0.0, 0.0, self.depth_width as f32, self.depth_height as f32],
        };
        let aspect = viewport_rect[2] / viewport_rect[3];
        let view_proj = camera.view_proj(aspect);

        if options.q_criterion.enabled {
            self.q_criterion.compute_volume_dims(
                queue,
                encoder,
                view.dims,
                view.u_ref,
                view.char_length_lb,
                camera,
                viewport_rect,
                &options.q_criterion,
                options.clip_box,
            );
        }

        {
            let mut rpass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("scene-3d-pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: target.view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color {
                            r: 0.055,
                            g: 0.072,
                            b: 0.098,
                            a: 1.0,
                        }),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &self.depth_view,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Clear(1.0),
                        store: wgpu::StoreOp::Store,
                    }),
                    stencil_ops: None,
                }),
                timestamp_writes: None,
                occlusion_query_set: None,
            });

            if let Some([x, y, w, h]) = target.viewport {
                if w > 1.0 && h > 1.0 {
                    rpass.set_viewport(x, y, w, h, 0.0, 1.0);
                }
            }

            if options.show_mesh {
                let [_, ny, nz] = view.dims;
                let clip_z_max = if options.cutaway_at_z_slice && options.slices.z_enabled {
                    let z_lat =
                        options.slices.z_frac.clamp(0.0, 1.0) * (nz.saturating_sub(1)) as f32;
                    (z_lat - 0.5 * nz as f32) / (ny.max(1)) as f32
                } else {
                    100.0
                };
                let clip_y_max = if let Some(frac) = options.cutaway_y_frac {
                    let y_lat = frac.clamp(0.0, 1.0) * (ny.saturating_sub(1)) as f32;
                    (y_lat - 0.5 * ny as f32) / (ny.max(1)) as f32
                } else {
                    1.0e6
                };
                self.mesh.render_dims(
                    queue,
                    &mut rpass,
                    view.dims,
                    view.u_ref,
                    camera,
                    MeshDrawConfig {
                        aspect,
                        mode: options.surface_mode,
                        clip_z_max,
                        clip_y_max,
                        clip_box: options.clip_box,
                    },
                );
            }
            if options.show_wireframe {
                self.wireframe.render(queue, &mut rpass, view_proj);
            }
            self.overlays.render(queue, &mut rpass, view_proj);
            self.slices.render_dims(
                queue,
                &mut rpass,
                view.dims,
                view.u_ref,
                view.scalar_enabled,
                view_proj,
                &options.slices,
                options.clip_box,
            );
            self.particles.render_dims(
                queue,
                &mut rpass,
                view.dims,
                view.u_ref,
                camera,
                aspect,
                &options.particles,
                options.clip_box,
            );
        }

        if options.q_criterion.enabled {
            let mut qpass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("scene-q-criterion-pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: target.view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Load,
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
            });
            if let Some([x, y, w, h]) = target.viewport {
                if w > 1.0 && h > 1.0 {
                    qpass.set_viewport(x, y, w, h, 0.0, 1.0);
                }
            }
            self.q_criterion.render(&mut qpass, &options.q_criterion);
        }
    }

    #[must_use]
    pub fn depth_view(&self) -> &wgpu::TextureView {
        &self.depth_view
    }
}
