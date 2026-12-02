//! Unified 3D scene compositor (tunnel wireframe + 3D surface Cp mesh + cutting planes + GPU streamlines).

use crate::{
    MeshDrawConfig, MeshRenderer, MeshSurfaceMode, OrbitCamera, ParticleRenderer, ParticleSettings,
    QCriterionRenderer, QCriterionSettings, SliceRenderer, SliceSettings, WireframeRenderer,
};
use aero_core::Lbm3dSolver;
use aero_geo::Mesh;

#[derive(Clone, Copy)]
pub struct RenderTarget<'a> {
    pub view: &'a wgpu::TextureView,
    pub viewport: Option<[f32; 4]>,
}

/// Interactive axis-aligned 3D clipping box in normalized domain coordinates `[0, 1]^3`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ClipBox {
    pub enabled: bool,
    pub min_frac: [f32; 3],
    pub max_frac: [f32; 3],
}

impl Default for ClipBox {
    fn default() -> Self {
        Self {
            enabled: false,
            min_frac: [0.0, 0.0, 0.0],
            max_frac: [1.0, 1.0, 1.0],
        }
    }
}

impl ClipBox {
    /// Returns `(clip_min_lat_with_enable_w, clip_max_lat)` in `[0..nx-1, 0..ny-1, 0..nz-1]`.
    #[must_use]
    pub fn lattice_bounds(&self, nx: u32, ny: u32, nz: u32) -> ([f32; 4], [f32; 4]) {
        if !self.enabled {
            return ([0.0, 0.0, 0.0, 0.0], [nx as f32, ny as f32, nz as f32, 0.0]);
        }
        let dims = [
            (nx.saturating_sub(1)) as f32,
            (ny.saturating_sub(1)) as f32,
            (nz.saturating_sub(1)) as f32,
        ];
        let mut bmin = [0.0_f32; 4];
        let mut bmax = [0.0_f32; 4];
        for a in 0..3 {
            let lo = self.min_frac[a].clamp(0.0, 1.0);
            let hi = self.max_frac[a].clamp(lo, 1.0);
            bmin[a] = lo * dims[a];
            bmax[a] = hi * dims[a];
        }
        bmin[3] = 1.0;
        (bmin, bmax)
    }

    #[must_use]
    pub fn world_bounds(&self, nx: u32, ny: u32, nz: u32) -> (glam::Vec3, glam::Vec3) {
        let (bmin, bmax) = self.lattice_bounds(nx, ny, nz);
        let inv_ny = 1.0 / (ny.max(1) as f32);
        let half = glam::Vec3::new(0.5 * nx as f32, 0.5 * ny as f32, 0.5 * nz as f32);
        (
            (glam::Vec3::new(bmin[0], bmin[1], bmin[2]) - half) * inv_ny,
            (glam::Vec3::new(bmax[0], bmax[1], bmax[2]) - half) * inv_ny,
        )
    }
}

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

    pub fn rebind_scalar(&mut self, device: &wgpu::Device, solver: &Lbm3dSolver) {
        self.slices.bind_solver(device, solver);
    }

    pub fn advect_particles(
        &mut self,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        solver: &Lbm3dSolver,
        options: &SceneOptions,
        substeps: u32,
    ) {
        self.particles
            .advect(queue, encoder, solver, &options.particles, substeps);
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
        let viewport_rect = match target.viewport {
            Some([x, y, w, h]) => [x, y, w.max(1.0), h.max(1.0)],
            None => [0.0, 0.0, self.depth_width as f32, self.depth_height as f32],
        };
        let aspect = viewport_rect[2] / viewport_rect[3];
        let view_proj = camera.view_proj(aspect);

        if options.q_criterion.enabled {
            self.q_criterion.compute_volume(
                queue,
                encoder,
                solver,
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
                let cfg = solver.config();
                let clip_z_max = if options.cutaway_at_z_slice && options.slices.z_enabled {
                    let z_lat =
                        options.slices.z_frac.clamp(0.0, 1.0) * (cfg.nz.saturating_sub(1)) as f32;
                    (z_lat - 0.5 * cfg.nz as f32) / (cfg.ny.max(1)) as f32
                } else {
                    100.0
                };
                let clip_y_max = if let Some(frac) = options.cutaway_y_frac {
                    let y_lat = frac.clamp(0.0, 1.0) * (cfg.ny.saturating_sub(1)) as f32;
                    (y_lat - 0.5 * cfg.ny as f32) / (cfg.ny.max(1)) as f32
                } else {
                    1.0e6
                };
                self.mesh.render(
                    queue,
                    &mut rpass,
                    solver,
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
            self.slices.render(
                queue,
                &mut rpass,
                solver,
                view_proj,
                &options.slices,
                options.clip_box,
            );
            self.particles.render(
                queue,
                &mut rpass,
                solver,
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
