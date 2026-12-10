//! 200,000+ GPU RK2 tracer particles / streamline ribbons (`shaders/particles.wgsl`).

use bytemuck::{Pod, Zeroable};
use galecfd_fans::FanShape;
use galecfd_geo::Mesh;
use galecfd_lbm::Lbm3dSolver;
use galecfd_project::SimulationMode;
use glam::Mat4;
use wgpu::util::DeviceExt;

const SHADER_PARTICLES: &str = include_str!("../../../shaders/particles.wgsl");

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EmitterMode {
    FocusBox = 0,
    VerticalRake = 1,
    GridArray = 2,
    FanPorts = 3,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ParticleColorMode {
    Velocity = 0,
    PressureCp = 1,
}

#[derive(Clone, Debug)]
pub struct ParticleSettings {
    pub enabled: bool,
    pub emitter: EmitterMode,
    pub color_mode: ParticleColorMode,
    pub trail_scale: f32,
    pub opacity: f32,
    pub dt_adv: f32,
}

impl Default for ParticleSettings {
    fn default() -> Self {
        Self {
            enabled: true,
            emitter: EmitterMode::FocusBox,
            color_mode: ParticleColorMode::Velocity,
            trail_scale: 2.8,
            opacity: 0.45,
            dt_adv: 1.35,
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
struct ParticleUniforms {
    view_proj: [[f32; 4]; 4],
    eye_pos: [f32; 4],
    box_min: [f32; 4],
    box_max: [f32; 4],
    nx: u32,
    ny: u32,
    nz: u32,
    particle_count: u32,
    emitter_mode: u32,
    color_mode: u32,
    step_seed: u32,
    _pad0: u32,
    u_ref: f32,
    dt_adv: f32,
    trail_scale: f32,
    opacity: f32,
    clip_min_lat: [f32; 4],
    clip_max_lat: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
struct ParticleRaw {
    pos: [f32; 4],
    prev_pos: [f32; 4],
}

pub struct ParticleRenderer {
    particle_count: u32,
    step_seed: u32,
    box_min: [f32; 4],
    box_max: [f32; 4],

    particle_buffer: wgpu::Buffer,
    uniform_buffer: wgpu::Buffer,
    common_bgl: wgpu::BindGroupLayout,
    common_bg: Option<wgpu::BindGroup>,
    rw_bg: wgpu::BindGroup,
    empty_bg: wgpu::BindGroup,
    ro_bg: wgpu::BindGroup,
    render_pipeline: wgpu::RenderPipeline,
    compute_pipeline: wgpu::ComputePipeline,
}

impl ParticleRenderer {
    #[must_use]
    pub fn new(
        device: &wgpu::Device,
        target_format: wgpu::TextureFormat,
        particle_count: u32,
    ) -> Self {
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("particles.wgsl"),
            source: wgpu::ShaderSource::Wgsl(SHADER_PARTICLES.into()),
        });

        let init_particles = vec![
            ParticleRaw {
                pos: [-10.0, -10.0, -10.0, 999.0],
                prev_pos: [-10.0, -10.0, -10.0, 0.0],
            };
            particle_count.max(1) as usize
        ];
        let particle_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("particles-buf"),
            contents: bytemuck::cast_slice(&init_particles),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        });

        let dummy = ParticleUniforms::zeroed();
        let uniform_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("particles-uniforms"),
            contents: bytemuck::bytes_of(&dummy),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });

        let common_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("particles-common-bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::COMPUTE
                        | wgpu::ShaderStages::VERTEX
                        | wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::COMPUTE | wgpu::ShaderStages::VERTEX,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
            ],
        });

        let rw_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("particles-rw-bgl"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: false },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            }],
        });

        let empty_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("particles-empty-bgl"),
            entries: &[],
        });

        let ro_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("particles-ro-bgl"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::VERTEX,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: true },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            }],
        });

        let rw_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("particles-rw-bg"),
            layout: &rw_bgl,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: particle_buffer.as_entire_binding(),
            }],
        });
        let empty_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("particles-empty-bg"),
            layout: &empty_bgl,
            entries: &[],
        });
        let ro_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("particles-ro-bg"),
            layout: &ro_bgl,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: particle_buffer.as_entire_binding(),
            }],
        });

        let compute_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("particles-compute-layout"),
            bind_group_layouts: &[&common_bgl, &rw_bgl],
            push_constant_ranges: &[],
        });
        let render_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("particles-render-layout"),
            bind_group_layouts: &[&common_bgl, &empty_bgl, &ro_bgl],
            push_constant_ranges: &[],
        });

        let compute_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("particles-advect"),
            layout: Some(&compute_layout),
            module: &shader,
            entry_point: Some("advect_main"),
            compilation_options: Default::default(),
            cache: None,
        });

        let render_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("particles-render"),
            layout: Some(&render_layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_main"),
                buffers: &[],
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_main"),
                targets: &[Some(wgpu::ColorTargetState {
                    format: target_format,
                    blend: Some(wgpu::BlendState::ALPHA_BLENDING),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: Default::default(),
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                cull_mode: None,
                ..Default::default()
            },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: wgpu::TextureFormat::Depth32Float,
                depth_write_enabled: false,
                depth_compare: wgpu::CompareFunction::LessEqual,
                stencil: wgpu::StencilState::default(),
                bias: wgpu::DepthBiasState::default(),
            }),
            multisample: wgpu::MultisampleState::default(),
            multiview: None,
            cache: None,
        });

        Self {
            particle_count,
            step_seed: 1,
            box_min: [24.0, 20.0, 20.0, 0.0],
            box_max: [96.0, 108.0, 108.0, 0.0],
            particle_buffer,
            uniform_buffer,
            common_bgl,
            common_bg: None,
            rw_bg,
            empty_bg,
            ro_bg,
            render_pipeline,
            compute_pipeline,
        }
    }

    #[must_use]
    pub fn particle_count(&self) -> u32 {
        self.particle_count
    }

    pub fn bind_solver(&mut self, device: &wgpu::Device, solver: &Lbm3dSolver, mesh: &Mesh) {
        let cfg = solver.config();
        if cfg.simulation_mode == SimulationMode::InternalFlow
            && !cfg.internal_flow.ports.is_empty()
        {
            let nx = cfg.nx.max(4);
            let ny = cfg.ny.max(4);
            let nz = cfg.nz.max(4);
            let dx_m = cfg
                .internal_flow
                .dx_phys_override
                .unwrap_or_else(|| cfg.physical_scales().0)
                .max(1.0e-6);
            let mut bmin = [f32::INFINITY; 3];
            let mut bmax = [f32::NEG_INFINITY; 3];
            for port in &cfg.internal_flow.ports {
                let cx = port.center_norm[0].clamp(0.0, 1.0) * (nx - 1) as f32;
                let cy = port.center_norm[1].clamp(0.0, 1.0) * (ny - 1) as f32;
                let cz = port.center_norm[2].clamp(0.0, 1.0) * (nz - 1) as f32;
                let pair = port.axis.pair_index();
                let dir = port.axis.unit_vec();
                let (ra, rb) = if let Some([a, b]) = port.size_lb_override {
                    (0.5 * a.max(2.0), 0.5 * b.max(2.0))
                } else {
                    match port.fan.shape {
                        FanShape::AxialCircle { diameter_mm, .. } => {
                            let r =
                                ((f64::from(diameter_mm) * 1.0e-3) / dx_m * 0.5).max(1.5) as f32;
                            (r, r)
                        }
                        FanShape::RadialBlower {
                            width_mm,
                            height_mm,
                        } => {
                            let hw = ((f64::from(width_mm) * 1.0e-3) / dx_m * 0.5).max(1.0) as f32;
                            let hh = ((f64::from(height_mm) * 1.0e-3) / dx_m * 0.5).max(1.0) as f32;
                            if pair == 0 {
                                (hh, hw)
                            } else {
                                (hw, hh)
                            }
                        }
                    }
                };
                let (sx, sy, sz) = match pair {
                    0 => (1.5_f32, 0.78 * ra, 0.78 * rb),
                    1 => (0.78 * ra, 1.5_f32, 0.78 * rb),
                    _ => (0.78 * ra, 0.78 * rb, 1.5_f32),
                };
                let c0 = [cx + 1.5 * dir[0], cy + 1.5 * dir[1], cz + 1.5 * dir[2]];
                let c1 = [cx + 4.5 * dir[0], cy + 4.5 * dir[1], cz + 4.5 * dir[2]];
                for k in 0..3 {
                    let s_k = [sx, sy, sz][k];
                    let lo = c0[k].min(c1[k]) - s_k;
                    let hi = c0[k].max(c1[k]) + s_k;
                    bmin[k] = bmin[k].min(lo);
                    bmax[k] = bmax[k].max(hi);
                }
            }
            let x_max_lim = (nx.saturating_sub(2)) as f32;
            let y_max_lim = (ny.saturating_sub(2)) as f32;
            let z_max_lim = (nz.saturating_sub(2)) as f32;
            self.box_min = [
                bmin[0].clamp(1.0, x_max_lim),
                bmin[1].clamp(1.0, y_max_lim),
                bmin[2].clamp(1.0, z_max_lim),
                0.0,
            ];
            self.box_max = [
                bmax[0].clamp(self.box_min[0] + 0.5, x_max_lim),
                bmax[1].clamp(self.box_min[1] + 0.5, y_max_lim),
                bmax[2].clamp(self.box_min[2] + 0.5, z_max_lim),
                0.0,
            ];
        } else {
            let pad_y = (cfg.ny as f32) * 0.14;
            let pad_z = (cfg.nz as f32) * 0.14;
            self.box_min = [
                mesh.bounds_min[0]
                    .max(18.0)
                    .min((cfg.nx.saturating_sub(4)) as f32),
                (mesh.bounds_min[1] - pad_y).max(2.0),
                (mesh.bounds_min[2] - pad_z).max(1.0),
                0.0,
            ];
            self.box_max = [
                mesh.bounds_max[0].max(self.box_min[0] + 1.0),
                (mesh.bounds_max[1] + pad_y)
                    .min((cfg.ny.saturating_sub(3)) as f32)
                    .max(self.box_min[1] + 1.0),
                (mesh.bounds_max[2] + pad_z)
                    .min((cfg.nz.saturating_sub(2)) as f32)
                    .max(self.box_min[2] + 1.0),
                0.0,
            ];
        }

        self.bind_common_buffers(device, solver.macro_buffer(), solver.sdf_buffer());
    }

    pub fn bind_external_buffers(
        &mut self,
        device: &wgpu::Device,
        dims: [u32; 3],
        macro_buf: &wgpu::Buffer,
        sdf_buf: &wgpu::Buffer,
        mesh: &Mesh,
    ) {
        let [nx, ny, nz] = dims;
        let pad_y = (ny as f32) * 0.14;
        let pad_z = (nz as f32) * 0.14;
        self.box_min = [
            mesh.bounds_min[0]
                .max(18.0)
                .min((nx.saturating_sub(4)) as f32),
            (mesh.bounds_min[1] - pad_y).max(2.0),
            (mesh.bounds_min[2] - pad_z).max(1.0),
            0.0,
        ];
        self.box_max = [
            mesh.bounds_max[0].max(self.box_min[0] + 1.0),
            (mesh.bounds_max[1] + pad_y)
                .min((ny.saturating_sub(3)) as f32)
                .max(self.box_min[1] + 1.0),
            (mesh.bounds_max[2] + pad_z)
                .min((nz.saturating_sub(2)) as f32)
                .max(self.box_min[2] + 1.0),
            0.0,
        ];
        self.bind_common_buffers(device, macro_buf, sdf_buf);
    }

    fn bind_common_buffers(
        &mut self,
        device: &wgpu::Device,
        macro_buf: &wgpu::Buffer,
        sdf_buf: &wgpu::Buffer,
    ) {
        self.common_bg = Some(device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("particles-common-bg"),
            layout: &self.common_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: self.uniform_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: macro_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: sdf_buf.as_entire_binding(),
                },
            ],
        }));
    }

    pub fn reset_particles(&self, queue: &wgpu::Queue) {
        let init_particles = vec![
            ParticleRaw {
                pos: [-10.0, -10.0, -10.0, 999.0],
                prev_pos: [-10.0, -10.0, -10.0, 0.0],
            };
            self.particle_count.max(1) as usize
        ];
        queue.write_buffer(
            &self.particle_buffer,
            0,
            bytemuck::cast_slice(&init_particles),
        );
    }

    #[allow(clippy::too_many_arguments)]
    fn write_uniforms_dims(
        &mut self,
        queue: &wgpu::Queue,
        dims: [u32; 3],
        u_ref: f32,
        view_proj: Mat4,
        eye: [f32; 3],
        settings: &ParticleSettings,
        clip_box: crate::ClipBox,
    ) {
        let [nx, ny, nz] = dims;
        let (clip_min_lat, clip_max_lat) = clip_box.lattice_bounds(nx, ny, nz);
        self.step_seed = self.step_seed.wrapping_add(1);
        let u = ParticleUniforms {
            view_proj: view_proj.to_cols_array_2d(),
            eye_pos: [eye[0], eye[1], eye[2], 1.0],
            box_min: self.box_min,
            box_max: self.box_max,
            nx,
            ny,
            nz,
            particle_count: self.particle_count,
            emitter_mode: settings.emitter as u32,
            color_mode: settings.color_mode as u32,
            step_seed: self.step_seed,
            _pad0: 0,
            u_ref,
            dt_adv: settings.dt_adv,
            trail_scale: settings.trail_scale,
            opacity: settings.opacity,
            clip_min_lat,
            clip_max_lat,
        };
        queue.write_buffer(&self.uniform_buffer, 0, bytemuck::bytes_of(&u));
    }

    pub fn advect(
        &mut self,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        solver: &Lbm3dSolver,
        settings: &ParticleSettings,
        substeps: u32,
    ) {
        let cfg = solver.config();
        self.advect_dims(
            queue,
            encoder,
            [cfg.nx, cfg.ny, cfg.nz],
            solver.reference_velocity_lb(),
            settings,
            substeps,
        );
    }

    pub fn advect_dims(
        &mut self,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        dims: [u32; 3],
        u_ref: f32,
        settings: &ParticleSettings,
        substeps: u32,
    ) {
        if !settings.enabled
            || substeps == 0
            || self.particle_count == 0
            || self.common_bg.is_none()
        {
            return;
        }
        self.write_uniforms_dims(
            queue,
            dims,
            u_ref,
            Mat4::IDENTITY,
            [0.0; 3],
            settings,
            crate::ClipBox::default(),
        );
        let Some(common_bg) = &self.common_bg else {
            return;
        };
        let wg = self.particle_count.div_ceil(128);
        let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("particles-advect-pass"),
            timestamp_writes: None,
        });
        cpass.set_pipeline(&self.compute_pipeline);
        cpass.set_bind_group(0, common_bg, &[]);
        cpass.set_bind_group(1, &self.rw_bg, &[]);
        for _ in 0..substeps {
            cpass.dispatch_workgroups(wg, 1, 1);
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn render<'a>(
        &'a mut self,
        queue: &wgpu::Queue,
        rpass: &mut wgpu::RenderPass<'a>,
        solver: &Lbm3dSolver,
        camera: &crate::OrbitCamera,
        aspect: f32,
        settings: &ParticleSettings,
        clip_box: crate::ClipBox,
    ) {
        let cfg = solver.config();
        self.render_dims(
            queue,
            rpass,
            [cfg.nx, cfg.ny, cfg.nz],
            solver.reference_velocity_lb(),
            camera,
            aspect,
            settings,
            clip_box,
        );
    }

    #[allow(clippy::too_many_arguments)]
    pub fn render_dims<'a>(
        &'a mut self,
        queue: &wgpu::Queue,
        rpass: &mut wgpu::RenderPass<'a>,
        dims: [u32; 3],
        u_ref: f32,
        camera: &crate::OrbitCamera,
        aspect: f32,
        settings: &ParticleSettings,
        clip_box: crate::ClipBox,
    ) {
        if !settings.enabled || self.particle_count == 0 || self.common_bg.is_none() {
            return;
        }
        let view_proj = camera.view_proj(aspect);
        let eye = camera.eye().to_array();
        self.write_uniforms_dims(queue, dims, u_ref, view_proj, eye, settings, clip_box);
        let Some(common_bg) = &self.common_bg else {
            return;
        };
        rpass.set_pipeline(&self.render_pipeline);
        rpass.set_bind_group(0, common_bg, &[]);
        rpass.set_bind_group(1, &self.empty_bg, &[]);
        rpass.set_bind_group(2, &self.ro_bg, &[]);
        rpass.draw(0..self.particle_count * 6, 0..1);
    }
}
