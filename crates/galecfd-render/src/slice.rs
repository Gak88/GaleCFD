//! Interactive 3D X/Y/Z cutting plane renderer (`shaders/slice_vis.wgsl`).

use bytemuck::{Pod, Zeroable};
use galecfd_gpu::{SimulationWorld, VisualFieldDesc};
use galecfd_lbm::Lbm3dSolver;
use glam::Mat4;
use wgpu::util::DeviceExt;

const SHADER_SLICE: &str = include_str!("../../../shaders/slice_vis.wgsl");

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SliceScalarMode {
    Velocity = 0,
    PressureCp = 1,
    Vorticity = 2,
    PassiveScalar = 3,
    DeclarativeField = 4,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Colormap {
    Turbo = 0,
    Viridis = 1,
    Coolwarm = 2,
    Inferno = 3,
}

#[derive(Clone, Debug)]
pub struct SliceSettings {
    pub x_enabled: bool,
    pub x_frac: f32,
    pub y_enabled: bool,
    pub y_frac: f32,
    pub z_enabled: bool,
    pub z_frac: f32,
    pub scalar_mode: SliceScalarMode,
    pub colormap: Colormap,
    pub opacity: f32,
    /// Value range `[min, max]` for `SliceScalarMode::DeclarativeField`.
    pub declarative_range: [f32; 2],
}

impl Default for SliceSettings {
    fn default() -> Self {
        Self {
            x_enabled: false,
            x_frac: 0.35,
            y_enabled: false,
            y_frac: 0.5,
            z_enabled: true,
            z_frac: 0.5,
            scalar_mode: SliceScalarMode::Velocity,
            colormap: Colormap::Turbo,
            opacity: 0.92,
            declarative_range: [0.0, 1.0],
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
struct SliceUniforms {
    view_proj: [[f32; 4]; 4],
    nx: u32,
    ny: u32,
    nz: u32,
    axis: u32,
    scalar_mode: u32,
    colormap: u32,
    has_scalar: u32,
    _pad1: u32,
    slice_frac: f32,
    u_ref: f32,
    opacity: f32,
    _pad2: f32,
    clip_min_lat: [f32; 4],
    clip_max_lat: [f32; 4],
    field_range: [f32; 4],
}

pub struct SliceRenderer {
    pipeline: wgpu::RenderPipeline,
    uniform_buffers: [wgpu::Buffer; 3],
    bgl: wgpu::BindGroupLayout,
    bind_groups: [Option<wgpu::BindGroup>; 3],
}

impl SliceRenderer {
    #[must_use]
    pub fn new(device: &wgpu::Device, target_format: wgpu::TextureFormat) -> Self {
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("slice_vis.wgsl"),
            source: wgpu::ShaderSource::Wgsl(SHADER_SLICE.into()),
        });

        let dummy = SliceUniforms::zeroed();
        let uniform_buffers = [0, 1, 2].map(|i| {
            device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some(&format!("slice-uniform-{i}")),
                contents: bytemuck::bytes_of(&dummy),
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            })
        });

        let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("slice-bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
            ],
        });

        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("slice-layout"),
            bind_group_layouts: &[&bgl],
            push_constant_ranges: &[],
        });

        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("slice-pipeline"),
            layout: Some(&layout),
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
            pipeline,
            uniform_buffers,
            bgl,
            bind_groups: [None, None, None],
        }
    }

    pub fn bind_solver(&mut self, device: &wgpu::Device, solver: &Lbm3dSolver) {
        self.bind_buffers(
            device,
            solver.macro_buffer(),
            solver.sdf_buffer(),
            solver.scalar_buffer(),
        );
    }

    pub fn bind_buffers(
        &mut self,
        device: &wgpu::Device,
        macro_buf: &wgpu::Buffer,
        sdf_buf: &wgpu::Buffer,
        scalar_buf: &wgpu::Buffer,
    ) {
        for axis in 0..3 {
            self.bind_groups[axis] = Some(device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some(&format!("slice-bg-{axis}")),
                layout: &self.bgl,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: self.uniform_buffers[axis].as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: macro_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: sdf_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: scalar_buf.as_entire_binding(),
                    },
                ],
            }));
        }
    }

    /// Declaratively binds any scalar `f32` field registered in [`SimulationWorld`] by a
    /// [`galecfd_gpu::PhysicsModule`] (e.g. `Temperature`, `SolidTemp`, `IceThickness`, `Scalar`, `AgeOfAir`).
    /// Returns `true` if the buffer existed in `world` and was bound.
    pub fn bind_world_field(
        &mut self,
        device: &wgpu::Device,
        solver: &Lbm3dSolver,
        world: &SimulationWorld,
        desc: &VisualFieldDesc,
    ) -> bool {
        let Some(entry) = world.get(&desc.field_key) else {
            return false;
        };
        for axis in 0..3 {
            self.bind_groups[axis] = Some(device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some(&format!("slice-bg-world-{axis}")),
                layout: &self.bgl,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: self.uniform_buffers[axis].as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: solver.macro_buffer().as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: solver.sdf_buffer().as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: entry.buffer.as_entire_binding(),
                    },
                ],
            }));
        }
        true
    }

    pub fn render<'a>(
        &'a self,
        queue: &wgpu::Queue,
        rpass: &mut wgpu::RenderPass<'a>,
        solver: &Lbm3dSolver,
        view_proj: Mat4,
        settings: &SliceSettings,
        clip_box: crate::ClipBox,
    ) {
        let cfg = solver.config();
        self.render_dims(
            queue,
            rpass,
            [cfg.nx, cfg.ny, cfg.nz],
            solver.reference_velocity_lb(),
            solver.passive_scalar_enabled(),
            view_proj,
            settings,
            clip_box,
        );
    }

    #[allow(clippy::too_many_arguments)]
    pub fn render_dims<'a>(
        &'a self,
        queue: &wgpu::Queue,
        rpass: &mut wgpu::RenderPass<'a>,
        dims: [u32; 3],
        u_ref: f32,
        scalar_enabled: bool,
        view_proj: Mat4,
        settings: &SliceSettings,
        clip_box: crate::ClipBox,
    ) {
        let [nx, ny, nz] = dims;
        let (clip_min_lat, clip_max_lat) = clip_box.lattice_bounds(nx, ny, nz);
        let has_scalar =
            u32::from(scalar_enabled || settings.scalar_mode == SliceScalarMode::DeclarativeField);
        let axes = [
            (0u32, settings.x_enabled, settings.x_frac),
            (1u32, settings.y_enabled, settings.y_frac),
            (2u32, settings.z_enabled, settings.z_frac),
        ];

        rpass.set_pipeline(&self.pipeline);
        for (axis, enabled, frac) in axes {
            if !enabled {
                continue;
            }
            let Some(bg) = &self.bind_groups[axis as usize] else {
                continue;
            };
            let u = SliceUniforms {
                view_proj: view_proj.to_cols_array_2d(),
                nx,
                ny,
                nz,
                axis,
                scalar_mode: settings.scalar_mode as u32,
                colormap: settings.colormap as u32,
                has_scalar,
                _pad1: 0,
                slice_frac: frac,
                u_ref,
                opacity: settings.opacity,
                _pad2: 0.0,
                clip_min_lat,
                clip_max_lat,
                field_range: [
                    settings.declarative_range[0],
                    settings.declarative_range[1],
                    0.0,
                    0.0,
                ],
            };
            queue.write_buffer(
                &self.uniform_buffers[axis as usize],
                0,
                bytemuck::bytes_of(&u),
            );
            rpass.set_bind_group(0, bg, &[]);
            rpass.draw(0..6, 0..1);
        }
    }
}
