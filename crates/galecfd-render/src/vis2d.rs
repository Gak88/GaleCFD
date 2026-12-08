//! Fullscreen GPU renderer for the 2D D2Q9 vorticity / velocity field.

use bytemuck::{Pod, Zeroable};
use galecfd_lbm::Lbm2dSolver;
use wgpu::util::DeviceExt;

const SHADER_VIS2D: &str = include_str!("../../../shaders/vis2d.wgsl");

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Vis2dMode {
    Vorticity = 0,
    Velocity = 1,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
struct Vis2dUniforms {
    nx: u32,
    ny: u32,
    mode: u32,
    _pad: u32,
    u_ref: f32,
    vort_scale: f32,
    _pad1: f32,
    _pad2: f32,
}

pub struct Vis2dRenderer {
    pipeline: wgpu::RenderPipeline,
    uniform_buffer: wgpu::Buffer,
    bind_group_layout: wgpu::BindGroupLayout,
    bind_group: Option<wgpu::BindGroup>,
}

impl Vis2dRenderer {
    #[must_use]
    pub fn new(device: &wgpu::Device, target_format: wgpu::TextureFormat) -> Self {
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("vis2d.wgsl"),
            source: wgpu::ShaderSource::Wgsl(SHADER_VIS2D.into()),
        });

        let uniforms = Vis2dUniforms {
            nx: 512,
            ny: 160,
            mode: 0,
            _pad: 0,
            u_ref: 0.1,
            vort_scale: 0.012,
            _pad1: 0.0,
            _pad2: 0.0,
        };
        let uniform_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("vis2d-uniforms"),
            contents: bytemuck::bytes_of(&uniforms),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });

        let bind_group_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("vis2d-bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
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
            ],
        });

        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("vis2d-pipeline-layout"),
            bind_group_layouts: &[&bind_group_layout],
            push_constant_ranges: &[],
        });

        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("vis2d-pipeline"),
            layout: Some(&pipeline_layout),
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
                    blend: None,
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: Default::default(),
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                ..Default::default()
            },
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            multiview: None,
            cache: None,
        });

        Self {
            pipeline,
            uniform_buffer,
            bind_group_layout,
            bind_group: None,
        }
    }

    pub fn bind_solver(&mut self, device: &wgpu::Device, solver: &Lbm2dSolver) {
        self.bind_group = Some(device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("vis2d-bg"),
            layout: &self.bind_group_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: self.uniform_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: solver.macro_buffer().as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: solver.solid_buffer().as_entire_binding(),
                },
            ],
        }));
    }

    pub fn render(
        &mut self,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        target_view: &wgpu::TextureView,
        solver: &Lbm2dSolver,
        mode: Vis2dMode,
        viewport: Option<[f32; 4]>,
    ) {
        debug_assert!(
            self.bind_group.is_some(),
            "Vis2dRenderer::bind_solver must be called before render"
        );

        let cfg = solver.config();
        let uniforms = Vis2dUniforms {
            nx: cfg.nx,
            ny: cfg.ny,
            mode: mode as u32,
            _pad: 0,
            u_ref: cfg.u_lb,
            vort_scale: (cfg.u_lb / (2.0 * cfg.cylinder_radius)) * 1.35,
            _pad1: 0.0,
            _pad2: 0.0,
        };
        queue.write_buffer(&self.uniform_buffer, 0, bytemuck::bytes_of(&uniforms));

        let mut rpass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("vis2d-render"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: target_view,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(wgpu::Color {
                        r: 0.06,
                        g: 0.08,
                        b: 0.11,
                        a: 1.0,
                    }),
                    store: wgpu::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: None,
            timestamp_writes: None,
            occlusion_query_set: None,
        });
        if let Some([x, y, w, h]) = viewport {
            if w > 1.0 && h > 1.0 {
                rpass.set_viewport(x, y, w, h, 0.0, 1.0);
            }
        }
        rpass.set_pipeline(&self.pipeline);
        if let Some(bg) = &self.bind_group {
            rpass.set_bind_group(0, bg, &[]);
        }
        rpass.draw(0..3, 0..1);
    }
}
