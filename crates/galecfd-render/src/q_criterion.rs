//! 3D Q-criterion vortex core extraction & volumetric depth-clipped raymarcher (`shaders/q_criterion.wgsl`).

use bytemuck::{Pod, Zeroable};
use galecfd_lbm::Lbm3dSolver;
use glam::{Mat4, Vec3};

use crate::OrbitCamera;

const SHADER_Q_CRITERION: &str = include_str!("../../../shaders/q_criterion.wgsl");

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum QCriterionColorMode {
    StreamwiseVorticity = 0,
    VelocityMagnitude = 1,
}

#[derive(Clone, Debug)]
pub struct QCriterionSettings {
    pub enabled: bool,
    pub threshold: f32,
    pub opacity: f32,
    pub color_mode: QCriterionColorMode,
}

impl Default for QCriterionSettings {
    fn default() -> Self {
        Self {
            enabled: false,
            threshold: 2.8,
            opacity: 0.78,
            color_mode: QCriterionColorMode::StreamwiseVorticity,
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
struct QUniforms {
    inv_view_proj: [[f32; 4]; 4],
    camera_pos: [f32; 4],
    box_min: [f32; 4],
    box_max: [f32; 4],
    viewport_rect: [f32; 4],
    nx: u32,
    ny: u32,
    nz: u32,
    color_mode: u32,
    u_lb: f32,
    char_length_lb: f32,
    q_threshold: f32,
    opacity: f32,
}

pub struct QCriterionRenderer {
    uniform_buffer: wgpu::Buffer,
    q_sampler: wgpu::Sampler,
    compute_bgl: wgpu::BindGroupLayout,
    render_tex_bgl: wgpu::BindGroupLayout,
    compute_pipeline: wgpu::ComputePipeline,
    render_pipeline: wgpu::RenderPipeline,

    q_texture: Option<wgpu::Texture>,
    q_view: Option<wgpu::TextureView>,
    compute_bg: Option<wgpu::BindGroup>,
    uniform_bg: wgpu::BindGroup,
    render_tex_bg: Option<wgpu::BindGroup>,
    grid_dims: (u32, u32, u32),
}

impl QCriterionRenderer {
    #[must_use]
    pub fn new(device: &wgpu::Device, target_format: wgpu::TextureFormat) -> Self {
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("q-criterion-shader"),
            source: wgpu::ShaderSource::Wgsl(SHADER_Q_CRITERION.into()),
        });

        let uniform_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("q-criterion-uniform"),
            size: std::mem::size_of::<QUniforms>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let q_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("q-volume-sampler"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            address_mode_w: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::FilterMode::Nearest,
            ..Default::default()
        });

        let compute_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("q-compute-bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::COMPUTE,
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
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::StorageTexture {
                        access: wgpu::StorageTextureAccess::WriteOnly,
                        format: wgpu::TextureFormat::Rgba16Float,
                        view_dimension: wgpu::TextureViewDimension::D3,
                    },
                    count: None,
                },
            ],
        });

        let uniform_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("q-uniform-bgl"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            }],
        });

        let render_tex_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("q-render-tex-bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D3,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Depth,
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
            ],
        });

        let compute_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("q-compute-layout"),
            bind_group_layouts: &[&compute_bgl],
            push_constant_ranges: &[],
        });

        let compute_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("q-compute-pipeline"),
            layout: Some(&compute_layout),
            module: &shader,
            entry_point: Some("compute_q"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            cache: None,
        });

        let render_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("q-render-layout"),
            bind_group_layouts: &[&uniform_bgl, &render_tex_bgl],
            push_constant_ranges: &[],
        });

        let render_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("q-render-pipeline"),
            layout: Some(&render_layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_fullscreen"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                buffers: &[],
            },
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                ..Default::default()
            },
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_raymarch"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format: target_format,
                    blend: Some(wgpu::BlendState::ALPHA_BLENDING),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            multiview: None,
            cache: None,
        });

        let uniform_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("q-uniform-bg"),
            layout: &uniform_bgl,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: uniform_buffer.as_entire_binding(),
            }],
        });

        Self {
            uniform_buffer,
            q_sampler,
            compute_bgl,
            render_tex_bgl,
            compute_pipeline,
            render_pipeline,
            q_texture: None,
            q_view: None,
            compute_bg: None,
            uniform_bg,
            render_tex_bg: None,
            grid_dims: (0, 0, 0),
        }
    }

    pub fn bind_solver(
        &mut self,
        device: &wgpu::Device,
        solver: &Lbm3dSolver,
        depth_view: &wgpu::TextureView,
    ) {
        let cfg = solver.config();
        self.bind_buffers(
            device,
            [cfg.nx, cfg.ny, cfg.nz],
            solver.macro_buffer(),
            solver.sdf_buffer(),
            depth_view,
        );
    }

    pub fn bind_buffers(
        &mut self,
        device: &wgpu::Device,
        grid_dims: [u32; 3],
        macro_buf: &wgpu::Buffer,
        sdf_buf: &wgpu::Buffer,
        depth_view: &wgpu::TextureView,
    ) {
        let dims = (
            grid_dims[0].max(1),
            grid_dims[1].max(1),
            grid_dims[2].max(1),
        );
        if dims != self.grid_dims || self.q_texture.is_none() {
            let tex = device.create_texture(&wgpu::TextureDescriptor {
                label: Some("q-criterion-3d-tex"),
                size: wgpu::Extent3d {
                    width: dims.0,
                    height: dims.1,
                    depth_or_array_layers: dims.2,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D3,
                format: wgpu::TextureFormat::Rgba16Float,
                usage: wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
            });
            let view = tex.create_view(&wgpu::TextureViewDescriptor::default());
            self.q_texture = Some(tex);
            self.q_view = Some(view);
            self.grid_dims = dims;
        }

        if let Some(q_view) = &self.q_view {
            self.compute_bg = Some(device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("q-compute-bg"),
                layout: &self.compute_bgl,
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
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: wgpu::BindingResource::TextureView(q_view),
                    },
                ],
            }));
            self.rebuild_depth_bg(device, depth_view);
        }
    }

    pub fn update_depth_view(&mut self, device: &wgpu::Device, depth_view: &wgpu::TextureView) {
        self.rebuild_depth_bg(device, depth_view);
    }

    fn rebuild_depth_bg(&mut self, device: &wgpu::Device, depth_view: &wgpu::TextureView) {
        let Some(q_view) = &self.q_view else {
            return;
        };
        self.render_tex_bg = Some(device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("q-render-tex-bg"),
            layout: &self.render_tex_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(q_view),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::Sampler(&self.q_sampler),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::TextureView(depth_view),
                },
            ],
        }));
    }

    #[allow(clippy::too_many_arguments)]
    pub fn compute_volume(
        &self,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        solver: &Lbm3dSolver,
        camera: &OrbitCamera,
        viewport_rect: [f32; 4],
        settings: &QCriterionSettings,
        clip_box: crate::ClipBox,
    ) {
        let cfg = solver.config();
        self.compute_volume_dims(
            queue,
            encoder,
            [cfg.nx, cfg.ny, cfg.nz],
            solver.reference_velocity_lb(),
            cfg.char_length_lb,
            camera,
            viewport_rect,
            settings,
            clip_box,
        );
    }

    #[allow(clippy::too_many_arguments)]
    pub fn compute_volume_dims(
        &self,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        dims: [u32; 3],
        u_lb: f32,
        char_length_lb: f32,
        camera: &OrbitCamera,
        viewport_rect: [f32; 4],
        settings: &QCriterionSettings,
        clip_box: crate::ClipBox,
    ) {
        if !settings.enabled || viewport_rect[2] <= 0.0 || viewport_rect[3] <= 0.0 {
            return;
        }
        let [nx, ny, nz] = dims;
        if nx < 16 || ny < 8 || nz < 4 {
            return;
        }
        let Some(compute_bg) = &self.compute_bg else {
            return;
        };

        let aspect = (viewport_rect[2] / viewport_rect[3].max(1.0)).max(0.1);
        let view_proj = camera.view_proj(aspect);
        let inv_vp: Mat4 = view_proj.inverse();
        let eye: Vec3 = camera.eye();

        let ny_f = ny as f32;
        let hx = 0.5 * (nx as f32) / ny_f;
        let hy = 0.5;
        let hz = 0.5 * (nz as f32) / ny_f;
        let dx_w = 1.0 / ny_f;
        let mut box_min = [-hx + 2.0 * dx_w, -hy + 2.0 * dx_w, -hz + dx_w, 0.0];
        let mut box_max = [
            hx - (17.0 * dx_w).min(hx * 0.25),
            hy - 2.0 * dx_w,
            hz - dx_w,
            0.0,
        ];
        if clip_box.enabled {
            let (c_min, c_max) = clip_box.world_bounds(nx, ny, nz);
            box_min[0] = box_min[0].max(c_min.x);
            box_min[1] = box_min[1].max(c_min.y);
            box_min[2] = box_min[2].max(c_min.z);
            box_max[0] = box_max[0].min(c_max.x).max(box_min[0] + 1e-4);
            box_max[1] = box_max[1].min(c_max.y).max(box_min[1] + 1e-4);
            box_max[2] = box_max[2].min(c_max.z).max(box_min[2] + 1e-4);
        }

        let uniform = QUniforms {
            inv_view_proj: inv_vp.to_cols_array_2d(),
            camera_pos: [eye.x, eye.y, eye.z, 1.0],
            box_min,
            box_max,
            viewport_rect,
            nx,
            ny,
            nz,
            color_mode: settings.color_mode as u32,
            u_lb,
            char_length_lb: char_length_lb.max(2.0),
            q_threshold: settings.threshold.max(0.05),
            opacity: settings.opacity.clamp(0.0, 1.0),
        };
        queue.write_buffer(&self.uniform_buffer, 0, bytemuck::bytes_of(&uniform));

        let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("q-criterion-compute"),
            timestamp_writes: None,
        });
        cpass.set_pipeline(&self.compute_pipeline);
        cpass.set_bind_group(0, compute_bg, &[]);
        cpass.dispatch_workgroups(nx.div_ceil(32), ny.div_ceil(2), nz.div_ceil(2));
    }

    pub fn render<'a>(&'a self, rpass: &mut wgpu::RenderPass<'a>, settings: &QCriterionSettings) {
        if !settings.enabled {
            return;
        }
        let Some(render_tex_bg) = &self.render_tex_bg else {
            return;
        };
        rpass.set_pipeline(&self.render_pipeline);
        rpass.set_bind_group(0, &self.uniform_bg, &[]);
        rpass.set_bind_group(1, render_tex_bg, &[]);
        rpass.draw(0..3, 0..1);
    }
}
