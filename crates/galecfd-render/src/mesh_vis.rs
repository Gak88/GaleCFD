//! 3D shaded & surface-Cp STL/OBJ mesh renderer (`shaders/mesh_cp.wgsl`).

use bytemuck::{Pod, Zeroable};
use galecfd_geo::Mesh;
use galecfd_lbm::Lbm3dSolver;
use wgpu::util::DeviceExt;

const SHADER_MESH_CP: &str = include_str!("../../../shaders/mesh_cp.wgsl");

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MeshSurfaceMode {
    Shaded = 0,
    SurfaceCp = 1,
}

#[derive(Clone, Copy, Debug)]
pub struct MeshDrawConfig {
    pub aspect: f32,
    pub mode: MeshSurfaceMode,
    pub clip_z_max: f32,
    pub clip_y_max: f32,
    pub clip_box: crate::ClipBox,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
struct MeshVertex {
    pos: [f32; 3],
    normal: [f32; 3],
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
struct MeshUniforms {
    view_proj: [[f32; 4]; 4],
    eye_pos: [f32; 4],
    nx: u32,
    ny: u32,
    nz: u32,
    surface_mode: u32,
    u_ref: f32,
    clip_z_max: f32,
    clip_y_max: f32,
    _pad2: f32,
    clip_min_lat: [f32; 4],
    clip_max_lat: [f32; 4],
}

pub struct MeshRenderer {
    pipeline: wgpu::RenderPipeline,
    uniform_buffer: wgpu::Buffer,
    bgl: wgpu::BindGroupLayout,
    bind_group: Option<wgpu::BindGroup>,
    vertex_buffer: Option<wgpu::Buffer>,
    index_buffer: Option<wgpu::Buffer>,
    index_count: u32,
}

impl MeshRenderer {
    #[must_use]
    pub fn new(device: &wgpu::Device, target_format: wgpu::TextureFormat) -> Self {
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("mesh_cp.wgsl"),
            source: wgpu::ShaderSource::Wgsl(SHADER_MESH_CP.into()),
        });

        let dummy = MeshUniforms::zeroed();
        let uniform_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("mesh-uniforms"),
            contents: bytemuck::bytes_of(&dummy),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });

        let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("mesh-bgl"),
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
            ],
        });

        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("mesh-layout"),
            bind_group_layouts: &[&bgl],
            push_constant_ranges: &[],
        });

        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("mesh-pipeline"),
            layout: Some(&layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_main"),
                buffers: &[wgpu::VertexBufferLayout {
                    array_stride: std::mem::size_of::<MeshVertex>() as u64,
                    step_mode: wgpu::VertexStepMode::Vertex,
                    attributes: &wgpu::vertex_attr_array![0 => Float32x3, 1 => Float32x3],
                }],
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
                cull_mode: None,
                ..Default::default()
            },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: wgpu::TextureFormat::Depth32Float,
                depth_write_enabled: true,
                depth_compare: wgpu::CompareFunction::Less,
                stencil: wgpu::StencilState::default(),
                bias: wgpu::DepthBiasState::default(),
            }),
            multisample: wgpu::MultisampleState::default(),
            multiview: None,
            cache: None,
        });

        Self {
            pipeline,
            uniform_buffer,
            bgl,
            bind_group: None,
            vertex_buffer: None,
            index_buffer: None,
            index_count: 0,
        }
    }

    pub fn upload_mesh(&mut self, device: &wgpu::Device, mesh: &Mesh) {
        let verts: Vec<MeshVertex> = mesh
            .vertices
            .iter()
            .zip(mesh.normals.iter())
            .map(|(&pos, &normal)| MeshVertex { pos, normal })
            .collect();
        let indices: Vec<u32> = mesh.indices.iter().flatten().copied().collect();
        self.index_count = indices.len() as u32;

        self.vertex_buffer = Some(
            device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("mesh-vertices"),
                contents: bytemuck::cast_slice(&verts),
                usage: wgpu::BufferUsages::VERTEX,
            }),
        );
        self.index_buffer = Some(
            device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("mesh-indices"),
                contents: bytemuck::cast_slice(&indices),
                usage: wgpu::BufferUsages::INDEX,
            }),
        );
    }

    pub fn bind_solver(&mut self, device: &wgpu::Device, solver: &Lbm3dSolver) {
        self.bind_buffers(device, solver.macro_buffer(), solver.sdf_buffer());
    }

    pub fn bind_buffers(
        &mut self,
        device: &wgpu::Device,
        macro_buf: &wgpu::Buffer,
        sdf_buf: &wgpu::Buffer,
    ) {
        self.bind_group = Some(device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("mesh-bg"),
            layout: &self.bgl,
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

    pub fn render<'a>(
        &'a self,
        queue: &wgpu::Queue,
        rpass: &mut wgpu::RenderPass<'a>,
        solver: &Lbm3dSolver,
        camera: &crate::OrbitCamera,
        draw: MeshDrawConfig,
    ) {
        let cfg = solver.config();
        self.render_dims(
            queue,
            rpass,
            [cfg.nx, cfg.ny, cfg.nz],
            solver.reference_velocity_lb(),
            camera,
            draw,
        );
    }

    pub fn render_dims<'a>(
        &'a self,
        queue: &wgpu::Queue,
        rpass: &mut wgpu::RenderPass<'a>,
        dims: [u32; 3],
        u_ref: f32,
        camera: &crate::OrbitCamera,
        draw: MeshDrawConfig,
    ) {
        let (Some(bg), Some(vb), Some(ib)) =
            (&self.bind_group, &self.vertex_buffer, &self.index_buffer)
        else {
            return;
        };
        if self.index_count == 0 {
            return;
        }

        let [nx, ny, nz] = dims;
        let view_proj = camera.view_proj(draw.aspect);
        let eye = camera.eye();
        let (clip_min_lat, clip_max_lat) = draw.clip_box.lattice_bounds(nx, ny, nz);
        let u = MeshUniforms {
            view_proj: view_proj.to_cols_array_2d(),
            eye_pos: [eye.x, eye.y, eye.z, 1.0],
            nx,
            ny,
            nz,
            surface_mode: draw.mode as u32,
            u_ref,
            clip_z_max: draw.clip_z_max,
            clip_y_max: draw.clip_y_max,
            _pad2: 0.0,
            clip_min_lat,
            clip_max_lat,
        };
        queue.write_buffer(&self.uniform_buffer, 0, bytemuck::bytes_of(&u));

        rpass.set_pipeline(&self.pipeline);
        rpass.set_bind_group(0, bg, &[]);
        rpass.set_vertex_buffer(0, vb.slice(..));
        rpass.set_index_buffer(ib.slice(..), wgpu::IndexFormat::Uint32);
        rpass.draw_indexed(0..self.index_count, 0, 0..1);
    }
}
