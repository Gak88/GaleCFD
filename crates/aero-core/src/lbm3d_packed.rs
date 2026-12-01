//! Packed-u32 `f16` ping-pong fallback backend when adapter lacks native `SHADER_F16`.

use crate::gpu::{GpuContext, GpuError};
use crate::lbm3d::Lbm3dConfig;
use bytemuck::{Pod, Zeroable};
use wgpu::util::DeviceExt;

const SHADER_D3Q19_F16_PACKED: &str = include_str!("../../../shaders/lbm_d3q19_f16.wgsl");
const SHADER_BOUNDARY_F16_PACKED: &str = include_str!("../../../shaders/boundary_d3q19_f16.wgsl");

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
struct PackedUniforms {
    nx: u32,
    ny: u32,
    nz: u32,
    step: u32,
    ramp_start_step: u32,
    ramp_steps: u32,
    z_periodic: u32,
    use_bouzidi: u32,
    use_trt: u32,
    collect_forces: u32,
    _pad1: u32,
    _pad2: u32,
    u_lb: f32,
    u_prev_lb: f32,
    tau_0: f32,
    smagorinsky_cs: f32,
}

pub(crate) struct PackedF16Backend {
    pub(crate) f_buffers: [wgpu::Buffer; 2],
    uniform_buffer: wgpu::Buffer,
    step_pipeline: wgpu::ComputePipeline,
    outlet_pipeline: wgpu::ComputePipeline,
    bind_groups: [wgpu::BindGroup; 2],
    pub(crate) ping_pong: bool,
    pub(crate) vram_bytes: u64,
}

impl PackedF16Backend {
    pub(crate) fn new(
        gpu: &GpuContext,
        config: &Lbm3dConfig,
        f_init_packed: &[u32],
        sdf_buffer: &wgpu::Buffer,
        macro_buffer: &wgpu::Buffer,
        partial_reduce_buffer: &wgpu::Buffer,
    ) -> Result<Self, GpuError> {
        let f_bytes = std::mem::size_of_val(f_init_packed) as u64;
        gpu.ensure_storage_binding_fits(f_bytes)?;

        let f_a = gpu
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("d3q19-packed-f-a"),
                contents: bytemuck::cast_slice(f_init_packed),
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            });
        let f_b = gpu
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("d3q19-packed-f-b"),
                contents: bytemuck::cast_slice(f_init_packed),
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            });

        let uniforms = Self::build_uniforms(config, 0, 0, 200, config.u_lb, false);
        let uniform_buffer = gpu
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("d3q19-packed-uniforms"),
                contents: bytemuck::bytes_of(&uniforms),
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            });

        let step_shader = gpu
            .device
            .create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("lbm_d3q19_f16.wgsl"),
                source: wgpu::ShaderSource::Wgsl(SHADER_D3Q19_F16_PACKED.into()),
            });
        let outlet_shader = gpu
            .device
            .create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("boundary_d3q19_f16.wgsl"),
                source: wgpu::ShaderSource::Wgsl(SHADER_BOUNDARY_F16_PACKED.into()),
            });

        let storage_ro = wgpu::BufferBindingType::Storage { read_only: true };
        let storage_rw = wgpu::BufferBindingType::Storage { read_only: false };
        let bgl = gpu
            .device
            .create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("d3q19-packed-bgl"),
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
                            ty: storage_ro,
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 2,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::Buffer {
                            ty: storage_rw,
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 3,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::Buffer {
                            ty: storage_ro,
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 4,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::Buffer {
                            ty: storage_rw,
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 5,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::Buffer {
                            ty: storage_rw,
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                ],
            });

        let layout = gpu
            .device
            .create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("d3q19-packed-layout"),
                bind_group_layouts: &[&bgl],
                push_constant_ranges: &[],
            });
        let step_pipeline = gpu
            .device
            .create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("d3q19-packed-step"),
                layout: Some(&layout),
                module: &step_shader,
                entry_point: Some("main"),
                compilation_options: Default::default(),
                cache: None,
            });
        let outlet_pipeline =
            gpu.device
                .create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                    label: Some("d3q19-packed-outlet"),
                    layout: Some(&layout),
                    module: &outlet_shader,
                    entry_point: Some("outlet_main"),
                    compilation_options: Default::default(),
                    cache: None,
                });

        let make_bg = |label, src: &wgpu::Buffer, dst: &wgpu::Buffer| {
            gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some(label),
                layout: &bgl,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: uniform_buffer.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: src.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: dst.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: sdf_buffer.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: macro_buffer.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 5,
                        resource: partial_reduce_buffer.as_entire_binding(),
                    },
                ],
            })
        };

        let bg0 = make_bg("packed-bg-0", &f_a, &f_b);
        let bg1 = make_bg("packed-bg-1", &f_b, &f_a);

        Ok(Self {
            f_buffers: [f_a, f_b],
            uniform_buffer,
            step_pipeline,
            outlet_pipeline,
            bind_groups: [bg0, bg1],
            ping_pong: false,
            vram_bytes: 2 * f_bytes,
        })
    }

    fn build_uniforms(
        config: &Lbm3dConfig,
        step: u64,
        ramp_start_step: u64,
        ramp_steps: u32,
        u_prev_lb: f32,
        collect_forces: bool,
    ) -> PackedUniforms {
        PackedUniforms {
            nx: config.nx,
            ny: config.ny,
            nz: config.nz,
            step: step.min(u32::MAX as u64) as u32,
            ramp_start_step: ramp_start_step.min(u32::MAX as u64) as u32,
            ramp_steps,
            z_periodic: u32::from(config.z_periodic),
            use_bouzidi: u32::from(config.use_bouzidi),
            use_trt: u32::from(config.use_trt),
            collect_forces: u32::from(collect_forces),
            _pad1: 0,
            _pad2: 0,
            u_lb: config.u_lb,
            u_prev_lb,
            tau_0: config.tau_0(),
            smagorinsky_cs: config.smagorinsky_cs,
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn step_in_encoder(
        &mut self,
        gpu: &GpuContext,
        config: &Lbm3dConfig,
        step_count: &mut u64,
        ramp_start_step: u64,
        ramp_steps: u32,
        u_prev_lb: f32,
        encoder: &mut wgpu::CommandEncoder,
        reduce_pipeline: &wgpu::ComputePipeline,
        reduce_bg: &wgpu::BindGroup,
        steps: u32,
        reduce_forces: bool,
    ) {
        let uniforms = Self::build_uniforms(
            config,
            *step_count,
            ramp_start_step,
            ramp_steps,
            u_prev_lb,
            reduce_forces,
        );
        gpu.queue
            .write_buffer(&self.uniform_buffer, 0, bytemuck::bytes_of(&uniforms));

        let wg_x = config.nx.div_ceil(8);
        let wg_y = config.ny.div_ceil(4);
        let wg_z = config.nz.div_ceil(4);
        let out_y = config.ny.div_ceil(8);
        let out_z = config.nz.div_ceil(8);

        for i in 0..steps {
            let bg = &self.bind_groups[usize::from(self.ping_pong)];
            {
                let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("d3q19-packed-pass"),
                    timestamp_writes: None,
                });
                cpass.set_pipeline(&self.step_pipeline);
                cpass.set_bind_group(0, bg, &[]);
                cpass.dispatch_workgroups(wg_x, wg_y, wg_z);

                cpass.set_pipeline(&self.outlet_pipeline);
                cpass.set_bind_group(0, bg, &[]);
                cpass.dispatch_workgroups(1, out_y, out_z);

                if reduce_forces && i + 1 == steps {
                    cpass.set_pipeline(reduce_pipeline);
                    cpass.set_bind_group(0, reduce_bg, &[]);
                    cpass.dispatch_workgroups(1, 1, 1);
                }
            }
            self.ping_pong = !self.ping_pong;
            *step_count += 1;
        }
    }
}
