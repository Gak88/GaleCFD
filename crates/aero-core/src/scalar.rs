//! GPU passive scalar advection-diffusion (`shaders/passive_scalar.wgsl`, max 4 storage buffers).

use crate::gpu::{GpuContext, GpuError};
use bytemuck::{Pod, Zeroable};
use wgpu::util::DeviceExt;

const SHADER_PASSIVE_SCALAR: &str = include_str!("../../../shaders/passive_scalar.wgsl");

/// Spatial injection pattern for dimensionless tracer concentration `c in [0, 1]`.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub enum ScalarSourceMode {
    /// Inject `c = 1.0` across the entire tunnel inlet (`x <= 1`).
    InletFace,
    /// Inject `c = 1.0` on upper half (`y >= ny/2`) of tunnel inlet to visualize shear/jet mixing.
    #[default]
    InletTopHalf,
    /// Inject `c = 1.0` near active internal fan ports / source box.
    FanPorts,
    /// User-defined normalized injection box `[min_norm, max_norm]` in `[0, 1]^3`.
    BoxRegion {
        min_norm: [f32; 3],
        max_norm: [f32; 3],
    },
}

/// Configuration for dimensionless tracer transport & moist-air RH% / dew-point mapping.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PassiveScalarConfig {
    pub enabled: bool,
    pub schmidt_number: f32,
    pub source_mode: ScalarSourceMode,
    pub ambient_rh_pct: f32,
    pub source_rh_pct: f32,
}

impl Default for PassiveScalarConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            schmidt_number: 0.71,
            source_mode: ScalarSourceMode::InletTopHalf,
            ambient_rh_pct: 35.0,
            source_rh_pct: 90.0,
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
struct ScalarUniforms {
    nx: u32,
    ny: u32,
    nz: u32,
    source_mode: u32,
    diffusivity_lb: f32,
    num_fan_boxes: u32,
    _pad0: u32,
    _pad1: u32,
    box_min: [f32; 4],
    box_max: [f32; 4],
    fan_box_min: [[f32; 4]; 8],
    fan_box_max: [[f32; 4]; 8],
}

pub(crate) struct PassiveScalarState {
    buffers: [wgpu::Buffer; 2],
    uniform_buffer: wgpu::Buffer,
    pipeline: wgpu::ComputePipeline,
    bind_groups: [wgpu::BindGroup; 2],
    active_slot: usize,
    vram_bytes: u64,
}

impl PassiveScalarState {
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn new(
        gpu: &GpuContext,
        nx: u32,
        ny: u32,
        nz: u32,
        macro_buffer: &wgpu::Buffer,
        sdf_buffer: &wgpu::Buffer,
        cfg: &PassiveScalarConfig,
        fan_boxes_lb: &[([f32; 3], [f32; 3])],
        nu_lb: f32,
    ) -> Result<Self, GpuError> {
        let n = (nx as usize) * (ny as usize) * (nz as usize);
        let bytes = (n * std::mem::size_of::<f32>()) as u64;
        gpu.ensure_storage_binding_fits(bytes)?;

        let init = vec![0.0_f32; n];
        let b0 = gpu
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("passive-scalar-a"),
                contents: bytemuck::cast_slice(&init),
                usage: wgpu::BufferUsages::STORAGE
                    | wgpu::BufferUsages::COPY_SRC
                    | wgpu::BufferUsages::COPY_DST,
            });
        let b1 = gpu
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("passive-scalar-b"),
                contents: bytemuck::cast_slice(&init),
                usage: wgpu::BufferUsages::STORAGE
                    | wgpu::BufferUsages::COPY_SRC
                    | wgpu::BufferUsages::COPY_DST,
            });

        let uni = Self::build_uniforms(nx, ny, nz, cfg, fan_boxes_lb, nu_lb);
        let uniform_buffer = gpu
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("passive-scalar-uniform"),
                contents: bytemuck::bytes_of(&uni),
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            });

        let shader = gpu
            .device
            .create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("passive_scalar.wgsl"),
                source: wgpu::ShaderSource::Wgsl(SHADER_PASSIVE_SCALAR.into()),
            });

        let storage_ro = wgpu::BufferBindingType::Storage { read_only: true };
        let storage_rw = wgpu::BufferBindingType::Storage { read_only: false };
        let bgl = gpu
            .device
            .create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("passive-scalar-bgl"),
                entries: &[
                    wgpu::BindGroupLayoutEntry {
                        binding: 0,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Uniform,
                            has_dynamic_offset: false,
                            min_binding_size: std::num::NonZeroU64::new(std::mem::size_of::<
                                ScalarUniforms,
                            >(
                            )
                                as u64),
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
                            ty: storage_ro,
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
                ],
            });

        let layout = gpu
            .device
            .create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("passive-scalar-layout"),
                bind_group_layouts: &[&bgl],
                push_constant_ranges: &[],
            });
        let pipeline = gpu
            .device
            .create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("passive-scalar-pipeline"),
                layout: Some(&layout),
                module: &shader,
                entry_point: Some("main"),
                compilation_options: Default::default(),
                cache: None,
            });

        let mk_bg = |label, src: &wgpu::Buffer, dst: &wgpu::Buffer| {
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
                        resource: macro_buffer.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: sdf_buffer.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: src.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: dst.as_entire_binding(),
                    },
                ],
            })
        };
        let bg0 = mk_bg("passive-scalar-bg-0", &b0, &b1);
        let bg1 = mk_bg("passive-scalar-bg-1", &b1, &b0);

        Ok(Self {
            buffers: [b0, b1],
            uniform_buffer,
            pipeline,
            bind_groups: [bg0, bg1],
            active_slot: 0,
            vram_bytes: 2 * bytes + std::mem::size_of::<ScalarUniforms>() as u64,
        })
    }

    fn build_uniforms(
        nx: u32,
        ny: u32,
        nz: u32,
        cfg: &PassiveScalarConfig,
        fan_boxes_lb: &[([f32; 3], [f32; 3])],
        nu_lb: f32,
    ) -> ScalarUniforms {
        let sc = if cfg.schmidt_number.is_finite() {
            cfg.schmidt_number.clamp(0.1, 20.0)
        } else {
            0.71
        };
        let diff_lb = (nu_lb / sc).clamp(2.0e-5, 0.08);
        let mut fan_box_min = [[0.0_f32; 4]; 8];
        let mut fan_box_max = [[0.0_f32; 4]; 8];
        let mut num_fan_boxes = 0u32;
        let (mode_id, bmin, bmax) = match cfg.source_mode {
            ScalarSourceMode::InletFace => (0u32, [0.0; 4], [0.0; 4]),
            ScalarSourceMode::InletTopHalf => (1u32, [0.0; 4], [0.0; 4]),
            ScalarSourceMode::FanPorts => {
                for (slot, (mn, mx)) in fan_boxes_lb.iter().take(8).enumerate() {
                    fan_box_min[slot] = [mn[0], mn[1], mn[2], 0.0];
                    fan_box_max[slot] = [mx[0], mx[1], mx[2], 0.0];
                    num_fan_boxes += 1;
                }
                (2u32, [0.0; 4], [0.0; 4])
            }
            ScalarSourceMode::BoxRegion { min_norm, max_norm } => {
                let fx = (nx.saturating_sub(1)) as f32;
                let fy = (ny.saturating_sub(1)) as f32;
                let fz = (nz.saturating_sub(1)) as f32;
                (
                    3u32,
                    [
                        min_norm[0].clamp(0.0, 1.0) * fx,
                        min_norm[1].clamp(0.0, 1.0) * fy,
                        min_norm[2].clamp(0.0, 1.0) * fz,
                        0.0,
                    ],
                    [
                        max_norm[0].clamp(0.0, 1.0) * fx,
                        max_norm[1].clamp(0.0, 1.0) * fy,
                        max_norm[2].clamp(0.0, 1.0) * fz,
                        0.0,
                    ],
                )
            }
        };
        ScalarUniforms {
            nx,
            ny,
            nz,
            source_mode: mode_id,
            diffusivity_lb: diff_lb,
            num_fan_boxes,
            _pad0: 0,
            _pad1: 0,
            box_min: bmin,
            box_max: bmax,
            fan_box_min,
            fan_box_max,
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn update_uniforms(
        &self,
        queue: &wgpu::Queue,
        nx: u32,
        ny: u32,
        nz: u32,
        cfg: &PassiveScalarConfig,
        fan_boxes_lb: &[([f32; 3], [f32; 3])],
        nu_lb: f32,
    ) {
        let uni = Self::build_uniforms(nx, ny, nz, cfg, fan_boxes_lb, nu_lb);
        queue.write_buffer(&self.uniform_buffer, 0, bytemuck::bytes_of(&uni));
    }

    pub(crate) fn reset(&mut self, queue: &wgpu::Queue, n: usize) {
        let zeros = vec![0.0_f32; n];
        let raw = bytemuck::cast_slice(&zeros);
        queue.write_buffer(&self.buffers[0], 0, raw);
        queue.write_buffer(&self.buffers[1], 0, raw);
        self.active_slot = 0;
    }

    pub(crate) fn step_in_encoder(
        &mut self,
        encoder: &mut wgpu::CommandEncoder,
        nx: u32,
        ny: u32,
        nz: u32,
    ) {
        let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("passive-scalar-pass"),
            timestamp_writes: None,
        });
        cpass.set_pipeline(&self.pipeline);
        cpass.set_bind_group(0, &self.bind_groups[self.active_slot], &[]);
        cpass.dispatch_workgroups(nx.div_ceil(32), ny.div_ceil(2), nz.div_ceil(2));
        self.active_slot ^= 1;
    }

    #[inline]
    pub(crate) fn active_buffer(&self) -> &wgpu::Buffer {
        &self.buffers[self.active_slot]
    }

    #[inline]
    pub(crate) fn vram_bytes(&self) -> u64 {
        self.vram_bytes
    }
}
