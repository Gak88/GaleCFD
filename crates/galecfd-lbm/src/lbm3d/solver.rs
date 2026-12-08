use super::config::{
    dispatch_2d_for_wgs, f32_to_f16_bits, pack_2xf16, AaUniforms, BoundaryLinkRaw, FanPortsUniform,
    InitPopBuf, Lbm3dConfig, PartialReduceRaw, PendingForceRx, TotalReduceRaw,
};
#[cfg(not(target_arch = "wasm32"))]
use super::config::{BodyForce6Dof, ForceSample};
use crate::fans::{cfm_to_lpm, cfm_to_m3h, cfm_to_m3s, m3s_to_cfm, pa_to_mmh2o};
use crate::gpu::{FieldKey, GpuContext, GpuError, SimulationWorld};
use crate::lattice::{d3q19_feq, D3Q19_W};
use crate::packed_f16::PackedF16Backend;
use crate::porous::{DuctInletMode, DuctOutletMode, MultiZoneUniform};
use crate::scalar::{PassiveScalarConfig, PassiveScalarState};
use bytemuck::Zeroable;
use galecfd_fans::{DomainWallMode, FanPort, FanPortRole, InternalFlowTelemetry, MAX_FAN_PORTS};
use galecfd_project::{SimulationMode, StoragePrecision, TurbulenceModel};
use std::sync::Arc;
use wgpu::util::DeviceExt;

const SHADER_AA_F32: &str = include_str!("../../../../shaders/lbm_d3q19_aa.wgsl");
const SHADER_BOUNDARY_AA_F32: &str = include_str!("../../../../shaders/boundary_aa.wgsl");
const SHADER_AA_F16: &str = include_str!("../../../../shaders/lbm_d3q19_aa_f16.wgsl");
const SHADER_BOUNDARY_AA_F16: &str = include_str!("../../../../shaders/boundary_aa_f16.wgsl");
const SHADER_FORCE_REDUCE: &str = include_str!("../../../../shaders/force_reduce.wgsl");
const SHADER_FORCE_INJECT_F32: &str = include_str!("../../../../shaders/force_inject.wgsl");
const SHADER_FORCE_INJECT_F16: &str = include_str!("../../../../shaders/force_inject_f16.wgsl");

/// Coupling mode for an attached volumetric `FieldKey::Force` buffer.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum ForceInjectMode {
    /// 2nd-order Strang-split Guo body force `(fx_lb, fy_lb, fz_lb, q_mass_lb)` (buoyancy, MRF, BEMT/ALM).
    #[default]
    BodyForce = 0,
    /// Exact post-streaming Direct-Forcing IBM where input is `(u_wall_x, u_wall_y, u_wall_z, alpha_relax)`
    /// and the kernel computes `f_ibm = alpha * rho * (u_wall - u_star)` directly from incoming populations,
    /// writing the exact realized momentum-exchange force `(f_ibm.xyz, alpha)` back into the buffer.
    DirectForcingIbm = 1,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, bytemuck::Pod, bytemuck::Zeroable)]
struct ForceInjectUniformsRaw {
    nx: u32,
    ny: u32,
    nz: u32,
    n_cells: u32,
    parity: u32,
    phase: u32,
    flags: u32,
    mode: u32,
}

pub(super) struct ForceInjectState {
    pipeline: wgpu::ComputePipeline,
    _uniform_buffer: wgpu::Buffer,
    bind_group: wgpu::BindGroup,
    _force_buffer: Arc<wgpu::Buffer>,
}

pub(super) struct AaGpuState {
    pub(super) is_f16: bool,
    pub(super) f_buf_a: wgpu::Buffer,
    pub(super) f_buf_b: wgpu::Buffer,
    pub(super) active_tiles_buffer: wgpu::Buffer,
    pub(super) active_tiles_cap: usize,
    pub(super) num_active_tiles: u32,
    pub(super) links_buffer: wgpu::Buffer,
    pub(super) links_cap: usize,
    pub(super) num_boundary_links: u32,
    pub(super) num_boundary_wgs: u32,
    pub(super) active_body_ids: Vec<u16>,
    pub(super) bouzidi_vals_buffer: wgpu::Buffer,
    pub(super) vel_buffers: Option<[wgpu::Buffer; 2]>,
    pub(super) dummy_vel_buffers: [wgpu::Buffer; 2],
    pub(super) uniform_buffer: wgpu::Buffer,
    pub(super) fan_ports_buffer: wgpu::Buffer,
    pub(super) zones_buffer: wgpu::Buffer,
    pub(super) even_pipeline: wgpu::ComputePipeline,
    pub(super) odd_pipeline: wgpu::ComputePipeline,
    pub(super) macro_stats_pipeline: wgpu::ComputePipeline,
    pub(super) boundary_pre_pipeline: wgpu::ComputePipeline,
    pub(super) boundary_apply_pipeline: wgpu::ComputePipeline,
    pub(super) step_bgl: wgpu::BindGroupLayout,
    pub(super) boundary_bgl: wgpu::BindGroupLayout,
    pub(super) step_bgs: [wgpu::BindGroup; 2],
    pub(super) boundary_bgs: [wgpu::BindGroup; 2],
}

pub(super) enum SolverBackend {
    Aa(Box<AaGpuState>),
    PackedF16(Box<PackedF16Backend>),
}

pub struct Lbm3dSolver {
    pub(super) gpu: GpuContext,
    pub(super) config: Lbm3dConfig,
    pub(super) step_count: u64,
    pub(super) ramp_start_step: u64,
    pub(super) ramp_steps: u32,
    pub(super) u_prev_lb: f32,
    pub(super) initial_mass: f64,
    pub(super) num_partials: u32,
    pub(super) partial_cap: u32,
    pub(super) vram_bytes: u64,
    pub(super) last_mlups: f64,
    pub(super) port_cell_counts: Vec<u32>,
    pub(super) port_prev_u_lb: Vec<f32>,
    pub(super) port_prev_rho_op: Vec<f32>,
    pub(super) fan_ramp_start: u64,
    pub(super) fan_ramp_len: u32,
    pub(super) fan_next_pq_step: u64,
    pub(super) last_internal_telemetry: Option<InternalFlowTelemetry>,
    pub(super) inlet_open_cells: u32,
    pub(super) zones_uniform: MultiZoneUniform,
    pub(super) warned_rho_clamp: bool,
    pub(super) warned_liquid_compressibility: bool,

    pub(super) sdf_buffer: Arc<wgpu::Buffer>,
    pub(super) macro_buffer: Arc<wgpu::Buffer>,
    pub(super) dummy_scalar_buffer: wgpu::Buffer,
    pub(super) passive_scalar: Option<PassiveScalarState>,
    pub(super) partial_reduce_buffer: wgpu::Buffer,
    pub(super) total_reduce_buffer: wgpu::Buffer,
    pub(super) force_staging: [wgpu::Buffer; 2],
    pub(super) staging_slot: usize,
    pub(super) staging_mapped: [bool; 2],

    pub(super) reduce_pipeline: wgpu::ComputePipeline,
    pub(super) reduce_bgl: wgpu::BindGroupLayout,
    pub(super) reduce_bind_group: wgpu::BindGroup,
    pub(super) backend: SolverBackend,
    pub(super) force_inject: Option<ForceInjectState>,

    pub(super) pending_force_rx: Option<PendingForceRx>,
}

impl Lbm3dSolver {
    pub fn new(gpu: GpuContext, config: Lbm3dConfig, sdf: &[f32]) -> Result<Self, GpuError> {
        if config.nx < 16 || config.ny < 8 || config.nz < 4 {
            return Err(GpuError::Validation(format!(
                "3D grid {}x{}x{} too small (minimum 16x8x4)",
                config.nx, config.ny, config.nz
            )));
        }
        if !config.u_lb.is_finite()
            || config.u_lb <= 0.0
            || !config.u_phys.is_finite()
            || !config.l_phys.is_finite()
            || !config.char_length_lb.is_finite()
        {
            return Err(GpuError::Validation(
                "3D solver flow parameters must be finite positive numbers".to_string(),
            ));
        }

        let n = (config.nx as usize)
            .checked_mul(config.ny as usize)
            .and_then(|v| v.checked_mul(config.nz as usize))
            .ok_or_else(|| GpuError::Validation("3D grid cell count overflow".to_string()))?;

        if sdf.len() != n {
            return Err(GpuError::Validation(format!(
                "SDF length {} does not match grid size {}x{}x{} = {n}",
                sdf.len(),
                config.nx,
                config.ny,
                config.nz
            )));
        }
        if !sdf.iter().all(|v| v.is_finite()) {
            return Err(GpuError::Validation(
                "SDF buffer contains NaN or Inf values".to_string(),
            ));
        }

        let force_aa_features = config.simulation_mode == SimulationMode::InternalFlow
            || !config.porous_zones.is_empty()
            || config.duct_bc.inlet != DuctInletMode::DefaultVelocity
            || config.duct_bc.outlet != DuctOutletMode::DefaultAmbient;
        let use_aa_f16 = config.precision == StoragePrecision::F16 && gpu.has_shader_f16;
        let use_aa = config.precision == StoragePrecision::F32 || use_aa_f16 || force_aa_features;

        let elem_bytes = if use_aa_f16 { 2usize } else { 4usize };
        let f_bytes = if use_aa {
            let a = (10_usize * n * elem_bytes) as u64;
            let b = (((9_usize * n).div_ceil(2) * 2) * elem_bytes) as u64;
            gpu.ensure_storage_binding_fits(a)?;
            gpu.ensure_storage_binding_fits(b)?;
            a + b
        } else {
            let f = (10_usize * n * 4) as u64;
            gpu.ensure_storage_binding_fits(f)?;
            f
        };

        let sdf_bytes = (n * std::mem::size_of::<f32>()) as u64;
        let macro_bytes = (n * std::mem::size_of::<[f32; 4]>()) as u64;
        gpu.ensure_storage_binding_fits(macro_bytes)?;
        gpu.ensure_storage_binding_fits(sdf_bytes)?;

        let sdf_buffer = Arc::new(gpu.device.create_buffer_init(
            &wgpu::util::BufferInitDescriptor {
                label: Some("d3q19-sdf"),
                contents: bytemuck::cast_slice(sdf),
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            },
        ));

        let reduce_shader = gpu
            .device
            .create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("force_reduce.wgsl"),
                source: wgpu::ShaderSource::Wgsl(SHADER_FORCE_REDUCE.into()),
            });
        let storage_ro = wgpu::BufferBindingType::Storage { read_only: true };
        let storage_rw = wgpu::BufferBindingType::Storage { read_only: false };
        let reduce_bgl = gpu
            .device
            .create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("force-reduce-bgl"),
                entries: &[
                    wgpu::BindGroupLayoutEntry {
                        binding: 0,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::Buffer {
                            ty: storage_ro,
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 1,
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
        let reduce_layout = gpu
            .device
            .create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("force-reduce-layout"),
                bind_group_layouts: &[&reduce_bgl],
                push_constant_ranges: &[],
            });
        let reduce_pipeline =
            gpu.device
                .create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                    label: Some("force-reduce-pipeline"),
                    layout: Some(&reduce_layout),
                    module: &reduce_shader,
                    entry_point: Some("main"),
                    compilation_options: Default::default(),
                    cache: None,
                });

        let force_staging = [0, 1].map(|i| {
            gpu.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(&format!("d3q19-force-staging-{i}")),
                size: std::mem::size_of::<TotalReduceRaw>() as u64,
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            })
        });

        let mut initial_mass = 0.0_f64;
        let mut macro_init = vec![[0.0_f32; 4]; n];

        let inlet_open_cells = Self::count_inlet_open_cells(&config, sdf);
        let zones_uniform = Self::build_multi_zone_uniform_from_parts(&config, inlet_open_cells);
        let initial_liquid_compress = config.fluid.is_liquid
            && ((zones_uniform.inlet_rho_lb - 1.0).abs() > 0.05
                || (zones_uniform.outlet_rho_lb - 1.0).abs() > 0.05);
        if initial_liquid_compress {
            log::warn!(
                "Liquid fluid `{}` exceeds +/-5% weakly-compressible LBM density bound (inlet_rho_lb={:.4}, outlet_rho_lb={:.4}); cavitation/two-phase compressibility is not modeled.",
                config.fluid.name,
                zones_uniform.inlet_rho_lb,
                zones_uniform.outlet_rho_lb
            );
        }
        let u_init_lb = if matches!(config.duct_bc.inlet, DuctInletMode::MassFlow { .. }) {
            zones_uniform.inlet_u_lb
        } else {
            config.u_lb
        };

        let u_rest: [f32; 19] = std::array::from_fn(|q| d3q19_feq(q, 1.0, [0.0, 0.0, 0.0]) as f32);
        let u_free: [f32; 19] =
            std::array::from_fn(|q| d3q19_feq(q, 1.0, [f64::from(u_init_lb), 0.0, 0.0]) as f32);

        // If force/moving-wall/internal-flow/pressure-inlet rest initialization is requested, start from quiescence
        let rest_start = config.x_periodic
            || config.simulation_mode == SimulationMode::InternalFlow
            || matches!(config.duct_bc.inlet, DuctInletMode::Pressure { .. })
            || config.top_wall_velocity.iter().any(|&v| v.abs() > 0.0);

        let f_init = if use_aa {
            if use_aa_f16 {
                let w32: [f32; 19] = std::array::from_fn(|q| D3Q19_W[q] as f32);
                let padded_elems = (19 * n).div_ceil(2) * 2;
                let mut f_u16 = vec![0_u16; padded_elems];
                for (idx, &d) in sdf.iter().enumerate() {
                    if d < 0.0 {
                        macro_init[idx] = [0.0, 0.0, 0.0, 1.0];
                    } else {
                        initial_mass += 1.0;
                        let ux = if rest_start {
                            0.0
                        } else if d >= 2.0 {
                            u_init_lb
                        } else {
                            u_init_lb * (d / 2.0).clamp(0.0, 1.0)
                        };
                        macro_init[idx] = [ux, 0.0, 0.0, 1.0];
                        for q in 0..19 {
                            let val = if rest_start {
                                u_rest[q]
                            } else if d >= 2.0 {
                                u_free[q]
                            } else {
                                d3q19_feq(q, 1.0, [f64::from(ux), 0.0, 0.0]) as f32
                            };
                            f_u16[q * n + idx] = f32_to_f16_bits(val - w32[q]);
                        }
                    }
                }
                InitPopBuf::F16(f_u16)
            } else {
                let mut f_f32 = vec![0.0_f32; 19 * n];
                for (idx, &d) in sdf.iter().enumerate() {
                    if d < 0.0 {
                        macro_init[idx] = [0.0, 0.0, 0.0, 1.0];
                        for q in 0..19 {
                            f_f32[q * n + idx] = u_rest[q];
                        }
                    } else {
                        initial_mass += 1.0;
                        let ux = if rest_start {
                            0.0
                        } else if d >= 2.0 {
                            u_init_lb
                        } else {
                            u_init_lb * (d / 2.0).clamp(0.0, 1.0)
                        };
                        macro_init[idx] = [ux, 0.0, 0.0, 1.0];
                        for q in 0..19 {
                            f_f32[q * n + idx] = if rest_start {
                                u_rest[q]
                            } else if d >= 2.0 {
                                u_free[q]
                            } else {
                                d3q19_feq(q, 1.0, [f64::from(ux), 0.0, 0.0]) as f32
                            };
                        }
                    }
                }
                InitPopBuf::F32(f_f32)
            }
        } else {
            let mut f_packed = vec![0_u32; 10 * n];
            let pairs_a = [1usize, 3, 5, 7, 8, 11, 12, 15, 16];
            let pairs_b = [2usize, 4, 6, 10, 9, 14, 13, 18, 17];
            let w32: [f32; 19] = std::array::from_fn(|q| D3Q19_W[q] as f32);

            let pack_cell = |vals: &[f32; 19], buf: &mut [u32], idx: usize, stride: usize| {
                buf[idx] = pack_2xf16(vals[0] - w32[0], 0.0);
                for p in 0..9 {
                    let qa = pairs_a[p];
                    let qb = pairs_b[p];
                    buf[(p + 1) * stride + idx] =
                        pack_2xf16(vals[qa] - w32[qa], vals[qb] - w32[qb]);
                }
            };
            for (idx, &d) in sdf.iter().enumerate() {
                if d < 0.0 {
                    macro_init[idx] = [0.0, 0.0, 0.0, 1.0];
                } else {
                    initial_mass += 1.0;
                    let ux = if rest_start {
                        0.0
                    } else if d >= 2.0 {
                        u_init_lb
                    } else {
                        u_init_lb * (d / 2.0).clamp(0.0, 1.0)
                    };
                    macro_init[idx] = [ux, 0.0, 0.0, 1.0];
                    if d >= 2.0 && !rest_start {
                        pack_cell(&u_free, &mut f_packed, idx, n);
                    } else if !rest_start {
                        let u_vals: [f32; 19] = std::array::from_fn(|q| {
                            d3q19_feq(q, 1.0, [f64::from(ux), 0.0, 0.0]) as f32
                        });
                        pack_cell(&u_vals, &mut f_packed, idx, n);
                    }
                }
            }
            InitPopBuf::PackedU32(f_packed)
        };

        let macro_buffer = Arc::new(gpu.device.create_buffer_init(
            &wgpu::util::BufferInitDescriptor {
                label: Some("d3q19-macro"),
                contents: bytemuck::cast_slice(&macro_init),
                usage: wgpu::BufferUsages::STORAGE
                    | wgpu::BufferUsages::COPY_SRC
                    | wgpu::BufferUsages::COPY_DST,
            },
        ));

        let dummy_scalar_init = [0.0_f32; 4];
        let dummy_scalar_buffer =
            gpu.device
                .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("d3q19-scalar-dummy"),
                    contents: bytemuck::cast_slice(&dummy_scalar_init),
                    usage: wgpu::BufferUsages::STORAGE,
                });

        let passive_scalar = if config.passive_scalar.enabled {
            let nu_lb = (config.tau_0() - 0.5).max(1.0e-5) / 3.0;
            let sboxes = Self::passive_scalar_source_boxes(&config);
            Some(PassiveScalarState::new(
                &gpu,
                config.nx,
                config.ny,
                config.nz,
                &macro_buffer,
                &sdf_buffer,
                &config.passive_scalar,
                &sboxes,
                nu_lb,
            )?)
        } else {
            None
        };
        let scalar_vram = passive_scalar
            .as_ref()
            .map_or(0, PassiveScalarState::vram_bytes);

        if use_aa {
            let tiles = Self::build_active_tiles(&config, sdf);
            let links = Self::build_boundary_links(&config, sdf);
            let num_active_tiles = tiles.len() as u32;
            let num_boundary_links = links.len() as u32;
            let num_boundary_wgs = num_boundary_links.div_ceil(64);
            let num_macro_wgs = (n as u32).div_ceil(64);
            let num_partials = (num_boundary_wgs + num_macro_wgs).max(1);
            let partial_cap = num_partials.max(num_macro_wgs + 4096);
            let partial_bytes =
                (partial_cap as usize * std::mem::size_of::<PartialReduceRaw>()) as u64;
            gpu.ensure_storage_binding_fits(partial_bytes)?;

            let partial_reduce_buffer = gpu.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("d3q19-partial-reduce"),
                size: partial_bytes,
                usage: wgpu::BufferUsages::STORAGE,
                mapped_at_creation: false,
            });
            let total_init = TotalReduceRaw {
                num_partials,
                ..TotalReduceRaw::zeroed()
            };
            let total_reduce_buffer =
                gpu.device
                    .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                        label: Some("d3q19-total-reduce"),
                        contents: bytemuck::bytes_of(&total_init),
                        usage: wgpu::BufferUsages::STORAGE
                            | wgpu::BufferUsages::COPY_SRC
                            | wgpu::BufferUsages::COPY_DST,
                    });
            let reduce_bind_group = gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("force-reduce-bg"),
                layout: &reduce_bgl,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: partial_reduce_buffer.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: total_reduce_buffer.as_entire_binding(),
                    },
                ],
            });

            let (f_bytes_a, f_bytes_b) = f_init.as_split_bytes(n);
            let f_buf_a = gpu
                .device
                .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("d3q19-aa-f-a"),
                    contents: f_bytes_a,
                    usage: wgpu::BufferUsages::STORAGE
                        | wgpu::BufferUsages::COPY_DST
                        | wgpu::BufferUsages::COPY_SRC,
                });
            let f_buf_b = gpu
                .device
                .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("d3q19-aa-f-b"),
                    contents: f_bytes_b,
                    usage: wgpu::BufferUsages::STORAGE
                        | wgpu::BufferUsages::COPY_DST
                        | wgpu::BufferUsages::COPY_SRC,
                });
            drop(f_init);

            let active_tiles_cap = tiles.len().max(64);
            let mut tiles_padded = tiles;
            if tiles_padded.len() < active_tiles_cap {
                tiles_padded.resize(active_tiles_cap, 0);
            }
            let active_tiles_buffer =
                gpu.device
                    .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                        label: Some("d3q19-active-tiles"),
                        contents: bytemuck::cast_slice(&tiles_padded),
                        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                    });

            let links_cap = links.len().max(64);
            let mut links_padded = links;
            if links_padded.len() < links_cap {
                links_padded.resize(links_cap, BoundaryLinkRaw::zeroed());
            }
            let links_buffer = gpu
                .device
                .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("d3q19-boundary-links"),
                    contents: bytemuck::cast_slice(&links_padded),
                    usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                });
            let bouzidi_vals_buffer = gpu.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("d3q19-bouzidi-vals"),
                size: (links_cap * std::mem::size_of::<f32>()) as u64,
                usage: wgpu::BufferUsages::STORAGE,
                mapped_at_creation: false,
            });

            let needs_vel = matches!(
                config.effective_turbulence(),
                TurbulenceModel::Wale | TurbulenceModel::WaleWallModeled
            );
            let dummy_vel_buffers = [
                gpu.device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("d3q19-vel-dummy-a"),
                    size: 16,
                    usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                }),
                gpu.device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("d3q19-vel-dummy-b"),
                    size: 16,
                    usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                }),
            ];
            let vel_buffers = if needs_vel {
                gpu.ensure_storage_binding_fits((n * 8) as u64)?;
                let vel_init: Vec<[u32; 2]> = macro_init
                    .iter()
                    .map(|m| [pack_2xf16(m[0], m[1]), pack_2xf16(m[2], 0.0)])
                    .collect();
                let va = gpu
                    .device
                    .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                        label: Some("d3q19-vel-a"),
                        contents: bytemuck::cast_slice(&vel_init),
                        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                    });
                let vb = gpu
                    .device
                    .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                        label: Some("d3q19-vel-b"),
                        contents: bytemuck::cast_slice(&vel_init),
                        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                    });
                Some([va, vb])
            } else {
                None
            };
            drop(macro_init);

            let uniform_slots = [0_u8; 64 * 256];
            let uniform_buffer = gpu
                .device
                .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("d3q19-aa-uniforms"),
                    contents: &uniform_slots,
                    usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                });

            let mut init_config = config;
            let port_cell_counts = Self::count_port_open_cells(&init_config, sdf);
            Self::seed_internal_port_velocities(&mut init_config, &port_cell_counts);
            let port_prev_u_lb =
                vec![0.0_f32; init_config.internal_flow.ports.len().min(MAX_FAN_PORTS)];
            let port_prev_rho_op =
                vec![1.0_f32; init_config.internal_flow.ports.len().min(MAX_FAN_PORTS)];
            let fan_ramp_len = 24_u32;
            let fan_next_pq_step = 24_u64;
            let fan_ports_init = Self::build_fan_ports_uniform_from_parts(
                &init_config,
                &port_prev_u_lb,
                &port_prev_rho_op,
                0,
                fan_ramp_len,
            );
            let fan_ports_buffer =
                gpu.device
                    .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                        label: Some("d3q19-fan-ports"),
                        contents: bytemuck::bytes_of(&fan_ports_init),
                        usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                    });
            let zones_buffer = gpu
                .device
                .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("d3q19-zones-uniform"),
                    contents: bytemuck::bytes_of(&zones_uniform),
                    usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                });

            let (step_src, bnd_src) = if use_aa_f16 {
                (SHADER_AA_F16, SHADER_BOUNDARY_AA_F16)
            } else {
                (SHADER_AA_F32, SHADER_BOUNDARY_AA_F32)
            };
            let step_shader = gpu
                .device
                .create_shader_module(wgpu::ShaderModuleDescriptor {
                    label: Some("lbm_d3q19_aa"),
                    source: wgpu::ShaderSource::Wgsl(step_src.into()),
                });
            let bnd_shader = gpu
                .device
                .create_shader_module(wgpu::ShaderModuleDescriptor {
                    label: Some("boundary_aa"),
                    source: wgpu::ShaderSource::Wgsl(bnd_src.into()),
                });

            let uniform_dyn = wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: true,
                    min_binding_size: std::num::NonZeroU64::new(
                        std::mem::size_of::<AaUniforms>() as u64
                    ),
                },
                count: None,
            };
            let b_entry = |binding, ty| wgpu::BindGroupLayoutEntry {
                binding,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            };

            let uniform_fan = wgpu::BindGroupLayoutEntry {
                binding: 9,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: std::num::NonZeroU64::new(
                        std::mem::size_of::<FanPortsUniform>() as u64,
                    ),
                },
                count: None,
            };
            let uniform_zones = wgpu::BindGroupLayoutEntry {
                binding: 10,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: std::num::NonZeroU64::new(
                        std::mem::size_of::<MultiZoneUniform>() as u64,
                    ),
                },
                count: None,
            };

            let step_bgl = gpu
                .device
                .create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                    label: Some("d3q19-aa-step-bgl"),
                    entries: &[
                        uniform_dyn,
                        b_entry(1, storage_rw),
                        b_entry(2, storage_ro),
                        b_entry(3, storage_rw),
                        b_entry(4, storage_ro),
                        b_entry(5, storage_ro),
                        b_entry(6, storage_rw),
                        b_entry(7, storage_rw),
                        b_entry(8, storage_rw),
                        uniform_fan,
                        uniform_zones,
                    ],
                });
            let step_layout = gpu
                .device
                .create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                    label: Some("d3q19-aa-step-layout"),
                    bind_group_layouts: &[&step_bgl],
                    push_constant_ranges: &[],
                });

            let boundary_bgl =
                gpu.device
                    .create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                        label: Some("d3q19-aa-bnd-bgl"),
                        entries: &[
                            uniform_dyn,
                            b_entry(1, storage_rw),
                            b_entry(2, storage_ro),
                            b_entry(3, storage_rw),
                            b_entry(4, storage_rw),
                            b_entry(5, storage_rw),
                            b_entry(6, storage_ro),
                            b_entry(7, storage_ro),
                        ],
                    });
            let boundary_layout =
                gpu.device
                    .create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                        label: Some("d3q19-aa-bnd-layout"),
                        bind_group_layouts: &[&boundary_bgl],
                        push_constant_ranges: &[],
                    });

            let mk_pipe =
                |label, layout: &wgpu::PipelineLayout, module: &wgpu::ShaderModule, ep| {
                    gpu.device
                        .create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                            label: Some(label),
                            layout: Some(layout),
                            module,
                            entry_point: Some(ep),
                            compilation_options: Default::default(),
                            cache: None,
                        })
                };

            let even_pipeline = mk_pipe("aa-even", &step_layout, &step_shader, "even_main");
            let odd_pipeline = mk_pipe("aa-odd", &step_layout, &step_shader, "odd_main");
            let macro_stats_pipeline = mk_pipe(
                "aa-macro-stats",
                &step_layout,
                &step_shader,
                "macro_stats_main",
            );
            let boundary_pre_pipeline = mk_pipe(
                "aa-bnd-pre",
                &boundary_layout,
                &bnd_shader,
                "boundary_pre_main",
            );
            let boundary_apply_pipeline = mk_pipe(
                "aa-bnd-apply",
                &boundary_layout,
                &bnd_shader,
                "boundary_apply_main",
            );

            let step_bgs = Self::build_aa_step_bgs(
                &gpu.device,
                &step_bgl,
                &uniform_buffer,
                &f_buf_a,
                &f_buf_b,
                &sdf_buffer,
                &macro_buffer,
                &active_tiles_buffer,
                vel_buffers.as_ref(),
                &dummy_vel_buffers,
                &partial_reduce_buffer,
                &fan_ports_buffer,
                &zones_buffer,
            );
            let boundary_bgs = Self::build_aa_boundary_bgs(
                &gpu.device,
                &boundary_bgl,
                &uniform_buffer,
                &f_buf_a,
                &f_buf_b,
                &links_buffer,
                &bouzidi_vals_buffer,
                &partial_reduce_buffer,
                vel_buffers.as_ref(),
                &dummy_vel_buffers,
                &sdf_buffer,
            );

            let vel_bytes = vel_buffers.as_ref().map_or(0, |_| 2 * (n * 8) as u64);
            let vram_bytes = f_bytes
                + sdf_bytes
                + macro_bytes
                + partial_bytes
                + vel_bytes
                + scalar_vram
                + (active_tiles_cap * 4) as u64
                + (links_cap * std::mem::size_of::<BoundaryLinkRaw>()) as u64
                + (links_cap * 4) as u64
                + (64 * 256) as u64
                + std::mem::size_of::<MultiZoneUniform>() as u64;

            let aa = AaGpuState {
                is_f16: use_aa_f16,
                f_buf_a,
                f_buf_b,
                active_tiles_buffer,
                active_tiles_cap,
                num_active_tiles,
                links_buffer,
                links_cap,
                num_boundary_links,
                num_boundary_wgs,
                active_body_ids: vec![1],
                bouzidi_vals_buffer,
                vel_buffers,
                dummy_vel_buffers,
                uniform_buffer,
                fan_ports_buffer,
                zones_buffer,
                even_pipeline,
                odd_pipeline,
                macro_stats_pipeline,
                boundary_pre_pipeline,
                boundary_apply_pipeline,
                step_bgl,
                boundary_bgl,
                step_bgs,
                boundary_bgs,
            };

            let u_prev_lb = init_config.u_lb;
            let solver = Self {
                gpu,
                config: init_config,
                step_count: 0,
                ramp_start_step: 0,
                ramp_steps: 200,
                u_prev_lb,
                initial_mass,
                num_partials,
                partial_cap,
                vram_bytes,
                last_mlups: 0.0,
                port_cell_counts,
                port_prev_u_lb,
                port_prev_rho_op,
                fan_ramp_start: 0,
                fan_ramp_len,
                fan_next_pq_step,
                last_internal_telemetry: None,
                inlet_open_cells,
                zones_uniform,
                warned_rho_clamp: false,
                warned_liquid_compressibility: initial_liquid_compress,
                sdf_buffer,
                macro_buffer,
                dummy_scalar_buffer,
                passive_scalar,
                partial_reduce_buffer,
                total_reduce_buffer,
                force_staging,
                staging_slot: 0,
                staging_mapped: [false, false],
                reduce_pipeline,
                reduce_bgl,
                reduce_bind_group,
                backend: SolverBackend::Aa(Box::new(aa)),
                force_inject: None,
                pending_force_rx: None,
            };
            solver.write_aa_uniform_slots(1, false);
            Ok(solver)
        } else {
            let wg_x = config.nx.div_ceil(8);
            let wg_y = config.ny.div_ceil(4);
            let wg_z = config.nz.div_ceil(4);
            let num_partials = (wg_x * wg_y * wg_z).max(1);
            let partial_bytes =
                (num_partials as usize * std::mem::size_of::<PartialReduceRaw>()) as u64;
            gpu.ensure_storage_binding_fits(partial_bytes)?;
            let partial_reduce_buffer = gpu.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("d3q19-partial-reduce"),
                size: partial_bytes,
                usage: wgpu::BufferUsages::STORAGE,
                mapped_at_creation: false,
            });
            let total_init = TotalReduceRaw {
                num_partials,
                ..TotalReduceRaw::zeroed()
            };
            let total_reduce_buffer =
                gpu.device
                    .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                        label: Some("d3q19-total-reduce"),
                        contents: bytemuck::bytes_of(&total_init),
                        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
                    });
            let reduce_bind_group = gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("force-reduce-bg"),
                layout: &reduce_bgl,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: partial_reduce_buffer.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: total_reduce_buffer.as_entire_binding(),
                    },
                ],
            });
            let f_packed = f_init.as_packed_u32();
            let packed_backend = PackedF16Backend::new(
                &gpu,
                &config,
                f_packed,
                &sdf_buffer,
                &macro_buffer,
                &partial_reduce_buffer,
            )?;
            let vram_bytes = packed_backend.vram_bytes
                + sdf_bytes
                + macro_bytes
                + partial_bytes
                + scalar_vram
                + 256;
            let u_prev_lb = config.u_lb;
            Ok(Self {
                gpu,
                config,
                step_count: 0,
                ramp_start_step: 0,
                ramp_steps: 200,
                u_prev_lb,
                initial_mass,
                num_partials,
                partial_cap: num_partials,
                vram_bytes,
                last_mlups: 0.0,
                port_cell_counts: Vec::new(),
                port_prev_u_lb: Vec::new(),
                port_prev_rho_op: Vec::new(),
                fan_ramp_start: 0,
                fan_ramp_len: 240,
                fan_next_pq_step: 400,
                last_internal_telemetry: None,
                inlet_open_cells,
                zones_uniform,
                warned_rho_clamp: false,
                warned_liquid_compressibility: initial_liquid_compress,
                sdf_buffer,
                macro_buffer,
                dummy_scalar_buffer,
                passive_scalar,
                partial_reduce_buffer,
                total_reduce_buffer,
                force_staging,
                staging_slot: 0,
                staging_mapped: [false, false],
                reduce_pipeline,
                reduce_bgl,
                reduce_bind_group,
                backend: SolverBackend::PackedF16(Box::new(packed_backend)),
                force_inject: None,
                pending_force_rx: None,
            })
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn build_aa_step_bgs(
        device: &wgpu::Device,
        layout: &wgpu::BindGroupLayout,
        uniform_buffer: &wgpu::Buffer,
        f_buf_a: &wgpu::Buffer,
        f_buf_b: &wgpu::Buffer,
        sdf_buffer: &wgpu::Buffer,
        macro_buffer: &wgpu::Buffer,
        active_tiles_buffer: &wgpu::Buffer,
        vel_buffers: Option<&[wgpu::Buffer; 2]>,
        dummy_vels: &[wgpu::Buffer; 2],
        partial_reduce_buffer: &wgpu::Buffer,
        fan_ports_buffer: &wgpu::Buffer,
        zones_buffer: &wgpu::Buffer,
    ) -> [wgpu::BindGroup; 2] {
        let u_size = std::num::NonZeroU64::new(std::mem::size_of::<AaUniforms>() as u64);
        let mk = |label, v_in: &wgpu::Buffer, v_out: &wgpu::Buffer| {
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some(label),
                layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                            buffer: uniform_buffer,
                            offset: 0,
                            size: u_size,
                        }),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: f_buf_a.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: sdf_buffer.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: macro_buffer.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: active_tiles_buffer.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 5,
                        resource: v_in.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 6,
                        resource: v_out.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 7,
                        resource: partial_reduce_buffer.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 8,
                        resource: f_buf_b.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 9,
                        resource: fan_ports_buffer.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 10,
                        resource: zones_buffer.as_entire_binding(),
                    },
                ],
            })
        };
        if let Some([va, vb]) = vel_buffers {
            [mk("aa-step-bg-0", va, vb), mk("aa-step-bg-1", vb, va)]
        } else {
            [
                mk("aa-step-bg-0", &dummy_vels[0], &dummy_vels[1]),
                mk("aa-step-bg-1", &dummy_vels[1], &dummy_vels[0]),
            ]
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn build_aa_boundary_bgs(
        device: &wgpu::Device,
        layout: &wgpu::BindGroupLayout,
        uniform_buffer: &wgpu::Buffer,
        f_buf_a: &wgpu::Buffer,
        f_buf_b: &wgpu::Buffer,
        links_buffer: &wgpu::Buffer,
        bouzidi_vals_buffer: &wgpu::Buffer,
        partial_reduce_buffer: &wgpu::Buffer,
        vel_buffers: Option<&[wgpu::Buffer; 2]>,
        dummy_vels: &[wgpu::Buffer; 2],
        sdf_buffer: &wgpu::Buffer,
    ) -> [wgpu::BindGroup; 2] {
        let u_size = std::num::NonZeroU64::new(std::mem::size_of::<AaUniforms>() as u64);
        let mk = |label, v_in: &wgpu::Buffer| {
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some(label),
                layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                            buffer: uniform_buffer,
                            offset: 0,
                            size: u_size,
                        }),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: f_buf_a.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: links_buffer.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: bouzidi_vals_buffer.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: partial_reduce_buffer.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 5,
                        resource: f_buf_b.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 6,
                        resource: v_in.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 7,
                        resource: sdf_buffer.as_entire_binding(),
                    },
                ],
            })
        };
        if let Some([va, vb]) = vel_buffers {
            [mk("aa-bnd-bg-0", va), mk("aa-bnd-bg-1", vb)]
        } else {
            [
                mk("aa-bnd-bg-0", &dummy_vels[0]),
                mk("aa-bnd-bg-1", &dummy_vels[1]),
            ]
        }
    }

    pub fn config(&self) -> &Lbm3dConfig {
        &self.config
    }

    pub fn config_mut(&mut self) -> &mut Lbm3dConfig {
        &mut self.config
    }

    #[must_use]
    pub fn step_count(&self) -> u64 {
        self.step_count
    }

    #[must_use]
    pub fn vram_bytes(&self) -> u64 {
        self.vram_bytes
    }

    #[must_use]
    pub fn last_mlups(&self) -> f64 {
        self.last_mlups
    }

    /// Theoretical DRAM traffic per internal fluid LBM step (`bytes/cell/step`).
    #[must_use]
    pub fn bytes_per_cell_step(&self) -> f64 {
        match &self.backend {
            SolverBackend::Aa(aa) => {
                let f_rw = if aa.is_f16 { 76.0 } else { 152.0 };
                let vel_rw = if aa.vel_buffers.is_some() { 16.0 } else { 0.0 };
                f_rw + vel_rw
            }
            SolverBackend::PackedF16(_) => 80.0 + 16.0,
        }
    }

    #[must_use]
    pub fn macro_buffer(&self) -> &wgpu::Buffer {
        self.macro_buffer.as_ref()
    }

    #[must_use]
    pub fn sdf_buffer(&self) -> &wgpu::Buffer {
        self.sdf_buffer.as_ref()
    }

    pub(crate) fn gpu_context(&self) -> &GpuContext {
        &self.gpu
    }

    #[must_use]
    pub fn effective_dx_m(&self) -> f64 {
        self.config.physical_scales().0
    }

    #[must_use]
    pub fn passive_scalar_enabled(&self) -> bool {
        self.config.passive_scalar.enabled && self.passive_scalar.is_some()
    }

    #[must_use]
    pub fn scalar_buffer(&self) -> &wgpu::Buffer {
        self.passive_scalar
            .as_ref()
            .filter(|_| self.config.passive_scalar.enabled)
            .map_or(&self.dummy_scalar_buffer, |ps| ps.active_buffer())
    }

    pub fn set_passive_scalar_config(&mut self, cfg: PassiveScalarConfig) -> Result<(), GpuError> {
        let was_enabled = self.config.passive_scalar.enabled;
        self.config.passive_scalar = cfg;
        if !cfg.enabled {
            return Ok(());
        }
        let nu_lb = (self.config.tau_0() - 0.5).max(1.0e-5) / 3.0;
        let sboxes = Self::passive_scalar_source_boxes(&self.config);
        if let Some(ps) = &mut self.passive_scalar {
            ps.update_uniforms(
                &self.gpu.queue,
                self.config.nx,
                self.config.ny,
                self.config.nz,
                &self.config.passive_scalar,
                &sboxes,
                nu_lb,
            );
            if !was_enabled {
                let n = (self.config.nx as usize)
                    * (self.config.ny as usize)
                    * (self.config.nz as usize);
                ps.reset(&self.gpu.queue, n);
            }
        } else {
            let ps = PassiveScalarState::new(
                &self.gpu,
                self.config.nx,
                self.config.ny,
                self.config.nz,
                &self.macro_buffer,
                &self.sdf_buffer,
                &self.config.passive_scalar,
                &sboxes,
                nu_lb,
            )?;
            self.vram_bytes += ps.vram_bytes();
            self.passive_scalar = Some(ps);
        }
        Ok(())
    }

    pub fn reset_passive_scalar(&mut self) {
        if let Some(ps) = &mut self.passive_scalar {
            let n =
                (self.config.nx as usize) * (self.config.ny as usize) * (self.config.nz as usize);
            ps.reset(&self.gpu.queue, n);
        }
    }

    #[cfg(not(target_arch = "wasm32"))]
    pub fn read_scalar_field(&self) -> Result<Vec<f32>, GpuError> {
        let n = (self.config.nx as usize) * (self.config.ny as usize) * (self.config.nz as usize);
        let Some(ps) = &self.passive_scalar else {
            return Ok(vec![0.0_f32; n]);
        };
        let bytes = (n * std::mem::size_of::<f32>()) as u64;
        let staging = self.gpu.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("d3q19-scalar-staging"),
            size: bytes,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut encoder = self
            .gpu
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("d3q19-scalar-readback"),
            });
        encoder.copy_buffer_to_buffer(ps.active_buffer(), 0, &staging, 0, bytes);
        self.gpu.queue.submit(Some(encoder.finish()));
        self.gpu.read_buffer_blocking(&staging, n)
    }

    pub fn set_internal_fan_pwm(&mut self, pwm_pct: f32) {
        let clean = if pwm_pct.is_finite() {
            pwm_pct.clamp(20.0, 100.0)
        } else {
            100.0
        };
        for port in &mut self.config.internal_flow.ports {
            port.pwm_pct = clean;
        }
        self.fan_next_pq_step = self.step_count;
    }

    pub fn update_internal_flow_ports(
        &mut self,
        ports: Vec<FanPort>,
        face_modes: [DomainWallMode; 6],
        sdf: &[f32],
    ) {
        self.config.internal_flow.ports = ports;
        self.config.internal_flow.face_modes = face_modes;
        self.port_cell_counts = Self::count_port_open_cells(&self.config, sdf);
        Self::seed_internal_port_velocities(&mut self.config, &self.port_cell_counts);
        self.port_prev_u_lb =
            vec![0.0_f32; self.config.internal_flow.ports.len().min(MAX_FAN_PORTS)];
        self.port_prev_rho_op =
            vec![1.0_f32; self.config.internal_flow.ports.len().min(MAX_FAN_PORTS)];
        self.fan_ramp_start = self.step_count;
        self.fan_ramp_len = 24;
        self.fan_next_pq_step = self.step_count + 20;
        self.upload_fan_ports();
        if let Some(ps) = &self.passive_scalar {
            let nu_lb = (self.config.tau_0() - 0.5).max(1.0e-5) / 3.0;
            let sboxes = Self::passive_scalar_source_boxes(&self.config);
            ps.update_uniforms(
                &self.gpu.queue,
                self.config.nx,
                self.config.ny,
                self.config.nz,
                &self.config.passive_scalar,
                &sboxes,
                nu_lb,
            );
        }
    }

    pub(super) fn apply_internal_flow_sample(
        &mut self,
        step: u64,
        raw: TotalReduceRaw,
    ) -> InternalFlowTelemetry {
        let dx_m = Self::internal_dx_m_from_config(&self.config);
        let c_u = f64::from(self.config.u_phys.max(0.05)) / f64::from(self.config.u_lb.max(1.0e-4));
        let rho_phys = self.config.fluid.density_kg_m3.max(1.0e-12);
        let nu_phys = self.config.fluid.kinematic_viscosity_m2_s();
        let c_p = rho_phys * c_u * c_u;

        let fan_rho_mean = if raw.fan_p_cell_count > 0 {
            f64::from(raw.fan_rho_sum) / f64::from(raw.fan_p_cell_count)
        } else {
            1.0
        };
        let amb_rho_mean = if raw.amb_cell_count > 0 {
            f64::from(raw.amb_rho_sum) / f64::from(raw.amb_cell_count)
        } else {
            1.0
        };
        let delta_p_pa = ((fan_rho_mean - amb_rho_mean) / 3.0) * c_p;
        let q_m3s = f64::from(raw.fan_u_sum) * c_u * dx_m * dx_m;
        let flow_cfm = m3s_to_cfm(q_m3s);
        let mass_flow_kg_s = q_m3s * rho_phys;

        let n_ports = self.config.internal_flow.ports.len().min(MAX_FAN_PORTS);
        let has_intake = self
            .config
            .internal_flow
            .ports
            .iter()
            .take(n_ports)
            .any(|p| p.enabled && p.role == FanPortRole::Intake);
        let has_exhaust = self
            .config
            .internal_flow
            .ports
            .iter()
            .take(n_ports)
            .any(|p| p.enabled && p.role == FanPortRole::Exhaust);
        let has_both_roles = has_intake && has_exhaust;

        let q_max_total: f64 = self
            .config
            .internal_flow
            .ports
            .iter()
            .take(n_ports)
            .filter(|p| p.enabled && !(has_both_roles && p.role == FanPortRole::Exhaust))
            .map(|p| p.fan.q_max_cfm_at_pwm(p.pwm_pct))
            .sum();
        let p_max_max: f64 = self
            .config
            .internal_flow
            .ports
            .iter()
            .take(n_ports)
            .filter(|p| p.enabled)
            .map(|p| p.fan.p_max_pa_at_pwm_density(p.pwm_pct, rho_phys))
            .fold(0.0_f64, f64::max);
        let flow_pct_qmax = if q_max_total > 1.0e-9 {
            (flow_cfm / q_max_total) * 100.0
        } else {
            0.0
        };

        let mean_fan_vel_ms = if raw.fan_cell_count > 0 {
            (f64::from(raw.fan_u_sum) / f64::from(raw.fan_cell_count)) * c_u
        } else {
            0.0
        };
        let mean_exit_vel_ms = if raw.jet_cell_count > 0 {
            (f64::from(raw.jet_u_sum) / f64::from(raw.jet_cell_count)) * c_u
        } else {
            mean_fan_vel_ms
        };
        let peak_exit_vel_ms = f64::from(raw.peak_u_lb).max(0.0) * c_u;

        let active_ports: usize = self
            .config
            .internal_flow
            .ports
            .iter()
            .take(n_ports)
            .filter(|p| p.enabled)
            .count();
        let mean_dh_m = if active_ports > 0 {
            self.config
                .internal_flow
                .ports
                .iter()
                .take(n_ports)
                .filter(|p| p.enabled)
                .map(|p| p.fan.shape.hydraulic_diameter_m())
                .sum::<f64>()
                / (active_ports as f64)
        } else {
            f64::from(self.config.l_phys)
        };
        let channel_re = mean_exit_vel_ms.abs().max(mean_fan_vel_ms.abs()) * mean_dh_m / nu_phys;

        if step >= self.fan_next_pq_step && n_ports > 0 && raw.fan_cell_count > 0 {
            let gamma = f64::from(self.config.internal_flow.pq_relaxation.clamp(0.05, 0.45));
            let dt_steps = (step - self.fan_ramp_start).clamp(6, 15) as u32;
            let cur_u: Vec<f32> = (0..n_ports)
                .map(|i| self.current_port_blended_u(i))
                .collect();
            let cur_rho: Vec<f32> = (0..n_ports)
                .map(|i| self.current_port_blended_rho_op(i))
                .collect();
            self.port_prev_u_lb = cur_u.clone();
            self.port_prev_rho_op = cur_rho.clone();

            let mut area_u_intake = 0.0_f64;
            let mut area_u_exhaust = 0.0_f64;
            for (i, port) in self
                .config
                .internal_flow
                .ports
                .iter()
                .take(n_ports)
                .enumerate()
            {
                if !port.enabled {
                    continue;
                }
                let term = f64::from(self.port_cell_counts.get(i).copied().unwrap_or(0))
                    * f64::from(cur_u[i].max(1.0e-5));
                match port.role {
                    FanPortRole::Intake => area_u_intake += term,
                    FanPortRole::Exhaust => area_u_exhaust += term,
                }
            }

            let mut any_rho_clamped = false;
            let mut clamp_sample = (0usize, 1.0_f64, 1.0_f32);
            let mut any_liquid_rho_dev = false;
            let mut liquid_rho_sample = 1.0_f32;

            for (i, port) in self
                .config
                .internal_flow
                .ports
                .iter_mut()
                .take(n_ports)
                .enumerate()
            {
                let cnt = self.port_cell_counts.get(i).copied().unwrap_or(0);
                if !port.enabled || cnt == 0 {
                    port.u_fan_lb = 0.0;
                    port.rho_op_lb = 1.0;
                    continue;
                }
                let a_grid_m2 = f64::from(cnt) * dx_m * dx_m;
                let total_role_area_u = match port.role {
                    FanPortRole::Intake => area_u_intake,
                    FanPortRole::Exhaust => area_u_exhaust,
                };
                let share = if total_role_area_u > 1.0e-9 {
                    (f64::from(cnt) * f64::from(cur_u[i].max(1.0e-5))) / total_role_area_u
                } else {
                    1.0
                };
                let q_i_cfm = (flow_cfm * share).max(0.0);
                let p_fan_i = port
                    .fan
                    .pressure_at_flow_pa_density(q_i_cfm, port.pwm_pct, rho_phys);
                let role_dp = if has_both_roles {
                    0.5 * delta_p_pa
                } else {
                    delta_p_pa
                };
                let raw_target_rho = if port.role == FanPortRole::Exhaust && port.has_suction {
                    amb_rho_mean
                } else {
                    amb_rho_mean + 3.0 * p_fan_i / c_p
                };
                let rho_target_i = raw_target_rho.clamp(0.95, 1.08);
                // Zero-lag instantaneous characteristic impedance update guarantees passive acoustic damping (R = 0)
                let e_p = p_fan_i - role_dp;
                let du_char = 3.0_f64.sqrt() * e_p / c_p;
                let du_step = (gamma * du_char).clamp(-0.0015, 0.0015);
                let q_cap_m3s = cfm_to_m3s(1.05 * port.fan.q_max_cfm_at_pwm(port.pwm_pct));
                let u_cap_lb = (q_cap_m3s / (a_grid_m2 * c_u)).clamp(0.002, 0.095) as f32;
                let next_u = (cur_u[i] + du_step as f32).clamp(0.0002, u_cap_lb);
                let raw_next_rho =
                    f64::from(cur_rho[i]) + gamma * (rho_target_i - f64::from(cur_rho[i]));
                let next_rho = raw_next_rho.clamp(0.95, 1.08) as f32;
                if raw_target_rho < 0.95
                    || raw_target_rho > 1.08
                    || raw_next_rho < 0.95
                    || raw_next_rho > 1.08
                {
                    if !any_rho_clamped {
                        clamp_sample = (i, raw_target_rho, next_rho);
                    }
                    any_rho_clamped = true;
                }
                if (next_rho - 1.0).abs() > 0.05 {
                    if !any_liquid_rho_dev {
                        liquid_rho_sample = next_rho;
                    }
                    any_liquid_rho_dev = true;
                }
                port.u_fan_lb = next_u;
                port.rho_op_lb = next_rho;
            }
            self.fan_ramp_start = step;
            self.fan_ramp_len = dt_steps;
            self.fan_next_pq_step = step + u64::from(dt_steps);
            self.upload_fan_ports();

            if any_rho_clamped && !self.warned_rho_clamp {
                log::warn!(
                    "Fan port {} operating density clamped to [0.95, 1.08] (raw_target_rho_lb={:.4}, clamped_rho_lb={:.4}); reduce fan P-Q dP/c_p or increase u_lb to maintain weakly-compressible LBM accuracy.",
                    clamp_sample.0,
                    clamp_sample.1,
                    clamp_sample.2
                );
                self.warned_rho_clamp = true;
            }
            if self.config.fluid.is_liquid
                && !self.warned_liquid_compressibility
                && (any_liquid_rho_dev
                    || (fan_rho_mean - 1.0).abs() > 0.05
                    || (amb_rho_mean - 1.0).abs() > 0.05)
            {
                log::warn!(
                    "Liquid fluid `{}` exceeds +/-5% weakly-compressible LBM density excursion (port_rho_lb={:.4}, fan_rho_mean={:.4}, amb_rho_mean={:.4}); cavitation/two-phase compressibility is not modeled.",
                    self.config.fluid.name,
                    liquid_rho_sample,
                    fan_rho_mean,
                    amb_rho_mean
                );
                self.warned_liquid_compressibility = true;
            }
        }

        let telem = InternalFlowTelemetry {
            step,
            flow_cfm,
            flow_m3h: cfm_to_m3h(flow_cfm),
            flow_lpm: cfm_to_lpm(flow_cfm),
            mass_flow_kg_s,
            flow_pct_qmax,
            delta_p_pa,
            delta_p_mmh2o: pa_to_mmh2o(delta_p_pa),
            mean_exit_vel_ms,
            peak_exit_vel_ms,
            channel_re,
            operating_u_lb: f64::from(self.reference_velocity_lb()),
            fan_rho_mean,
            ambient_rho_mean: amb_rho_mean,
            fan_q_max_cfm: q_max_total,
            fan_p_max_pa: p_max_max,
        };
        self.last_internal_telemetry = Some(telem);
        telem
    }

    pub fn set_u_phys(&mut self, u_phys: f32) {
        if !u_phys.is_finite() || u_phys <= 0.0 {
            return;
        }
        let elapsed = self.step_count.saturating_sub(self.ramp_start_step);
        let t_norm = (elapsed as f32 / self.ramp_steps.max(1) as f32).min(1.0);
        let blend = 0.5 * (1.0 - (std::f32::consts::PI * t_norm).cos());
        let current_u = self.u_prev_lb + (self.config.u_lb - self.u_prev_lb) * blend;
        self.u_prev_lb = current_u;
        self.ramp_start_step = self.step_count;
        self.config.u_phys = u_phys.clamp(0.1, 150.0);
    }

    /// Updates target lattice velocity `u_lb` mid-run with a smooth cosine ramp.
    pub fn set_u_lb(&mut self, u_lb: f32) {
        if !u_lb.is_finite() || u_lb <= 0.0 {
            return;
        }
        let elapsed = self.step_count.saturating_sub(self.ramp_start_step);
        let t_norm = (elapsed as f32 / self.ramp_steps.max(1) as f32).min(1.0);
        let blend = 0.5 * (1.0 - (std::f32::consts::PI * t_norm).cos());
        let current_u = self.u_prev_lb + (self.config.u_lb - self.u_prev_lb) * blend;
        self.u_prev_lb = current_u;
        self.ramp_start_step = self.step_count;
        self.ramp_steps = (4 * self.config.nx).clamp(300, 1200);
        self.config.u_lb = u_lb.clamp(0.002, 0.12);
    }

    /// Uploads a custom macroscopic `(rho, vel)` equilibrium initialization (e.g., Taylor–Green Vortex)
    /// and resets step counter to 0 (even AA parity).
    pub fn set_initial_fields(&mut self, rho: &[f32], vel: &[[f32; 3]]) -> Result<(), GpuError> {
        let n = (self.config.nx as usize) * (self.config.ny as usize) * (self.config.nz as usize);
        if rho.len() != n || vel.len() != n {
            return Err(GpuError::Validation(
                "set_initial_fields lengths must match grid size".to_string(),
            ));
        }
        self.flush_pending_readback();

        let mut macro_init = Vec::with_capacity(n);
        let mut mass = 0.0_f64;
        for i in 0..n {
            let r = rho[i].max(0.1);
            let v = vel[i];
            macro_init.push([v[0], v[1], v[2], r]);
            mass += f64::from(r);
        }
        self.initial_mass = mass;
        self.step_count = 0;
        self.ramp_start_step = 0;
        self.u_prev_lb = self.config.u_lb;

        match &mut self.backend {
            SolverBackend::Aa(aa) => {
                let f_init = if aa.is_f16 {
                    let w32: [f32; 19] = std::array::from_fn(|q| D3Q19_W[q] as f32);
                    let mut out = vec![0_u16; (19 * n).div_ceil(2) * 2];
                    for i in 0..n {
                        let r = f64::from(rho[i].max(0.1));
                        let u = [
                            f64::from(vel[i][0]),
                            f64::from(vel[i][1]),
                            f64::from(vel[i][2]),
                        ];
                        for q in 0..19 {
                            out[q * n + i] = f32_to_f16_bits(d3q19_feq(q, r, u) as f32 - w32[q]);
                        }
                    }
                    InitPopBuf::F16(out)
                } else {
                    let mut out = vec![0.0_f32; 19 * n];
                    for i in 0..n {
                        let r = f64::from(rho[i].max(0.1));
                        let u = [
                            f64::from(vel[i][0]),
                            f64::from(vel[i][1]),
                            f64::from(vel[i][2]),
                        ];
                        for q in 0..19 {
                            out[q * n + i] = d3q19_feq(q, r, u) as f32;
                        }
                    }
                    InitPopBuf::F32(out)
                };
                let (bytes_a, bytes_b) = f_init.as_split_bytes(n);
                self.gpu.queue.write_buffer(&aa.f_buf_a, 0, bytes_a);
                self.gpu.queue.write_buffer(&aa.f_buf_b, 0, bytes_b);
                if let Some([va, vb]) = &aa.vel_buffers {
                    let vel_init: Vec<[u32; 2]> = macro_init
                        .iter()
                        .map(|m| [pack_2xf16(m[0], m[1]), pack_2xf16(m[2], 0.0)])
                        .collect();
                    let raw = bytemuck::cast_slice(&vel_init);
                    self.gpu.queue.write_buffer(va, 0, raw);
                    self.gpu.queue.write_buffer(vb, 0, raw);
                }
            }
            SolverBackend::PackedF16(pf) => {
                let mut f_packed = vec![0_u32; 10 * n];
                let pairs_a = [1usize, 3, 5, 7, 8, 11, 12, 15, 16];
                let pairs_b = [2usize, 4, 6, 10, 9, 14, 13, 18, 17];
                let w32: [f32; 19] = std::array::from_fn(|q| D3Q19_W[q] as f32);
                for i in 0..n {
                    let r = f64::from(rho[i].max(0.1));
                    let u = [
                        f64::from(vel[i][0]),
                        f64::from(vel[i][1]),
                        f64::from(vel[i][2]),
                    ];
                    let vals: [f32; 19] = std::array::from_fn(|q| d3q19_feq(q, r, u) as f32);
                    f_packed[i] = pack_2xf16(vals[0] - w32[0], 0.0);
                    for p in 0..9 {
                        f_packed[(p + 1) * n + i] = pack_2xf16(
                            vals[pairs_a[p]] - w32[pairs_a[p]],
                            vals[pairs_b[p]] - w32[pairs_b[p]],
                        );
                    }
                }
                let raw = bytemuck::cast_slice(&f_packed);
                self.gpu.queue.write_buffer(&pf.f_buffers[0], 0, raw);
                self.gpu.queue.write_buffer(&pf.f_buffers[1], 0, raw);
                pf.ping_pong = false;
            }
        }
        self.gpu
            .queue
            .write_buffer(&self.macro_buffer, 0, bytemuck::cast_slice(&macro_init));
        Ok(())
    }

    /// Reads raw population buffer on native targets (used in GPU-vs-CPU exact parity tests).
    #[cfg(not(target_arch = "wasm32"))]
    pub fn read_f_buffer_f32(&self) -> Result<Vec<f32>, GpuError> {
        let SolverBackend::Aa(aa) = &self.backend else {
            return Err(GpuError::Validation(
                "read_f_buffer_f32 requires AA backend".to_string(),
            ));
        };
        if aa.is_f16 {
            return Err(GpuError::Validation(
                "read_f_buffer_f32 requires f32 precision".to_string(),
            ));
        }
        let n = (self.config.nx as usize) * (self.config.ny as usize) * (self.config.nz as usize);
        let bytes_a = (10 * n * std::mem::size_of::<f32>()) as u64;
        let bytes_b = (9 * n * std::mem::size_of::<f32>()) as u64;
        let bytes = bytes_a + bytes_b;
        let staging = self.gpu.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("d3q19-f-staging"),
            size: bytes,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut encoder = self
            .gpu
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("d3q19-f-read"),
            });
        encoder.copy_buffer_to_buffer(&aa.f_buf_a, 0, &staging, 0, bytes_a);
        encoder.copy_buffer_to_buffer(&aa.f_buf_b, 0, &staging, bytes_a, bytes_b);
        self.gpu.queue.submit(Some(encoder.finish()));
        self.gpu.read_buffer_blocking(&staging, 19 * n)
    }

    pub(super) fn flush_pending_readback(&mut self) {
        if let Some((_, slot, rx)) = self.pending_force_rx.take() {
            #[cfg(not(target_arch = "wasm32"))]
            {
                let _ = self.gpu.device.poll(wgpu::PollType::Wait {
                    submission_index: None,
                    timeout: None,
                });
                if let Ok(Ok(())) = rx.recv() {
                    self.force_staging[slot].unmap();
                }
                self.staging_mapped[slot] = false;
            }
            #[cfg(target_arch = "wasm32")]
            {
                if let Ok(Ok(())) = rx.try_recv() {
                    self.force_staging[slot].unmap();
                    self.staging_mapped[slot] = false;
                }
            }
        }
    }

    pub fn reset_with_sdf(
        &mut self,
        sdf: &[f32],
        char_length_lb: f32,
        frontal_area_lb: f64,
        planform_area_lb: f64,
    ) -> Result<(), GpuError> {
        let n = (self.config.nx as usize) * (self.config.ny as usize) * (self.config.nz as usize);
        if sdf.len() != n {
            return Err(GpuError::Validation(format!(
                "reset_with_sdf length {} != expected {n}",
                sdf.len()
            )));
        }
        if !sdf.iter().all(|v| v.is_finite()) {
            return Err(GpuError::Validation(
                "reset_with_sdf received NaN/Inf in SDF".to_string(),
            ));
        }

        self.flush_pending_readback();
        if char_length_lb.is_finite() {
            self.config.char_length_lb = char_length_lb.max(2.0);
        }
        if frontal_area_lb.is_finite() {
            self.config.frontal_area_lb = frontal_area_lb.max(1.0);
        }
        if planform_area_lb.is_finite() {
            self.config.planform_area_lb = planform_area_lb.max(1.0);
        }

        let mut macro_init = vec![[0.0_f32; 4]; n];
        let mut fluid_count = 0usize;

        self.port_cell_counts = Self::count_port_open_cells(&self.config, sdf);
        Self::seed_internal_port_velocities(&mut self.config, &self.port_cell_counts);
        self.port_prev_u_lb =
            vec![0.0_f32; self.config.internal_flow.ports.len().min(MAX_FAN_PORTS)];
        self.port_prev_rho_op =
            vec![1.0_f32; self.config.internal_flow.ports.len().min(MAX_FAN_PORTS)];
        self.fan_ramp_start = 0;
        self.fan_ramp_len = 24;
        self.fan_next_pq_step = 20;
        self.last_internal_telemetry = None;
        self.inlet_open_cells = Self::count_inlet_open_cells(&self.config, sdf);
        self.upload_fan_ports();
        self.upload_zones_uniform();

        let u_init_lb = if matches!(self.config.duct_bc.inlet, DuctInletMode::MassFlow { .. }) {
            self.zones_uniform.inlet_u_lb
        } else {
            self.config.u_lb
        };
        let u_rest: [f32; 19] = std::array::from_fn(|q| d3q19_feq(q, 1.0, [0.0, 0.0, 0.0]) as f32);
        let u_free: [f32; 19] =
            std::array::from_fn(|q| d3q19_feq(q, 1.0, [f64::from(u_init_lb), 0.0, 0.0]) as f32);
        let rest_start = self.config.x_periodic
            || self.config.simulation_mode == SimulationMode::InternalFlow
            || matches!(self.config.duct_bc.inlet, DuctInletMode::Pressure { .. })
            || self.config.top_wall_velocity.iter().any(|&v| v.abs() > 0.0);

        self.gpu
            .queue
            .write_buffer(&self.sdf_buffer, 0, bytemuck::cast_slice(sdf));

        match &mut self.backend {
            SolverBackend::Aa(aa) => {
                let f_init = if aa.is_f16 {
                    let w32: [f32; 19] = std::array::from_fn(|q| D3Q19_W[q] as f32);
                    let mut out = vec![0_u16; (19 * n).div_ceil(2) * 2];
                    for (idx, &d) in sdf.iter().enumerate() {
                        if d < 0.0 {
                            macro_init[idx] = [0.0, 0.0, 0.0, 1.0];
                        } else {
                            fluid_count += 1;
                            let ux = if rest_start {
                                0.0
                            } else if d >= 2.0 {
                                u_init_lb
                            } else {
                                u_init_lb * (d / 2.0).clamp(0.0, 1.0)
                            };
                            macro_init[idx] = [ux, 0.0, 0.0, 1.0];
                            for q in 0..19 {
                                let v = if rest_start {
                                    u_rest[q]
                                } else if d >= 2.0 {
                                    u_free[q]
                                } else {
                                    d3q19_feq(q, 1.0, [f64::from(ux), 0.0, 0.0]) as f32
                                };
                                out[q * n + idx] = f32_to_f16_bits(v - w32[q]);
                            }
                        }
                    }
                    InitPopBuf::F16(out)
                } else {
                    let mut out = vec![0.0_f32; 19 * n];
                    for (idx, &d) in sdf.iter().enumerate() {
                        if d < 0.0 {
                            macro_init[idx] = [0.0, 0.0, 0.0, 1.0];
                            for q in 0..19 {
                                out[q * n + idx] = u_rest[q];
                            }
                        } else {
                            fluid_count += 1;
                            let ux = if rest_start {
                                0.0
                            } else if d >= 2.0 {
                                u_init_lb
                            } else {
                                u_init_lb * (d / 2.0).clamp(0.0, 1.0)
                            };
                            macro_init[idx] = [ux, 0.0, 0.0, 1.0];
                            for q in 0..19 {
                                out[q * n + idx] = if rest_start {
                                    u_rest[q]
                                } else if d >= 2.0 {
                                    u_free[q]
                                } else {
                                    d3q19_feq(q, 1.0, [f64::from(ux), 0.0, 0.0]) as f32
                                };
                            }
                        }
                    }
                    InitPopBuf::F32(out)
                };
                let (bytes_a, bytes_b) = f_init.as_split_bytes(n);
                self.gpu.queue.write_buffer(&aa.f_buf_a, 0, bytes_a);
                self.gpu.queue.write_buffer(&aa.f_buf_b, 0, bytes_b);

                let needs_vel = matches!(
                    self.config.effective_turbulence(),
                    TurbulenceModel::Wale | TurbulenceModel::WaleWallModeled
                );
                let mut need_rebuild_bg = false;
                if needs_vel && aa.vel_buffers.is_none() {
                    self.gpu.ensure_storage_binding_fits((n * 8) as u64)?;
                    let vel_init: Vec<[u32; 2]> = macro_init
                        .iter()
                        .map(|m| [pack_2xf16(m[0], m[1]), pack_2xf16(m[2], 0.0)])
                        .collect();
                    let va =
                        self.gpu
                            .device
                            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                                label: Some("d3q19-vel-a"),
                                contents: bytemuck::cast_slice(&vel_init),
                                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                            });
                    let vb =
                        self.gpu
                            .device
                            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                                label: Some("d3q19-vel-b"),
                                contents: bytemuck::cast_slice(&vel_init),
                                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                            });
                    aa.vel_buffers = Some([va, vb]);
                    self.vram_bytes += 2 * (n * 8) as u64;
                    need_rebuild_bg = true;
                } else if let Some([va, vb]) = &aa.vel_buffers {
                    let vel_init: Vec<[u32; 2]> = macro_init
                        .iter()
                        .map(|m| [pack_2xf16(m[0], m[1]), pack_2xf16(m[2], 0.0)])
                        .collect();
                    let raw = bytemuck::cast_slice(&vel_init);
                    self.gpu.queue.write_buffer(va, 0, raw);
                    self.gpu.queue.write_buffer(vb, 0, raw);
                }

                let tiles = Self::build_active_tiles(&self.config, sdf);
                let links = Self::build_boundary_links(&self.config, sdf);
                aa.num_active_tiles = tiles.len() as u32;
                aa.num_boundary_links = links.len() as u32;
                aa.num_boundary_wgs = aa.num_boundary_links.div_ceil(64);
                aa.active_body_ids = vec![1];
                let num_macro_wgs = (n as u32).div_ceil(64);
                self.num_partials = (aa.num_boundary_wgs + num_macro_wgs).max(1);

                if tiles.len() > aa.active_tiles_cap {
                    aa.active_tiles_cap = tiles.len();
                    aa.active_tiles_buffer =
                        self.gpu
                            .device
                            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                                label: Some("d3q19-active-tiles"),
                                contents: bytemuck::cast_slice(&tiles),
                                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                            });
                    need_rebuild_bg = true;
                } else {
                    self.gpu.queue.write_buffer(
                        &aa.active_tiles_buffer,
                        0,
                        bytemuck::cast_slice(&tiles),
                    );
                }

                if links.len() > aa.links_cap {
                    aa.links_cap = links.len();
                    aa.links_buffer =
                        self.gpu
                            .device
                            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                                label: Some("d3q19-boundary-links"),
                                contents: bytemuck::cast_slice(&links),
                                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                            });
                    aa.bouzidi_vals_buffer =
                        self.gpu.device.create_buffer(&wgpu::BufferDescriptor {
                            label: Some("d3q19-bouzidi-vals"),
                            size: (aa.links_cap * std::mem::size_of::<f32>()) as u64,
                            usage: wgpu::BufferUsages::STORAGE,
                            mapped_at_creation: false,
                        });
                    need_rebuild_bg = true;
                } else if !links.is_empty() {
                    self.gpu
                        .queue
                        .write_buffer(&aa.links_buffer, 0, bytemuck::cast_slice(&links));
                }

                if self.num_partials > self.partial_cap {
                    self.partial_cap = self.num_partials;
                    let partial_bytes = (self.partial_cap as usize
                        * std::mem::size_of::<PartialReduceRaw>())
                        as u64;
                    self.partial_reduce_buffer =
                        self.gpu.device.create_buffer(&wgpu::BufferDescriptor {
                            label: Some("d3q19-partial-reduce"),
                            size: partial_bytes,
                            usage: wgpu::BufferUsages::STORAGE,
                            mapped_at_creation: false,
                        });
                    self.reduce_bind_group =
                        self.gpu
                            .device
                            .create_bind_group(&wgpu::BindGroupDescriptor {
                                label: Some("force-reduce-bg"),
                                layout: &self.reduce_bgl,
                                entries: &[
                                    wgpu::BindGroupEntry {
                                        binding: 0,
                                        resource: self.partial_reduce_buffer.as_entire_binding(),
                                    },
                                    wgpu::BindGroupEntry {
                                        binding: 1,
                                        resource: self.total_reduce_buffer.as_entire_binding(),
                                    },
                                ],
                            });
                    need_rebuild_bg = true;
                }
                if need_rebuild_bg {
                    aa.step_bgs = Self::build_aa_step_bgs(
                        &self.gpu.device,
                        &aa.step_bgl,
                        &aa.uniform_buffer,
                        &aa.f_buf_a,
                        &aa.f_buf_b,
                        &self.sdf_buffer,
                        &self.macro_buffer,
                        &aa.active_tiles_buffer,
                        aa.vel_buffers.as_ref(),
                        &aa.dummy_vel_buffers,
                        &self.partial_reduce_buffer,
                        &aa.fan_ports_buffer,
                        &aa.zones_buffer,
                    );
                    aa.boundary_bgs = Self::build_aa_boundary_bgs(
                        &self.gpu.device,
                        &aa.boundary_bgl,
                        &aa.uniform_buffer,
                        &aa.f_buf_a,
                        &aa.f_buf_b,
                        &aa.links_buffer,
                        &aa.bouzidi_vals_buffer,
                        &self.partial_reduce_buffer,
                        aa.vel_buffers.as_ref(),
                        &aa.dummy_vel_buffers,
                        &self.sdf_buffer,
                    );
                }

                let total_init = TotalReduceRaw {
                    num_partials: self.num_partials,
                    ..TotalReduceRaw::zeroed()
                };
                self.gpu.queue.write_buffer(
                    &self.total_reduce_buffer,
                    0,
                    bytemuck::bytes_of(&total_init),
                );
            }
            SolverBackend::PackedF16(pf) => {
                let mut f_packed = vec![0_u32; 10 * n];
                let pairs_a = [1usize, 3, 5, 7, 8, 11, 12, 15, 16];
                let pairs_b = [2usize, 4, 6, 10, 9, 14, 13, 18, 17];
                let w32: [f32; 19] = std::array::from_fn(|q| D3Q19_W[q] as f32);
                for (idx, &d) in sdf.iter().enumerate() {
                    if d < 0.0 {
                        macro_init[idx] = [0.0, 0.0, 0.0, 1.0];
                    } else {
                        fluid_count += 1;
                        let ux = if d >= 2.0 {
                            self.config.u_lb
                        } else {
                            self.config.u_lb * (d / 2.0).clamp(0.0, 1.0)
                        };
                        macro_init[idx] = [ux, 0.0, 0.0, 1.0];
                        let u_vals: [f32; 19] = std::array::from_fn(|q| {
                            d3q19_feq(q, 1.0, [f64::from(ux), 0.0, 0.0]) as f32
                        });
                        f_packed[idx] = pack_2xf16(u_vals[0] - w32[0], 0.0);
                        for p in 0..9 {
                            f_packed[(p + 1) * n + idx] = pack_2xf16(
                                u_vals[pairs_a[p]] - w32[pairs_a[p]],
                                u_vals[pairs_b[p]] - w32[pairs_b[p]],
                            );
                        }
                    }
                }
                let raw = bytemuck::cast_slice(&f_packed);
                self.gpu.queue.write_buffer(&pf.f_buffers[0], 0, raw);
                self.gpu.queue.write_buffer(&pf.f_buffers[1], 0, raw);
                pf.ping_pong = false;
            }
        }

        self.initial_mass = fluid_count as f64;
        self.step_count = 0;
        self.ramp_start_step = 0;
        self.u_prev_lb = self.config.u_lb;
        self.gpu
            .queue
            .write_buffer(&self.macro_buffer, 0, bytemuck::cast_slice(&macro_init));
        self.reset_passive_scalar();
        Ok(())
    }

    pub fn step_in_encoder(
        &mut self,
        encoder: &mut wgpu::CommandEncoder,
        steps: u32,
        reduce_forces: bool,
    ) {
        if steps == 0 {
            return;
        }
        if matches!(self.backend, SolverBackend::PackedF16(_)) {
            if let SolverBackend::PackedF16(pf) = &mut self.backend {
                pf.step_in_encoder(
                    &self.gpu,
                    &self.config,
                    &mut self.step_count,
                    self.ramp_start_step,
                    self.ramp_steps,
                    self.u_prev_lb,
                    encoder,
                    &self.reduce_pipeline,
                    &self.reduce_bind_group,
                    steps,
                    reduce_forces,
                );
            }
            if self.config.passive_scalar.enabled {
                if let Some(ps) = &mut self.passive_scalar {
                    for _ in 0..steps {
                        ps.step_in_encoder(encoder, self.config.nx, self.config.ny, self.config.nz);
                    }
                }
            }
            return;
        }

        self.write_aa_uniform_slots(steps, reduce_forces);
        {
            let SolverBackend::Aa(aa) = &self.backend else {
                return;
            };

            let dispatch_tiles = dispatch_2d_for_wgs(aa.num_active_tiles);
            let dispatch_bnd = dispatch_2d_for_wgs(aa.num_boundary_wgs);
            let n_cells = (self.config.nx * self.config.ny * self.config.nz).max(1);
            let dispatch_macro = dispatch_2d_for_wgs(n_cells.div_ceil(64));

            let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("d3q19-aa-pass"),
                timestamp_writes: None,
            });

            for i in 0..steps {
                let parity = (self.step_count & 1) as u32;
                let is_last = i + 1 == steps;
                let slot_idx = if i < 60 {
                    i
                } else if is_last {
                    62 + parity
                } else {
                    60 + parity
                };
                let dyn_off = slot_idx * 256;
                let vel_slot = parity as usize;

                if aa.num_boundary_links > 0 {
                    cpass.set_pipeline(&aa.boundary_pre_pipeline);
                    cpass.set_bind_group(0, &aa.boundary_bgs[vel_slot], &[dyn_off]);
                    cpass.dispatch_workgroups(dispatch_bnd.0, dispatch_bnd.1, 1);

                    cpass.set_pipeline(&aa.boundary_apply_pipeline);
                    cpass.set_bind_group(0, &aa.boundary_bgs[vel_slot], &[dyn_off]);
                    cpass.dispatch_workgroups(dispatch_bnd.0, dispatch_bnd.1, 1);
                }

                if let Some(fi) = &self.force_inject {
                    let fi_off = (parity * 2) * 256;
                    cpass.set_pipeline(&fi.pipeline);
                    cpass.set_bind_group(0, &fi.bind_group, &[fi_off]);
                    cpass.dispatch_workgroups(dispatch_macro.0, dispatch_macro.1, 1);
                }

                if parity == 0 {
                    cpass.set_pipeline(&aa.even_pipeline);
                } else {
                    cpass.set_pipeline(&aa.odd_pipeline);
                }
                cpass.set_bind_group(0, &aa.step_bgs[vel_slot], &[dyn_off]);
                cpass.dispatch_workgroups(dispatch_tiles.0, dispatch_tiles.1, 1);

                if let Some(fi) = &self.force_inject {
                    let fi_off = (parity * 2 + 1) * 256;
                    cpass.set_pipeline(&fi.pipeline);
                    cpass.set_bind_group(0, &fi.bind_group, &[fi_off]);
                    cpass.dispatch_workgroups(dispatch_macro.0, dispatch_macro.1, 1);
                }

                if reduce_forces && is_last {
                    cpass.set_pipeline(&aa.macro_stats_pipeline);
                    cpass.set_bind_group(0, &aa.step_bgs[vel_slot], &[dyn_off]);
                    cpass.dispatch_workgroups(dispatch_macro.0, dispatch_macro.1, 1);

                    cpass.set_pipeline(&self.reduce_pipeline);
                    cpass.set_bind_group(0, &self.reduce_bind_group, &[]);
                    cpass.dispatch_workgroups(1, 1, 1);
                }

                self.step_count += 1;
            }
        }

        if self.config.passive_scalar.enabled {
            if let Some(ps) = &mut self.passive_scalar {
                for _ in 0..steps {
                    ps.step_in_encoder(encoder, self.config.nx, self.config.ny, self.config.nz);
                }
            }
        }
    }

    /// Encodes exactly one AA D3Q19 step (boundary + optional pre-force + collide/stream + optional post-force)
    /// into `encoder` using the pre-uploaded coupled uniform slots `60`/`61` (see [`Self::prepare_coupled_uniforms`]).
    pub fn encode_coupled_step(&mut self, encoder: &mut wgpu::CommandEncoder) {
        let SolverBackend::Aa(aa) = &self.backend else {
            return;
        };
        let dispatch_tiles = dispatch_2d_for_wgs(aa.num_active_tiles);
        let dispatch_bnd = dispatch_2d_for_wgs(aa.num_boundary_wgs);
        let n_cells = (self.config.nx * self.config.ny * self.config.nz).max(1);
        let dispatch_macro = dispatch_2d_for_wgs(n_cells.div_ceil(64));

        let parity = (self.step_count & 1) as u32;
        let dyn_off = (60 + parity) * 256;
        let vel_slot = parity as usize;

        {
            let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("d3q19-aa-coupled-step"),
                timestamp_writes: None,
            });
            if aa.num_boundary_links > 0 {
                cpass.set_pipeline(&aa.boundary_pre_pipeline);
                cpass.set_bind_group(0, &aa.boundary_bgs[vel_slot], &[dyn_off]);
                cpass.dispatch_workgroups(dispatch_bnd.0, dispatch_bnd.1, 1);

                cpass.set_pipeline(&aa.boundary_apply_pipeline);
                cpass.set_bind_group(0, &aa.boundary_bgs[vel_slot], &[dyn_off]);
                cpass.dispatch_workgroups(dispatch_bnd.0, dispatch_bnd.1, 1);
            }
            if let Some(fi) = &self.force_inject {
                let fi_off = (parity * 2) * 256;
                cpass.set_pipeline(&fi.pipeline);
                cpass.set_bind_group(0, &fi.bind_group, &[fi_off]);
                cpass.dispatch_workgroups(dispatch_macro.0, dispatch_macro.1, 1);
            }
            if parity == 0 {
                cpass.set_pipeline(&aa.even_pipeline);
            } else {
                cpass.set_pipeline(&aa.odd_pipeline);
            }
            cpass.set_bind_group(0, &aa.step_bgs[vel_slot], &[dyn_off]);
            cpass.dispatch_workgroups(dispatch_tiles.0, dispatch_tiles.1, 1);

            if let Some(fi) = &self.force_inject {
                let fi_off = (parity * 2 + 1) * 256;
                cpass.set_pipeline(&fi.pipeline);
                cpass.set_bind_group(0, &fi.bind_group, &[fi_off]);
                cpass.dispatch_workgroups(dispatch_macro.0, dispatch_macro.1, 1);
            }
        }
        self.step_count += 1;
    }

    /// Returns the sorted list of unique solid `body_id`s currently present in the boundary links.
    #[must_use]
    pub fn active_body_ids(&self) -> &[u16] {
        match &self.backend {
            SolverBackend::Aa(aa) => &aa.active_body_ids,
            SolverBackend::PackedF16(_) => &[],
        }
    }

    /// Assigns per-cell solid `body_id` tags (`0` = fluid, `1..=65535` = solid part ID) to the
    /// sparse boundary link table so GPU Momentum Exchange Method (MEM) can reduce 6-DoF
    /// forces and right-hand moments independently per part without allocating extra GPU buffers.
    pub fn set_body_ids(&mut self, body_ids: &[u16], sdf: &[f32]) -> Result<(), GpuError> {
        let n = (self.config.nx as usize) * (self.config.ny as usize) * (self.config.nz as usize);
        if body_ids.len() != n || sdf.len() != n {
            return Err(GpuError::Validation(format!(
                "set_body_ids lengths ({}, {}) must match grid size {}",
                body_ids.len(),
                sdf.len(),
                n
            )));
        }
        let links = Self::build_boundary_links_with_bodies(&self.config, sdf, Some(body_ids));
        let mut unique_ids: Vec<u16> = links.iter().map(|l| l.body_id as u16).collect();
        unique_ids.sort_unstable();
        unique_ids.dedup();
        if unique_ids.is_empty() {
            unique_ids.push(1);
        }

        let SolverBackend::Aa(aa) = &mut self.backend else {
            return Err(GpuError::Validation(
                "set_body_ids requires AA D3Q19 backend".to_string(),
            ));
        };
        let mut need_rebuild_bg = false;
        aa.num_boundary_links = links.len() as u32;
        aa.num_boundary_wgs = aa.num_boundary_links.div_ceil(64);
        aa.active_body_ids = unique_ids;
        let num_macro_wgs = (n as u32).div_ceil(64);
        self.num_partials = (aa.num_boundary_wgs + num_macro_wgs).max(1);

        if links.len() > aa.links_cap {
            aa.links_cap = links.len();
            aa.links_buffer =
                self.gpu
                    .device
                    .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                        label: Some("d3q19-boundary-links"),
                        contents: bytemuck::cast_slice(&links),
                        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                    });
            aa.bouzidi_vals_buffer = self.gpu.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("d3q19-bouzidi-vals"),
                size: (aa.links_cap * std::mem::size_of::<f32>()) as u64,
                usage: wgpu::BufferUsages::STORAGE,
                mapped_at_creation: false,
            });
            need_rebuild_bg = true;
        } else if !links.is_empty() {
            self.gpu
                .queue
                .write_buffer(&aa.links_buffer, 0, bytemuck::cast_slice(&links));
        }

        if self.num_partials > self.partial_cap {
            self.partial_cap = self.num_partials;
            let partial_bytes =
                (self.partial_cap as usize * std::mem::size_of::<PartialReduceRaw>()) as u64;
            self.partial_reduce_buffer = self.gpu.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("d3q19-partial-reduce"),
                size: partial_bytes,
                usage: wgpu::BufferUsages::STORAGE,
                mapped_at_creation: false,
            });
            self.reduce_bind_group =
                self.gpu
                    .device
                    .create_bind_group(&wgpu::BindGroupDescriptor {
                        label: Some("force-reduce-bg"),
                        layout: &self.reduce_bgl,
                        entries: &[
                            wgpu::BindGroupEntry {
                                binding: 0,
                                resource: self.partial_reduce_buffer.as_entire_binding(),
                            },
                            wgpu::BindGroupEntry {
                                binding: 1,
                                resource: self.total_reduce_buffer.as_entire_binding(),
                            },
                        ],
                    });
            need_rebuild_bg = true;
        }

        if need_rebuild_bg {
            aa.step_bgs = Self::build_aa_step_bgs(
                &self.gpu.device,
                &aa.step_bgl,
                &aa.uniform_buffer,
                &aa.f_buf_a,
                &aa.f_buf_b,
                &self.sdf_buffer,
                &self.macro_buffer,
                &aa.active_tiles_buffer,
                aa.vel_buffers.as_ref(),
                &aa.dummy_vel_buffers,
                &self.partial_reduce_buffer,
                &aa.fan_ports_buffer,
                &aa.zones_buffer,
            );
            aa.boundary_bgs = Self::build_aa_boundary_bgs(
                &self.gpu.device,
                &aa.boundary_bgl,
                &aa.uniform_buffer,
                &aa.f_buf_a,
                &aa.f_buf_b,
                &aa.links_buffer,
                &aa.bouzidi_vals_buffer,
                &self.partial_reduce_buffer,
                aa.vel_buffers.as_ref(),
                &aa.dummy_vel_buffers,
                &self.sdf_buffer,
            );
        }

        let total_init = TotalReduceRaw {
            num_partials: self.num_partials,
            ..TotalReduceRaw::zeroed()
        };
        self.gpu.queue.write_buffer(
            &self.total_reduce_buffer,
            0,
            bytemuck::bytes_of(&total_init),
        );
        Ok(())
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn reduce_body_filter_blocking(
        &mut self,
        body_filter_id: u32,
        refresh_macro_partials: bool,
    ) -> Result<TotalReduceRaw, GpuError> {
        self.flush_pending_readback();
        let parity = (self.step_count & 1) as u32;
        let vel_slot = parity as usize;
        let mut u = self.build_aa_uniform(self.step_count, parity, false, true);
        u.body_filter_id = body_filter_id;

        let slot = self.staging_slot;
        self.staging_slot ^= 1;
        let n_cells = (self.config.nx * self.config.ny * self.config.nz).max(1);
        let dispatch_macro = dispatch_2d_for_wgs(n_cells.div_ceil(64));

        {
            let SolverBackend::Aa(aa) = &self.backend else {
                return Err(GpuError::Validation(
                    "Instantaneous 6-DoF MEM reduction requires AA D3Q19 backend".to_string(),
                ));
            };
            self.gpu
                .queue
                .write_buffer(&aa.uniform_buffer, 63 * 256, bytemuck::bytes_of(&u));

            let dispatch_bnd = dispatch_2d_for_wgs(aa.num_boundary_wgs);
            let mut enc = self
                .gpu
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("d3q19-6dof-body-reduce"),
                });
            {
                let mut cpass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("d3q19-6dof-body-pass"),
                    timestamp_writes: None,
                });
                if refresh_macro_partials {
                    cpass.set_pipeline(&aa.macro_stats_pipeline);
                    cpass.set_bind_group(0, &aa.step_bgs[vel_slot], &[63 * 256]);
                    cpass.dispatch_workgroups(dispatch_macro.0, dispatch_macro.1, 1);
                }
                if aa.num_boundary_links > 0 {
                    cpass.set_pipeline(&aa.boundary_pre_pipeline);
                    cpass.set_bind_group(0, &aa.boundary_bgs[vel_slot], &[63 * 256]);
                    cpass.dispatch_workgroups(dispatch_bnd.0, dispatch_bnd.1, 1);
                }
                cpass.set_pipeline(&self.reduce_pipeline);
                cpass.set_bind_group(0, &self.reduce_bind_group, &[]);
                cpass.dispatch_workgroups(1, 1, 1);
            }
            enc.copy_buffer_to_buffer(
                &self.total_reduce_buffer,
                0,
                &self.force_staging[slot],
                0,
                std::mem::size_of::<TotalReduceRaw>() as u64,
            );
            self.gpu.queue.submit(Some(enc.finish()));
        }

        let raw: Vec<TotalReduceRaw> = self
            .gpu
            .read_buffer_blocking(&self.force_staging[slot], 1)?;
        Ok(raw[0])
    }

    /// Evaluates the instantaneous total assembly 6-DoF aerodynamic forces and moments
    /// (`body_filter_id = 0`) at the current solver state without advancing the fluid step.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn sample_forces_6dof_now(&mut self) -> Result<ForceSample, GpuError> {
        let raw = self.reduce_body_filter_blocking(0, true)?;
        Ok(self.raw_to_force_sample(self.step_count, raw))
    }

    /// Evaluates per-body 6-DoF aerodynamic forces `(Fx, Fy, Fz)` and right-hand moments
    /// `(Mx, My, Mz)` about `pivot_lb` for every active `body_id` in the assembly without
    /// advancing the fluid step. The sum of all per-body forces and moments matches the
    /// assembly total (`sample_forces_6dof_now`) to floating-point reduction precision.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn sample_body_forces_6dof(
        &mut self,
        pivot_lb: [f64; 3],
    ) -> Result<Vec<BodyForce6Dof>, GpuError> {
        let ids: Vec<u16> = match &self.backend {
            SolverBackend::Aa(aa) => {
                if aa.num_boundary_links == 0 {
                    return Ok(Vec::new());
                }
                aa.active_body_ids.clone()
            }
            SolverBackend::PackedF16(_) => {
                return Err(GpuError::Validation(
                    "sample_body_forces_6dof requires AA D3Q19 backend".to_string(),
                ));
            }
        };

        let center_lb = [
            0.5 * f64::from(self.config.nx),
            0.5 * f64::from(self.config.ny),
            0.5 * f64::from(self.config.nz),
        ];
        let a_ref = self.config.active_area_lb();
        let u_lb = f64::from(self.config.u_lb.max(1e-4));
        let q_dyn = 0.5 * u_lb * u_lb * a_ref;
        let l_char_lb = f64::from(self.config.char_length_lb.max(1.0));
        let q_mom = (q_dyn * l_char_lb).max(1.0e-18);
        let (dx_m, _, force_scale_n) = self.config.physical_scales();
        let moment_scale_nm = force_scale_n * dx_m;

        let mut out = Vec::with_capacity(ids.len());
        for (idx, bid) in ids.into_iter().enumerate() {
            let raw = self.reduce_body_filter_blocking(u32::from(bid), idx == 0)?;
            let sample = self.raw_to_force_sample(self.step_count, raw);
            let m_pivot = sample.moment_lb_about(center_lb, pivot_lb);
            let x_cp_lb =
                (sample.fy_lb.abs() > 1.0e-9).then(|| pivot_lb[0] + m_pivot[2] / sample.fy_lb);
            out.push(BodyForce6Dof {
                body_id: bid,
                pivot_lb,
                force_lb: [sample.fx_lb, sample.fy_lb, sample.fz_lb],
                moment_lb: m_pivot,
                force_n: [sample.drag_n, sample.lift_n, sample.side_n],
                moment_nm: [
                    m_pivot[0] * moment_scale_nm,
                    m_pivot[1] * moment_scale_nm,
                    m_pivot[2] * moment_scale_nm,
                ],
                cd: sample.fx_lb / q_dyn,
                cl: sample.fy_lb / q_dyn,
                cs: sample.fz_lb / q_dyn,
                cm_x: m_pivot[0] / q_mom,
                cm_y: m_pivot[1] / q_mom,
                cm_z: m_pivot[2] / q_mom,
                x_cp_lb,
            });
        }
        Ok(out)
    }

    /// Reference to the solver's shared [`GpuContext`].
    #[must_use]
    pub fn gpu(&self) -> &GpuContext {
        &self.gpu
    }

    /// Returns `true` if a volumetric `FieldKey::Force` buffer is attached for Strang-split injection.
    #[must_use]
    pub fn has_force_field(&self) -> bool {
        self.force_inject.is_some()
    }

    /// Attaches (or detaches when `None`) a shared `vec4<f32>` volumetric force/source buffer
    /// `(fx_lb, fy_lb, fz_lb, q_mass_lb)` (`FieldKey::Force`) to the AA D3Q19 solver using exact
    /// 2nd-order Dellar/Guo Strang splitting (zero VRAM and zero dispatch cost when detached).
    pub fn attach_force_field(&mut self, force_buf: Option<Arc<wgpu::Buffer>>) {
        self.attach_force_field_with_mode(force_buf, ForceInjectMode::BodyForce);
    }

    /// Attaches (or detaches when `None`) a shared `vec4<f32>` buffer with an explicit
    /// [`ForceInjectMode`] (`BodyForce` or post-streaming `DirectForcingIbm`).
    pub fn attach_force_field_with_mode(
        &mut self,
        force_buf: Option<Arc<wgpu::Buffer>>,
        mode: ForceInjectMode,
    ) {
        let Some(buf) = force_buf else {
            self.force_inject = None;
            return;
        };
        let SolverBackend::Aa(aa) = &self.backend else {
            log::warn!("attach_force_field is not supported on PackedF16 backend; ignoring");
            self.force_inject = None;
            return;
        };
        let wgsl = if aa.is_f16 {
            SHADER_FORCE_INJECT_F16
        } else {
            SHADER_FORCE_INJECT_F32
        };
        let shader = self
            .gpu
            .device
            .create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("force_inject.wgsl"),
                source: wgpu::ShaderSource::Wgsl(wgsl.into()),
            });
        let bgl = self
            .gpu
            .device
            .create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("force-inject-bgl"),
                entries: &[
                    wgpu::BindGroupLayoutEntry {
                        binding: 0,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Uniform,
                            has_dynamic_offset: true,
                            min_binding_size: std::num::NonZeroU64::new(std::mem::size_of::<
                                ForceInjectUniformsRaw,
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
                            ty: wgpu::BufferBindingType::Storage { read_only: false },
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 2,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Storage { read_only: false },
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 3,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Storage { read_only: true },
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 4,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Storage { read_only: false },
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 5,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Storage { read_only: false },
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                ],
            });
        let pl_layout = self
            .gpu
            .device
            .create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("force-inject-layout"),
                bind_group_layouts: &[&bgl],
                push_constant_ranges: &[],
            });
        let pipeline = self
            .gpu
            .device
            .create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("force-inject-pipeline"),
                layout: Some(&pl_layout),
                module: &shader,
                entry_point: Some("main"),
                compilation_options: Default::default(),
                cache: None,
            });
        // 4 static slots of 256 bytes: (parity=0,phase=0), (0,1), (1,0), (1,1)
        let mut raw = vec![0_u8; 4 * 256];
        let mut flags = 0_u32;
        if self.config.z_periodic {
            flags |= 1;
        }
        if self.config.x_periodic {
            flags |= 2;
        }
        if self.config.y_periodic {
            flags |= 4;
        }
        let n_cells = self.config.nx * self.config.ny * self.config.nz;
        for parity in 0..2_u32 {
            for phase in 0..2_u32 {
                let slot = (parity * 2 + phase) as usize;
                let u = ForceInjectUniformsRaw {
                    nx: self.config.nx,
                    ny: self.config.ny,
                    nz: self.config.nz,
                    n_cells,
                    parity,
                    phase,
                    flags,
                    mode: mode as u32,
                };
                let bytes = bytemuck::bytes_of(&u);
                raw[slot * 256..slot * 256 + bytes.len()].copy_from_slice(bytes);
            }
        }
        let uniform_buffer =
            self.gpu
                .device
                .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("force-inject-uniforms"),
                    contents: &raw,
                    usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                });
        let u_size =
            std::num::NonZeroU64::new(std::mem::size_of::<ForceInjectUniformsRaw>() as u64);
        let bind_group = self
            .gpu
            .device
            .create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("force-inject-bg"),
                layout: &bgl,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                            buffer: &uniform_buffer,
                            offset: 0,
                            size: u_size,
                        }),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: aa.f_buf_a.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: aa.f_buf_b.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: self.sdf_buffer.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: self.macro_buffer.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 5,
                        resource: buf.as_entire_binding(),
                    },
                ],
            });
        self.force_inject = Some(ForceInjectState {
            pipeline,
            _uniform_buffer: uniform_buffer,
            bind_group,
            _force_buffer: buf,
        });
    }

    /// Shared `Arc<wgpu::Buffer>` handle for `FieldKey::Macro` (zero-copy `SimulationWorld` registration).
    #[must_use]
    pub fn macro_buffer_arc(&self) -> Arc<wgpu::Buffer> {
        Arc::clone(&self.macro_buffer)
    }

    /// Shared `Arc<wgpu::Buffer>` handle for `FieldKey::Sdf` (zero-copy `SimulationWorld` registration).
    #[must_use]
    pub fn sdf_buffer_arc(&self) -> Arc<wgpu::Buffer> {
        Arc::clone(&self.sdf_buffer)
    }

    /// Registers core solver GPU fields (`FieldKey::Macro`, `FieldKey::Sdf`, and optional `FieldKey::Scalar`)
    /// into a shared [`SimulationWorld`] without copying GPU memory.
    pub fn sync_world(&self, world: &mut SimulationWorld) {
        let n = (self.config.nx as usize) * (self.config.ny as usize) * (self.config.nz as usize);
        let (dx_m, dt_s, _) = self.config.physical_scales();
        world.dims = [self.config.nx, self.config.ny, self.config.nz];
        world.step = self.step_count;
        world.dx_phys_m = dx_m;
        world.dt_phys_s = dt_s;
        world.register_field(
            FieldKey::Macro,
            Arc::clone(&self.macro_buffer),
            (n * 16) as u64,
            n,
            "Lbm3dMacro",
        );
        world.register_field(
            FieldKey::Sdf,
            Arc::clone(&self.sdf_buffer),
            (n * 4) as u64,
            n,
            "Lbm3dSdf",
        );
    }
}
