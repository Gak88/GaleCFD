//! GPU `D3Q7` thermal LBM solver (`F32` & `F16`) with TRT collision, curved Dirichlet/Neumann/CHT
//! boundary conditions, arbitrary 3D gravity Boussinesq buoyancy, and Low-Mach Variable-Density mode.

use crate::thermo::{evaluate_thermo, T_MAX_K, T_MIN_K};
use bytemuck::{Pod, Zeroable};
use galecfd_fluids::FluidPreset;
use galecfd_gpu::{FieldKey, GpuContext, GpuError, SimulationWorld};
use galecfd_lbm::Lbm3dSolver;
use galecfd_project::StoragePrecision;
use std::sync::Arc;
use wgpu::util::DeviceExt;

const SHADER_THERMAL_F32: &str = include_str!("../../../shaders/thermal_d3q7.wgsl");
const SHADER_THERMAL_F16: &str = include_str!("../../../shaders/thermal_d3q7_f16.wgsl");

const D3Q7_W: [f32; 7] = [0.25, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125];

/// Density coupling model for thermal-fluid interaction.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ThermalDensityMode {
    /// Fast Boussinesq approximation (`F_b = -rho_0 * beta * (T - T_ref) * g`) for `ΔT / T_0 < 0.1`.
    #[default]
    Boussinesq,
    /// Full Low-Mach Variable-Density (`rho = p_0 / (R T)`, `div(u) = (1/T) DT/Dt`, `(rho - rho_ref) * g`)
    /// valid across large temperature ratios (`300 K – 1200 K`, `+1000 °C`).
    LowMachVariableDensity,
}

/// Per-cell thermal boundary/source descriptor uploaded to `bc_field` (`vec4<f32>`).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct ThermalBcCell {
    pub bc_type: u32, // 0=fluid/adiabatic, 1=Dirichlet T_K, 2=Neumann q_w [W/m^2], 3=CHT solid (k_s, eps), 4=Volumetric q_vol [W/m^3], 5=Outflow
    pub val1: f32,
    pub val2: f32,
    pub mat_id: u32,
}

impl ThermalBcCell {
    #[must_use]
    pub const fn fluid() -> Self {
        Self {
            bc_type: 0,
            val1: 0.0,
            val2: 0.0,
            mat_id: 0,
        }
    }

    #[must_use]
    pub const fn dirichlet(temp_k: f32) -> Self {
        Self {
            bc_type: 1,
            val1: temp_k,
            val2: 0.0,
            mat_id: 0,
        }
    }

    #[must_use]
    pub const fn neumann_flux(q_w_m2: f32) -> Self {
        Self {
            bc_type: 2,
            val1: q_w_m2,
            val2: 0.0,
            mat_id: 0,
        }
    }

    #[must_use]
    pub const fn cht_solid(k_s_w_m_k: f32, emissivity: f32, mat_id: u32) -> Self {
        Self {
            bc_type: 3,
            val1: k_s_w_m_k,
            val2: emissivity,
            mat_id,
        }
    }

    #[must_use]
    pub const fn volumetric_source(q_vol_w_m3: f32) -> Self {
        Self {
            bc_type: 4,
            val1: q_vol_w_m3,
            val2: 0.0,
            mat_id: 0,
        }
    }

    #[must_use]
    pub const fn outflow() -> Self {
        Self {
            bc_type: 5,
            val1: 0.0,
            val2: 0.0,
            mat_id: 0,
        }
    }

    #[inline]
    #[must_use]
    pub fn to_vec4(self) -> [f32; 4] {
        [
            self.bc_type as f32,
            self.val1,
            self.val2,
            self.mat_id as f32,
        ]
    }
}

/// Configuration of the GPU `D3Q7` thermal solver.
#[derive(Clone, Debug)]
pub struct ThermalConfig {
    pub nx: u32,
    pub ny: u32,
    pub nz: u32,
    pub fluid_preset: FluidPreset,
    pub pressure_pa: f64,
    /// Reference temperature `[K]` (typically mean or inlet temperature).
    pub t_ref_k: f64,
    /// Ambient radiation sink temperature `[K]`.
    pub t_env_k: f64,
    /// Arbitrary 3D physical gravity vector `[m/s²]` (e.g. `[0, -9.81, 0]`, `[0, +9.81, 0]`, `[0, 0, 0]`).
    pub gravity_m_s2: [f64; 3],
    /// Optional direct thermal diffusivity override in lattice units (for exact analytical `Ra`/`Pr` scaling).
    pub alpha_lb_override: Option<f64>,
    /// Optional direct Boussinesq expansion coefficient override `[1/K]`.
    pub beta_override: Option<f64>,
    /// Optional direct lattice gravity override `(g_lb = g_phys * dt^2 / dx)`.
    pub gravity_lb_override: Option<[f64; 3]>,
    pub dx_phys_m: f64,
    pub dt_phys_s: f64,
    pub density_mode: ThermalDensityMode,
    pub enable_radiation: bool,
    pub enable_variable_properties: bool,
    pub x_periodic: bool,
    pub y_periodic: bool,
    pub z_periodic: bool,
    pub precision: StoragePrecision,
}

impl Default for ThermalConfig {
    fn default() -> Self {
        Self {
            nx: 64,
            ny: 64,
            nz: 4,
            fluid_preset: FluidPreset::AirAtmosphere,
            pressure_pa: 101_325.0,
            t_ref_k: 300.0,
            t_env_k: 300.0,
            gravity_m_s2: [0.0, -9.81, 0.0],
            alpha_lb_override: None,
            beta_override: None,
            gravity_lb_override: None,
            dx_phys_m: 0.001,
            dt_phys_s: 1.0e-4,
            density_mode: ThermalDensityMode::Boussinesq,
            enable_radiation: false,
            enable_variable_properties: false,
            x_periodic: false,
            y_periodic: false,
            z_periodic: false,
            precision: StoragePrecision::F32,
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
struct ThermalUniformsRaw {
    nx: u32,
    ny: u32,
    nz: u32,
    n_cells: u32,
    flags: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
    alpha_lb_ref: f32,
    t_ref_k: f32,
    t_env_k: f32,
    beta_1_k: f32,
    g_lb_x: f32,
    g_lb_y: f32,
    g_lb_z: f32,
    k_fluid_w_m_k: f32,
    dx_phys_m: f32,
    dt_phys_s: f32,
    flux_to_lb: f32,
    vol_to_lb: f32,
}

#[inline]
fn f32_to_f16_bits(val: f32) -> u16 {
    let bits = val.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32 - 127 + 15;
    let frac = bits & 0x007F_FFFF;
    if exp <= 0 {
        if exp < -10 {
            return sign;
        }
        let m = (frac | 0x0080_0000) >> (14 - exp);
        sign | (m as u16)
    } else if exp >= 31 {
        sign | 0x7C00
    } else {
        sign | ((exp as u16) << 10) | ((frac >> 13) as u16)
    }
}

#[inline]
fn dispatch_2d_for_wgs(total_wgs: u32) -> (u32, u32) {
    let max_x = 65_535_u32;
    if total_wgs <= max_x {
        (total_wgs.max(1), 1)
    } else {
        let y = total_wgs.div_ceil(max_x);
        let x = total_wgs.div_ceil(y);
        (x.max(1), y.max(1))
    }
}

/// GPU `D3Q7` thermal LBM solver supporting `F32` and `F16` precision, CHT interface coupling,
/// arbitrary 3D gravity buoyancy, and Low-Mach Variable-Density mode.
pub struct ThermalD3Q7Solver {
    gpu: GpuContext,
    pub config: ThermalConfig,
    is_f16: bool,
    step_count: u64,
    vram_bytes: u64,
    _g_buffers: [wgpu::Buffer; 2],
    bc_buffer: wgpu::Buffer,
    temp_buffer: Arc<wgpu::Buffer>,
    force_buffer: Arc<wgpu::Buffer>,
    heat_flux_buffer: Arc<wgpu::Buffer>,
    uniform_buffer: wgpu::Buffer,
    pipeline: wgpu::ComputePipeline,
    bind_groups: [wgpu::BindGroup; 2],
    ping: usize,
}

impl ThermalD3Q7Solver {
    /// Creates a GPU `D3Q7` thermal solver bound directly (zero-copy) to `lbm_solver`'s
    /// `macro_buffer` and `sdf_buffer` (and automatically attaches `force_buffer` to `lbm_solver`).
    pub fn new(
        lbm_solver: &mut Lbm3dSolver,
        config: ThermalConfig,
        initial_temp_k: &[f32],
        bc_cells: &[ThermalBcCell],
    ) -> Result<Self, GpuError> {
        let gpu = lbm_solver.gpu().clone();
        let n_cells = (config.nx * config.ny * config.nz) as usize;
        assert_eq!(initial_temp_k.len(), n_cells);
        assert_eq!(bc_cells.len(), n_cells);

        let use_f16 = config.precision == StoragePrecision::F16 && gpu.has_shader_f16;
        let g_elem_bytes = if use_f16 { 2usize } else { 4usize };
        let g_bytes = (7 * n_cells * g_elem_bytes) as u64;
        let f32_bytes = (n_cells * 4) as u64;
        let vec4_bytes = (n_cells * 16) as u64;
        gpu.ensure_storage_binding_fits(g_bytes)?;
        gpu.ensure_storage_binding_fits(vec4_bytes)?;

        // Initialize equilibrium D3Q7 populations from initial_temp_k
        let t_ref = config.t_ref_k.clamp(T_MIN_K, T_MAX_K) as f32;
        let (g_buf_0, g_buf_1) = if use_f16 {
            let mut raw = vec![0_u16; 7 * n_cells];
            for (i, &tk) in initial_temp_k.iter().enumerate() {
                let theta = tk.clamp(T_MIN_K as f32, T_MAX_K as f32) - t_ref;
                for (q, &wq) in D3Q7_W.iter().enumerate() {
                    raw[q * n_cells + i] = f32_to_f16_bits(wq * theta);
                }
            }
            let b0 = gpu
                .device
                .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("thermal-g-0-f16"),
                    contents: bytemuck::cast_slice(&raw),
                    usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                });
            let b1 = gpu
                .device
                .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("thermal-g-1-f16"),
                    contents: bytemuck::cast_slice(&raw),
                    usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                });
            (b0, b1)
        } else {
            let mut raw = vec![0.0_f32; 7 * n_cells];
            for (i, &tk) in initial_temp_k.iter().enumerate() {
                let theta = tk.clamp(T_MIN_K as f32, T_MAX_K as f32) - t_ref;
                for (q, &wq) in D3Q7_W.iter().enumerate() {
                    raw[q * n_cells + i] = wq * theta;
                }
            }
            let b0 = gpu
                .device
                .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("thermal-g-0-f32"),
                    contents: bytemuck::cast_slice(&raw),
                    usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                });
            let b1 = gpu
                .device
                .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("thermal-g-1-f32"),
                    contents: bytemuck::cast_slice(&raw),
                    usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                });
            (b0, b1)
        };

        let bc_raw: Vec<[f32; 4]> = bc_cells.iter().map(|c| c.to_vec4()).collect();
        let bc_buffer = gpu
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("thermal-bc"),
                contents: bytemuck::cast_slice(&bc_raw),
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            });
        let temp_buffer = Arc::new(gpu.device.create_buffer_init(
            &wgpu::util::BufferInitDescriptor {
                label: Some("thermal-temperature"),
                contents: bytemuck::cast_slice(initial_temp_k),
                usage: wgpu::BufferUsages::STORAGE
                    | wgpu::BufferUsages::COPY_SRC
                    | wgpu::BufferUsages::COPY_DST,
            },
        ));
        let force_zeros = vec![[0.0_f32; 4]; n_cells];
        let force_buffer = Arc::new(gpu.device.create_buffer_init(
            &wgpu::util::BufferInitDescriptor {
                label: Some("thermal-force-field"),
                contents: bytemuck::cast_slice(&force_zeros),
                usage: wgpu::BufferUsages::STORAGE
                    | wgpu::BufferUsages::COPY_SRC
                    | wgpu::BufferUsages::COPY_DST,
            },
        ));
        let q_zeros = vec![0.0_f32; n_cells];
        let heat_flux_buffer = Arc::new(gpu.device.create_buffer_init(
            &wgpu::util::BufferInitDescriptor {
                label: Some("thermal-heat-flux"),
                contents: bytemuck::cast_slice(&q_zeros),
                usage: wgpu::BufferUsages::STORAGE
                    | wgpu::BufferUsages::COPY_SRC
                    | wgpu::BufferUsages::COPY_DST,
            },
        ));

        let uniforms = Self::build_uniforms(&config);
        let uniform_buffer = gpu
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("thermal-uniforms"),
                contents: bytemuck::bytes_of(&uniforms),
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            });

        let wgsl = if use_f16 {
            SHADER_THERMAL_F16
        } else {
            SHADER_THERMAL_F32
        };
        let shader = gpu
            .device
            .create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some(if use_f16 {
                    "thermal_d3q7_f16.wgsl"
                } else {
                    "thermal_d3q7.wgsl"
                }),
                source: wgpu::ShaderSource::Wgsl(wgsl.into()),
            });

        let ro = |b: u32| wgpu::BindGroupLayoutEntry {
            binding: b,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Storage { read_only: true },
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        };
        let rw = |b: u32| wgpu::BindGroupLayoutEntry {
            binding: b,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Storage { read_only: false },
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        };
        let bgl = gpu
            .device
            .create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("thermal-d3q7-bgl"),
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
                    ro(1),
                    rw(2),
                    ro(3),
                    ro(4),
                    ro(5),
                    rw(6),
                    rw(7),
                    rw(8),
                ],
            });
        let pl = gpu
            .device
            .create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("thermal-d3q7-layout"),
                bind_group_layouts: &[&bgl],
                push_constant_ranges: &[],
            });
        let pipeline = gpu
            .device
            .create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("thermal-d3q7-pipeline"),
                layout: Some(&pl),
                module: &shader,
                entry_point: Some("main"),
                compilation_options: Default::default(),
                cache: None,
            });

        let mk_bg = |label, gin: &wgpu::Buffer, gout: &wgpu::Buffer| {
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
                        resource: gin.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: gout.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: lbm_solver.macro_buffer().as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: lbm_solver.sdf_buffer().as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 5,
                        resource: bc_buffer.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 6,
                        resource: temp_buffer.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 7,
                        resource: force_buffer.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 8,
                        resource: heat_flux_buffer.as_entire_binding(),
                    },
                ],
            })
        };
        let bind_groups = [
            mk_bg("thermal-bg-0", &g_buf_0, &g_buf_1),
            mk_bg("thermal-bg-1", &g_buf_1, &g_buf_0),
        ];

        // Attach buoyancy/Low-Mach force buffer directly to Lbm3dSolver (zero-copy)
        lbm_solver.attach_force_field(Some(Arc::clone(&force_buffer)));

        let vram_bytes = 2 * g_bytes + 2 * vec4_bytes + 2 * f32_bytes + 256;
        Ok(Self {
            gpu,
            config,
            is_f16: use_f16,
            step_count: 0,
            vram_bytes,
            _g_buffers: [g_buf_0, g_buf_1],
            bc_buffer,
            temp_buffer,
            force_buffer,
            heat_flux_buffer,
            uniform_buffer,
            pipeline,
            bind_groups,
            ping: 0,
        })
    }

    fn build_uniforms(cfg: &ThermalConfig) -> ThermalUniformsRaw {
        let st = evaluate_thermo(cfg.fluid_preset, cfg.t_ref_k, cfg.pressure_pa);
        let dx = cfg.dx_phys_m.max(1.0e-6);
        let dt = cfg.dt_phys_s.max(1.0e-12);
        let alpha_lb = cfg
            .alpha_lb_override
            .unwrap_or_else(|| st.alpha_m2_s * dt / (dx * dx))
            .clamp(0.001_5, 0.9);
        let beta = cfg.beta_override.unwrap_or(st.beta_1_k);
        let g_lb = cfg.gravity_lb_override.unwrap_or([
            cfg.gravity_m_s2[0] * dt * dt / dx,
            cfg.gravity_m_s2[1] * dt * dt / dx,
            cfg.gravity_m_s2[2] * dt * dt / dx,
        ]);
        let rho_cp = (st.density_kg_m3 * st.cp_j_kg_k).max(1.0);
        let flux_to_lb = dt / (rho_cp * dx);
        let vol_to_lb = dt / rho_cp;

        let mut flags = 0_u32;
        if cfg.z_periodic {
            flags |= 1 << 0;
        }
        if cfg.x_periodic {
            flags |= 1 << 1;
        }
        if cfg.y_periodic {
            flags |= 1 << 2;
        }
        if cfg.density_mode == ThermalDensityMode::LowMachVariableDensity {
            flags |= 1 << 3;
        }
        if cfg.enable_radiation {
            flags |= 1 << 4;
        }
        if cfg.enable_variable_properties {
            flags |= 1 << 5;
        }

        ThermalUniformsRaw {
            nx: cfg.nx,
            ny: cfg.ny,
            nz: cfg.nz,
            n_cells: cfg.nx * cfg.ny * cfg.nz,
            flags,
            _pad0: 0,
            _pad1: 0,
            _pad2: 0,
            alpha_lb_ref: alpha_lb as f32,
            t_ref_k: cfg.t_ref_k.clamp(T_MIN_K, T_MAX_K) as f32,
            t_env_k: cfg.t_env_k.clamp(T_MIN_K, T_MAX_K) as f32,
            beta_1_k: beta as f32,
            g_lb_x: g_lb[0] as f32,
            g_lb_y: g_lb[1] as f32,
            g_lb_z: g_lb[2] as f32,
            k_fluid_w_m_k: st.k_w_m_k as f32,
            dx_phys_m: dx as f32,
            dt_phys_s: dt as f32,
            flux_to_lb: flux_to_lb as f32,
            vol_to_lb: vol_to_lb as f32,
        }
    }

    /// Updates uniforms on the GPU after modifying `self.config` (e.g. changing 3D gravity vector).
    pub fn upload_uniforms(&self) {
        let u = Self::build_uniforms(&self.config);
        self.gpu
            .queue
            .write_buffer(&self.uniform_buffer, 0, bytemuck::bytes_of(&u));
    }

    /// Updates per-cell thermal BCs on the GPU without reallocating buffers.
    pub fn upload_bc_cells(&self, bc_cells: &[ThermalBcCell]) {
        let bc_raw: Vec<[f32; 4]> = bc_cells.iter().map(|c| c.to_vec4()).collect();
        self.gpu
            .queue
            .write_buffer(&self.bc_buffer, 0, bytemuck::cast_slice(&bc_raw));
    }

    /// Encodes a single GPU `D3Q7` thermal step into `encoder` (updating `Temperature`, `HeatFlux`, and `Force`).
    pub fn encode_step(&mut self, encoder: &mut wgpu::CommandEncoder) {
        let n_cells = self.config.nx * self.config.ny * self.config.nz;
        let (wx, wy) = dispatch_2d_for_wgs(n_cells.div_ceil(64));
        {
            let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("thermal-d3q7-step"),
                timestamp_writes: None,
            });
            cpass.set_pipeline(&self.pipeline);
            cpass.set_bind_group(0, &self.bind_groups[self.ping], &[]);
            cpass.dispatch_workgroups(wx, wy, 1);
        }
        self.ping ^= 1;
        self.step_count += 1;
    }

    /// Advances coupled `Lbm3dSolver` + `ThermalD3Q7Solver` for `steps` iterations inside batched
    /// GPU command encoders (zero CPU-GPU sync inside each batch!).
    pub fn step_coupled(
        &mut self,
        lbm_solver: &mut Lbm3dSolver,
        steps: u32,
        sync: bool,
    ) -> Result<(), GpuError> {
        if steps == 0 {
            return Ok(());
        }
        lbm_solver.prepare_coupled_uniforms();
        const CHUNK: u32 = 128;
        let mut rem = steps;
        while rem > 0 {
            let batch = rem.min(CHUNK);
            let mut encoder =
                self.gpu
                    .device
                    .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                        label: Some("thermal-lbm-coupled-batch"),
                    });
            for _ in 0..batch {
                self.encode_step(&mut encoder);
                lbm_solver.encode_coupled_step(&mut encoder);
            }
            self.gpu.queue.submit(Some(encoder.finish()));
            rem -= batch;
        }
        if sync {
            let _ = self.gpu.device.poll(wgpu::PollType::wait_indefinitely());
        }
        Ok(())
    }

    /// Registers `Temperature`, `SurfaceHeatFlux`, and `Force` zero-copy into [`SimulationWorld`].
    pub fn sync_world(&self, world: &mut SimulationWorld) {
        let n = (self.config.nx * self.config.ny * self.config.nz) as usize;
        world.register_field(
            FieldKey::Temperature,
            Arc::clone(&self.temp_buffer),
            (n * 4) as u64,
            n,
            "Temperature_K",
        );
        world.register_field(
            FieldKey::SurfaceHeatFlux,
            Arc::clone(&self.heat_flux_buffer),
            (n * 4) as u64,
            n,
            "SurfaceHeatFlux_Wm2",
        );
        world.register_field(
            FieldKey::Force,
            Arc::clone(&self.force_buffer),
            (n * 16) as u64,
            n,
            "ThermalBuoyancyForce",
        );
    }

    #[must_use]
    pub fn temp_buffer_arc(&self) -> Arc<wgpu::Buffer> {
        Arc::clone(&self.temp_buffer)
    }

    #[must_use]
    pub fn heat_flux_buffer_arc(&self) -> Arc<wgpu::Buffer> {
        Arc::clone(&self.heat_flux_buffer)
    }

    #[must_use]
    pub fn force_buffer_arc(&self) -> Arc<wgpu::Buffer> {
        Arc::clone(&self.force_buffer)
    }

    #[must_use]
    pub fn is_f16(&self) -> bool {
        self.is_f16
    }

    #[must_use]
    pub fn vram_bytes(&self) -> u64 {
        self.vram_bytes
    }

    #[must_use]
    pub fn step_count(&self) -> u64 {
        self.step_count
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn read_f32_buffer(&self, src: &wgpu::Buffer, len: usize) -> Result<Vec<f32>, GpuError> {
        let byte_len = (len * 4) as u64;
        let staging = self.gpu.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("thermal-readback-staging"),
            size: byte_len,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut encoder = self
            .gpu
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("thermal-readback"),
            });
        encoder.copy_buffer_to_buffer(src, 0, &staging, 0, byte_len);
        self.gpu.queue.submit(Some(encoder.finish()));

        let slice = staging.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |r| {
            let _ = tx.send(r);
        });
        let _ = self.gpu.device.poll(wgpu::PollType::wait_indefinitely());
        rx.recv()
            .map_err(|e| GpuError::BufferMap(format!("thermal channel closed: {e}")))?
            .map_err(|e| GpuError::BufferMap(format!("thermal map failed: {e}")))?;
        let data = slice.get_mapped_range();
        let out: Vec<f32> = bytemuck::cast_slice(&data).to_vec();
        drop(data);
        staging.unmap();
        Ok(out)
    }

    /// Reads the 3D temperature field `[K]` back to CPU memory.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn read_temperature_field(&self) -> Result<Vec<f32>, GpuError> {
        let n = (self.config.nx * self.config.ny * self.config.nz) as usize;
        self.read_f32_buffer(&self.temp_buffer, n)
    }

    /// Reads the 3D surface heat-flux field `[W/m²]` back to CPU memory.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn read_heat_flux_field(&self) -> Result<Vec<f32>, GpuError> {
        let n = (self.config.nx * self.config.ny * self.config.nz) as usize;
        self.read_f32_buffer(&self.heat_flux_buffer, n)
    }

    /// Reads the 3D volumetric force & Low-Mach dilation buffer `vec4(fx, fy, fz, q_mass)` back to CPU memory.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn read_force_field(&self) -> Result<Vec<[f32; 4]>, GpuError> {
        let n = (self.config.nx * self.config.ny * self.config.nz) as usize;
        let raw = self.read_f32_buffer(&self.force_buffer, n * 4)?;
        Ok(raw.as_chunks::<4>().0.to_vec())
    }
}
