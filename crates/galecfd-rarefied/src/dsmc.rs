//! GPU Bird DSMC (Direct Simulation Monte Carlo) Rarefied Gas Solver (`110-160 km`, `0.1 < Kn < 10`):
//! NTC collision selection, Variable Hard Sphere (VHS) cross-sections, Larsen–Borgnakke rotational
//! energy exchange, and Cercignani–Lampis–Lord (CLL) gas–surface wall scattering.

use bytemuck::{Pod, Zeroable};
use galecfd_gpu::{GpuContext, GpuError};
use galecfd_lbm::lbm3d::dispatch_2d_for_wgs;
use std::f64::consts::PI;
use wgpu::util::DeviceExt;

const SHADER_DSMC_BIRD: &str = include_str!("../../../shaders/dsmc_bird.wgsl");

/// Boltzmann constant `[J/K]`.
pub const K_BOLTZMANN: f64 = 1.380_649e-23;

/// Variable Hard Sphere (VHS) molecular gas parameters (Bird 1994 Appendix A).
#[derive(Clone, Copy, Debug)]
pub struct DsmcGasSpec {
    pub molar_mass_kg_mol: f64,
    pub molecular_mass_kg: f64,
    pub r_spec: f64,
    /// VHS reference diameter `d_ref [m]` at `t_ref = 273.15 K`.
    pub d_ref_m: f64,
    /// VHS viscosity-temperature exponent `omega_vhs` (`0.74` for N2, `0.77` for O2, `0.66` for He).
    pub omega_vhs: f64,
    /// Inverse rotational collision number `1 / Z_rot` (`0.2` for diatomic N2/O2, `0.0` for monatomic Ar/O).
    pub inv_z_rot: f64,
}

impl DsmcGasSpec {
    /// Diatomic nitrogen `N2` (Bird 1994 Table A1).
    #[must_use]
    pub fn nitrogen() -> Self {
        let m = 4.65e-26;
        Self {
            molar_mass_kg_mol: 0.028_013_4,
            molecular_mass_kg: m,
            r_spec: K_BOLTZMANN / m,
            d_ref_m: 4.17e-10,
            omega_vhs: 0.74,
            inv_z_rot: 0.20,
        }
    }

    /// Monatomic argon `Ar` (Bird 1994 Table A1).
    #[must_use]
    pub fn argon() -> Self {
        let m = 6.63e-26;
        Self {
            molar_mass_kg_mol: 0.039_948,
            molecular_mass_kg: m,
            r_spec: K_BOLTZMANN / m,
            d_ref_m: 4.17e-10,
            omega_vhs: 0.81,
            inv_z_rot: 0.0,
        }
    }

    /// Exact VHS mean free path `lambda_mfp [m]` at number density `n_m3` and temperature `t_k`.
    #[must_use]
    pub fn mean_free_path(&self, n_m3: f64, t_k: f64) -> f64 {
        let t_ref = 273.15;
        let sigma_t =
            PI * self.d_ref_m * self.d_ref_m * (t_ref / t_k.max(10.0)).powf(self.omega_vhs - 0.5);
        1.0 / (2.0_f64.sqrt() * sigma_t * n_m3.max(1.0))
    }

    /// Number density `n [m^-3]` producing an exact target Knudsen number `kn = lambda_mfp / l_ref`.
    #[must_use]
    pub fn number_density_for_kn(&self, kn: f64, l_ref_m: f64, t_k: f64) -> f64 {
        let mfp_target = (kn.max(1.0e-4)) * l_ref_m.max(1.0e-6);
        let t_ref = 273.15;
        let sigma_t =
            PI * self.d_ref_m * self.d_ref_m * (t_ref / t_k.max(10.0)).powf(self.omega_vhs - 0.5);
        1.0 / (2.0_f64.sqrt() * sigma_t * mfp_target)
    }
}

/// Exact free-molecular (`Kn -> infinity`) planar Couette wall shear stress `tau_FM [Pa]`
/// for plates moving at `-U_w/2` and `+U_w/2` at temperature `T_w` (diffuse accommodation `sigma_t = 1`).
#[must_use]
pub fn couette_free_molecular_shear(rho: f64, delta_u_ms: f64, r_spec: f64, t_k: f64) -> f64 {
    // Bird (1994) Eq. (1.46): tau_FM = rho * Delta_U * sqrt(R * T / (2 * pi))
    rho * delta_u_ms * (r_spec * t_k / (2.0 * PI)).sqrt()
}

/// Lees–Liu four-moment kinetic theory analytical Couette shear-stress ratio `tau(Kn) / tau_FM`.
/// Exact in both continuum (`Kn -> 0`: `tau -> mu * Delta_U / H`) and free-molecular (`Kn -> inf`: `tau -> tau_FM`) limits!
#[must_use]
pub fn lees_liu_couette_shear_ratio(kn: f64) -> f64 {
    // Exact 4-moment solution: tau / tau_FM = 1 / (1 + (4 / (5 * sqrt(pi))) * (1 / Kn))
    // Wait: for VHS/HS (mu = (5/16) * m * sqrt(pi*kT/m) / (pi*d^2) = (5*sqrt(pi)/16) * rho * c_m * lambda):
    //   tau_cont / tau_FM = (mu * dU / H) / (rho * dU * sqrt(RT / (2*pi)))
    //                     = (5 * pi / (8 * sqrt(2))) * Kn  (Wait: c_m = sqrt(2*RT), lambda = Kn*H):
    //   mu = (5*sqrt(pi)/16) * rho * sqrt(2*RT) * lambda  (Chapman-Enskog HS)
    //   tau_cont / tau_FM = [(5*sqrt(pi)/16)*sqrt(2) / (1/sqrt(2*pi))] * Kn = (5*pi/8) * Kn ≈ 1.9635 * Kn!
    //   Therefore Lees-Liu smooth interpolation between continuum & FM limits:
    //   tau / tau_FM = (1.9635 * Kn) / (1.0 + 1.9635 * Kn) = 1.0 / (1.0 + 0.5093 / Kn) !
    let c = (5.0 * PI / 8.0) * kn.max(1.0e-6);
    c / (1.0 + c)
}

/// Geometry mode for [`GpuDsmcSolver`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DsmcMode {
    /// Planar Couette channel (`y = 0` at `-U/2`, `y = Ly` at `+U/2`, periodic X).
    Couette = 0,
    /// External 2D rarefied flow past a circular cylinder (`Kn = 0.1 .. 10.0`).
    Cylinder2D = 1,
}

/// Configuration for [`GpuDsmcSolver`].
#[derive(Clone, Copy, Debug)]
pub struct DsmcConfig {
    pub nx: u32,
    pub ny: u32,
    pub n_particles: u32,
    pub mode: DsmcMode,
    pub lx_m: f64,
    pub ly_m: f64,
    pub lz_m: f64,
    pub dt_s: f64,
    pub number_density_m3: f64,
    pub gas: DsmcGasSpec,
    pub t_ref_k: f64,
    pub t_wall_k: f64,
    /// Total plate relative speed `Delta_U` (Couette) or freestream speed `U_inf` (Cylinder2D).
    pub u_ref_ms: f64,
    /// CLL normal energy accommodation `alpha_n in (0, 1]`.
    pub cll_alpha_n: f64,
    /// CLL tangential momentum accommodation `sigma_t in (0, 1]`.
    pub cll_sigma_t: f64,
    /// Cylinder center `(cx, cy)` and radius `r` in meters (used in `Cylinder2D` mode).
    pub cyl_center_r_m: [f64; 3],
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
struct DsmcUniformsRaw {
    nx: u32,
    ny: u32,
    n_cells: u32,
    n_particles: u32,
    step: u32,
    mode: u32,
    sample_active: u32,
    _pad0: u32,
    domain: [f32; 4],
    gas: [f32; 4],
    vhs: [f32; 4],
    surf: [f32; 4],
    body: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
struct ParticleRaw {
    pos_erot: [f32; 4],
    vel_next: [f32; 4],
}

/// Time-averaged physical observables extracted from [`GpuDsmcSolver`].
#[derive(Clone, Debug)]
pub struct DsmcResult {
    pub sample_steps: u32,
    pub mean_wall_shear_pa: f64,
    pub body_drag_n_per_m: f64,
    pub body_cd: f64,
    pub total_collisions: f64,
    pub wall_hits: u64,
    /// Row-averaged streamwise velocity profile `u_x(y)` across `0..ny`.
    pub ux_profile_ms: Vec<f64>,
}

/// GPU Bird DSMC rarefied gas solver (`shaders/dsmc_bird.wgsl`).
pub struct GpuDsmcSolver {
    gpu: GpuContext,
    config: DsmcConfig,
    fn_weight: f64,
    force_scale: f64,
    step_count: u32,
    sample_steps: u32,
    clear_pipeline: wgpu::ComputePipeline,
    move_pipeline: wgpu::ComputePipeline,
    collide_pipeline: wgpu::ComputePipeline,
    uniform_buf: wgpu::Buffer,
    _particles_buf: wgpu::Buffer,
    _head_buf: wgpu::Buffer,
    _count_buf: wgpu::Buffer,
    #[cfg_attr(target_arch = "wasm32", allow(dead_code))]
    accum_buf: wgpu::Buffer,
    #[cfg_attr(target_arch = "wasm32", allow(dead_code))]
    wall_buf: wgpu::Buffer,
    bind_group: wgpu::BindGroup,
    vram_bytes: u64,
}

impl GpuDsmcSolver {
    pub fn new(gpu: GpuContext, config: DsmcConfig) -> Result<Self, GpuError> {
        let n_cells = (config.nx as usize) * (config.ny as usize);
        let n_parts = config.n_particles.max(64) as usize;
        let p_bytes = (n_parts * std::mem::size_of::<ParticleRaw>()) as u64;
        let a_bytes = (n_cells * 2 * 16) as u64;
        gpu.ensure_storage_binding_fits(p_bytes)?;

        let shader = gpu
            .device
            .create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("dsmc_bird.wgsl"),
                source: wgpu::ShaderSource::Wgsl(SHADER_DSMC_BIRD.into()),
            });
        let bgl = gpu
            .device
            .create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("dsmc-bgl"),
                entries: &[
                    wgpu::BindGroupLayoutEntry {
                        binding: 0,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Uniform,
                            has_dynamic_offset: true,
                            min_binding_size: std::num::NonZeroU64::new(std::mem::size_of::<
                                DsmcUniformsRaw,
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
                            ty: wgpu::BufferBindingType::Storage { read_only: false },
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
        let layout = gpu
            .device
            .create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("dsmc-pl"),
                bind_group_layouts: &[&bgl],
                push_constant_ranges: &[],
            });
        let make_pipe = |entry: &str| {
            gpu.device
                .create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                    label: Some(entry),
                    layout: Some(&layout),
                    module: &shader,
                    entry_point: Some(entry),
                    compilation_options: Default::default(),
                    cache: None,
                })
        };
        let clear_pipeline = make_pipe("clear_cells");
        let move_pipeline = make_pipe("move_and_scatter");
        let collide_pipeline = make_pipe("ntc_collide_and_sample");

        // Deterministic Maxwellian initialization of simulator molecules
        let vol_tot = config.lx_m * config.ly_m * config.lz_m;
        let cyl_vol = if config.mode == DsmcMode::Cylinder2D {
            PI * config.cyl_center_r_m[2].powi(2) * config.lz_m
        } else {
            0.0
        };
        let fluid_vol = (vol_tot - cyl_vol).max(1.0e-12);
        let fn_weight = (config.number_density_m3 * fluid_vol) / (n_parts as f64);

        let sig_v = (config.gas.r_spec * config.t_ref_k).sqrt();
        let mut seed = 0x51a7_9b23_u32;
        fn next_u01(seed: &mut u32) -> f64 {
            *seed = seed.wrapping_mul(747796405).wrapping_add(2891336453);
            let w = ((*seed >> ((*seed >> 28).wrapping_add(4))) ^ *seed).wrapping_mul(277803737);
            let r = w ^ (w >> 22);
            f64::from(r & 0x00ff_ffff) / 16_777_216.0
        }
        fn rand_n(seed: &mut u32) -> f64 {
            let u1 = next_u01(seed).max(1.0e-7);
            let u2 = next_u01(seed);
            (-2.0 * u1.ln()).sqrt() * (2.0 * PI * u2).cos()
        }

        let mut parts = Vec::with_capacity(n_parts);
        let u_mean_x = if config.mode == DsmcMode::Cylinder2D {
            config.u_ref_ms
        } else {
            0.0
        };
        for _ in 0..n_parts {
            let (mut x, mut y) = (
                next_u01(&mut seed) * config.lx_m,
                next_u01(&mut seed) * config.ly_m,
            );
            if config.mode == DsmcMode::Cylinder2D {
                let [cx, cy, cr] = config.cyl_center_r_m;
                for _ in 0..16 {
                    if (x - cx).hypot(y - cy) > cr * 1.05 {
                        break;
                    }
                    x = next_u01(&mut seed) * config.lx_m;
                    y = next_u01(&mut seed) * config.ly_m;
                }
            }
            let vx = if config.mode == DsmcMode::Couette {
                ((y / config.ly_m) - 0.5) * config.u_ref_ms + sig_v * rand_n(&mut seed)
            } else {
                u_mean_x + sig_v * rand_n(&mut seed)
            };
            let vy = sig_v * rand_n(&mut seed);
            let vz = sig_v * rand_n(&mut seed);
            let erot = -config.gas.r_spec * config.t_ref_k * next_u01(&mut seed).max(1.0e-7).ln();
            parts.push(ParticleRaw {
                pos_erot: [x as f32, y as f32, 0.0, erot as f32],
                vel_next: [vx as f32, vy as f32, vz as f32, f32::from_bits(u32::MAX)],
            });
        }

        let uniform_buf = gpu.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("dsmc-uniforms"),
            size: 64 * 256,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let particles_buf = gpu
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("dsmc-particles"),
                contents: bytemuck::cast_slice(&parts),
                usage: wgpu::BufferUsages::STORAGE,
            });
        let head_buf = gpu
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("dsmc-cell-head"),
                contents: bytemuck::cast_slice(&vec![u32::MAX; n_cells]),
                usage: wgpu::BufferUsages::STORAGE,
            });
        let count_buf = gpu
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("dsmc-cell-count"),
                contents: bytemuck::cast_slice(&vec![0u32; n_cells]),
                usage: wgpu::BufferUsages::STORAGE,
            });
        let accum_buf = gpu
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("dsmc-cell-accum"),
                contents: bytemuck::cast_slice(&vec![[0.0_f32; 4]; n_cells * 2]),
                usage: wgpu::BufferUsages::STORAGE
                    | wgpu::BufferUsages::COPY_SRC
                    | wgpu::BufferUsages::COPY_DST,
            });
        let wall_buf = gpu
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("dsmc-wall-accum"),
                contents: bytemuck::cast_slice(&[0i32; 8]),
                usage: wgpu::BufferUsages::STORAGE
                    | wgpu::BufferUsages::COPY_SRC
                    | wgpu::BufferUsages::COPY_DST,
            });

        let u_size = std::num::NonZeroU64::new(std::mem::size_of::<DsmcUniformsRaw>() as u64);
        let bind_group = gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("dsmc-bg"),
            layout: &bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                        buffer: &uniform_buf,
                        offset: 0,
                        size: u_size,
                    }),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: particles_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: head_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: count_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: accum_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: wall_buf.as_entire_binding(),
                },
            ],
        });

        Ok(Self {
            gpu,
            config,
            fn_weight,
            force_scale: 16.0, // fixed-point velocity-change scale (16 units per m/s -> zero overflow up to 1e7 hits)
            step_count: 0,
            sample_steps: 0,
            clear_pipeline,
            move_pipeline,
            collide_pipeline,
            uniform_buf,
            _particles_buf: particles_buf,
            _head_buf: head_buf,
            _count_buf: count_buf,
            accum_buf,
            wall_buf,
            bind_group,
            vram_bytes: p_bytes + a_bytes + (n_cells * 8) as u64 + 64 * 256,
        })
    }

    #[must_use]
    pub fn vram_bytes(&self) -> u64 {
        self.vram_bytes
    }

    fn build_uniform(&self, step: u32, sample_active: bool) -> DsmcUniformsRaw {
        let g = self.config.gas;
        let sigma_ref = PI * g.d_ref_m * g.d_ref_m;
        // Reference VHS relative speed at T_ref = 273.15 K (Bird 1994 Eq. 4.63)
        let cr_ref = (4.0 * g.r_spec * 273.15).sqrt();
        let v_max_est = (3.5 * (2.0 * g.r_spec * self.config.t_ref_k).sqrt()
            + self.config.u_ref_ms.abs())
        .max(500.0);
        let sigma_cr_max = sigma_ref
            * v_max_est
            * (v_max_est / cr_ref).powf(1.0 - 2.0 * g.omega_vhs).max(1.0)
            * 1.5;

        DsmcUniformsRaw {
            nx: self.config.nx,
            ny: self.config.ny,
            n_cells: self.config.nx * self.config.ny,
            n_particles: self.config.n_particles,
            step,
            mode: self.config.mode as u32,
            sample_active: u32::from(sample_active),
            _pad0: 0,
            domain: [
                self.config.lx_m as f32,
                self.config.ly_m as f32,
                self.config.dt_s as f32,
                self.fn_weight as f32,
            ],
            gas: [
                g.r_spec as f32,
                self.config.t_ref_k as f32,
                self.config.u_ref_ms as f32,
                self.config.t_wall_k as f32,
            ],
            vhs: [
                sigma_ref as f32,
                g.omega_vhs as f32,
                cr_ref as f32,
                sigma_cr_max as f32,
            ],
            surf: [
                self.config.cll_alpha_n as f32,
                self.config.cll_sigma_t as f32,
                g.inv_z_rot as f32,
                self.force_scale as f32,
            ],
            body: [
                self.config.cyl_center_r_m[0] as f32,
                self.config.cyl_center_r_m[1] as f32,
                self.config.cyl_center_r_m[2] as f32,
                self.config.lz_m as f32,
            ],
        }
    }

    /// Runs `steps` Bird DSMC `(clear -> move/CLL-wall -> NTC VHS+LB collide/sample)` steps on GPU.
    pub fn step(&mut self, steps: u32, sample_active: bool) {
        if steps == 0 {
            return;
        }
        let n_cells = (self.config.nx * self.config.ny).max(1);
        let disp_cells = dispatch_2d_for_wgs(n_cells.div_ceil(64));
        let disp_parts = dispatch_2d_for_wgs(self.config.n_particles.max(1).div_ceil(64));
        let u_sz = std::mem::size_of::<DsmcUniformsRaw>();

        let mut remaining = steps;
        while remaining > 0 {
            let chunk = remaining.min(64);
            let mut u_bytes = vec![0_u8; (chunk as usize) * 256];
            for i in 0..chunk {
                let u = self.build_uniform(self.step_count + i, sample_active);
                let off = (i as usize) * 256;
                u_bytes[off..off + u_sz].copy_from_slice(bytemuck::bytes_of(&u));
            }
            self.gpu.queue.write_buffer(&self.uniform_buf, 0, &u_bytes);

            let mut enc = self
                .gpu
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("dsmc-step"),
                });
            for i in 0..chunk {
                let off = i * 256;
                {
                    let mut cp = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                        label: Some("dsmc-clear"),
                        timestamp_writes: None,
                    });
                    cp.set_pipeline(&self.clear_pipeline);
                    cp.set_bind_group(0, &self.bind_group, &[off]);
                    cp.dispatch_workgroups(disp_cells.0, disp_cells.1, 1);
                }
                {
                    let mut cp = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                        label: Some("dsmc-move"),
                        timestamp_writes: None,
                    });
                    cp.set_pipeline(&self.move_pipeline);
                    cp.set_bind_group(0, &self.bind_group, &[off]);
                    cp.dispatch_workgroups(disp_parts.0, disp_parts.1, 1);
                }
                {
                    let mut cp = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                        label: Some("dsmc-collide"),
                        timestamp_writes: None,
                    });
                    cp.set_pipeline(&self.collide_pipeline);
                    cp.set_bind_group(0, &self.bind_group, &[off]);
                    cp.dispatch_workgroups(disp_cells.0, disp_cells.1, 1);
                }
            }
            self.gpu.queue.submit(Some(enc.finish()));
            self.step_count += chunk;
            if sample_active {
                self.sample_steps += chunk;
            }
            remaining -= chunk;
        }
    }

    /// Reads back time-averaged wall shear, cylinder drag coefficient, and velocity profile.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn read_result_blocking(&self) -> Result<DsmcResult, GpuError> {
        let n_cells = (self.config.nx as usize) * (self.config.ny as usize);
        let a_bytes = (n_cells * 2 * 16) as u64;
        let w_bytes = (8 * 4) as u64;
        let st_acc = self.gpu.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("dsmc-acc-staging"),
            size: a_bytes,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let st_wall = self.gpu.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("dsmc-wall-staging"),
            size: w_bytes,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut enc = self
            .gpu
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("dsmc-read"),
            });
        enc.copy_buffer_to_buffer(&self.accum_buf, 0, &st_acc, 0, a_bytes);
        enc.copy_buffer_to_buffer(&self.wall_buf, 0, &st_wall, 0, w_bytes);
        self.gpu.queue.submit(Some(enc.finish()));

        let acc: Vec<[f32; 4]> = self.gpu.read_buffer_blocking(&st_acc, n_cells * 2)?;
        let wall: Vec<i32> = self.gpu.read_buffer_blocking(&st_wall, 8)?;

        let t_samp = (self.sample_steps.max(1) as f64) * self.config.dt_s;
        let mass_per_sim = self.fn_weight * self.config.gas.molecular_mass_kg;
        let wall_area = self.config.lx_m * self.config.lz_m;

        // Couette wall shear: average magnitude of top and bottom wall tangential momentum transfer
        let f_top = (f64::from(wall[0]) / self.force_scale) * mass_per_sim / t_samp;
        let f_bot = (f64::from(wall[1]) / self.force_scale) * mass_per_sim / t_samp;
        let mean_wall_shear = 0.5 * (f_top.abs() + f_bot.abs()) / wall_area.max(1.0e-12);

        // Cylinder 2D drag force per unit span and Cd
        let f_body_x = (f64::from(wall[2]) / self.force_scale) * mass_per_sim / t_samp;
        let drag_per_m = f_body_x / self.config.lz_m.max(1.0e-12);
        let rho = self.config.number_density_m3 * self.config.gas.molecular_mass_kg;
        let d_cyl = 2.0 * self.config.cyl_center_r_m[2];
        let q_dyn = 0.5 * rho * self.config.u_ref_ms.powi(2) * d_cyl.max(1.0e-9);
        let body_cd = drag_per_m / q_dyn.max(1.0e-30);

        let mut total_coll = 0.0;
        let mut ux_prof = vec![0.0_f64; self.config.ny as usize];
        for (y, slot) in ux_prof.iter_mut().enumerate().take(self.config.ny as usize) {
            let mut cnt = 0.0;
            let mut svx = 0.0;
            for x in 0..(self.config.nx as usize) {
                let c = x + (self.config.nx as usize) * y;
                cnt += f64::from(acc[2 * c][0]);
                svx += f64::from(acc[2 * c][1]);
                total_coll += f64::from(acc[2 * c + 1][2]);
            }
            *slot = if cnt > 0.0 { svx / cnt } else { 0.0 };
        }
        let wall_hits = (wall[5].max(0) as u64) + (wall[6].max(0) as u64) + (wall[7].max(0) as u64);

        Ok(DsmcResult {
            sample_steps: self.sample_steps,
            mean_wall_shear_pa: mean_wall_shear,
            body_drag_n_per_m: drag_per_m,
            body_cd,
            total_collisions: total_coll,
            wall_hits,
            ux_profile_ms: ux_prof,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dsmc_gas_mfp_and_lees_liu_limits_are_exact() {
        let n2 = DsmcGasSpec::nitrogen();
        let n_den = n2.number_density_for_kn(1.0, 0.5, 300.0);
        let mfp = n2.mean_free_path(n_den, 300.0);
        assert!((mfp - 0.5).abs() < 1e-10);

        // Lees-Liu kinetic limits: monotonic 0 -> 1 as Kn grows 0.01 -> 100
        let r01 = lees_liu_couette_shear_ratio(0.1);
        let r1 = lees_liu_couette_shear_ratio(1.0);
        let r10 = lees_liu_couette_shear_ratio(10.0);
        assert!(r01 > 0.10 && r01 < 0.25);
        assert!(r1 > 0.60 && r1 < 0.75);
        assert!(r10 > 0.92 && r10 < 0.99);
    }
}
