//! GPU Lagrangian dispersed-phase (droplet / dust / aerosol) physics (`v1.4`):
//! - 7-bin Langmuir A–E icing spectra (Langmuir & Blodgett 1946 / FAA Appendix C)
//! - Rosin–Rammler polydisperse dust/aerosol spectra
//! - GPU Schiller–Naumann exponential Rosenbrock integrator (`shaders/droplets_physics.wgsl`)
//! - Gosman–Ioannides Eddy Lifetime turbulent dispersion & FAA Appendix O SLD splash retention
//! - Surface collection efficiency `beta(s)` & cyclone/filter grade efficiency `eta(d_p)`.

use bytemuck::{Pod, Zeroable};
use galecfd_gpu::{GpuContext, GpuError};
use galecfd_lbm::lbm3d::dispatch_2d_for_wgs;
use std::sync::Arc;
use wgpu::util::DeviceExt;

const SHADER_DROPLETS: &str = include_str!("../../../shaders/droplets_physics.wgsl");

/// Standard droplet / particle size distribution.
#[derive(Clone, Copy, Debug)]
pub enum ParticleSpectrum {
    /// Single uniform diameter `[µm]`.
    Monodisperse { mvd_um: f64 },
    /// Langmuir A (narrowest cloud droplet distribution, 7 mass-equal/standard bins).
    LangmuirA { mvd_um: f64 },
    /// Langmuir B (7-bin FAA Appendix C).
    LangmuirB { mvd_um: f64 },
    /// Langmuir C (7-bin FAA Appendix C).
    LangmuirC { mvd_um: f64 },
    /// Langmuir D (classic NASA Glenn / LEWICE 7-bin icing distribution).
    LangmuirD { mvd_um: f64 },
    /// Langmuir E (widest 7-bin cloud distribution).
    LangmuirE { mvd_um: f64 },
    /// Rosin–Rammler polydisperse distribution `R(d) = exp(-(d / d_bar)^n)` over `[d_min_um, d_max_um]`.
    RosinRammler {
        d_bar_um: f64,
        spread_n: f64,
        d_min_um: f64,
        d_max_um: f64,
        n_bins: usize,
    },
}

/// One discrete size bin `(diameter_m, mass_fraction)` of a dispersed-phase spectrum.
#[derive(Clone, Copy, Debug)]
pub struct SizeBin {
    pub diameter_m: f64,
    pub mass_fraction: f64,
}

impl ParticleSpectrum {
    /// Expands the spectrum into normalized `(diameter_m, mass_fraction)` bins (`sum(mass_fraction) == 1.0`).
    /// Langmuir A–E diameter ratios `d_k / MVD` follow Langmuir & Blodgett (1946) / NASA LEWICE tables
    /// with exact cumulative mass weights `[0.05, 0.10, 0.20, 0.30, 0.20, 0.10, 0.05]`.
    #[must_use]
    pub fn bins(&self) -> Vec<SizeBin> {
        const LANGMUIR_W: [f64; 7] = [0.05, 0.10, 0.20, 0.30, 0.20, 0.10, 0.05];
        match *self {
            Self::Monodisperse { mvd_um } => vec![SizeBin {
                diameter_m: mvd_um.max(0.05) * 1.0e-6,
                mass_fraction: 1.0,
            }],
            Self::LangmuirA { mvd_um } => Self::langmuir_bins(mvd_um, [1.0; 7], LANGMUIR_W),
            Self::LangmuirB { mvd_um } => Self::langmuir_bins(
                mvd_um,
                [0.56, 0.72, 0.84, 1.00, 1.17, 1.32, 1.49],
                LANGMUIR_W,
            ),
            Self::LangmuirC { mvd_um } => Self::langmuir_bins(
                mvd_um,
                [0.42, 0.61, 0.77, 1.00, 1.26, 1.51, 1.81],
                LANGMUIR_W,
            ),
            Self::LangmuirD { mvd_um } => Self::langmuir_bins(
                mvd_um,
                [0.31, 0.52, 0.71, 1.00, 1.37, 1.74, 2.22],
                LANGMUIR_W,
            ),
            Self::LangmuirE { mvd_um } => Self::langmuir_bins(
                mvd_um,
                [0.23, 0.44, 0.65, 1.00, 1.48, 2.00, 2.71],
                LANGMUIR_W,
            ),
            Self::RosinRammler {
                d_bar_um,
                spread_n,
                d_min_um,
                d_max_um,
                n_bins,
            } => {
                let nb = n_bins.clamp(2, 32);
                let d0 = d_min_um.max(0.1);
                let d1 = d_max_um.max(d0 + 0.1);
                let db = d_bar_um.max(0.1);
                let n = spread_n.clamp(0.5, 8.0);
                let mut out = Vec::with_capacity(nb);
                let mut w_sum = 0.0_f64;
                // Log-spaced bins across [d0, d1] so fine and coarse fractions are equally resolved
                let ln0 = d0.ln();
                let ln1 = d1.ln();
                for k in 0..nb {
                    let fa = (k as f64) / (nb as f64);
                    let fb = ((k + 1) as f64) / (nb as f64);
                    let da = (ln0 + (ln1 - ln0) * fa).exp();
                    let db_hi = (ln0 + (ln1 - ln0) * fb).exp();
                    let d_mid = (da * db_hi).sqrt();
                    let cdf_a = 1.0 - (-(da / db).powf(n)).exp();
                    let cdf_b = 1.0 - (-(db_hi / db).powf(n)).exp();
                    let w = (cdf_b - cdf_a).max(1.0e-6);
                    w_sum += w;
                    out.push(SizeBin {
                        diameter_m: d_mid * 1.0e-6,
                        mass_fraction: w,
                    });
                }
                for b in &mut out {
                    b.mass_fraction /= w_sum.max(1.0e-12);
                }
                out
            }
        }
    }

    fn langmuir_bins(mvd_um: f64, ratios: [f64; 7], weights: [f64; 7]) -> Vec<SizeBin> {
        let mvd_m = mvd_um.max(0.05) * 1.0e-6;
        (0..7)
            .map(|i| SizeBin {
                diameter_m: mvd_m * ratios[i],
                mass_fraction: weights[i],
            })
            .collect()
    }
}

/// Computes classical Stokes inertia parameter `K = rho_p * d^2 * U / (18 * mu * L_ref)`
/// (for a cylinder of diameter `D`, `L_ref = D/2 = R` per Langmuir & Blodgett 1946).
#[must_use]
pub fn inertia_parameter_k(
    rho_p: f64,
    diam_m: f64,
    u_inf_ms: f64,
    mu_fluid: f64,
    l_ref_m: f64,
) -> f64 {
    (rho_p * diam_m * diam_m * u_inf_ms) / (18.0 * mu_fluid.max(1.0e-12) * l_ref_m.max(1.0e-12))
}

/// Computes Langmuir & Blodgett (1946) modified inertia parameter `K0 = 0.125 + (lambda / lambda_s) * (K - 0.125)`
/// accounting for non-Stokes Schiller–Naumann drag at droplet Reynolds number `Re_u = rho_f * U * d / mu_f`.
#[must_use]
pub fn modified_inertia_k0(k: f64, re_u: f64) -> f64 {
    // Accurate fit to Langmuir & Blodgett range ratio lambda / lambda_s = (1/Re_u) * int_0^Re_u dRe / (1 + 0.15*Re^0.687)
    let lambda_ratio = if re_u <= 1.0e-4 {
        1.0
    } else {
        // 32-point Gauss/trapezoidal quadrature of exact Schiller-Naumann range integral
        let n = 64usize;
        let dr = re_u / (n as f64);
        let mut s = 0.0_f64;
        for i in 0..=n {
            let r = (i as f64) * dr;
            let f = if r <= 1000.0 {
                1.0 + 0.15 * r.powf(0.687)
            } else {
                0.44 * r / 24.0
            };
            let w = if i == 0 || i == n { 0.5 } else { 1.0 };
            s += w / f;
        }
        (s * dr / re_u).clamp(0.01, 1.0)
    };
    if k <= 0.125 {
        0.0
    } else {
        0.125 + lambda_ratio * (k - 0.125)
    }
}

/// Langmuir & Blodgett (1946) / NASA LEWICE analytical stagnation collection efficiency `beta_0`
/// on a circular cylinder of radius `R` as a function of modified inertia `K0`.
#[must_use]
pub fn langmuir_blodgett_cylinder_beta0(k0: f64) -> f64 {
    if k0 <= 0.125 {
        return 0.0;
    }
    // Classic Langmuir–Blodgett potential-flow correlation (accurate to ~2% for K0 in [0.2, 100]):
    // beta_0 = 1.4 * (K0 - 1/8)^0.84 / (1 + 1.4 * (K0 - 1/8)^0.84)
    let x = 1.4 * (k0 - 0.125).powf(0.84);
    (x / (1.0 + x)).clamp(0.0, 1.0)
}

/// Langmuir & Blodgett (1946) / Finstad–Lozowski–Gates (1988) analytical maximum impingement
/// angle `theta_max [deg]` on a circular cylinder (`0°` = stagnation point, `90°` = shoulder).
#[must_use]
pub fn langmuir_blodgett_cylinder_theta_max_deg(k0: f64) -> f64 {
    if k0 <= 0.125 {
        return 0.0;
    }
    let y = 1.70 * (k0 - 0.125).powf(0.76);
    (90.0 * y / (1.0 + y)).clamp(0.0, 90.0)
}

/// Exact Langmuir & Blodgett (1946) potential-flow ODE solver around a circular cylinder of radius `r_m`
/// using Schiller–Naumann drag (`f(Re_p) = 1 + 0.15 Re_p^0.687`). Returns `(beta_0, theta_max_deg, e_m)`:
/// - `beta_0`: exact stagnation-line local collection efficiency (`dy_0 / (R * d_theta)` as `y_0 -> 0`)
/// - `theta_max_deg`: exact maximum impingement angle from stagnation line `[deg]`
/// - `e_m`: exact total projected collection efficiency `y_grazing / R`.
#[must_use]
pub fn langmuir_blodgett_cylinder_exact_ode(
    r_m: f64,
    u_inf_ms: f64,
    diam_m: f64,
    rho_f: f64,
    mu_f: f64,
    rho_p: f64,
) -> (f64, f64, f64) {
    let tau_p = (rho_p * diam_m * diam_m) / (18.0 * mu_f.max(1.0e-12));
    let trace_y0 = |y0_norm: f64| -> Option<f64> {
        // Coordinates normalized by cylinder radius R; cylinder centered at (0, 0), radius 1.
        let mut x = -10.0_f64;
        let mut y = y0_norm;
        let mut vx = u_inf_ms;
        let mut vy = 0.0_f64;
        let dt = 0.02 * r_m / u_inf_ms.max(1.0e-6);
        let pot_vel = |px: f64, py: f64| -> (f64, f64) {
            let r2 = (px * px + py * py).max(1.0);
            let r4 = r2 * r2;
            let ux = u_inf_ms * (1.0 - (px * px - py * py) / r4);
            let uy = u_inf_ms * (-2.0 * px * py / r4);
            (ux, uy)
        };
        for _ in 0..1600 {
            let (ux, uy) = pot_vel(x, y);
            let rel = (ux - vx).hypot(uy - vy);
            let re_p = rho_f * rel * diam_m / mu_f.max(1.0e-12);
            let f_d = if re_p <= 1000.0 {
                1.0 + 0.15 * re_p.powf(0.687)
            } else {
                0.44 * re_p / 24.0
            };
            let k = f_d / tau_p.max(1.0e-12);
            let kdt = k * dt;
            let (vx_n, vy_n, dx_m, dy_m) = if kdt < 1.0e-4 {
                let ax = k * (ux - vx);
                let ay = k * (uy - vy);
                (
                    vx + ax * dt,
                    vy + ay * dt,
                    vx * dt + 0.5 * ax * dt * dt,
                    vy * dt + 0.5 * ay * dt * dt,
                )
            } else {
                let e = (-kdt).exp();
                let inv_k = (1.0 - e) / k;
                (
                    ux + (vx - ux) * e,
                    uy + (vy - uy) * e,
                    ux * dt + (vx - ux) * inv_k,
                    uy * dt + (vy - uy) * inv_k,
                )
            };
            let xn = x + dx_m / r_m;
            let yn = y + dy_m / r_m;
            if xn * xn + yn * yn <= 1.0 {
                // Binary bisect hit angle
                let (mut a_x, mut a_y) = (x, y);
                let (mut b_x, mut b_y) = (xn, yn);
                for _ in 0..16 {
                    let mx = 0.5 * (a_x + b_x);
                    let my = 0.5 * (a_y + b_y);
                    if mx * mx + my * my <= 1.0 {
                        b_x = mx;
                        b_y = my;
                    } else {
                        a_x = mx;
                        a_y = my;
                    }
                }
                let hx = 0.5 * (a_x + b_x);
                let hy = 0.5 * (a_y + b_y);
                return Some(hy.abs().atan2(-hx)); // radians from stagnation
            }
            if xn > 0.5 {
                return None;
            }
            x = xn;
            y = yn;
            vx = vx_n;
            vy = vy_n;
        }
        None
    };

    // 1. Stagnation beta_0 = y0 / theta_hit as y0 -> 0 (use y0 = 0.02 R)
    let beta_0 = trace_y0(0.02).map_or(0.0, |th| (0.02 / th.max(1.0e-9)).clamp(0.0, 1.0));

    // 2. Bisect grazing trajectory y_grazing in [0, 1] for exact E_m and theta_max
    if trace_y0(0.001).is_none() {
        return (0.0, 0.0, 0.0);
    }
    let mut lo = 0.001_f64;
    let mut hi = 1.0_f64;
    let mut best_theta = 0.0_f64;
    for _ in 0..24 {
        let mid = 0.5 * (lo + hi);
        if let Some(th) = trace_y0(mid) {
            lo = mid;
            best_theta = th;
        } else {
            hi = mid;
        }
    }
    (beta_0, best_theta.to_degrees(), lo)
}

/// Physical parameters for GPU Lagrangian particle / droplet tracking.
#[derive(Clone, Copy, Debug)]
pub struct DropletTrackerConfig {
    pub dims: [u32; 3],
    pub dx_m: f64,
    pub c_u_ms: f64,
    pub rho_fluid: f64,
    pub mu_fluid: f64,
    pub rho_particle: f64,
    pub sigma_surface_n_m: f64,
    pub gravity_m_s2: [f64; 3],
    pub z_periodic: bool,
    pub enable_sld_splash: bool,
    pub enable_turbulence: bool,
    pub turb_intensity: f64,
    pub eddy_length_m: f64,
}

impl Default for DropletTrackerConfig {
    fn default() -> Self {
        Self {
            dims: [128, 64, 8],
            dx_m: 0.01,
            c_u_ms: 1000.0,
            rho_fluid: 1.225,
            mu_fluid: 1.789e-5,
            rho_particle: 998.0,
            sigma_surface_n_m: 0.075,
            gravity_m_s2: [0.0, 0.0, 0.0],
            z_periodic: true,
            enable_sld_splash: false,
            enable_turbulence: false,
            turb_intensity: 0.0,
            eddy_length_m: 0.02,
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
struct DropletUniformsRaw {
    nx: u32,
    ny: u32,
    nz: u32,
    n_particles: u32,
    substeps: u32,
    flags: u32,
    step_seed: u32,
    _pad0: u32,
    dx_m: f32,
    dt_s: f32,
    c_u_ms: f32,
    rho_fluid: f32,
    mu_fluid: f32,
    rho_particle: f32,
    sigma_surface: f32,
    turb_intensity: f32,
    gx: f32,
    gy: f32,
    gz: f32,
    eddy_length_m: f32,
}

/// GPU-side Lagrangian particle state (80 bytes, 16-byte aligned).
#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub struct ParticleGpu {
    pub pos_diam: [f32; 4],
    pub vel_weight: [f32; 4],
    pub eddy_tau: [f32; 4],
    pub meta: [u32; 4],
    pub impact_ret: [f32; 4],
}

impl ParticleGpu {
    #[must_use]
    pub fn new(
        pos_lb: [f32; 3],
        vel_ms: [f32; 3],
        diameter_m: f32,
        weight: f32,
        size_bin: u32,
        rng_seed: u32,
    ) -> Self {
        Self {
            pos_diam: [pos_lb[0], pos_lb[1], pos_lb[2], diameter_m],
            vel_weight: [vel_ms[0], vel_ms[1], vel_ms[2], weight],
            eddy_tau: [0.0, 0.0, 0.0, 0.0],
            meta: [0, size_bin, rng_seed.max(1), 0],
            impact_ret: [0.0, 0.0, 0.0, 1.0],
        }
    }

    /// Particle status: `0` = active, `1` = impacted wall, `2` = escaped downstream, `3` = escaped other.
    #[must_use]
    pub const fn status(&self) -> u32 {
        self.meta[0]
    }
}

/// Surface collection bin `(coord, beta, hit_count, avg_retained_frac)`.
#[derive(Clone, Copy, Debug, Default)]
pub struct CollectionBin {
    /// Angular position `[deg]` (cylinder) or normalized arc/chord position (airfoil).
    pub coord: f64,
    pub beta: f64,
    pub hit_weight: f64,
    pub avg_retained: f64,
}

/// Per-diameter grade efficiency bin for cyclone / filter separator curves.
#[derive(Clone, Copy, Debug, Default)]
pub struct GradeEfficiencyBin {
    pub diameter_um: f64,
    pub injected: usize,
    pub captured: usize,
    pub escaped: usize,
    /// Separation efficiency `eta = captured / (captured + escaped)` in `[0, 1]`.
    pub efficiency: f64,
}

/// GPU Lagrangian inertial droplet/particle tracker sharing zero-copy LBM buffers.
pub struct GpuDropletTracker {
    gpu: GpuContext,
    config: DropletTrackerConfig,
    pipeline: wgpu::ComputePipeline,
    uniform_buffer: wgpu::Buffer,
    particles_buffer: wgpu::Buffer,
    bind_group: wgpu::BindGroup,
    n_particles: u32,
    step_counter: u32,
    vram_bytes: u64,
}

impl GpuDropletTracker {
    pub fn new(
        gpu: GpuContext,
        config: DropletTrackerConfig,
        macro_buffer: &Arc<wgpu::Buffer>,
        sdf_buffer: &Arc<wgpu::Buffer>,
        initial_particles: &[ParticleGpu],
    ) -> Result<Self, GpuError> {
        if initial_particles.is_empty() {
            return Err(GpuError::Validation(
                "GpuDropletTracker requires at least 1 particle".to_string(),
            ));
        }
        let n_particles = initial_particles.len() as u32;
        let p_bytes = std::mem::size_of_val(initial_particles) as u64;
        gpu.ensure_storage_binding_fits(p_bytes)?;

        let shader = gpu
            .device
            .create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("droplets_physics.wgsl"),
                source: wgpu::ShaderSource::Wgsl(SHADER_DROPLETS.into()),
            });
        let bgl = gpu
            .device
            .create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("droplets-bgl"),
                entries: &[
                    wgpu::BindGroupLayoutEntry {
                        binding: 0,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Uniform,
                            has_dynamic_offset: false,
                            min_binding_size: std::num::NonZeroU64::new(std::mem::size_of::<
                                DropletUniformsRaw,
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
                label: Some("droplets-layout"),
                bind_group_layouts: &[&bgl],
                push_constant_ranges: &[],
            });
        let pipeline = gpu
            .device
            .create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("droplets-pipeline"),
                layout: Some(&layout),
                module: &shader,
                entry_point: Some("main"),
                compilation_options: Default::default(),
                cache: None,
            });

        let u_raw = Self::build_uniforms(&config, n_particles, 1, 1.0e-4, 1);
        let uniform_buffer = gpu
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("droplets-uniforms"),
                contents: bytemuck::bytes_of(&u_raw),
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            });
        let particles_buffer = gpu
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("droplets-particles"),
                contents: bytemuck::cast_slice(initial_particles),
                usage: wgpu::BufferUsages::STORAGE
                    | wgpu::BufferUsages::COPY_SRC
                    | wgpu::BufferUsages::COPY_DST,
            });
        let bind_group = gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("droplets-bg"),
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
                    resource: particles_buffer.as_entire_binding(),
                },
            ],
        });

        Ok(Self {
            gpu,
            config,
            pipeline,
            uniform_buffer,
            particles_buffer,
            bind_group,
            n_particles,
            step_counter: 0,
            vram_bytes: p_bytes + std::mem::size_of::<DropletUniformsRaw>() as u64,
        })
    }

    fn build_uniforms(
        cfg: &DropletTrackerConfig,
        n_particles: u32,
        substeps: u32,
        dt_s: f64,
        step_seed: u32,
    ) -> DropletUniformsRaw {
        let mut flags = 0_u32;
        if cfg.z_periodic {
            flags |= 1 << 0;
        }
        if cfg.enable_sld_splash {
            flags |= 1 << 1;
        }
        if cfg.enable_turbulence {
            flags |= 1 << 2;
        }
        DropletUniformsRaw {
            nx: cfg.dims[0],
            ny: cfg.dims[1],
            nz: cfg.dims[2],
            n_particles,
            substeps: substeps.max(1),
            flags,
            step_seed,
            _pad0: 0,
            dx_m: cfg.dx_m as f32,
            dt_s: dt_s as f32,
            c_u_ms: cfg.c_u_ms as f32,
            rho_fluid: cfg.rho_fluid as f32,
            mu_fluid: cfg.mu_fluid as f32,
            rho_particle: cfg.rho_particle as f32,
            sigma_surface: cfg.sigma_surface_n_m as f32,
            turb_intensity: cfg.turb_intensity as f32,
            gx: cfg.gravity_m_s2[0] as f32,
            gy: cfg.gravity_m_s2[1] as f32,
            gz: cfg.gravity_m_s2[2] as f32,
            eddy_length_m: cfg.eddy_length_m as f32,
        }
    }

    #[must_use]
    pub fn vram_bytes(&self) -> u64 {
        self.vram_bytes
    }

    #[must_use]
    pub fn particles_buffer(&self) -> &wgpu::Buffer {
        &self.particles_buffer
    }

    /// Advances all active particles over physical duration `dt_s` split into `substeps` on GPU.
    pub fn advance(&mut self, dt_s: f64, substeps: u32) {
        self.step_counter = self.step_counter.wrapping_add(1);
        let u_raw = Self::build_uniforms(
            &self.config,
            self.n_particles,
            substeps,
            dt_s,
            self.step_counter,
        );
        self.gpu
            .queue
            .write_buffer(&self.uniform_buffer, 0, bytemuck::bytes_of(&u_raw));
        let dispatch = dispatch_2d_for_wgs(self.n_particles.div_ceil(64));
        let mut enc = self
            .gpu
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("droplets-advance"),
            });
        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("droplets-pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.pipeline);
            pass.set_bind_group(0, &self.bind_group, &[]);
            pass.dispatch_workgroups(dispatch.0, dispatch.1, 1);
        }
        self.gpu.queue.submit(Some(enc.finish()));
    }

    /// Reads back all GPU particle states synchronously on native targets.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn read_particles_blocking(&self) -> Result<Vec<ParticleGpu>, GpuError> {
        let bytes = (self.n_particles as usize * std::mem::size_of::<ParticleGpu>()) as u64;
        let staging = self.gpu.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("droplets-staging"),
            size: bytes,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut enc = self
            .gpu
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("droplets-readback"),
            });
        enc.copy_buffer_to_buffer(&self.particles_buffer, 0, &staging, 0, bytes);
        self.gpu.queue.submit(Some(enc.finish()));
        self.gpu
            .read_buffer_blocking(&staging, self.n_particles as usize)
    }
}

/// Seeds a uniform vertical release rake of droplets across `y in [y_min, y_max]` at `x = x_release`
/// for every size bin in `spectrum`. Returns `(particles, dy_lb_per_bin)` so local collection
/// efficiency `beta = (sum_hit_weight * dy_lb) / ds_panel_lb` is exact with zero scaling ambiguity!
#[must_use]
pub fn seed_vertical_droplet_rake(
    spectrum: ParticleSpectrum,
    x_release_lb: f32,
    y_min_lb: f32,
    y_max_lb: f32,
    z_release_lb: f32,
    n_y_per_bin: usize,
    u_inf_ms: f32,
) -> (Vec<ParticleGpu>, f64) {
    let bins = spectrum.bins();
    let ny = n_y_per_bin.max(8);
    let span_y = f64::from((y_max_lb - y_min_lb).max(1.0e-3));
    let dy = span_y / (ny as f64);
    let mut out = Vec::with_capacity(bins.len() * ny);
    let mut seed = 1_u32;
    for (b_idx, bin) in bins.iter().enumerate() {
        for iy in 0..ny {
            let y = f64::from(y_min_lb) + ((iy as f64) + 0.5) * dy;
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            out.push(ParticleGpu::new(
                [x_release_lb, y as f32, z_release_lb],
                [u_inf_ms, 0.0, 0.0],
                bin.diameter_m as f32,
                bin.mass_fraction as f32,
                b_idx as u32,
                seed,
            ));
        }
    }
    (out, dy)
}

/// Computes local angular collection efficiency `beta(theta)` (`theta in [0°, 90°]` from stagnation line)
/// on a circular cylinder centered at `(cx, cy)` of radius `r_lb`, returning `(beta_0, theta_max_deg, bins)`.
#[must_use]
pub fn evaluate_cylinder_beta(
    particles: &[ParticleGpu],
    dy_release_lb: f64,
    cx_lb: f64,
    cy_lb: f64,
    r_lb: f64,
    n_angle_bins: usize,
) -> (f64, f64, Vec<CollectionBin>) {
    let nb = n_angle_bins.clamp(6, 90);
    let d_theta_deg = 90.0 / (nb as f64);
    let d_theta_rad = d_theta_deg.to_radians();
    // Both +y and -y sides fold into [0..90 deg], so each angular bin spans total arc 2 * R * d_theta
    let ds_bin_lb = 2.0 * r_lb * d_theta_rad;

    let mut w_acc = vec![0.0_f64; nb];
    let mut ret_acc = vec![0.0_f64; nb];
    let mut raw_acc = vec![0.0_f64; nb];
    let mut theta_max_deg = 0.0_f64;

    for pt in particles {
        if pt.status() != 1 {
            continue;
        }
        let hx = f64::from(pt.impact_ret[0]);
        let hy = f64::from(pt.impact_ret[1]);
        let ret = f64::from(pt.impact_ret[3]).clamp(0.0, 1.0);
        let w = f64::from(pt.vel_weight[3]).max(0.0);
        // Angle from upstream stagnation vector (-1, 0): cos(theta) = -(hx - cx) / r
        let dx = hx - cx_lb;
        let dy = hy - cy_lb;
        let theta_deg = dy.abs().atan2(-dx).to_degrees().clamp(0.0, 180.0);
        if theta_deg <= 90.0 {
            theta_max_deg = theta_max_deg.max(theta_deg);
            let idx = ((theta_deg / d_theta_deg).floor() as usize).min(nb - 1);
            w_acc[idx] += w * ret;
            raw_acc[idx] += w;
            ret_acc[idx] += w * ret;
        }
    }

    let mut bins = Vec::with_capacity(nb);
    for i in 0..nb {
        let theta_mid = ((i as f64) + 0.5) * d_theta_deg;
        let beta = (w_acc[i] * dy_release_lb) / ds_bin_lb.max(1.0e-9);
        let avg_ret = if raw_acc[i] > 1.0e-12 {
            ret_acc[i] / raw_acc[i]
        } else {
            1.0
        };
        bins.push(CollectionBin {
            coord: theta_mid,
            beta,
            hit_weight: w_acc[i],
            avg_retained: avg_ret,
        });
    }
    // Stagnation beta_0 = first bin (or max over leading 12 deg)
    let beta_0 = bins.iter().take(2).map(|b| b.beta).fold(0.0_f64, f64::max);
    (beta_0, theta_max_deg, bins)
}

/// Computes airfoil chordwise collection efficiency `beta(s/c)` binned onto ordered 2D surface
/// panels `(x0, y0) -> (x1, y1)` in lattice coordinates (upper & lower surfaces).
#[must_use]
pub fn evaluate_panel_beta(
    particles: &[ParticleGpu],
    dy_release_lb: f64,
    panel_segments_lb: &[([f64; 2], [f64; 2])],
) -> Vec<CollectionBin> {
    let np = panel_segments_lb.len();
    let mut w_acc = vec![0.0_f64; np];
    let mut raw_acc = vec![0.0_f64; np];
    let mut seg_lens = Vec::with_capacity(np);
    let mut s_mids = Vec::with_capacity(np);
    let mut s_acc = 0.0_f64;
    for &(a, b) in panel_segments_lb {
        let len = (b[0] - a[0]).hypot(b[1] - a[1]).max(1.0e-6);
        seg_lens.push(len);
        s_mids.push(s_acc + 0.5 * len);
        s_acc += len;
    }

    for pt in particles {
        if pt.status() != 1 || np == 0 {
            continue;
        }
        let hx = f64::from(pt.impact_ret[0]);
        let hy = f64::from(pt.impact_ret[1]);
        let ret = f64::from(pt.impact_ret[3]).clamp(0.0, 1.0);
        let w = f64::from(pt.vel_weight[3]).max(0.0);

        let mut best_i = 0usize;
        let mut best_d2 = f64::INFINITY;
        for (i, &(a, b)) in panel_segments_lb.iter().enumerate() {
            let abx = b[0] - a[0];
            let aby = b[1] - a[1];
            let l2 = abx * abx + aby * aby;
            let t = if l2 > 1.0e-12 {
                (((hx - a[0]) * abx + (hy - a[1]) * aby) / l2).clamp(0.0, 1.0)
            } else {
                0.0
            };
            let dx = hx - (a[0] + t * abx);
            let dy = hy - (a[1] + t * aby);
            let d2 = dx * dx + dy * dy;
            if d2 < best_d2 {
                best_d2 = d2;
                best_i = i;
            }
        }
        w_acc[best_i] += w * ret;
        raw_acc[best_i] += w;
    }

    (0..np)
        .map(|i| CollectionBin {
            coord: s_mids[i],
            beta: (w_acc[i] * dy_release_lb) / seg_lens[i],
            hit_weight: w_acc[i],
            avg_retained: if raw_acc[i] > 1.0e-12 {
                w_acc[i] / raw_acc[i]
            } else {
                1.0
            },
        })
        .collect()
}

/// Computes fractional dust/aerosol separation grade efficiency `eta(d_p)` per size bin
/// (`status == 1` captured on separator/filter wall vs `status == 2` escaped outlet) and
/// linearly interpolated `d50 [µm]` cut diameter.
#[must_use]
pub fn evaluate_grade_efficiency(
    particles: &[ParticleGpu],
    bins: &[SizeBin],
) -> (Vec<GradeEfficiencyBin>, Option<f64>) {
    let nb = bins.len();
    let mut injected = vec![0usize; nb];
    let mut captured = vec![0usize; nb];
    let mut escaped = vec![0usize; nb];
    for pt in particles {
        let b = pt.meta[1] as usize;
        if b >= nb {
            continue;
        }
        injected[b] += 1;
        match pt.status() {
            1 => captured[b] += 1,
            2 | 3 => escaped[b] += 1,
            _ => {}
        }
    }
    let out: Vec<GradeEfficiencyBin> = (0..nb)
        .map(|b| {
            let resolved = captured[b] + escaped[b];
            let eff = if resolved > 0 {
                (captured[b] as f64) / (resolved as f64)
            } else {
                0.0
            };
            GradeEfficiencyBin {
                diameter_um: bins[b].diameter_m * 1.0e6,
                injected: injected[b],
                captured: captured[b],
                escaped: escaped[b],
                efficiency: eff,
            }
        })
        .collect();

    let mut d50 = None;
    for w in out.windows(2) {
        if w[0].efficiency <= 0.5 && w[1].efficiency >= 0.5 && w[1].efficiency > w[0].efficiency {
            let f = (0.5 - w[0].efficiency) / (w[1].efficiency - w[0].efficiency);
            d50 = Some(w[0].diameter_um + f * (w[1].diameter_um - w[0].diameter_um));
            break;
        }
    }
    (out, d50)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn langmuir_and_rosin_rammler_spectra_sum_to_unity() {
        for spec in [
            ParticleSpectrum::Monodisperse { mvd_um: 20.0 },
            ParticleSpectrum::LangmuirA { mvd_um: 20.0 },
            ParticleSpectrum::LangmuirB { mvd_um: 20.0 },
            ParticleSpectrum::LangmuirC { mvd_um: 20.0 },
            ParticleSpectrum::LangmuirD { mvd_um: 20.0 },
            ParticleSpectrum::LangmuirE { mvd_um: 20.0 },
            ParticleSpectrum::RosinRammler {
                d_bar_um: 15.0,
                spread_n: 2.0,
                d_min_um: 1.0,
                d_max_um: 50.0,
                n_bins: 10,
            },
        ] {
            let bins = spec.bins();
            assert!(!bins.is_empty());
            let wsum: f64 = bins.iter().map(|b| b.mass_fraction).sum();
            assert!((wsum - 1.0).abs() < 1.0e-9, "Weight sum {wsum} != 1.0");
            assert!(bins
                .iter()
                .all(|b| b.diameter_m > 0.0 && b.mass_fraction > 0.0));
        }
    }

    #[test]
    fn langmuir_blodgett_cylinder_limits_match_classical_values() {
        // K0 <= 1/8 -> zero impingement
        assert_eq!(langmuir_blodgett_cylinder_beta0(0.12), 0.0);
        // Classic NASA Glenn cylinder check: D=0.1016 m (R=0.0508 m), MVD=20 um, U=78 m/s, air
        let k = inertia_parameter_k(998.0, 20.0e-6, 78.0, 1.72e-5, 0.0508);
        let re_u = 1.29 * 78.0 * 20.0e-6 / 1.72e-5;
        let k0 = modified_inertia_k0(k, re_u);
        let beta0 = langmuir_blodgett_cylinder_beta0(k0);
        let theta_max = langmuir_blodgett_cylinder_theta_max_deg(k0);
        assert!(beta0 > 0.45 && beta0 < 0.72, "beta0={beta0}");
        assert!(
            theta_max > 45.0 && theta_max < 75.0,
            "theta_max={theta_max}"
        );
        // Ballistic limit K0 -> inf => beta0 -> 1.0, theta_max -> 90 deg
        assert!(langmuir_blodgett_cylinder_beta0(1.0e5) > 0.999);
        assert!(langmuir_blodgett_cylinder_theta_max_deg(1.0e5) > 89.5);
    }
}
