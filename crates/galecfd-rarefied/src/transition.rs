//! Transitional Turbulence & Hybrid LES (`Sigma`, `Vreman`, `DDES/IDDES`, and GPU Langtry–Menter
//! `gamma-Re_theta` laminar-turbulent transition transport).

use bytemuck::{Pod, Zeroable};
use galecfd_gpu::{GpuContext, GpuError};
use galecfd_lbm::lbm3d::dispatch_2d_for_wgs;
use std::f64::consts::PI;
use std::sync::Arc;
use wgpu::util::DeviceExt;

const SHADER_GAMMA_RE_THETA: &str = include_str!("../../../shaders/gamma_re_theta.wgsl");

/// Subgrid-scale / hybrid RANS-LES turbulence model paired with `gamma-Re_theta` intermittency.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum SgsTransitionModel {
    /// Nicoud et al. (2011) Sigma SGS model (vanishes identically in pure 2D shear & solid rotation).
    #[default]
    Sigma = 0,
    /// Vreman (2004) algebraic eddy-viscosity SGS model.
    Vreman = 1,
    /// Spalart et al. (2006) Delayed Detached Eddy Simulation (`DDES / IDDES`) shielding.
    DdesIddes = 2,
}

/// Configuration for the GPU Langtry–Menter `gamma-Re_theta` transition transport solver.
#[derive(Clone, Copy, Debug)]
pub struct TransitionConfig {
    pub dims: [u32; 3],
    pub nu_lb: f64,
    pub u_ref_lb: f64,
    /// Freestream turbulence intensity `Tu` in percent (e.g., `0.15%` low-turbulence wind tunnel, `1.0%` UAV).
    pub tu_pct: f64,
    pub sgs_model: SgsTransitionModel,
    /// Model constant (`1.35` for Sigma, `0.07` for Vreman/DDES).
    pub c_sgs: f64,
    pub z_periodic: bool,
    pub c_ddes: f64,
}

impl Default for TransitionConfig {
    fn default() -> Self {
        Self {
            dims: [128, 64, 4],
            nu_lb: 0.001,
            u_ref_lb: 0.06,
            tu_pct: 0.5,
            sgs_model: SgsTransitionModel::Sigma,
            c_sgs: 1.35,
            z_periodic: true,
            c_ddes: 0.65,
        }
    }
}

/// Langtry–Menter (2009) empirical correlation `Re_theta_t(Tu%)` for zero-pressure-gradient transition.
#[must_use]
pub fn langtry_menter_re_theta_t(tu_pct: f64) -> f64 {
    let tu = tu_pct.clamp(0.027, 20.0);
    if tu <= 1.3 {
        1173.51 - 589.428 * tu + 0.2196 / (tu * tu)
    } else {
        331.50 * (tu - 0.5658).max(0.01).powf(-0.671)
    }
}

/// Exact analytical CPU reference for Nicoud et al. (2011) `Sigma` SGS operator `D_sigma(grad u)`.
/// Must vanish identically (`== 0`) in pure 2D shear (`du/dy = S`), solid-body rotation, and uniform flow!
#[must_use]
pub fn sigma_sgs_operator(grad_u: [[f64; 3]; 3]) -> f64 {
    // Compute symmetric positive-semidefinite G = grad_u^T * grad_u
    let mut g = [[0.0_f64; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            let mut s = 0.0;
            for row in &grad_u {
                s += row[i] * row[j];
            }
            g[i][j] = s;
        }
    }
    let i1 = g[0][0] + g[1][1] + g[2][2];
    if i1 < 1.0e-24 {
        return 0.0;
    }
    let i2 = (g[1][1] * g[2][2] - g[1][2] * g[2][1])
        + (g[0][0] * g[2][2] - g[0][2] * g[2][0])
        + (g[0][0] * g[1][1] - g[0][1] * g[1][0]);
    let det = g[0][0] * (g[1][1] * g[2][2] - g[1][2] * g[2][1])
        - g[0][1] * (g[1][0] * g[2][2] - g[1][2] * g[2][0])
        + g[0][2] * (g[1][0] * g[2][1] - g[1][1] * g[2][0]);
    let i3 = det.max(0.0);

    let p1 = (i1 * i1 / 9.0 - i2 / 3.0).max(0.0);
    let p2 = i1 * i1 * i1 / 27.0 - i1 * i2 / 6.0 + 0.5 * i3;
    let sp1 = p1.sqrt();
    let phi = if sp1 > 1.0e-15 {
        (p2 / (p1 * sp1)).clamp(-1.0, 1.0).acos() / 3.0
    } else {
        0.0
    };
    let l1 = (i1 / 3.0 + 2.0 * sp1 * phi.cos()).max(0.0);
    let l2 = (i1 / 3.0 - 2.0 * sp1 * (phi + PI / 3.0).cos()).max(0.0);
    let l3 = (i1 / 3.0 - 2.0 * sp1 * (phi - PI / 3.0).cos()).max(0.0);
    let mut sv = [l1.sqrt(), l2.sqrt(), l3.sqrt()];
    sv.sort_by(|a, b| b.total_cmp(a));
    if sv[0] < 1.0e-15 {
        return 0.0;
    }
    sv[2] * (sv[0] - sv[1]).max(0.0) * (sv[1] - sv[2]).max(0.0) / (sv[0] * sv[0])
}

/// Exact analytical CPU reference for Vreman (2004) SGS eddy viscosity `c_v * sqrt(B_beta / alpha_ij^2)`.
#[must_use]
pub fn vreman_sgs_eddy_viscosity(grad_u: [[f64; 3]; 3], c_v: f64) -> f64 {
    let mut alpha2 = 0.0;
    for row in &grad_u {
        for &v in row {
            alpha2 += v * v;
        }
    }
    if alpha2 < 1.0e-24 {
        return 0.0;
    }
    let mut b = [[0.0_f64; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            let mut s = 0.0;
            for row in &grad_u {
                s += row[i] * row[j];
            }
            b[i][j] = s;
        }
    }
    let b_beta = (b[0][0] * b[1][1] - b[0][1] * b[0][1] + b[0][0] * b[2][2] - b[0][2] * b[0][2]
        + b[1][1] * b[2][2]
        - b[1][2] * b[1][2])
        .max(0.0);
    c_v * (b_beta / alpha2).sqrt()
}

/// Evaluates the cambered low-Reynolds-number **Eppler E387** airfoil upper & lower surface
/// ordinates `(y_upper(s), y_lower(s))` for normalized chord `s in [0, 1]` (9.07% max thickness,
/// 3.8% camber — NASA Langley / Selig UIUC low-Re transition benchmark airfoil).
#[must_use]
pub fn eppler_e387_surface(s: f64) -> (f64, f64) {
    let s = s.clamp(0.0, 1.0);
    // Smooth camber line peaking ~3.8% at x/c = 0.42
    let yc = 0.038 * 4.0 * s * (1.0 - s) * (1.0 + 0.18 * (0.5 - s));
    // Smooth 9.07% thickness distribution matching Eppler E387 profile
    let yt = 0.4535
        * (0.2969 * s.sqrt() - 0.1260 * s - 0.3516 * s * s + 0.2843 * s.powi(3)
            - 0.1036 * s.powi(4));
    (yc + yt, yc - yt)
}

/// Generates a 3D quasi-2D SDF of the **Eppler E387** low-Re airfoil extruded across `nz`.
#[must_use]
pub fn build_eppler_e387_sdf(
    nx: u32,
    ny: u32,
    nz: u32,
    x_le: f64,
    y_c: f64,
    chord: f64,
    aoa_deg: f64,
) -> Vec<f32> {
    let aoa = aoa_deg.to_radians();
    let (sa, ca) = aoa.sin_cos();
    let px_piv = x_le + 0.25 * chord;
    let mut sdf = vec![10.0_f32; (nx * ny * nz) as usize];
    for y in 0..ny {
        let py = f64::from(y);
        for x in 0..nx {
            let px = f64::from(x);
            let rx = px - px_piv;
            let ry = py - y_c;
            let lx = ca * rx - sa * ry + 0.25 * chord;
            let ly = sa * rx + ca * ry;
            let s = lx / chord;
            let val = if (0.0..=1.0).contains(&s) {
                let (yu, yl) = eppler_e387_surface(s);
                let yu_c = yu * chord;
                let yl_c = yl * chord;
                if ly >= yl_c && ly <= yu_c {
                    -((yu_c - ly).min(ly - yl_c))
                } else if ly > yu_c {
                    ly - yu_c
                } else {
                    yl_c - ly
                }
            } else {
                let dx = if s < 0.0 { -lx } else { lx - chord };
                dx.hypot(ly)
            } as f32;
            for z in 0..nz {
                sdf[(x + nx * (y + ny * z)) as usize] = val;
            }
        }
    }
    sdf
}

/// Summary telemetry of the GPU Langtry–Menter `gamma-Re_theta` transition field.
#[derive(Clone, Copy, Debug, Default)]
pub struct TransitionSummary {
    /// Peak intermittency `gamma` in the boundary layer / wake (`[0, 1]`).
    pub max_gamma: f64,
    /// Mean intermittency in near-wall boundary layer cells (`0 < sdf <= 6`).
    pub mean_bl_gamma: f64,
    /// Peak effective transitional eddy viscosity `nu_t_eff / nu`.
    pub peak_nu_t_ratio: f64,
    /// Peak local vorticity Reynolds ratio `Re_v / (2.193 * Re_theta_c)`.
    pub peak_re_v_ratio: f64,
    /// Fraction of near-wall boundary-layer cells with `gamma > 0.25` (turbulent/transitional fraction).
    pub turbulent_bl_fraction: f64,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
struct TransUniformsRaw {
    nx: u32,
    ny: u32,
    nz: u32,
    n_cells: u32,
    phys: [f32; 4],
    cfg: [f32; 4],
}

/// GPU Langtry–Menter `gamma-Re_theta` + Sigma/Vreman/DDES transition transport solver.
pub struct GpuTransitionSolver {
    gpu: GpuContext,
    config: TransitionConfig,
    step_count: u64,
    pipeline: wgpu::ComputePipeline,
    _uniform_buf: wgpu::Buffer,
    #[cfg_attr(target_arch = "wasm32", allow(dead_code))]
    trans_bufs: [wgpu::Buffer; 2],
    bgs: [wgpu::BindGroup; 2],
    vram_bytes: u64,
}

impl GpuTransitionSolver {
    pub fn new(
        gpu: GpuContext,
        config: TransitionConfig,
        macro_buffer: &Arc<wgpu::Buffer>,
        sdf_buffer: &Arc<wgpu::Buffer>,
    ) -> Result<Self, GpuError> {
        let [nx, ny, nz] = config.dims;
        let n = (nx as usize) * (ny as usize) * (nz as usize);
        let t_bytes = (n * 16) as u64;
        gpu.ensure_storage_binding_fits(t_bytes)?;

        let shader = gpu
            .device
            .create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("gamma_re_theta.wgsl"),
                source: wgpu::ShaderSource::Wgsl(SHADER_GAMMA_RE_THETA.into()),
            });
        let bgl = gpu
            .device
            .create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("transition-bgl"),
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
                ],
            });
        let layout = gpu
            .device
            .create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("transition-pl"),
                bind_group_layouts: &[&bgl],
                push_constant_ranges: &[],
            });
        let pipeline = gpu
            .device
            .create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("transition-pipe"),
                layout: Some(&layout),
                module: &shader,
                entry_point: Some("main"),
                compilation_options: Default::default(),
                cache: None,
            });

        let re_th_init = langtry_menter_re_theta_t(config.tu_pct) as f32;
        let init_data = vec![[0.05_f32, re_th_init, 0.0, 0.0]; n];
        let t0 = gpu
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("transition-t0"),
                contents: bytemuck::cast_slice(&init_data),
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            });
        let t1 = gpu
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("transition-t1"),
                contents: bytemuck::cast_slice(&init_data),
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            });

        let u_raw = TransUniformsRaw {
            nx,
            ny,
            nz,
            n_cells: n as u32,
            phys: [
                config.nu_lb as f32,
                config.u_ref_lb as f32,
                config.tu_pct as f32,
                config.c_sgs as f32,
            ],
            cfg: [
                (config.sgs_model as u32) as f32,
                1.0,
                if config.z_periodic { 1.0 } else { 0.0 },
                config.c_ddes as f32,
            ],
        };
        let uniform_buf = gpu
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("transition-u"),
                contents: bytemuck::bytes_of(&u_raw),
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            });

        let make_bg = |tin: &wgpu::Buffer, tout: &wgpu::Buffer| {
            gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("transition-bg"),
                layout: &bgl,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: uniform_buf.as_entire_binding(),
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
                        resource: tin.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: tout.as_entire_binding(),
                    },
                ],
            })
        };
        let bgs = [make_bg(&t0, &t1), make_bg(&t1, &t0)];

        Ok(Self {
            gpu,
            config,
            step_count: 0,
            pipeline,
            _uniform_buf: uniform_buf,
            trans_bufs: [t0, t1],
            bgs,
            vram_bytes: 2 * t_bytes + std::mem::size_of::<TransUniformsRaw>() as u64,
        })
    }

    #[must_use]
    pub fn vram_bytes(&self) -> u64 {
        self.vram_bytes
    }

    /// Advances `steps` GPU `gamma-Re_theta` transport iterations on the live LBM velocity field.
    pub fn step(&mut self, steps: u32) {
        if steps == 0 {
            return;
        }
        let n = (self.config.dims[0] * self.config.dims[1] * self.config.dims[2]).max(1);
        let dispatch = dispatch_2d_for_wgs(n.div_ceil(64));
        let mut enc = self
            .gpu
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("transition-step"),
            });
        {
            let mut cpass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("transition-pass"),
                timestamp_writes: None,
            });
            cpass.set_pipeline(&self.pipeline);
            for _ in 0..steps {
                let slot = (self.step_count & 1) as usize;
                cpass.set_bind_group(0, &self.bgs[slot], &[]);
                cpass.dispatch_workgroups(dispatch.0, dispatch.1, 1);
                self.step_count += 1;
            }
        }
        self.gpu.queue.submit(Some(enc.finish()));
    }

    /// Reads back the transition field and summarizes intermittency `gamma` & `nu_t_eff / nu`.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn read_summary_blocking(&self, sdf: &[f32]) -> Result<TransitionSummary, GpuError> {
        let [nx, ny, nz] = self.config.dims;
        let n = (nx as usize) * (ny as usize) * (nz as usize);
        let bytes = (n * 16) as u64;
        let staging = self.gpu.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("transition-staging"),
            size: bytes,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let latest = (self.step_count & 1) as usize;
        let mut enc = self
            .gpu
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("transition-copy"),
            });
        enc.copy_buffer_to_buffer(&self.trans_bufs[latest], 0, &staging, 0, bytes);
        self.gpu.queue.submit(Some(enc.finish()));
        let field: Vec<[f32; 4]> = self.gpu.read_buffer_blocking(&staging, n)?;

        let mut max_g = 0.0_f64;
        let mut sum_bl_g = 0.0_f64;
        let mut bl_cnt = 0usize;
        let mut turb_cnt = 0usize;
        let mut peak_nut = 0.0_f64;
        let mut peak_rev = 0.0_f64;
        let nu = self.config.nu_lb.max(1.0e-8);

        for (i, v) in field.iter().enumerate() {
            let d = sdf[i];
            if d < 0.0 {
                continue;
            }
            let g = f64::from(v[0]);
            let nut = f64::from(v[2]);
            let rev = f64::from(v[3]);
            max_g = max_g.max(g);
            peak_nut = peak_nut.max(nut / nu);
            peak_rev = peak_rev.max(rev);
            if d <= 6.0 {
                sum_bl_g += g;
                bl_cnt += 1;
                if g > 0.25 {
                    turb_cnt += 1;
                }
            }
        }
        Ok(TransitionSummary {
            max_gamma: max_g,
            mean_bl_gamma: sum_bl_g / (bl_cnt.max(1) as f64),
            peak_nu_t_ratio: peak_nut,
            peak_re_v_ratio: peak_rev,
            turbulent_bl_fraction: (turb_cnt as f64) / (bl_cnt.max(1) as f64),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sigma_and_vreman_vanish_in_pure_shear_and_solid_rotation() {
        // Pure 2D Couette shear: du/dy = 10 -> both Sigma and Vreman MUST vanish identically!
        let shear = [[0.0, 10.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]];
        assert!(sigma_sgs_operator(shear).abs() < 1e-12);
        assert!(vreman_sgs_eddy_viscosity(shear, 0.07).abs() < 1e-12);

        // Pure solid-body rotation: antisymmetric grad u -> Sigma MUST vanish!
        let rot = [[0.0, -5.0, 0.0], [5.0, 0.0, 0.0], [0.0, 0.0, 0.0]];
        assert!(sigma_sgs_operator(rot).abs() < 1e-12);

        // Genuine 3D turbulent vortex stretching (non-zero 3 distinct singular values) -> positive!
        let turb3d = [[2.0, 1.5, -0.8], [-1.2, -0.5, 2.3], [0.7, -1.9, -1.5]];
        assert!(sigma_sgs_operator(turb3d) > 0.05);
        assert!(vreman_sgs_eddy_viscosity(turb3d, 0.07) > 0.05);

        // Langtry-Menter correlation decreases monotonically with freestream turbulence Tu%
        let r01 = langtry_menter_re_theta_t(0.1);
        let r10 = langtry_menter_re_theta_t(1.0);
        let r50 = langtry_menter_re_theta_t(5.0);
        assert!(r01 > r10 && r10 > r50 && r50 > 50.0);
    }
}
