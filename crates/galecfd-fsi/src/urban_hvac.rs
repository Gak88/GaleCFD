//! Urban Wind Engineering (`ABL` Log-Law + Lawson Pedestrian Comfort) and
//! Indoor / Data-Center HVAC (`GPU Local Mean Age of Air` + `ISO 7730:2005 Fanger PMV/PPD`).

use bytemuck::{Pod, Zeroable};
use galecfd_gpu::{GpuContext, GpuError};
use galecfd_lbm::lbm3d::dispatch_2d_for_wgs;
use wgpu::util::DeviceExt;

const SHADER_AGE_OF_AIR: &str = include_str!("../../../shaders/age_of_air.wgsl");

/// von Kármán constant for atmospheric boundary layer log-law.
pub const VON_KARMAN: f64 = 0.41;

/// Richards & Hoxey (1993) neutral Atmospheric Boundary Layer (ABL) log-law parameters.
#[derive(Clone, Copy, Debug)]
pub struct AblProfile {
    /// Reference wind speed `U_ref [m/s]` at reference height `z_ref [m]`.
    pub u_ref_ms: f64,
    /// Reference height `z_ref [m]` (typically `10.0 m`).
    pub z_ref_m: f64,
    /// Aerodynamic roughness length `z_0 [m]` (e.g. `0.03` grass, `0.5` suburbs, `1.0` city center).
    pub z0_m: f64,
}

impl Default for AblProfile {
    fn default() -> Self {
        Self {
            u_ref_ms: 8.0,
            z_ref_m: 10.0,
            z0_m: 0.25,
        }
    }
}

impl AblProfile {
    /// Friction velocity `u_* = kappa * U_ref / ln((z_ref + z_0) / z_0) [m/s]`.
    #[must_use]
    pub fn u_star_ms(&self) -> f64 {
        let z0 = self.z0_m.max(1.0e-5);
        let zr = self.z_ref_m.max(z0 * 2.0);
        VON_KARMAN * self.u_ref_ms.max(0.0) / ((zr + z0) / z0).ln()
    }

    /// Mean streamwise wind speed `U(z) = (u_* / kappa) * ln((z + z_0) / z_0) [m/s]`.
    #[must_use]
    pub fn velocity_at_height(&self, z_m: f64) -> f64 {
        let z0 = self.z0_m.max(1.0e-5);
        let z = z_m.max(0.0);
        (self.u_star_ms() / VON_KARMAN) * ((z + z0) / z0).ln()
    }

    /// Turbulent kinetic energy `k = u_*^2 / sqrt(C_mu)` (`C_mu = 0.09`, Richards & Hoxey 1993).
    #[must_use]
    pub fn tke_m2s2(&self) -> f64 {
        let us = self.u_star_ms();
        us * us / 0.30
    }

    /// Local turbulence intensity `I(z) = sqrt(2*k/3) / U(z)`.
    #[must_use]
    pub fn turbulence_intensity(&self, z_m: f64) -> f64 {
        let u = self.velocity_at_height(z_m).max(0.05);
        (2.0 * self.tke_m2s2() / 3.0).sqrt() / u
    }
}

/// Lawson LDDC Pedestrian Wind Comfort Category (`5%` annual exceedance probability thresholds).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LawsonComfort {
    /// `U_5% < 4 m/s`: comfortable for long-term sitting (cafes, parks).
    Sitting,
    /// `4 <= U_5% < 6 m/s`: comfortable for standing / entrances.
    Standing,
    /// `6 <= U_5% < 8 m/s`: comfortable for leisure strolling.
    Strolling,
    /// `8 <= U_5% < 10 m/s`: acceptable for brisk business walking.
    BusinessWalking,
    /// `U_5% >= 10 m/s` (or gust exceedance `> 15 m/s`): uncomfortable / potentially unsafe.
    Uncomfortable,
}

/// Evaluates Lawson LDDC pedestrian comfort from local speedup factor `gamma = U_loc / U_ref`
/// and Weibull wind-climate scale `c_weibull [m/s]` & shape `k_weibull` (typically `k = 2.0`).
#[must_use]
pub fn classify_lawson_comfort(
    speedup_gamma: f64,
    c_weibull_ms: f64,
    k_weibull: f64,
) -> (f64, LawsonComfort) {
    let g = speedup_gamma.max(0.0);
    let c = c_weibull_ms.max(0.1);
    let k = k_weibull.clamp(0.5, 6.0);
    // 5% exceedance speed: P(U > U_5%) = exp(-(U_5% / (gamma * c))^k) = 0.05 => U_5% = gamma * c * (ln 20)^(1/k)
    let u_5pct = g * c * (20.0_f64.ln()).powf(1.0 / k);
    let cat = if u_5pct < 4.0 {
        LawsonComfort::Sitting
    } else if u_5pct < 6.0 {
        LawsonComfort::Standing
    } else if u_5pct < 8.0 {
        LawsonComfort::Strolling
    } else if u_5pct < 10.0 {
        LawsonComfort::BusinessWalking
    } else {
        LawsonComfort::Uncomfortable
    };
    (u_5pct, cat)
}

/// ISO 7730:2005 Fanger thermal comfort input parameters.
#[derive(Clone, Copy, Debug)]
pub struct FangerInputs {
    /// Metabolic rate `[met]` (`1 met = 58.15 W/m^2`; seated office = `1.2`).
    pub met: f64,
    /// External mechanical work `[met]` (typically `0.0`).
    pub wme: f64,
    /// Clothing insulation `[clo]` (`1 clo = 0.155 m^2*K/W`; business suit = `1.0`, summer = `0.5`).
    pub clo: f64,
    /// Air temperature `[°C]`.
    pub ta_c: f64,
    /// Mean radiant temperature `[°C]`.
    pub tr_c: f64,
    /// Relative air velocity `[m/s]`.
    pub vel_ms: f64,
    /// Relative humidity `[%]` (`0..100`).
    pub rh_pct: f64,
}

impl Default for FangerInputs {
    fn default() -> Self {
        Self {
            met: 1.2,
            wme: 0.0,
            clo: 0.7,
            ta_c: 22.0,
            tr_c: 22.0,
            vel_ms: 0.10,
            rh_pct: 50.0,
        }
    }
}

/// ISO 7730:2005 Fanger thermal comfort output (`PMV` on `-3..+3` scale and `PPD [%]`).
#[derive(Clone, Copy, Debug)]
pub struct FangerResult {
    pub pmv: f64,
    pub ppd_pct: f64,
    pub tcl_c: f64,
}

/// Computes exact ISO 7730:2005 Annex D Fanger Predicted Mean Vote (`PMV`) and
/// Predicted Percentage of Dissatisfied (`PPD [%]`) via iterative clothing-surface energy balance.
#[must_use]
pub fn compute_fanger_pmv_ppd(inp: FangerInputs) -> FangerResult {
    let m = (inp.met.max(0.5)) * 58.15;
    let w = inp.wme.max(0.0) * 58.15;
    let mw = m - w;
    let i_cl = inp.clo.max(0.0) * 0.155;
    let f_cl = if i_cl <= 0.078 {
        1.0 + 1.290 * i_cl
    } else {
        1.05 + 0.645 * i_cl
    };
    let ta = inp.ta_c.clamp(-20.0, 60.0);
    let tr = inp.tr_c.clamp(-20.0, 80.0);
    let vel = inp.vel_ms.max(0.0);
    let rh = inp.rh_pct.clamp(0.0, 100.0);

    // Saturated water vapor pressure [Pa] per ISO 7730 Annex D
    let p_sat = (16.6536 - 4030.183 / (ta + 235.0)).exp() * 1000.0;
    let pa = (rh / 100.0) * p_sat;

    let taa = ta + 273.15;
    let tra = tr + 273.15;
    let hcf = 12.1 * vel.sqrt();

    let mut tcla = taa + (35.5 - ta) / (3.5 * (6.45 * i_cl + 0.1));
    let p1 = i_cl * f_cl;
    let p2 = p1 * 3.96;
    let p3 = p1 * 100.0;
    let p4 = p1 * taa;
    // Exact skin temperature T_sk = (35.7 + 273.15) - 0.028 * MW [K] consistent with 273.15 K offset
    let p5 = 308.85 - 0.028 * mw + p2 * (tra / 100.0).powi(4);

    let mut hc = hcf;
    let mut xn = tcla / 100.0;
    for _ in 0..150 {
        let xf = xn;
        let hcn = 2.38 * (100.0 * xf - taa).abs().powf(0.25);
        hc = hcf.max(hcn);
        xn = (p5 + p4 * hc - p2 * xf.powi(4)) / (100.0 + p3 * hc);
        if (xn - xf).abs() < 1.0e-7 {
            break;
        }
    }
    tcla = 100.0 * xn;
    let tcl = tcla - 273.15;

    // 6-term Fanger heat loss balance [W/m^2]
    let hl1 = 3.05e-3 * (5733.0 - 6.99 * mw - pa);
    let hl2 = if mw > 58.15 { 0.42 * (mw - 58.15) } else { 0.0 };
    let hl3 = 1.7e-5 * m * (5867.0 - pa);
    let hl4 = 0.0014 * m * (34.0 - ta);
    let hl5 = 3.96 * f_cl * ((tcla / 100.0).powi(4) - (tra / 100.0).powi(4));
    let hl6 = f_cl * hc * (tcl - ta);

    let ts = 0.303 * (-0.036 * m).exp() + 0.028;
    let pmv = ts * (mw - hl1 - hl2 - hl3 - hl4 - hl5 - hl6);
    let ppd = 100.0 - 95.0 * (-0.03353 * pmv.powi(4) - 0.2179 * pmv.powi(2)).exp();
    FangerResult {
        pmv,
        ppd_pct: ppd.clamp(5.0, 100.0),
        tcl_c: tcl,
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
struct AgeUniformsRaw {
    nx: u32,
    ny: u32,
    nz: u32,
    n_cells: u32,
    phys: [f32; 4],
}

/// GPU 3D Local Mean Age of Air Solver (`shaders/age_of_air.wgsl`).
pub struct GpuAgeOfAirSolver {
    gpu: GpuContext,
    nx: u32,
    ny: u32,
    nz: u32,
    slot: usize,
    pipeline: wgpu::ComputePipeline,
    _u_buf: wgpu::Buffer,
    _vel_buf: wgpu::Buffer,
    _ct_buf: wgpu::Buffer,
    #[cfg_attr(target_arch = "wasm32", allow(dead_code))]
    age_bufs: [wgpu::Buffer; 2],
    bgs: [wgpu::BindGroup; 2],
}

impl GpuAgeOfAirSolver {
    /// Initializes GPU Age-of-Air PDE solver (`cell_type`: `0`=fluid, `1`=solid, `2`=supply inlet, `3`=exhaust).
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        gpu: GpuContext,
        nx: u32,
        ny: u32,
        nz: u32,
        dx_m: f64,
        dt_s: f64,
        d_eff_m2s: f64,
        u_scale_ms: f64,
        vel_field: &[[f32; 4]],
        cell_type: &[u32],
    ) -> Result<Self, GpuError> {
        let n = (nx as usize) * (ny as usize) * (nz as usize);
        if vel_field.len() != n || cell_type.len() != n {
            return Err(GpuError::Validation(
                "age_of_air input buffer length mismatch".into(),
            ));
        }
        let shader = gpu
            .device
            .create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("age_of_air.wgsl"),
                source: wgpu::ShaderSource::Wgsl(SHADER_AGE_OF_AIR.into()),
            });
        let bgl = gpu
            .device
            .create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("age-air-bgl"),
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
        let pl = gpu
            .device
            .create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("age-air-pl"),
                bind_group_layouts: &[&bgl],
                push_constant_ranges: &[],
            });
        let pipeline = gpu
            .device
            .create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("age-air-pipe"),
                layout: Some(&pl),
                module: &shader,
                entry_point: Some("main"),
                compilation_options: Default::default(),
                cache: None,
            });

        let uni = AgeUniformsRaw {
            nx,
            ny,
            nz,
            n_cells: n as u32,
            phys: [
                dt_s as f32,
                dx_m as f32,
                d_eff_m2s as f32,
                u_scale_ms as f32,
            ],
        };
        let u_buf = gpu
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("age-u"),
                contents: bytemuck::bytes_of(&uni),
                usage: wgpu::BufferUsages::UNIFORM,
            });
        let vel_buf = gpu
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("age-vel"),
                contents: bytemuck::cast_slice(vel_field),
                usage: wgpu::BufferUsages::STORAGE,
            });
        let ct_buf = gpu
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("age-ct"),
                contents: bytemuck::cast_slice(cell_type),
                usage: wgpu::BufferUsages::STORAGE,
            });
        let zeros = vec![0.0_f32; n];
        let age0 = gpu
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("age-0"),
                contents: bytemuck::cast_slice(&zeros),
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            });
        let age1 = gpu
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("age-1"),
                contents: bytemuck::cast_slice(&zeros),
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            });

        let make_bg = |a_in: &wgpu::Buffer, a_out: &wgpu::Buffer| {
            gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("age-bg"),
                layout: &bgl,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: u_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: vel_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: ct_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: a_in.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: a_out.as_entire_binding(),
                    },
                ],
            })
        };
        let bgs = [make_bg(&age0, &age1), make_bg(&age1, &age0)];
        Ok(Self {
            gpu,
            nx,
            ny,
            nz,
            slot: 0,
            pipeline,
            _u_buf: u_buf,
            _vel_buf: vel_buf,
            _ct_buf: ct_buf,
            age_bufs: [age0, age1],
            bgs,
        })
    }

    pub fn step(&mut self, steps: u32) {
        let n = self.nx * self.ny * self.nz;
        let d = dispatch_2d_for_wgs(n.div_ceil(64));
        let mut rem = steps;
        while rem > 0 {
            let chunk = rem.min(256);
            let mut enc = self
                .gpu
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("age-step"),
                });
            for _ in 0..chunk {
                {
                    let mut cp = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                        label: Some("age-pass"),
                        timestamp_writes: None,
                    });
                    cp.set_pipeline(&self.pipeline);
                    cp.set_bind_group(0, &self.bgs[self.slot], &[]);
                    cp.dispatch_workgroups(d.0, d.1, 1);
                }
                self.slot ^= 1;
            }
            self.gpu.queue.submit(Some(enc.finish()));
            rem -= chunk;
        }
    }

    #[cfg(not(target_arch = "wasm32"))]
    pub fn read_age_blocking(&self) -> Result<Vec<f32>, GpuError> {
        let n = (self.nx as usize) * (self.ny as usize) * (self.nz as usize);
        let bytes = (n * 4) as u64;
        let st = self.gpu.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("age-st"),
            size: bytes,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut enc = self
            .gpu
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("age-copy"),
            });
        enc.copy_buffer_to_buffer(&self.age_bufs[self.slot], 0, &st, 0, bytes);
        self.gpu.queue.submit(Some(enc.finish()));
        self.gpu.read_buffer_blocking(&st, n)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn iso_7730_annex_d_pmv_ppd_and_abl_lawson_are_exact() {
        // Exact ISO 7730:2005 Annex D verification cases (tolerance < 0.02 PMV):
        // Case 1: ta=22 C, tr=22 C, v=0.10 m/s, RH=60%, met=1.2, clo=0.5 -> ISO 7730 PMV = -0.75, PPD = 17%
        let c1 = compute_fanger_pmv_ppd(FangerInputs {
            met: 1.2,
            wme: 0.0,
            clo: 0.5,
            ta_c: 22.0,
            tr_c: 22.0,
            vel_ms: 0.10,
            rh_pct: 60.0,
        });
        assert!(
            (c1.pmv - (-0.75)).abs() < 0.02,
            "ISO case 1 PMV={:.3}",
            c1.pmv
        );
        assert!(
            (c1.ppd_pct - 17.0).abs() < 1.0,
            "ISO case 1 PPD={:.1}",
            c1.ppd_pct
        );

        // Case 2: ta=27 C, tr=27 C, v=0.10 m/s, RH=60%, met=1.2, clo=0.5 -> ISO 7730 PMV = +0.77, PPD = 17%
        let c2 = compute_fanger_pmv_ppd(FangerInputs {
            met: 1.2,
            wme: 0.0,
            clo: 0.5,
            ta_c: 27.0,
            tr_c: 27.0,
            vel_ms: 0.10,
            rh_pct: 60.0,
        });
        assert!((c2.pmv - 0.77).abs() < 0.02, "ISO case 2 PMV={:.3}", c2.pmv);

        // Case 3: ta=22 C, tr=22 C, v=0.10 m/s, RH=60%, met=1.2, clo=1.0 -> ISO 7730 PMV = +0.16, PPD = 5.5%
        let c3 = compute_fanger_pmv_ppd(FangerInputs {
            met: 1.2,
            wme: 0.0,
            clo: 1.0,
            ta_c: 22.0,
            tr_c: 22.0,
            vel_ms: 0.10,
            rh_pct: 60.0,
        });
        assert!(
            (c3.pmv - 0.155).abs() < 0.02,
            "ISO case 3 PMV={:.3}",
            c3.pmv
        );
        assert!(
            (c3.ppd_pct - 5.5).abs() < 0.5,
            "ISO case 3 PPD={:.1}",
            c3.ppd_pct
        );

        // ABL log-law identity: U(z_ref) == U_ref, U(0) == 0, strictly monotonic
        let abl = AblProfile {
            u_ref_ms: 10.0,
            z_ref_m: 10.0,
            z0_m: 0.2,
        };
        assert!((abl.velocity_at_height(10.0) - 10.0).abs() < 1.0e-12);
        assert!(abl.velocity_at_height(0.0).abs() < 1.0e-12);
        assert!(abl.velocity_at_height(20.0) > abl.velocity_at_height(5.0));

        // Lawson comfort monotonicity
        let (_, l_sit) = classify_lawson_comfort(0.4, 4.0, 2.0);
        let (_, l_bad) = classify_lawson_comfort(1.8, 4.0, 2.0);
        assert_eq!(l_sit, LawsonComfort::Sitting);
        assert_eq!(l_bad, LawsonComfort::Uncomfortable);
    }
}
