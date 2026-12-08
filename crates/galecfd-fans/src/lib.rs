//! Built-in 5-category cooling fan & blower preset library with P–Q curves and affinity laws.

use std::f64::consts::PI;

/// Reference sea-level air density `[kg/m^3]` used for fan P–Q density affinity scaling.
pub const AIR_DENSITY_KG_M3: f64 = 1.225;
pub const MAX_FAN_PORTS: usize = 8;

/// Flow direction axis for an internal fan or blower port.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FlowAxis {
    PosX,
    NegX,
    PosY,
    NegY,
    PosZ,
    NegZ,
}

impl FlowAxis {
    pub const ALL: &'static [Self] = &[
        Self::PosX,
        Self::NegX,
        Self::PosY,
        Self::NegY,
        Self::PosZ,
        Self::NegZ,
    ];

    #[must_use]
    pub fn unit_vec(&self) -> [f32; 3] {
        match self {
            Self::PosX => [1.0, 0.0, 0.0],
            Self::NegX => [-1.0, 0.0, 0.0],
            Self::PosY => [0.0, 1.0, 0.0],
            Self::NegY => [0.0, -1.0, 0.0],
            Self::PosZ => [0.0, 0.0, 1.0],
            Self::NegZ => [0.0, 0.0, -1.0],
        }
    }

    #[must_use]
    pub fn index(&self) -> u32 {
        match self {
            Self::PosX => 0,
            Self::NegX => 1,
            Self::PosY => 2,
            Self::NegY => 3,
            Self::PosZ => 4,
            Self::NegZ => 5,
        }
    }

    #[must_use]
    pub fn pair_index(&self) -> u32 {
        self.index() >> 1
    }

    #[must_use]
    pub fn sign(&self) -> i32 {
        if (self.index() & 1) == 0 {
            1
        } else {
            -1
        }
    }

    #[must_use]
    pub fn label(&self) -> &'static str {
        match self {
            Self::PosX => "+X",
            Self::NegX => "-X",
            Self::PosY => "+Y",
            Self::NegY => "-Y",
            Self::PosZ => "+Z",
            Self::NegZ => "-Z",
        }
    }
}

/// Domain face boundary condition in `SimulationMode::InternalFlow`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DomainWallMode {
    NoSlip,
    AmbientOutlet,
}

/// Role of an internal flow port (`Intake` supplies air into enclosure; `Exhaust` extracts it).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum FanPortRole {
    #[default]
    Intake,
    Exhaust,
}

/// Single fan or radial-blower port inside or attached to an enclosure/duct.
#[derive(Clone, Debug)]
pub struct FanPort {
    pub name: String,
    pub enabled: bool,
    pub role: FanPortRole,
    pub fan: FanSpec,
    /// Normalized domain position `[0.0..=1.0]^3`.
    pub center_norm: [f32; 3],
    pub axis: FlowAxis,
    /// PWM speed setpoint `[20.0..=100.0]%` (affinity-scaled).
    pub pwm_pct: f32,
    /// Optional explicit aperture size `[span_a_lb, span_b_lb]` in lattice cells.
    pub size_lb_override: Option<[f32; 2]>,
    /// Apply acoustically decoupled upstream suction layer one cell behind the fan plane.
    pub has_suction: bool,
    /// Current dynamically settled operating discharge speed in lattice units (updated from P–Q curve).
    pub u_fan_lb: f32,
    /// Current operating discharge lattice density setpoint for matched characteristic impedance.
    pub rho_op_lb: f32,
}

impl FanPort {
    #[must_use]
    pub fn new(fan: FanSpec, center_norm: [f32; 3], axis: FlowAxis, pwm_pct: f32) -> Self {
        let pwm = if pwm_pct.is_finite() {
            pwm_pct.clamp(20.0, 100.0)
        } else {
            100.0
        };
        let u_lb = fan.recommended_u_lb(pwm);
        Self {
            name: fan.name.clone(),
            enabled: true,
            role: FanPortRole::Intake,
            fan,
            center_norm,
            axis,
            pwm_pct: pwm,
            size_lb_override: None,
            has_suction: true,
            u_fan_lb: u_lb,
            rho_op_lb: 1.0,
        }
    }

    #[must_use]
    pub fn default_blower_5015() -> Self {
        let fan = find_fan_preset("5015").unwrap_or_else(|| {
            FanSpec::custom(
                "5015",
                FanShape::RadialBlower {
                    width_mm: 20.0,
                    height_mm: 15.0,
                },
                5.8,
                260.0,
                0.0,
            )
        });
        Self::new(fan, [0.12, 0.5, 0.5], FlowAxis::PosX, 100.0)
    }
}

/// Configuration for `SimulationMode::InternalFlow`.
#[derive(Clone, Debug)]
pub struct InternalFlowConfig {
    /// Face modes ordered `[-X, +X, -Y, +Y, -Z, +Z]`.
    pub face_modes: [DomainWallMode; 6],
    pub ports: Vec<FanPort>,
    pub dx_phys_override: Option<f64>,
    pub pq_relaxation: f32,
}

impl Default for InternalFlowConfig {
    fn default() -> Self {
        Self {
            face_modes: [
                DomainWallMode::NoSlip,
                DomainWallMode::AmbientOutlet,
                DomainWallMode::NoSlip,
                DomainWallMode::NoSlip,
                DomainWallMode::NoSlip,
                DomainWallMode::NoSlip,
            ],
            ports: Vec::new(),
            dx_phys_override: None,
            pq_relaxation: 0.45,
        }
    }
}

/// Real-time volumetric, static-pressure, and jet telemetry for `InternalFlow`.
#[derive(Clone, Copy, Debug, Default)]
pub struct InternalFlowTelemetry {
    pub step: u64,
    pub flow_cfm: f64,
    pub flow_m3h: f64,
    pub flow_lpm: f64,
    pub mass_flow_kg_s: f64,
    pub flow_pct_qmax: f64,
    pub delta_p_pa: f64,
    pub delta_p_mmh2o: f64,
    pub mean_exit_vel_ms: f64,
    pub peak_exit_vel_ms: f64,
    pub channel_re: f64,
    pub operating_u_lb: f64,
    pub fan_rho_mean: f64,
    pub ambient_rho_mean: f64,
    pub fan_q_max_cfm: f64,
    pub fan_p_max_pa: f64,
}

pub const PA_PER_MMH2O: f64 = 9.806_65;
pub const M3S_PER_CFM: f64 = 0.000_471_947_443_2;
pub const M3H_PER_CFM: f64 = 1.699_010_795_5;
pub const LPM_PER_CFM: f64 = 28.316_846_592;
pub const PQ_CURVE_EXPONENT: f64 = 1.6;

#[inline]
#[must_use]
pub fn cfm_to_m3s(cfm: f64) -> f64 {
    cfm * M3S_PER_CFM
}

#[inline]
#[must_use]
pub fn m3s_to_cfm(m3s: f64) -> f64 {
    m3s / M3S_PER_CFM
}

#[inline]
#[must_use]
pub fn cfm_to_m3h(cfm: f64) -> f64 {
    cfm * M3H_PER_CFM
}

#[inline]
#[must_use]
pub fn m3h_to_cfm(m3h: f64) -> f64 {
    m3h / M3H_PER_CFM
}

#[inline]
#[must_use]
pub fn cfm_to_lpm(cfm: f64) -> f64 {
    cfm * LPM_PER_CFM
}

#[inline]
#[must_use]
pub fn pa_to_mmh2o(pa: f64) -> f64 {
    pa / PA_PER_MMH2O
}

#[inline]
#[must_use]
pub fn mmh2o_to_pa(mmh2o: f64) -> f64 {
    mmh2o * PA_PER_MMH2O
}

#[inline]
fn sanitize_pos_f32(v: f32, default: f32, min_v: f32, max_v: f32) -> f32 {
    if v.is_finite() && v > 0.0 {
        v.clamp(min_v, max_v)
    } else {
        default
    }
}

/// Application category for cooling fans & blowers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FanCategory {
    Printers3d,
    PcCasesRadiators,
    NasHomeServers,
    ServersDataCenters,
    Custom,
}

impl FanCategory {
    pub const ALL: &'static [Self] = &[
        Self::Printers3d,
        Self::PcCasesRadiators,
        Self::NasHomeServers,
        Self::ServersDataCenters,
        Self::Custom,
    ];

    #[must_use]
    pub fn label(&self) -> &'static str {
        match self {
            Self::Printers3d => "3D Printers & Small Electronics",
            Self::PcCasesRadiators => "PC Cases, Radiators & SFF/ITX",
            Self::NasHomeServers => "NAS & Home Servers",
            Self::ServersDataCenters => "Servers & Data Centers",
            Self::Custom => "Custom Fan",
        }
    }
}

/// Aperture geometry of a fan discharge or blower nozzle.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum FanShape {
    AxialCircle { diameter_mm: f32, hub_ratio: f32 },
    RadialBlower { width_mm: f32, height_mm: f32 },
}

impl FanShape {
    /// Open flow area in square meters (subtracts hub disk for axial fans).
    #[must_use]
    pub fn effective_area_m2(&self) -> f64 {
        match *self {
            Self::AxialCircle {
                diameter_mm,
                hub_ratio,
            } => {
                let d_m = f64::from(sanitize_pos_f32(diameter_mm, 80.0, 4.0, 1000.0)) * 1.0e-3;
                let h = if hub_ratio.is_finite() {
                    f64::from(hub_ratio.clamp(0.0, 0.75))
                } else {
                    0.35
                };
                0.25 * PI * d_m * d_m * (1.0 - h * h)
            }
            Self::RadialBlower {
                width_mm,
                height_mm,
            } => {
                let w_m = f64::from(sanitize_pos_f32(width_mm, 20.0, 2.0, 1000.0)) * 1.0e-3;
                let h_m = f64::from(sanitize_pos_f32(height_mm, 15.0, 2.0, 1000.0)) * 1.0e-3;
                w_m * h_m
            }
        }
    }

    /// Hydraulic diameter `D_h = 4A / P` in meters.
    #[must_use]
    pub fn hydraulic_diameter_m(&self) -> f64 {
        match *self {
            Self::AxialCircle {
                diameter_mm,
                hub_ratio,
            } => {
                let d_m = f64::from(sanitize_pos_f32(diameter_mm, 80.0, 4.0, 1000.0)) * 1.0e-3;
                let h = if hub_ratio.is_finite() {
                    f64::from(hub_ratio.clamp(0.0, 0.75))
                } else {
                    0.35
                };
                d_m * (1.0 - h).max(0.2)
            }
            Self::RadialBlower {
                width_mm,
                height_mm,
            } => {
                let w_m = f64::from(sanitize_pos_f32(width_mm, 20.0, 2.0, 1000.0)) * 1.0e-3;
                let h_m = f64::from(sanitize_pos_f32(height_mm, 15.0, 2.0, 1000.0)) * 1.0e-3;
                (2.0 * w_m * h_m) / (w_m + h_m)
            }
        }
    }

    #[must_use]
    pub fn is_axial(&self) -> bool {
        matches!(self, Self::AxialCircle { .. })
    }
}

/// Complete aerodynamic & geometric datasheet specification for a fan or blower.
#[derive(Clone, Debug, PartialEq)]
pub struct FanSpec {
    pub id: String,
    pub name: String,
    pub category: FanCategory,
    pub shape: FanShape,
    /// Housing dimensions `[width_mm, height_mm, depth_mm]`.
    pub dims_mm: [f32; 3],
    /// Maximum free-delivery airflow at 100% PWM `[CFM]`.
    pub q_max_cfm: f32,
    /// Maximum shutoff static pressure at `Q = 0`, 100% PWM `[Pa]`.
    pub p_max_pa: f32,
    /// Swirl velocity component relative to axial jet speed (`0.0` for counter-rotating/blowers).
    pub swirl_ratio: f32,
    /// Optional user datasheet P–Q points `[Q_cfm, ΔP_pa]` at sea-level `1.225 kg/m³` and 100% PWM.
    pub custom_pq_points: Vec<[f64; 2]>,
}

impl FanSpec {
    /// Clamped normalized rotational speed `n = PWM% / 100 ∈ [0.20, 1.00]`.
    #[must_use]
    pub fn pwm_fraction(pwm_pct: f32) -> f64 {
        let p = if pwm_pct.is_finite() {
            pwm_pct.clamp(20.0, 100.0)
        } else {
            100.0
        };
        f64::from(p) * 0.01
    }

    /// Affinity-law scaled free-delivery flow rate `Q_max(n) = Q_max * n [CFM]`.
    #[must_use]
    pub fn q_max_cfm_at_pwm(&self, pwm_pct: f32) -> f64 {
        let q = f64::from(sanitize_pos_f32(self.q_max_cfm, 10.0, 0.05, 50_000.0));
        q * Self::pwm_fraction(pwm_pct)
    }

    /// Affinity-law scaled shutoff static pressure `P_max(n) = P_max * n^2 [Pa]` at `1.225 kg/m³`.
    #[must_use]
    pub fn p_max_pa_at_pwm(&self, pwm_pct: f32) -> f64 {
        self.p_max_pa_at_pwm_density(pwm_pct, AIR_DENSITY_KG_M3)
    }

    /// Density- and affinity-scaled shutoff pressure `P_max(n, rho) = P_max * n^2 * (rho / 1.225) [Pa]`.
    #[must_use]
    pub fn p_max_pa_at_pwm_density(&self, pwm_pct: f32, rho_kg_m3: f64) -> f64 {
        let n = Self::pwm_fraction(pwm_pct);
        let p = f64::from(sanitize_pos_f32(self.p_max_pa, 20.0, 0.1, 100_000.0));
        let rho_ratio = if rho_kg_m3.is_finite() && rho_kg_m3 > 0.0 {
            rho_kg_m3 / AIR_DENSITY_KG_M3
        } else {
            1.0
        };
        p * n * n * rho_ratio
    }

    fn eval_datasheet_curve_pa(&self, q_cfm: f64, pwm_pct: f32, rho_ratio: f64) -> f64 {
        let n = Self::pwm_fraction(pwm_pct);
        let p_scale = n * n * rho_ratio;
        let q_target = q_cfm / n.max(1.0e-6);
        let pts = &self.custom_pq_points;
        if q_target <= pts[0][0] {
            return (pts[0][1] * p_scale).max(0.0);
        }
        let last = pts.len() - 1;
        if q_target >= pts[last][0] {
            return (pts[last][1] * p_scale).max(0.0);
        }
        let idx = pts
            .partition_point(|pt| pt[0] <= q_target)
            .saturating_sub(1)
            .min(last - 1);
        let q0 = pts[idx][0];
        let q1 = pts[idx + 1][0];
        let p0 = pts[idx][1];
        let p1 = pts[idx + 1][1];
        let t = if (q1 - q0) > 1.0e-9 {
            ((q_target - q0) / (q1 - q0)).clamp(0.0, 1.0)
        } else {
            0.0
        };
        ((p0 + (p1 - p0) * t) * p_scale).max(0.0)
    }

    /// Evaluates fan static pressure curve at sea-level density `1.225 kg/m³`.
    #[must_use]
    pub fn pressure_at_flow_pa(&self, q_cfm: f64, pwm_pct: f32) -> f64 {
        self.pressure_at_flow_pa_density(q_cfm, pwm_pct, AIR_DENSITY_KG_M3)
    }

    /// Evaluates density-scaled fan P–Q curve `ΔP(ρ, Q) = ΔP0(Q) * (ρ / 1.225) [Pa]`.
    #[must_use]
    pub fn pressure_at_flow_pa_density(&self, q_cfm: f64, pwm_pct: f32, rho_kg_m3: f64) -> f64 {
        if !q_cfm.is_finite() {
            return 0.0;
        }
        let rho_ratio = if rho_kg_m3.is_finite() && rho_kg_m3 > 0.0 {
            rho_kg_m3 / AIR_DENSITY_KG_M3
        } else {
            1.0
        };
        if self.custom_pq_points.len() >= 2 {
            return self.eval_datasheet_curve_pa(q_cfm.max(0.0), pwm_pct, rho_ratio);
        }
        let q_max = self.q_max_cfm_at_pwm(pwm_pct);
        let p_max = self.p_max_pa_at_pwm_density(pwm_pct, rho_kg_m3);
        if q_max <= 1.0e-12 {
            return 0.0;
        }
        let ratio = (q_cfm / q_max).clamp(0.0, 1.0);
        p_max * (1.0 - ratio.powf(PQ_CURVE_EXPONENT))
    }

    /// Inverse P–Q curve at sea level: airflow `Q [CFM]` vs backpressure `ΔP [Pa]`.
    #[must_use]
    pub fn flow_at_pressure_cfm(&self, delta_p_pa: f64, pwm_pct: f32) -> f64 {
        self.flow_at_pressure_cfm_density(delta_p_pa, pwm_pct, AIR_DENSITY_KG_M3)
    }

    /// Inverse density-scaled P–Q curve: airflow `Q [CFM]` vs backpressure `ΔP [Pa]`.
    /// For non-monotonic axial fan P–Q curves containing a stall saddle/dip, selects the rightmost
    /// stable operating branch.
    #[must_use]
    pub fn flow_at_pressure_cfm_density(
        &self,
        delta_p_pa: f64,
        pwm_pct: f32,
        rho_kg_m3: f64,
    ) -> f64 {
        let q_max = self.q_max_cfm_at_pwm(pwm_pct);
        let p_max = self.p_max_pa_at_pwm_density(pwm_pct, rho_kg_m3);
        if !delta_p_pa.is_finite() || p_max <= 1.0e-12 || q_max <= 1.0e-12 {
            return 0.0;
        }
        if self.custom_pq_points.len() >= 2 {
            let n = Self::pwm_fraction(pwm_pct);
            let rho_ratio = if rho_kg_m3.is_finite() && rho_kg_m3 > 0.0 {
                rho_kg_m3 / AIR_DENSITY_KG_M3
            } else {
                1.0
            };
            let p_scale = n * n * rho_ratio;
            let pts = &self.custom_pq_points;
            let last = pts.len() - 1;
            let q_last = pts[last][0] * n;
            let p_last = (pts[last][1] * p_scale).max(0.0);
            if delta_p_pa <= p_last {
                return q_last;
            }
            for i in (0..last).rev() {
                let q0 = pts[i][0] * n;
                let p0 = (pts[i][1] * p_scale).max(0.0);
                let q1 = pts[i + 1][0] * n;
                let p1 = (pts[i + 1][1] * p_scale).max(0.0);
                let lo = p0.min(p1);
                let hi = p0.max(p1);
                if delta_p_pa >= lo && delta_p_pa <= hi {
                    if (p1 - p0).abs() <= 1.0e-12 {
                        return q1;
                    }
                    let t = ((delta_p_pa - p0) / (p1 - p0)).clamp(0.0, 1.0);
                    return q0 + t * (q1 - q0);
                }
            }
            return 0.0;
        }
        let ratio = (delta_p_pa / p_max).clamp(0.0, 1.0);
        q_max * (1.0 - ratio).powf(1.0 / PQ_CURVE_EXPONENT)
    }

    /// Mean free-air exit velocity across the effective aperture `U_open [m/s]`.
    #[must_use]
    pub fn open_air_velocity_ms(&self, pwm_pct: f32) -> f64 {
        let q_m3s = cfm_to_m3s(self.q_max_cfm_at_pwm(pwm_pct));
        q_m3s / self.shape.effective_area_m2().max(1.0e-7)
    }

    /// Low-Mach lattice velocity keeping `3 * P_max_lb <= 0.0036` for `< 0.2%` mean compressibility drift.
    #[must_use]
    pub fn recommended_u_lb(&self, pwm_pct: f32) -> f32 {
        let u_open = self.open_air_velocity_ms(pwm_pct).max(0.1);
        let p_max = self.p_max_pa_at_pwm(pwm_pct).max(0.1);
        let u_lb_raw = ((0.0036 / 3.0) * AIR_DENSITY_KG_M3 * u_open * u_open / p_max).sqrt();
        if u_lb_raw.is_finite() {
            (u_lb_raw as f32).clamp(0.014, 0.055)
        } else {
            0.022
        }
    }

    /// Samples `samples` `[Q_cfm, ΔP_pa]` points uniformly along the sea-level P–Q curve at `pwm_pct`.
    #[must_use]
    pub fn pq_curve_points(&self, pwm_pct: f32, samples: usize) -> Vec<[f64; 2]> {
        self.pq_curve_points_density(pwm_pct, AIR_DENSITY_KG_M3, samples)
    }

    /// Samples `samples` `[Q_cfm, ΔP_pa]` points along the density-scaled P–Q curve.
    #[must_use]
    pub fn pq_curve_points_density(
        &self,
        pwm_pct: f32,
        rho_kg_m3: f64,
        samples: usize,
    ) -> Vec<[f64; 2]> {
        let n_pts = samples.max(2);
        let q_max = self.q_max_cfm_at_pwm(pwm_pct);
        (0..n_pts)
            .map(|i| {
                let q = q_max * (i as f64) / ((n_pts - 1) as f64);
                [q, self.pressure_at_flow_pa_density(q, pwm_pct, rho_kg_m3)]
            })
            .collect()
    }

    /// Replaces `custom_pq_points` with sanitized, flow-sorted datasheet `[Q_cfm, ΔP_pa]` pairs
    /// (preserving non-monotonic axial stall dips) and syncs `q_max_cfm` and `p_max_pa`.
    pub fn set_custom_pq_points(&mut self, pts: Vec<[f64; 2]>) {
        let mut clean: Vec<[f64; 2]> = pts
            .into_iter()
            .filter(|p| p[0].is_finite() && p[1].is_finite() && p[0] >= 0.0 && p[1] >= 0.0)
            .collect();
        if clean.len() < 2 {
            self.custom_pq_points.clear();
            return;
        }
        clean.sort_by(|a, b| a[0].total_cmp(&b[0]));
        let max_p = clean.iter().map(|p| p[1]).fold(0.0_f64, f64::max);
        self.p_max_pa = sanitize_pos_f32(max_p as f32, self.p_max_pa, 0.5, 50_000.0);
        self.q_max_cfm = sanitize_pos_f32(
            clean[clean.len() - 1][0] as f32,
            self.q_max_cfm,
            0.1,
            20_000.0,
        );
        self.custom_pq_points = clean;
    }

    /// Constructs a sanitized custom fan specification (never panics on invalid floats).
    #[must_use]
    pub fn custom(
        name: impl Into<String>,
        shape: FanShape,
        q_max_cfm: f32,
        p_max_pa: f32,
        swirl_ratio: f32,
    ) -> Self {
        let sanitized_shape = match shape {
            FanShape::AxialCircle {
                diameter_mm,
                hub_ratio,
            } => FanShape::AxialCircle {
                diameter_mm: sanitize_pos_f32(diameter_mm, 80.0, 5.0, 1000.0),
                hub_ratio: if hub_ratio.is_finite() {
                    hub_ratio.clamp(0.0, 0.70)
                } else {
                    0.35
                },
            },
            FanShape::RadialBlower {
                width_mm,
                height_mm,
            } => FanShape::RadialBlower {
                width_mm: sanitize_pos_f32(width_mm, 20.0, 3.0, 1000.0),
                height_mm: sanitize_pos_f32(height_mm, 15.0, 3.0, 1000.0),
            },
        };
        let dims_mm = match sanitized_shape {
            FanShape::AxialCircle { diameter_mm, .. } => [diameter_mm, diameter_mm, 25.0],
            FanShape::RadialBlower {
                width_mm,
                height_mm,
            } => [width_mm, height_mm, width_mm.max(height_mm)],
        };
        let raw_name = name.into();
        let clean_name = if raw_name.trim().is_empty() {
            "Custom Fan".to_string()
        } else {
            raw_name
        };
        Self {
            id: "custom".to_string(),
            name: clean_name,
            category: FanCategory::Custom,
            shape: sanitized_shape,
            dims_mm,
            q_max_cfm: sanitize_pos_f32(q_max_cfm, 50.0, 0.1, 20_000.0),
            p_max_pa: sanitize_pos_f32(p_max_pa, 25.0, 0.5, 50_000.0),
            swirl_ratio: if swirl_ratio.is_finite() {
                swirl_ratio.clamp(0.0, 0.5)
            } else {
                0.0
            },
            custom_pq_points: Vec::new(),
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn axial(
    id: &str,
    name: &str,
    category: FanCategory,
    d_mm: f32,
    depth_mm: f32,
    hub_ratio: f32,
    q_cfm: f32,
    p_pa: f32,
    swirl: f32,
) -> FanSpec {
    FanSpec {
        id: id.to_string(),
        name: name.to_string(),
        category,
        shape: FanShape::AxialCircle {
            diameter_mm: d_mm,
            hub_ratio,
        },
        dims_mm: [d_mm, d_mm, depth_mm],
        q_max_cfm: q_cfm,
        p_max_pa: p_pa,
        swirl_ratio: swirl,
        custom_pq_points: Vec::new(),
    }
}

fn blower(
    id: &str,
    name: &str,
    housing_mm: [f32; 3],
    outlet_w_mm: f32,
    outlet_h_mm: f32,
    q_cfm: f32,
    p_pa: f32,
) -> FanSpec {
    FanSpec {
        id: id.to_string(),
        name: name.to_string(),
        category: FanCategory::Printers3d,
        shape: FanShape::RadialBlower {
            width_mm: outlet_w_mm,
            height_mm: outlet_h_mm,
        },
        dims_mm: housing_mm,
        q_max_cfm: q_cfm,
        p_max_pa: p_pa,
        swirl_ratio: 0.0,
        custom_pq_points: Vec::new(),
    }
}

/// Returns the complete built-in library of cooling fans across all 5 categories.
#[must_use]
pub fn all_fan_presets() -> Vec<FanSpec> {
    use FanCategory::*;
    vec![
        // 1. 3D Printers & Small Electronics
        axial(
            "2510",
            "Axial 2510 (25×10 mm)",
            Printers3d,
            25.0,
            10.0,
            0.44,
            2.1,
            18.0,
            0.14,
        ),
        axial(
            "3010",
            "Axial 3010 (30×10 mm)",
            Printers3d,
            30.0,
            10.0,
            0.42,
            3.6,
            24.0,
            0.14,
        ),
        axial(
            "4010",
            "Axial 4010 (40×10 mm Hotend)",
            Printers3d,
            40.0,
            10.0,
            0.40,
            6.5,
            26.0,
            0.14,
        ),
        axial(
            "4020",
            "Axial 4020 (40×20 mm High-Static)",
            Printers3d,
            40.0,
            20.0,
            0.40,
            8.2,
            48.0,
            0.15,
        ),
        axial(
            "5010",
            "Axial 5010 (50×10 mm)",
            Printers3d,
            50.0,
            10.0,
            0.38,
            10.5,
            28.0,
            0.14,
        ),
        axial(
            "6015",
            "Axial 6015 (60×15 mm Electronics)",
            Printers3d,
            60.0,
            15.0,
            0.38,
            18.0,
            35.0,
            0.13,
        ),
        axial(
            "6025",
            "Axial 6025 (60×25 mm PSU/Bay)",
            Printers3d,
            60.0,
            25.0,
            0.38,
            25.0,
            58.0,
            0.14,
        ),
        blower(
            "blower-3010",
            "Radial Blower 3010 (11×7.5 mm outlet)",
            [30.0, 30.0, 10.0],
            11.0,
            7.5,
            1.6,
            85.0,
        ),
        blower(
            "blower-4010",
            "Radial Blower 4010 (15×8 mm outlet)",
            [40.0, 40.0, 10.0],
            15.0,
            8.0,
            2.8,
            130.0,
        ),
        blower(
            "blower-4020",
            "Radial Blower 4020 (16×16 mm outlet)",
            [40.0, 40.0, 20.0],
            16.0,
            16.0,
            4.2,
            210.0,
        ),
        blower(
            "5015",
            "Radial Blower 5015 (20×15 mm outlet)",
            [50.0, 50.0, 15.0],
            20.0,
            15.0,
            5.8,
            260.0,
        ),
        blower(
            "5020",
            "Radial Blower 5020 (20×17 mm outlet)",
            [50.0, 50.0, 20.0],
            20.0,
            17.0,
            7.4,
            340.0,
        ),
        blower(
            "7530",
            "Radial Blower 7530 (32×26 mm outlet)",
            [75.0, 75.0, 30.0],
            32.0,
            26.0,
            16.5,
            450.0,
        ),
        blower(
            "9733",
            "Radial Blower 9733 (52×29 mm high-flow)",
            [97.0, 97.0, 33.0],
            52.0,
            29.0,
            34.0,
            620.0,
        ),
        axial(
            "ws7040",
            "CPAP Turbine WS7040 (18 mm hose, ~5.2 kPa)",
            Printers3d,
            18.0,
            40.0,
            0.0,
            14.5,
            5200.0,
            0.05,
        ),
        // 2. PC Cases, Radiators & SFF/ITX
        axial(
            "8015",
            "80×15 Slim Case Fan",
            PcCasesRadiators,
            80.0,
            15.0,
            0.36,
            24.0,
            11.0,
            0.12,
        ),
        axial(
            "8025",
            "80×25 Case / SFF Fan",
            PcCasesRadiators,
            80.0,
            25.0,
            0.36,
            32.0,
            22.0,
            0.13,
        ),
        axial(
            "9214",
            "92×14 Slim Low-Profile (SFF/ITX)",
            PcCasesRadiators,
            92.0,
            14.0,
            0.36,
            29.7,
            16.0,
            0.12,
        ),
        axial(
            "9225",
            "92×25 Tower / ITX Cooler Fan",
            PcCasesRadiators,
            92.0,
            25.0,
            0.36,
            46.0,
            23.0,
            0.13,
        ),
        axial(
            "12015",
            "120×15 Slim SFF/Radiator Fan",
            PcCasesRadiators,
            120.0,
            15.0,
            0.35,
            55.0,
            15.0,
            0.12,
        ),
        axial(
            "12025-af",
            "120×25 Airflow Case Fan",
            PcCasesRadiators,
            120.0,
            25.0,
            0.34,
            68.0,
            19.0,
            0.12,
        ),
        axial(
            "12025-sp",
            "120×25 Static Pressure Radiator",
            PcCasesRadiators,
            120.0,
            25.0,
            0.35,
            60.0,
            29.0,
            0.12,
        ),
        axial(
            "12030",
            "120×30 High-Pressure (T30-class)",
            PcCasesRadiators,
            120.0,
            30.0,
            0.35,
            101.0,
            70.0,
            0.13,
        ),
        axial(
            "14015",
            "140×15 Slim Case Fan",
            PcCasesRadiators,
            140.0,
            15.0,
            0.34,
            66.0,
            12.0,
            0.11,
        ),
        axial(
            "14025",
            "140×25 Performance Radiator/Case",
            PcCasesRadiators,
            140.0,
            25.0,
            0.34,
            85.0,
            24.0,
            0.12,
        ),
        axial(
            "14030",
            "140×30 High-Static Enthusiast",
            PcCasesRadiators,
            140.0,
            30.0,
            0.34,
            112.0,
            44.0,
            0.12,
        ),
        axial(
            "18032",
            "180×32 High-Volume Chassis Fan",
            PcCasesRadiators,
            180.0,
            32.0,
            0.32,
            150.0,
            26.0,
            0.10,
        ),
        axial(
            "20030",
            "200×30 Wide Mesh Intake Fan",
            PcCasesRadiators,
            200.0,
            30.0,
            0.32,
            110.0,
            14.0,
            0.10,
        ),
        // 3. NAS & Home Servers
        axial(
            "nas-4020",
            "40×20 Quiet Mini-NAS / Switch",
            NasHomeServers,
            40.0,
            20.0,
            0.40,
            5.5,
            22.0,
            0.12,
        ),
        axial(
            "nas-6025",
            "60×25 Silent NAS Enclosure",
            NasHomeServers,
            60.0,
            25.0,
            0.38,
            17.2,
            21.0,
            0.12,
        ),
        axial(
            "nas-7015",
            "70×15 Compact Storage Fan",
            NasHomeServers,
            70.0,
            15.0,
            0.38,
            21.0,
            15.0,
            0.12,
        ),
        axial(
            "nas-7025",
            "70×25 NAS Drive Array Fan",
            NasHomeServers,
            70.0,
            25.0,
            0.38,
            28.5,
            28.0,
            0.12,
        ),
        axial(
            "nas-8025-q",
            "80×25 Quiet Home-NAS Exhaust",
            NasHomeServers,
            80.0,
            25.0,
            0.36,
            29.0,
            19.0,
            0.12,
        ),
        axial(
            "nas-8025-hp",
            "80×25 High-Pressure HDD Cage",
            NasHomeServers,
            80.0,
            25.0,
            0.38,
            48.0,
            62.0,
            0.14,
        ),
        axial(
            "nas-9225",
            "92×25 NAS Backplane Fan",
            NasHomeServers,
            92.0,
            25.0,
            0.36,
            44.0,
            31.0,
            0.12,
        ),
        axial(
            "nas-12025",
            "120×25 4–8 Bay HDD Cage Fan",
            NasHomeServers,
            120.0,
            25.0,
            0.35,
            62.0,
            34.0,
            0.12,
        ),
        // 4. Servers & Data Centers
        axial(
            "4028",
            "1U Server 40×28 High-Static",
            ServersDataCenters,
            40.0,
            28.0,
            0.42,
            24.0,
            390.0,
            0.16,
        ),
        axial(
            "4056",
            "1U Dual-Rotor 40×56 Counter-Rotating",
            ServersDataCenters,
            40.0,
            56.0,
            0.42,
            34.0,
            960.0,
            0.0,
        ),
        axial(
            "6038",
            "2U Server 60×38 Rack Fan",
            ServersDataCenters,
            60.0,
            38.0,
            0.40,
            58.0,
            360.0,
            0.15,
        ),
        axial(
            "6056",
            "2U Dual-Rotor 60×56 Counter-Rotating",
            ServersDataCenters,
            60.0,
            56.0,
            0.40,
            78.0,
            820.0,
            0.0,
        ),
        axial(
            "8038",
            "2U Server 80×38 High-Static Rack",
            ServersDataCenters,
            80.0,
            38.0,
            0.38,
            96.0,
            310.0,
            0.15,
        ),
        axial(
            "8056",
            "2U Server 80×56 High-Pressure",
            ServersDataCenters,
            80.0,
            56.0,
            0.38,
            122.0,
            580.0,
            0.14,
        ),
        axial(
            "8076",
            "2U Dual-Rotor 80×76 Counter-Rotating",
            ServersDataCenters,
            80.0,
            76.0,
            0.38,
            148.0,
            940.0,
            0.0,
        ),
        axial(
            "9238",
            "3U Server 92×38 GPU Node Fan",
            ServersDataCenters,
            92.0,
            38.0,
            0.38,
            135.0,
            350.0,
            0.14,
        ),
        axial(
            "12038",
            "4U / GPU Server 120×38 Heavy-Duty",
            ServersDataCenters,
            120.0,
            38.0,
            0.36,
            220.0,
            410.0,
            0.14,
        ),
        axial(
            "12076",
            "4U Dual-Rotor 120×76 Counter-Rotating",
            ServersDataCenters,
            120.0,
            76.0,
            0.36,
            290.0,
            1050.0,
            0.0,
        ),
        axial(
            "14038",
            "4U Compute Node 140×38 Server Fan",
            ServersDataCenters,
            140.0,
            38.0,
            0.35,
            280.0,
            380.0,
            0.13,
        ),
        axial(
            "17251",
            "Cabinet Axial 172×51 High-Flow",
            ServersDataCenters,
            172.0,
            51.0,
            0.34,
            390.0,
            340.0,
            0.12,
        ),
        axial(
            "17215051",
            "Cabinet Flattened 172×150×51 Rack Blower",
            ServersDataCenters,
            150.0,
            51.0,
            0.34,
            350.0,
            310.0,
            0.12,
        ),
        // 5. Custom template
        FanSpec::custom(
            "Custom Datasheet Fan",
            FanShape::AxialCircle {
                diameter_mm: 80.0,
                hub_ratio: 0.36,
            },
            45.0,
            40.0,
            0.10,
        ),
    ]
}

/// Returns presets belonging to `category`.
#[must_use]
pub fn fan_presets_in_category(category: FanCategory) -> Vec<FanSpec> {
    all_fan_presets()
        .into_iter()
        .filter(|f| f.category == category)
        .collect()
}

/// Resolves a fan preset by CLI/config ID or common alias (case-insensitive).
#[must_use]
pub fn find_fan_preset(query: &str) -> Option<FanSpec> {
    let key = query.trim().to_ascii_lowercase().replace(['×', ' '], "");
    if key.is_empty() {
        return None;
    }
    let canonical = match key.as_str() {
        "blower-5015" => "5015",
        "blower-5020" => "5020",
        "blower-7530" => "7530",
        "blower-9733" => "9733",
        "cpap-ws7040" => "ws7040",
        "12025" | "120x25" => "12025-af",
        "t30" | "120x30" => "12030",
        "80x38" => "8038",
        "4056-cr" => "4056",
        "6056-cr" => "6056",
        "8076-cr" => "8076",
        "12076-cr" => "12076",
        "172x51" => "17251",
        "172x150x51" => "17215051",
        "40x20" => "nas-4020",
        "80x25" => "8025",
        "92x25" => "9225",
        "140x25" => "14025",
        _ => key.as_str(),
    };
    all_fan_presets()
        .into_iter()
        .find(|f| f.id.eq_ignore_ascii_case(canonical))
}

/// Solves `P* = r_eff * (sum_i Q_i(P*))^2` via 40-step monotone bisection at sea level.
/// Returns `(operating_delta_p_pa, per_fan_flows_cfm)`.
#[must_use]
pub fn solve_parallel_pq_operating_point(
    fans: &[(&FanSpec, f32)],
    r_eff_pa_per_cfm2: f64,
) -> (f64, Vec<f64>) {
    solve_parallel_pq_operating_point_density(fans, r_eff_pa_per_cfm2, AIR_DENSITY_KG_M3)
}

/// Solves parallel fan P–Q operating point scaled by working fluid density `rho_kg_m3`.
#[must_use]
pub fn solve_parallel_pq_operating_point_density(
    fans: &[(&FanSpec, f32)],
    r_eff_pa_per_cfm2: f64,
    rho_kg_m3: f64,
) -> (f64, Vec<f64>) {
    if fans.is_empty() {
        return (0.0, Vec::new());
    }
    let r = if r_eff_pa_per_cfm2.is_finite() && r_eff_pa_per_cfm2 > 0.0 {
        r_eff_pa_per_cfm2
    } else {
        0.0
    };
    let p_hi_init = fans
        .iter()
        .map(|(f, pwm)| f.p_max_pa_at_pwm_density(*pwm, rho_kg_m3))
        .fold(0.0_f64, f64::max);
    if p_hi_init <= 1.0e-12 {
        return (0.0, vec![0.0; fans.len()]);
    }

    let mut lo = 0.0_f64;
    let mut hi = p_hi_init;
    for _ in 0..40 {
        let mid = 0.5 * (lo + hi);
        let q_sum: f64 = fans
            .iter()
            .map(|(f, pwm)| f.flow_at_pressure_cfm_density(mid, *pwm, rho_kg_m3))
            .sum();
        let p_sys = r * q_sum * q_sum;
        // System curve p_sys(P) is strictly non-increasing while P is strictly increasing -> unique root
        if p_sys >= mid {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    let p_star = 0.5 * (lo + hi);
    let q_each = fans
        .iter()
        .map(|(f, pwm)| f.flow_at_pressure_cfm_density(p_star, *pwm, rho_kg_m3))
        .collect();
    (p_star, q_each)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fan_library_completeness_and_lookup() {
        let all = all_fan_presets();
        for cat in FanCategory::ALL {
            assert!(
                !fan_presets_in_category(*cat).is_empty(),
                "Category {:?} must not be empty",
                cat
            );
        }
        assert!(all.len() >= 45);

        let required_ids = [
            "2510",
            "3010",
            "4010",
            "4020",
            "5010",
            "6015",
            "6025",
            "blower-3010",
            "blower-4010",
            "blower-4020",
            "5015",
            "blower-5015",
            "5020",
            "7530",
            "9733",
            "ws7040",
            "cpap-ws7040",
            "8015",
            "8025",
            "9214",
            "9225",
            "12015",
            "12025",
            "12025-af",
            "12025-sp",
            "12030",
            "t30",
            "14015",
            "14025",
            "14030",
            "18032",
            "20030",
            "nas-4020",
            "nas-6025",
            "nas-7015",
            "nas-7025",
            "nas-8025-q",
            "nas-8025-hp",
            "nas-9225",
            "nas-12025",
            "4028",
            "4056",
            "4056-cr",
            "6038",
            "6056",
            "8038",
            "8056",
            "8076",
            "9238",
            "12038",
            "12076",
            "14038",
            "17251",
            "17215051",
            "172x150x51",
            "custom",
        ];
        for id in required_ids {
            assert!(find_fan_preset(id).is_some(), "Missing fan preset '{id}'");
        }
        assert!(find_fan_preset("").is_none());
        assert!(find_fan_preset("nonexistent-fan-xyz").is_none());
    }

    #[test]
    fn pq_curve_affinity_laws_and_bisection() {
        let f5015 = find_fan_preset("5015").expect("5015 blower");
        assert!((f5015.q_max_cfm_at_pwm(50.0) - 0.5 * f64::from(f5015.q_max_cfm)).abs() < 1e-9);
        assert!((f5015.p_max_pa_at_pwm(50.0) - 0.25 * f64::from(f5015.p_max_pa)).abs() < 1e-9);
        assert!((pa_to_mmh2o(PA_PER_MMH2O) - 1.0).abs() < 1e-9);

        // Round-trip PQ inverse check
        for q_frac in [0.0, 0.2, 0.5, 0.85, 1.0] {
            let q = q_frac * f5015.q_max_cfm_at_pwm(80.0);
            let p = f5015.pressure_at_flow_pa(q, 80.0);
            let q_back = f5015.flow_at_pressure_cfm(p, 80.0);
            assert!(
                (q - q_back).abs() < 1e-6,
                "Round-trip mismatch: {q} vs {q_back}"
            );
        }

        // Parallel 3x 8038 fans against system resistance
        let f8038 = find_fan_preset("8038").expect("8038");
        let fans = [(&f8038, 100.0_f32); 3];
        let r_sys = 0.004;
        let (p_star, q_vec) = solve_parallel_pq_operating_point(&fans, r_sys);
        let q_tot: f64 = q_vec.iter().sum();
        assert!((r_sys * q_tot * q_tot - p_star).abs() < 1e-5);
        assert!((f8038.pressure_at_flow_pa(q_vec[0], 100.0) - p_star).abs() < 1e-5);

        // Density scaling check: ΔP(ρ) = ΔP0 * (ρ / 1.225)
        let rho_10km = 0.4135;
        let p_sea = f8038.pressure_at_flow_pa_density(20.0, 100.0, AIR_DENSITY_KG_M3);
        let p_alt = f8038.pressure_at_flow_pa_density(20.0, 100.0, rho_10km);
        assert!(
            ((p_alt / p_sea) - (rho_10km / AIR_DENSITY_KG_M3)).abs() < 1e-9,
            "Fan pressure must scale linearly with fluid density"
        );

        // Datasheet custom P-Q points interpolation & round-trip inversion
        let mut datasheet = f8038.clone();
        datasheet.set_custom_pq_points(vec![
            [0.0, 200.0],
            [25.0, 140.0],
            [50.0, 75.0],
            [80.0, 0.0],
        ]);
        assert!((datasheet.pressure_at_flow_pa(25.0, 100.0) - 140.0).abs() < 1e-6);
        let q_inv = datasheet.flow_at_pressure_cfm(107.5, 100.0);
        assert!((q_inv - 37.5).abs() < 1e-4);

        // Custom zero-panic sanitization under NaN/Inf/negative inputs
        let bad = FanSpec::custom(
            "",
            FanShape::AxialCircle {
                diameter_mm: f32::NAN,
                hub_ratio: -9.0,
            },
            f32::INFINITY,
            -10.0,
            f32::NAN,
        );
        assert!(bad.q_max_cfm.is_finite() && bad.q_max_cfm > 0.0);
        assert!(bad.p_max_pa.is_finite() && bad.p_max_pa > 0.0);
        assert!(bad.open_air_velocity_ms(f32::NAN).is_finite());
    }

    #[test]
    fn custom_pq_preserves_axial_stall_dip_and_inverts_right_branch() {
        let mut axial = find_fan_preset("8038").expect("8038");
        axial.set_custom_pq_points(vec![
            [0.0, 200.0],
            [15.0, 120.0],
            [25.0, 150.0],
            [50.0, 75.0],
            [80.0, 0.0],
        ]);
        assert!((f64::from(axial.p_max_pa) - 200.0).abs() < 1e-4);
        assert!(
            (axial.pressure_at_flow_pa(15.0, 100.0) - 120.0).abs() < 1e-6,
            "Axial stall dip at Q=15 CFM must not be flattened"
        );
        assert!((axial.pressure_at_flow_pa(25.0, 100.0) - 150.0).abs() < 1e-6);

        // ΔP = 135 Pa occurs on [0,15], [15,25], and [25,50]; inversion must select [25,50] -> Q = 30 CFM
        let q_right = axial.flow_at_pressure_cfm(135.0, 100.0);
        assert!(
            (q_right - 30.0).abs() < 1e-6,
            "Expected rightmost stable branch Q=30.0 CFM at dP=135 Pa, got {q_right}"
        );
    }
}
