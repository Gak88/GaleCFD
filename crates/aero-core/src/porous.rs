//! Isotropic & anisotropic Darcy–Forchheimer porous zones and duct inlet/outlet boundary conditions.

use bytemuck::{Pod, Zeroable};

pub const MAX_POROUS_ZONES: usize = 8;

/// Built-in engineering porous-media presets (`D [1/m^2]` viscous, `F [1/m]` inertial).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum PorousPreset {
    #[default]
    DustFilter,
    PerforatedPanel,
    Radiator240,
    Radiator360,
    Honeycomb,
    Custom,
}

impl PorousPreset {
    pub const ALL: &'static [Self] = &[
        Self::DustFilter,
        Self::PerforatedPanel,
        Self::Radiator240,
        Self::Radiator360,
        Self::Honeycomb,
        Self::Custom,
    ];

    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::DustFilter => "Mesh Dust Filter",
            Self::PerforatedPanel => "Perforated Intake Panel",
            Self::Radiator240 => "Liquid Radiator 240",
            Self::Radiator360 => "Liquid Radiator 360",
            Self::Honeycomb => "Anisotropic Honeycomb Straightener",
            Self::Custom => "Custom Darcy-Forchheimer",
        }
    }

    #[must_use]
    pub const fn code(self) -> &'static str {
        match self {
            Self::DustFilter => "dust-filter",
            Self::PerforatedPanel => "perforated-panel",
            Self::Radiator240 => "radiator-240",
            Self::Radiator360 => "radiator-360",
            Self::Honeycomb => "honeycomb",
            Self::Custom => "custom",
        }
    }

    #[must_use]
    pub fn from_code(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "dust-filter" | "filter" => Some(Self::DustFilter),
            "perforated-panel" | "panel" | "perf" => Some(Self::PerforatedPanel),
            "radiator-240" | "rad240" => Some(Self::Radiator240),
            "radiator-360" | "rad360" => Some(Self::Radiator360),
            "honeycomb" => Some(Self::Honeycomb),
            "custom" => Some(Self::Custom),
            _ => None,
        }
    }

    /// Returns `(viscous_d [1/m^2], inertial_f [1/m])` along principal axes `[e1, e2, e3]`.
    #[must_use]
    pub const fn default_coeffs(self) -> ([f64; 3], [f64; 3]) {
        match self {
            // Fine mesh filter: primarily isotropic moderate resistance
            Self::DustFilter => ([1.8e7, 2.2e7, 2.2e7], [140.0, 220.0, 220.0]),
            // Punched panel: low axial resistance along e1, higher crossflow resistance
            Self::PerforatedPanel => ([4.5e6, 8.0e7, 8.0e7], [110.0, 950.0, 950.0]),
            // Dense dual-fan liquid cooling core
            Self::Radiator240 => ([9.5e6, 2.5e8, 2.5e8], [210.0, 2400.0, 2400.0]),
            // 360mm thick multi-pass radiator
            Self::Radiator360 => ([1.2e7, 3.0e8, 3.0e8], [260.0, 3000.0, 3000.0]),
            // Flow straightener: very low streamwise resistance e1, huge transverse suppression e2/e3
            Self::Honeycomb => ([8.0e5, 6.0e8, 6.0e8], [12.0, 5000.0, 5000.0]),
            Self::Custom => ([1.0e7, 1.0e7, 1.0e7], [100.0, 100.0, 100.0]),
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum PorousShape {
    #[default]
    Box,
    Cylinder,
}

/// Oriented isotropic/orthotropic Darcy–Forchheimer resistance zone:
/// `S = -mu * D * u - 0.5 * rho * |u| * F * u` in local axes `(e1, e2, e3)`.
#[derive(Clone, Debug, PartialEq)]
pub struct PorousZone {
    pub name: String,
    pub preset: PorousPreset,
    pub shape: PorousShape,
    pub enabled: bool,
    /// Normalized domain center `[0..=1]^3` (used unless `center_lb_override` is set).
    pub center_norm: [f32; 3],
    /// Normalized domain half-extents in `[0..=0.5]^3` along `(e1, e2, e3)`.
    /// For `Cylinder`, `e1` is the cylinder axis (`half_extents_norm[0]` = half-length,
    /// `half_extents_norm[1]` = normalized radius fraction of `ny`).
    pub half_extents_norm: [f32; 3],
    pub center_lb_override: Option<[f32; 3]>,
    pub half_extents_lb_override: Option<[f32; 3]>,
    /// Euler angles `[roll_x, yaw_y, pitch_z]` in degrees defining local basis `(e1, e2, e3)`.
    pub rotation_deg: [f32; 3],
    /// Principal viscous resistance tensor diagonal `D = 1/K [1/m^2]`.
    pub viscous_d: [f64; 3],
    /// Principal inertial resistance tensor diagonal `F [1/m]`.
    pub inertial_f: [f64; 3],
}

impl Default for PorousZone {
    fn default() -> Self {
        let preset = PorousPreset::DustFilter;
        let (viscous_d, inertial_f) = preset.default_coeffs();
        Self {
            name: preset.label().to_string(),
            preset,
            shape: PorousShape::Box,
            enabled: true,
            center_norm: [0.45, 0.50, 0.50],
            half_extents_norm: [0.05, 0.25, 0.25],
            center_lb_override: None,
            half_extents_lb_override: None,
            rotation_deg: [0.0, 0.0, 0.0],
            viscous_d,
            inertial_f,
        }
    }
}

impl PorousZone {
    #[must_use]
    pub fn from_preset(preset: PorousPreset) -> Self {
        let (viscous_d, inertial_f) = preset.default_coeffs();
        Self {
            name: preset.label().to_string(),
            preset,
            viscous_d,
            inertial_f,
            ..Default::default()
        }
    }

    /// Computes orthonormal principal basis vectors `[e1, e2, e3]` from `rotation_deg` (`[rx, ry, rz]`).
    #[must_use]
    pub fn local_basis(&self) -> [[f32; 3]; 3] {
        let rx = sanitize_angle_rad(self.rotation_deg[0]);
        let ry = sanitize_angle_rad(self.rotation_deg[1]);
        let rz = sanitize_angle_rad(self.rotation_deg[2]);
        let (sx, cx) = rx.sin_cos();
        let (sy, cy) = ry.sin_cos();
        let (sz, cz) = rz.sin_cos();

        // Intrinsic X -> Z -> Y Euler rotation matrix columns = local basis vectors
        let rx_m = [[1.0, 0.0, 0.0], [0.0, cx, -sx], [0.0, sx, cx]];
        let rz_m = [[cz, -sz, 0.0], [sz, cz, 0.0], [0.0, 0.0, 1.0]];
        let ry_m = [[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]];
        let rot = mul3(ry_m, mul3(rz_m, rx_m));

        [
            [rot[0][0], rot[1][0], rot[2][0]],
            [rot[0][1], rot[1][1], rot[2][1]],
            [rot[0][2], rot[1][2], rot[2][2]],
        ]
    }
}

fn sanitize_angle_rad(deg: f32) -> f32 {
    if deg.is_finite() {
        deg.clamp(-360.0, 360.0).to_radians()
    } else {
        0.0
    }
}

fn mul3(a: [[f32; 3]; 3], b: [[f32; 3]; 3]) -> [[f32; 3]; 3] {
    let mut c = [[0.0_f32; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            c[i][j] = a[i][0] * b[0][j] + a[i][1] * b[1][j] + a[i][2] * b[2][j];
        }
    }
    c
}

/// Duct inlet boundary condition mode.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub enum DuctInletMode {
    #[default]
    DefaultVelocity,
    MassFlow {
        mass_flow_kg_s: f64,
    },
    Pressure {
        gauge_pressure_pa: f64,
    },
}

/// Duct outlet boundary condition mode.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub enum DuctOutletMode {
    #[default]
    DefaultAmbient,
    Pressure {
        gauge_pressure_pa: f64,
    },
}

/// Prescribed duct boundary conditions (`Mass-Flow Inlet`, `Pressure Inlet / Outlet`, optional patches).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct DuctBoundaryConfig {
    pub inlet: DuctInletMode,
    pub outlet: DuctOutletMode,
    pub inlet_area_m2_override: Option<f64>,
    pub inlet_patch_bounds_lb: Option<([f32; 3], [f32; 3])>,
    pub outlet_patch_bounds_lb: Option<([f32; 3], [f32; 3])>,
}

/// GPU uniform layout matching WGSL `PorousZoneGpu` (`7 * vec4<f32>` = 112 bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub struct PorousZoneGpu {
    pub center_shape: [f32; 4], // xyz center in lattice coords, w = 0 Box / 1 Cyl
    pub half_extents: [f32; 4], // xyz half-extents in lattice coords, w = active (1 or 0)
    pub e1: [f32; 4],           // orthonormal local e1, w unused
    pub e2: [f32; 4],           // orthonormal local e2, w unused
    pub e3: [f32; 4],           // orthonormal local e3, w unused
    pub d_lb: [f32; 4],         // d_lb[0..3] = nu_lb * dx^2 * D_i
    pub f_lb: [f32; 4],         // cF_lb[0..3] = 0.5 * dx * F_i
}

/// GPU uniform layout at `@binding(10)` (`MultiZoneUniform`) — zero extra storage buffers!
#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub struct MultiZoneUniform {
    pub num_porous: u32,
    pub duct_inlet_mode: u32,  // 0 = Default, 1 = MassFlow, 2 = Pressure
    pub duct_outlet_mode: u32, // 0 = Default, 1 = Pressure
    pub _pad0: u32,
    pub inlet_rho_lb: f32,
    pub outlet_rho_lb: f32,
    pub inlet_u_lb: f32,
    pub _pad1: f32,
    pub inlet_box_min: [f32; 4], // w > 0.5 enables patch filter
    pub inlet_box_max: [f32; 4],
    pub outlet_box_min: [f32; 4], // w > 0.5 enables patch filter
    pub outlet_box_max: [f32; 4],
    pub zones: [PorousZoneGpu; MAX_POROUS_ZONES],
}

/// Exact analytical Darcy–Forchheimer pressure drop `ΔP = (mu*D*u + 0.5*rho*F*u^2) * L [Pa]`.
#[inline]
#[must_use]
pub fn analytical_darcy_forchheimer_dp(
    mu_pa_s: f64,
    rho_kg_m3: f64,
    viscous_d: f64,
    inertial_f: f64,
    u_ms: f64,
    length_m: f64,
) -> f64 {
    let grad = mu_pa_s * viscous_d * u_ms + 0.5 * rho_kg_m3 * inertial_f * u_ms * u_ms.abs();
    grad * length_m.max(0.0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn porous_uniform_alignment_and_orthonormal_basis() {
        assert_eq!(std::mem::size_of::<PorousZoneGpu>(), 112);
        assert_eq!(std::mem::size_of::<MultiZoneUniform>() % 16, 0);

        let mut z = PorousZone::from_preset(PorousPreset::Honeycomb);
        z.rotation_deg = [15.0, 45.0, -25.0];
        let [e1, e2, e3] = z.local_basis();
        let dot12 = e1[0] * e2[0] + e1[1] * e2[1] + e1[2] * e2[2];
        let dot13 = e1[0] * e3[0] + e1[1] * e3[1] + e1[2] * e3[2];
        let dot23 = e2[0] * e3[0] + e2[1] * e3[1] + e2[2] * e3[2];
        assert!(dot12.abs() < 1e-6 && dot13.abs() < 1e-6 && dot23.abs() < 1e-6);

        let dp_lin = analytical_darcy_forchheimer_dp(1.8e-5, 1.225, 1.0e7, 0.0, 2.0, 0.1);
        assert!((dp_lin - 1.8e-5 * 1.0e7 * 2.0 * 0.1).abs() < 1e-9);
    }
}
