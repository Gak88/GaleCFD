//! Pure-CPU solver, module, probe, clip-box, and camera specification structs (zero GPU dependencies).

use bytemuck::{Pod, Zeroable};
use glam::{Mat4, Vec3};

pub const MAX_POROUS_ZONES: usize = 8;

/// Lattice distribution storage precision.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StoragePrecision {
    F32,
    F16,
}

impl StoragePrecision {
    #[must_use]
    pub fn label(&self) -> &'static str {
        match self {
            Self::F32 => "f32 (Exact)",
            Self::F16 => "f16 (Compressed)",
        }
    }
}

/// Collision operator variant.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CollisionModel {
    Cumulant,
    Trt,
}

/// Subgrid-scale and wall-modeled turbulence closure selection.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TurbulenceModel {
    /// Selects `None` for laminar/low Re (`cs <= 0` or `Re < 500`), `Wale` for transitional/turbulent
    /// (`500 <= Re < 300_000`), and `WaleWallModeled` (Exchange-Point Slip WMLES) for `Re >= 300_000`.
    Auto,
    None,
    Smagorinsky,
    Wale,
    WaleWallModeled,
}

/// Bottom tunnel wall boundary condition.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GroundMode {
    FreeSlip,
    StationaryWall,
    MovingBelt,
}

/// Predefined 3D computational grid resolutions.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GridPreset {
    Fast,
    Default,
    High,
    Ultra,
    UltraPlus,
    Custom(u32, u32, u32),
}

impl GridPreset {
    #[must_use]
    pub fn dims(&self) -> (u32, u32, u32) {
        match *self {
            Self::Fast => (128, 64, 64),
            Self::Default => (256, 128, 128),
            Self::High => (384, 160, 160),
            Self::Ultra => (512, 256, 256),
            Self::UltraPlus => (768, 384, 352),
            Self::Custom(nx, ny, nz) => (nx.max(16), ny.max(16), nz.max(4)),
        }
    }

    #[must_use]
    pub fn label(&self) -> &'static str {
        match self {
            Self::Fast => "Fast (128×64×64)",
            Self::Default => "Default (256×128×128)",
            Self::High => "High (384×160×160)",
            Self::Ultra => "Ultra (512×256×256)",
            Self::UltraPlus => "Ultra+ (768×384×352 F16 — 103.8M)",
            Self::Custom(..) => "Custom",
        }
    }
}

/// Reference area convention for aerodynamic coefficients (`Cd`, `Cl`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AreaMode {
    Frontal,
    Planform,
}

/// Top-level 3D simulation boundary architecture.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum SimulationMode {
    #[default]
    ExternalTunnel,
    InternalFlow,
}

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
            Self::DustFilter => ([1.8e7, 2.2e7, 2.2e7], [140.0, 220.0, 220.0]),
            Self::PerforatedPanel => ([4.5e6, 8.0e7, 8.0e7], [110.0, 950.0, 950.0]),
            Self::Radiator240 => ([9.5e6, 2.5e8, 2.5e8], [210.0, 2400.0, 2400.0]),
            Self::Radiator360 => ([1.2e7, 3.0e8, 3.0e8], [260.0, 3000.0, 3000.0]),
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
    pub center_norm: [f32; 3],
    pub half_extents_norm: [f32; 3],
    pub center_lb_override: Option<[f32; 3]>,
    pub half_extents_lb_override: Option<[f32; 3]>,
    pub rotation_deg: [f32; 3],
    pub viscous_d: [f64; 3],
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
    pub center_shape: [f32; 4],
    pub half_extents: [f32; 4],
    pub e1: [f32; 4],
    pub e2: [f32; 4],
    pub e3: [f32; 4],
    pub d_lb: [f32; 4],
    pub f_lb: [f32; 4],
}

/// GPU uniform layout at `@binding(10)` (`MultiZoneUniform`).
#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub struct MultiZoneUniform {
    pub num_porous: u32,
    pub duct_inlet_mode: u32,
    pub duct_outlet_mode: u32,
    pub _pad0: u32,
    pub inlet_rho_lb: f32,
    pub outlet_rho_lb: f32,
    pub inlet_u_lb: f32,
    pub _pad1: f32,
    pub inlet_box_min: [f32; 4],
    pub inlet_box_max: [f32; 4],
    pub outlet_box_min: [f32; 4],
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

/// Spatial injection pattern for dimensionless tracer concentration `c in [0, 1]`.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub enum ScalarSourceMode {
    InletFace,
    #[default]
    InletTopHalf,
    FanPorts,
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

/// 3D point probe specification in normalized domain coordinates `[0, 1]^3`.
#[derive(Clone, Debug, PartialEq)]
pub struct PointProbeSpec {
    pub name: String,
    pub pos_norm: [f32; 3],
}

impl Default for PointProbeSpec {
    fn default() -> Self {
        Self {
            name: "Probe 1".to_string(),
            pos_norm: [0.55, 0.50, 0.50],
        }
    }
}

/// 3D line rake specification in normalized domain coordinates `[0, 1]^3`.
#[derive(Clone, Debug, PartialEq)]
pub struct LineRakeSpec {
    pub name: String,
    pub start_norm: [f32; 3],
    pub end_norm: [f32; 3],
    pub num_samples: usize,
}

impl Default for LineRakeSpec {
    fn default() -> Self {
        Self {
            name: "Wake Rake".to_string(),
            start_norm: [0.55, 0.15, 0.50],
            end_norm: [0.55, 0.85, 0.50],
            num_samples: 32,
        }
    }
}

/// Arbitrarily oriented rectangular flux measurement plane in normalized `[0, 1]^3` coordinates.
#[derive(Clone, Debug, PartialEq)]
pub struct FluxPlaneSpec {
    pub name: String,
    pub center_norm: [f32; 3],
    pub normal: [f32; 3],
    pub span_u: f32,
    pub span_v: f32,
}

impl Default for FluxPlaneSpec {
    fn default() -> Self {
        Self {
            name: "Flux Plane 1".to_string(),
            center_norm: [0.50, 0.50, 0.50],
            normal: [1.0, 0.0, 0.0],
            span_u: 1.0,
            span_v: 1.0,
        }
    }
}

/// Interactive axis-aligned 3D clipping box in normalized domain coordinates `[0, 1]^3`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ClipBox {
    pub enabled: bool,
    pub min_frac: [f32; 3],
    pub max_frac: [f32; 3],
}

impl Default for ClipBox {
    fn default() -> Self {
        Self {
            enabled: false,
            min_frac: [0.0, 0.0, 0.0],
            max_frac: [1.0, 1.0, 1.0],
        }
    }
}

impl ClipBox {
    /// Returns `(clip_min_lat_with_enable_w, clip_max_lat)` in `[0..nx-1, 0..ny-1, 0..nz-1]`.
    #[must_use]
    pub fn lattice_bounds(&self, nx: u32, ny: u32, nz: u32) -> ([f32; 4], [f32; 4]) {
        if !self.enabled {
            return ([0.0, 0.0, 0.0, 0.0], [nx as f32, ny as f32, nz as f32, 0.0]);
        }
        let dims = [
            (nx.saturating_sub(1)) as f32,
            (ny.saturating_sub(1)) as f32,
            (nz.saturating_sub(1)) as f32,
        ];
        let mut bmin = [0.0_f32; 4];
        let mut bmax = [0.0_f32; 4];
        for a in 0..3 {
            let lo = self.min_frac[a].clamp(0.0, 1.0);
            let hi = self.max_frac[a].clamp(lo, 1.0);
            bmin[a] = lo * dims[a];
            bmax[a] = hi * dims[a];
        }
        bmin[3] = 1.0;
        (bmin, bmax)
    }

    #[must_use]
    pub fn world_bounds(&self, nx: u32, ny: u32, nz: u32) -> (Vec3, Vec3) {
        let (bmin, bmax) = self.lattice_bounds(nx, ny, nz);
        let inv_ny = 1.0 / (ny.max(1) as f32);
        let half = Vec3::new(0.5 * nx as f32, 0.5 * ny as f32, 0.5 * nz as f32);
        (
            (Vec3::new(bmin[0], bmin[1], bmin[2]) - half) * inv_ny,
            (Vec3::new(bmax[0], bmax[1], bmax[2]) - half) * inv_ny,
        )
    }
}

/// Orbital 3D camera in right-handed Y-up coordinates (`+X` streamwise, `+Y` up, `+Z` span).
#[derive(Clone, Debug)]
pub struct OrbitCamera {
    pub target: Vec3,
    pub yaw: f32,
    pub pitch: f32,
    pub distance: f32,
    pub fov_y_rad: f32,
}

impl Default for OrbitCamera {
    fn default() -> Self {
        Self {
            target: Vec3::new(-0.18, 0.0, 0.0),
            yaw: 0.58,
            pitch: 0.34,
            distance: 1.72,
            fov_y_rad: 42.0_f32.to_radians(),
        }
    }
}

impl OrbitCamera {
    #[must_use]
    pub fn eye(&self) -> Vec3 {
        let cp = self.pitch.cos();
        let dir = Vec3::new(cp * self.yaw.sin(), self.pitch.sin(), cp * self.yaw.cos());
        self.target + dir * self.distance
    }

    #[must_use]
    pub fn view_proj(&self, aspect: f32) -> Mat4 {
        let view = Mat4::look_at_rh(self.eye(), self.target, Vec3::Y);
        let proj = Mat4::perspective_rh(self.fov_y_rad, aspect.max(0.1), 0.02, 40.0);
        proj * view
    }

    pub fn orbit(&mut self, delta_yaw: f32, delta_pitch: f32) {
        self.yaw += delta_yaw;
        self.pitch = (self.pitch + delta_pitch).clamp(-1.52, 1.52);
    }

    pub fn pan(&mut self, delta_x: f32, delta_y: f32) {
        let forward = (self.target - self.eye()).normalize_or_zero();
        let right = forward.cross(Vec3::Y).normalize_or_zero();
        let up = right.cross(forward).normalize_or_zero();
        let scale = self.distance * 0.65;
        self.target += (-right * delta_x + up * delta_y) * scale;
    }

    pub fn zoom(&mut self, factor: f32) {
        self.distance = (self.distance * factor).clamp(0.12, 15.0);
    }

    pub fn reset(&mut self) {
        *self = Self::default();
    }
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

    #[test]
    fn clip_box_clamps_and_orders_bounds() {
        let cb = ClipBox {
            enabled: true,
            min_frac: [0.8, -0.5, 0.2],
            max_frac: [0.3, 1.5, 0.9],
        };
        let (bmin, bmax) = cb.lattice_bounds(101, 51, 51);
        assert!((bmin[0] - 80.0).abs() < 1e-5);
        assert!((bmax[0] - 80.0).abs() < 1e-5);
        assert!((bmin[1] - 0.0).abs() < 1e-5);
        assert!((bmax[1] - 50.0).abs() < 1e-5);
        assert!((bmin[3] - 1.0).abs() < 1e-5);
    }
}
