use crate::fluid::FluidSpec;
use crate::lattice::physical_to_lattice_viscosity;
use crate::porous::{DuctBoundaryConfig, PorousZone};
use crate::scalar::PassiveScalarConfig;
use bytemuck::{Pod, Zeroable};
use galecfd_fans::{InternalFlowConfig, MAX_FAN_PORTS};
use galecfd_project::{
    AreaMode, CollisionModel, GroundMode, SimulationMode, StoragePrecision, TurbulenceModel,
};
use std::sync::mpsc;

pub(super) enum InitPopBuf {
    F32(Vec<f32>),
    F16(Vec<u16>),
    PackedU32(Vec<u32>),
}

impl InitPopBuf {
    pub(super) fn as_split_bytes(&self, n: usize) -> (&[u8], &[u8]) {
        let split = 10 * n;
        match self {
            Self::F32(v) => (
                bytemuck::cast_slice(&v[..split]),
                bytemuck::cast_slice(&v[split..]),
            ),
            Self::F16(v) => (
                bytemuck::cast_slice(&v[..split]),
                bytemuck::cast_slice(&v[split..]),
            ),
            Self::PackedU32(v) => (
                bytemuck::cast_slice(&v[..split]),
                bytemuck::cast_slice(&v[split..]),
            ),
        }
    }

    pub(super) fn as_packed_u32(&self) -> &[u32] {
        match self {
            Self::PackedU32(v) => v,
            _ => &[],
        }
    }
}

#[derive(Clone, Debug)]
pub struct Lbm3dConfig {
    pub nx: u32,
    pub ny: u32,
    pub nz: u32,
    pub u_phys: f32,
    pub l_phys: f32,
    pub u_lb: f32,
    pub re_override: Option<f32>,
    pub char_length_lb: f32,
    pub frontal_area_lb: f64,
    pub planform_area_lb: f64,
    pub smagorinsky_cs: f32,
    pub z_periodic: bool,
    pub x_periodic: bool,
    pub y_periodic: bool,
    pub use_trt: bool,
    pub use_bouzidi: bool,
    pub use_quadratic_bouzidi: bool,
    pub collision: CollisionModel,
    pub turbulence: TurbulenceModel,
    pub ground_mode: GroundMode,
    pub top_wall_velocity: [f32; 3],
    pub body_force: [f32; 3],
    pub disable_sponges: bool,
    pub is_nested_patch: bool,
    pub precision: StoragePrecision,
    pub area_mode: AreaMode,
    pub simulation_mode: SimulationMode,
    pub internal_flow: InternalFlowConfig,
    pub fluid: FluidSpec,
    pub porous_zones: Vec<PorousZone>,
    pub duct_bc: DuctBoundaryConfig,
    pub passive_scalar: PassiveScalarConfig,
}

impl Default for Lbm3dConfig {
    fn default() -> Self {
        Self {
            nx: 256,
            ny: 128,
            nz: 128,
            u_phys: 15.0,
            l_phys: 0.25,
            u_lb: 0.06,
            re_override: None,
            char_length_lb: 32.0,
            frontal_area_lb: 800.0,
            planform_area_lb: 800.0,
            smagorinsky_cs: 0.16,
            z_periodic: false,
            x_periodic: false,
            y_periodic: false,
            use_trt: true,
            use_bouzidi: true,
            use_quadratic_bouzidi: true,
            collision: CollisionModel::Cumulant,
            turbulence: TurbulenceModel::Auto,
            ground_mode: GroundMode::FreeSlip,
            top_wall_velocity: [0.0; 3],
            body_force: [0.0; 3],
            disable_sponges: false,
            is_nested_patch: false,
            precision: StoragePrecision::F32,
            area_mode: AreaMode::Frontal,
            simulation_mode: SimulationMode::ExternalTunnel,
            internal_flow: InternalFlowConfig::default(),
            fluid: FluidSpec::default(),
            porous_zones: Vec::new(),
            duct_bc: DuctBoundaryConfig::default(),
            passive_scalar: PassiveScalarConfig::default(),
        }
    }
}

impl Lbm3dConfig {
    #[must_use]
    pub fn effective_reynolds(&self) -> f64 {
        let nu = self.fluid.kinematic_viscosity_m2_s();
        if let Some(re) = self.re_override {
            f64::from(re.max(1.0))
        } else if self.simulation_mode == SimulationMode::InternalFlow {
            let l_eff = if let Some(dx_m) = self.internal_flow.dx_phys_override {
                dx_m.max(1.0e-6) * f64::from(self.char_length_lb.max(2.0))
            } else {
                f64::from(self.l_phys.max(1.0e-4))
            };
            (f64::from(self.u_phys.max(0.05)) * l_eff / nu).max(1.0)
        } else {
            (f64::from(self.u_phys) * f64::from(self.l_phys) / nu).max(1.0)
        }
    }

    #[must_use]
    pub fn effective_turbulence(&self) -> TurbulenceModel {
        match self.turbulence {
            TurbulenceModel::Auto => {
                if self.smagorinsky_cs <= 0.0 {
                    TurbulenceModel::None
                } else {
                    let re = self.effective_reynolds();
                    if re < 500.0 {
                        TurbulenceModel::None
                    } else if re >= 300_000.0 {
                        TurbulenceModel::WaleWallModeled
                    } else {
                        TurbulenceModel::Wale
                    }
                }
            }
            explicit => explicit,
        }
    }

    #[must_use]
    pub fn tau_0(&self) -> f32 {
        let (_, tau) = physical_to_lattice_viscosity(
            f64::from(self.u_lb.clamp(0.002, 0.12)),
            f64::from(self.char_length_lb.max(2.0)),
            self.effective_reynolds(),
        );
        tau.clamp(0.500001, 5.0) as f32
    }

    #[must_use]
    pub fn active_area_lb(&self) -> f64 {
        match self.area_mode {
            AreaMode::Frontal => self.frontal_area_lb.max(1.0),
            AreaMode::Planform => self.planform_area_lb.max(1.0),
        }
    }

    /// Physical grid spacing `dx [m]`, time step `dt [s]`, and force scale factor `F_phys / F_lb [N]`.
    #[must_use]
    pub fn physical_scales(&self) -> (f64, f64, f64) {
        let dx = if self.simulation_mode == SimulationMode::InternalFlow {
            self.internal_flow
                .dx_phys_override
                .unwrap_or_else(|| {
                    f64::from(self.l_phys.max(1e-4)) / f64::from(self.char_length_lb.max(1.0))
                })
                .max(1e-6)
        } else {
            f64::from(self.l_phys.max(1e-4)) / f64::from(self.char_length_lb.max(1.0))
        };
        let dt = dx * (f64::from(self.u_lb) / f64::from(self.u_phys.max(0.05)));
        let force_scale_n = self.fluid.density_kg_m3 * dx.powi(4) / (dt * dt);
        (dx, dt, force_scale_n)
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub(super) struct FanPortGpu {
    pub(super) center_ra: [f32; 4],
    pub(super) rb_hub_u_swirl: [f32; 4],
    pub(super) u_ramp: [f32; 4],
    pub(super) port_cfg: [u32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub(super) struct FanPortsUniform {
    pub(super) num_ports: u32,
    pub(super) ambient_face_mask: u32,
    pub(super) ramp_start: u32,
    pub(super) ramp_len: u32,
    pub(super) ports: [FanPortGpu; MAX_FAN_PORTS],
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub(super) struct AaUniforms {
    pub(super) nx: u32,
    pub(super) ny: u32,
    pub(super) nz: u32,
    pub(super) n_cells: u32,
    pub(super) step: u32,
    pub(super) ramp_start_step: u32,
    pub(super) ramp_steps: u32,
    pub(super) flags: u32,
    pub(super) num_active_tiles: u32,
    pub(super) num_boundary_links: u32,
    pub(super) num_boundary_wgs: u32,
    pub(super) body_filter_id: u32,
    pub(super) u_lb: f32,
    pub(super) u_prev_lb: f32,
    pub(super) tau_0: f32,
    pub(super) smagorinsky_cs: f32,
    pub(super) force_x: f32,
    pub(super) force_y: f32,
    pub(super) force_z: f32,
    pub(super) _pad_f0: f32,
    pub(super) bottom_ux: f32,
    pub(super) bottom_uy: f32,
    pub(super) bottom_uz: f32,
    pub(super) _pad_f1: f32,
    pub(super) top_ux: f32,
    pub(super) top_uy: f32,
    pub(super) top_uz: f32,
    pub(super) _pad_f2: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub(super) struct BoundaryLinkRaw {
    pub(super) fluid_idx: u32,
    pub(super) solid_idx: u32,
    pub(super) ff_idx: u32,
    pub(super) fff_idx: u32,
    pub(super) q: u32,
    pub(super) opp_q: u32,
    pub(super) qw: f32,
    pub(super) body_id: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub(super) struct PartialReduceRaw {
    pub(super) fx: f32,
    pub(super) fy: f32,
    pub(super) fz: f32,
    pub(super) mass: f32,
    pub(super) fluid_count: u32,
    pub(super) bad_count: u32,
    pub(super) fan_rho_sum: f32,
    pub(super) fan_u_sum: f32,
    pub(super) fan_cell_count: u32,
    pub(super) amb_rho_sum: f32,
    pub(super) amb_cell_count: u32,
    pub(super) peak_u_lb: f32,
    pub(super) jet_u_sum: f32,
    pub(super) jet_cell_count: u32,
    pub(super) _pad0: u32,
    pub(super) fan_p_cell_count: u32,
    pub(super) mx: f32,
    pub(super) my: f32,
    pub(super) mz: f32,
    pub(super) _pad_m: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub(super) struct TotalReduceRaw {
    pub(super) fx: f32,
    pub(super) fy: f32,
    pub(super) fz: f32,
    pub(super) mass: f32,
    pub(super) fluid_count: u32,
    pub(super) bad_count: u32,
    pub(super) fan_rho_sum: f32,
    pub(super) fan_u_sum: f32,
    pub(super) fan_cell_count: u32,
    pub(super) amb_rho_sum: f32,
    pub(super) amb_cell_count: u32,
    pub(super) peak_u_lb: f32,
    pub(super) jet_u_sum: f32,
    pub(super) jet_cell_count: u32,
    pub(super) num_partials: u32,
    pub(super) fan_p_cell_count: u32,
    pub(super) mx: f32,
    pub(super) my: f32,
    pub(super) mz: f32,
    pub(super) _pad_m: f32,
}

#[derive(Clone, Copy, Debug, Default)]
pub struct Lbm3dStats {
    pub step: u64,
    pub mlups: f64,
    pub total_mass: f64,
    pub mass_drift_pct: f64,
    pub bad_cells: usize,
    pub vram_bytes: u64,
}

#[derive(Clone, Copy, Debug, Default)]
pub struct ForceSample {
    pub step: u64,
    pub time_s: f64,
    pub fx_lb: f64,
    pub fy_lb: f64,
    pub fz_lb: f64,
    /// Right-hand aerodynamic moments `(Mx, My, Mz)` in lattice units about domain center `(nx/2, ny/2, nz/2)`.
    pub mx_lb: f64,
    pub my_lb: f64,
    pub mz_lb: f64,
    pub drag_n: f64,
    pub lift_n: f64,
    pub side_n: f64,
    /// Physical right-hand aerodynamic moments `[N·m]` about domain center `(nx/2, ny/2, nz/2)`.
    pub moment_x_nm: f64,
    pub moment_y_nm: f64,
    pub moment_z_nm: f64,
    pub cd: f64,
    pub cl: f64,
    pub cs_side: f64,
    /// Dimensionless moment coefficients `M / (q_dyn * L_char)`.
    pub cm_x: f64,
    pub cm_y: f64,
    pub cm_z: f64,
    /// Aerodynamic center of pressure X coordinate in lattice units (`None` when `|Fy| < 1e-9`).
    pub x_cp_lb: Option<f64>,
    pub l_over_d: f64,
    pub reynolds: f64,
    pub mach: f64,
    pub mass_drift_pct: f64,
    pub bad_cells: u32,
}

/// Per-body 6-DoF aerodynamic forces, right-hand moments around a chosen pivot, and center of pressure.
#[derive(Clone, Copy, Debug, Default)]
pub struct BodyForce6Dof {
    pub body_id: u16,
    pub pivot_lb: [f64; 3],
    pub force_lb: [f64; 3],
    pub moment_lb: [f64; 3],
    pub force_n: [f64; 3],
    pub moment_nm: [f64; 3],
    pub cd: f64,
    pub cl: f64,
    pub cs: f64,
    pub cm_x: f64,
    pub cm_y: f64,
    pub cm_z: f64,
    /// X center of pressure in lattice coordinates (`pivot_x + Mz(pivot) / Fy`), `None` if `|Fy| < 1e-9`.
    pub x_cp_lb: Option<f64>,
}

impl ForceSample {
    /// Shifts the right-hand 3D moment vector `(Mx, My, Mz)` from domain center `center_lb`
    /// to an arbitrary pivot `pivot_lb` via exact parallel-axis theorem:
    /// `M(pivot) = M(center) + (center - pivot) x F`.
    #[must_use]
    pub fn moment_lb_about(&self, center_lb: [f64; 3], pivot_lb: [f64; 3]) -> [f64; 3] {
        let rx = center_lb[0] - pivot_lb[0];
        let ry = center_lb[1] - pivot_lb[1];
        let rz = center_lb[2] - pivot_lb[2];
        [
            self.mx_lb + (ry * self.fz_lb - rz * self.fy_lb),
            self.my_lb + (rz * self.fx_lb - rx * self.fz_lb),
            self.mz_lb + (rx * self.fy_lb - ry * self.fx_lb),
        ]
    }

    /// Computes aerodynamic center-of-pressure `x_cp` in lattice coordinates using a reference
    /// vertical plane `y_ref_lb` (canceling drag-induced pitching offset `(y_body - y_center) * Fx`).
    /// Returns `None` when `|Fy| <= 1e-9`.
    #[must_use]
    pub fn center_of_pressure_x_lb(&self, center_lb: [f64; 3], y_ref_lb: f64) -> Option<f64> {
        if self.fy_lb.abs() <= 1.0e-9 {
            return None;
        }
        let m_ref = self.moment_lb_about(center_lb, [center_lb[0], y_ref_lb, center_lb[2]]);
        Some(center_lb[0] + m_ref[2] / self.fy_lb)
    }
}

pub(super) type PendingForceRx = (
    u64,
    usize,
    mpsc::Receiver<Result<(), wgpu::BufferAsyncError>>,
);

#[inline]
pub fn dispatch_2d_for_wgs(num_wgs: u32) -> (u32, u32) {
    if num_wgs == 0 {
        (0, 0)
    } else {
        let gx = 4096_u32.min(num_wgs);
        let gy = num_wgs.div_ceil(gx);
        (gx, gy)
    }
}

/// Converts an `f32` to IEEE-754 `f16` bits (round-to-nearest-even).
#[must_use]
pub fn f32_to_f16_bits(val: f32) -> u16 {
    let bits = val.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xff) as i32;
    let mant = bits & 0x007f_ffff;

    if exp == 255 {
        return sign | 0x7c00 | u16::from(mant != 0);
    }
    let unbiased = exp - 127;
    if unbiased < -24 {
        return sign;
    }
    if unbiased < -14 {
        let shift = (-14 - unbiased) + 13;
        let m = (mant | 0x0080_0000) >> shift;
        return sign | (m as u16);
    }
    if unbiased > 15 {
        return sign | 0x7c00;
    }
    let h_exp = ((unbiased + 15) as u16) << 10;
    let h_mant = (mant >> 13) as u16;
    let round_bit = (mant >> 12) & 1;
    let sticky = mant & 0x0fff;
    let mut res = sign | h_exp | h_mant;
    if round_bit != 0 && (sticky != 0 || (h_mant & 1) != 0) {
        res = res.wrapping_add(1);
    }
    res
}

#[must_use]
pub fn pack_2xf16(lo: f32, hi: f32) -> u32 {
    let a = u32::from(f32_to_f16_bits(lo));
    let b = u32::from(f32_to_f16_bits(hi));
    a | (b << 16)
}
