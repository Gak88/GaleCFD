//! 3D D3Q19 Lattice Boltzmann GPU solver:
//! In-place AA-pattern streaming, 19-moment Cumulant collision, WALE & Spalding wall-modeled LES,
//! 2nd-order Quadratic Bouzidi curved BCs, active X-tile skipping, and MEM force reduction.

use crate::fans::{
    cfm_to_lpm, cfm_to_m3h, cfm_to_m3s, find_fan_preset, m3s_to_cfm, pa_to_mmh2o, FanShape, FanSpec,
};
use crate::fluid::FluidSpec;
use crate::gpu::{GpuContext, GpuError};
use crate::lattice::{d3q19_feq, physical_to_lattice_viscosity, D3Q19_E, D3Q19_OPP, D3Q19_W};
use crate::lbm3d_packed::PackedF16Backend;
use crate::porous::{
    DuctBoundaryConfig, DuctInletMode, DuctOutletMode, MultiZoneUniform, PorousShape, PorousZone,
    PorousZoneGpu, MAX_POROUS_ZONES,
};
use crate::scalar::{PassiveScalarConfig, PassiveScalarState};
use bytemuck::{Pod, Zeroable};
use std::sync::mpsc;
use web_time::Instant;
use wgpu::util::DeviceExt;

const SHADER_AA_F32: &str = include_str!("../../../shaders/lbm_d3q19_aa.wgsl");
const SHADER_BOUNDARY_AA_F32: &str = include_str!("../../../shaders/boundary_aa.wgsl");
const SHADER_AA_F16: &str = include_str!("../../../shaders/lbm_d3q19_aa_f16.wgsl");
const SHADER_BOUNDARY_AA_F16: &str = include_str!("../../../shaders/boundary_aa_f16.wgsl");
const SHADER_FORCE_REDUCE: &str = include_str!("../../../shaders/force_reduce.wgsl");

enum InitPopBuf {
    F32(Vec<f32>),
    F16(Vec<u16>),
    PackedU32(Vec<u32>),
}

impl InitPopBuf {
    fn as_split_bytes(&self, n: usize) -> (&[u8], &[u8]) {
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

    fn as_packed_u32(&self) -> &[u32] {
        match self {
            Self::PackedU32(v) => v,
            _ => &[],
        }
    }
}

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

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CollisionModel {
    Cumulant,
    Trt,
}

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

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GroundMode {
    FreeSlip,
    StationaryWall,
    MovingBelt,
}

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

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AreaMode {
    Frontal,
    Planform,
}

pub const MAX_FAN_PORTS: usize = 8;

/// Top-level 3D simulation boundary architecture.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum SimulationMode {
    #[default]
    ExternalTunnel,
    InternalFlow,
}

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
struct FanPortGpu {
    center_ra: [f32; 4],
    rb_hub_u_swirl: [f32; 4],
    u_ramp: [f32; 4],
    port_cfg: [u32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
struct FanPortsUniform {
    num_ports: u32,
    ambient_face_mask: u32,
    ramp_start: u32,
    ramp_len: u32,
    ports: [FanPortGpu; MAX_FAN_PORTS],
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
struct AaUniforms {
    nx: u32,
    ny: u32,
    nz: u32,
    n_cells: u32,
    step: u32,
    ramp_start_step: u32,
    ramp_steps: u32,
    flags: u32,
    num_active_tiles: u32,
    num_boundary_links: u32,
    num_boundary_wgs: u32,
    _pad_u0: u32,
    u_lb: f32,
    u_prev_lb: f32,
    tau_0: f32,
    smagorinsky_cs: f32,
    force_x: f32,
    force_y: f32,
    force_z: f32,
    _pad_f0: f32,
    bottom_ux: f32,
    bottom_uy: f32,
    bottom_uz: f32,
    _pad_f1: f32,
    top_ux: f32,
    top_uy: f32,
    top_uz: f32,
    _pad_f2: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
struct BoundaryLinkRaw {
    fluid_idx: u32,
    solid_idx: u32,
    ff_idx: u32,
    fff_idx: u32,
    q: u32,
    opp_q: u32,
    qw: f32,
    _pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
struct PartialReduceRaw {
    fx: f32,
    fy: f32,
    fz: f32,
    mass: f32,
    fluid_count: u32,
    bad_count: u32,
    fan_rho_sum: f32,
    fan_u_sum: f32,
    fan_cell_count: u32,
    amb_rho_sum: f32,
    amb_cell_count: u32,
    peak_u_lb: f32,
    jet_u_sum: f32,
    jet_cell_count: u32,
    _pad0: u32,
    fan_p_cell_count: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
struct TotalReduceRaw {
    fx: f32,
    fy: f32,
    fz: f32,
    mass: f32,
    fluid_count: u32,
    bad_count: u32,
    fan_rho_sum: f32,
    fan_u_sum: f32,
    fan_cell_count: u32,
    amb_rho_sum: f32,
    amb_cell_count: u32,
    peak_u_lb: f32,
    jet_u_sum: f32,
    jet_cell_count: u32,
    num_partials: u32,
    fan_p_cell_count: u32,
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
    pub drag_n: f64,
    pub lift_n: f64,
    pub side_n: f64,
    pub cd: f64,
    pub cl: f64,
    pub cs_side: f64,
    pub l_over_d: f64,
    pub reynolds: f64,
    pub mach: f64,
    pub mass_drift_pct: f64,
    pub bad_cells: u32,
}

type PendingForceRx = (
    u64,
    usize,
    mpsc::Receiver<Result<(), wgpu::BufferAsyncError>>,
);

struct AaGpuState {
    is_f16: bool,
    f_buf_a: wgpu::Buffer,
    f_buf_b: wgpu::Buffer,
    active_tiles_buffer: wgpu::Buffer,
    active_tiles_cap: usize,
    num_active_tiles: u32,
    links_buffer: wgpu::Buffer,
    links_cap: usize,
    num_boundary_links: u32,
    num_boundary_wgs: u32,
    bouzidi_vals_buffer: wgpu::Buffer,
    vel_buffers: Option<[wgpu::Buffer; 2]>,
    dummy_vel_buffers: [wgpu::Buffer; 2],
    uniform_buffer: wgpu::Buffer,
    fan_ports_buffer: wgpu::Buffer,
    zones_buffer: wgpu::Buffer,
    even_pipeline: wgpu::ComputePipeline,
    odd_pipeline: wgpu::ComputePipeline,
    macro_stats_pipeline: wgpu::ComputePipeline,
    boundary_pre_pipeline: wgpu::ComputePipeline,
    boundary_apply_pipeline: wgpu::ComputePipeline,
    step_bgl: wgpu::BindGroupLayout,
    boundary_bgl: wgpu::BindGroupLayout,
    step_bgs: [wgpu::BindGroup; 2],
    boundary_bgs: [wgpu::BindGroup; 2],
}

enum SolverBackend {
    Aa(Box<AaGpuState>),
    PackedF16(Box<PackedF16Backend>),
}

pub struct Lbm3dSolver {
    gpu: GpuContext,
    config: Lbm3dConfig,
    step_count: u64,
    ramp_start_step: u64,
    ramp_steps: u32,
    u_prev_lb: f32,
    initial_mass: f64,
    num_partials: u32,
    partial_cap: u32,
    vram_bytes: u64,
    last_mlups: f64,
    port_cell_counts: Vec<u32>,
    port_prev_u_lb: Vec<f32>,
    port_prev_rho_op: Vec<f32>,
    fan_ramp_start: u64,
    fan_ramp_len: u32,
    fan_next_pq_step: u64,
    last_internal_telemetry: Option<InternalFlowTelemetry>,
    inlet_open_cells: u32,
    zones_uniform: MultiZoneUniform,
    warned_rho_clamp: bool,
    warned_liquid_compressibility: bool,

    sdf_buffer: wgpu::Buffer,
    macro_buffer: wgpu::Buffer,
    dummy_scalar_buffer: wgpu::Buffer,
    passive_scalar: Option<PassiveScalarState>,
    partial_reduce_buffer: wgpu::Buffer,
    total_reduce_buffer: wgpu::Buffer,
    force_staging: [wgpu::Buffer; 2],
    staging_slot: usize,
    staging_mapped: [bool; 2],

    reduce_pipeline: wgpu::ComputePipeline,
    reduce_bgl: wgpu::BindGroupLayout,
    reduce_bind_group: wgpu::BindGroup,
    backend: SolverBackend,

    pending_force_rx: Option<PendingForceRx>,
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

        let sdf_buffer = gpu
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("d3q19-sdf"),
                contents: bytemuck::cast_slice(sdf),
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            });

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

        let macro_buffer = gpu
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("d3q19-macro"),
                contents: bytemuck::cast_slice(&macro_init),
                usage: wgpu::BufferUsages::STORAGE
                    | wgpu::BufferUsages::COPY_SRC
                    | wgpu::BufferUsages::COPY_DST,
            });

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

    fn build_active_tiles(config: &Lbm3dConfig, sdf: &[f32]) -> Vec<u32> {
        let (nx, ny, nz) = (config.nx, config.ny, config.nz);
        let nx_tiles = nx.div_ceil(64);
        let mut tiles = Vec::with_capacity((nx_tiles * ny * nz) as usize);

        let port_boxes: Vec<[f32; 6]> = if config.simulation_mode == SimulationMode::InternalFlow {
            config
                .internal_flow
                .ports
                .iter()
                .take(MAX_FAN_PORTS)
                .map(|port| {
                    let (c, ra, rb, _, shape_kind, plane, has_suc) =
                        Self::compute_port_geometry(config, port);
                    let r_pad = ra.max(rb) + 1.5;
                    let pad_n = if has_suc { 1.5 } else { 0.5 };
                    match port.axis.pair_index() {
                        0 => [
                            plane as f32 - pad_n,
                            plane as f32 + pad_n,
                            c[1] - r_pad,
                            c[1] + r_pad,
                            c[2] - r_pad,
                            c[2] + r_pad,
                        ],
                        1 => [
                            c[0] - r_pad,
                            c[0] + r_pad,
                            plane as f32 - pad_n,
                            plane as f32 + pad_n,
                            c[2] - r_pad,
                            c[2] + r_pad,
                        ],
                        _ => {
                            let _ = shape_kind;
                            [
                                c[0] - r_pad,
                                c[0] + r_pad,
                                c[1] - r_pad,
                                c[1] + r_pad,
                                plane as f32 - pad_n,
                                plane as f32 + pad_n,
                            ]
                        }
                    }
                })
                .collect()
        } else {
            Vec::new()
        };

        for z in 0..nz {
            let z_int = z >= 1 && z + 1 < nz;
            for y in 0..ny {
                let y_int = y >= 1 && y + 1 < ny;
                for tx in 0..nx_tiles {
                    let x0 = tx * 64;
                    let x1 = (x0 + 64).min(nx);
                    let x_int = x0 >= 1 && x0 + 64 < nx;
                    let row_base = (nx * (y + ny * z)) as usize;

                    let mut any_fluid = false;
                    let mut all_far_fluid = x_int && y_int && z_int;
                    for &d in &sdf[row_base + x0 as usize..row_base + x1 as usize] {
                        if d >= 0.0 {
                            any_fluid = true;
                        }
                        if d < 2.2 {
                            all_far_fluid = false;
                        }
                    }
                    if !any_fluid {
                        continue;
                    }
                    if all_far_fluid && !port_boxes.is_empty() {
                        let xf0 = x0 as f32;
                        let xf1 = (x1.saturating_sub(1)) as f32;
                        let yf = y as f32;
                        let zf = z as f32;
                        for b in &port_boxes {
                            if xf1 >= b[0]
                                && xf0 <= b[1]
                                && yf >= b[2]
                                && yf <= b[3]
                                && zf >= b[4]
                                && zf <= b[5]
                            {
                                all_far_fluid = false;
                                break;
                            }
                        }
                    }
                    let flag = u32::from(!all_far_fluid);
                    let packed =
                        (tx & 0xff) | ((y & 0x7ff) << 8) | ((z & 0x7ff) << 19) | (flag << 30);
                    tiles.push(packed);
                }
            }
        }
        tiles
    }

    fn build_boundary_links(config: &Lbm3dConfig, sdf: &[f32]) -> Vec<BoundaryLinkRaw> {
        let (nx, ny, nz) = (config.nx, config.ny, config.nz);
        let nx_i = nx as i32;
        let ny_i = ny as i32;
        let nz_i = nz as i32;
        let idx3 = |x: i32, y: i32, z: i32| -> usize {
            (x as u32 + nx * (y as u32 + ny * z as u32)) as usize
        };
        let wrap = |c: i32, dim: i32, periodic: bool| -> Option<i32> {
            if periodic {
                Some(c.rem_euclid(dim))
            } else if c >= 0 && c < dim {
                Some(c)
            } else {
                None
            }
        };

        let mut links = Vec::new();
        for z in 0..nz_i {
            for y in 0..ny_i {
                for x in 0..nx_i {
                    let idx = idx3(x, y, z);
                    let d_here = sdf[idx];
                    if d_here < 0.0 {
                        continue;
                    }
                    for q in 1..19 {
                        let [ex, ey, ez] = D3Q19_E[q];
                        let Some(sx) = wrap(x - ex, nx_i, config.x_periodic) else {
                            continue;
                        };
                        let Some(sy) = wrap(y - ey, ny_i, config.y_periodic) else {
                            continue;
                        };
                        let Some(sz) = wrap(z - ez, nz_i, config.z_periodic) else {
                            continue;
                        };
                        let s_idx = idx3(sx, sy, sz);
                        let d_nb = sdf[s_idx];
                        if d_nb < 0.0 {
                            let qw = (d_here / (d_here - d_nb).max(1.0e-5)).clamp(0.02, 1.0);
                            let ff_idx = match (
                                wrap(x + ex, nx_i, config.x_periodic),
                                wrap(y + ey, ny_i, config.y_periodic),
                                wrap(z + ez, nz_i, config.z_periodic),
                            ) {
                                (Some(fx), Some(fy), Some(fz)) => {
                                    let id = idx3(fx, fy, fz);
                                    if sdf[id] >= 0.0 {
                                        id as u32
                                    } else {
                                        u32::MAX
                                    }
                                }
                                _ => u32::MAX,
                            };
                            let fff_idx = if ff_idx != u32::MAX {
                                match (
                                    wrap(x + 2 * ex, nx_i, config.x_periodic),
                                    wrap(y + 2 * ey, ny_i, config.y_periodic),
                                    wrap(z + 2 * ez, nz_i, config.z_periodic),
                                ) {
                                    (Some(fx), Some(fy), Some(fz)) => {
                                        let id = idx3(fx, fy, fz);
                                        if sdf[id] >= 0.0 {
                                            id as u32
                                        } else {
                                            u32::MAX
                                        }
                                    }
                                    _ => u32::MAX,
                                }
                            } else {
                                u32::MAX
                            };

                            links.push(BoundaryLinkRaw {
                                fluid_idx: idx as u32,
                                solid_idx: s_idx as u32,
                                ff_idx,
                                fff_idx,
                                q: q as u32,
                                opp_q: D3Q19_OPP[q] as u32,
                                qw,
                                _pad: 0,
                            });
                        }
                    }
                }
            }
        }
        links
    }

    fn build_aa_uniform(
        &self,
        step_val: u64,
        parity: u32,
        write_macro: bool,
        collect_forces: bool,
    ) -> AaUniforms {
        let aa = match &self.backend {
            SolverBackend::Aa(s) => s,
            SolverBackend::PackedF16(_) => {
                return AaUniforms::zeroed();
            }
        };
        let n = (self.config.nx * self.config.ny * self.config.nz).max(1);
        let turb_bits: u32 = match self.config.effective_turbulence() {
            TurbulenceModel::None => 0,
            TurbulenceModel::Smagorinsky => 1,
            TurbulenceModel::Wale => 2,
            TurbulenceModel::WaleWallModeled => 3,
            TurbulenceModel::Auto => 0,
        };
        let bottom_no_slip = !matches!(self.config.ground_mode, GroundMode::FreeSlip);
        let top_no_slip = self.config.top_wall_velocity.iter().any(|&v| v.abs() > 0.0);
        let bottom_u = match self.config.ground_mode {
            GroundMode::MovingBelt => [self.config.u_lb, 0.0, 0.0],
            _ => [0.0, 0.0, 0.0],
        };
        let top_u = self.config.top_wall_velocity;

        let mut flags = 0_u32;
        if self.config.z_periodic {
            flags |= 1 << 0;
        }
        if self.config.x_periodic {
            flags |= 1 << 1;
        }
        if self.config.y_periodic {
            flags |= 1 << 2;
        }
        if self.config.use_bouzidi {
            flags |= 1 << 3;
        }
        if self.config.use_quadratic_bouzidi {
            flags |= 1 << 4;
        }
        if matches!(self.config.collision, CollisionModel::Cumulant) {
            flags |= 1 << 5;
        }
        if write_macro {
            flags |= 1 << 6;
        }
        if collect_forces {
            flags |= 1 << 7;
        }
        if bottom_no_slip {
            flags |= 1 << 8;
        }
        if top_no_slip {
            flags |= 1 << 9;
        }
        if self.config.is_nested_patch {
            flags |= 1 << 10;
        }
        if self.config.disable_sponges {
            flags |= 1 << 11;
        }
        flags |= (turb_bits & 3) << 12;
        if aa.vel_buffers.is_some() {
            flags |= 1 << 14;
        }
        flags |= (parity & 1) << 15;
        if self.config.simulation_mode == SimulationMode::InternalFlow {
            flags |= 1 << 16;
        }
        if self.zones_uniform.num_porous > 0 {
            flags |= 1 << 17;
        }

        AaUniforms {
            nx: self.config.nx,
            ny: self.config.ny,
            nz: self.config.nz,
            n_cells: n,
            step: step_val.min(u32::MAX as u64) as u32,
            ramp_start_step: self.ramp_start_step.min(u32::MAX as u64) as u32,
            ramp_steps: self.ramp_steps,
            flags,
            num_active_tiles: aa.num_active_tiles,
            num_boundary_links: aa.num_boundary_links,
            num_boundary_wgs: aa.num_boundary_wgs,
            _pad_u0: 0,
            u_lb: self.config.u_lb,
            u_prev_lb: self.u_prev_lb,
            tau_0: self.config.tau_0(),
            smagorinsky_cs: self.config.smagorinsky_cs,
            force_x: self.config.body_force[0],
            force_y: self.config.body_force[1],
            force_z: self.config.body_force[2],
            _pad_f0: 0.0,
            bottom_ux: bottom_u[0],
            bottom_uy: bottom_u[1],
            bottom_uz: bottom_u[2],
            _pad_f1: 0.0,
            top_ux: top_u[0],
            top_uy: top_u[1],
            top_uz: top_u[2],
            _pad_f2: 0.0,
        }
    }

    fn write_aa_uniform_slots(&self, steps: u32, collect_forces: bool) {
        let SolverBackend::Aa(aa) = &self.backend else {
            return;
        };
        const MAX_SLOTS: usize = 64;
        const DIRECT_SLOTS: u32 = 60;
        let u_sz = std::mem::size_of::<AaUniforms>();
        let per_step_count = steps.min(DIRECT_SLOTS);
        let used_slots = if steps > DIRECT_SLOTS {
            MAX_SLOTS
        } else {
            per_step_count as usize
        };
        let always_macro = self.config.passive_scalar.enabled;
        let mut buf = vec![0_u8; used_slots * 256];
        for i in 0..per_step_count {
            let step_val = self.step_count + u64::from(i);
            let parity = (step_val & 1) as u32;
            let is_last = i + 1 == steps;
            let u = self.build_aa_uniform(
                step_val,
                parity,
                is_last || always_macro,
                collect_forces && is_last,
            );
            let off = (i as usize) * 256;
            buf[off..off + u_sz].copy_from_slice(bytemuck::bytes_of(&u));
        }
        if steps > DIRECT_SLOTS {
            let tail_step = self.step_count + u64::from(steps.saturating_sub(2));
            let last_step = self.step_count + u64::from(steps - 1);
            let extra = [
                self.build_aa_uniform(tail_step, 0, always_macro, false),
                self.build_aa_uniform(tail_step, 1, always_macro, false),
                self.build_aa_uniform(last_step, 0, true, collect_forces),
                self.build_aa_uniform(last_step, 1, true, collect_forces),
            ];
            for (k, u) in extra.iter().enumerate() {
                let off = (DIRECT_SLOTS as usize + k) * 256;
                buf[off..off + u_sz].copy_from_slice(bytemuck::bytes_of(u));
            }
        }
        self.gpu.queue.write_buffer(&aa.uniform_buffer, 0, &buf);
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
        &self.macro_buffer
    }

    #[must_use]
    pub fn sdf_buffer(&self) -> &wgpu::Buffer {
        &self.sdf_buffer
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

    /// Collect per-port AABBs strictly for active `Intake` fans so multi-fan setups never merge
    /// spatially separated intake and exhaust fans into one giant box across the enclosure.
    fn passive_scalar_source_boxes(config: &Lbm3dConfig) -> Vec<([f32; 3], [f32; 3])> {
        let fx = config.nx.saturating_sub(1) as f32;
        let fy = config.ny.saturating_sub(1) as f32;
        let fz = config.nz.saturating_sub(1) as f32;
        let mut boxes = Vec::new();
        let mut any_enabled_port = false;
        for port in config
            .internal_flow
            .ports
            .iter()
            .filter(|p| p.enabled)
            .take(MAX_FAN_PORTS)
        {
            any_enabled_port = true;
            if port.role != FanPortRole::Intake {
                continue;
            }
            let (c, ra, rb, _, shape_kind, _, _) = Self::compute_port_geometry(config, port);
            let pair = port.axis.pair_index();
            let rad_b = if shape_kind == 0 { ra } else { rb };
            let (hx, hy, hz) = match pair {
                0 => (1.5, ra.max(2.0), rad_b.max(2.0)),
                1 => (ra.max(2.0), 1.5, rad_b.max(2.0)),
                _ => (ra.max(2.0), rad_b.max(2.0), 1.5),
            };
            boxes.push((
                [
                    (c[0] - hx).clamp(0.0, fx),
                    (c[1] - hy).clamp(0.0, fy),
                    (c[2] - hz).clamp(0.0, fz),
                ],
                [
                    (c[0] + hx).clamp(0.0, fx),
                    (c[1] + hy).clamp(0.0, fy),
                    (c[2] + hz).clamp(0.0, fz),
                ],
            ));
        }
        if !any_enabled_port {
            boxes.push((
                [1.0, 0.25 * fy, 0.25 * fz],
                [4.0_f32.min(fx), 0.75 * fy, 0.75 * fz],
            ));
        }
        boxes
    }

    fn count_inlet_open_cells(config: &Lbm3dConfig, sdf: &[f32]) -> u32 {
        let (nx, ny, nz) = (config.nx, config.ny, config.nz);
        let patch = config.duct_bc.inlet_patch_bounds_lb;
        let mut cnt = 0_u32;
        for z in 0..nz {
            for y in 0..ny {
                if let Some((bmin, bmax)) = patch {
                    let fy = y as f32;
                    let fz = z as f32;
                    if fy < bmin[1] || fy > bmax[1] || fz < bmin[2] || fz > bmax[2] {
                        continue;
                    }
                }
                let idx = (nx * (y + ny * z)) as usize;
                if sdf.get(idx).copied().unwrap_or(-1.0) >= 0.0 {
                    cnt += 1;
                }
            }
        }
        cnt
    }

    fn build_multi_zone_uniform_from_parts(
        config: &Lbm3dConfig,
        inlet_open_cells: u32,
    ) -> MultiZoneUniform {
        let dx_m = config.physical_scales().0.max(1.0e-6);
        let c_u = f64::from(config.u_phys.max(0.05)) / f64::from(config.u_lb.max(1.0e-5));
        let dt_s = dx_m / c_u;
        let rho_phys = config.fluid.density_kg_m3.max(1.0e-12);
        let c_p = rho_phys * c_u * c_u;
        let d_scale = config.fluid.kinematic_viscosity_m2_s() * dt_s;
        let f_scale = 0.5 * dx_m;

        let mut zones = [PorousZoneGpu::zeroed(); MAX_POROUS_ZONES];
        let mut num_porous = 0_u32;
        let fx = config.nx.saturating_sub(1) as f32;
        let fy = config.ny.saturating_sub(1) as f32;
        let fz = config.nz.saturating_sub(1) as f32;
        for zone in config
            .porous_zones
            .iter()
            .filter(|z| z.enabled)
            .take(MAX_POROUS_ZONES)
        {
            let c = zone.center_lb_override.unwrap_or([
                zone.center_norm[0].clamp(0.0, 1.0) * fx,
                zone.center_norm[1].clamp(0.0, 1.0) * fy,
                zone.center_norm[2].clamp(0.0, 1.0) * fz,
            ]);
            let he = zone.half_extents_lb_override.unwrap_or([
                zone.half_extents_norm[0].clamp(0.001, 0.5) * config.nx as f32,
                zone.half_extents_norm[1].clamp(0.001, 0.5) * config.ny as f32,
                zone.half_extents_norm[2].clamp(0.001, 0.5) * config.nz as f32,
            ]);
            let [e1, e2, e3] = zone.local_basis();
            let shape_f = match zone.shape {
                PorousShape::Box => 0.0_f32,
                PorousShape::Cylinder => 1.0_f32,
            };
            zones[num_porous as usize] = PorousZoneGpu {
                center_shape: [c[0], c[1], c[2], shape_f],
                half_extents: [he[0], he[1], he[2], 1.0],
                e1: [e1[0], e1[1], e1[2], 0.0],
                e2: [e2[0], e2[1], e2[2], 0.0],
                e3: [e3[0], e3[1], e3[2], 0.0],
                d_lb: [
                    (d_scale * zone.viscous_d[0].max(0.0)) as f32,
                    (d_scale * zone.viscous_d[1].max(0.0)) as f32,
                    (d_scale * zone.viscous_d[2].max(0.0)) as f32,
                    0.0,
                ],
                f_lb: [
                    (f_scale * zone.inertial_f[0].max(0.0)) as f32,
                    (f_scale * zone.inertial_f[1].max(0.0)) as f32,
                    (f_scale * zone.inertial_f[2].max(0.0)) as f32,
                    0.0,
                ],
            };
            num_porous += 1;
        }

        let (duct_inlet_mode, inlet_rho_lb, inlet_u_lb) = match config.duct_bc.inlet {
            DuctInletMode::DefaultVelocity => (0_u32, 1.0_f32, 0.0_f32),
            DuctInletMode::MassFlow { mass_flow_kg_s } => {
                let area_m2 = config
                    .duct_bc
                    .inlet_area_m2_override
                    .unwrap_or_else(|| f64::from(inlet_open_cells.max(1)) * dx_m * dx_m)
                    .max(1.0e-12);
                let u_phys = mass_flow_kg_s / (rho_phys * area_m2);
                let u_lb = (u_phys / c_u).clamp(-0.22, 0.22) as f32;
                (1_u32, 1.0_f32, u_lb)
            }
            DuctInletMode::Pressure { gauge_pressure_pa } => {
                let rho_lb = (1.0 + 3.0 * gauge_pressure_pa / c_p).clamp(0.65, 1.35) as f32;
                (2_u32, rho_lb, 0.0_f32)
            }
        };
        let (duct_outlet_mode, outlet_rho_lb) = match config.duct_bc.outlet {
            DuctOutletMode::DefaultAmbient => (0_u32, 1.0_f32),
            DuctOutletMode::Pressure { gauge_pressure_pa } => {
                let rho_lb = (1.0 + 3.0 * gauge_pressure_pa / c_p).clamp(0.65, 1.35) as f32;
                (1_u32, rho_lb)
            }
        };
        let (inlet_box_min, inlet_box_max) = config
            .duct_bc
            .inlet_patch_bounds_lb
            .map_or(([0.0; 4], [0.0; 4]), |(mn, mx)| {
                ([mn[0], mn[1], mn[2], 1.0], [mx[0], mx[1], mx[2], 1.0])
            });
        let (outlet_box_min, outlet_box_max) = config
            .duct_bc
            .outlet_patch_bounds_lb
            .map_or(([0.0; 4], [0.0; 4]), |(mn, mx)| {
                ([mn[0], mn[1], mn[2], 1.0], [mx[0], mx[1], mx[2], 1.0])
            });

        MultiZoneUniform {
            num_porous,
            duct_inlet_mode,
            duct_outlet_mode,
            _pad0: 0,
            inlet_rho_lb,
            outlet_rho_lb,
            inlet_u_lb,
            _pad1: 0.0,
            inlet_box_min,
            inlet_box_max,
            outlet_box_min,
            outlet_box_max,
            zones,
        }
    }

    fn upload_zones_uniform(&mut self) {
        self.zones_uniform =
            Self::build_multi_zone_uniform_from_parts(&self.config, self.inlet_open_cells);
        if self.config.fluid.is_liquid
            && !self.warned_liquid_compressibility
            && ((self.zones_uniform.inlet_rho_lb - 1.0).abs() > 0.05
                || (self.zones_uniform.outlet_rho_lb - 1.0).abs() > 0.05)
        {
            log::warn!(
                "Liquid fluid `{}` exceeds +/-5% weakly-compressible LBM density bound (inlet_rho_lb={:.4}, outlet_rho_lb={:.4}); cavitation/two-phase compressibility is not modeled.",
                self.config.fluid.name,
                self.zones_uniform.inlet_rho_lb,
                self.zones_uniform.outlet_rho_lb
            );
            self.warned_liquid_compressibility = true;
        }
        if let SolverBackend::Aa(aa) = &self.backend {
            self.gpu.queue.write_buffer(
                &aa.zones_buffer,
                0,
                bytemuck::bytes_of(&self.zones_uniform),
            );
        }
    }

    /// Returns true if the active solver backend includes the `zones_buffer` binding
    /// required by porous media zones and duct inlet/outlet boundary conditions.
    #[must_use]
    pub fn supports_zones_and_duct_bc(&self) -> bool {
        matches!(self.backend, SolverBackend::Aa(_))
    }

    pub fn set_porous_zones(&mut self, zones: Vec<PorousZone>) {
        if zones.iter().any(|z| z.enabled) && !self.supports_zones_and_duct_bc() {
            log::warn!(
                "set_porous_zones ignored by PackedF16 backend; rebuild solver to switch to AA backend"
            );
        }
        self.config.porous_zones = zones;
        self.upload_zones_uniform();
    }

    pub fn set_duct_bc(&mut self, bc: DuctBoundaryConfig, sdf: Option<&[f32]>) {
        if (bc.inlet != DuctInletMode::DefaultVelocity
            || bc.outlet != DuctOutletMode::DefaultAmbient)
            && !self.supports_zones_and_duct_bc()
        {
            log::warn!(
                "set_duct_bc ignored by PackedF16 backend; rebuild solver to switch to AA backend"
            );
        }
        self.config.duct_bc = bc;
        if let Some(s) = sdf {
            self.inlet_open_cells = Self::count_inlet_open_cells(&self.config, s);
        }
        self.upload_zones_uniform();
    }

    fn sync_transport_and_zones(&mut self) {
        self.upload_zones_uniform();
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

    pub fn set_fluid(&mut self, fluid: FluidSpec) {
        self.config.fluid = fluid;
        self.sync_transport_and_zones();
    }

    /// Updates reference length scale `l_phys [m]` mid-run and refreshes dependent zone/scalar uniforms.
    pub fn set_l_phys(&mut self, l_phys: f32) {
        if !l_phys.is_finite() || l_phys <= 1.0e-4 {
            return;
        }
        self.config.l_phys = l_phys.clamp(1.0e-4, 500.0);
        self.sync_transport_and_zones();
    }

    pub(crate) fn aa_f_buffers(&self) -> Option<(&wgpu::Buffer, &wgpu::Buffer, bool)> {
        match &self.backend {
            SolverBackend::Aa(aa) => Some((&aa.f_buf_a, &aa.f_buf_b, aa.is_f16)),
            SolverBackend::PackedF16(_) => None,
        }
    }

    #[must_use]
    pub fn reference_velocity_lb(&self) -> f32 {
        if self.config.simulation_mode == SimulationMode::InternalFlow {
            let max_u = self
                .config
                .internal_flow
                .ports
                .iter()
                .filter(|p| p.enabled)
                .map(|p| p.u_fan_lb)
                .fold(0.0_f32, f32::max);
            if max_u > 1.0e-4 {
                return max_u;
            }
        }
        self.config.u_lb
    }

    #[must_use]
    pub fn last_internal_telemetry(&self) -> Option<InternalFlowTelemetry> {
        self.last_internal_telemetry
    }

    fn internal_dx_m_from_config(config: &Lbm3dConfig) -> f64 {
        config
            .internal_flow
            .dx_phys_override
            .unwrap_or_else(|| config.physical_scales().0)
            .max(1.0e-6)
    }

    fn compute_port_geometry(
        config: &Lbm3dConfig,
        port: &FanPort,
    ) -> ([f32; 3], f32, f32, f32, u32, u32, bool) {
        let nx = config.nx.max(4);
        let ny = config.ny.max(4);
        let nz = config.nz.max(4);
        let cx = port.center_norm[0].clamp(0.0, 1.0) * (nx - 1) as f32;
        let cy = port.center_norm[1].clamp(0.0, 1.0) * (ny - 1) as f32;
        let cz = port.center_norm[2].clamp(0.0, 1.0) * (nz - 1) as f32;
        let pair = port.axis.pair_index();
        let (dim, c_n) = match pair {
            0 => (nx, cx),
            1 => (ny, cy),
            _ => (nz, cz),
        };
        let plane = (c_n.round() as i32).clamp(0, dim as i32 - 1) as u32;
        let can_suck = if port.axis.sign() > 0 {
            plane >= 2
        } else {
            plane + 2 < dim
        };
        let has_suction = port.has_suction && can_suck;
        let dx_m = Self::internal_dx_m_from_config(config);

        let (ra, rb, r_hub, shape_kind) = if let Some([a_lb, b_lb]) = port.size_lb_override {
            match port.fan.shape {
                FanShape::AxialCircle { hub_ratio, .. } => {
                    let r = (0.5 * a_lb).max(1.5);
                    let rh = r * hub_ratio.clamp(0.0, 0.70);
                    (r, r, rh, 0_u32)
                }
                FanShape::RadialBlower { .. } => {
                    ((0.5 * a_lb).max(1.0), (0.5 * b_lb).max(1.0), 0.0, 1_u32)
                }
            }
        } else {
            match port.fan.shape {
                FanShape::AxialCircle {
                    diameter_mm,
                    hub_ratio,
                } => {
                    let r = ((f64::from(diameter_mm) * 1.0e-3) / dx_m * 0.5).max(1.5) as f32;
                    let rh = r * hub_ratio.clamp(0.0, 0.70);
                    (r, r, rh, 0_u32)
                }
                FanShape::RadialBlower {
                    width_mm,
                    height_mm,
                } => {
                    let hw = ((f64::from(width_mm) * 1.0e-3) / dx_m * 0.5).max(1.0) as f32;
                    let hh = ((f64::from(height_mm) * 1.0e-3) / dx_m * 0.5).max(1.0) as f32;
                    if pair == 0 {
                        (hh, hw, 0.0, 1_u32)
                    } else {
                        (hw, hh, 0.0, 1_u32)
                    }
                }
            }
        };

        ([cx, cy, cz], ra, rb, r_hub, shape_kind, plane, has_suction)
    }

    fn count_port_open_cells(config: &Lbm3dConfig, sdf: &[f32]) -> Vec<u32> {
        if config.simulation_mode != SimulationMode::InternalFlow {
            return Vec::new();
        }
        let (nx, ny, nz) = (config.nx, config.ny, config.nz);
        config
            .internal_flow
            .ports
            .iter()
            .take(MAX_FAN_PORTS)
            .map(|port| {
                if !port.enabled {
                    return 0_u32;
                }
                let (c, ra, rb, r_hub, shape_kind, plane, _) =
                    Self::compute_port_geometry(config, port);
                let mut count = 0_u32;
                let pair = port.axis.pair_index();
                match pair {
                    0 => {
                        let x = plane.min(nx - 1);
                        for z in 0..nz {
                            for y in 0..ny {
                                let da = y as f32 - c[1];
                                let db = z as f32 - c[2];
                                let in_ap = if shape_kind == 0 {
                                    let r = (da * da + db * db).sqrt();
                                    r <= ra && r >= r_hub
                                } else {
                                    da.abs() <= ra && db.abs() <= rb
                                };
                                if in_ap {
                                    let idx = (x + nx * (y + ny * z)) as usize;
                                    if sdf.get(idx).copied().unwrap_or(-1.0) >= 0.0 {
                                        count += 1;
                                    }
                                }
                            }
                        }
                    }
                    1 => {
                        let y = plane.min(ny - 1);
                        for z in 0..nz {
                            for x in 0..nx {
                                let da = x as f32 - c[0];
                                let db = z as f32 - c[2];
                                let in_ap = if shape_kind == 0 {
                                    let r = (da * da + db * db).sqrt();
                                    r <= ra && r >= r_hub
                                } else {
                                    da.abs() <= ra && db.abs() <= rb
                                };
                                if in_ap {
                                    let idx = (x + nx * (y + ny * z)) as usize;
                                    if sdf.get(idx).copied().unwrap_or(-1.0) >= 0.0 {
                                        count += 1;
                                    }
                                }
                            }
                        }
                    }
                    _ => {
                        let z = plane.min(nz - 1);
                        for y in 0..ny {
                            for x in 0..nx {
                                let da = x as f32 - c[0];
                                let db = y as f32 - c[1];
                                let in_ap = if shape_kind == 0 {
                                    let r = (da * da + db * db).sqrt();
                                    r <= ra && r >= r_hub
                                } else {
                                    da.abs() <= ra && db.abs() <= rb
                                };
                                if in_ap {
                                    let idx = (x + nx * (y + ny * z)) as usize;
                                    if sdf.get(idx).copied().unwrap_or(-1.0) >= 0.0 {
                                        count += 1;
                                    }
                                }
                            }
                        }
                    }
                }
                count
            })
            .collect()
    }

    fn seed_internal_port_velocities(config: &mut Lbm3dConfig, port_counts: &[u32]) {
        if config.simulation_mode != SimulationMode::InternalFlow {
            return;
        }
        let dx_m = Self::internal_dx_m_from_config(config);
        let c_u = f64::from(config.u_phys.max(0.05)) / f64::from(config.u_lb.max(1.0e-4));
        for (port, &cnt) in config
            .internal_flow
            .ports
            .iter_mut()
            .zip(port_counts.iter())
        {
            if !port.enabled || cnt == 0 {
                port.u_fan_lb = 0.0;
                port.rho_op_lb = 1.0;
                continue;
            }
            // Start gently at ~15% of free delivery and accelerate dynamically via P-Q pressure surplus
            let q_seed = cfm_to_m3s(0.15 * port.fan.q_max_cfm_at_pwm(port.pwm_pct));
            let a_grid = f64::from(cnt) * dx_m * dx_m;
            port.u_fan_lb = (q_seed / (a_grid * c_u)).clamp(0.0005, 0.015) as f32;
            port.rho_op_lb = 1.0;
        }
    }

    fn build_fan_ports_uniform_from_parts(
        config: &Lbm3dConfig,
        prev_u: &[f32],
        prev_rho: &[f32],
        ramp_start: u64,
        ramp_len: u32,
    ) -> FanPortsUniform {
        let mut ambient_mask = 0_u32;
        for (bit, mode) in config.internal_flow.face_modes.iter().enumerate() {
            if matches!(mode, DomainWallMode::AmbientOutlet) {
                ambient_mask |= 1 << bit;
            }
        }
        let mut gpu_ports = [FanPortGpu::zeroed(); MAX_FAN_PORTS];
        let mut active_count = 0_usize;
        if config.simulation_mode == SimulationMode::InternalFlow {
            let has_intake = config
                .internal_flow
                .ports
                .iter()
                .take(MAX_FAN_PORTS)
                .any(|p| p.enabled && p.role == FanPortRole::Intake);
            let has_exhaust = config
                .internal_flow
                .ports
                .iter()
                .take(MAX_FAN_PORTS)
                .any(|p| p.enabled && p.role == FanPortRole::Exhaust);
            for (idx, port) in config
                .internal_flow
                .ports
                .iter()
                .take(MAX_FAN_PORTS)
                .enumerate()
            {
                if !port.enabled {
                    continue;
                }
                let (c, ra, rb, r_hub, shape_kind, plane, has_suction) =
                    Self::compute_port_geometry(config, port);
                let u0 = prev_u.get(idx).copied().unwrap_or(0.0);
                let rho0 = prev_rho.get(idx).copied().unwrap_or(1.0);
                let exclude_flow = if has_intake && has_exhaust && port.role == FanPortRole::Exhaust
                {
                    2_u32
                } else {
                    0_u32
                };
                gpu_ports[active_count] = FanPortGpu {
                    center_ra: [c[0], c[1], c[2], ra],
                    rb_hub_u_swirl: [rb, r_hub, port.u_fan_lb, port.fan.swirl_ratio],
                    u_ramp: [u0, port.rho_op_lb, rho0, 0.0],
                    port_cfg: [
                        port.axis.index(),
                        shape_kind,
                        plane,
                        u32::from(has_suction) | exclude_flow,
                    ],
                };
                active_count += 1;
            }
        }
        FanPortsUniform {
            num_ports: active_count as u32,
            ambient_face_mask: ambient_mask,
            ramp_start: ramp_start.min(u32::MAX as u64) as u32,
            ramp_len: ramp_len.max(1),
            ports: gpu_ports,
        }
    }

    fn upload_fan_ports(&self) {
        if let SolverBackend::Aa(aa) = &self.backend {
            let uni = Self::build_fan_ports_uniform_from_parts(
                &self.config,
                &self.port_prev_u_lb,
                &self.port_prev_rho_op,
                self.fan_ramp_start,
                self.fan_ramp_len,
            );
            self.gpu
                .queue
                .write_buffer(&aa.fan_ports_buffer, 0, bytemuck::bytes_of(&uni));
        }
    }

    fn current_port_blended_u(&self, idx: usize) -> f32 {
        let Some(port) = self.config.internal_flow.ports.get(idx) else {
            return 0.0;
        };
        let u0 = self.port_prev_u_lb.get(idx).copied().unwrap_or(0.0);
        let t = (self.step_count.saturating_sub(self.fan_ramp_start) as f32
            / self.fan_ramp_len.max(1) as f32)
            .clamp(0.0, 1.0);
        let blend = 0.5 * (1.0 - (std::f32::consts::PI * t).cos());
        u0 + (port.u_fan_lb - u0) * blend
    }

    fn current_port_blended_rho_op(&self, idx: usize) -> f32 {
        let Some(port) = self.config.internal_flow.ports.get(idx) else {
            return 1.0;
        };
        let r0 = self.port_prev_rho_op.get(idx).copied().unwrap_or(1.0);
        let t = (self.step_count.saturating_sub(self.fan_ramp_start) as f32
            / self.fan_ramp_len.max(1) as f32)
            .clamp(0.0, 1.0);
        let blend = 0.5 * (1.0 - (std::f32::consts::PI * t).cos());
        r0 + (port.rho_op_lb - r0) * blend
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

    fn apply_internal_flow_sample(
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

    fn flush_pending_readback(&mut self) {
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

                if parity == 0 {
                    cpass.set_pipeline(&aa.even_pipeline);
                } else {
                    cpass.set_pipeline(&aa.odd_pipeline);
                }
                cpass.set_bind_group(0, &aa.step_bgs[vel_slot], &[dyn_off]);
                cpass.dispatch_workgroups(dispatch_tiles.0, dispatch_tiles.1, 1);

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

    pub fn schedule_force_readback(&mut self) {
        if self.pending_force_rx.is_some() {
            return;
        }
        let slot = self.staging_slot;
        if self.staging_mapped[slot] {
            return;
        }
        self.staging_slot ^= 1;

        let mut encoder = self
            .gpu
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("force-copy"),
            });
        encoder.copy_buffer_to_buffer(
            &self.total_reduce_buffer,
            0,
            &self.force_staging[slot],
            0,
            std::mem::size_of::<TotalReduceRaw>() as u64,
        );
        self.gpu.queue.submit(Some(encoder.finish()));

        let slice = self.force_staging[slot].slice(..);
        let (tx, rx) = mpsc::channel();
        let step = self.step_count;
        self.staging_mapped[slot] = true;
        slice.map_async(wgpu::MapMode::Read, move |res| {
            let _ = tx.send(res);
        });
        self.pending_force_rx = Some((step, slot, rx));
    }

    pub fn poll_force_sample(&mut self) -> Option<ForceSample> {
        let _ = self.gpu.device.poll(wgpu::PollType::Poll);
        let (step, slot, rx) = self.pending_force_rx.take()?;
        match rx.try_recv() {
            Ok(Ok(())) => {
                let raw = {
                    let data = self.force_staging[slot].slice(..).get_mapped_range();
                    *bytemuck::from_bytes::<TotalReduceRaw>(&data)
                };
                self.force_staging[slot].unmap();
                self.staging_mapped[slot] = false;
                if self.config.simulation_mode == SimulationMode::InternalFlow {
                    self.apply_internal_flow_sample(step, raw);
                }
                Some(self.raw_to_force_sample(step, raw))
            }
            Ok(Err(_)) | Err(mpsc::TryRecvError::Disconnected) => {
                self.staging_mapped[slot] = false;
                None
            }
            Err(mpsc::TryRecvError::Empty) => {
                self.pending_force_rx = Some((step, slot, rx));
                None
            }
        }
    }

    #[cfg(not(target_arch = "wasm32"))]
    pub fn step_and_update_internal_flow(
        &mut self,
        steps: u32,
    ) -> Result<(ForceSample, InternalFlowTelemetry), GpuError> {
        self.flush_pending_readback();
        if steps == 0 {
            return Ok((
                ForceSample {
                    step: self.step_count,
                    reynolds: self.config.effective_reynolds(),
                    ..Default::default()
                },
                self.last_internal_telemetry.unwrap_or_default(),
            ));
        }
        let slot = self.staging_slot;
        self.staging_slot ^= 1;
        let mut enc = self
            .gpu
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("d3q19-internal-step"),
            });
        if steps <= 60 {
            self.step_in_encoder(&mut enc, steps, true);
        } else {
            self.step_batch(steps - 1, false)?;
            self.step_in_encoder(&mut enc, 1, true);
        }
        enc.copy_buffer_to_buffer(
            &self.total_reduce_buffer,
            0,
            &self.force_staging[slot],
            0,
            std::mem::size_of::<TotalReduceRaw>() as u64,
        );
        self.gpu.queue.submit(Some(enc.finish()));
        let raw: Vec<TotalReduceRaw> = self
            .gpu
            .read_buffer_blocking(&self.force_staging[slot], 1)?;
        let telem = self.apply_internal_flow_sample(self.step_count, raw[0]);
        let sample = self.raw_to_force_sample(self.step_count, raw[0]);
        Ok((sample, telem))
    }

    fn raw_to_force_sample(&mut self, step: u64, raw: TotalReduceRaw) -> ForceSample {
        let fx_lb = f64::from(raw.fx);
        let fy_lb = f64::from(raw.fy);
        let fz_lb = f64::from(raw.fz);
        let a_ref = self.config.active_area_lb();
        let u_lb = f64::from(self.config.u_lb.max(1e-4));
        let q_dyn = 0.5 * u_lb * u_lb * a_ref;

        let cd = fx_lb / q_dyn;
        let cl = fy_lb / q_dyn;
        let cs_side = fz_lb / q_dyn;
        let l_over_d = if cd.abs() > 1e-6 { cl / cd } else { 0.0 };

        let (_, dt, force_scale_n) = self.config.physical_scales();
        let drag_n = fx_lb * force_scale_n;
        let lift_n = fy_lb * force_scale_n;
        let side_n = fz_lb * force_scale_n;
        let time_s = (step as f64) * dt;

        let mass = f64::from(raw.mass);
        let mass_drift_pct = if self.initial_mass > 0.0 {
            ((mass - self.initial_mass) / self.initial_mass).abs() * 100.0
        } else {
            0.0
        };

        if self.config.fluid.is_liquid
            && !self.warned_liquid_compressibility
            && mass_drift_pct > 5.0
        {
            log::warn!(
                "Liquid fluid `{}` domain mass drift {:.2}% exceeds +/-5% weakly-compressible LBM density bound; reduce u_lb/dP — cavitation and liquid compressibility are not modeled.",
                self.config.fluid.name,
                mass_drift_pct
            );
            self.warned_liquid_compressibility = true;
        }

        ForceSample {
            step,
            time_s,
            fx_lb,
            fy_lb,
            fz_lb,
            drag_n,
            lift_n,
            side_n,
            cd,
            cl,
            cs_side,
            l_over_d,
            reynolds: self.config.effective_reynolds(),
            mach: f64::from(self.config.u_phys.abs())
                / self.config.fluid.speed_of_sound_ms.max(1.0e-6),
            mass_drift_pct,
            bad_cells: raw.bad_count,
        }
    }

    #[cfg(not(target_arch = "wasm32"))]
    pub fn step_and_sample_force(&mut self, steps: u32) -> Result<ForceSample, GpuError> {
        self.flush_pending_readback();
        if steps == 0 {
            return Ok(ForceSample {
                step: self.step_count,
                reynolds: self.config.effective_reynolds(),
                ..Default::default()
            });
        }

        let slot = self.staging_slot;
        self.staging_slot ^= 1;
        let is_aa = matches!(self.backend, SolverBackend::Aa(_));
        if is_aa && steps <= 60 {
            let mut encoder =
                self.gpu
                    .device
                    .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                        label: Some("d3q19-step-sample-single"),
                    });
            self.step_in_encoder(&mut encoder, steps, true);
            encoder.copy_buffer_to_buffer(
                &self.total_reduce_buffer,
                0,
                &self.force_staging[slot],
                0,
                std::mem::size_of::<TotalReduceRaw>() as u64,
            );
            self.gpu.queue.submit(Some(encoder.finish()));
        } else if steps > 1 {
            self.step_batch(steps - 1, false)?;
            let mut enc2 =
                self.gpu
                    .device
                    .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                        label: Some("d3q19-step-sample-last"),
                    });
            self.step_in_encoder(&mut enc2, 1, true);
            enc2.copy_buffer_to_buffer(
                &self.total_reduce_buffer,
                0,
                &self.force_staging[slot],
                0,
                std::mem::size_of::<TotalReduceRaw>() as u64,
            );
            self.gpu.queue.submit(Some(enc2.finish()));
        } else {
            let mut encoder =
                self.gpu
                    .device
                    .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                        label: Some("d3q19-step-sample"),
                    });
            self.step_in_encoder(&mut encoder, 1, true);
            encoder.copy_buffer_to_buffer(
                &self.total_reduce_buffer,
                0,
                &self.force_staging[slot],
                0,
                std::mem::size_of::<TotalReduceRaw>() as u64,
            );
            self.gpu.queue.submit(Some(encoder.finish()));
        }

        let raw: Vec<TotalReduceRaw> = self
            .gpu
            .read_buffer_blocking(&self.force_staging[slot], 1)?;
        Ok(self.raw_to_force_sample(self.step_count, raw[0]))
    }

    #[cfg(not(target_arch = "wasm32"))]
    pub(crate) fn read_last_force_blocking(&mut self) -> Result<ForceSample, GpuError> {
        self.flush_pending_readback();
        let slot = self.staging_slot;
        self.staging_slot ^= 1;
        let mut encoder = self
            .gpu
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("d3q19-read-last-force"),
            });
        encoder.copy_buffer_to_buffer(
            &self.total_reduce_buffer,
            0,
            &self.force_staging[slot],
            0,
            std::mem::size_of::<TotalReduceRaw>() as u64,
        );
        self.gpu.queue.submit(Some(encoder.finish()));
        let raw: Vec<TotalReduceRaw> = self
            .gpu
            .read_buffer_blocking(&self.force_staging[slot], 1)?;
        Ok(self.raw_to_force_sample(self.step_count, raw[0]))
    }

    pub fn step_batch(&mut self, steps: u32, sync: bool) -> Result<(), GpuError> {
        if steps == 0 {
            return Ok(());
        }
        let t0 = Instant::now();
        let mut remaining = steps;
        while remaining > 0 {
            let ramping = (self.u_prev_lb - self.config.u_lb).abs() > 1e-6
                && self.step_count < self.ramp_start_step + u64::from(self.ramp_steps);
            let batch = if ramping {
                1
            } else {
                // Keep batches bounded per CommandEncoder while minimizing per-submit overhead
                remaining.min(64)
            };
            let mut encoder =
                self.gpu
                    .device
                    .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                        label: Some("d3q19-batch"),
                    });
            self.step_in_encoder(&mut encoder, batch, false);
            self.gpu.queue.submit(Some(encoder.finish()));
            remaining -= batch;
        }

        #[cfg(not(target_arch = "wasm32"))]
        if sync {
            self.gpu
                .device
                .poll(wgpu::PollType::Wait {
                    submission_index: None,
                    timeout: None,
                })
                .map_err(|e| GpuError::Poll(e.to_string()))?;
            let elapsed = t0.elapsed().as_secs_f64();
            if elapsed > 1e-9 {
                let cells = (self.config.nx as f64)
                    * (self.config.ny as f64)
                    * (self.config.nz as f64)
                    * (steps as f64);
                self.last_mlups = cells / (elapsed * 1e6);
            }
        }
        #[cfg(target_arch = "wasm32")]
        let _ = (t0, sync);

        Ok(())
    }

    #[cfg(not(target_arch = "wasm32"))]
    pub fn read_macro_field(&self) -> Result<Vec<[f32; 4]>, GpuError> {
        let n = (self.config.nx as usize) * (self.config.ny as usize) * (self.config.nz as usize);
        let bytes = (n * std::mem::size_of::<[f32; 4]>()) as u64;
        let staging_macro = self.gpu.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("d3q19-macro-staging"),
            size: bytes,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut encoder = self
            .gpu
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("d3q19-readback"),
            });
        encoder.copy_buffer_to_buffer(&self.macro_buffer, 0, &staging_macro, 0, bytes);
        self.gpu.queue.submit(Some(encoder.finish()));

        self.gpu.read_buffer_blocking(&staging_macro, n)
    }

    #[cfg(not(target_arch = "wasm32"))]
    pub fn read_fluid_density_extrema(&self, sdf: &[f32]) -> Result<Option<(f32, f32)>, GpuError> {
        let data = self.read_macro_field()?;
        Ok(fluid_density_extrema(&data, sdf))
    }

    #[cfg(not(target_arch = "wasm32"))]
    pub fn read_stats(&self, sdf: &[f32]) -> Result<Lbm3dStats, GpuError> {
        let data = self.read_macro_field()?;
        if sdf.len() != data.len() {
            return Err(GpuError::Validation(format!(
                "read_stats SDF length {} != macro length {}",
                sdf.len(),
                data.len()
            )));
        }
        let mut mass = 0.0_f64;
        let mut bad_cells = 0usize;
        for (idx, cell) in data.iter().enumerate() {
            let ux = cell[0];
            let uy = cell[1];
            let uz = cell[2];
            let rho = cell[3];
            if !ux.is_finite()
                || !uy.is_finite()
                || !uz.is_finite()
                || !rho.is_finite()
                || rho <= 0.0
            {
                bad_cells += 1;
            } else if sdf[idx] >= 0.0 {
                mass += rho as f64;
            }
        }
        let mass_drift_pct = if self.initial_mass > 0.0 {
            ((mass - self.initial_mass) / self.initial_mass).abs() * 100.0
        } else {
            0.0
        };
        Ok(Lbm3dStats {
            step: self.step_count,
            mlups: self.last_mlups,
            total_mass: mass,
            mass_drift_pct,
            bad_cells,
            vram_bytes: self.vram_bytes,
        })
    }

    #[must_use]
    pub fn num_partials(&self) -> u32 {
        self.num_partials
    }
}

/// Compute `(min_rho_lb, max_rho_lb)` across all valid fluid cells (`sdf[i] >= 0.0`)
/// from a downloaded macroscopic field `[ux, uy, uz, rho]`.
#[must_use]
pub fn fluid_density_extrema(macro_field: &[[f32; 4]], sdf: &[f32]) -> Option<(f32, f32)> {
    if macro_field.len() != sdf.len() {
        return None;
    }
    let mut min_rho = f32::INFINITY;
    let mut max_rho = f32::NEG_INFINITY;
    for (cell, &d) in macro_field.iter().zip(sdf.iter()) {
        let rho = cell[3];
        if d >= 0.0 && rho.is_finite() && rho > 0.0 {
            min_rho = min_rho.min(rho);
            max_rho = max_rho.max(rho);
        }
    }
    if min_rho.is_finite() && max_rho.is_finite() {
        Some((min_rho, max_rho))
    } else {
        None
    }
}

#[inline]
pub(crate) fn dispatch_2d_for_wgs(num_wgs: u32) -> (u32, u32) {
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
pub(crate) fn f32_to_f16_bits(val: f32) -> u16 {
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
pub(crate) fn pack_2xf16(lo: f32, hi: f32) -> u32 {
    let a = u32::from(f32_to_f16_bits(lo));
    let b = u32::from(f32_to_f16_bits(hi));
    a | (b << 16)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cumulant::cpu_aa_step_sequence;

    #[test]
    fn f16_bit_packing_matches_ieee754() {
        assert_eq!(f32_to_f16_bits(0.0), 0x0000);
        assert_eq!(f32_to_f16_bits(1.0), 0x3c00);
        assert_eq!(f32_to_f16_bits(-2.0), 0xc000);
        assert_eq!(f32_to_f16_bits(0.5), 0x3800);
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn gpu_aa_matches_cpu_oracle_step_by_step() {
        let gpu = GpuContext::new_headless_blocking().expect("GPU required");
        let (nx, ny, nz) = (20u32, 20u32, 20u32);
        let n = (nx * ny * nz) as usize;

        // Build pipe/cylinder solid SDF + body force for non-trivial Quadratic Bouzidi + Cumulant parity
        let mut sdf = vec![3.0_f32; n];
        for z in 0..nz {
            for y in 0..ny {
                let dy = f64::from(y) - 9.5;
                let dz = f64::from(z) - 9.5;
                let d = (6.8 - (dy * dy + dz * dz).sqrt()) as f32;
                for x in 0..nx {
                    sdf[(x + nx * (y + ny * z)) as usize] = d;
                }
            }
        }

        let cfg = Lbm3dConfig {
            nx,
            ny,
            nz,
            u_lb: 0.04,
            re_override: Some(40.0),
            char_length_lb: 13.6,
            x_periodic: true,
            z_periodic: false,
            y_periodic: false,
            smagorinsky_cs: 0.0,
            turbulence: TurbulenceModel::None,
            collision: CollisionModel::Cumulant,
            use_bouzidi: true,
            use_quadratic_bouzidi: true,
            body_force: [4.0e-5, 0.0, 0.0],
            precision: StoragePrecision::F32,
            ..Default::default()
        };
        let tau = f64::from(cfg.tau_0());

        let mut solver = Lbm3dSolver::new(gpu.clone(), cfg, &sdf).expect("GPU AA solver");
        // Perform 21 steps (ends cleanly after both Even and Odd cycles!)
        let _ = solver.step_and_sample_force(21).expect("step 21");
        let gpu_macro = solver.read_macro_field().expect("read GPU macro");

        let mut f_cpu = vec![0.0_f64; 19 * n];
        for idx in 0..n {
            for q in 0..19 {
                f_cpu[q * n + idx] = D3Q19_W[q];
            }
        }
        let cpu_macro = cpu_aa_step_sequence(
            nx,
            ny,
            nz,
            &sdf,
            &mut f_cpu,
            tau,
            false,
            true,
            false,
            None,
            None,
            [4.0e-5, 0.0, 0.0],
            21,
            true,
        );

        let mut max_diff = 0.0_f64;
        for (i, (&gm, &cm)) in gpu_macro.iter().zip(cpu_macro.iter()).enumerate() {
            if sdf[i] < 0.0 {
                continue;
            }
            for c in 0..4 {
                max_diff = max_diff.max((f64::from(gm[c]) - cm[c]).abs());
            }
        }
        println!("GPU_VS_CPU_AA_MAX_DIFF={max_diff:.3e}");
        assert!(
            max_diff < 1.0e-5,
            "GPU AA diverged from CPU AA oracle: max_diff={max_diff:.3e}"
        );

        // Also test Couette moving top wall + stationary bottom wall (odd/even reflection check)
        let sdf_box = vec![3.0_f32; n];
        let cfg_c = Lbm3dConfig {
            nx,
            ny,
            nz,
            u_lb: 0.05,
            re_override: Some(30.0),
            char_length_lb: ny as f32,
            x_periodic: true,
            z_periodic: true,
            y_periodic: false,
            smagorinsky_cs: 0.0,
            turbulence: TurbulenceModel::None,
            ground_mode: GroundMode::StationaryWall,
            top_wall_velocity: [0.05, 0.0, 0.0],
            precision: StoragePrecision::F32,
            ..Default::default()
        };
        let tau_c = f64::from(cfg_c.tau_0());
        let mut sol_c = Lbm3dSolver::new(gpu, cfg_c, &sdf_box).expect("GPU Couette");
        let _ = sol_c.step_and_sample_force(20).expect("step 20");
        let gpu_mc = sol_c.read_macro_field().expect("read Couette macro");
        let mut f_cpu_c = vec![0.0_f64; 19 * n];
        for idx in 0..n {
            for q in 0..19 {
                f_cpu_c[q * n + idx] = D3Q19_W[q];
            }
        }
        let cpu_mc = cpu_aa_step_sequence(
            nx,
            ny,
            nz,
            &sdf_box,
            &mut f_cpu_c,
            tau_c,
            true,
            true,
            false,
            Some([0.0, 0.0, 0.0]),
            Some([0.05, 0.0, 0.0]),
            [0.0, 0.0, 0.0],
            20,
            true,
        );
        let mut max_diff_c = 0.0_f64;
        for (&gm, &cm) in gpu_mc.iter().zip(cpu_mc.iter()) {
            for c in 0..4 {
                max_diff_c = max_diff_c.max((f64::from(gm[c]) - cm[c]).abs());
            }
        }
        println!("GPU_VS_CPU_COUETTE_MAX_DIFF={max_diff_c:.3e}");
        assert!(
            max_diff_c < 1.0e-5,
            "GPU Couette AA diverged from CPU oracle: max_diff={max_diff_c:.3e}"
        );
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn solver_edge_cases_and_extreme_regimes_never_panic() {
        let gpu = GpuContext::new_headless_blocking().expect("GPU required");

        let tiny_cfg = Lbm3dConfig {
            nx: 8,
            ny: 4,
            nz: 4,
            ..Default::default()
        };
        assert!(Lbm3dSolver::new(gpu.clone(), tiny_cfg, &[1.0; 128]).is_err());

        let min_cfg = Lbm3dConfig {
            nx: 16,
            ny: 16,
            nz: 4,
            ..Default::default()
        };
        assert!(Lbm3dSolver::new(gpu.clone(), min_cfg.clone(), &[1.0; 10]).is_err());

        let mut nan_sdf = vec![1.0_f32; 16 * 16 * 4];
        nan_sdf[0] = f32::NAN;
        assert!(Lbm3dSolver::new(gpu.clone(), min_cfg.clone(), &nan_sdf).is_err());

        let huge_cfg = Lbm3dConfig {
            nx: 4096,
            ny: 4096,
            nz: 256,
            ..Default::default()
        };
        assert!(Lbm3dSolver::new(gpu.clone(), huge_cfg, &[]).is_err());

        let mut solver =
            Lbm3dSolver::new(gpu.clone(), min_cfg, &vec![3.0_f32; 16 * 16 * 4]).expect("min grid");
        let s0 = solver.step_and_sample_force(0).expect("0 steps");
        assert_eq!(s0.step, 0);
        let s1 = solver.step_and_sample_force(1).expect("1 step");
        assert_eq!(s1.step, 1);

        for (re, u_lb) in [(1.0_f32, 0.005_f32), (1.0e6_f32, 0.12_f32)] {
            for z_per in [false, true] {
                for prec in [StoragePrecision::F32, StoragePrecision::F16] {
                    let cfg = Lbm3dConfig {
                        nx: 32,
                        ny: 24,
                        nz: 8,
                        u_lb,
                        re_override: Some(re),
                        char_length_lb: 8.0,
                        z_periodic: z_per,
                        precision: prec,
                        ..Default::default()
                    };
                    let mut sdf = vec![3.0_f32; 32 * 24 * 8];
                    sdf[10 + 32 * (12 + 24 * 4)] = -0.5;
                    let mut sol = Lbm3dSolver::new(gpu.clone(), cfg, &sdf).expect("regime solver");
                    let s = sol.step_and_sample_force(40).expect("step regime");
                    assert_eq!(
                        s.bad_cells, 0,
                        "Bad cells at Re={re} u_lb={u_lb} z={z_per} {prec:?}"
                    );
                    sol.set_u_lb(0.08);
                    sol.step_batch(10, true).expect("live u_lb ramp");
                    assert!(sol.reset_with_sdf(&[1.0; 5], 8.0, 1.0, 1.0).is_err());
                    sol.reset_with_sdf(&sdf, 8.0, 4.0, 4.0)
                        .expect("valid reset");
                }
            }
        }
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn gpu_analytical_navier_stokes_and_convergence_within_0_1_percent() {
        let gpu = GpuContext::new_headless_blocking().expect("GPU required");

        // 1. 3D Hagen-Poiseuille Pipe & Richardson O(dx^2) spatial convergence
        let run_pipe = |radius: f64, nyz: u32, steps: u32| -> (f64, f64) {
            let nx = 16u32;
            let n = (nx * nyz * nyz) as usize;
            let cy = 0.5 * f64::from(nyz - 1);
            let cz = cy;
            let mut sdf = vec![0.0_f32; n];
            for z in 0..nyz {
                for y in 0..nyz {
                    let dy = f64::from(y) - cy;
                    let dz = f64::from(z) - cz;
                    let d = (radius - (dy * dy + dz * dz).sqrt()) as f32;
                    for x in 0..nx {
                        sdf[(x + nx * (y + nyz * z)) as usize] = d;
                    }
                }
            }
            let u_max = 0.04_f64;
            let nu = 0.08_f64;
            let re = 2.0 * radius * u_max / nu;
            let fx = (4.0 * nu * u_max / (radius * radius)) as f32;
            let cfg = Lbm3dConfig {
                nx,
                ny: nyz,
                nz: nyz,
                u_lb: u_max as f32,
                re_override: Some(re as f32),
                char_length_lb: (2.0 * radius) as f32,
                x_periodic: true,
                y_periodic: false,
                z_periodic: false,
                smagorinsky_cs: 0.0,
                turbulence: TurbulenceModel::None,
                collision: CollisionModel::Cumulant,
                use_bouzidi: true,
                use_quadratic_bouzidi: true,
                body_force: [fx, 0.0, 0.0],
                precision: StoragePrecision::F32,
                ..Default::default()
            };
            let mut solver = Lbm3dSolver::new(gpu.clone(), cfg, &sdf).expect("pipe solver");
            let sample = solver.step_and_sample_force(steps).expect("pipe steps");
            let field = solver.read_macro_field().expect("pipe macro");

            let mut err_sq = 0.0_f64;
            let mut ref_sq = 0.0_f64;
            let x_mid = (nx / 2) as usize;
            for z in 0..nyz {
                for y in 0..nyz {
                    let idx = x_mid + (nx as usize) * (y as usize + (nyz as usize) * (z as usize));
                    if sdf[idx] < 0.0 {
                        continue;
                    }
                    let dy = f64::from(y) - cy;
                    let dz = f64::from(z) - cz;
                    let r2 = dy * dy + dz * dz;
                    let u_ex = u_max * (1.0 - r2 / (radius * radius)).max(0.0);
                    let du = f64::from(field[idx][0]) - u_ex;
                    err_sq += du * du;
                    ref_sq += u_ex * u_ex;
                }
            }
            let l2_pct = (err_sq / ref_sq.max(1e-18)).sqrt() * 100.0;
            (l2_pct, sample.mass_drift_pct)
        };

        let (e8, d8) = run_pipe(8.3, 24, 3_000);
        let (e16, d16) = run_pipe(16.6, 40, 10_000);
        let (e32, d32) = run_pipe(33.2, 74, 32_000);
        let order_mean = 0.5 * (e8 / e32.max(1e-9)).log2();
        let order_16_32 = (e16 / e32.max(1e-9)).log2();
        println!(
            "GPU_POISEUILLE: R=8.3 L2={e8:.4}% (drift={d8:.5}%), R=16.6 L2={e16:.4}% (drift={d16:.5}%), R=33.2 L2={e32:.4}% (drift={d32:.5}%), order_mean={order_mean:.2} order_16_32={order_16_32:.2}"
        );
        assert!(e16 < 0.1, "R=16.6 Poiseuille L2 {e16:.4}% >= 0.1%");
        assert!(e32 < 0.05, "R=33.2 Poiseuille L2 {e32:.4}% >= 0.05%");
        assert!(
            d8 < 0.01 && d16 < 0.01 && d32 < 0.01,
            "Poiseuille mass drift exceeded 0.01%"
        );
        assert!(
            order_mean >= 1.8 && order_16_32 >= 1.8,
            "Expected O(dx^2) convergence, got mean={order_mean:.2}, 16->32={order_16_32:.2}"
        );

        // 2. 3D Couette Shear Channel (H = 32)
        let (cnx, cny, cnz) = (16u32, 32u32, 8u32);
        let cn = (cnx * cny * cnz) as usize;
        let sdf_c = vec![3.0_f32; cn];
        let u_top = 0.05_f64;
        let cfg_c = Lbm3dConfig {
            nx: cnx,
            ny: cny,
            nz: cnz,
            u_lb: u_top as f32,
            re_override: Some(16.0),
            char_length_lb: cny as f32,
            x_periodic: true,
            y_periodic: false,
            z_periodic: true,
            smagorinsky_cs: 0.0,
            turbulence: TurbulenceModel::None,
            collision: CollisionModel::Cumulant,
            ground_mode: GroundMode::StationaryWall,
            top_wall_velocity: [u_top as f32, 0.0, 0.0],
            precision: StoragePrecision::F32,
            ..Default::default()
        };
        let mut sol_c = Lbm3dSolver::new(gpu.clone(), cfg_c, &sdf_c).expect("Couette solver");
        let s_c = sol_c.step_and_sample_force(12_000).expect("Couette steps");
        let m_c = sol_c.read_macro_field().expect("Couette macro");
        let mut cerr_sq = 0.0_f64;
        let mut cref_sq = 0.0_f64;
        for y in 0..cny {
            let idx = (cnx / 2 + cnx * (y + cny * (cnz / 2))) as usize;
            let u_ex = u_top * (f64::from(y) + 0.5) / f64::from(cny);
            let du = f64::from(m_c[idx][0]) - u_ex;
            cerr_sq += du * du;
            cref_sq += u_ex * u_ex;
        }
        let couette_l2 = (cerr_sq / cref_sq.max(1e-18)).sqrt() * 100.0;
        println!(
            "GPU_COUETTE: H=32 L2={couette_l2:.5}% drift={:.5}%",
            s_c.mass_drift_pct
        );
        assert!(couette_l2 < 0.1, "Couette L2 {couette_l2:.5}% >= 0.1%");
        assert!(s_c.mass_drift_pct < 0.01);

        // 3. 3D Decaying Taylor-Green Vortex (64^3, Re = 100)
        let n_tg = 64u32;
        let tot_tg = (n_tg * n_tg * n_tg) as usize;
        let sdf_tg = vec![5.0_f32; tot_tg];
        let u0 = 0.03_f64;
        let k = 2.0 * std::f64::consts::PI / f64::from(n_tg);
        let re_tg = 100.0_f64;
        let cfg_tg = Lbm3dConfig {
            nx: n_tg,
            ny: n_tg,
            nz: n_tg,
            u_lb: u0 as f32,
            re_override: Some(re_tg as f32),
            char_length_lb: (f64::from(n_tg) / (2.0 * std::f64::consts::PI)) as f32,
            x_periodic: true,
            y_periodic: true,
            z_periodic: true,
            smagorinsky_cs: 0.0,
            turbulence: TurbulenceModel::None,
            collision: CollisionModel::Cumulant,
            precision: StoragePrecision::F32,
            ..Default::default()
        };
        let nu_tg = (f64::from(cfg_tg.tau_0()) - 0.5) / 3.0;
        let mut rho_init = Vec::with_capacity(tot_tg);
        let mut vel_init = Vec::with_capacity(tot_tg);
        for z in 0..n_tg {
            for y in 0..n_tg {
                let fy = k * (f64::from(y) + 0.5);
                for x in 0..n_tg {
                    let fx = k * (f64::from(x) + 0.5);
                    let _ = z;
                    let ux = u0 * fx.sin() * fy.cos();
                    let uy = -u0 * fx.cos() * fy.sin();
                    let p_prime = 0.25 * u0 * u0 * ((2.0 * fx).cos() + (2.0 * fy).cos());
                    rho_init.push((1.0 + 3.0 * p_prime) as f32);
                    vel_init.push([ux as f32, uy as f32, 0.0]);
                }
            }
        }
        let mut sol_tg = Lbm3dSolver::new(gpu, cfg_tg, &sdf_tg).expect("TGV solver");
        sol_tg
            .set_initial_fields(&rho_init, &vel_init)
            .expect("TGV init");
        // Settle initial equilibrium projection (100 steps), then measure decay across 800 steps
        let _ = sol_tg.step_and_sample_force(100).expect("TGV settle");
        let f1 = sol_tg.read_macro_field().expect("TGV macro t1");
        let ke = |fld: &[[f32; 4]]| -> f64 {
            fld.iter()
                .map(|m| {
                    let u2 =
                        f64::from(m[0]).powi(2) + f64::from(m[1]).powi(2) + f64::from(m[2]).powi(2);
                    0.5 * f64::from(m[3]) * u2
                })
                .sum()
        };
        let e1 = ke(&f1);
        let s_tg = sol_tg.step_and_sample_force(800).expect("TGV evolve");
        let f2 = sol_tg.read_macro_field().expect("TGV macro t2");
        let e2 = ke(&f2);
        let decay_meas = e2 / e1;
        let decay_exact = (-4.0 * nu_tg * k * k * 800.0).exp();
        let decay_err_pct = ((decay_meas - decay_exact) / decay_exact).abs() * 100.0;
        println!(
            "GPU_TGV_DECAY: meas={decay_meas:.6} exact={decay_exact:.6} err={decay_err_pct:.5}% drift={:.5}%",
            s_tg.mass_drift_pct
        );
        assert!(
            decay_err_pct < 0.1,
            "TGV KE decay error {decay_err_pct:.5}% >= 0.1%"
        );
        assert!(s_tg.mass_drift_pct < 0.01);
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn slip_wmles_laminar_sublayer_zero_perturbation() {
        let gpu = GpuContext::new_headless_blocking().expect("GPU required");
        let (nx, nyz) = (16u32, 40u32);
        let radius = 16.6_f64;
        let cy = 0.5 * f64::from(nyz - 1);
        let cz = cy;
        let n = (nx * nyz * nyz) as usize;
        let mut sdf = vec![0.0_f32; n];
        for z in 0..nyz {
            for y in 0..nyz {
                let dy = f64::from(y) - cy;
                let dz = f64::from(z) - cz;
                let d = (radius - (dy * dy + dz * dz).sqrt()) as f32;
                for x in 0..nx {
                    sdf[(x + nx * (y + nyz * z)) as usize] = d;
                }
            }
        }

        let u_max = 0.04_f64;
        let nu = 0.08_f64;
        let re = 2.0 * radius * u_max / nu; // Re = 16.6 (deep laminar sublayer y_plus_ex << 11.63)
        let fx = (4.0 * nu * u_max / (radius * radius)) as f32;
        let cfg = Lbm3dConfig {
            nx,
            ny: nyz,
            nz: nyz,
            u_lb: u_max as f32,
            re_override: Some(re as f32),
            char_length_lb: (2.0 * radius) as f32,
            x_periodic: true,
            y_periodic: false,
            z_periodic: false,
            smagorinsky_cs: 0.16,
            turbulence: TurbulenceModel::WaleWallModeled,
            collision: CollisionModel::Cumulant,
            use_bouzidi: true,
            use_quadratic_bouzidi: true,
            body_force: [fx, 0.0, 0.0],
            precision: StoragePrecision::F32,
            ..Default::default()
        };
        let mut solver = Lbm3dSolver::new(gpu, cfg, &sdf).expect("pipe WMLES solver");
        let sample = solver
            .step_and_sample_force(10_000)
            .expect("pipe WMLES steps");
        let field = solver.read_macro_field().expect("pipe WMLES macro");
        let mut err_sq = 0.0_f64;
        let mut ref_sq = 0.0_f64;
        let x_mid = (nx / 2) as usize;
        for z in 0..nyz {
            for y in 0..nyz {
                let idx = x_mid + (nx as usize) * (y as usize + (nyz as usize) * (z as usize));
                if sdf[idx] < 0.0 {
                    continue;
                }
                let dy = f64::from(y) - cy;
                let dz = f64::from(z) - cz;
                let r2 = dy * dy + dz * dz;
                let u_ex = u_max * (1.0 - r2 / (radius * radius)).max(0.0);
                let du = f64::from(field[idx][0]) - u_ex;
                err_sq += du * du;
                ref_sq += u_ex * u_ex;
            }
        }
        let l2_pct = (err_sq / ref_sq.max(1e-18)).sqrt() * 100.0;
        println!(
            "SLIP_WMLES_LAMINAR_POISEUILLE R=16.6 L2={l2_pct:.4}% drift={:.5}% bad={}",
            sample.mass_drift_pct, sample.bad_cells
        );
        assert_eq!(sample.bad_cells, 0);
        assert!(
            l2_pct < 0.15,
            "Slip WMLES perturbed laminar Poiseuille: L2={l2_pct:.4}% >= 0.15%"
        );
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn internal_flow_fan_pq_throttling() {
        let gpu = GpuContext::new_headless_blocking().expect("GPU required");
        let fan = crate::fans::find_fan_preset("4028").expect("4028 fan preset");
        let (nx, ny, nz) = (128_u32, 48_u32, 48_u32);
        let r_pipe = 15.0_f32;
        let cy = 0.5 * (ny - 1) as f32;
        let cz = 0.5 * (nz - 1) as f32;
        let dx_m = 0.040_f64 / f64::from(2.0 * r_pipe);

        let build_pipe_sdf = |orifice_radius: Option<f32>| -> Vec<f32> {
            let mut sdf = vec![0.0_f32; (nx * ny * nz) as usize];
            for z in 0..nz {
                for y in 0..ny {
                    let dy = y as f32 - cy;
                    let dz = z as f32 - cz;
                    let r = (dy * dy + dz * dz).sqrt();
                    let d_pipe = r_pipe - r;
                    for x in 0..nx {
                        let mut d = d_pipe;
                        if let Some(r_orif) = orifice_radius {
                            let dx_plate = (58.0 - x as f32).max(x as f32 - 68.0);
                            let dr_plate = r_orif - r;
                            let d_outside = if dx_plate > 0.0 && -dr_plate > 0.0 {
                                (dx_plate * dx_plate + dr_plate * dr_plate).sqrt()
                            } else if dx_plate > 0.0 {
                                dx_plate
                            } else if dr_plate < 0.0 {
                                dx_plate.max(dr_plate)
                            } else {
                                // Open orifice bore inside x in [58..68]: distance to bore rim & ends
                                dr_plate.max(dx_plate)
                            };
                            // Smooth solid disk annulus for x in [58..68], r > r_orif
                            let d_orif_region = if dx_plate <= 0.0 && dr_plate <= 0.0 {
                                dx_plate.max(dr_plate)
                            } else {
                                d_outside
                            };
                            d = d.min(d_orif_region);
                        }
                        sdf[(x + nx * (y + ny * z)) as usize] = d;
                    }
                }
            }
            sdf
        };

        let make_cfg = || {
            let mut port = FanPort::new(fan.clone(), [0.0, 0.5, 0.5], FlowAxis::PosX, 100.0);
            port.has_suction = false;
            Lbm3dConfig {
                nx,
                ny,
                nz,
                u_phys: fan.open_air_velocity_ms(100.0) as f32,
                l_phys: 0.040,
                u_lb: fan.recommended_u_lb(100.0),
                char_length_lb: 2.0 * r_pipe,
                smagorinsky_cs: 0.16,
                turbulence: TurbulenceModel::Wale,
                collision: CollisionModel::Cumulant,
                simulation_mode: SimulationMode::InternalFlow,
                internal_flow: InternalFlowConfig {
                    face_modes: [
                        DomainWallMode::NoSlip,
                        DomainWallMode::AmbientOutlet,
                        DomainWallMode::NoSlip,
                        DomainWallMode::NoSlip,
                        DomainWallMode::NoSlip,
                        DomainWallMode::NoSlip,
                    ],
                    ports: vec![port],
                    dx_phys_override: Some(dx_m),
                    pq_relaxation: 0.35,
                },
                ..Default::default()
            }
        };

        // Case A: Open unobstructed straight pipe (zero-lag characteristic P-Q convergence)
        let sdf_open = build_pipe_sdf(None);
        let mut solver_open =
            Lbm3dSolver::new(gpu.clone(), make_cfg(), &sdf_open).expect("open pipe solver");
        let mut sample_open = ForceSample::default();
        let mut telem_open = InternalFlowTelemetry::default();
        for k in 0..360 {
            let (s, t) = solver_open
                .step_and_update_internal_flow(15)
                .expect("open pipe step");
            sample_open = s;
            telem_open = t;
            if k % 60 == 59 {
                println!(
                    "OPEN k={k:3} step={:4} Q={:.2} dP={:.1} u_lb={:.5} fan_rho={:.6} drift={:.4}%",
                    t.step,
                    t.flow_cfm,
                    t.delta_p_pa,
                    t.operating_u_lb,
                    t.fan_rho_mean,
                    s.mass_drift_pct
                );
            }
            assert_eq!(sample_open.bad_cells, 0, "NaN in open pipe");
        }

        // Case B: Pipe throttled by rigid 3D orifice plate (R_orifice = 7.0)
        let sdf_orif = build_pipe_sdf(Some(7.0));
        let mut solver_orif =
            Lbm3dSolver::new(gpu, make_cfg(), &sdf_orif).expect("throttled pipe solver");
        let mut sample_orif = ForceSample::default();
        let mut telem_orif = InternalFlowTelemetry::default();
        for k in 0..360 {
            let (s, t) = solver_orif
                .step_and_update_internal_flow(15)
                .expect("throttled pipe step");
            sample_orif = s;
            telem_orif = t;
            if k % 60 == 59 {
                println!(
                    "ORIF k={k:3} step={:4} Q={:.2} dP={:.1} u_lb={:.5} fan_rho={:.6} drift={:.4}%",
                    t.step,
                    t.flow_cfm,
                    t.delta_p_pa,
                    t.operating_u_lb,
                    t.fan_rho_mean,
                    s.mass_drift_pct
                );
            }
            assert_eq!(sample_orif.bad_cells, 0, "NaN in throttled pipe");
        }

        let p_max = fan.p_max_pa_at_pwm(100.0);
        let pq_open_err =
            (telem_open.delta_p_pa - fan.pressure_at_flow_pa(telem_open.flow_cfm, 100.0)).abs()
                / p_max;
        let pq_orif_err =
            (telem_orif.delta_p_pa - fan.pressure_at_flow_pa(telem_orif.flow_cfm, 100.0)).abs()
                / p_max;

        println!(
            "INTERNAL_PQ_OPEN: Q={:.2} CFM ({:.1}% Qmax) dP={:.1} Pa v_exit={:.2} m/s drift={:.4}% pq_err={:.2}%",
            telem_open.flow_cfm,
            telem_open.flow_pct_qmax,
            telem_open.delta_p_pa,
            telem_open.mean_exit_vel_ms,
            sample_open.mass_drift_pct,
            pq_open_err * 100.0
        );
        println!(
            "INTERNAL_PQ_THROTTLED: Q={:.2} CFM ({:.1}% Qmax) dP={:.1} Pa v_peak={:.2} m/s drift={:.4}% pq_err={:.2}%",
            telem_orif.flow_cfm,
            telem_orif.flow_pct_qmax,
            telem_orif.delta_p_pa,
            telem_orif.peak_exit_vel_ms,
            sample_orif.mass_drift_pct,
            pq_orif_err * 100.0
        );

        assert_eq!(sample_open.bad_cells, 0);
        assert_eq!(sample_orif.bad_cells, 0);
        assert!(
            sample_open.mass_drift_pct < 0.2,
            "Open pipe mass drift {:.4}% >= 0.2%",
            sample_open.mass_drift_pct
        );
        assert!(
            sample_orif.mass_drift_pct < 0.2,
            "Throttled pipe mass drift {:.4}% >= 0.2%",
            sample_orif.mass_drift_pct
        );
        assert!(
            telem_open.flow_pct_qmax > 75.0,
            "Open pipe flow too low: {:.1}%",
            telem_open.flow_pct_qmax
        );
        assert!(
            telem_open.delta_p_pa < 0.35 * p_max,
            "Open pipe dP too high: {:.1} Pa",
            telem_open.delta_p_pa
        );
        assert!(
            telem_orif.flow_cfm < 0.72 * telem_open.flow_cfm,
            "Orifice failed to throttle flow: Q_orif={:.2} vs Q_open={:.2}",
            telem_orif.flow_cfm,
            telem_open.flow_cfm
        );
        assert!(
            telem_orif.delta_p_pa > 2.0 * telem_open.delta_p_pa.max(1.0)
                && telem_orif.delta_p_pa > 0.30 * p_max,
            "Orifice failed to build backpressure: dP_orif={:.1} vs dP_open={:.1}",
            telem_orif.delta_p_pa,
            telem_open.delta_p_pa
        );
        assert!(
            pq_open_err < 0.08 && pq_orif_err < 0.08,
            "P-Q operating point off fan curve: open_err={:.2}% orif_err={:.2}%",
            pq_open_err * 100.0,
            pq_orif_err * 100.0
        );
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn gpu_darcy_forchheimer_linear_quadratic_and_anisotropic() {
        use crate::porous::{analytical_darcy_forchheimer_dp, PorousPreset};

        let gpu = GpuContext::new_headless_blocking().expect("GPU context");
        let (nx, ny, nz) = (64_u32, 12_u32, 12_u32);
        let sdf = vec![4.0_f32; (nx * ny * nz) as usize];
        let slab_len_cells = 20.0_f64;
        let dx_m = 0.001_f64;
        let length_m = slab_len_cells * dx_m;
        let fluid = FluidSpec::default();
        let mean_comp_slice =
            |macro_f: &[[f32; 4]], xs: std::ops::Range<u32>, comp: usize| -> f64 {
                let mut sum = 0.0_f64;
                let mut cnt = 0usize;
                for z in 0..nz {
                    for y in 0..ny {
                        for x in xs.clone() {
                            let idx = (x + nx * (y + ny * z)) as usize;
                            sum += f64::from(macro_f[idx][comp]);
                            cnt += 1;
                        }
                    }
                }
                sum / (cnt.max(1) as f64)
            };

        // 1. Linear Darcy test (F = 0)
        let mut pz_lin = PorousZone::from_preset(PorousPreset::Custom);
        pz_lin.center_lb_override = Some([31.5, 5.5, 5.5]);
        pz_lin.half_extents_lb_override = Some([9.99, 6.0, 6.0]);
        pz_lin.viscous_d = [1.5e7; 3];
        pz_lin.inertial_f = [0.0; 3];

        let cfg_lin = Lbm3dConfig {
            nx,
            ny,
            nz,
            u_phys: 1.0,
            u_lb: 0.02,
            l_phys: length_m as f32,
            char_length_lb: slab_len_cells as f32,
            z_periodic: true,
            y_periodic: true,
            turbulence: TurbulenceModel::None,
            disable_sponges: true,
            precision: StoragePrecision::F32,
            fluid: fluid.clone(),
            porous_zones: vec![pz_lin],
            ..Default::default()
        };
        let mut solver_lin = Lbm3dSolver::new(gpu.clone(), cfg_lin, &sdf).expect("linear porous");
        solver_lin
            .step_batch(2000, true)
            .expect("warmup linear porous");
        let c_u_lin = f64::from(solver_lin.config().u_phys) / f64::from(solver_lin.config().u_lb);
        let c_p_lin = fluid.density_kg_m3 * c_u_lin * c_u_lin;
        let mut dp_sum_lin = 0.0_f64;
        let mut u_sum_lin = 0.0_f64;
        for _ in 0..8 {
            solver_lin.step_batch(56, true).expect("avg linear porous");
            let mf = solver_lin.read_macro_field().expect("readback lin");
            let rho_up = mean_comp_slice(&mf, 8..14, 3);
            let rho_dn = mean_comp_slice(&mf, 50..56, 3);
            dp_sum_lin += ((rho_up - rho_dn) / 3.0) * c_p_lin;
            u_sum_lin += mean_comp_slice(&mf, 22..42, 0) * c_u_lin;
        }
        let dp_gpu_lin = dp_sum_lin / 8.0;
        let u_slab_lin = u_sum_lin / 8.0;
        let dp_ana_lin = analytical_darcy_forchheimer_dp(
            fluid.dynamic_viscosity_pa_s,
            fluid.density_kg_m3,
            1.5e7,
            0.0,
            u_slab_lin,
            length_m,
        );
        let err_lin = ((dp_gpu_lin - dp_ana_lin) / dp_ana_lin.abs().max(1e-9)).abs();
        println!(
            "POROUS_DARCY_LINEAR: dp_gpu={dp_gpu_lin:.4} Pa dp_ana={dp_ana_lin:.4} Pa u_slab={u_slab_lin:.4} m/s err={:.3}%",
            err_lin * 100.0
        );
        assert!(
            err_lin < 0.01,
            "Linear Darcy error {:.3}% >= 1%",
            err_lin * 100.0
        );

        // 2. Quadratic Forchheimer test (D = 0)
        let mut pz_quad = PorousZone::from_preset(PorousPreset::Custom);
        pz_quad.center_lb_override = Some([31.5, 5.5, 5.5]);
        pz_quad.half_extents_lb_override = Some([9.99, 6.0, 6.0]);
        pz_quad.viscous_d = [0.0; 3];
        pz_quad.inertial_f = [80.0; 3];

        let cfg_quad = Lbm3dConfig {
            nx,
            ny,
            nz,
            u_phys: 4.0,
            u_lb: 0.04,
            l_phys: length_m as f32,
            char_length_lb: slab_len_cells as f32,
            z_periodic: true,
            y_periodic: true,
            turbulence: TurbulenceModel::None,
            disable_sponges: true,
            precision: StoragePrecision::F32,
            fluid: fluid.clone(),
            porous_zones: vec![pz_quad],
            ..Default::default()
        };
        let mut solver_quad = Lbm3dSolver::new(gpu.clone(), cfg_quad, &sdf).expect("quad porous");
        solver_quad
            .step_batch(2000, true)
            .expect("warmup quad porous");
        let c_u_q = f64::from(solver_quad.config().u_phys) / f64::from(solver_quad.config().u_lb);
        let c_p_q = fluid.density_kg_m3 * c_u_q * c_u_q;
        let mut dp_sum_quad = 0.0_f64;
        let mut u_sum_quad = 0.0_f64;
        for _ in 0..8 {
            solver_quad.step_batch(56, true).expect("avg quad porous");
            let mf = solver_quad.read_macro_field().expect("readback quad");
            dp_sum_quad +=
                ((mean_comp_slice(&mf, 8..14, 3) - mean_comp_slice(&mf, 50..56, 3)) / 3.0) * c_p_q;
            u_sum_quad += mean_comp_slice(&mf, 22..42, 0) * c_u_q;
        }
        let dp_gpu_quad = dp_sum_quad / 8.0;
        let u_slab_quad = u_sum_quad / 8.0;
        let dp_ana_quad = analytical_darcy_forchheimer_dp(
            fluid.dynamic_viscosity_pa_s,
            fluid.density_kg_m3,
            0.0,
            80.0,
            u_slab_quad,
            length_m,
        );
        let err_quad = ((dp_gpu_quad - dp_ana_quad) / dp_ana_quad.abs().max(1e-9)).abs();
        println!(
            "POROUS_FORCHHEIMER_QUAD: dp_gpu={dp_gpu_quad:.4} Pa dp_ana={dp_ana_quad:.4} Pa u_slab={u_slab_quad:.4} m/s err={:.3}%",
            err_quad * 100.0
        );
        assert!(
            err_quad < 0.01,
            "Quadratic Forchheimer error {:.3}% >= 1%",
            err_quad * 100.0
        );

        // 3. 45-degree rotated anisotropic vane deflection + ultra-stiff stability check
        let mut pz_rot = PorousZone::from_preset(PorousPreset::Custom);
        pz_rot.center_lb_override = Some([31.5, 5.5, 5.5]);
        pz_rot.half_extents_lb_override = Some([9.99, 6.0, 6.0]);
        pz_rot.rotation_deg = [0.0, 0.0, 45.0];
        pz_rot.viscous_d = [5.0e4, 5.0e8, 5.0e4];
        pz_rot.inertial_f = [0.0; 3];

        let cfg_rot = Lbm3dConfig {
            nx,
            ny,
            nz,
            u_phys: 2.0,
            u_lb: 0.03,
            l_phys: length_m as f32,
            char_length_lb: slab_len_cells as f32,
            z_periodic: true,
            y_periodic: true,
            turbulence: TurbulenceModel::None,
            disable_sponges: true,
            precision: StoragePrecision::F32,
            fluid,
            porous_zones: vec![pz_rot],
            ..Default::default()
        };
        let mut solver_rot = Lbm3dSolver::new(gpu, cfg_rot, &sdf).expect("aniso porous");
        solver_rot.step_batch(500, true).expect("run aniso porous");
        let mf_rot = solver_rot.read_macro_field().expect("readback rot");
        let mut sum_ux = 0.0_f64;
        let mut sum_uy = 0.0_f64;
        for z in 0..nz {
            for y in 0..ny {
                let idx = (32 + nx * (y + ny * z)) as usize;
                sum_ux += f64::from(mf_rot[idx][0]);
                sum_uy += f64::from(mf_rot[idx][1]);
            }
        }
        let ratio = (sum_uy / sum_ux.abs().max(1e-9)).abs();
        println!("POROUS_ANISO_45_DEFLECTION: |uy/ux|={ratio:.3}");
        assert!(
            ratio > 0.20,
            "45-deg anisotropic porous vane failed to deflect flow: ratio={ratio:.3}"
        );

        // Ultra-stiff resistance stability test (D = 1e10)
        let mut pz_stiff = PorousZone::from_preset(PorousPreset::Custom);
        pz_stiff.center_lb_override = Some([31.5, 5.5, 5.5]);
        pz_stiff.half_extents_lb_override = Some([4.0, 4.0, 4.0]);
        pz_stiff.viscous_d = [1.0e10; 3];
        pz_stiff.inertial_f = [1.0e6; 3];
        solver_rot.set_porous_zones(vec![pz_stiff]);
        let s_stiff = solver_rot
            .step_and_sample_force(150)
            .expect("stiff stability");
        assert_eq!(s_stiff.bad_cells, 0, "Stiff porous media triggered NaN");
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn gpu_flux_plane_mass_conservation_and_duct_bcs() {
        use crate::probes::{
            FluxPlaneSpec, LineRakeSpec, PointProbeSpec, ProbeEvalRequest, ProbeEvaluator,
        };

        let gpu = GpuContext::new_headless_blocking().expect("GPU context");
        let (nx, ny, nz) = (64_u32, 24_u32, 24_u32);
        let mut sdf = vec![0.0_f32; (nx * ny * nz) as usize];
        for z in 0..nz {
            for y in 0..ny {
                let is_wall = y == 0 || y + 1 == ny || z == 0 || z + 1 == nz;
                let dy = (y.min(ny - 1 - y)) as f32;
                let dz = (z.min(nz - 1 - z)) as f32;
                let val = if is_wall { -1.0 } else { dy.min(dz) };
                for x in 0..nx {
                    sdf[(x + nx * (y + ny * z)) as usize] = val;
                }
            }
        }
        let duct_bc = DuctBoundaryConfig {
            inlet: DuctInletMode::MassFlow {
                mass_flow_kg_s: 0.05,
            },
            outlet: DuctOutletMode::Pressure {
                gauge_pressure_pa: 0.0,
            },
            inlet_area_m2_override: None,
            inlet_patch_bounds_lb: None,
            outlet_patch_bounds_lb: None,
        };
        let cfg = Lbm3dConfig {
            nx,
            ny,
            nz,
            u_phys: 4.0,
            u_lb: 0.05,
            l_phys: 0.11,
            char_length_lb: 22.0,
            re_override: Some(250.0),
            turbulence: TurbulenceModel::None,
            disable_sponges: true,
            precision: StoragePrecision::F32,
            duct_bc,
            ..Default::default()
        };
        let mut solver = Lbm3dSolver::new(gpu.clone(), cfg, &sdf).expect("duct solver");
        solver.step_batch(3500, true).expect("run duct");
        let stats = solver.read_stats(&sdf).expect("duct stats");
        assert_eq!(stats.bad_cells, 0, "Duct solver produced bad cells");

        let mut eval = ProbeEvaluator::new(&gpu);
        let res = eval
            .eval_batch_blocking(
                &solver,
                &ProbeEvalRequest {
                    point: Some(PointProbeSpec::default()),
                    rake: Some(LineRakeSpec::default()),
                    flux_planes: vec![
                        FluxPlaneSpec {
                            name: "Up".into(),
                            center_norm: [0.25, 0.5, 0.5],
                            normal: [1.0, 0.0, 0.0],
                            span_u: 1.0,
                            span_v: 1.0,
                        },
                        FluxPlaneSpec {
                            name: "Mid".into(),
                            center_norm: [0.50, 0.5, 0.5],
                            normal: [1.0, 0.0, 0.0],
                            span_u: 1.0,
                            span_v: 1.0,
                        },
                        FluxPlaneSpec {
                            name: "Down".into(),
                            center_norm: [0.75, 0.5, 0.5],
                            normal: [1.0, 0.0, 0.0],
                            span_u: 1.0,
                            span_v: 1.0,
                        },
                    ],
                },
            )
            .expect("probe eval");

        let m0 = res.flux_planes[0].mass_flow_kg_s;
        let m1 = res.flux_planes[1].mass_flow_kg_s;
        let m2 = res.flux_planes[2].mass_flow_kg_s;
        let drift_01 = ((m1 - m0) / m0.abs().max(1e-9)).abs() * 100.0;
        let drift_12 = ((m2 - m1) / m0.abs().max(1e-9)).abs() * 100.0;
        let target_err = ((m1 - 0.05) / 0.05).abs() * 100.0;
        println!(
            "FLUX_PLANE_DUCT: m0={m0:.5} m1={m1:.5} m2={m2:.5} drift_01={drift_01:.3}% drift_12={drift_12:.3}% target_err={target_err:.2}%"
        );
        assert!(
            drift_01 < 0.5 && drift_12 < 0.5,
            "Mass conservation drift >= 0.5%"
        );
        assert!(
            target_err < 2.0,
            "Prescribed MassFlowInlet mismatch {target_err:.2}%"
        );
        assert!(res
            .point
            .as_ref()
            .is_some_and(|p| p.in_fluid && p.speed_ms > 1.0));
        assert!(res
            .rake
            .as_ref()
            .is_some_and(|rk| rk.to_csv().lines().count() >= 32));
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn gpu_passive_scalar_boundedness_and_transport() {
        use crate::scalar::ScalarSourceMode;
        let gpu = GpuContext::new_headless_blocking().expect("GPU context");
        let (nx, ny, nz) = (64_u32, 24_u32, 24_u32);
        let sdf = vec![4.0_f32; (nx * ny * nz) as usize];
        let sc_cfg = PassiveScalarConfig {
            enabled: true,
            schmidt_number: 0.71,
            source_mode: ScalarSourceMode::InletTopHalf,
            ambient_rh_pct: 30.0,
            source_rh_pct: 90.0,
        };
        let cfg = Lbm3dConfig {
            nx,
            ny,
            nz,
            u_phys: 6.0,
            u_lb: 0.08,
            l_phys: 0.2,
            char_length_lb: 20.0,
            z_periodic: true,
            y_periodic: false,
            turbulence: TurbulenceModel::None,
            precision: StoragePrecision::F32,
            passive_scalar: sc_cfg,
            ..Default::default()
        };
        let mut solver = Lbm3dSolver::new(gpu, cfg, &sdf).expect("scalar solver");
        solver.step_batch(450, true).expect("run scalar");
        let c = solver.read_scalar_field().expect("read scalar");
        assert_eq!(c.len(), (nx * ny * nz) as usize);
        let mut c_min = f32::INFINITY;
        let mut c_max = f32::NEG_INFINITY;
        for &v in &c {
            assert!(v.is_finite(), "Passive scalar NaN");
            c_min = c_min.min(v);
            c_max = c_max.max(v);
        }
        let idx_top = (28 + nx * (18 + ny * 12)) as usize;
        let idx_bot = (28 + nx * (4 + ny * 12)) as usize;
        println!(
            "PASSIVE_SCALAR: min={c_min:.4} max={c_max:.4} top_x28={:.4} bot_x28={:.4}",
            c[idx_top], c[idx_bot]
        );
        assert!(
            c_min >= 0.0 && c_max <= 1.0,
            "Scalar out of bounds [{c_min}, {c_max}]"
        );
        assert!(c[idx_top] > 0.5 && c[idx_top] > c[idx_bot] + 0.3);
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn gpu_fluid_density_scaling_and_dual_fans() {
        let gpu = GpuContext::new_headless_blocking().expect("GPU context");
        let (nx, ny, nz) = (48_u32, 32_u32, 32_u32);
        let mut sdf = vec![0.0_f32; (nx * ny * nz) as usize];
        for z in 0..nz {
            for y in 0..ny {
                for x in 0..nx {
                    let wall = y <= 1 || y + 2 >= ny || z <= 1 || z + 2 >= nz;
                    sdf[(x + nx * (y + ny * z)) as usize] = if wall { -1.0 } else { 3.0 };
                }
            }
        }
        let fan_spec = find_fan_preset("5015").expect("5015");
        let mut intake = FanPort::new(fan_spec.clone(), [0.06, 0.5, 0.5], FlowAxis::PosX, 100.0);
        intake.role = FanPortRole::Intake;
        intake.has_suction = false;
        let mut exhaust = FanPort::new(fan_spec.clone(), [0.94, 0.5, 0.5], FlowAxis::PosX, 100.0);
        exhaust.role = FanPortRole::Exhaust;
        exhaust.has_suction = true;

        let mut water = FluidSpec::from_preset(
            crate::FluidPreset::Water,
            0.0,
            crate::SolarActivity::Nominal,
            20.0,
        );
        water.relative_humidity_pct = 100.0;

        let mut cfg = Lbm3dConfig {
            nx,
            ny,
            nz,
            u_phys: 6.0,
            u_lb: 0.06,
            l_phys: 0.14,
            char_length_lb: 28.0,
            precision: StoragePrecision::F32,
            simulation_mode: SimulationMode::InternalFlow,
            fluid: water.clone(),
            ..Default::default()
        };
        cfg.internal_flow.ports = vec![intake, exhaust];
        cfg.internal_flow.face_modes = [
            DomainWallMode::AmbientOutlet,
            DomainWallMode::AmbientOutlet,
            DomainWallMode::NoSlip,
            DomainWallMode::NoSlip,
            DomainWallMode::NoSlip,
            DomainWallMode::NoSlip,
        ];
        cfg.internal_flow.dx_phys_override = Some(0.004);

        let mut solver = Lbm3dSolver::new(gpu, cfg, &sdf).expect("water dual fan");
        let mut sample = ForceSample::default();
        let mut telem = InternalFlowTelemetry::default();
        for _ in 0..160 {
            let res = solver.step_and_update_internal_flow(15).expect("step fans");
            sample = res.0;
            telem = res.1;
        }
        println!(
            "WATER_DUAL_FANS: Q={:.2} CFM ({:.3} kg/s) p_max={:.1} Pa bad={}",
            telem.flow_cfm, telem.mass_flow_kg_s, telem.fan_p_max_pa, sample.bad_cells
        );
        assert_eq!(sample.bad_cells, 0);
        let q_single_max = fan_spec.q_max_cfm_at_pwm(100.0);
        let expected_pmax = fan_spec.p_max_pa_at_pwm_density(100.0, water.density_kg_m3);
        assert!((telem.fan_p_max_pa - expected_pmax).abs() < 1.0);
        assert!(telem.flow_cfm > 0.35 * q_single_max && telem.flow_cfm <= 1.3 * q_single_max);
        assert!(telem.mass_flow_kg_s > 0.5);
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn gpu_passive_scalar_multifan_intake_only_source() {
        use crate::scalar::ScalarSourceMode;
        let gpu = GpuContext::new_headless_blocking().expect("GPU context");
        let (nx, ny, nz) = (64_u32, 32_u32, 48_u32);
        let mut sdf = vec![0.0_f32; (nx * ny * nz) as usize];
        for z in 0..nz {
            for y in 0..ny {
                for x in 0..nx {
                    let wall = y <= 1 || y + 2 >= ny || z <= 1 || z + 2 >= nz;
                    sdf[(x + nx * (y + ny * z)) as usize] = if wall { -1.0 } else { 3.0 };
                }
            }
        }
        let fan_spec = find_fan_preset("4010").expect("4010");
        let mut intake_a = FanPort::new(fan_spec.clone(), [0.08, 0.5, 0.22], FlowAxis::PosX, 100.0);
        intake_a.role = FanPortRole::Intake;
        intake_a.size_lb_override = Some([8.0, 8.0]);
        let mut intake_b = FanPort::new(fan_spec.clone(), [0.08, 0.5, 0.78], FlowAxis::PosX, 100.0);
        intake_b.role = FanPortRole::Intake;
        intake_b.size_lb_override = Some([8.0, 8.0]);
        let mut exhaust = FanPort::new(fan_spec, [0.92, 0.5, 0.50], FlowAxis::PosX, 100.0);
        exhaust.role = FanPortRole::Exhaust;
        exhaust.size_lb_override = Some([8.0, 8.0]);

        let mut cfg = Lbm3dConfig {
            nx,
            ny,
            nz,
            u_phys: 6.0,
            u_lb: 0.06,
            l_phys: 0.2,
            char_length_lb: 28.0,
            precision: StoragePrecision::F32,
            simulation_mode: SimulationMode::InternalFlow,
            passive_scalar: PassiveScalarConfig {
                enabled: true,
                schmidt_number: 0.71,
                source_mode: ScalarSourceMode::FanPorts,
                ambient_rh_pct: 30.0,
                source_rh_pct: 90.0,
            },
            ..Default::default()
        };
        cfg.internal_flow.ports = vec![intake_a, intake_b, exhaust];
        cfg.internal_flow.face_modes = [
            DomainWallMode::AmbientOutlet,
            DomainWallMode::AmbientOutlet,
            DomainWallMode::NoSlip,
            DomainWallMode::NoSlip,
            DomainWallMode::NoSlip,
            DomainWallMode::NoSlip,
        ];
        cfg.internal_flow.dx_phys_override = Some(0.003);

        let mut solver = Lbm3dSolver::new(gpu, cfg, &sdf).expect("multifan scalar solver");
        solver
            .step_and_update_internal_flow(12)
            .expect("step multifan");
        let c = solver.read_scalar_field().expect("read scalar");

        let at = |x: u32, y: u32, z: u32| -> f32 { c[(x + nx * (y + ny * z)) as usize] };
        let c_intake_a = at(5, 16, 10);
        let c_intake_b = at(5, 16, 37);
        let c_between_intakes = at(5, 16, 24);
        let c_mid_enclosure = at(32, 16, 24);
        let c_exhaust = at(58, 16, 24);

        assert!(
            c_intake_a >= 0.99,
            "Intake A should inject c=1.0, got {c_intake_a}"
        );
        assert!(
            c_intake_b >= 0.99,
            "Intake B should inject c=1.0, got {c_intake_b}"
        );
        assert!(
            c_between_intakes < 0.05,
            "Gap between separate intakes must not be merged into source, got {c_between_intakes}"
        );
        assert!(
            c_mid_enclosure < 0.05,
            "Enclosure interior between intake and exhaust must not be forced to 1.0, got {c_mid_enclosure}"
        );
        assert!(
            c_exhaust < 0.05,
            "Exhaust fan port must not inject passive scalar, got {c_exhaust}"
        );
    }

    #[test]
    fn auto_turbulence_threshold_uses_wale_at_re_100k() {
        let mut cfg = Lbm3dConfig {
            turbulence: TurbulenceModel::Auto,
            smagorinsky_cs: 0.16,
            ..Default::default()
        };
        cfg.re_override = Some(400.0);
        assert_eq!(cfg.effective_turbulence(), TurbulenceModel::None);
        cfg.re_override = Some(100_000.0);
        assert_eq!(cfg.effective_turbulence(), TurbulenceModel::Wale);
        cfg.re_override = Some(250_000.0);
        assert_eq!(cfg.effective_turbulence(), TurbulenceModel::Wale);
        cfg.re_override = Some(350_000.0);
        assert_eq!(cfg.effective_turbulence(), TurbulenceModel::WaleWallModeled);
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn gpu_wmles_naca0012_zero_aoa_positive_drag_and_symmetry() {
        let gpu = GpuContext::new_headless_blocking().expect("GPU context");
        let (nx, ny, nz) = (384_u32, 160_u32, 4_u32);
        let chord = 96.0_f64;
        let x_le = 120.0_f64;
        let cy = 0.5 * f64::from(ny - 1);

        // Closed NACA 0012 polyline (upper TE->LE, lower LE->TE) for exact 2D signed distance
        let n_half = 80_usize;
        let half_thick = |s: f64| -> f64 {
            5.0 * 0.12
                * chord
                * (0.2969 * s.sqrt() - 0.1260 * s - 0.3516 * s * s + 0.2843 * s.powi(3)
                    - 0.1036 * s.powi(4))
        };
        let mut poly: Vec<[f64; 2]> = Vec::with_capacity(2 * n_half + 1);
        for k in 0..=n_half {
            let beta = std::f64::consts::PI * (k as f64) / (n_half as f64);
            let s = 0.5 * (1.0 - beta.cos());
            let yt = if k == n_half { 0.0 } else { half_thick(s) };
            poly.push([x_le + chord * s, cy + yt]);
        }
        for k in (1..n_half).rev() {
            let beta = std::f64::consts::PI * (k as f64) / (n_half as f64);
            let s = 0.5 * (1.0 - beta.cos());
            poly.push([x_le + chord * s, cy - half_thick(s)]);
        }

        let mut sdf = vec![0.0_f32; (nx * ny * nz) as usize];
        for y in 0..ny {
            let py = f64::from(y);
            for x in 0..nx {
                let px = f64::from(x);
                let mut min_d2 = f64::INFINITY;
                for e in 0..poly.len() {
                    let a = poly[e];
                    let b = poly[(e + 1) % poly.len()];
                    let abx = b[0] - a[0];
                    let aby = b[1] - a[1];
                    let len2 = abx * abx + aby * aby;
                    let t = if len2 > 1.0e-18 {
                        (((px - a[0]) * abx + (py - a[1]) * aby) / len2).clamp(0.0, 1.0)
                    } else {
                        0.0
                    };
                    let dx = px - (a[0] + t * abx);
                    let dy = py - (a[1] + t * aby);
                    min_d2 = min_d2.min(dx * dx + dy * dy);
                }
                let s = (px - x_le) / chord;
                let inside = (0.0..=1.0).contains(&s) && (py - cy).abs() < half_thick(s);
                let d = min_d2.sqrt() as f32;
                let val = if inside { -d } else { d };
                for z in 0..nz {
                    sdf[(x + nx * (y + ny * z)) as usize] = val;
                }
            }
        }

        let cfg = Lbm3dConfig {
            nx,
            ny,
            nz,
            u_lb: 0.06,
            re_override: Some(250_000.0),
            char_length_lb: chord as f32,
            frontal_area_lb: 0.12 * chord * f64::from(nz),
            planform_area_lb: chord * f64::from(nz),
            smagorinsky_cs: 0.14,
            turbulence: TurbulenceModel::WaleWallModeled,
            collision: CollisionModel::Cumulant,
            z_periodic: true,
            area_mode: AreaMode::Planform,
            ..Default::default()
        };
        let mut solver = Lbm3dSolver::new(gpu, cfg, &sdf).expect("wmles naca0012 solver");
        solver.step_batch(2000, false).expect("warmup");
        let mut cd_sum = 0.0;
        let mut cl_sum = 0.0;
        for _ in 0..8 {
            let s = solver.step_and_sample_force(50).expect("sample");
            assert_eq!(s.bad_cells, 0);
            cd_sum += s.cd;
            cl_sum += s.cl;
        }
        let cd = cd_sum / 8.0;
        let cl = cl_sum / 8.0;
        println!("GPU_WMLES_NACA0012_0DEG Cd={cd:.4} Cl={cl:.4}");
        assert!(
            cd > 0.005 && cd < 0.06,
            "Expected positive NACA 0012 WMLES Cd in (0.005, 0.06), got {cd:.4}"
        );
        assert!(
            cl.abs() < 0.02,
            "Expected symmetric NACA 0012 |Cl| < 0.02, got {cl:.4}"
        );
    }

    #[test]
    fn fluid_density_extrema_ignores_solid_cells_and_finds_min_max() {
        let field = [
            [0.0, 0.0, 0.0, 0.40], // solid cell (sdf < 0) — ignored
            [0.0, 0.0, 0.0, 0.96], // min valid fluid cell
            [0.0, 0.0, 0.0, 1.00], // boundary fluid cell (sdf == 0)
            [0.0, 0.0, 0.0, 1.29], // max valid fluid cell
            [0.0, 0.0, 0.0, f32::NAN],
            [0.0, 0.0, 0.0, 0.0],
        ];
        let sdf = [-0.5, 1.0, 0.0, 0.25, 0.5, 0.5];
        let extrema = fluid_density_extrema(&field, &sdf).expect("valid fluid cells");
        assert!((extrema.0 - 0.96).abs() < 1e-6);
        assert!((extrema.1 - 1.29).abs() < 1e-6);
        assert!(fluid_density_extrema(&field[..2], &sdf).is_none());
        assert!(fluid_density_extrema(&[[0.0, 0.0, 0.0, 1.0]], &[-1.0]).is_none());
    }
}
