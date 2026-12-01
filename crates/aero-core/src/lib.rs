//! Core Lattice Boltzmann physics engine, GPU context management, and unit conversions.

pub mod cumulant;
pub mod fans;
pub mod gpu;
pub mod lattice;
pub mod lbm2d;
pub mod lbm3d;
pub mod lbm3d_packed;
pub mod nested;

pub use fans::{
    all_fan_presets, cfm_to_lpm, cfm_to_m3h, cfm_to_m3s, fan_presets_in_category, find_fan_preset,
    m3h_to_cfm, m3s_to_cfm, mmh2o_to_pa, pa_to_mmh2o, solve_parallel_pq_operating_point,
    FanCategory, FanShape, FanSpec, LPM_PER_CFM, M3H_PER_CFM, M3S_PER_CFM, PA_PER_MMH2O,
};

pub use gpu::{GpuContext, GpuError};
pub use lattice::{
    physical_to_lattice_viscosity, reynolds_number, D2Q9_E, D2Q9_OPP, D2Q9_W, D3Q19_E, D3Q19_OPP,
    D3Q19_REFLECT_Y, D3Q19_REFLECT_Z, D3Q19_W,
};
pub use lbm2d::{Lbm2dConfig, Lbm2dSolver, Lbm2dStats};
pub use lbm3d::{
    AreaMode, CollisionModel, DomainWallMode, FanPort, FlowAxis, ForceSample, GridPreset,
    GroundMode, InternalFlowConfig, InternalFlowTelemetry, Lbm3dConfig, Lbm3dSolver, Lbm3dStats,
    SimulationMode, StoragePrecision, TurbulenceModel, MAX_FAN_PORTS,
};
pub use nested::{NestedGridSolver, NestedLevelSpec};
