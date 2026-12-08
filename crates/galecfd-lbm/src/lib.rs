//! GaleCFD Layer-1 compact LBM core (`D2Q9`, `D3Q19` AA F32/F16, `PackedF16`, 2:1 `NestedGridSolver`, MEM).

pub use galecfd_atmosphere as atmosphere;
pub use galecfd_fans as fans;
pub use galecfd_fluids as fluid;
pub use galecfd_gpu as gpu;
pub use galecfd_project::spec as porous;

pub mod cumulant;
pub mod d2q9;
pub mod lattice;
pub mod lbm3d;
pub mod nested;
pub mod packed_f16;
pub mod probes;
pub mod scalar;

pub use atmosphere::{
    earth_atmosphere, AtmosphereState, FlowRegime, GasComposition, SolarActivity,
};
pub use d2q9::{Lbm2dConfig, Lbm2dSolver, Lbm2dStats};
pub use fans::{
    all_fan_presets, cfm_to_lpm, cfm_to_m3h, cfm_to_m3s, fan_presets_in_category, find_fan_preset,
    m3h_to_cfm, m3s_to_cfm, mmh2o_to_pa, pa_to_mmh2o, solve_parallel_pq_operating_point,
    solve_parallel_pq_operating_point_density, FanCategory, FanShape, FanSpec, LPM_PER_CFM,
    M3H_PER_CFM, M3S_PER_CFM, PA_PER_MMH2O,
};
pub use fluid::{FluidPreset, FluidSpec};
pub use gpu::{GpuContext, GpuError};
pub use lattice::{
    physical_to_lattice_viscosity, reynolds_number, D2Q9_E, D2Q9_OPP, D2Q9_W, D3Q19_E, D3Q19_OPP,
    D3Q19_REFLECT_Y, D3Q19_REFLECT_Z, D3Q19_W,
};
pub use lbm3d::{
    fluid_density_extrema, AreaMode, BodyForce6Dof, CollisionModel, DomainWallMode, FanPort,
    FanPortRole, FlowAxis, ForceInjectMode, ForceSample, GridPreset, GroundMode,
    InternalFlowConfig, InternalFlowTelemetry, Lbm3dConfig, Lbm3dSolver, Lbm3dStats,
    SimulationMode, StoragePrecision, TurbulenceModel, MAX_FAN_PORTS,
};
pub use nested::{compute_auto_nested_bounds, NestedGridSolver, NestedLevelSpec};
pub use porous::{
    analytical_darcy_forchheimer_dp, DuctBoundaryConfig, DuctInletMode, DuctOutletMode,
    PorousPreset, PorousShape, PorousZone, MAX_POROUS_ZONES,
};
pub use probes::{
    FluxPlaneReading, FluxPlaneSpec, LineRakePoint, LineRakeReading, LineRakeSpec,
    PointProbeReading, PointProbeSpec, ProbeEvalRequest, ProbeEvalResults, ProbeEvaluator,
};
pub use scalar::{PassiveScalarConfig, ScalarSourceMode};
