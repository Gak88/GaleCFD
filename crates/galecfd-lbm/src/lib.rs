//! GaleCFD Layer-1 compact FP32 LBM core (`D2Q9`, `D3Q19` AA FP32, 2:1 `NestedGridSolver`, `SparseBrickLevel`, `SparseOctreeSolver`, MEM).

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
pub mod probes;
pub mod scalar;
pub mod sparse_brick;
pub mod sparse_octree;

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
pub use nested::{
    build_auto_nested_hierarchy, compute_auto_nested_bounds, estimate_wall_y_plus, AutoMeshConfig,
    AutoNestedHierarchy, NestedGridSolver, NestedLevelSpec, PlannedNestedLevel,
};
pub use porous::{
    analytical_darcy_forchheimer_dp, DuctBoundaryConfig, DuctInletMode, DuctOutletMode,
    PorousPreset, PorousShape, PorousZone, MAX_POROUS_ZONES,
};
pub use probes::{
    FluxPlaneReading, FluxPlaneSpec, LineRakePoint, LineRakeReading, LineRakeSpec,
    PointProbeReading, PointProbeSpec, ProbeEvalRequest, ProbeEvalResults, ProbeEvaluator,
};
pub use scalar::{PassiveScalarConfig, ScalarSourceMode};
pub use sparse_brick::{
    build_bvh_from_mesh, build_sparse_voxel_data_from_dense, scale_mesh_to_octree_level,
    voxelize_sparse_bricks_from_bvh, ActiveBrickSpec, SparseBrickLevel, SparseBrickLevelStats,
    SparseBrickVoxelData, BRICK_FLAG_HALO, BRICK_FLAG_NEW, SPARSE_BRICK_CELLS, SPARSE_BRICK_SIDE,
};
pub use sparse_octree::{
    AutoOctreeConfig, OctreeAdaptReport, OctreePlanSummary, SparseOctreeSolver,
};
