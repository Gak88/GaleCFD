//! Pure-CPU scene tree, solver/module specifications, and `.galecfd` project serialization.

pub mod project;
pub mod scene_tree;
pub mod spec;

pub use project::{
    preset_from_code, preset_to_code, JsonVal, ProjectFile, ProjectObject, ProjectRuntimeSnapshot,
    PROJECT_FORMAT_VERSION,
};
pub use scene_tree::{
    BodyRole, ObjectTransform, SceneAssemblyBuild, SceneObject, SceneTree, SceneZoneBounds,
};
pub use spec::{
    analytical_darcy_forchheimer_dp, AreaMode, ClipBox, CollisionModel, DuctBoundaryConfig,
    DuctInletMode, DuctOutletMode, FluxPlaneSpec, GridPreset, GroundMode, LineRakeSpec,
    MultiZoneUniform, OrbitCamera, PassiveScalarConfig, PointProbeSpec, PorousPreset, PorousShape,
    PorousZone, PorousZoneGpu, ScalarSourceMode, SimulationMode, StoragePrecision, TurbulenceModel,
    MAX_POROUS_ZONES,
};
