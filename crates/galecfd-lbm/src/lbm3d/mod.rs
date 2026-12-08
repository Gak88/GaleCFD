//! 3D D3Q19 Lattice Boltzmann GPU solver split into cohesive submodules:
//! `config`, `boundaries`, `force_reduce`, and `solver`.

mod boundaries;
mod config;
mod force_reduce;
mod solver;
#[cfg(test)]
mod tests;

pub use config::{
    dispatch_2d_for_wgs, f32_to_f16_bits, pack_2xf16, BodyForce6Dof, ForceSample, Lbm3dConfig,
    Lbm3dStats,
};
pub use force_reduce::fluid_density_extrema;
pub use galecfd_fans::{
    DomainWallMode, FanPort, FanPortRole, FlowAxis, InternalFlowConfig, InternalFlowTelemetry,
    MAX_FAN_PORTS,
};
pub use galecfd_project::{
    AreaMode, CollisionModel, GridPreset, GroundMode, SimulationMode, StoragePrecision,
    TurbulenceModel,
};
pub use solver::{ForceInjectMode, Lbm3dSolver};
