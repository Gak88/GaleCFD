//! Compatibility re-export of `galecfd-lbm` and `galecfd-gpu` (Layer 1).
pub use galecfd_gpu::{
    lower_grid_preset, preflight_check_with_limits, ExecutionPhase, FieldColormapHint, FieldEntry,
    FieldKey, HookMask, ModuleBenchmarkResult, ModuleCapabilities, OverlayPrimitive,
    PhaseScheduler, PhysicsModule, PipelineCache, PipelineKey, PreFlightCheck, SimulationWorld,
    VisualFieldDesc, WgslComposer,
};
pub use galecfd_lbm::d2q9 as lbm2d;
pub use galecfd_lbm::packed_f16 as lbm3d_packed;
pub use galecfd_lbm::*;
