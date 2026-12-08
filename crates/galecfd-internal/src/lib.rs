//! GaleCFD Layer-2 internal flow module: multi-fan setups, Darcy–Forchheimer porous zones,
//! duct BCs, and `InternalFlowModule` (`PhysicsModule` implementation).

pub mod module;
pub mod setup;

pub use module::InternalFlowModule;
#[cfg(not(target_arch = "wasm32"))]
pub use setup::write_internal_telemetry_csv;
pub use setup::{
    build_internal_flow_setup, build_internal_transform, format_internal_telemetry_csv,
    InternalPresetSetup,
};
