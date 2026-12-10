//! Modular UI panels for GaleCFD:
//! - `core_tunnel`: always compiled (`External Wind Tunnel` + `2D Lab` + nested patch helper)
//! - `module_manager`: always compiled (Task Profile picker + live runtime Module Manager + VRAM preflight)
//! - `internal_panel`: compiled when `feature = "internal"` (`InternalFlowModule`)
//! - `transport_panel`: compiled when `feature = "transport"` (`TransportModule`)
//! - `thermal_panel`: compiled when `feature = "thermal"` (`ThermalModule`)

#[cfg(feature = "analytics")]
pub mod analytics_panel;
pub mod core_tunnel;
#[cfg(feature = "fsi")]
pub mod fsi_panel;
#[cfg(feature = "internal")]
pub mod internal_panel;
pub mod module_manager;
#[cfg(feature = "multiphase")]
pub mod multiphase_panel;
#[cfg(feature = "opt")]
pub mod opt_panel;
#[cfg(feature = "rarefied")]
pub mod rarefied_panel;
#[cfg(feature = "rotors")]
pub mod rotors_panel;
#[cfg(feature = "thermal")]
pub mod thermal_panel;
#[cfg(feature = "transport")]
pub mod transport_panel;

pub use core_tunnel::build_auto_nested_for_gui;
pub use module_manager::{
    draw_module_manager_section, draw_task_profile_strip, ModuleManagerAction, ModuleManagerState,
    ModuleRuntimeInfo, TaskProfile,
};
