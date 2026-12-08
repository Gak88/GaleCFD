//! GaleCFD interactive desktop and WebGPU browser application (`galecfd-gui`).
//!
//! Modular UI architecture:
//! - Always available: External Wind Tunnel + 2D Lab (`panels::core_tunnel`) + Module Manager (`panels::module_manager`).
//! - Feature-gated (`#[cfg(feature = "internal")]`): Internal Cooling, multi-fan P–Q, porous zones (`panels::internal_panel`).
//! - Feature-gated (`#[cfg(feature = "transport")]`): Passive scalar, point probes, line rakes, flux planes (`panels::transport_panel`).

pub use galecfd_gpu::diagnostics;
pub mod i18n;
pub mod panels;
pub mod ui;
#[cfg(target_arch = "wasm32")]
pub mod wasm;

#[cfg(not(target_arch = "wasm32"))]
pub use galecfd_cli::{run_cli, validate_cli_args, CliArgs};
#[cfg(not(target_arch = "wasm32"))]
pub use ui::{run_desktop, run_desktop_with_args};
