//! GaleCFD application layer: headless CLI runner, interactive desktop wind tunnel, and WASM entry.

#[cfg(not(target_arch = "wasm32"))]
pub mod cli;
pub mod diagnostics;
pub mod i18n;
pub mod internal;
#[cfg(not(target_arch = "wasm32"))]
pub mod physics_audit;
pub mod project;
pub mod scene_tree;
pub mod ui;
#[cfg(not(target_arch = "wasm32"))]
pub mod validation;
#[cfg(target_arch = "wasm32")]
pub mod wasm;

#[cfg(not(target_arch = "wasm32"))]
pub use cli::{run_cli, validate_cli_args, CliArgs};
#[cfg(not(target_arch = "wasm32"))]
pub use ui::{run_desktop, run_desktop_with_args};
