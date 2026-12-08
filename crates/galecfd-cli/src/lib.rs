//! GaleCFD headless GPU CLI, validation suite, and physics audit runner (`galecfd-cli`).
//!
//! By architectural invariant, this crate contains **zero** GUI dependencies (`egui`, `winit`, `rfd`, `gtk`).

pub mod cli;
pub use galecfd_gpu::diagnostics;
pub mod physics_audit;
pub mod profiles;
pub mod rpc_batch;
pub mod validation;

pub use cli::{run_cli, validate_cli_args, write_telemetry_csv, CliArgs, PresetCli, SimModeCli};
pub use profiles::{
    build_auto_nested_patch, compiled_module_ids, is_supported_locale, resolve_active_modules,
    RuntimeProfile, SUPPORTED_LOCALE_CODES,
};
pub use rpc_batch::{run_batch_file, serve_rpc_worker, BatchCaseResult, BatchCaseSpec};
