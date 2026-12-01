#[cfg(not(target_arch = "wasm32"))]
fn main() -> anyhow::Result<()> {
    aero_app::diagnostics::init_logging();
    aero_app::diagnostics::install_panic_hook();

    use clap::Parser;
    let args = aero_app::CliArgs::parse();
    aero_app::validate_cli_args(&args)?;
    if args.is_headless() {
        aero_app::run_cli(args)
    } else {
        aero_app::run_desktop_with_args(args)
    }
}

#[cfg(target_arch = "wasm32")]
fn main() {
    aero_app::wasm::run_wasm();
}
