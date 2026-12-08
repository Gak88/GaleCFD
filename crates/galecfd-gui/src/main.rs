#[cfg(not(target_arch = "wasm32"))]
fn main() -> anyhow::Result<()> {
    galecfd_gui::diagnostics::init_logging();
    galecfd_gui::diagnostics::install_panic_hook();

    use clap::Parser;
    let args = galecfd_gui::CliArgs::parse();
    galecfd_gui::validate_cli_args(&args)?;
    if args.is_headless() {
        galecfd_gui::run_cli(args)
    } else {
        galecfd_gui::run_desktop_with_args(args)
    }
}

#[cfg(target_arch = "wasm32")]
fn main() {
    galecfd_gui::wasm::run_wasm();
}
