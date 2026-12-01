#[cfg(not(target_arch = "wasm32"))]
fn main() -> anyhow::Result<()> {
    env_logger::Builder::from_env(env_logger::Env::default().default_filter_or("info")).init();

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
