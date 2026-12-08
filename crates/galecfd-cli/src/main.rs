//! Standalone zero-GUI headless server/CI/cluster binary (`galecfd-cli`).

fn main() -> anyhow::Result<()> {
    galecfd_cli::diagnostics::init_logging();
    galecfd_cli::diagnostics::install_panic_hook();

    use clap::Parser;
    let mut args = galecfd_cli::CliArgs::parse();
    // Standalone `galecfd-cli` always executes headlessly even if `--headless` was omitted.
    if !args.is_headless() {
        args.headless = true;
    }
    galecfd_cli::validate_cli_args(&args)?;
    galecfd_cli::run_cli(args)
}
