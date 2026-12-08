//! Structured runtime logging, rotating log files, crash-dump hooks, and issue diagnostic bundles.

use std::collections::VecDeque;
#[cfg(not(target_arch = "wasm32"))]
use std::fs::{self, File, OpenOptions};
#[cfg(not(target_arch = "wasm32"))]
use std::io::{BufWriter, Write};
use std::path::PathBuf;
use std::sync::{Mutex, OnceLock};

const MAX_RING_LINES: usize = 500;
pub const BUG_REPORT_URL: &str =
    "https://github.com/Gak88/GaleCFD/issues/new?template=bug_report.yml";

struct LogState {
    ring: VecDeque<String>,
    #[cfg(not(target_arch = "wasm32"))]
    file: Option<BufWriter<File>>,
    log_path: Option<PathBuf>,
    custom_filter: bool,
    max_level: log::LevelFilter,
}

struct GaleLogger {
    state: Mutex<LogState>,
}

static LOGGER: OnceLock<GaleLogger> = OnceLock::new();

#[cfg(not(target_arch = "wasm32"))]
fn resolve_log_dir() -> Option<PathBuf> {
    #[cfg(target_os = "windows")]
    {
        let base = std::env::var_os("LOCALAPPDATA")
            .map(PathBuf::from)
            .or_else(|| std::env::var_os("USERPROFILE").map(PathBuf::from))?;
        return Some(base.join("GaleCFD").join("logs"));
    }
    #[cfg(target_os = "macos")]
    {
        let home = std::env::var_os("HOME").map(PathBuf::from)?;
        return Some(home.join("Library").join("Logs").join("GaleCFD"));
    }
    #[cfg(all(not(target_os = "windows"), not(target_os = "macos")))]
    {
        if let Some(state_home) = std::env::var_os("XDG_STATE_HOME").filter(|v| !v.is_empty()) {
            return Some(PathBuf::from(state_home).join("galecfd"));
        }
        let home = std::env::var_os("HOME").map(PathBuf::from)?;
        Some(home.join(".local").join("state").join("galecfd"))
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn parse_rust_log() -> (log::LevelFilter, bool) {
    match std::env::var("RUST_LOG") {
        Ok(val) if !val.trim().is_empty() => {
            let lower = val.trim().to_ascii_lowercase();
            let lvl = if lower.contains("trace") {
                log::LevelFilter::Trace
            } else if lower.contains("debug") {
                log::LevelFilter::Debug
            } else if lower.contains("info") {
                log::LevelFilter::Info
            } else if lower.contains("warn") {
                log::LevelFilter::Warn
            } else if lower.contains("error") {
                log::LevelFilter::Error
            } else if lower.contains("off") {
                log::LevelFilter::Off
            } else {
                log::LevelFilter::Info
            };
            (lvl, true)
        }
        _ => (log::LevelFilter::Info, false),
    }
}

#[cfg(target_arch = "wasm32")]
fn parse_rust_log() -> (log::LevelFilter, bool) {
    (log::LevelFilter::Info, false)
}

#[cfg(not(target_arch = "wasm32"))]
fn open_rotating_log_file() -> (Option<BufWriter<File>>, Option<PathBuf>) {
    let Some(dir) = resolve_log_dir() else {
        return (None, None);
    };
    if fs::create_dir_all(&dir).is_err() {
        return (None, None);
    }
    let current = dir.join("galecfd.log");
    let prev = dir.join("galecfd.prev.log");
    if current.exists() {
        let _ = fs::remove_file(&prev);
        let _ = fs::rename(&current, &prev);
    }
    match OpenOptions::new()
        .create(true)
        .write(true)
        .truncate(true)
        .open(&current)
    {
        Ok(f) => (Some(BufWriter::new(f)), Some(current)),
        Err(_) => (None, None),
    }
}

fn should_record(
    target: &str,
    level: log::Level,
    max_level: log::LevelFilter,
    custom: bool,
) -> bool {
    let Some(lvl_filter) = max_level.to_level() else {
        return false;
    };
    if level > lvl_filter {
        return false;
    }
    if custom || level <= log::Level::Warn {
        return true;
    }
    target.starts_with("aero_") || target.starts_with("galecfd")
}

fn push_ring(ring: &mut VecDeque<String>, line: String) {
    if ring.len() >= MAX_RING_LINES {
        ring.pop_front();
    }
    ring.push_back(line);
}

#[cfg(not(target_arch = "wasm32"))]
fn unix_seconds_now() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

impl log::Log for GaleLogger {
    fn enabled(&self, metadata: &log::Metadata<'_>) -> bool {
        let Ok(guard) = self.state.lock() else {
            return true;
        };
        should_record(
            metadata.target(),
            metadata.level(),
            guard.max_level,
            guard.custom_filter,
        )
    }

    fn log(&self, record: &log::Record<'_>) {
        if !self.enabled(record.metadata()) {
            return;
        }
        let line = format!(
            "[{:5} {}] {}",
            record.level(),
            record.target(),
            record.args()
        );

        if let Ok(mut guard) = self.state.lock() {
            push_ring(&mut guard.ring, line.clone());
            #[cfg(not(target_arch = "wasm32"))]
            {
                if let Some(file) = guard.file.as_mut() {
                    let _ = writeln!(file, "{line}");
                    let _ = file.flush();
                }
            }
        }

        #[cfg(not(target_arch = "wasm32"))]
        {
            eprintln!("{line}");
        }
        #[cfg(target_arch = "wasm32")]
        {
            let js_msg = wasm_bindgen::JsValue::from_str(&line);
            match record.level() {
                log::Level::Error => web_sys::console::error_1(&js_msg),
                log::Level::Warn => web_sys::console::warn_1(&js_msg),
                _ => web_sys::console::log_1(&js_msg),
            }
        }
    }

    fn flush(&self) {
        #[cfg(not(target_arch = "wasm32"))]
        if let Ok(mut guard) = self.state.lock() {
            if let Some(file) = guard.file.as_mut() {
                let _ = file.flush();
            }
        }
    }
}

/// Initializes global process logging to stderr/console, an in-memory ring buffer, and a rotating log file on desktop targets.
pub fn init_logging() {
    let (max_level, custom_filter) = parse_rust_log();
    let logger = LOGGER.get_or_init(|| {
        #[cfg(not(target_arch = "wasm32"))]
        let (file, log_path) = open_rotating_log_file();
        #[cfg(target_arch = "wasm32")]
        let log_path = None;

        GaleLogger {
            state: Mutex::new(LogState {
                ring: VecDeque::with_capacity(MAX_RING_LINES),
                #[cfg(not(target_arch = "wasm32"))]
                file,
                log_path,
                custom_filter,
                max_level,
            }),
        }
    });

    let _ = log::set_logger(logger);
    log::set_max_level(max_level);
    log::info!(
        "GaleCFD v{} logging initialized ({}/{})",
        env!("CARGO_PKG_VERSION"),
        std::env::consts::OS,
        std::env::consts::ARCH
    );
}

/// Installs a panic hook on desktop targets that writes a crash report with backtrace and recent logs.
#[cfg(not(target_arch = "wasm32"))]
pub fn install_panic_hook() {
    let prev_hook = std::panic::take_hook();
    std::panic::set_hook(Box::new(move |info| {
        let loc = info
            .location()
            .map(|l| format!("{}:{}:{}", l.file(), l.line(), l.column()))
            .unwrap_or_else(|| "unknown location".to_string());
        let msg = if let Some(s) = info.payload().downcast_ref::<&str>() {
            (*s).to_string()
        } else if let Some(s) = info.payload().downcast_ref::<String>() {
            s.clone()
        } else {
            "Non-string panic payload".to_string()
        };
        let bt = std::backtrace::Backtrace::force_capture();
        let recent = recent_logs(150);

        let crash_report = format!(
            "=== GaleCFD Crash Report ===\n\
             Version: {}\n\
             OS/Arch: {}/{}\n\
             Location: {}\n\
             Message: {}\n\n\
             === Recent Logs ===\n{}\n\n\
             === Backtrace ===\n{}\n",
            env!("CARGO_PKG_VERSION"),
            std::env::consts::OS,
            std::env::consts::ARCH,
            loc,
            msg,
            recent,
            bt
        );

        let crash_path = resolve_log_dir().and_then(|dir| {
            fs::create_dir_all(&dir).ok()?;
            let p = dir.join(format!("crash-{}.log", unix_seconds_now()));
            fs::write(&p, crash_report.as_bytes()).ok()?;
            Some(p)
        });

        eprintln!("\n[GaleCFD FATAL ERROR] {msg} (at {loc})");
        if let Some(p) = &crash_path {
            eprintln!("Crash report saved to: {}", p.display());
        }
        eprintln!("Please attach that file when reporting the issue: {BUG_REPORT_URL}\n");

        prev_hook(info);
    }));
}

/// Returns the active log file path on desktop systems (`None` in WebGPU/WASM or if filesystem logging is unavailable).
#[must_use]
pub fn log_file_path() -> Option<PathBuf> {
    let logged = LOGGER
        .get()
        .and_then(|l| l.state.lock().ok().and_then(|g| g.log_path.clone()));
    #[cfg(not(target_arch = "wasm32"))]
    {
        logged.or_else(|| resolve_log_dir().map(|d| d.join("galecfd.log")))
    }
    #[cfg(target_arch = "wasm32")]
    {
        logged
    }
}

/// Returns up to `max_lines` most recent log lines captured during this session.
#[must_use]
pub fn recent_logs(max_lines: usize) -> String {
    let Some(logger) = LOGGER.get() else {
        return String::new();
    };
    let Ok(guard) = logger.state.lock() else {
        return String::new();
    };
    let take = max_lines.min(guard.ring.len());
    let skip = guard.ring.len().saturating_sub(take);
    guard
        .ring
        .iter()
        .skip(skip)
        .cloned()
        .collect::<Vec<_>>()
        .join("\n")
}

/// Builds a Markdown diagnostic bundle suitable for attaching to a GitHub issue.
#[must_use]
pub fn build_diagnostics_report(gpu_summary: &str, sim_summary: &str) -> String {
    let log_path_str = log_file_path()
        .map(|p| p.display().to_string())
        .unwrap_or_else(|| "In-memory / Browser Console".to_string());
    let logs = recent_logs(200);
    format!(
        "# GaleCFD Diagnostic Report\n\n\
         - **Version:** `{}`\n\
         - **Platform:** `{}/{}`\n\
         - **Log file:** `{}`\n\
         - **GPU:** {}\n\
         - **Simulation:** {}\n\n\
         ## Recent Logs\n```text\n{}\n```\n",
        env!("CARGO_PKG_VERSION"),
        std::env::consts::OS,
        std::env::consts::ARCH,
        log_path_str,
        gpu_summary,
        sim_summary,
        if logs.is_empty() {
            "(no log lines captured yet)"
        } else {
            &logs
        }
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ring_buffer_caps_lines_and_formats_report() {
        let mut ring = VecDeque::with_capacity(MAX_RING_LINES);
        for i in 0..(MAX_RING_LINES + 25) {
            push_ring(&mut ring, format!("line {i}"));
        }
        assert_eq!(ring.len(), MAX_RING_LINES);
        assert_eq!(ring.front().map(String::as_str), Some("line 25"));

        let report = build_diagnostics_report("TestGPU (Vulkan)", "NACA 0012 Default");
        assert!(report.contains("GaleCFD Diagnostic Report"));
        assert!(report.contains("TestGPU (Vulkan)"));
        assert!(report.contains("NACA 0012 Default"));
        assert!(should_record(
            "galecfd_gpu::context",
            log::Level::Info,
            log::LevelFilter::Info,
            false
        ));
        assert!(!should_record(
            "wgpu_hal::vulkan",
            log::Level::Info,
            log::LevelFilter::Info,
            false
        ));
        assert!(should_record(
            "wgpu_hal::vulkan",
            log::Level::Warn,
            log::LevelFilter::Info,
            false
        ));
    }
}
