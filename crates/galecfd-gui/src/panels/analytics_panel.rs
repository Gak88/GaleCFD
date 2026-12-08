//! Feature-gated R&D Analytics & 6-DoF Telemetry UI panel (`#[cfg(feature = "analytics")]`).
//! Displays live 6-DoF moments (`Mx, My, Mz, Cm_z, x_cp`), windowed time-series stationarity
//! (`mean ± σ`, half-window drift), and Hann-windowed `rustfft` PSD dominant Strouhal peak.

use galecfd_analytics::{analyze_time_series, compute_psd, WindowKind};
use galecfd_lbm::ForceSample;
use std::collections::VecDeque;

/// Compact collapsible R&D Analytics panel rendered when the `analytics` module is enabled.
pub fn draw_analytics_section(
    ui: &mut egui::Ui,
    history: &VecDeque<ForceSample>,
    char_length_m: f64,
    u_phys_ms: f64,
) {
    egui::CollapsingHeader::new("R&D Analytics & 6-DoF")
        .default_open(false)
        .show(ui, |ui| {
            let Some(last) = history.back() else {
                ui.weak("Run solver to populate 6-DoF moments, stationarity & FFT/PSD.");
                return;
            };

            ui.label(format!(
                "6-DoF Moments [N·m]: Mx={:+.4}, My={:+.4}, Mz={:+.4}",
                last.moment_x_nm, last.moment_y_nm, last.moment_z_nm
            ));
            ui.label(format!(
                "Cm: ({:+.4}, {:+.4}, {:+.4}) | x_cp={}",
                last.cm_x,
                last.cm_y,
                last.cm_z,
                last.x_cp_lb
                    .map_or_else(|| "—".to_string(), |x| format!("{x:.2} cells"))
            ));

            if history.len() >= 8 {
                let tail_start = history.len() / 2;
                let cd_pts: Vec<(f64, f64)> = history
                    .iter()
                    .skip(tail_start)
                    .map(|s| (s.time_s, s.cd))
                    .collect();
                let t0 = cd_pts.first().map_or(0.0, |p| p.0);
                let t1 = cd_pts.last().map_or(t0, |p| p.0);
                let stats = analyze_time_series(&cd_pts, t0, t1, 1.5, 3.0);
                let badge = if stats.is_stationary {
                    ("STATIONARY", egui::Color32::from_rgb(100, 225, 140))
                } else {
                    ("TRANSIENT", egui::Color32::from_rgb(245, 185, 85))
                };
                ui.horizontal(|ui| {
                    ui.colored_label(badge.1, badge.0);
                    ui.label(format!(
                        "Cd = {:.4} ± {:.4} (drift {:.2}%)",
                        stats.mean, stats.std_dev, stats.half_window_drift_pct
                    ));
                });

                if history.len() >= 16 {
                    let cl_sig: Vec<f64> = history.iter().skip(tail_start).map(|s| s.cl).collect();
                    let dt = (t1 - t0) / ((cl_sig.len().saturating_sub(1)).max(1) as f64);
                    if dt > 0.0 && dt.is_finite() {
                        let psd =
                            compute_psd(&cl_sig, dt, WindowKind::Hann, char_length_m, u_phys_ms);
                        if let Some(pk) = psd.dominant_peak {
                            ui.label(format!(
                                "FFT Cl Peak: f={:.2} Hz | St={} | SNR={:.1} dB",
                                pk.frequency_hz,
                                pk.strouhal
                                    .map_or_else(|| "—".to_string(), |s| format!("{s:.4}")),
                                pk.snr_db
                            ));
                        }
                    }
                }
            }
        });
}
