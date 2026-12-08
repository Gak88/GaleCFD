//! Windowed FFT / Power Spectral Density (`rustfft`), sub-bin parabolic peak detection,
//! and Strouhal number `St = f * L / U` analysis for unsteady aerodynamic & acoustic signals.

use rustfft::{num_complex::Complex, FftPlanner};
use std::f64::consts::PI;

/// Apodization window applied prior to FFT.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WindowKind {
    Hann,
    Hamming,
    Rectangular,
}

/// Dominant spectral peak detected in a single-sided PSD.
#[derive(Clone, Copy, Debug, Default)]
pub struct SpectralPeak {
    /// Parabolically refined peak frequency `[Hz]`.
    pub frequency_hz: f64,
    /// Peak power spectral density `[unit^2 / Hz]`.
    pub psd_linear: f64,
    /// Peak power spectral density `[dB/Hz] = 10 * log10(psd_linear)`.
    pub psd_db_hz: f64,
    /// Signal-to-noise ratio above the median spectral floor `[dB]`.
    pub snr_db: f64,
    /// Dimensionless Strouhal number `St = f * L / U` (`None` if `L <= 0` or `U <= 0`).
    pub strouhal: Option<f64>,
}

/// Complete single-sided PSD spectrum and top peaks.
#[derive(Clone, Debug, Default)]
pub struct PsdResult {
    pub sample_rate_hz: f64,
    pub n_samples: usize,
    pub freqs_hz: Vec<f64>,
    pub psd_linear: Vec<f64>,
    pub psd_db_hz: Vec<f64>,
    pub strouhal_axis: Vec<f64>,
    pub dominant_peak: Option<SpectralPeak>,
    pub top_peaks: Vec<SpectralPeak>,
}

/// Computes single-sided Power Spectral Density (Parseval-normalized, mean-detrended)
/// with Hann/Hamming/Rectangular windowing and parabolic sub-bin peak interpolation.
#[must_use]
pub fn compute_psd(
    signal: &[f64],
    dt_s: f64,
    window: WindowKind,
    char_length_m: f64,
    u_ref_ms: f64,
) -> PsdResult {
    let n = signal.len();
    if n < 8 || !dt_s.is_finite() || dt_s <= 0.0 {
        return PsdResult::default();
    }
    let fs = 1.0 / dt_s;
    let mean = signal
        .iter()
        .copied()
        .filter(|v| v.is_finite())
        .sum::<f64>()
        / (n as f64);

    let mut buffer = Vec::with_capacity(n);
    let mut win_sq_sum = 0.0_f64;
    let denom = (n - 1).max(1) as f64;
    for (i, &v) in signal.iter().enumerate() {
        let w = match window {
            WindowKind::Hann => 0.5 * (1.0 - (2.0 * PI * (i as f64) / denom).cos()),
            WindowKind::Hamming => 0.54 - 0.46 * (2.0 * PI * (i as f64) / denom).cos(),
            WindowKind::Rectangular => 1.0,
        };
        win_sq_sum += w * w;
        let x = if v.is_finite() { (v - mean) * w } else { 0.0 };
        buffer.push(Complex::new(x, 0.0));
    }

    let mut planner = FftPlanner::<f64>::new();
    let fft = planner.plan_fft_forward(n);
    fft.process(&mut buffer);

    let n_bins = n / 2 + 1;
    let norm = (fs * win_sq_sum).max(1.0e-30);
    let df = fs / (n as f64);
    let has_st = char_length_m > 0.0 && u_ref_ms > 0.0;
    let st_scale = if has_st {
        char_length_m / u_ref_ms
    } else {
        0.0
    };

    let mut freqs_hz = Vec::with_capacity(n_bins);
    let mut psd_linear = Vec::with_capacity(n_bins);
    let mut psd_db_hz = Vec::with_capacity(n_bins);
    let mut strouhal_axis = Vec::with_capacity(n_bins);

    for (k, c) in buffer.iter().take(n_bins).enumerate() {
        let f = (k as f64) * df;
        let one_sided = if k == 0 || (n.is_multiple_of(2) && k == n / 2) {
            1.0
        } else {
            2.0
        };
        let p = one_sided * c.norm_sqr() / norm;
        let p_db = 10.0 * p.max(1.0e-30).log10();
        freqs_hz.push(f);
        psd_linear.push(p);
        psd_db_hz.push(p_db);
        strouhal_axis.push(f * st_scale);
    }

    // Median noise floor across AC bins (k >= 1)
    let mut ac_sorted: Vec<f64> = psd_linear.iter().skip(1).copied().collect();
    ac_sorted.sort_by(f64::total_cmp);
    let floor_lin = ac_sorted
        .get(ac_sorted.len() / 2)
        .copied()
        .unwrap_or(1.0e-30)
        .max(1.0e-30);
    let floor_db = 10.0 * floor_lin.log10();

    // Find local maxima in AC bins (1..n_bins-1) and refine peak frequency via 3-point log-parabolic fit
    let mut peaks = Vec::new();
    for k in 1..n_bins.saturating_sub(1) {
        let p_prev = psd_linear[k - 1];
        let p_curr = psd_linear[k];
        let p_next = psd_linear[k + 1];
        if p_curr > p_prev && p_curr >= p_next && p_curr > 0.0 {
            let y0 = p_prev.max(1.0e-30).ln();
            let y1 = p_curr.max(1.0e-30).ln();
            let y2 = p_next.max(1.0e-30).ln();
            let den = y0 - 2.0 * y1 + y2;
            let delta = if den.abs() > 1.0e-12 {
                (0.5 * (y0 - y2) / den).clamp(-0.5, 0.5)
            } else {
                0.0
            };
            let f_ref = ((k as f64) + delta) * df;
            let p_db = psd_db_hz[k];
            peaks.push(SpectralPeak {
                frequency_hz: f_ref,
                psd_linear: p_curr,
                psd_db_hz: p_db,
                snr_db: p_db - floor_db,
                strouhal: has_st.then_some(f_ref * st_scale),
            });
        }
    }
    peaks.sort_by(|a, b| b.psd_linear.total_cmp(&a.psd_linear));
    peaks.truncate(5);
    let dominant_peak = peaks.first().copied();

    PsdResult {
        sample_rate_hz: fs,
        n_samples: n,
        freqs_hz,
        psd_linear,
        psd_db_hz,
        strouhal_axis,
        dominant_peak,
        top_peaks: peaks,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn psd_recovers_exact_sub_bin_strouhal_and_parseval_energy() {
        let dt = 0.002; // fs = 500 Hz
        let n = 1024;
        let f_true = 21.37; // deliberately non-integer FFT bin (bin 43.766)
        let amp = 0.8;
        let sig: Vec<f64> = (0..n)
            .map(|i| {
                let t = i as f64 * dt;
                0.15 + amp * (2.0 * PI * f_true * t).sin()
                    + 0.05 * (2.0 * PI * 3.0 * f_true * t).sin()
            })
            .collect();
        let l = 0.1;
        let u = 10.0;
        let res = compute_psd(&sig, dt, WindowKind::Hann, l, u);
        let peak = res.dominant_peak.expect("dominant peak");
        let freq_err_pct = ((peak.frequency_hz - f_true) / f_true).abs() * 100.0;
        assert!(
            freq_err_pct < 0.25,
            "Sub-bin frequency err {freq_err_pct:.4}% (got {}, expected {f_true})",
            peak.frequency_hz
        );
        assert!(peak.snr_db > 30.0, "Expected high SNR, got {}", peak.snr_db);
        let st_expected = f_true * l / u;
        let st_meas = peak.strouhal.expect("St");
        assert!(((st_meas - st_expected) / st_expected).abs() < 0.003);

        // Parseval check: integral of PSD over df must equal signal AC variance (~ amp^2/2 + 0.05^2/2)
        let df = res.sample_rate_hz / (n as f64);
        let power_psd: f64 = res.psd_linear.iter().sum::<f64>() * df;
        let power_exact = 0.5 * (amp * amp + 0.05 * 0.05);
        assert!(
            ((power_psd - power_exact) / power_exact).abs() < 0.03,
            "Parseval mismatch: psd={power_psd} vs exact={power_exact}"
        );
    }
}
