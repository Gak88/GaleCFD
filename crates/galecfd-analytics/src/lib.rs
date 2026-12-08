//! GaleCFD Layer-2 scientific R&D analytics & design studio module (`v1.3`):
//! - Time-series statistics & stationarity verification (`analytics`)
//! - Plane-mesh surface cuts `Cp(x/c)`, `Cf(x/c)` + separation detection, `y+`, `Tw`, `h`, `Nu` (`analytics`)
//! - Boundary-layer wall-law `u+(y+)` + online incremental Welford TKE & Reynolds stresses (`analytics`)
//! - Windowed `rustfft` FFT / PSD + sub-bin parabolic Strouhal peak finder (`spectral`)
//! - ASME V&V 20-2009 2/3-grid GCI, integral conservation verifier, FIPS 180-4 SHA-256 passport (`gci`)
//! - Pure-Rust vector SVG, 300 DPI PNG, CSV/JSON, HTML/PDF & Markdown/LaTeX auto-reports (`report_gen`)
//! - 3D trilinear A/B Design Diff (`diff_view`)
//! - Parametric / AoA polar sweep engine with warm-start field transfer (`sweep`)

pub mod analytics;
pub mod diff_view;
pub mod gci;
pub mod module;
pub mod report_gen;
pub mod spectral;
pub mod sweep;

pub use analytics::{
    analyze_time_series, evaluate_surface_contour_points, extract_surface_chord_cut,
    sample_boundary_layer_rake, sample_macro_trilinear, sample_scalar_trilinear, spalding_u_plus,
    spalding_y_plus, SurfaceCutPoint, SurfaceCutResult, SurfaceCutSpec, TimeSeriesStats,
    TurbulencePointStats, WallLawPoint, WelfordTurbulenceAccumulator,
};
pub use diff_view::{compute_ab_diff, DesignDiffResult, FieldSnapshot};
pub use gci::{
    compute_domain_conservation, compute_gci_2grid, compute_gci_3grid, sha256_bytes, sha256_hex,
    ConservationBalance, GciResult, SimulationPassport,
};
pub use module::AnalyticsModule;
pub use report_gen::{
    export_csv, generate_html_report, generate_latex_report, generate_markdown_report, psd_to_json,
    render_png_300dpi, render_svg, surface_cut_to_csv, AxisScale, MarkerStyle, PlotSeries,
    PlotSpec, ReportDocument,
};
pub use spectral::{compute_psd, PsdResult, SpectralPeak, WindowKind};
#[cfg(not(target_arch = "wasm32"))]
pub use sweep::run_parametric_sweep;
pub use sweep::{
    project_warm_start_field, sweep_points_to_csv, SweepPointResult, SweepResult, SweepStopCriteria,
};

#[cfg(test)]
mod edge_case_tests {
    use super::*;

    #[test]
    fn analytics_extreme_and_malformed_inputs_never_panic() {
        // 1. Empty & NaN/Inf time series
        let st_empty = analyze_time_series(&[], 0.0, 1.0, 1.0, 1.0);
        assert_eq!(st_empty.n_samples, 0);
        assert!(!st_empty.is_stationary);
        let st_nan = analyze_time_series(
            &[
                (0.0, f64::NAN),
                (0.5, f64::INFINITY),
                (1.0, f64::NEG_INFINITY),
            ],
            0.0,
            1.0,
            1.0,
            1.0,
        );
        assert_eq!(st_nan.n_samples, 0);

        // 2. Degenerate FFT / PSD inputs
        assert!(compute_psd(&[], 0.01, WindowKind::Hann, 1.0, 10.0)
            .dominant_peak
            .is_none());
        assert!(compute_psd(&[1.0; 32], 0.0, WindowKind::Hamming, 1.0, 10.0)
            .dominant_peak
            .is_none());
        let psd_nan = compute_psd(&[f64::NAN; 32], 0.01, WindowKind::Rectangular, 0.0, 0.0);
        assert!(psd_nan.dominant_peak.is_none());

        // 3. Invalid & constant GCI inputs
        assert!(!compute_gci_3grid(0.02, 0.02, 0.04, 1.0, 1.1, 1.2).valid);
        assert!(!compute_gci_3grid(-1.0, 1.0, 2.0, 1.0, 1.1, 1.2).valid);
        let g_const = compute_gci_3grid(0.01, 0.02, 0.04, 1.5, 1.5, 1.5);
        assert!(g_const.valid && g_const.gci_fine_pct == 0.0);
        assert!(!compute_gci_2grid(0.02, 0.01, 1.0, 1.1, 2.0).valid);

        // 4. Empty / NaN / log-scale negative-value SVG & 300-DPI PNG plotting
        let bad_plot = PlotSpec {
            title: "Edge <Case> & \"Quotes\"".to_string(),
            x_scale: AxisScale::Log10,
            y_scale: AxisScale::Log10,
            series: vec![PlotSeries {
                label: "NaN/Neg".to_string(),
                x: vec![-1.0, 0.0, f64::NAN, 1.0],
                y: vec![-5.0, f64::INFINITY, 0.0, 2.0],
                y_err: Some(vec![f64::NAN, -1.0, 0.0, 0.1]),
                color: "invalid_hex".to_string(),
                dashed: true,
                marker: MarkerStyle::Diamond,
            }],
            ..Default::default()
        };
        let svg = render_svg(&bad_plot);
        assert!(svg.starts_with("<svg") && svg.contains("&lt;Case&gt;"));
        let png = render_png_300dpi(&bad_plot, 320, 220).expect("PNG handles bad data cleanly");
        assert_eq!(&png[..8], b"\x89PNG\r\n\x1a\n");

        // 5. Empty contour & NaN macro field sampling
        let cut = evaluate_surface_contour_points(
            &[],
            &[],
            &[],
            None,
            [0, 0, 0],
            &SurfaceCutSpec::default(),
        );
        assert!(cut.upper.is_empty() && cut.lower.is_empty());
        assert!(sample_macro_trilinear(&[], &[], [0, 0, 0], glam::Vec3::ZERO).is_none());

        // 6. Online Welford empty / zero-sample read
        let w = WelfordTurbulenceAccumulator::new(0);
        assert!(w.is_empty());
        assert_eq!(w.stats(0).count, 0);
    }
}
