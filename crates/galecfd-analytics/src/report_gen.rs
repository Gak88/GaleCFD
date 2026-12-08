//! Publication-grade pure-Rust scientific plotter & R&D report generator:
//! - Vector SVG charts (linear & log10 axes, gridlines, legend, markers, error bars)
//! - 300 DPI RGBA PNG rasterizer (with PNG `pHYs` = 11811 px/m metadata)
//! - RFC-4180 CSV & JSON exporters
//! - Complete HTML (print-ready PDF via `@media print`), Markdown, and LaTeX report builders.

use crate::analytics::SurfaceCutResult;
use crate::gci::{ConservationBalance, GciResult, SimulationPassport};
use crate::spectral::PsdResult;
use std::fmt::Write as _;

/// Coordinate axis scaling mode.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum AxisScale {
    #[default]
    Linear,
    Log10,
}

/// Marker symbol rendered at sample points on a plot series.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum MarkerStyle {
    #[default]
    None,
    Circle,
    Square,
    Diamond,
}

/// Single curve or scatter series on a 2D scientific plot.
#[derive(Clone, Debug)]
pub struct PlotSeries {
    pub label: String,
    pub x: Vec<f64>,
    pub y: Vec<f64>,
    /// Optional symmetric vertical error bars `±err` matching `y.len()`.
    pub y_err: Option<Vec<f64>>,
    /// Hex RGB color string (e.g., `"#1f77b4"`).
    pub color: String,
    pub dashed: bool,
    pub marker: MarkerStyle,
}

/// Declarative specification of a 2D publication plot.
#[derive(Clone, Debug)]
pub struct PlotSpec {
    pub title: String,
    pub x_label: String,
    pub y_label: String,
    pub x_scale: AxisScale,
    pub y_scale: AxisScale,
    /// Invert Y axis (conventional for aerodynamic `-Cp(x/c)` pressure distributions).
    pub invert_y: bool,
    pub width: u32,
    pub height: u32,
    pub series: Vec<PlotSeries>,
}

impl Default for PlotSpec {
    fn default() -> Self {
        Self {
            title: String::new(),
            x_label: "x".to_string(),
            y_label: "y".to_string(),
            x_scale: AxisScale::Linear,
            y_scale: AxisScale::Linear,
            invert_y: false,
            width: 800,
            height: 500,
            series: Vec::new(),
        }
    }
}

fn xml_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for c in s.chars() {
        match c {
            '&' => out.push_str("&amp;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            '"' => out.push_str("&quot;"),
            _ => out.push(c),
        }
    }
    out
}

fn latex_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for c in s.chars() {
        match c {
            '_' => out.push_str("\\_"),
            '%' => out.push_str("\\%"),
            '&' => out.push_str("\\&"),
            '#' => out.push_str("\\#"),
            '$' => out.push_str("\\$"),
            _ => out.push(c),
        }
    }
    out
}

fn transform_coord(v: f64, scale: AxisScale) -> Option<f64> {
    if !v.is_finite() {
        return None;
    }
    match scale {
        AxisScale::Linear => Some(v),
        AxisScale::Log10 => (v > 0.0).then(|| v.log10()),
    }
}

fn compute_bounds(spec: &PlotSpec) -> (f64, f64, f64, f64) {
    let mut xmin = f64::INFINITY;
    let mut xmax = f64::NEG_INFINITY;
    let mut ymin = f64::INFINITY;
    let mut ymax = f64::NEG_INFINITY;
    for s in &spec.series {
        for i in 0..s.x.len().min(s.y.len()) {
            if let (Some(tx), Some(ty)) = (
                transform_coord(s.x[i], spec.x_scale),
                transform_coord(s.y[i], spec.y_scale),
            ) {
                xmin = xmin.min(tx);
                xmax = xmax.max(tx);
                ymin = ymin.min(ty);
                ymax = ymax.max(ty);
                if let Some(errs) = &s.y_err {
                    if let Some(&e) = errs.get(i) {
                        if e.is_finite() && e > 0.0 {
                            if let Some(lo) = transform_coord(s.y[i] - e, spec.y_scale) {
                                ymin = ymin.min(lo);
                            }
                            if let Some(hi) = transform_coord(s.y[i] + e, spec.y_scale) {
                                ymax = ymax.max(hi);
                            }
                        }
                    }
                }
            }
        }
    }
    if !xmin.is_finite() || !xmax.is_finite() {
        xmin = 0.0;
        xmax = 1.0;
    }
    if !ymin.is_finite() || !ymax.is_finite() {
        ymin = 0.0;
        ymax = 1.0;
    }
    if (xmax - xmin).abs() < 1.0e-12 {
        xmin -= 0.5;
        xmax += 0.5;
    }
    if (ymax - ymin).abs() < 1.0e-12 {
        ymin -= 0.5;
        ymax += 0.5;
    }
    let dx = (xmax - xmin) * 0.04;
    let dy = (ymax - ymin) * 0.06;
    (xmin - dx, xmax + dx, ymin - dy, ymax + dy)
}

fn generate_ticks(lo: f64, hi: f64, scale: AxisScale) -> Vec<(f64, String)> {
    match scale {
        AxisScale::Log10 => {
            let k0 = lo.floor() as i32;
            let k1 = hi.ceil() as i32;
            let mut out = Vec::new();
            for k in k0..=k1 {
                let tk = f64::from(k);
                if tk >= lo - 1.0e-6 && tk <= hi + 1.0e-6 {
                    out.push((tk, format!("1e{k}")));
                }
            }
            if out.len() < 2 {
                out.push((lo, format!("{:.2}", 10.0_f64.powf(lo))));
                out.push((hi, format!("{:.2}", 10.0_f64.powf(hi))));
            }
            out
        }
        AxisScale::Linear => {
            let span = (hi - lo).abs().max(1.0e-12);
            let raw_step = span / 6.0;
            let mag = 10.0_f64.powf(raw_step.log10().floor());
            let norm = raw_step / mag;
            let nice = if norm <= 1.5 {
                1.0
            } else if norm <= 3.0 {
                2.0
            } else if norm <= 7.0 {
                5.0
            } else {
                10.0
            };
            let step = nice * mag;
            let start = (lo / step).ceil() * step;
            let mut out = Vec::new();
            let mut v = start;
            for _ in 0..24 {
                if v > hi + 1.0e-9 * step {
                    break;
                }
                let clean = if v.abs() < 1.0e-11 * step { 0.0 } else { v };
                let label = if clean.abs() >= 1000.0 || (clean != 0.0 && clean.abs() < 1.0e-2) {
                    format!("{clean:.2e}")
                } else {
                    format!("{clean:.3}")
                        .trim_end_matches('0')
                        .trim_end_matches('.')
                        .to_string()
                };
                out.push((clean, label));
                v += step;
            }
            out
        }
    }
}

/// Renders a publication-quality vector SVG plot directly in pure Rust.
#[must_use]
pub fn render_svg(spec: &PlotSpec) -> String {
    let w = spec.width.max(320) as f64;
    let h = spec.height.max(220) as f64;
    let ml = 76.0;
    let mr = 28.0;
    let mt = 44.0;
    let mb = 58.0;
    let pw = (w - ml - mr).max(60.0);
    let ph = (h - mt - mb).max(60.0);

    let (xmin, xmax, ymin, ymax) = compute_bounds(spec);
    let map_x = |tx: f64| ml + ((tx - xmin) / (xmax - xmin)) * pw;
    let map_y = |ty: f64| {
        let f = (ty - ymin) / (ymax - ymin);
        if spec.invert_y {
            mt + f * ph
        } else {
            mt + (1.0 - f) * ph
        }
    };

    let mut svg = String::with_capacity(8192);
    let _ = writeln!(
        svg,
        r#"<svg xmlns="http://www.w3.org/2000/svg" width="{w:.0}" height="{h:.0}" viewBox="0 0 {w:.0} {h:.0}">"#
    );
    let _ = writeln!(
        svg,
        r##"<rect x="0" y="0" width="{w:.0}" height="{h:.0}" fill="#ffffff"/>"##
    );
    let _ = writeln!(
        svg,
        r##"<style>text{{font-family:DejaVu Sans,Arial,sans-serif;fill:#1a202c;}}.tick{{font-size:11px;fill:#4a5568;}}.axis{{font-size:13px;font-weight:600;}}.title{{font-size:15px;font-weight:700;}}.legend{{font-size:11px;}}</style>"##
    );

    // Plot area border & grid
    for (tx, lbl) in generate_ticks(xmin, xmax, spec.x_scale) {
        let sx = map_x(tx);
        let _ = writeln!(
            svg,
            r##"<line x1="{sx:.1}" y1="{mt:.1}" x2="{sx:.1}" y2="{:.1}" stroke="#e2e8f0" stroke-width="1"/>"##,
            mt + ph
        );
        let _ = writeln!(
            svg,
            r##"<text x="{sx:.1}" y="{:.1}" text-anchor="middle" class="tick">{}</text>"##,
            mt + ph + 18.0,
            xml_escape(&lbl)
        );
    }
    for (ty, lbl) in generate_ticks(ymin, ymax, spec.y_scale) {
        let sy = map_y(ty);
        let _ = writeln!(
            svg,
            r##"<line x1="{ml:.1}" y1="{sy:.1}" x2="{:.1}" y2="{sy:.1}" stroke="#e2e8f0" stroke-width="1"/>"##,
            ml + pw
        );
        let _ = writeln!(
            svg,
            r##"<text x="{:.1}" y="{:.1}" text-anchor="end" class="tick">{}</text>"##,
            ml - 8.0,
            sy + 4.0,
            xml_escape(&lbl)
        );
    }

    let _ = writeln!(
        svg,
        r##"<rect x="{ml:.1}" y="{mt:.1}" width="{pw:.1}" height="{ph:.1}" fill="none" stroke="#2d3748" stroke-width="1.4"/>"##
    );

    // Clip path for data series
    let _ = writeln!(
        svg,
        r#"<defs><clipPath id="plot-clip"><rect x="{ml:.1}" y="{mt:.1}" width="{pw:.1}" height="{ph:.1}"/></clipPath></defs>"#
    );
    let _ = writeln!(svg, r#"<g clip-path="url(#plot-clip)">"#);

    for s in &spec.series {
        let color = if s.color.is_empty() {
            "#1f77b4"
        } else {
            &s.color
        };
        let mut pts = Vec::new();
        for i in 0..s.x.len().min(s.y.len()) {
            if let (Some(tx), Some(ty)) = (
                transform_coord(s.x[i], spec.x_scale),
                transform_coord(s.y[i], spec.y_scale),
            ) {
                pts.push((map_x(tx), map_y(ty), i));
            }
        }
        if pts.len() >= 2 {
            let mut d = String::with_capacity(pts.len() * 16);
            for (k, &(sx, sy, _)) in pts.iter().enumerate() {
                if k == 0 {
                    let _ = write!(d, "M{sx:.2},{sy:.2}");
                } else {
                    let _ = write!(d, " L{sx:.2},{sy:.2}");
                }
            }
            let dash = if s.dashed {
                r#" stroke-dasharray="6,4""#
            } else {
                ""
            };
            let _ = writeln!(
                svg,
                r#"<path d="{d}" fill="none" stroke="{color}" stroke-width="2.0"{dash}/>"#
            );
        }
        if let Some(errs) = &s.y_err {
            for &(sx, _, i) in &pts {
                if let Some(&e) = errs.get(i) {
                    if e.is_finite() && e > 0.0 {
                        if let (Some(lo), Some(hi)) = (
                            transform_coord(s.y[i] - e, spec.y_scale),
                            transform_coord(s.y[i] + e, spec.y_scale),
                        ) {
                            let y0 = map_y(lo);
                            let y1 = map_y(hi);
                            let _ = writeln!(
                                svg,
                                r#"<line x1="{sx:.1}" y1="{y0:.1}" x2="{sx:.1}" y2="{y1:.1}" stroke="{color}" stroke-width="1.1"/>"#
                            );
                            let _ = writeln!(
                                svg,
                                r#"<line x1="{:.1}" y1="{y0:.1}" x2="{:.1}" y2="{y0:.1}" stroke="{color}" stroke-width="1.1"/>"#,
                                sx - 3.0,
                                sx + 3.0
                            );
                            let _ = writeln!(
                                svg,
                                r#"<line x1="{:.1}" y1="{y1:.1}" x2="{:.1}" y2="{y1:.1}" stroke="{color}" stroke-width="1.1"/>"#,
                                sx - 3.0,
                                sx + 3.0
                            );
                        }
                    }
                }
            }
        }
        match s.marker {
            MarkerStyle::None => {}
            MarkerStyle::Circle => {
                for &(sx, sy, _) in &pts {
                    let _ = writeln!(
                        svg,
                        r##"<circle cx="{sx:.1}" cy="{sy:.1}" r="3.2" fill="{color}" stroke="#ffffff" stroke-width="0.8"/>"##
                    );
                }
            }
            MarkerStyle::Square => {
                for &(sx, sy, _) in &pts {
                    let _ = writeln!(
                        svg,
                        r##"<rect x="{:.1}" y="{:.1}" width="6" height="6" fill="{color}" stroke="#ffffff" stroke-width="0.8"/>"##,
                        sx - 3.0,
                        sy - 3.0
                    );
                }
            }
            MarkerStyle::Diamond => {
                for &(sx, sy, _) in &pts {
                    let _ = writeln!(
                        svg,
                        r##"<polygon points="{sx:.1},{:.1} {:.1},{sy:.1} {sx:.1},{:.1} {:.1},{sy:.1}" fill="{color}" stroke="#ffffff" stroke-width="0.8"/>"##,
                        sy - 4.0,
                        sx + 4.0,
                        sy + 4.0,
                        sx - 4.0
                    );
                }
            }
        }
    }
    let _ = writeln!(svg, "</g>");

    // Title & axis labels
    let _ = writeln!(
        svg,
        r#"<text x="{:.1}" y="25" text-anchor="middle" class="title">{}</text>"#,
        ml + 0.5 * pw,
        xml_escape(&spec.title)
    );
    let _ = writeln!(
        svg,
        r#"<text x="{:.1}" y="{:.1}" text-anchor="middle" class="axis">{}</text>"#,
        ml + 0.5 * pw,
        h - 14.0,
        xml_escape(&spec.x_label)
    );
    let _ = writeln!(
        svg,
        r#"<text x="18" y="{:.1}" text-anchor="middle" class="axis" transform="rotate(-90 18 {:.1})">{}</text>"#,
        mt + 0.5 * ph,
        mt + 0.5 * ph,
        xml_escape(&spec.y_label)
    );

    // Legend box (top-right inside plot area)
    if !spec.series.is_empty() {
        let max_lbl = spec.series.iter().map(|s| s.label.len()).max().unwrap_or(8);
        let lw = ((max_lbl as f64) * 6.8 + 42.0).clamp(110.0, 260.0);
        let lh = (spec.series.len() as f64) * 18.0 + 12.0;
        let lx = ml + pw - lw - 10.0;
        let ly = mt + 10.0;
        let _ = writeln!(
            svg,
            r##"<rect x="{lx:.1}" y="{ly:.1}" width="{lw:.1}" height="{lh:.1}" rx="4" fill="#ffffff" fill-opacity="0.90" stroke="#cbd5e0" stroke-width="1"/>"##
        );
        for (i, s) in spec.series.iter().enumerate() {
            let row_y = ly + 16.0 + (i as f64) * 18.0;
            let color = if s.color.is_empty() {
                "#1f77b4"
            } else {
                &s.color
            };
            let dash = if s.dashed {
                r#" stroke-dasharray="5,3""#
            } else {
                ""
            };
            let _ = writeln!(
                svg,
                r#"<line x1="{:.1}" y1="{:.1}" x2="{:.1}" y2="{:.1}" stroke="{color}" stroke-width="2.2"{dash}/>"#,
                lx + 10.0,
                row_y - 4.0,
                lx + 30.0,
                row_y - 4.0
            );
            let _ = writeln!(
                svg,
                r#"<text x="{:.1}" y="{row_y:.1}" class="legend">{}</text>"#,
                lx + 36.0,
                xml_escape(&s.label)
            );
        }
    }

    let _ = writeln!(svg, "</svg>");
    svg
}

fn parse_hex_rgb(hex: &str) -> [u8; 3] {
    let s = hex.trim().trim_start_matches('#');
    if s.len() == 6 {
        if let (Ok(r), Ok(g), Ok(b)) = (
            u8::from_str_radix(&s[0..2], 16),
            u8::from_str_radix(&s[2..4], 16),
            u8::from_str_radix(&s[4..6], 16),
        ) {
            return [r, g, b];
        }
    }
    [31, 119, 180]
}

fn put_px(buf: &mut [u8], w: u32, h: u32, x: i32, y: i32, rgb: [u8; 3]) {
    if x < 0 || y < 0 || x >= w as i32 || y >= h as i32 {
        return;
    }
    let idx = ((y as u32 * w + x as u32) * 4) as usize;
    buf[idx] = rgb[0];
    buf[idx + 1] = rgb[1];
    buf[idx + 2] = rgb[2];
    buf[idx + 3] = 255;
}

#[allow(clippy::too_many_arguments)]
fn draw_line_thick(
    buf: &mut [u8],
    w: u32,
    h: u32,
    x0: f64,
    y0: f64,
    x1: f64,
    y1: f64,
    rgb: [u8; 3],
    radius: i32,
    dashed: bool,
) {
    let dx = x1 - x0;
    let dy = y1 - y0;
    let steps = dx.abs().max(dy.abs()).ceil().max(1.0) as i32;
    for i in 0..=steps {
        if dashed && ((i / 10) % 2 == 1) {
            continue;
        }
        let t = (i as f64) / (steps as f64);
        let px = (x0 + dx * t).round() as i32;
        let py = (y0 + dy * t).round() as i32;
        for oy in -radius..=radius {
            for ox in -radius..=radius {
                if ox * ox + oy * oy <= radius * radius + 1 {
                    put_px(buf, w, h, px + ox, py + oy, rgb);
                }
            }
        }
    }
}

/// Rasterizes a `PlotSpec` directly to a 300 DPI RGBA PNG byte buffer (with `pHYs = 11811 px/m`).
pub fn render_png_300dpi(
    spec: &PlotSpec,
    width_px: u32,
    height_px: u32,
) -> Result<Vec<u8>, String> {
    let w = width_px.clamp(320, 4800);
    let h = height_px.clamp(220, 3200);
    let mut rgba = vec![255_u8; (w as usize) * (h as usize) * 4];

    let ml = (f64::from(w) * 0.10).round();
    let mr = (f64::from(w) * 0.04).round();
    let mt = (f64::from(h) * 0.09).round();
    let mb = (f64::from(h) * 0.12).round();
    let pw = (f64::from(w) - ml - mr).max(60.0);
    let ph = (f64::from(h) - mt - mb).max(60.0);

    let (xmin, xmax, ymin, ymax) = compute_bounds(spec);
    let map_x = |tx: f64| ml + ((tx - xmin) / (xmax - xmin)) * pw;
    let map_y = |ty: f64| {
        let f = (ty - ymin) / (ymax - ymin);
        if spec.invert_y {
            mt + f * ph
        } else {
            mt + (1.0 - f) * ph
        }
    };

    // Gridlines
    let grid_rgb = [226, 232, 240];
    for (tx, _) in generate_ticks(xmin, xmax, spec.x_scale) {
        let sx = map_x(tx);
        draw_line_thick(&mut rgba, w, h, sx, mt, sx, mt + ph, grid_rgb, 0, false);
    }
    for (ty, _) in generate_ticks(ymin, ymax, spec.y_scale) {
        let sy = map_y(ty);
        draw_line_thick(&mut rgba, w, h, ml, sy, ml + pw, sy, grid_rgb, 0, false);
    }

    // Border frame
    let frame_rgb = [45, 55, 72];
    draw_line_thick(&mut rgba, w, h, ml, mt, ml + pw, mt, frame_rgb, 1, false);
    draw_line_thick(
        &mut rgba,
        w,
        h,
        ml,
        mt + ph,
        ml + pw,
        mt + ph,
        frame_rgb,
        1,
        false,
    );
    draw_line_thick(&mut rgba, w, h, ml, mt, ml, mt + ph, frame_rgb, 1, false);
    draw_line_thick(
        &mut rgba,
        w,
        h,
        ml + pw,
        mt,
        ml + pw,
        mt + ph,
        frame_rgb,
        1,
        false,
    );

    // Series curves & markers
    let stroke_r = ((w / 600) as i32).clamp(1, 3);
    for s in &spec.series {
        let rgb = parse_hex_rgb(&s.color);
        let mut pts = Vec::new();
        for i in 0..s.x.len().min(s.y.len()) {
            if let (Some(tx), Some(ty)) = (
                transform_coord(s.x[i], spec.x_scale),
                transform_coord(s.y[i], spec.y_scale),
            ) {
                let sx = map_x(tx).clamp(ml, ml + pw);
                let sy = map_y(ty).clamp(mt, mt + ph);
                pts.push((sx, sy));
            }
        }
        for pair in pts.windows(2) {
            draw_line_thick(
                &mut rgba, w, h, pair[0].0, pair[0].1, pair[1].0, pair[1].1, rgb, stroke_r,
                s.dashed,
            );
        }
        if s.marker != MarkerStyle::None {
            let mr_px = stroke_r + 3;
            for &(sx, sy) in &pts {
                let cx = sx.round() as i32;
                let cy = sy.round() as i32;
                for oy in -mr_px..=mr_px {
                    for ox in -mr_px..=mr_px {
                        if ox * ox + oy * oy <= mr_px * mr_px {
                            put_px(&mut rgba, w, h, cx + ox, cy + oy, rgb);
                        }
                    }
                }
            }
        }
    }

    let mut out = Vec::new();
    {
        let mut encoder = png::Encoder::new(&mut out, w, h);
        encoder.set_color(png::ColorType::Rgba);
        encoder.set_depth(png::BitDepth::Eight);
        // Exact 300 DPI = 300 / 0.0254 = 11811 pixels per meter
        encoder.set_pixel_dims(Some(png::PixelDimensions {
            xppu: 11_811,
            yppu: 11_811,
            unit: png::Unit::Meter,
        }));
        let mut writer = encoder
            .write_header()
            .map_err(|e| format!("PNG header write failed: {e}"))?;
        writer
            .write_image_data(&rgba)
            .map_err(|e| format!("PNG data write failed: {e}"))?;
    }
    Ok(out)
}

/// Exports tabular numeric columns as RFC-4180 CSV.
#[must_use]
pub fn export_csv(headers: &[&str], rows: &[Vec<f64>]) -> String {
    let mut out = String::new();
    out.push_str(&headers.join(","));
    out.push('\n');
    for row in rows {
        for (i, &val) in row.iter().enumerate() {
            if i > 0 {
                out.push(',');
            }
            if val.is_finite() {
                let _ = write!(out, "{val:.6}");
            } else {
                out.push_str("0.0");
            }
        }
        out.push('\n');
    }
    out
}

/// Exports surface cut `(upper, lower)` distributions as CSV.
#[must_use]
pub fn surface_cut_to_csv(cut: &SurfaceCutResult) -> String {
    let mut out =
        String::from("surface,x_over_c,arc_s_lb,cp,cf,tau_w_pa,y_plus,t_wall_k,h_w_m2k,nusselt\n");
    for (label, branch) in [("upper", &cut.upper), ("lower", &cut.lower)] {
        for pt in branch {
            let _ = writeln!(
                out,
                "{label},{:.6},{:.6},{:.6},{:.6},{:.6},{:.4},{},{},{}",
                pt.x_over_c,
                pt.arc_s_lb,
                pt.cp,
                pt.cf,
                pt.tau_w_pa,
                pt.y_plus,
                pt.t_wall_k.map_or_else(String::new, |v| format!("{v:.3}")),
                pt.h_w_m2k.map_or_else(String::new, |v| format!("{v:.3}")),
                pt.nusselt.map_or_else(String::new, |v| format!("{v:.4}")),
            );
        }
    }
    out
}

/// Exports a PSD spectrum to JSON without external serialization crates.
#[must_use]
pub fn psd_to_json(psd: &PsdResult) -> String {
    let mut out = String::from("{\n");
    let _ = writeln!(out, "  \"sample_rate_hz\": {:.6},", psd.sample_rate_hz);
    let _ = writeln!(out, "  \"n_samples\": {},", psd.n_samples);
    if let Some(pk) = psd.dominant_peak {
        let _ = writeln!(
            out,
            "  \"dominant_peak\": {{\"frequency_hz\": {:.6}, \"psd_db_hz\": {:.3}, \"snr_db\": {:.2}, \"strouhal\": {}}},",
            pk.frequency_hz,
            pk.psd_db_hz,
            pk.snr_db,
            pk.strouhal.map_or_else(|| "null".to_string(), |s| format!("{s:.5}"))
        );
    } else {
        out.push_str("  \"dominant_peak\": null,\n");
    }
    out.push_str("  \"bins\": [\n");
    for i in 0..psd.freqs_hz.len() {
        let comma = if i + 1 < psd.freqs_hz.len() { "," } else { "" };
        let _ = writeln!(
            out,
            "    {{\"f_hz\": {:.5}, \"st\": {:.5}, \"psd_linear\": {:.6e}, \"psd_db_hz\": {:.3}}}{comma}",
            psd.freqs_hz[i], psd.strouhal_axis[i], psd.psd_linear[i], psd.psd_db_hz[i]
        );
    }
    out.push_str("  ]\n}\n");
    out
}

/// Structured R&D engineering report ready for HTML/PDF, Markdown, and LaTeX rendering.
#[derive(Clone, Debug)]
pub struct ReportDocument {
    pub passport: SimulationPassport,
    pub key_metrics: Vec<(String, String, String)>,
    pub gci: Option<GciResult>,
    pub conservation: Option<ConservationBalance>,
    pub plots: Vec<PlotSpec>,
    pub notes: Vec<String>,
}

/// Generates a self-contained HTML report with embedded vector SVGs and `@media print` PDF layout.
#[must_use]
pub fn generate_html_report(doc: &ReportDocument) -> String {
    let p = &doc.passport;
    let mut html = String::with_capacity(16_384);
    let _ = writeln!(
        html,
        r#"<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><title>{}</title>
<style>
body{{font-family:system-ui,-apple-system,Segoe UI,Roboto,sans-serif;max-width:960px;margin:28px auto;color:#1a202c;line-height:1.5;}}
h1,h2{{border-bottom:1px solid #cbd5e0;padding-bottom:6px;}}
table{{border-collapse:collapse;width:100%;margin:14px 0;font-size:14px;}}
th,td{{border:1px solid #cbd5e0;padding:6px 10px;text-align:left;}}
th{{background:#f7fafc;}}
.hash{{font-family:monospace;font-size:12px;word-break:break-all;background:#edf2f7;padding:2px 6px;border-radius:4px;}}
.plot-card{{margin:18px 0;text-align:center;page-break-inside:avoid;}}
@media print{{body{{margin:0;max-width:none;}} .plot-card{{break-inside:avoid;}}}}
</style></head><body>"#,
        xml_escape(&p.case_title)
    );
    let _ = writeln!(html, "<h1>{}</h1>", xml_escape(&p.case_title));
    let _ = writeln!(
        html,
        "<h2>Simulation Passport (ASME V&amp;V Provenance)</h2><table>\
        <tr><th>Engine Version</th><td>{}</td><th>Grid Dimensions</th><td>{} &times; {} &times; {} (dx = {:.5} m)</td></tr>\
        <tr><th>Fluid</th><td>{} (&rho;={:.4} kg/m&sup3;, &mu;={:.3e} Pa&middot;s)</td><th>Regime</th><td>Re = {:.1}, Ma = {:.4}</td></tr>\
        <tr><th>Boundary Conditions</th><td colspan=\"3\">{}</td></tr>\
        <tr><th>Convergence</th><td colspan=\"3\">{}</td></tr>\
        <tr><th>Geometry SHA-256</th><td colspan=\"3\"><span class=\"hash\">{}</span></td></tr>\
        </table>",
        xml_escape(&p.engine_version),
        p.grid_dims[0],
        p.grid_dims[1],
        p.grid_dims[2],
        p.dx_m,
        xml_escape(&p.fluid_name),
        p.density_kg_m3,
        p.viscosity_pa_s,
        p.reynolds,
        p.mach,
        xml_escape(&p.boundary_summary),
        xml_escape(&p.convergence_summary),
        xml_escape(&p.geometry_sha256)
    );

    if !doc.key_metrics.is_empty() {
        html.push_str("<h2>Aerodynamic &amp; Engineering Metrics</h2><table><tr><th>Metric</th><th>Value</th><th>Unit / Notes</th></tr>");
        for (k, v, u) in &doc.key_metrics {
            let _ = writeln!(
                html,
                "<tr><td>{}</td><td><b>{}</b></td><td>{}</td></tr>",
                xml_escape(k),
                xml_escape(v),
                xml_escape(u)
            );
        }
        html.push_str("</table>");
    }

    if let Some(g) = doc.gci {
        let _ = writeln!(
            html,
            "<h2>ASME V&amp;V 20-2009 Grid Convergence Index (GCI)</h2><table>\
            <tr><th>r21</th><th>Observed Order p</th><th>f_extrapolated</th><th>e_a21</th><th>GCI_fine</th><th>Asymptotic Ratio</th></tr>\
            <tr><td>{:.3}</td><td>{:.3}</td><td>{:.6}</td><td>{:.3}%</td><td><b>&plusmn;{:.3}%</b></td><td>{}</td></tr>\
            </table>",
            g.r21,
            g.observed_order_p,
            g.f_extrapolated,
            g.ea21_pct,
            g.gci_fine_pct,
            g.asymptotic_ratio
                .map_or_else(|| "N/A".to_string(), |a| format!("{a:.3}"))
        );
    }

    if let Some(c) = doc.conservation {
        let _ = writeln!(
            html,
            "<h2>Integral Conservation Verification</h2><table>\
            <tr><th>Mass In [kg/s]</th><th>Mass Out [kg/s]</th><th>Mass Residual</th><th>CV Drag [N]</th><th>MEM Drag [N]</th></tr>\
            <tr><td>{:.5}</td><td>{:.5}</td><td>{:.4}%</td><td>{:.5}</td><td>{}</td></tr>\
            </table>",
            c.mass_in_kg_s,
            c.mass_out_kg_s,
            c.mass_residual_pct,
            c.cv_drag_n,
            c.mem_drag_n
                .map_or_else(|| "N/A".to_string(), |d| format!("{d:.5}"))
        );
    }

    for plot in &doc.plots {
        let _ = writeln!(html, "<div class=\"plot-card\">{}</div>", render_svg(plot));
    }
    if !doc.notes.is_empty() {
        html.push_str("<h2>Engineering Notes</h2><ul>");
        for n in &doc.notes {
            let _ = writeln!(html, "<li>{}</li>", xml_escape(n));
        }
        html.push_str("</ul>");
    }
    html.push_str("</body></html>\n");
    html
}

/// Generates a Markdown engineering summary report.
#[must_use]
pub fn generate_markdown_report(doc: &ReportDocument) -> String {
    let p = &doc.passport;
    let mut md = String::with_capacity(4096);
    let _ = writeln!(md, "# {}\n", p.case_title);
    let _ = writeln!(md, "## Simulation Passport\n");
    let _ = writeln!(md, "- **Engine:** `{}`", p.engine_version);
    let _ = writeln!(
        md,
        "- **Grid:** `{} x {} x {}`, `dx = {:.5} m`",
        p.grid_dims[0], p.grid_dims[1], p.grid_dims[2], p.dx_m
    );
    let _ = writeln!(
        md,
        "- **Fluid:** `{}` (`rho = {:.4} kg/m^3`, `mu = {:.3e} Pa*s`, `Re = {:.1}`, `Ma = {:.4}`)",
        p.fluid_name, p.density_kg_m3, p.viscosity_pa_s, p.reynolds, p.mach
    );
    let _ = writeln!(md, "- **Geometry SHA-256:** `{}`\n", p.geometry_sha256);

    if !doc.key_metrics.is_empty() {
        md.push_str("## Key Metrics\n\n| Metric | Value | Notes |\n|---|---:|---|\n");
        for (k, v, u) in &doc.key_metrics {
            let _ = writeln!(md, "| {k} | {v} | {u} |");
        }
        md.push('\n');
    }
    if let Some(g) = doc.gci {
        let _ = writeln!(
            md,
            "## ASME GCI Verification\n\n- `r21 = {:.3}`, `p = {:.3}`, `f_ext = {:.6}`, `GCI_fine = ±{:.3}%`\n",
            g.r21, g.observed_order_p, g.f_extrapolated, g.gci_fine_pct
        );
    }
    md
}

/// Generates a publication-ready LaTeX (`booktabs`) report document.
#[must_use]
pub fn generate_latex_report(doc: &ReportDocument) -> String {
    let p = &doc.passport;
    let mut tex = String::with_capacity(4096);
    tex.push_str("\\documentclass[11pt]{article}\n\\usepackage{booktabs}\n\\usepackage{graphicx}\n\\usepackage[margin=2.2cm]{geometry}\n\\begin{document}\n");
    let _ = writeln!(tex, "\\section*{{{}}}", latex_escape(&p.case_title));
    let _ = writeln!(
        tex,
        "\\noindent\\textbf{{Engine:}} {} \\quad \\textbf{{Grid:}} ${}\\times{}\\times{}$ ($\\Delta x = {:.5}\\,\\mathrm{{m}}$)\\\\\n\
         \\textbf{{Fluid:}} {} ($\\mathrm{{Re}}={:.1}$, $\\mathrm{{Ma}}={:.4}$)\\\\\n\
         \\textbf{{Geometry SHA-256:}} \\texttt{{{}}}\n",
        latex_escape(&p.engine_version),
        p.grid_dims[0],
        p.grid_dims[1],
        p.grid_dims[2],
        p.dx_m,
        latex_escape(&p.fluid_name),
        p.reynolds,
        p.mach,
        latex_escape(&p.geometry_sha256)
    );
    if !doc.key_metrics.is_empty() {
        tex.push_str("\\subsection*{Summary Metrics}\n\\begin{tabular}{llr}\n\\toprule\nMetric & Value & Notes \\\\\n\\midrule\n");
        for (k, v, u) in &doc.key_metrics {
            let _ = writeln!(
                tex,
                "{} & {} & {} \\\\",
                latex_escape(k),
                latex_escape(v),
                latex_escape(u)
            );
        }
        tex.push_str("\\bottomrule\n\\end{tabular}\n");
    }
    if let Some(g) = doc.gci {
        let _ = writeln!(
            tex,
            "\\subsection*{{ASME V\\&V 20-2009 Grid Convergence}}\nObserved order $p = {:.3}$, extrapolated $f_{{\\mathrm{{ext}}}} = {:.6}$, fine-grid uncertainty $\\mathrm{{GCI}}_{{\\mathrm{{fine}}}} = \\pm{:.3}\\%$.\n",
            g.observed_order_p, g.f_extrapolated, g.gci_fine_pct
        );
    }
    tex.push_str("\\end{document}\n");
    tex
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn svg_png_300dpi_and_reports_generate_valid_outputs() {
        let plot = PlotSpec {
            title: "NACA 0012 Cp(x/c) AoA=5 deg".to_string(),
            x_label: "x/c".to_string(),
            y_label: "Cp".to_string(),
            invert_y: true,
            series: vec![
                PlotSeries {
                    label: "Upper".to_string(),
                    x: vec![0.0, 0.1, 0.25, 0.5, 1.0],
                    y: vec![1.0, -1.4, -0.8, -0.3, 0.1],
                    y_err: Some(vec![0.02, 0.03, 0.02, 0.01, 0.01]),
                    color: "#e53e3e".to_string(),
                    dashed: false,
                    marker: MarkerStyle::Circle,
                },
                PlotSeries {
                    label: "Lower".to_string(),
                    x: vec![0.0, 0.1, 0.25, 0.5, 1.0],
                    y: vec![1.0, 0.35, 0.20, 0.10, 0.10],
                    y_err: None,
                    color: "#3182ce".to_string(),
                    dashed: true,
                    marker: MarkerStyle::Square,
                },
            ],
            ..Default::default()
        };
        let svg = render_svg(&plot);
        assert!(svg.starts_with("<svg") && svg.contains("</svg>") && svg.contains("Upper"));

        let png_bytes = render_png_300dpi(&plot, 900, 600).expect("300 DPI PNG");
        assert_eq!(&png_bytes[..8], b"\x89PNG\r\n\x1a\n");
        let decoder = png::Decoder::new(&png_bytes[..]);
        let reader = decoder.read_info().expect("decode PNG");
        let pdims = reader.info().pixel_dims.expect("pHYs chunk present");
        assert_eq!(pdims.xppu, 11_811);
        assert_eq!(pdims.yppu, 11_811);
        assert_eq!(pdims.unit, png::Unit::Meter);

        let doc = ReportDocument {
            passport: SimulationPassport {
                case_title: "NACA 0012 Verification".to_string(),
                engine_version: "GaleCFD 1.3".to_string(),
                geometry_sha256: crate::gci::sha256_hex(b"naca0012"),
                grid_dims: [192, 112, 8],
                dx_m: 0.02,
                fluid_name: "Air ISA 0 km".to_string(),
                density_kg_m3: 1.225,
                viscosity_pa_s: 1.789e-5,
                reynolds: 250_000.0,
                mach: 0.05,
                boundary_summary: "Velocity Inlet, Outflow, Z-Periodic".to_string(),
                convergence_summary: "Stationary tail drift 0.12%".to_string(),
            },
            key_metrics: vec![
                (
                    "Cl".to_string(),
                    "0.5319".to_string(),
                    "AoA=5 deg".to_string(),
                ),
                (
                    "x_cp/c".to_string(),
                    "0.2567".to_string(),
                    "Quarter-chord".to_string(),
                ),
            ],
            gci: Some(crate::gci::compute_gci_2grid(0.01, 0.02, 0.532, 0.520, 2.0)),
            conservation: None,
            plots: vec![plot],
            notes: vec!["Zero result fitting applied.".to_string()],
        };
        let html = generate_html_report(&doc);
        assert!(html.contains("@media print") && html.contains("<svg") && html.contains("0.5319"));
        let md = generate_markdown_report(&doc);
        assert!(md.contains("Simulation Passport") && md.contains("0.5319"));
        let tex = generate_latex_report(&doc);
        assert!(tex.contains("\\documentclass") && tex.contains("\\bottomrule"));
    }
}
