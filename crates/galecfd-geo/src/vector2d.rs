//! Pure-Rust, zero-panic, WASM-safe 2D CAD vector importer (`.dxf` and `.svg`),
//! 2D LBM rasterization, and watertight Eberly hole-bridging ear-clipping 3D extrusion.

use crate::{GeoError, Mesh};
use std::collections::HashMap;
use std::f64::consts::{PI, TAU};

const MAX_VECTOR_FILE_BYTES: usize = 64 * 1024 * 1024;
const MAX_CONTOURS: usize = 4_096;
const MAX_POINTS_TOTAL: usize = 500_000;
const MAX_GROUP_DEPTH: usize = 128;
const MAX_COORD_ABS: f64 = 1.0e12;

/// A closed 2D polygonal contour in meters (right-handed XY, `+Y` up).
#[derive(Clone, Debug)]
pub struct Contour2D {
    pub points: Vec<[f64; 2]>,
}

impl Contour2D {
    /// Signed shoelace area (`> 0` for counter-clockwise, `< 0` for clockwise).
    #[must_use]
    pub fn signed_area(&self) -> f64 {
        if self.points.len() < 3 {
            return 0.0;
        }
        let mut sum = 0.0_f64;
        let n = self.points.len();
        for i in 0..n {
            let a = self.points[i];
            let b = self.points[(i + 1) % n];
            sum += a[0] * b[1] - b[0] * a[1];
        }
        0.5 * sum
    }

    /// Even-odd ray-cast containment test for a 2D query point.
    #[must_use]
    pub fn contains_point(&self, p: [f64; 2]) -> bool {
        let n = self.points.len();
        if n < 3 {
            return false;
        }
        let mut inside = false;
        let mut j = n - 1;
        for i in 0..n {
            let a = self.points[i];
            let b = self.points[j];
            if ((a[1] > p[1]) != (b[1] > p[1]))
                && (p[0] < (b[0] - a[0]) * (p[1] - a[1]) / (b[1] - a[1]) + a[0])
            {
                inside = !inside;
            }
            j = i;
        }
        inside
    }
}

/// Collection of closed 2D CAD contours with bounding box in meters (`+Y` up).
#[derive(Clone, Debug)]
pub struct Vector2D {
    pub name: String,
    pub contours: Vec<Contour2D>,
    pub bounds_min: [f64; 2],
    pub bounds_max: [f64; 2],
}

impl Vector2D {
    #[must_use]
    pub fn extent(&self) -> [f64; 2] {
        [
            (self.bounds_max[0] - self.bounds_min[0]).max(0.0),
            (self.bounds_max[1] - self.bounds_min[1]).max(0.0),
        ]
    }

    /// Even-odd point-in-solid test across all contours (holes automatically subtract).
    #[must_use]
    pub fn contains_solid(&self, p: [f64; 2]) -> bool {
        let mut inside = false;
        for c in &self.contours {
            if c.contains_point(p) {
                inside = !inside;
            }
        }
        inside
    }

    /// Rasterizes the 2D CAD cross-section into an `nx × ny` solid mask (`0` fluid, `1` solid)
    /// for `Lbm2dSolver`, matching the 3D wind-tunnel AoA pitch sign (`+aoa_deg` pitches `-X` up).
    /// Returns `(mask, char_length_lb)`.
    #[must_use]
    pub fn rasterize_2d(
        &self,
        nx: u32,
        ny: u32,
        aoa_deg: f32,
        target_frac_y: f32,
        center_frac_x: f32,
    ) -> (Vec<u32>, f32) {
        let nx = nx.max(16);
        let ny = ny.max(16);
        let mut mask = vec![0_u32; (nx as usize) * (ny as usize)];
        if self.contours.is_empty() {
            return (mask, 8.0);
        }

        let center_raw = [
            0.5 * (self.bounds_min[0] + self.bounds_max[0]),
            0.5 * (self.bounds_min[1] + self.bounds_max[1]),
        ];
        let aoa = if aoa_deg.is_finite() {
            (f64::from(aoa_deg.clamp(-89.9, 89.9))).to_radians()
        } else {
            0.0
        };
        let (sin_a, cos_a) = aoa.sin_cos();

        // Rotate all contours around raw center (+AoA raises -X leading edge toward +Y).
        let mut rot_contours: Vec<Vec<[f64; 2]>> = Vec::with_capacity(self.contours.len());
        let mut rmin = [f64::INFINITY, f64::INFINITY];
        let mut rmax = [f64::NEG_INFINITY, f64::NEG_INFINITY];
        for c in &self.contours {
            let mut pts = Vec::with_capacity(c.points.len());
            for &p in &c.points {
                let dx = p[0] - center_raw[0];
                let dy = p[1] - center_raw[1];
                let rx = dx * cos_a + dy * sin_a;
                let ry = -dx * sin_a + dy * cos_a;
                rmin[0] = rmin[0].min(rx);
                rmin[1] = rmin[1].min(ry);
                rmax[0] = rmax[0].max(rx);
                rmax[1] = rmax[1].max(ry);
                pts.push([rx, ry]);
            }
            rot_contours.push(pts);
        }

        let w_raw = (rmax[0] - rmin[0]).max(1.0e-12);
        let h_raw = (rmax[1] - rmin[1]).max(1.0e-12);
        let target_h = f64::from(target_frac_y.clamp(0.05, 0.75)) * f64::from(ny);
        let max_w = 0.22 * f64::from(nx);
        let scale = (target_h / h_raw).min(max_w / w_raw);

        let rcx = 0.5 * (rmin[0] + rmax[0]);
        let rcy = 0.5 * (rmin[1] + rmax[1]);
        let cx_lb = f64::from(center_frac_x.clamp(0.15, 0.75)) * f64::from(nx);
        let cy_lb = 0.5 * f64::from(ny - 1);

        let min_x_lb = (rmin[0] - rcx) * scale + cx_lb;
        let max_x_lb = (rmax[0] - rcx) * scale + cx_lb;
        let min_y_lb = (rmin[1] - rcy) * scale + cy_lb;
        let max_y_lb = (rmax[1] - rcy) * scale + cy_lb;

        let x0 = (min_x_lb.floor() as i32 - 1).clamp(4, nx as i32 - 8);
        let x1 = (max_x_lb.ceil() as i32 + 1).clamp(4, nx as i32 - 8);
        let y0 = (min_y_lb.floor() as i32 - 1).clamp(3, ny as i32 - 4);
        let y1 = (max_y_lb.ceil() as i32 + 1).clamp(3, ny as i32 - 4);

        // Precompute transformed polygon vertices in lattice space for fast parity raycast.
        let lb_contours: Vec<Contour2D> = rot_contours
            .into_iter()
            .map(|pts| Contour2D {
                points: pts
                    .into_iter()
                    .map(|p| [(p[0] - rcx) * scale + cx_lb, (p[1] - rcy) * scale + cy_lb])
                    .collect(),
            })
            .collect();

        for y in y0..=y1 {
            for x in x0..=x1 {
                // Slightly off-integer Y avoids exact horizontal vertex hits during parity test.
                let query = [f64::from(x), f64::from(y) + 1.37e-4];
                let mut inside = false;
                for c in &lb_contours {
                    if c.contains_point(query) {
                        inside = !inside;
                    }
                }
                if inside {
                    let idx = (x as u32 + nx * y as u32) as usize;
                    mask[idx] = 1;
                }
            }
        }

        let char_len = ((w_raw * scale).max(h_raw * scale)).clamp(4.0, f64::from(ny) * 0.8) as f32;
        (mask, char_len)
    }

    /// Extrudes the 2D profile (with arbitrary islands and holes) along `Z` by `depth_m`
    /// into a watertight 3D manifold `Mesh` using Eberly hole-bridging and ear clipping.
    pub fn extrude_to_mesh(&self, depth_m: f32) -> Result<Mesh, GeoError> {
        if !depth_m.is_finite() || depth_m <= 0.0 || depth_m > 1000.0 {
            return Err(GeoError::InvalidFormat(format!(
                "Extrude depth must be finite and in (0, 1000] m, got {depth_m}"
            )));
        }
        if self.contours.is_empty() {
            return Err(GeoError::EmptyMesh);
        }

        // Clean each contour and compute area magnitude for nesting & hierarchy resolution.
        let mut clean_loops: Vec<Vec<[f64; 2]>> = Vec::new();
        for c in &self.contours {
            let cleaned = deduplicate_ring(&c.points);
            if cleaned.len() >= 3 && signed_area_pts(&cleaned).abs() > 1.0e-18 {
                clean_loops.push(cleaned);
            }
        }
        if clean_loops.is_empty() {
            return Err(GeoError::EmptyMesh);
        }

        let areas: Vec<f64> = clean_loops
            .iter()
            .map(|pts| signed_area_pts(pts).abs())
            .collect();
        let n_loops = clean_loops.len();

        // Determine nesting depth and immediate parent of each contour.
        let mut parents: Vec<Option<usize>> = vec![None; n_loops];
        let mut depths: Vec<usize> = vec![0; n_loops];
        for i in 0..n_loops {
            let probe = clean_loops[i][0];
            let mut enclosing: Vec<usize> = Vec::new();
            for j in 0..n_loops {
                if i == j || areas[j] <= areas[i] {
                    continue;
                }
                if point_in_poly_pts(&clean_loops[j], probe) {
                    enclosing.push(j);
                }
            }
            depths[i] = enclosing.len();
            if !enclosing.is_empty() {
                enclosing.sort_by(|&a, &b| areas[a].total_cmp(&areas[b]));
                parents[i] = Some(enclosing[0]);
            }
        }

        // Orient outer shells (even depth) CCW (`area > 0`) and holes (odd depth) CW (`area < 0`).
        for (i, pts) in clean_loops.iter_mut().enumerate() {
            let area = signed_area_pts(pts);
            let want_ccw = depths[i].is_multiple_of(2);
            if (want_ccw && area < 0.0) || (!want_ccw && area > 0.0) {
                pts.reverse();
            }
        }

        let hz = 0.5 * f64::from(depth_m);
        let z_front = hz as f32;
        let z_back = (-hz) as f32;

        let mut raw_tris: Vec<[[f32; 3]; 3]> = Vec::new();

        // Group each outer contour with its direct holes (depth == parent.depth + 1).
        for i in 0..n_loops {
            if !depths[i].is_multiple_of(2) {
                continue;
            }
            let outer = &clean_loops[i];
            let holes: Vec<&Vec<[f64; 2]>> = (0..n_loops)
                .filter(|&h| parents[h] == Some(i) && depths[h] == depths[i] + 1)
                .map(|h| &clean_loops[h])
                .collect();

            let merged = bridge_holes_eberly(outer, &holes);
            let tris_2d = triangulate_ear_clip(&merged);

            for [p0, p1, p2] in tris_2d {
                let a = [p0[0] as f32, p0[1] as f32, z_front];
                let b = [p1[0] as f32, p1[1] as f32, z_front];
                let c = [p2[0] as f32, p2[1] as f32, z_front];
                raw_tris.push([a, b, c]);

                let ab = [p0[0] as f32, p0[1] as f32, z_back];
                let bb = [p1[0] as f32, p1[1] as f32, z_back];
                let cb = [p2[0] as f32, p2[1] as f32, z_back];
                raw_tris.push([ab, cb, bb]);
            }
        }

        // Sidewalls on ALL oriented contours (CCW outer + CW holes both give outward normals!).
        for loop_pts in &clean_loops {
            let m = loop_pts.len();
            for k in 0..m {
                let p0 = loop_pts[k];
                let p1 = loop_pts[(k + 1) % m];
                let p0b = [p0[0] as f32, p0[1] as f32, z_back];
                let p1b = [p1[0] as f32, p1[1] as f32, z_back];
                let p1f = [p1[0] as f32, p1[1] as f32, z_front];
                let p0f = [p0[0] as f32, p0[1] as f32, z_front];
                raw_tris.push([p0b, p1b, p1f]);
                raw_tris.push([p0b, p1f, p0f]);
            }
        }

        Mesh::from_triangles(self.name.clone(), &raw_tris)
    }
}

/// Dispatches `.dxf` vs `.svg` by filename extension or file signature, returning Err never panicking.
pub fn load_vector2d_bytes(bytes: &[u8], name: &str) -> Result<Vector2D, GeoError> {
    if bytes.is_empty() {
        return Err(GeoError::InvalidFormat(format!(
            "Empty 2D vector buffer `{name}`"
        )));
    }
    if bytes.len() > MAX_VECTOR_FILE_BYTES {
        return Err(GeoError::InvalidFormat(format!(
            "2D vector buffer `{name}` exceeds 64 MiB limit"
        )));
    }
    let lower = name.to_ascii_lowercase();
    if lower.ends_with(".svg") || lower.ends_with(".svgz") {
        if lower.ends_with(".svgz") {
            return Err(GeoError::InvalidFormat(
                "Compressed .svgz is not supported; save as plain .svg".to_string(),
            ));
        }
        return parse_svg_bytes(bytes, name);
    }
    if lower.ends_with(".dxf") {
        return parse_dxf_bytes(bytes, name);
    }
    // Sniff UTF-8 header if extension was generic
    let head = std::str::from_utf8(&bytes[..bytes.len().min(512)]).unwrap_or("");
    let head_trim = head.trim_start_matches('\u{feff}').trim_start();
    if head_trim.starts_with('<') && (head_trim.contains("<svg") || head_trim.starts_with("<?xml"))
    {
        parse_svg_bytes(bytes, name)
    } else {
        parse_dxf_bytes(bytes, name)
    }
}

#[cfg(not(target_arch = "wasm32"))]
pub fn load_vector2d_file(path: &std::path::Path) -> Result<Vector2D, GeoError> {
    let meta = std::fs::metadata(path).map_err(|e| GeoError::Io(e.to_string()))?;
    if meta.len() > MAX_VECTOR_FILE_BYTES as u64 {
        return Err(GeoError::InvalidFormat(format!(
            "File `{}` exceeds 64 MiB limit",
            path.display()
        )));
    }
    let bytes = std::fs::read(path).map_err(|e| GeoError::Io(e.to_string()))?;
    let name = path
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("drawing");
    load_vector2d_bytes(&bytes, name)
}

// ---------------------------------------------------------------------------
// ASCII DXF Parser (R12 – R2018)
// ---------------------------------------------------------------------------

pub fn parse_dxf_bytes(bytes: &[u8], name: &str) -> Result<Vector2D, GeoError> {
    if bytes.is_empty() {
        return Err(GeoError::InvalidFormat(format!("Empty DXF `{name}`")));
    }
    if bytes.len() > MAX_VECTOR_FILE_BYTES {
        return Err(GeoError::InvalidFormat("DXF file too large".to_string()));
    }
    if bytes.starts_with(b"AutoCAD Binary DXF") {
        return Err(GeoError::InvalidFormat(
            "Binary DXF is not supported; export ASCII DXF (R12-R2018)".to_string(),
        ));
    }
    let text = std::str::from_utf8(bytes)
        .map_err(|_| GeoError::InvalidFormat(format!("DXF `{name}` is not valid UTF-8 ASCII")))?;
    let text = text.trim_start_matches('\u{feff}');

    let mut lines = text.lines();
    let mut pairs: Vec<(i32, &str)> = Vec::new();
    while let (Some(c_line), Some(v_line)) = (lines.next(), lines.next()) {
        let code_str = c_line.trim();
        if code_str.is_empty() {
            continue;
        }
        let Ok(code) = code_str.parse::<i32>() else {
            return Err(GeoError::InvalidFormat(format!(
                "Invalid DXF group code `{code_str}` in `{name}`"
            )));
        };
        pairs.push((code, v_line.trim()));
        if pairs.len() > 2_000_000 {
            return Err(GeoError::InvalidFormat(
                "DXF exceeds group-pair limit".to_string(),
            ));
        }
    }
    if pairs.is_empty() {
        return Err(GeoError::EmptyMesh);
    }

    // Read $INSUNITS from HEADER if present
    let mut insunits: Option<i32> = None;
    let mut in_header = false;
    let mut expect_insunits_val = false;
    for i in 0..pairs.len() {
        let (code, val) = pairs[i];
        if code == 0 && val.eq_ignore_ascii_case("SECTION") {
            if let Some(&(2, sec_name)) = pairs.get(i + 1) {
                in_header = sec_name.eq_ignore_ascii_case("HEADER");
            }
            continue;
        }
        if code == 0 && val.eq_ignore_ascii_case("ENDSEC") {
            in_header = false;
            expect_insunits_val = false;
            continue;
        }
        if in_header {
            if code == 9 && val.eq_ignore_ascii_case("$INSUNITS") {
                expect_insunits_val = true;
            } else if expect_insunits_val {
                if code == 70 {
                    insunits = val.parse::<i32>().ok();
                    expect_insunits_val = false;
                } else if code == 9 {
                    expect_insunits_val = val.eq_ignore_ascii_case("$INSUNITS");
                }
            }
        }
    }

    // Locate ENTITIES slice (or parse directly if headerless entity list)
    let has_sections = pairs
        .iter()
        .any(|&(c, v)| c == 0 && v.eq_ignore_ascii_case("SECTION"));
    let entity_pairs: &[(_, _)] = if has_sections {
        let mut start = None;
        let mut end = pairs.len();
        for i in 0..pairs.len() {
            if pairs[i].0 == 0
                && pairs[i].1.eq_ignore_ascii_case("SECTION")
                && pairs
                    .get(i + 1)
                    .is_some_and(|&(c, v)| c == 2 && v.eq_ignore_ascii_case("ENTITIES"))
            {
                start = Some(i + 2);
            } else if start.is_some()
                && pairs[i].0 == 0
                && (pairs[i].1.eq_ignore_ascii_case("ENDSEC")
                    || pairs[i].1.eq_ignore_ascii_case("EOF"))
            {
                end = i;
                break;
            }
        }
        if let Some(s) = start {
            &pairs[s..end]
        } else {
            &pairs
        }
    } else {
        &pairs
    };

    let mut closed_contours: Vec<Contour2D> = Vec::new();
    let mut open_polylines: Vec<Vec<[f64; 2]>> = Vec::new();

    let mut idx = 0usize;
    while idx < entity_pairs.len() {
        if entity_pairs[idx].0 != 0 {
            idx += 1;
            continue;
        }
        let ent = entity_pairs[idx].1;
        idx += 1;

        if ent.eq_ignore_ascii_case("POLYLINE") {
            let mut flags = 0_i32;
            while idx < entity_pairs.len() && entity_pairs[idx].0 != 0 {
                if entity_pairs[idx].0 == 70 {
                    flags = entity_pairs[idx].1.parse::<i32>().unwrap_or(0);
                }
                idx += 1;
            }
            let mut verts: Vec<([f64; 2], f64)> = Vec::new();
            while idx < entity_pairs.len() {
                let (c, v) = entity_pairs[idx];
                if c == 0 && v.eq_ignore_ascii_case("SEQEND") {
                    idx += 1;
                    while idx < entity_pairs.len() && entity_pairs[idx].0 != 0 {
                        idx += 1;
                    }
                    break;
                }
                if c == 0 && v.eq_ignore_ascii_case("VERTEX") {
                    idx += 1;
                    let mut x = None;
                    let mut y = None;
                    let mut bulge = 0.0_f64;
                    while idx < entity_pairs.len() && entity_pairs[idx].0 != 0 {
                        let (vc, vv) = entity_pairs[idx];
                        match vc {
                            10 => x = parse_finite_f64(vv),
                            20 => y = parse_finite_f64(vv),
                            42 => bulge = parse_finite_f64(vv).unwrap_or(0.0),
                            _ => {}
                        }
                        idx += 1;
                    }
                    if let (Some(px), Some(py)) = (x, y) {
                        verts.push(([px, py], bulge));
                    }
                    continue;
                }
                if c == 0 && !v.eq_ignore_ascii_case("VERTEX") {
                    break;
                }
                idx += 1;
            }
            push_dxf_poly_verts(
                &verts,
                (flags & 1) != 0,
                &mut closed_contours,
                &mut open_polylines,
            );
            continue;
        }

        // Gather all attribute pairs up to next group-0 entity
        let start = idx;
        while idx < entity_pairs.len() && entity_pairs[idx].0 != 0 {
            idx += 1;
        }
        let attrs = &entity_pairs[start..idx];

        if ent.eq_ignore_ascii_case("LINE") {
            let (mut x0, mut y0, mut x1, mut y1) = (None, None, None, None);
            for &(c, v) in attrs {
                match c {
                    10 => x0 = parse_finite_f64(v),
                    20 => y0 = parse_finite_f64(v),
                    11 => x1 = parse_finite_f64(v),
                    21 => y1 = parse_finite_f64(v),
                    _ => {}
                }
            }
            if let (Some(a), Some(b), Some(c), Some(d)) = (x0, y0, x1, y1) {
                open_polylines.push(vec![[a, b], [c, d]]);
            }
        } else if ent.eq_ignore_ascii_case("LWPOLYLINE") {
            let mut flags = 0_i32;
            let mut verts: Vec<([f64; 2], f64)> = Vec::new();
            let mut cur_x: Option<f64> = None;
            let mut cur_y: Option<f64> = None;
            let mut cur_b: f64 = 0.0;
            for &(c, v) in attrs {
                match c {
                    70 => flags = v.parse::<i32>().unwrap_or(0),
                    10 => {
                        if let (Some(px), Some(py)) = (cur_x.take(), cur_y.take()) {
                            verts.push(([px, py], cur_b));
                        }
                        cur_x = parse_finite_f64(v);
                        cur_y = None;
                        cur_b = 0.0;
                    }
                    20 => cur_y = parse_finite_f64(v),
                    42 => cur_b = parse_finite_f64(v).unwrap_or(0.0),
                    _ => {}
                }
            }
            if let (Some(px), Some(py)) = (cur_x, cur_y) {
                verts.push(([px, py], cur_b));
            }
            push_dxf_poly_verts(
                &verts,
                (flags & 1) != 0,
                &mut closed_contours,
                &mut open_polylines,
            );
        } else if ent.eq_ignore_ascii_case("CIRCLE") {
            let (mut cx, mut cy, mut r) = (None, None, None);
            for &(c, v) in attrs {
                match c {
                    10 => cx = parse_finite_f64(v),
                    20 => cy = parse_finite_f64(v),
                    40 => r = parse_finite_f64(v),
                    _ => {}
                }
            }
            if let (Some(cx), Some(cy), Some(r)) = (cx, cy, r) {
                if r > 1.0e-12 {
                    let n = 64;
                    let mut pts = Vec::with_capacity(n);
                    for k in 0..n {
                        let a = TAU * (k as f64) / (n as f64);
                        pts.push([cx + r * a.cos(), cy + r * a.sin()]);
                    }
                    closed_contours.push(Contour2D { points: pts });
                }
            }
        } else if ent.eq_ignore_ascii_case("ARC") {
            let (mut cx, mut cy, mut r, mut a0, mut a1) = (None, None, None, None, None);
            for &(c, v) in attrs {
                match c {
                    10 => cx = parse_finite_f64(v),
                    20 => cy = parse_finite_f64(v),
                    40 => r = parse_finite_f64(v),
                    50 => a0 = parse_finite_f64(v),
                    51 => a1 = parse_finite_f64(v),
                    _ => {}
                }
            }
            if let (Some(cx), Some(cy), Some(r), Some(start_d), Some(end_d)) = (cx, cy, r, a0, a1) {
                if r > 1.0e-12 {
                    let mut sweep = (end_d - start_d).rem_euclid(360.0);
                    if sweep <= 1.0e-6 {
                        sweep = 360.0;
                    }
                    let n = ((sweep / 5.0).ceil() as usize).clamp(4, 96);
                    let start_r = start_d.to_radians();
                    let sweep_r = sweep.to_radians();
                    let mut pts = Vec::with_capacity(n + 1);
                    for k in 0..=n {
                        let a = start_r + sweep_r * (k as f64) / (n as f64);
                        pts.push([cx + r * a.cos(), cy + r * a.sin()]);
                    }
                    if (sweep - 360.0).abs() < 1.0e-4 {
                        pts.pop();
                        closed_contours.push(Contour2D { points: pts });
                    } else {
                        open_polylines.push(pts);
                    }
                }
            }
        } else if ent.eq_ignore_ascii_case("ELLIPSE") {
            let (mut cx, mut cy) = (None, None);
            let (mut mx, mut my) = (None, None);
            let mut ratio = 1.0_f64;
            let mut p0 = 0.0_f64;
            let mut p1 = TAU;
            for &(c, v) in attrs {
                match c {
                    10 => cx = parse_finite_f64(v),
                    20 => cy = parse_finite_f64(v),
                    11 => mx = parse_finite_f64(v),
                    21 => my = parse_finite_f64(v),
                    40 => ratio = parse_finite_f64(v).unwrap_or(1.0).clamp(1.0e-6, 1.0e6),
                    41 => p0 = parse_finite_f64(v).unwrap_or(0.0),
                    42 => p1 = parse_finite_f64(v).unwrap_or(TAU),
                    _ => {}
                }
            }
            if let (Some(cx), Some(cy), Some(mx), Some(my)) = (cx, cy, mx, my) {
                let maj_len = mx.hypot(my);
                if maj_len > 1.0e-12 {
                    let min_x = -my * ratio;
                    let min_y = mx * ratio;
                    let mut span = (p1 - p0).rem_euclid(TAU);
                    if span <= 1.0e-6 || (p1 - p0).abs() >= TAU - 1.0e-4 {
                        span = TAU;
                    }
                    let n = ((span.to_degrees() / 5.0).ceil() as usize).clamp(16, 96);
                    let mut pts = Vec::with_capacity(n + 1);
                    for k in 0..=n {
                        let t = p0 + span * (k as f64) / (n as f64);
                        pts.push([
                            cx + mx * t.cos() + min_x * t.sin(),
                            cy + my * t.cos() + min_y * t.sin(),
                        ]);
                    }
                    if (span - TAU).abs() < 1.0e-4 {
                        pts.pop();
                        closed_contours.push(Contour2D { points: pts });
                    } else {
                        open_polylines.push(pts);
                    }
                }
            }
        } else if ent.eq_ignore_ascii_case("SPLINE") {
            let mut flags = 0_i32;
            let mut degree = 3_usize;
            let mut knots: Vec<f64> = Vec::new();
            let mut ctrl_pts: Vec<[f64; 2]> = Vec::new();
            let mut fit_pts: Vec<[f64; 2]> = Vec::new();
            let mut weights: Vec<f64> = Vec::new();
            let mut cx: Option<f64> = None;
            let mut cy: Option<f64> = None;
            let mut fx: Option<f64> = None;
            let mut fy: Option<f64> = None;
            for &(c, v) in attrs {
                match c {
                    70 => flags = v.parse::<i32>().unwrap_or(0),
                    71 => degree = v.parse::<usize>().unwrap_or(3).clamp(1, 7),
                    40 => {
                        if let Some(k) = parse_finite_f64(v) {
                            knots.push(k);
                        }
                    }
                    41 => {
                        if let Some(w) = parse_finite_f64(v) {
                            weights.push(w.max(1.0e-6));
                        }
                    }
                    10 => {
                        if let (Some(px), Some(py)) = (cx.take(), cy.take()) {
                            ctrl_pts.push([px, py]);
                        }
                        cx = parse_finite_f64(v);
                        cy = None;
                    }
                    20 => cy = parse_finite_f64(v),
                    11 => {
                        if let (Some(px), Some(py)) = (fx.take(), fy.take()) {
                            fit_pts.push([px, py]);
                        }
                        fx = parse_finite_f64(v);
                        fy = None;
                    }
                    21 => fy = parse_finite_f64(v),
                    _ => {}
                }
            }
            if let (Some(px), Some(py)) = (cx, cy) {
                ctrl_pts.push([px, py]);
            }
            if let (Some(px), Some(py)) = (fx, fy) {
                fit_pts.push([px, py]);
            }

            let sampled = if ctrl_pts.len() > degree && knots.len() > ctrl_pts.len() + degree {
                sample_nurbs_spline(&ctrl_pts, &knots, &weights, degree, 64)
            } else if fit_pts.len() >= 2 {
                fit_pts
            } else {
                ctrl_pts
            };
            if sampled.len() >= 2 {
                if (flags & 1) != 0 {
                    closed_contours.push(Contour2D { points: sampled });
                } else {
                    open_polylines.push(sampled);
                }
            }
        }
    }

    let mut all_contours = stitch_and_finalize_contours(closed_contours, open_polylines)?;
    let raw_scale = match insunits {
        Some(1) => Some(0.0254),
        Some(2) => Some(0.3048),
        Some(4) => Some(0.001),
        Some(5) => Some(0.01),
        Some(6) => Some(1.0),
        _ => None,
    };
    normalize_units_and_validate(&mut all_contours, raw_scale, false, name)
}

fn push_dxf_poly_verts(
    verts: &[([f64; 2], f64)],
    closed: bool,
    closed_contours: &mut Vec<Contour2D>,
    open_polylines: &mut Vec<Vec<[f64; 2]>>,
) {
    if verts.len() < 2 {
        return;
    }
    let mut pts = Vec::with_capacity(verts.len() * 2);
    let seg_count = if closed { verts.len() } else { verts.len() - 1 };
    for i in 0..seg_count {
        let (p0, bulge) = verts[i];
        let (p1, _) = verts[(i + 1) % verts.len()];
        if i == 0 {
            pts.push(p0);
        }
        if bulge.abs() > 1.0e-5 && bulge.is_finite() {
            tessellate_bulge(p0, p1, bulge, &mut pts);
        } else if !closed || i + 1 < seg_count {
            pts.push(p1);
        }
    }
    if pts.len() >= 2 {
        if closed && pts.len() >= 3 {
            closed_contours.push(Contour2D { points: pts });
        } else {
            open_polylines.push(pts);
        }
    }
}

fn tessellate_bulge(p0: [f64; 2], p1: [f64; 2], bulge: f64, out: &mut Vec<[f64; 2]>) {
    let dx = p1[0] - p0[0];
    let dy = p1[1] - p0[1];
    let chord = dx.hypot(dy);
    if chord < 1.0e-12 {
        return;
    }
    let theta = 4.0 * bulge.atan();
    let half_t = 0.5 * theta;
    let tan_half = half_t.tan();
    if !tan_half.is_finite() || tan_half.abs() < 1.0e-9 {
        out.push(p1);
        return;
    }
    let cot_half = 1.0 / tan_half;
    let mx = 0.5 * (p0[0] + p1[0]);
    let my = 0.5 * (p0[1] + p1[1]);
    let nx = -dy / chord;
    let ny = dx / chord;
    let offset = 0.5 * chord * cot_half;
    let cx = mx + offset * nx;
    let cy = my + offset * ny;
    let r = (p0[0] - cx).hypot(p0[1] - cy);
    let a0 = (p0[1] - cy).atan2(p0[0] - cx);
    let n_seg = ((theta.abs().to_degrees() / 7.5).ceil() as usize).clamp(4, 48);
    for k in 1..=n_seg {
        let a = a0 + theta * (k as f64) / (n_seg as f64);
        out.push([cx + r * a.cos(), cy + r * a.sin()]);
    }
}

fn sample_nurbs_spline(
    ctrl: &[[f64; 2]],
    knots: &[f64],
    weights: &[f64],
    degree: usize,
    samples: usize,
) -> Vec<[f64; 2]> {
    let n_ctrl = ctrl.len();
    if n_ctrl <= degree || knots.len() < n_ctrl + degree + 1 {
        return ctrl.to_vec();
    }
    let t_min = knots[degree];
    let t_max = knots[n_ctrl];
    if !t_min.is_finite() || !t_max.is_finite() || t_max <= t_min {
        return ctrl.to_vec();
    }
    let has_weights = weights.len() == n_ctrl;
    let mut out = Vec::with_capacity(samples + 1);
    for s in 0..=samples {
        let mut t = t_min + (t_max - t_min) * (s as f64) / (samples as f64);
        if s == samples {
            t = t_max - 1.0e-12 * (t_max - t_min).max(1.0);
        }
        let mut span = degree;
        for j in degree..n_ctrl {
            if t >= knots[j] && t < knots[j + 1] {
                span = j;
                break;
            }
        }
        // Evaluate degree basis functions at t using Cox-de Boor
        let mut basis = vec![0.0_f64; degree + 1];
        basis[0] = 1.0;
        for d in 1..=degree {
            let mut saved = 0.0_f64;
            for r in 0..d {
                let left = t - knots[span + 1 - d + r];
                let right = knots[span + 1 + r] - t;
                let denom = right + left;
                let temp = if denom.abs() > 1.0e-15 {
                    basis[r] / denom
                } else {
                    0.0
                };
                basis[r] = saved + right * temp;
                saved = left * temp;
            }
            basis[d] = saved;
        }
        let mut num_x = 0.0_f64;
        let mut num_y = 0.0_f64;
        let mut den = 0.0_f64;
        for (k, &bk) in basis.iter().enumerate() {
            let ci = span.saturating_sub(degree) + k;
            if let Some(&pt) = ctrl.get(ci) {
                let w = if has_weights { weights[ci] } else { 1.0 };
                let bw = bk * w;
                num_x += bw * pt[0];
                num_y += bw * pt[1];
                den += bw;
            }
        }
        if den.abs() > 1.0e-15 {
            out.push([num_x / den, num_y / den]);
        }
    }
    out
}

// ---------------------------------------------------------------------------
// Pure-Rust SVG Parser
// ---------------------------------------------------------------------------

pub fn parse_svg_bytes(bytes: &[u8], name: &str) -> Result<Vector2D, GeoError> {
    if bytes.is_empty() {
        return Err(GeoError::InvalidFormat(format!("Empty SVG `{name}`")));
    }
    if bytes.len() > MAX_VECTOR_FILE_BYTES {
        return Err(GeoError::InvalidFormat("SVG file too large".to_string()));
    }
    let text = std::str::from_utf8(bytes)
        .map_err(|_| GeoError::InvalidFormat(format!("SVG `{name}` is not valid UTF-8")))?;
    let text = text.trim_start_matches('\u{feff}');

    let mut stack: Vec<[f64; 6]> = vec![[1.0, 0.0, 0.0, 1.0, 0.0, 0.0]];
    let mut ignored_depth = 0usize;
    let mut scale_to_m: Option<f64> = None;

    let mut closed_contours: Vec<Contour2D> = Vec::new();
    let mut open_polylines: Vec<Vec<[f64; 2]>> = Vec::new();

    let mut pos = 0usize;
    let bytes_s = text.as_bytes();
    while pos < bytes_s.len() {
        let Some(rel_lt) = text[pos..].find('<') else {
            break;
        };
        pos += rel_lt;

        if text[pos..].starts_with("<!--") {
            pos = match text[pos + 4..].find("-->") {
                Some(end) => pos + 4 + end + 3,
                None => break,
            };
            continue;
        }
        if text[pos..].starts_with("<?") {
            pos = match text[pos + 2..].find("?>") {
                Some(end) => pos + 2 + end + 2,
                None => break,
            };
            continue;
        }
        if text[pos..].starts_with("<!") {
            pos = match text[pos + 2..].find('>') {
                Some(end) => pos + 2 + end + 1,
                None => break,
            };
            continue;
        }

        let Some(tag_end_rel) = find_tag_end(&text[pos..]) else {
            break;
        };
        let raw_tag = &text[pos + 1..pos + tag_end_rel];
        pos += tag_end_rel + 1;

        let trimmed = raw_tag.trim();
        if trimmed.is_empty() {
            continue;
        }

        if let Some(rest) = trimmed.strip_prefix('/') {
            let tag_name = rest
                .split_whitespace()
                .next()
                .unwrap_or("")
                .to_ascii_lowercase();
            let base = tag_name.rsplit(':').next().unwrap_or(&tag_name);
            if matches!(
                base,
                "defs" | "clippath" | "mask" | "symbol" | "pattern" | "style" | "script"
            ) {
                ignored_depth = ignored_depth.saturating_sub(1);
            } else if (base == "g" || base == "svg") && stack.len() > 1 {
                stack.pop();
            }
            continue;
        }

        let self_closing = trimmed.ends_with('/');
        let inner = trimmed.trim_end_matches('/').trim();
        let mut split_idx = inner.len();
        for (i, ch) in inner.char_indices() {
            if ch.is_whitespace() {
                split_idx = i;
                break;
            }
        }
        let raw_name = &inner[..split_idx];
        let tag_name = raw_name
            .rsplit(':')
            .next()
            .unwrap_or(raw_name)
            .to_ascii_lowercase();
        let attr_str = inner[split_idx..].trim();

        if matches!(
            tag_name.as_str(),
            "defs" | "clippath" | "mask" | "symbol" | "pattern" | "style" | "script"
        ) {
            if !self_closing {
                ignored_depth += 1;
            }
            continue;
        }
        if ignored_depth > 0 {
            continue;
        }

        let attrs = parse_svg_attrs(attr_str);
        let cur_mat = *stack.last().unwrap_or(&[1.0, 0.0, 0.0, 1.0, 0.0, 0.0]);
        let elem_mat = if let Some(tf) = attrs.get("transform") {
            mat_mul(cur_mat, parse_svg_transform(tf))
        } else {
            cur_mat
        };

        match tag_name.as_str() {
            "svg" => {
                if scale_to_m.is_none() {
                    scale_to_m = compute_svg_scale_m(&attrs);
                }
                if !self_closing && stack.len() < MAX_GROUP_DEPTH {
                    stack.push(elem_mat);
                }
            }
            "g" => {
                if !self_closing && stack.len() < MAX_GROUP_DEPTH {
                    stack.push(elem_mat);
                }
            }
            "path" => {
                if let Some(d) = attrs.get("d") {
                    parse_svg_path_d(d, elem_mat, &mut closed_contours, &mut open_polylines);
                }
            }
            "polygon" => {
                if let Some(pstr) = attrs.get("points") {
                    let pts = parse_svg_points(pstr, elem_mat);
                    if pts.len() >= 3 {
                        closed_contours.push(Contour2D { points: pts });
                    }
                }
            }
            "polyline" => {
                if let Some(pstr) = attrs.get("points") {
                    let pts = parse_svg_points(pstr, elem_mat);
                    if pts.len() >= 2 {
                        open_polylines.push(pts);
                    }
                }
            }
            "rect" => {
                let x = attrs.get("x").and_then(|s| parse_svg_len(s)).unwrap_or(0.0);
                let y = attrs.get("y").and_then(|s| parse_svg_len(s)).unwrap_or(0.0);
                let w = attrs
                    .get("width")
                    .and_then(|s| parse_svg_len(s))
                    .unwrap_or(0.0);
                let h = attrs
                    .get("height")
                    .and_then(|s| parse_svg_len(s))
                    .unwrap_or(0.0);
                if w > 1.0e-12 && h > 1.0e-12 {
                    let rx_raw = attrs.get("rx").and_then(|s| parse_svg_len(s));
                    let ry_raw = attrs.get("ry").and_then(|s| parse_svg_len(s));
                    let rx = rx_raw.or(ry_raw).unwrap_or(0.0).clamp(0.0, 0.5 * w);
                    let ry = ry_raw.or(rx_raw).unwrap_or(0.0).clamp(0.0, 0.5 * h);
                    let pts = build_rounded_rect_pts(x, y, w, h, rx, ry, elem_mat);
                    closed_contours.push(Contour2D { points: pts });
                }
            }
            "circle" => {
                let cx = attrs
                    .get("cx")
                    .and_then(|s| parse_svg_len(s))
                    .unwrap_or(0.0);
                let cy = attrs
                    .get("cy")
                    .and_then(|s| parse_svg_len(s))
                    .unwrap_or(0.0);
                let r = attrs.get("r").and_then(|s| parse_svg_len(s)).unwrap_or(0.0);
                if r > 1.0e-12 {
                    let n = 48;
                    let mut pts = Vec::with_capacity(n);
                    for k in 0..n {
                        let a = TAU * (k as f64) / (n as f64);
                        pts.push(apply_mat(elem_mat, cx + r * a.cos(), cy + r * a.sin()));
                    }
                    closed_contours.push(Contour2D { points: pts });
                }
            }
            "ellipse" => {
                let cx = attrs
                    .get("cx")
                    .and_then(|s| parse_svg_len(s))
                    .unwrap_or(0.0);
                let cy = attrs
                    .get("cy")
                    .and_then(|s| parse_svg_len(s))
                    .unwrap_or(0.0);
                let rx = attrs
                    .get("rx")
                    .and_then(|s| parse_svg_len(s))
                    .unwrap_or(0.0);
                let ry = attrs
                    .get("ry")
                    .and_then(|s| parse_svg_len(s))
                    .unwrap_or(0.0);
                if rx > 1.0e-12 && ry > 1.0e-12 {
                    let n = 48;
                    let mut pts = Vec::with_capacity(n);
                    for k in 0..n {
                        let a = TAU * (k as f64) / (n as f64);
                        pts.push(apply_mat(elem_mat, cx + rx * a.cos(), cy + ry * a.sin()));
                    }
                    closed_contours.push(Contour2D { points: pts });
                }
            }
            _ => {}
        }

        if closed_contours.len() + open_polylines.len() > MAX_CONTOURS * 4 {
            break;
        }
    }

    let mut all_contours = stitch_and_finalize_contours(closed_contours, open_polylines)?;
    normalize_units_and_validate(&mut all_contours, scale_to_m, true, name)
}

fn find_tag_end(s: &str) -> Option<usize> {
    let mut quote: Option<u8> = None;
    for (i, b) in s.bytes().enumerate() {
        match quote {
            Some(q) => {
                if b == q {
                    quote = None;
                }
            }
            None => {
                if b == b'"' || b == b'\'' {
                    quote = Some(b);
                } else if b == b'>' {
                    return Some(i);
                }
            }
        }
    }
    None
}

fn parse_svg_attrs(s: &str) -> HashMap<String, String> {
    let mut map = HashMap::new();
    let b = s.as_bytes();
    let mut i = 0usize;
    while i < b.len() {
        while i < b.len() && b[i].is_ascii_whitespace() {
            i += 1;
        }
        let key_start = i;
        while i < b.len() && !b[i].is_ascii_whitespace() && b[i] != b'=' {
            i += 1;
        }
        if key_start == i {
            i += 1;
            continue;
        }
        let key = s[key_start..i].to_ascii_lowercase();
        while i < b.len() && b[i].is_ascii_whitespace() {
            i += 1;
        }
        if i >= b.len() || b[i] != b'=' {
            continue;
        }
        i += 1;
        while i < b.len() && b[i].is_ascii_whitespace() {
            i += 1;
        }
        if i >= b.len() {
            break;
        }
        let val = if b[i] == b'"' || b[i] == b'\'' {
            let q = b[i];
            i += 1;
            let vstart = i;
            while i < b.len() && b[i] != q {
                i += 1;
            }
            let vend = i;
            if i < b.len() {
                i += 1;
            }
            &s[vstart..vend]
        } else {
            let vstart = i;
            while i < b.len() && !b[i].is_ascii_whitespace() {
                i += 1;
            }
            &s[vstart..i]
        };
        map.insert(key, val.to_string());
    }
    map
}

fn parse_svg_len_with_unit(raw: &str) -> Option<(f64, Option<&'static str>)> {
    let t = raw.trim();
    if t.is_empty() {
        return None;
    }
    let lower = t.to_ascii_lowercase();
    let units: [(&str, &'static str); 7] = [
        ("mm", "mm"),
        ("cm", "cm"),
        ("in", "in"),
        ("pt", "pt"),
        ("pc", "pc"),
        ("px", "px"),
        ("m", "m"),
    ];
    for &(suffix, tag) in &units {
        if let Some(num_part) = lower.strip_suffix(suffix) {
            if let Some(v) = parse_finite_f64(num_part.trim()) {
                return Some((v, Some(tag)));
            }
        }
    }
    parse_finite_f64(t).map(|v| (v, None))
}

fn parse_svg_len(raw: &str) -> Option<f64> {
    parse_svg_len_with_unit(raw).map(|(v, _)| v)
}

fn compute_svg_scale_m(attrs: &HashMap<String, String>) -> Option<f64> {
    let w_info = attrs.get("width").and_then(|s| parse_svg_len_with_unit(s));
    let h_info = attrs.get("height").and_then(|s| parse_svg_len_with_unit(s));
    let vb = attrs.get("viewbox").and_then(|s| {
        let nums: Vec<f64> = s
            .split(|c: char| c == ',' || c.is_ascii_whitespace())
            .filter(|t| !t.is_empty())
            .filter_map(parse_finite_f64)
            .collect();
        (nums.len() == 4 && nums[2] > 1.0e-12 && nums[3] > 1.0e-12).then_some(nums)
    });

    let unit_to_meters = |val: f64, unit: Option<&str>| -> Option<f64> {
        match unit {
            Some("m") => Some(val),
            Some("cm") => Some(val * 0.01),
            Some("mm") => Some(val * 0.001),
            Some("in") => Some(val * 0.0254),
            Some("pt") => Some(val * 0.0254 / 72.0),
            Some("pc") => Some(val * 0.0254 / 6.0),
            _ => None,
        }
    };

    if let (Some((w_val, w_unit)), Some(vb_nums)) = (w_info, &vb) {
        if let Some(w_m) = unit_to_meters(w_val, w_unit) {
            return Some(w_m / vb_nums[2]);
        }
    }
    if let (Some((h_val, h_unit)), Some(vb_nums)) = (h_info, &vb) {
        if let Some(h_m) = unit_to_meters(h_val, h_unit) {
            return Some(h_m / vb_nums[3]);
        }
    }
    if let Some((_, Some(unit))) = w_info.or(h_info) {
        match unit {
            "m" => return Some(1.0),
            "cm" => return Some(0.01),
            "mm" => return Some(0.001),
            "in" => return Some(0.0254),
            _ => {}
        }
    }
    None
}

#[inline]
fn mat_mul(m1: [f64; 6], m2: [f64; 6]) -> [f64; 6] {
    [
        m1[0] * m2[0] + m1[2] * m2[1],
        m1[1] * m2[0] + m1[3] * m2[1],
        m1[0] * m2[2] + m1[2] * m2[3],
        m1[1] * m2[2] + m1[3] * m2[3],
        m1[0] * m2[4] + m1[2] * m2[5] + m1[4],
        m1[1] * m2[4] + m1[3] * m2[5] + m1[5],
    ]
}

#[inline]
fn apply_mat(m: [f64; 6], x: f64, y: f64) -> [f64; 2] {
    [m[0] * x + m[2] * y + m[4], m[1] * x + m[3] * y + m[5]]
}

fn parse_svg_transform(raw: &str) -> [f64; 6] {
    let mut acc = [1.0, 0.0, 0.0, 1.0, 0.0, 0.0];
    let mut rest = raw.trim();
    while !rest.is_empty() {
        let Some(lp) = rest.find('(') else { break };
        let Some(rp) = rest[lp + 1..].find(')') else {
            break;
        };
        let fname = rest[..lp].trim().to_ascii_lowercase();
        let args_s = &rest[lp + 1..lp + 1 + rp];
        rest = rest[lp + 1 + rp + 1..]
            .trim_start_matches(|c: char| c == ',' || c.is_ascii_whitespace());

        let args: Vec<f64> = args_s
            .split(|c: char| c == ',' || c.is_ascii_whitespace())
            .filter(|t| !t.is_empty())
            .filter_map(parse_finite_f64)
            .collect();

        let m = match fname.as_str() {
            "matrix" if args.len() >= 6 => [args[0], args[1], args[2], args[3], args[4], args[5]],
            "translate" if !args.is_empty() => {
                let tx = args[0];
                let ty = args.get(1).copied().unwrap_or(0.0);
                [1.0, 0.0, 0.0, 1.0, tx, ty]
            }
            "scale" if !args.is_empty() => {
                let sx = args[0];
                let sy = args.get(1).copied().unwrap_or(sx);
                [sx, 0.0, 0.0, sy, 0.0, 0.0]
            }
            "rotate" if !args.is_empty() => {
                let a = args[0].to_radians();
                let (s, c) = a.sin_cos();
                let rot = [c, s, -s, c, 0.0, 0.0];
                if args.len() >= 3 {
                    let cx = args[1];
                    let cy = args[2];
                    mat_mul(
                        mat_mul([1.0, 0.0, 0.0, 1.0, cx, cy], rot),
                        [1.0, 0.0, 0.0, 1.0, -cx, -cy],
                    )
                } else {
                    rot
                }
            }
            "skewx" if !args.is_empty() => {
                let t = args[0].to_radians().tan();
                [1.0, 0.0, t, 1.0, 0.0, 0.0]
            }
            "skewy" if !args.is_empty() => {
                let t = args[0].to_radians().tan();
                [1.0, t, 0.0, 1.0, 0.0, 0.0]
            }
            _ => continue,
        };
        acc = mat_mul(acc, m);
    }
    acc
}

fn parse_svg_points(raw: &str, mat: [f64; 6]) -> Vec<[f64; 2]> {
    let mut reader = SvgNumReader::new(raw);
    let mut pts = Vec::new();
    while let (Some(x), Some(y)) = (reader.next_num(), reader.next_num()) {
        pts.push(apply_mat(mat, x, y));
        if pts.len() >= MAX_POINTS_TOTAL {
            break;
        }
    }
    pts
}

fn build_rounded_rect_pts(
    x: f64,
    y: f64,
    w: f64,
    h: f64,
    rx: f64,
    ry: f64,
    mat: [f64; 6],
) -> Vec<[f64; 2]> {
    if rx <= 1.0e-9 || ry <= 1.0e-9 {
        return vec![
            apply_mat(mat, x, y),
            apply_mat(mat, x + w, y),
            apply_mat(mat, x + w, y + h),
            apply_mat(mat, x, y + h),
        ];
    }
    let mut pts = Vec::with_capacity(32);
    let corners = [
        (x + w - rx, y + ry, -0.5 * PI, 0.0),
        (x + w - rx, y + h - ry, 0.0, 0.5 * PI),
        (x + rx, y + h - ry, 0.5 * PI, PI),
        (x + rx, y + ry, PI, 1.5 * PI),
    ];
    for (cx, cy, a0, a1) in corners {
        for k in 0..=6 {
            let a = a0 + (a1 - a0) * (k as f64) / 6.0;
            pts.push(apply_mat(mat, cx + rx * a.cos(), cy + ry * a.sin()));
        }
    }
    pts
}

struct SvgNumReader<'a> {
    s: &'a [u8],
    pos: usize,
}

impl<'a> SvgNumReader<'a> {
    fn new(text: &'a str) -> Self {
        Self {
            s: text.as_bytes(),
            pos: 0,
        }
    }

    fn skip_sep(&mut self) {
        while self.pos < self.s.len()
            && (self.s[self.pos].is_ascii_whitespace() || self.s[self.pos] == b',')
        {
            self.pos += 1;
        }
    }

    fn peek_cmd(&mut self) -> Option<u8> {
        self.skip_sep();
        let b = *self.s.get(self.pos)?;
        if b.is_ascii_alphabetic() {
            Some(b)
        } else {
            None
        }
    }

    fn take_cmd(&mut self) -> Option<u8> {
        let cmd = self.peek_cmd()?;
        self.pos += 1;
        Some(cmd)
    }

    fn has_more_numbers(&mut self) -> bool {
        self.skip_sep();
        let Some(&b) = self.s.get(self.pos) else {
            return false;
        };
        b.is_ascii_digit() || b == b'+' || b == b'-' || b == b'.'
    }

    fn next_flag(&mut self) -> Option<bool> {
        self.skip_sep();
        let &b = self.s.get(self.pos)?;
        if b == b'0' || b == b'1' {
            self.pos += 1;
            Some(b == b'1')
        } else {
            None
        }
    }

    fn next_num(&mut self) -> Option<f64> {
        self.skip_sep();
        let start = self.pos;
        if start >= self.s.len() {
            return None;
        }
        let mut p = start;
        if matches!(self.s.get(p), Some(b'+' | b'-')) {
            p += 1;
        }
        let mut seen_digit = false;
        let mut seen_dot = false;
        while let Some(&b) = self.s.get(p) {
            if b.is_ascii_digit() {
                seen_digit = true;
                p += 1;
            } else if b == b'.' && !seen_dot {
                seen_dot = true;
                p += 1;
            } else {
                break;
            }
        }
        if !seen_digit {
            return None;
        }
        if let Some(&(b'e' | b'E')) = self.s.get(p) {
            let exp_save = p;
            p += 1;
            if matches!(self.s.get(p), Some(b'+' | b'-')) {
                p += 1;
            }
            let mut exp_digits = false;
            while let Some(&b) = self.s.get(p) {
                if b.is_ascii_digit() {
                    exp_digits = true;
                    p += 1;
                } else {
                    break;
                }
            }
            if !exp_digits {
                p = exp_save;
            }
        }
        let slice = std::str::from_utf8(&self.s[start..p]).ok()?;
        let val = parse_finite_f64(slice)?;
        self.pos = p;
        Some(val)
    }
}

fn parse_svg_path_d(
    d: &str,
    mat: [f64; 6],
    closed_contours: &mut Vec<Contour2D>,
    open_polylines: &mut Vec<Vec<[f64; 2]>>,
) {
    let mut r = SvgNumReader::new(d);
    let mut cur = [0.0_f64, 0.0_f64];
    let mut sub_start = [0.0_f64, 0.0_f64];
    let mut last_cubic_ctrl: Option<[f64; 2]> = None;
    let mut last_quad_ctrl: Option<[f64; 2]> = None;
    let mut active_pts: Vec<[f64; 2]> = Vec::new();
    let mut active_cmd: Option<u8> = None;

    let flush_open = |pts: &mut Vec<[f64; 2]>, open: &mut Vec<Vec<[f64; 2]>>| {
        if pts.len() >= 2 {
            open.push(std::mem::take(pts));
        } else {
            pts.clear();
        }
    };

    while r.pos < r.s.len() {
        let cmd = if let Some(c) = r.take_cmd() {
            active_cmd = Some(match c {
                b'M' => b'L',
                b'm' => b'l',
                other => other,
            });
            c
        } else if r.has_more_numbers() {
            let Some(c) = active_cmd else { break };
            c
        } else {
            r.pos += 1;
            continue;
        };

        let is_rel = cmd.is_ascii_lowercase();
        let upper = cmd.to_ascii_uppercase();
        match upper {
            b'Z' => {
                if active_pts.len() >= 3 {
                    let transformed = active_pts
                        .drain(..)
                        .map(|p| apply_mat(mat, p[0], p[1]))
                        .collect();
                    closed_contours.push(Contour2D {
                        points: transformed,
                    });
                } else {
                    active_pts.clear();
                }
                cur = sub_start;
                last_cubic_ctrl = None;
                last_quad_ctrl = None;
                active_cmd = None;
            }
            b'M' => {
                let Some(x) = r.next_num() else { break };
                let Some(y) = r.next_num() else { break };
                if !active_pts.is_empty() {
                    let transformed: Vec<[f64; 2]> = active_pts
                        .drain(..)
                        .map(|p| apply_mat(mat, p[0], p[1]))
                        .collect();
                    let mut tmp = transformed;
                    flush_open(&mut tmp, open_polylines);
                }
                cur = if is_rel {
                    [cur[0] + x, cur[1] + y]
                } else {
                    [x, y]
                };
                sub_start = cur;
                active_pts.push(cur);
                last_cubic_ctrl = None;
                last_quad_ctrl = None;
            }
            b'L' => {
                let Some(x) = r.next_num() else { break };
                let Some(y) = r.next_num() else { break };
                cur = if is_rel {
                    [cur[0] + x, cur[1] + y]
                } else {
                    [x, y]
                };
                if active_pts.is_empty() {
                    active_pts.push(sub_start);
                }
                active_pts.push(cur);
                last_cubic_ctrl = None;
                last_quad_ctrl = None;
            }
            b'H' => {
                let Some(x) = r.next_num() else { break };
                cur[0] = if is_rel { cur[0] + x } else { x };
                if active_pts.is_empty() {
                    active_pts.push(sub_start);
                }
                active_pts.push(cur);
                last_cubic_ctrl = None;
                last_quad_ctrl = None;
            }
            b'V' => {
                let Some(y) = r.next_num() else { break };
                cur[1] = if is_rel { cur[1] + y } else { y };
                if active_pts.is_empty() {
                    active_pts.push(sub_start);
                }
                active_pts.push(cur);
                last_cubic_ctrl = None;
                last_quad_ctrl = None;
            }
            b'C' => {
                let (Some(x1), Some(y1), Some(x2), Some(y2), Some(x), Some(y)) = (
                    r.next_num(),
                    r.next_num(),
                    r.next_num(),
                    r.next_num(),
                    r.next_num(),
                    r.next_num(),
                ) else {
                    break;
                };
                let p0 = cur;
                let (p1, p2, p3) = if is_rel {
                    (
                        [cur[0] + x1, cur[1] + y1],
                        [cur[0] + x2, cur[1] + y2],
                        [cur[0] + x, cur[1] + y],
                    )
                } else {
                    ([x1, y1], [x2, y2], [x, y])
                };
                sample_cubic_bezier(p0, p1, p2, p3, &mut active_pts);
                cur = p3;
                last_cubic_ctrl = Some(p2);
                last_quad_ctrl = None;
            }
            b'S' => {
                let (Some(x2), Some(y2), Some(x), Some(y)) =
                    (r.next_num(), r.next_num(), r.next_num(), r.next_num())
                else {
                    break;
                };
                let p0 = cur;
                let p1 = match last_cubic_ctrl {
                    Some(prev) => [2.0 * cur[0] - prev[0], 2.0 * cur[1] - prev[1]],
                    None => cur,
                };
                let (p2, p3) = if is_rel {
                    ([cur[0] + x2, cur[1] + y2], [cur[0] + x, cur[1] + y])
                } else {
                    ([x2, y2], [x, y])
                };
                sample_cubic_bezier(p0, p1, p2, p3, &mut active_pts);
                cur = p3;
                last_cubic_ctrl = Some(p2);
                last_quad_ctrl = None;
            }
            b'Q' => {
                let (Some(x1), Some(y1), Some(x), Some(y)) =
                    (r.next_num(), r.next_num(), r.next_num(), r.next_num())
                else {
                    break;
                };
                let p0 = cur;
                let (p1, p2) = if is_rel {
                    ([cur[0] + x1, cur[1] + y1], [cur[0] + x, cur[1] + y])
                } else {
                    ([x1, y1], [x, y])
                };
                sample_quad_bezier(p0, p1, p2, &mut active_pts);
                cur = p2;
                last_quad_ctrl = Some(p1);
                last_cubic_ctrl = None;
            }
            b'T' => {
                let (Some(x), Some(y)) = (r.next_num(), r.next_num()) else {
                    break;
                };
                let p0 = cur;
                let p1 = match last_quad_ctrl {
                    Some(prev) => [2.0 * cur[0] - prev[0], 2.0 * cur[1] - prev[1]],
                    None => cur,
                };
                let p2 = if is_rel {
                    [cur[0] + x, cur[1] + y]
                } else {
                    [x, y]
                };
                sample_quad_bezier(p0, p1, p2, &mut active_pts);
                cur = p2;
                last_quad_ctrl = Some(p1);
                last_cubic_ctrl = None;
            }
            b'A' => {
                let (
                    Some(rx),
                    Some(ry),
                    Some(x_rot),
                    Some(large_arc),
                    Some(sweep),
                    Some(x),
                    Some(y),
                ) = (
                    r.next_num(),
                    r.next_num(),
                    r.next_num(),
                    r.next_flag(),
                    r.next_flag(),
                    r.next_num(),
                    r.next_num(),
                )
                else {
                    break;
                };
                let p0 = cur;
                let p1 = if is_rel {
                    [cur[0] + x, cur[1] + y]
                } else {
                    [x, y]
                };
                sample_svg_arc(p0, rx, ry, x_rot, large_arc, sweep, p1, &mut active_pts);
                cur = p1;
                last_cubic_ctrl = None;
                last_quad_ctrl = None;
            }
            _ => {
                active_cmd = None;
            }
        }
        if closed_contours.len() + open_polylines.len() > MAX_CONTOURS * 4
            || active_pts.len() > MAX_POINTS_TOTAL
        {
            break;
        }
    }

    if !active_pts.is_empty() {
        let mut transformed: Vec<[f64; 2]> = active_pts
            .into_iter()
            .map(|p| apply_mat(mat, p[0], p[1]))
            .collect();
        flush_open(&mut transformed, open_polylines);
    }
}

fn sample_cubic_bezier(
    p0: [f64; 2],
    p1: [f64; 2],
    p2: [f64; 2],
    p3: [f64; 2],
    out: &mut Vec<[f64; 2]>,
) {
    let n = 16usize;
    for k in 1..=n {
        let t = (k as f64) / (n as f64);
        let u = 1.0 - t;
        let b0 = u * u * u;
        let b1 = 3.0 * u * u * t;
        let b2 = 3.0 * u * t * t;
        let b3 = t * t * t;
        out.push([
            b0 * p0[0] + b1 * p1[0] + b2 * p2[0] + b3 * p3[0],
            b0 * p0[1] + b1 * p1[1] + b2 * p2[1] + b3 * p3[1],
        ]);
    }
}

fn sample_quad_bezier(p0: [f64; 2], p1: [f64; 2], p2: [f64; 2], out: &mut Vec<[f64; 2]>) {
    let n = 12usize;
    for k in 1..=n {
        let t = (k as f64) / (n as f64);
        let u = 1.0 - t;
        let b0 = u * u;
        let b1 = 2.0 * u * t;
        let b2 = t * t;
        out.push([
            b0 * p0[0] + b1 * p1[0] + b2 * p2[0],
            b0 * p0[1] + b1 * p1[1] + b2 * p2[1],
        ]);
    }
}

/// W3C SVG 1.1 Implementation Note F.6.5 / F.6.6 endpoint-to-center arc parameterization.
#[allow(clippy::too_many_arguments)]
fn sample_svg_arc(
    p0: [f64; 2],
    rx_in: f64,
    ry_in: f64,
    x_rot_deg: f64,
    large_arc: bool,
    sweep: bool,
    p1: [f64; 2],
    out: &mut Vec<[f64; 2]>,
) {
    if (p1[0] - p0[0]).hypot(p1[1] - p0[1]) < 1.0e-12 {
        return;
    }
    let mut rx = rx_in.abs();
    let mut ry = ry_in.abs();
    if rx < 1.0e-12 || ry < 1.0e-12 {
        out.push(p1);
        return;
    }
    let phi = x_rot_deg.to_radians();
    let (sin_p, cos_p) = phi.sin_cos();
    let dx2 = 0.5 * (p0[0] - p1[0]);
    let dy2 = 0.5 * (p0[1] - p1[1]);
    let x1p = cos_p * dx2 + sin_p * dy2;
    let y1p = -sin_p * dx2 + cos_p * dy2;

    let rx2 = rx * rx;
    let ry2 = ry * ry;
    let x1p2 = x1p * x1p;
    let y1p2 = y1p * y1p;
    let lambda = x1p2 / rx2 + y1p2 / ry2;
    if lambda > 1.0 {
        let s = lambda.sqrt();
        rx *= s;
        ry *= s;
    }

    let rx2 = rx * rx;
    let ry2 = ry * ry;
    let num = (rx2 * ry2 - rx2 * y1p2 - ry2 * x1p2).max(0.0);
    let den = (rx2 * y1p2 + ry2 * x1p2).max(1.0e-24);
    let sign = if large_arc == sweep { -1.0 } else { 1.0 };
    let coef = sign * (num / den).sqrt();
    let cxp = coef * (rx * y1p / ry);
    let cyp = coef * -(ry * x1p / rx);

    let cx = cos_p * cxp - sin_p * cyp + 0.5 * (p0[0] + p1[0]);
    let cy = sin_p * cxp + cos_p * cyp + 0.5 * (p0[1] + p1[1]);

    let vec_angle = |ux: f64, uy: f64, vx: f64, vy: f64| -> f64 {
        let dot = ux * vx + uy * vy;
        let len = ux.hypot(uy) * vx.hypot(vy);
        let c = (dot / len.max(1.0e-24)).clamp(-1.0, 1.0);
        let ang = c.acos();
        if ux * vy - uy * vx < 0.0 {
            -ang
        } else {
            ang
        }
    };

    let ux = (x1p - cxp) / rx;
    let uy = (y1p - cyp) / ry;
    let vx = (-x1p - cxp) / rx;
    let vy = (-y1p - cyp) / ry;
    let theta1 = vec_angle(1.0, 0.0, ux, uy);
    let mut dtheta = vec_angle(ux, uy, vx, vy);
    if !sweep && dtheta > 0.0 {
        dtheta -= TAU;
    } else if sweep && dtheta < 0.0 {
        dtheta += TAU;
    }

    let n_seg = ((dtheta.abs().to_degrees() / 7.5).ceil() as usize).clamp(4, 48);
    for k in 1..=n_seg {
        let t = theta1 + dtheta * (k as f64) / (n_seg as f64);
        let xr = rx * t.cos();
        let yr = ry * t.sin();
        out.push([cx + cos_p * xr - sin_p * yr, cy + sin_p * xr + cos_p * yr]);
    }
}

// ---------------------------------------------------------------------------
// Segment Stitching, Unit Normalization, Hole Bridging & Ear Clipping
// ---------------------------------------------------------------------------

#[inline]
fn parse_finite_f64(s: &str) -> Option<f64> {
    let v: f64 = s.trim().parse().ok()?;
    if v.is_finite() && v.abs() <= MAX_COORD_ABS {
        Some(v)
    } else {
        None
    }
}

fn stitch_and_finalize_contours(
    mut closed: Vec<Contour2D>,
    mut open: Vec<Vec<[f64; 2]>>,
) -> Result<Vec<Contour2D>, GeoError> {
    // Compute global diagnostic extent for stitching tolerances
    let (mut min_p, mut max_p) = ([f64::INFINITY; 2], [f64::NEG_INFINITY; 2]);
    let mut any_pt = false;
    for c in &closed {
        for &p in &c.points {
            any_pt = true;
            min_p[0] = min_p[0].min(p[0]);
            min_p[1] = min_p[1].min(p[1]);
            max_p[0] = max_p[0].max(p[0]);
            max_p[1] = max_p[1].max(p[1]);
        }
    }
    for poly in &open {
        for &p in poly {
            any_pt = true;
            min_p[0] = min_p[0].min(p[0]);
            min_p[1] = min_p[1].min(p[1]);
            max_p[0] = max_p[0].max(p[0]);
            max_p[1] = max_p[1].max(p[1]);
        }
    }
    if !any_pt {
        return Err(GeoError::EmptyMesh);
    }
    let diag = (max_p[0] - min_p[0]).hypot(max_p[1] - min_p[1]).max(1.0e-9);
    let tol_tight = (diag * 1.0e-4).clamp(1.0e-7, 1.0e-2);
    let tol_loose = (diag * 2.0e-3).clamp(1.0e-6, 0.25);

    for &tol in &[tol_tight, tol_loose] {
        let mut remaining: Vec<Vec<[f64; 2]>> = open.into_iter().filter(|p| p.len() >= 2).collect();
        let mut next_open: Vec<Vec<[f64; 2]>> = Vec::new();
        while let Some(mut chain) = remaining.pop() {
            if let (Some(&first), Some(&last)) = (chain.first(), chain.last()) {
                if chain.len() >= 3 && dist2(first, last) <= tol * tol {
                    chain.pop();
                    closed.push(Contour2D { points: chain });
                    continue;
                }
            }
            loop {
                let cur_start = chain[0];
                let cur_end = *chain.last().unwrap_or(&cur_start);
                if chain.len() >= 3 && dist2(cur_start, cur_end) <= tol * tol {
                    chain.pop();
                    closed.push(Contour2D { points: chain });
                    chain = Vec::new();
                    break;
                }
                let mut best: Option<(usize, bool, bool, f64)> = None;
                for (j, cand) in remaining.iter().enumerate() {
                    let cs = cand[0];
                    let ce = *cand.last().unwrap_or(&cs);
                    let candidates = [
                        (dist2(cur_end, cs), true, false),
                        (dist2(cur_end, ce), true, true),
                        (dist2(cur_start, ce), false, false),
                        (dist2(cur_start, cs), false, true),
                    ];
                    for (d2, append_end, rev) in candidates {
                        if d2 <= tol * tol && best.is_none_or(|b| d2 < b.3) {
                            best = Some((j, append_end, rev, d2));
                        }
                    }
                }
                let Some((j, append_end, rev, _)) = best else {
                    break;
                };
                let mut seg = remaining.swap_remove(j);
                if rev {
                    seg.reverse();
                }
                if append_end {
                    chain.extend_from_slice(&seg[1..]);
                } else {
                    let tail = seg[..seg.len().saturating_sub(1)].to_vec();
                    let mut combined = tail;
                    combined.append(&mut chain);
                    chain = combined;
                }
                if chain.len() > MAX_POINTS_TOTAL {
                    break;
                }
            }
            if !chain.is_empty() {
                next_open.push(chain);
            }
        }
        open = next_open;
    }

    let mut valid = Vec::new();
    let mut total_pts = 0usize;
    for c in closed {
        let cleaned = deduplicate_ring(&c.points);
        if cleaned.len() >= 3 && signed_area_pts(&cleaned).abs() > 1.0e-18 {
            total_pts += cleaned.len();
            if valid.len() >= MAX_CONTOURS || total_pts > MAX_POINTS_TOTAL {
                break;
            }
            valid.push(Contour2D { points: cleaned });
        }
    }
    if valid.is_empty() {
        return Err(GeoError::EmptyMesh);
    }
    Ok(valid)
}

fn normalize_units_and_validate(
    contours: &mut [Contour2D],
    explicit_scale_to_m: Option<f64>,
    flip_y: bool,
    name: &str,
) -> Result<Vector2D, GeoError> {
    let (mut bmin, mut bmax) = ([f64::INFINITY; 2], [f64::NEG_INFINITY; 2]);
    for c in contours.iter() {
        for &p in &c.points {
            bmin[0] = bmin[0].min(p[0]);
            bmin[1] = bmin[1].min(p[1]);
            bmax[0] = bmax[0].max(p[0]);
            bmax[1] = bmax[1].max(p[1]);
        }
    }
    let max_ext = (bmax[0] - bmin[0]).max(bmax[1] - bmin[1]);
    let scale = match explicit_scale_to_m {
        Some(s) if s.is_finite() && s > 0.0 => s,
        _ => {
            if max_ext > 2.0 {
                0.001
            } else {
                1.0
            }
        }
    };

    let (mut out_min, mut out_max) = ([f64::INFINITY; 2], [f64::NEG_INFINITY; 2]);
    for c in contours.iter_mut() {
        for p in &mut c.points {
            p[0] *= scale;
            p[1] = if flip_y { -p[1] * scale } else { p[1] * scale };
            if !p[0].is_finite() || !p[1].is_finite() {
                return Err(GeoError::InvalidFormat(format!(
                    "Non-finite coordinate in `{name}`"
                )));
            }
            out_min[0] = out_min[0].min(p[0]);
            out_min[1] = out_min[1].min(p[1]);
            out_max[0] = out_max[0].max(p[0]);
            out_max[1] = out_max[1].max(p[1]);
        }
    }
    if !out_min[0].is_finite()
        || !out_min[1].is_finite()
        || !out_max[0].is_finite()
        || !out_max[1].is_finite()
    {
        return Err(GeoError::EmptyMesh);
    }

    Ok(Vector2D {
        name: name.to_string(),
        contours: contours.to_vec(),
        bounds_min: out_min,
        bounds_max: out_max,
    })
}

#[inline]
fn dist2(a: [f64; 2], b: [f64; 2]) -> f64 {
    let dx = a[0] - b[0];
    let dy = a[1] - b[1];
    dx * dx + dy * dy
}

fn deduplicate_ring(pts: &[[f64; 2]]) -> Vec<[f64; 2]> {
    if pts.len() < 3 {
        return Vec::new();
    }
    let (mut min_p, mut max_p) = ([f64::INFINITY; 2], [f64::NEG_INFINITY; 2]);
    for &p in pts {
        min_p[0] = min_p[0].min(p[0]);
        min_p[1] = min_p[1].min(p[1]);
        max_p[0] = max_p[0].max(p[0]);
        max_p[1] = max_p[1].max(p[1]);
    }
    let diag = (max_p[0] - min_p[0])
        .hypot(max_p[1] - min_p[1])
        .max(1.0e-12);
    let eps2 = (diag * 1.0e-7).powi(2);
    let mut out: Vec<[f64; 2]> = Vec::with_capacity(pts.len());
    for &p in pts {
        if let Some(&prev) = out.last() {
            if dist2(p, prev) <= eps2 {
                continue;
            }
        }
        out.push(p);
    }
    while out.len() >= 2 && dist2(out[0], *out.last().unwrap_or(&out[0])) <= eps2 {
        out.pop();
    }
    out
}

#[inline]
fn signed_area_pts(pts: &[[f64; 2]]) -> f64 {
    if pts.len() < 3 {
        return 0.0;
    }
    let mut sum = 0.0_f64;
    let n = pts.len();
    for i in 0..n {
        let a = pts[i];
        let b = pts[(i + 1) % n];
        sum += a[0] * b[1] - b[0] * a[1];
    }
    0.5 * sum
}

fn point_in_poly_pts(poly: &[[f64; 2]], p: [f64; 2]) -> bool {
    let n = poly.len();
    if n < 3 {
        return false;
    }
    let mut inside = false;
    let mut j = n - 1;
    for i in 0..n {
        let a = poly[i];
        let b = poly[j];
        if ((a[1] > p[1]) != (b[1] > p[1]))
            && (p[0] < (b[0] - a[0]) * (p[1] - a[1]) / (b[1] - a[1]) + a[0])
        {
            inside = !inside;
        }
        j = i;
    }
    inside
}

/// David Eberly's hole-bridging algorithm: connects each CW hole into a CCW outer polygon.
fn bridge_holes_eberly(outer: &[[f64; 2]], holes: &[&Vec<[f64; 2]>]) -> Vec<[f64; 2]> {
    let mut poly = outer.to_vec();
    if holes.is_empty() {
        return poly;
    }

    let mut sorted_holes: Vec<(&[[f64; 2]], usize, f64)> = holes
        .iter()
        .filter(|h| h.len() >= 3)
        .map(|h| {
            let mut max_i = 0usize;
            let mut max_x = f64::NEG_INFINITY;
            for (i, &p) in h.iter().enumerate() {
                if p[0] > max_x {
                    max_x = p[0];
                    max_i = i;
                }
            }
            (h.as_slice(), max_i, max_x)
        })
        .collect();
    sorted_holes.sort_by(|a, b| b.2.total_cmp(&a.2));

    for (hole, m_idx, _) in sorted_holes {
        let m_pt = hole[m_idx];
        let n = poly.len();
        let mut best_t = f64::INFINITY;
        let mut hit_x = f64::INFINITY;
        let mut edge_end_idx = 0usize;
        let mut exact_vertex = None;

        for i in 0..n {
            let a = poly[i];
            let b = poly[(i + 1) % n];
            // Check horizontal ray from m_pt in +X direction against edge (a, b)
            if (a[1] - m_pt[1]).abs() < 1.0e-12 && a[0] > m_pt[0] && a[0] < best_t {
                best_t = a[0];
                hit_x = a[0];
                exact_vertex = Some(i);
                edge_end_idx = i;
            }
            if ((a[1] <= m_pt[1] && b[1] > m_pt[1]) || (b[1] <= m_pt[1] && a[1] > m_pt[1]))
                && (a[0] >= m_pt[0] || b[0] >= m_pt[0])
            {
                let t_x = a[0] + (m_pt[1] - a[1]) * (b[0] - a[0]) / (b[1] - a[1]);
                if t_x >= m_pt[0] && t_x < best_t {
                    best_t = t_x;
                    hit_x = t_x;
                    exact_vertex = None;
                    edge_end_idx = if a[0] >= b[0] { i } else { (i + 1) % n };
                }
            }
        }

        let visible_idx = if let Some(v) = exact_vertex {
            v
        } else {
            let p_pt = [hit_x, m_pt[1]];
            let r_idx = edge_end_idx;
            let r_pt = poly[r_idx];
            // Reflex check inside triangle (m_pt, p_pt, r_pt)
            let mut cand_idx = r_idx;
            let mut min_angle = f64::INFINITY;
            for (i, &q) in poly.iter().enumerate() {
                if i == r_idx || q[0] <= m_pt[0] {
                    continue;
                }
                if point_in_triangle_strict(q, m_pt, p_pt, r_pt) && is_reflex_vertex(&poly, i) {
                    let ang = ((q[1] - m_pt[1]).abs()).atan2((q[0] - m_pt[0]).max(1.0e-15));
                    if ang < min_angle {
                        min_angle = ang;
                        cand_idx = i;
                    }
                }
            }
            cand_idx
        };

        // Splice outer[..=visible] + hole[m_idx..] + hole[..=m_idx] + outer[visible..]
        let mut bridged = Vec::with_capacity(poly.len() + hole.len() + 2);
        bridged.extend_from_slice(&poly[..=visible_idx]);
        bridged.extend_from_slice(&hole[m_idx..]);
        bridged.extend_from_slice(&hole[..=m_idx]);
        bridged.extend_from_slice(&poly[visible_idx..]);
        poly = bridged;
    }
    poly
}

#[inline]
fn cross2(a: [f64; 2], b: [f64; 2], c: [f64; 2]) -> f64 {
    (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
}

#[inline]
fn point_in_triangle_strict(p: [f64; 2], a: [f64; 2], b: [f64; 2], c: [f64; 2]) -> bool {
    let c1 = cross2(a, b, p);
    let c2 = cross2(b, c, p);
    let c3 = cross2(c, a, p);
    (c1 > 0.0 && c2 > 0.0 && c3 > 0.0) || (c1 < 0.0 && c2 < 0.0 && c3 < 0.0)
}

fn is_reflex_vertex(poly: &[[f64; 2]], i: usize) -> bool {
    let n = poly.len();
    let prev = poly[(i + n - 1) % n];
    let curr = poly[i];
    let next = poly[(i + 1) % n];
    cross2(prev, curr, next) < 0.0
}

fn triangulate_ear_clip(poly_in: &[[f64; 2]]) -> Vec<[[f64; 2]; 3]> {
    let mut tris = Vec::new();
    let n0 = poly_in.len();
    if n0 < 3 {
        return tris;
    }
    let mut idx_list: Vec<usize> = (0..n0).collect();
    let mut area_sum = 0.0_f64;
    for i in 0..n0 {
        let a = poly_in[i];
        let b = poly_in[(i + 1) % n0];
        area_sum += a[0] * b[1] - b[0] * a[1];
    }
    if area_sum < 0.0 {
        idx_list.reverse();
    }

    let mut min_p = [f64::INFINITY; 2];
    let mut max_p = [f64::NEG_INFINITY; 2];
    for &p in poly_in {
        min_p[0] = min_p[0].min(p[0]);
        min_p[1] = min_p[1].min(p[1]);
        max_p[0] = max_p[0].max(p[0]);
        max_p[1] = max_p[1].max(p[1]);
    }
    let scale2 = ((max_p[0] - min_p[0]).hypot(max_p[1] - min_p[1]))
        .powi(2)
        .max(1.0e-18);
    let area_eps = 1.0e-14 * scale2;

    let mut guard = idx_list.len() * idx_list.len() + 64;
    while idx_list.len() > 3 && guard > 0 {
        guard -= 1;
        let m = idx_list.len();
        let mut clipped = false;

        // Pass 1: strict convex non-degenerate ear; Pass 2: relaxed ear fallback
        for pass in 0..2 {
            for k in 0..m {
                let ia = idx_list[(k + m - 1) % m];
                let ib = idx_list[k];
                let ic = idx_list[(k + 1) % m];
                let a = poly_in[ia];
                let b = poly_in[ib];
                let c = poly_in[ic];
                let cr = cross2(a, b, c);
                let ok_turn = if pass == 0 {
                    cr > area_eps
                } else {
                    cr >= -area_eps
                };
                if !ok_turn {
                    continue;
                }
                let mut any_inside = false;
                if pass == 0 {
                    for &id_test in &idx_list {
                        if id_test == ia || id_test == ib || id_test == ic {
                            continue;
                        }
                        let pt = poly_in[id_test];
                        // Ignore duplicate-position bridge vertices when collinear/external
                        if dist2(pt, a) < area_eps
                            || dist2(pt, b) < area_eps
                            || dist2(pt, c) < area_eps
                        {
                            continue;
                        }
                        if point_in_triangle_or_edge(pt, a, b, c, area_eps) {
                            any_inside = true;
                            break;
                        }
                    }
                }
                if !any_inside {
                    if cr > area_eps {
                        tris.push([a, b, c]);
                    }
                    idx_list.remove(k);
                    clipped = true;
                    break;
                }
            }
            if clipped {
                break;
            }
        }
        if !clipped {
            break;
        }
    }

    if idx_list.len() == 3 {
        let a = poly_in[idx_list[0]];
        let b = poly_in[idx_list[1]];
        let c = poly_in[idx_list[2]];
        if cross2(a, b, c).abs() > area_eps {
            tris.push([a, b, c]);
        }
    }
    tris
}

#[inline]
fn point_in_triangle_or_edge(p: [f64; 2], a: [f64; 2], b: [f64; 2], c: [f64; 2], eps: f64) -> bool {
    let c1 = cross2(a, b, p);
    let c2 = cross2(b, c, p);
    let c3 = cross2(c, a, p);
    c1 >= -eps && c2 >= -eps && c3 >= -eps
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{voxelize_mesh, TransformConfig};
    use std::collections::HashMap;
    use std::path::Path;

    fn assert_watertight_and_positive_volume(mesh: &Mesh) {
        let mut edge_counts: HashMap<(u32, u32), usize> = HashMap::new();
        let mut signed_vol6 = 0.0_f64;
        for &[i0, i1, i2] in &mesh.indices {
            for (u, v) in [(i0, i1), (i1, i2), (i2, i0)] {
                let key = if u < v { (u, v) } else { (v, u) };
                *edge_counts.entry(key).or_insert(0) += 1;
            }
            let v0 = mesh.vertices[i0 as usize];
            let v1 = mesh.vertices[i1 as usize];
            let v2 = mesh.vertices[i2 as usize];
            signed_vol6 += f64::from(v0[0])
                * (f64::from(v1[1]) * f64::from(v2[2]) - f64::from(v1[2]) * f64::from(v2[1]))
                + f64::from(v1[0])
                    * (f64::from(v2[1]) * f64::from(v0[2]) - f64::from(v2[2]) * f64::from(v0[1]))
                + f64::from(v2[0])
                    * (f64::from(v0[1]) * f64::from(v1[2]) - f64::from(v0[2]) * f64::from(v1[1]));
        }
        assert!(
            signed_vol6 > 0.0,
            "Expected positive volume, got {signed_vol6}"
        );
        let non_manifold = edge_counts.values().filter(|&&c| c != 2).count();
        assert_eq!(
            non_manifold, 0,
            "Expected 0 non-manifold/open edges, found {non_manifold}"
        );
    }

    #[test]
    fn dxf_all_entities_and_bulge_stitching() {
        // Test LINE stitching, CIRCLE, LWPOLYLINE with bulge, POLYLINE/VERTEX/SEQEND, ARC+LINE, ELLIPSE, SPLINE
        let dxf = "\
0
SECTION
2
HEADER
9
$INSUNITS
70
6
0
ENDSEC
0
SECTION
2
ENTITIES
0
LINE
10
0.0
20
0.0
11
1.0
21
0.0
0
LINE
10
1.0
20
0.0
11
1.0
21
0.4
0
LINE
10
1.0
20
0.4
11
0.0
21
0.4
0
LINE
10
0.0
20
0.4
11
0.0
21
0.0
0
CIRCLE
10
0.5
20
0.2
40
0.08
0
LWPOLYLINE
70
1
10
2.0
20
0.0
42
1.0
10
2.4
20
0.0
42
0.0
10
2.4
20
0.3
42
0.0
10
2.0
20
0.3
42
0.0
0
POLYLINE
70
1
0
VERTEX
10
3.0
20
0.0
0
VERTEX
10
3.5
20
0.0
0
VERTEX
10
3.25
20
0.4
0
SEQEND
0
ELLIPSE
10
4.2
20
0.2
11
0.3
21
0.0
40
0.5
41
0.0
42
6.283185307179586
0
SPLINE
70
1
71
2
40
0.0
40
0.0
40
0.0
40
0.5
40
1.0
40
1.0
40
1.0
10
5.0
20
0.0
10
5.4
20
0.0
10
5.4
20
0.4
10
5.0
20
0.4
0
ARC
10
6.2
20
0.2
40
0.2
50
270.0
51
90.0
0
LINE
10
6.2
20
0.4
11
6.2
21
0.0
0
ENDSEC
0
EOF
";
        let v = parse_dxf_bytes(dxf.as_bytes(), "entities.dxf").expect("valid DXF");
        assert!(v.contours.len() >= 6, "contours={}", v.contours.len());
        // Center of the circle inside rectangle must be a hole (not solid)
        assert!(v.contains_solid([0.2, 0.2]));
        assert!(!v.contains_solid([0.5, 0.2]), "CIRCLE hole must be fluid");

        let mesh = v.extrude_to_mesh(0.25).expect("extrusion succeeds");
        assert!(!mesh.indices.is_empty());
    }

    #[test]
    fn svg_primitives_path_commands_groups_and_hole_extrusion() {
        // Outer square [0..100]mm with circular hole r=20mm inside transformed <g>, plus cubic/quad/arc shapes
        let svg = r#"<?xml version="1.0" encoding="UTF-8"?>
<svg width="120mm" height="100mm" viewBox="0 0 120 100" xmlns="http://www.w3.org/2000/svg">
  <defs>
    <rect x="0" y="0" width="999" height="999" />
  </defs>
  <g transform="translate(10, 10)">
    <path d="M0,0 H80 V80 H0 Z M40,20 a20,20 0 100,40 20,20 0 100,-40 Z" />
    <path d="M90,10 C95,0 105,0 110,10 S115,30 110,40 Q100,50 90,40 T90,10 Z" />
  </g>
</svg>"#;
        let v = parse_svg_bytes(svg.as_bytes(), "test.svg").expect("valid SVG");
        // Verify holes work in 2D containment
        let hole_cx = 0.050;
        let hole_cy = -0.050;
        assert!(
            !v.contains_solid([hole_cx, hole_cy]),
            "Center of SVG path hole must not be solid"
        );
        assert!(
            v.contains_solid([0.015, -0.050]),
            "Solid frame around hole must be solid"
        );

        let (mask, cl) = v.rasterize_2d(256, 128, 0.0, 0.50, 0.35);
        assert!(cl >= 10.0);
        let solid_cnt: usize = mask.iter().map(|&m| m as usize).sum();
        assert!(solid_cnt > 100);
        // Check center cell in 2D mask is fluid due to hole
        let center_idx = ((0.35 * 256.0) as usize) + 256 * 64;
        assert_eq!(
            mask[center_idx], 0,
            "Hollow center in 2D mask must be fluid"
        );

        // Extrude hollow frame -> watertight 3D mesh with hollow bore
        let mesh = v.extrude_to_mesh(0.05).expect("SVG extrude");
        assert_watertight_and_positive_volume(&mesh);

        // Voxelize 3D extruded hollow ring & check center bore is fluid!
        let ring_only = r#"<svg width="100mm" height="100mm" viewBox="0 0 100 100">
          <rect x="0" y="0" width="100" height="100" rx="5" ry="5"/>
          <circle cx="50" cy="50" r="22"/>
        </svg>"#;
        let ring = parse_svg_bytes(ring_only.as_bytes(), "ring.svg").expect("ring");
        let ring_mesh = ring.extrude_to_mesh(0.05).expect("ring extrude");
        assert_watertight_and_positive_volume(&ring_mesh);
        let grid = voxelize_mesh(
            &ring_mesh,
            96,
            64,
            64,
            &TransformConfig {
                target_length_lb: Some(24.0),
                center_lb: Some([36.0, 31.5, 31.5]),
                ..Default::default()
            },
        );
        assert!(
            !grid.is_solid(36, 31, 31),
            "Center bore in 3D voxel must be fluid"
        );
        assert!(
            grid.is_solid(36, 42, 31),
            "Upper frame wall in 3D voxel must be solid"
        );
    }

    #[test]
    fn sample_assets_load_rasterize_and_extrude_cleanly() {
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
        let dxf =
            load_vector2d_file(&root.join("assets/airfoil_profile.dxf")).expect("airfoil DXF");
        let (mask2d, _) = dxf.rasterize_2d(512, 160, 8.0, 0.36, 0.28);
        assert!(mask2d.iter().filter(|&&m| m == 1).count() > 200);
        let mesh_dxf = dxf.extrude_to_mesh(0.25).expect("airfoil 3D extrude");
        assert_watertight_and_positive_volume(&mesh_dxf);

        let svg = load_vector2d_file(&root.join("assets/duct_section.svg")).expect("duct SVG");
        let (mask_svg, _) = svg.rasterize_2d(512, 160, 0.0, 0.45, 0.32);
        assert!(mask_svg.iter().filter(|&&m| m == 1).count() > 200);
        // Channel centerline at y=80 must stay open (fluid)
        assert_eq!(mask_svg[164 + 512 * 80], 0, "Duct core must be open fluid");
        let mesh_svg = svg.extrude_to_mesh(0.08).expect("duct 3D extrude");
        assert_watertight_and_positive_volume(&mesh_svg);
    }

    #[test]
    fn corrupt_dxf_and_svg_fuzz_zero_panics() {
        assert!(parse_dxf_bytes(b"", "empty.dxf").is_err());
        assert!(parse_dxf_bytes(b"AutoCAD Binary DXF\r\n\x1a\x00", "bin.dxf").is_err());
        assert!(parse_dxf_bytes(&[0xff, 0xfe, 0x80], "utf8.dxf").is_err());
        assert!(parse_dxf_bytes(b"999\nNaN\n0\nLINE\n10\nNaN\n20\nInf\n", "nan.dxf").is_err());
        assert!(parse_svg_bytes(b"", "empty.svg").is_err());
        assert!(
            parse_svg_bytes(b"<svg><path d='M NaN Inf L 1e999 0 Z'/></svg>", "nan.svg").is_err()
        );

        let deep_g = "<g transform='translate(1,1)'>".repeat(450)
            + "<rect x='0' y='0' width='10' height='10'/>"
            + &"</g>".repeat(450);
        let wrapped = format!("<svg width='20mm' height='20mm' viewBox='0 0 20 20'>{deep_g}</svg>");
        assert!(parse_svg_bytes(wrapped.as_bytes(), "deep.svg").is_ok());

        let mut state: u64 = 0x517c_c1b7_2722_0a95;
        let mut next_u8 = || -> u8 {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state & 0xff) as u8
        };
        for i in 0..400 {
            let len = (i * 19) % 512;
            let mut buf = vec![0_u8; len];
            for b in &mut buf {
                *b = next_u8();
            }
            let _ = parse_dxf_bytes(&buf, "fuzz.dxf");
            let _ = parse_svg_bytes(&buf, "fuzz.svg");
            let _ = load_vector2d_bytes(&buf, "fuzz.bin");
        }
    }
}
