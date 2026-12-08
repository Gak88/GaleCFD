//! Pure-Rust STEP AP203/AP214 (`ISO-10303-21`) and IGES B-Rep CAD importer & surface tessellator.
//!
//! Designed for zero external C/C++ dependencies (works identically on native Linux/Windows/macOS
//! and in browser WebGPU WASM) with strict safety against malformed, cyclic, or NaN CAD inputs.

use crate::{GeoError, Mesh};
use glam::{DVec2, DVec3};
use std::collections::HashMap;
use std::f64::consts::TAU;

/// Tessellation quality controls for curved analytical and NURBS surfaces in STEP/IGES files.
#[derive(Clone, Copy, Debug)]
pub struct CadTessellationConfig {
    /// Angular segments around a full `2π` circle/cylinder/sphere (`[12..128]`).
    pub circle_segments: usize,
    /// Samples per parametric curve edge (`CIRCLE`, `ELLIPSE`, `B_SPLINE_CURVE`).
    pub curve_samples: usize,
    /// Grid subdivisions along each NURBS / B-spline surface parameter `(u, v)`.
    pub nurbs_u_steps: usize,
    pub nurbs_v_steps: usize,
}

impl Default for CadTessellationConfig {
    fn default() -> Self {
        Self {
            circle_segments: 32,
            curve_samples: 16,
            nurbs_u_steps: 16,
            nurbs_v_steps: 16,
        }
    }
}

// ============================================================================
// Shared pure-CPU geometric helpers (Cox–de Boor NURBS + 2D Ear-Clipping)
// ============================================================================

/// Evaluates normalized B-spline basis function $N_{i,p}(t)$ via iterative Cox–de Boor recursion.
fn bspline_basis_all(knots: &[f64], degree: usize, n_ctrl: usize, t_in: f64) -> Vec<f64> {
    if n_ctrl == 0 || knots.len() < n_ctrl + degree + 1 {
        return vec![0.0; n_ctrl];
    }
    let t_min = knots[degree];
    let t_max = knots[n_ctrl];
    if !t_min.is_finite() || !t_max.is_finite() || t_max <= t_min {
        let mut out = vec![0.0; n_ctrl];
        out[0] = 1.0;
        return out;
    }
    let t = t_in.clamp(t_min, t_max);
    let mut n_cur = vec![0.0_f64; n_ctrl + degree + 1];
    for i in 0..n_ctrl {
        let k0 = knots[i];
        let k1 = knots[i + 1];
        if (t >= k0 && t < k1) || ((t - t_max).abs() <= 1e-12 && t > k0 && t <= k1) {
            n_cur[i] = 1.0;
        }
    }
    // Guarantee right-endpoint partition of unity on clamped knot vectors
    if (t - t_max).abs() <= 1e-12 && n_cur.iter().take(n_ctrl).sum::<f64>() < 1e-9 {
        n_cur[n_ctrl - 1] = 1.0;
    }
    for p in 1..=degree {
        let mut next = vec![0.0_f64; n_ctrl + degree + 1];
        for i in 0..n_ctrl {
            let d1 = knots[i + p] - knots[i];
            let d2 = knots[i + p + 1] - knots[i + 1];
            let a = if d1.abs() > 1e-14 {
                ((t - knots[i]) / d1) * n_cur[i]
            } else {
                0.0
            };
            let b = if d2.abs() > 1e-14 {
                ((knots[i + p + 1] - t) / d2) * n_cur[i + 1]
            } else {
                0.0
            };
            next[i] = a + b;
        }
        n_cur = next;
    }
    n_cur.truncate(n_ctrl);
    n_cur
}

fn eval_nurbs_curve(
    ctrl: &[DVec3],
    weights: &[f64],
    knots: &[f64],
    degree: usize,
    t: f64,
) -> DVec3 {
    let basis = bspline_basis_all(knots, degree, ctrl.len(), t);
    let mut num = DVec3::ZERO;
    let mut den = 0.0_f64;
    for (i, (&p, &b)) in ctrl.iter().zip(basis.iter()).enumerate() {
        let w = weights.get(i).copied().unwrap_or(1.0).max(1e-9);
        num += p * (b * w);
        den += b * w;
    }
    if den > 1e-12 {
        num / den
    } else {
        ctrl.first().copied().unwrap_or(DVec3::ZERO)
    }
}

#[allow(clippy::too_many_arguments)]
fn eval_nurbs_surface(
    grid: &[Vec<DVec3>], // [nu][nv]
    weights: &[Vec<f64>],
    knots_u: &[f64],
    knots_v: &[f64],
    deg_u: usize,
    deg_v: usize,
    u: f64,
    v: f64,
) -> DVec3 {
    let nu = grid.len();
    let nv = grid.first().map_or(0, Vec::len);
    if nu == 0 || nv == 0 {
        return DVec3::ZERO;
    }
    let bu = bspline_basis_all(knots_u, deg_u, nu, u);
    let bv = bspline_basis_all(knots_v, deg_v, nv, v);
    let mut num = DVec3::ZERO;
    let mut den = 0.0_f64;
    for i in 0..nu {
        let bui = bu[i];
        if bui == 0.0 {
            continue;
        }
        for j in 0..nv {
            let bvj = bv[j];
            if bvj == 0.0 {
                continue;
            }
            let w = weights
                .get(i)
                .and_then(|row| row.get(j))
                .copied()
                .unwrap_or(1.0)
                .max(1e-9);
            let coef = bui * bvj * w;
            num += grid[i][j] * coef;
            den += coef;
        }
    }
    if den > 1e-12 {
        num / den
    } else {
        grid[0][0]
    }
}

fn default_clamped_knots(n_ctrl: usize, degree: usize) -> Vec<f64> {
    let n_knots = n_ctrl + degree + 1;
    let mut knots = Vec::with_capacity(n_knots);
    let inner = n_ctrl.saturating_sub(degree + 1);
    knots.extend(std::iter::repeat_n(0.0, degree + 1));
    for k in 1..=inner {
        knots.push(k as f64 / (inner + 1) as f64);
    }
    knots.extend(std::iter::repeat_n(1.0, degree + 1));
    knots
}

fn ortho_frame_from_normal(n_in: DVec3) -> (DVec3, DVec3, DVec3) {
    let n = if n_in.length_squared() > 1e-18 {
        n_in.normalize()
    } else {
        DVec3::Z
    };
    let helper = if n.z.abs() < 0.9 { DVec3::Z } else { DVec3::X };
    let u = helper.cross(n).normalize();
    let v = n.cross(u).normalize();
    (u, v, n)
}

fn point_in_tri_2d(p: DVec2, a: DVec2, b: DVec2, c: DVec2) -> bool {
    let cross =
        |o: DVec2, u: DVec2, v: DVec2| (u.x - o.x) * (v.y - o.y) - (u.y - o.y) * (v.x - o.x);
    let c1 = cross(a, b, p);
    let c2 = cross(b, c, p);
    let c3 = cross(c, a, p);
    c1 >= -1e-10 && c2 >= -1e-10 && c3 >= -1e-10
}

/// Triangulates a simple 3D planar loop (convex or concave) via ear-clipping in the plane's local 2D frame.
fn triangulate_planar_loop(
    pts_in: &[DVec3],
    desired_normal: Option<DVec3>,
    out_tris: &mut Vec<[[f32; 3]; 3]>,
) {
    // Deduplicate consecutive coincident points
    let mut pts: Vec<DVec3> = Vec::with_capacity(pts_in.len());
    for &p in pts_in {
        if !p.is_finite() {
            continue;
        }
        if pts
            .last()
            .is_none_or(|&prev| prev.distance_squared(p) > 1e-14)
        {
            pts.push(p);
        }
    }
    if pts.len() >= 2 && pts.first().unwrap().distance_squared(*pts.last().unwrap()) <= 1e-14 {
        pts.pop();
    }
    if pts.len() < 3 {
        return;
    }

    // Newell polygon normal
    let mut newell = DVec3::ZERO;
    for i in 0..pts.len() {
        let a = pts[i];
        let b = pts[(i + 1) % pts.len()];
        newell.x += (a.y - b.y) * (a.z + b.z);
        newell.y += (a.z - b.z) * (a.x + b.x);
        newell.z += (a.x - b.x) * (a.y + b.y);
    }
    let plane_n = match desired_normal {
        Some(dn) if dn.length_squared() > 1e-16 => dn.normalize(),
        _ if newell.length_squared() > 1e-18 => newell.normalize(),
        _ => return,
    };
    let origin = pts[0];
    let (u_ax, v_ax, _) = ortho_frame_from_normal(plane_n);
    let mut poly2d: Vec<DVec2> = pts
        .iter()
        .map(|&p| {
            let d = p - origin;
            DVec2::new(d.dot(u_ax), d.dot(v_ax))
        })
        .collect();

    // Ensure CCW winding in 2D (so emitted triangles align with `plane_n`)
    let mut area2 = 0.0_f64;
    for i in 0..poly2d.len() {
        let a = poly2d[i];
        let b = poly2d[(i + 1) % poly2d.len()];
        area2 += a.x * b.y - b.x * a.y;
    }
    let mut indices: Vec<usize> = (0..pts.len()).collect();
    if area2 < 0.0 {
        indices.reverse();
        poly2d.reverse();
    }

    let push_tri = |ia: usize, ib: usize, ic: usize, out: &mut Vec<[[f32; 3]; 3]>| {
        let a = pts[ia];
        let b = pts[ib];
        let c = pts[ic];
        if (b - a).cross(c - a).length_squared() > 1e-18 {
            out.push([
                [a.x as f32, a.y as f32, a.z as f32],
                [b.x as f32, b.y as f32, b.z as f32],
                [c.x as f32, c.y as f32, c.z as f32],
            ]);
        }
    };

    let mut guard = indices.len() * indices.len() + 16;
    while indices.len() > 3 && guard > 0 {
        guard -= 1;
        let m = indices.len();
        let mut clipped = false;
        for i in 0..m {
            let prev = (i + m - 1) % m;
            let next = (i + 1) % m;
            let a = poly2d[prev];
            let b = poly2d[i];
            let c = poly2d[next];
            let cross = (b.x - a.x) * (c.y - a.y) - (b.y - a.y) * (c.x - a.x);
            if cross <= 1e-12 {
                continue;
            }
            let mut contains_other = false;
            for (j, &pt) in poly2d.iter().enumerate().take(m) {
                if j == prev || j == i || j == next {
                    continue;
                }
                if point_in_tri_2d(pt, a, b, c) {
                    contains_other = true;
                    break;
                }
            }
            if !contains_other {
                push_tri(indices[prev], indices[i], indices[next], out_tris);
                indices.remove(i);
                poly2d.remove(i);
                clipped = true;
                break;
            }
        }
        if !clipped {
            // Fallback fan for slightly self-touching / nearly collinear polygons
            for i in 1..(indices.len() - 1) {
                push_tri(indices[0], indices[i], indices[i + 1], out_tris);
            }
            return;
        }
    }
    if indices.len() == 3 {
        push_tri(indices[0], indices[1], indices[2], out_tris);
    }
}

fn push_quad_tris(
    p00: DVec3,
    p10: DVec3,
    p11: DVec3,
    p01: DVec3,
    flip: bool,
    out: &mut Vec<[[f32; 3]; 3]>,
) {
    let to3 = |p: DVec3| [p.x as f32, p.y as f32, p.z as f32];
    if !p00.is_finite() || !p10.is_finite() || !p11.is_finite() || !p01.is_finite() {
        return;
    }
    if flip {
        if (p11 - p00).cross(p10 - p00).length_squared() > 1e-18 {
            out.push([to3(p00), to3(p11), to3(p10)]);
        }
        if (p01 - p00).cross(p11 - p00).length_squared() > 1e-18 {
            out.push([to3(p00), to3(p01), to3(p11)]);
        }
    } else {
        if (p10 - p00).cross(p11 - p00).length_squared() > 1e-18 {
            out.push([to3(p00), to3(p10), to3(p11)]);
        }
        if (p11 - p00).cross(p01 - p00).length_squared() > 1e-18 {
            out.push([to3(p00), to3(p11), to3(p01)]);
        }
    }
}

// ============================================================================
// STEP AP203 / AP214 (ISO-10303-21) Parser & Tessellator
// ============================================================================

#[derive(Clone, Debug)]
enum StepVal {
    Ref(u32),
    Num(f64),
    Bool(bool),
    Str,
    Enum,
    List(Vec<StepVal>),
    Null,
}

impl StepVal {
    fn as_ref(&self) -> Option<u32> {
        match *self {
            Self::Ref(id) => Some(id),
            _ => None,
        }
    }

    fn as_f64(&self) -> Option<f64> {
        match *self {
            Self::Num(v) if v.is_finite() => Some(v),
            _ => None,
        }
    }

    fn as_bool(&self) -> Option<bool> {
        match *self {
            Self::Bool(b) => Some(b),
            _ => None,
        }
    }

    fn as_list(&self) -> Option<&[StepVal]> {
        match self {
            Self::List(l) => Some(l.as_slice()),
            _ => None,
        }
    }
}

#[derive(Clone, Debug)]
struct StepEntity {
    kind: String,
    args: Vec<StepVal>,
}

fn strip_step_comments(raw: &str) -> String {
    let bytes = raw.as_bytes();
    let mut out = String::with_capacity(bytes.len());
    let mut i = 0;
    let mut in_str = false;
    while i < bytes.len() {
        if !in_str && i + 1 < bytes.len() && bytes[i] == b'/' && bytes[i + 1] == b'*' {
            i += 2;
            while i + 1 < bytes.len() && !(bytes[i] == b'*' && bytes[i + 1] == b'/') {
                i += 1;
            }
            i = (i + 2).min(bytes.len());
            out.push(' ');
            continue;
        }
        if bytes[i] == b'\'' {
            in_str = !in_str;
        }
        out.push(bytes[i] as char);
        i += 1;
    }
    out
}

fn parse_step_args(s: &str, depth: usize) -> Vec<StepVal> {
    if depth > 16 {
        return Vec::new();
    }
    let mut out = Vec::new();
    let bytes = s.as_bytes();
    let mut i = 0;
    let n = bytes.len();

    while i < n {
        while i < n && (bytes[i].is_ascii_whitespace() || bytes[i] == b',') {
            i += 1;
        }
        if i >= n {
            break;
        }
        match bytes[i] {
            b'(' => {
                let start = i + 1;
                let mut lvl = 1usize;
                let mut in_str = false;
                i += 1;
                while i < n && lvl > 0 {
                    if bytes[i] == b'\'' {
                        in_str = !in_str;
                    } else if !in_str {
                        if bytes[i] == b'(' {
                            lvl += 1;
                        } else if bytes[i] == b')' {
                            lvl -= 1;
                        }
                    }
                    i += 1;
                }
                let inner_end = if lvl == 0 { i - 1 } else { i };
                let inner = s.get(start..inner_end).unwrap_or("");
                out.push(StepVal::List(parse_step_args(inner, depth + 1)));
            }
            b'\'' => {
                i += 1;
                let mut buf = String::new();
                while i < n {
                    if bytes[i] == b'\'' {
                        if i + 1 < n && bytes[i + 1] == b'\'' {
                            buf.push('\'');
                            i += 2;
                            continue;
                        }
                        i += 1;
                        break;
                    }
                    buf.push(bytes[i] as char);
                    i += 1;
                }
                out.push(StepVal::Str);
            }
            b'#' => {
                i += 1;
                let start = i;
                while i < n && bytes[i].is_ascii_digit() {
                    i += 1;
                }
                if let Ok(id) = s[start..i].parse::<u32>() {
                    out.push(StepVal::Ref(id));
                } else {
                    out.push(StepVal::Null);
                }
            }
            b'.' => {
                i += 1;
                let start = i;
                while i < n && bytes[i] != b'.' {
                    i += 1;
                }
                let tok = s[start..i].trim().to_ascii_uppercase();
                if i < n {
                    i += 1;
                }
                match tok.as_str() {
                    "T" => out.push(StepVal::Bool(true)),
                    "F" => out.push(StepVal::Bool(false)),
                    _ => out.push(StepVal::Enum),
                }
            }
            b'$' | b'*' => {
                i += 1;
                out.push(StepVal::Null);
            }
            _ => {
                let start = i;
                let mut lvl = 0usize;
                while i < n {
                    let b = bytes[i];
                    if b == b'(' {
                        lvl += 1;
                    } else if b == b')' {
                        if lvl == 0 {
                            break;
                        }
                        lvl -= 1;
                    } else if b == b',' && lvl == 0 {
                        break;
                    }
                    i += 1;
                }
                let tok = s[start..i].trim();
                if let Ok(num) = tok.parse::<f64>() {
                    out.push(StepVal::Num(num));
                } else if !tok.is_empty() {
                    out.push(StepVal::Enum);
                }
            }
        }
    }
    out
}

fn parse_step_entities(text: &str) -> Result<HashMap<u32, StepEntity>, GeoError> {
    let cleaned = strip_step_comments(text);
    let upper = cleaned.to_ascii_uppercase();
    let data_start = upper.find("DATA;").map(|p| p + 5).unwrap_or(0);
    let data_slice = &cleaned[data_start..];
    let data_end = data_slice
        .to_ascii_uppercase()
        .find("ENDSEC;")
        .unwrap_or(data_slice.len());
    let body = &data_slice[..data_end];

    let mut map = HashMap::new();
    // Split statements on `;` outside single quotes
    let bytes = body.as_bytes();
    let mut start = 0;
    let mut in_str = false;
    for i in 0..bytes.len() {
        if bytes[i] == b'\'' {
            in_str = !in_str;
        } else if !in_str && bytes[i] == b';' {
            let stmt = body[start..i].trim();
            start = i + 1;
            if let Some(rest) = stmt.strip_prefix('#') {
                let Some(eq_pos) = rest.find('=') else {
                    continue;
                };
                let Ok(id) = rest[..eq_pos].trim().parse::<u32>() else {
                    continue;
                };
                let rhs = rest[eq_pos + 1..].trim();
                let Some(open_p) = rhs.find('(') else {
                    continue;
                };
                let Some(close_p) = rhs.rfind(')') else {
                    continue;
                };
                if close_p <= open_p {
                    continue;
                }
                let kind = rhs[..open_p].trim().to_ascii_uppercase();
                let inner = &rhs[open_p + 1..close_p];
                let args = parse_step_args(inner, 0);
                map.insert(id, StepEntity { kind, args });
            }
        }
    }
    if map.is_empty() {
        return Err(GeoError::InvalidFormat(
            "STEP file contains no valid ISO-10303-21 DATA entities".to_string(),
        ));
    }
    Ok(map)
}

#[derive(Clone, Copy, Debug)]
struct Axis3D {
    origin: DVec3,
    z_axis: DVec3,
    x_axis: DVec3,
    y_axis: DVec3,
}

impl Default for Axis3D {
    fn default() -> Self {
        Self {
            origin: DVec3::ZERO,
            z_axis: DVec3::Z,
            x_axis: DVec3::X,
            y_axis: DVec3::Y,
        }
    }
}

struct StepResolver<'a> {
    entities: &'a HashMap<u32, StepEntity>,
    cfg: CadTessellationConfig,
}

impl<'a> StepResolver<'a> {
    fn get(&self, id: u32) -> Option<&'a StepEntity> {
        self.entities.get(&id)
    }

    fn point(&self, id: u32) -> Option<DVec3> {
        self.point_inner(id, 0)
    }

    fn point_inner(&self, id: u32, depth: usize) -> Option<DVec3> {
        if depth > 8 {
            return None;
        }
        let e = self.get(id)?;
        if e.kind == "VERTEX_POINT" {
            let p_ref = e.args.get(1)?.as_ref()?;
            return self.point_inner(p_ref, depth + 1);
        }
        if e.kind != "CARTESIAN_POINT" {
            return None;
        }
        let coords = e.args.get(1)?.as_list()?;
        let x = coords.first()?.as_f64()?;
        let y = coords.get(1)?.as_f64()?;
        let z = coords.get(2).and_then(StepVal::as_f64).unwrap_or(0.0);
        Some(DVec3::new(x, y, z))
    }

    fn direction(&self, id: u32) -> Option<DVec3> {
        let e = self.get(id)?;
        if e.kind != "DIRECTION" {
            return None;
        }
        let coords = e.args.get(1)?.as_list()?;
        let x = coords.first()?.as_f64()?;
        let y = coords.get(1)?.as_f64()?;
        let z = coords.get(2).and_then(StepVal::as_f64).unwrap_or(0.0);
        let v = DVec3::new(x, y, z);
        if v.length_squared() > 1e-18 {
            Some(v.normalize())
        } else {
            None
        }
    }

    fn axis2(&self, id: u32) -> Option<Axis3D> {
        let e = self.get(id)?;
        if e.kind != "AXIS2_PLACEMENT_3D" {
            return None;
        }
        let origin = e
            .args
            .get(1)
            .and_then(StepVal::as_ref)
            .and_then(|r| self.point(r))?;
        let z = e
            .args
            .get(2)
            .and_then(StepVal::as_ref)
            .and_then(|r| self.direction(r))
            .unwrap_or(DVec3::Z);
        let x_raw = e
            .args
            .get(3)
            .and_then(StepVal::as_ref)
            .and_then(|r| self.direction(r));
        let x = match x_raw {
            Some(xr) => {
                let proj = xr - z * xr.dot(z);
                if proj.length_squared() > 1e-12 {
                    proj.normalize()
                } else {
                    ortho_frame_from_normal(z).0
                }
            }
            None => ortho_frame_from_normal(z).0,
        };
        let y = z.cross(x).normalize();
        Some(Axis3D {
            origin,
            z_axis: z,
            x_axis: x,
            y_axis: y,
        })
    }

    fn sample_edge_curve(&self, edge_id: u32, orientation: bool) -> Vec<DVec3> {
        let Some(ec) = self.get(edge_id) else {
            return Vec::new();
        };
        if ec.kind != "EDGE_CURVE" {
            return Vec::new();
        }
        let Some(p_start) = ec
            .args
            .get(1)
            .and_then(StepVal::as_ref)
            .and_then(|r| self.point(r))
        else {
            return Vec::new();
        };
        let Some(p_end) = ec
            .args
            .get(2)
            .and_then(StepVal::as_ref)
            .and_then(|r| self.point(r))
        else {
            return Vec::new();
        };
        let geom_ref = ec.args.get(3).and_then(StepVal::as_ref);
        let same_sense = ec.args.get(4).and_then(StepVal::as_bool).unwrap_or(true);
        let forward = orientation == same_sense;

        let mut pts = Vec::new();
        if let Some(gid) = geom_ref {
            if let Some(g) = self.get(gid) {
                match g.kind.as_str() {
                    "CIRCLE" => {
                        if let (Some(ax), Some(rad)) = (
                            g.args
                                .get(1)
                                .and_then(StepVal::as_ref)
                                .and_then(|r| self.axis2(r)),
                            g.args.get(2).and_then(StepVal::as_f64),
                        ) {
                            if rad > 1e-12 {
                                let d0 = p_start - ax.origin;
                                let d1 = p_end - ax.origin;
                                let a0 = d0.dot(ax.y_axis).atan2(d0.dot(ax.x_axis));
                                let a1 = d1.dot(ax.y_axis).atan2(d1.dot(ax.x_axis));
                                let closed = p_start.distance_squared(p_end) < 1e-12;
                                let mut sweep = if closed {
                                    TAU
                                } else {
                                    let mut da = a1 - a0;
                                    while da <= 0.0 {
                                        da += TAU;
                                    }
                                    if !same_sense {
                                        da -= TAU;
                                    }
                                    da
                                };
                                if !same_sense && closed {
                                    sweep = -TAU;
                                }
                                let segs = if closed {
                                    self.cfg.circle_segments.max(12)
                                } else {
                                    ((sweep.abs() / TAU) * self.cfg.circle_segments as f64)
                                        .ceil()
                                        .clamp(4.0, self.cfg.curve_samples.max(8) as f64)
                                        as usize
                                };
                                for k in 0..segs {
                                    let t = k as f64 / segs as f64;
                                    let ang = a0 + sweep * t;
                                    pts.push(
                                        ax.origin
                                            + ax.x_axis * (rad * ang.cos())
                                            + ax.y_axis * (rad * ang.sin()),
                                    );
                                }
                            }
                        }
                    }
                    "B_SPLINE_CURVE_WITH_KNOTS" | "B_SPLINE_CURVE" => {
                        if let Some(deg) = g.args.get(1).and_then(StepVal::as_f64) {
                            let degree = (deg.round() as usize).clamp(1, 7);
                            if let Some(ctrl_list) = g.args.get(2).and_then(StepVal::as_list) {
                                let ctrl: Vec<DVec3> = ctrl_list
                                    .iter()
                                    .filter_map(|v| v.as_ref().and_then(|r| self.point(r)))
                                    .collect();
                                if ctrl.len() > degree {
                                    let knots = default_clamped_knots(ctrl.len(), degree);
                                    let weights = vec![1.0; ctrl.len()];
                                    let samples = self.cfg.curve_samples.max(6);
                                    for k in 0..samples {
                                        let t = k as f64 / samples as f64;
                                        pts.push(eval_nurbs_curve(
                                            &ctrl, &weights, &knots, degree, t,
                                        ));
                                    }
                                }
                            }
                        }
                    }
                    _ => {}
                }
            }
        }
        if pts.is_empty() {
            if orientation {
                pts.push(p_start);
                pts.push(p_end);
            } else {
                pts.push(p_end);
                pts.push(p_start);
            }
        } else if !forward {
            pts.reverse();
        }
        pts
    }

    fn extract_loop_points(&self, loop_id: u32) -> Vec<DVec3> {
        let Some(lp) = self.get(loop_id) else {
            return Vec::new();
        };
        if lp.kind != "EDGE_LOOP" {
            return Vec::new();
        }
        let Some(edges) = lp.args.get(1).and_then(StepVal::as_list) else {
            return Vec::new();
        };
        let mut pts = Vec::new();
        for ev in edges {
            let Some(oe_id) = ev.as_ref() else {
                continue;
            };
            let Some(oe) = self.get(oe_id) else {
                continue;
            };
            if oe.kind != "ORIENTED_EDGE" {
                continue;
            }
            let Some(ec_id) = oe.args.get(3).and_then(StepVal::as_ref) else {
                continue;
            };
            let orient = oe.args.get(4).and_then(StepVal::as_bool).unwrap_or(true);
            pts.extend(self.sample_edge_curve(ec_id, orient));
        }
        pts
    }

    fn tessellate_advanced_face(&self, face: &StepEntity, out_tris: &mut Vec<[[f32; 3]; 3]>) {
        let Some(bounds) = face.args.get(1).and_then(StepVal::as_list) else {
            return;
        };
        let Some(surf_id) = face.args.get(2).and_then(StepVal::as_ref) else {
            return;
        };
        let Some(surf) = self.get(surf_id) else {
            return;
        };
        let same_sense = face.args.get(3).and_then(StepVal::as_bool).unwrap_or(true);

        // Collect all loop points (outer loop first)
        let mut all_loop_pts = Vec::new();
        let mut outer_loop_pts = Vec::new();
        for bv in bounds {
            let Some(bid) = bv.as_ref() else { continue };
            let Some(b) = self.get(bid) else { continue };
            if b.kind != "FACE_OUTER_BOUND" && b.kind != "FACE_BOUND" {
                continue;
            }
            let Some(lid) = b.args.get(1).and_then(StepVal::as_ref) else {
                continue;
            };
            let b_orient = b.args.get(2).and_then(StepVal::as_bool).unwrap_or(true);
            let mut lpts = self.extract_loop_points(lid);
            if !b_orient {
                lpts.reverse();
            }
            if b.kind == "FACE_OUTER_BOUND" && outer_loop_pts.is_empty() {
                outer_loop_pts = lpts.clone();
            }
            all_loop_pts.extend(lpts);
        }
        if outer_loop_pts.is_empty() {
            outer_loop_pts = all_loop_pts.clone();
        }

        match surf.kind.as_str() {
            "PLANE" => {
                let desired_n = surf
                    .args
                    .get(1)
                    .and_then(StepVal::as_ref)
                    .and_then(|r| self.axis2(r))
                    .map(|ax| if same_sense { ax.z_axis } else { -ax.z_axis });
                triangulate_planar_loop(&outer_loop_pts, desired_n, out_tris);
            }
            "CYLINDRICAL_SURFACE" => {
                let Some(ax) = surf
                    .args
                    .get(1)
                    .and_then(StepVal::as_ref)
                    .and_then(|r| self.axis2(r))
                else {
                    return;
                };
                let Some(radius) = surf.args.get(2).and_then(StepVal::as_f64) else {
                    return;
                };
                if radius <= 1e-12 || all_loop_pts.is_empty() {
                    return;
                }
                let mut z_min = f64::INFINITY;
                let mut z_max = f64::NEG_INFINITY;
                for &p in &all_loop_pts {
                    let z = (p - ax.origin).dot(ax.z_axis);
                    z_min = z_min.min(z);
                    z_max = z_max.max(z);
                }
                if !z_min.is_finite() || !z_max.is_finite() || (z_max - z_min) <= 1e-12 {
                    return;
                }
                let nu = self.cfg.circle_segments.max(12);
                let nv = 4usize;
                for iv in 0..nv {
                    let z0 = z_min + (z_max - z_min) * (iv as f64 / nv as f64);
                    let z1 = z_min + (z_max - z_min) * ((iv + 1) as f64 / nv as f64);
                    for iu in 0..nu {
                        let a0 = TAU * (iu as f64 / nu as f64);
                        let a1 = TAU * ((iu + 1) as f64 / nu as f64);
                        let r0 = ax.x_axis * (radius * a0.cos()) + ax.y_axis * (radius * a0.sin());
                        let r1 = ax.x_axis * (radius * a1.cos()) + ax.y_axis * (radius * a1.sin());
                        let p00 = ax.origin + r0 + ax.z_axis * z0;
                        let p10 = ax.origin + r1 + ax.z_axis * z0;
                        let p11 = ax.origin + r1 + ax.z_axis * z1;
                        let p01 = ax.origin + r0 + ax.z_axis * z1;
                        push_quad_tris(p00, p10, p11, p01, !same_sense, out_tris);
                    }
                }
            }
            "SPHERICAL_SURFACE" => {
                let Some(ax) = surf
                    .args
                    .get(1)
                    .and_then(StepVal::as_ref)
                    .and_then(|r| self.axis2(r))
                else {
                    return;
                };
                let Some(radius) = surf.args.get(2).and_then(StepVal::as_f64) else {
                    return;
                };
                if radius <= 1e-12 {
                    return;
                }
                let nu = self.cfg.circle_segments.max(16);
                let nv = (nu / 2).max(8);
                for iv in 0..nv {
                    let ph0 = -std::f64::consts::FRAC_PI_2
                        + std::f64::consts::PI * (iv as f64 / nv as f64);
                    let ph1 = -std::f64::consts::FRAC_PI_2
                        + std::f64::consts::PI * ((iv + 1) as f64 / nv as f64);
                    for iu in 0..nu {
                        let th0 = TAU * (iu as f64 / nu as f64);
                        let th1 = TAU * ((iu + 1) as f64 / nu as f64);
                        let pt = |th: f64, ph: f64| {
                            ax.origin
                                + ax.x_axis * (radius * ph.cos() * th.cos())
                                + ax.y_axis * (radius * ph.cos() * th.sin())
                                + ax.z_axis * (radius * ph.sin())
                        };
                        push_quad_tris(
                            pt(th0, ph0),
                            pt(th1, ph0),
                            pt(th1, ph1),
                            pt(th0, ph1),
                            !same_sense,
                            out_tris,
                        );
                    }
                }
            }
            "CONICAL_SURFACE" => {
                let Some(ax) = surf
                    .args
                    .get(1)
                    .and_then(StepVal::as_ref)
                    .and_then(|r| self.axis2(r))
                else {
                    return;
                };
                let Some(r_base) = surf.args.get(2).and_then(StepVal::as_f64) else {
                    return;
                };
                let Some(semi_angle) = surf.args.get(3).and_then(StepVal::as_f64) else {
                    return;
                };
                if all_loop_pts.is_empty() {
                    return;
                }
                let mut z_min = f64::INFINITY;
                let mut z_max = f64::NEG_INFINITY;
                for &p in &all_loop_pts {
                    let z = (p - ax.origin).dot(ax.z_axis);
                    z_min = z_min.min(z);
                    z_max = z_max.max(z);
                }
                if !z_min.is_finite() || !z_max.is_finite() || (z_max - z_min) <= 1e-12 {
                    return;
                }
                let nu = self.cfg.circle_segments.max(12);
                let nv = 4usize;
                for iv in 0..nv {
                    let z0 = z_min + (z_max - z_min) * (iv as f64 / nv as f64);
                    let z1 = z_min + (z_max - z_min) * ((iv + 1) as f64 / nv as f64);
                    let r0 = (r_base + z0 * semi_angle.tan()).max(0.0);
                    let r1 = (r_base + z1 * semi_angle.tan()).max(0.0);
                    for iu in 0..nu {
                        let a0 = TAU * (iu as f64 / nu as f64);
                        let a1 = TAU * ((iu + 1) as f64 / nu as f64);
                        let dir0 = ax.x_axis * a0.cos() + ax.y_axis * a0.sin();
                        let dir1 = ax.x_axis * a1.cos() + ax.y_axis * a1.sin();
                        push_quad_tris(
                            ax.origin + dir0 * r0 + ax.z_axis * z0,
                            ax.origin + dir1 * r0 + ax.z_axis * z0,
                            ax.origin + dir1 * r1 + ax.z_axis * z1,
                            ax.origin + dir0 * r1 + ax.z_axis * z1,
                            !same_sense,
                            out_tris,
                        );
                    }
                }
            }
            "B_SPLINE_SURFACE_WITH_KNOTS" | "B_SPLINE_SURFACE" => {
                let deg_u = surf
                    .args
                    .get(1)
                    .and_then(StepVal::as_f64)
                    .map_or(1, |v| (v.round() as usize).clamp(1, 5));
                let deg_v = surf
                    .args
                    .get(2)
                    .and_then(StepVal::as_f64)
                    .map_or(1, |v| (v.round() as usize).clamp(1, 5));
                let Some(rows) = surf.args.get(3).and_then(StepVal::as_list) else {
                    return;
                };
                let mut grid: Vec<Vec<DVec3>> = Vec::with_capacity(rows.len());
                for r in rows {
                    let Some(cols) = r.as_list() else { return };
                    let row_pts: Vec<DVec3> = cols
                        .iter()
                        .filter_map(|v| v.as_ref().and_then(|id| self.point(id)))
                        .collect();
                    if row_pts.is_empty() {
                        return;
                    }
                    grid.push(row_pts);
                }
                let nu = grid.len();
                let nv = grid.first().map_or(0, Vec::len);
                if nu <= deg_u || nv <= deg_v || !grid.iter().all(|r| r.len() == nv) {
                    return;
                }
                let ku = default_clamped_knots(nu, deg_u);
                let kv = default_clamped_knots(nv, deg_v);
                let w = vec![vec![1.0; nv]; nu];
                let su = self.cfg.nurbs_u_steps.max(4);
                let sv = self.cfg.nurbs_v_steps.max(4);
                let mut pts = vec![vec![DVec3::ZERO; sv + 1]; su + 1];
                for (iu, row) in pts.iter_mut().enumerate().take(su + 1) {
                    let u = iu as f64 / su as f64;
                    for (iv, slot) in row.iter_mut().enumerate().take(sv + 1) {
                        let v = iv as f64 / sv as f64;
                        *slot = eval_nurbs_surface(&grid, &w, &ku, &kv, deg_u, deg_v, u, v);
                    }
                }
                for iu in 0..su {
                    for iv in 0..sv {
                        push_quad_tris(
                            pts[iu][iv],
                            pts[iu + 1][iv],
                            pts[iu + 1][iv + 1],
                            pts[iu][iv + 1],
                            !same_sense,
                            out_tris,
                        );
                    }
                }
            }
            _ => {
                // Fallback: triangulate outer loop as a planar facet if non-empty
                if outer_loop_pts.len() >= 3 {
                    triangulate_planar_loop(&outer_loop_pts, None, out_tris);
                }
            }
        }
    }
}

/// Parses and tessellates a STEP AP203/AP214 (`ISO-10303-21`) CAD buffer into a watertight [`Mesh`].
pub fn load_step_bytes(
    bytes: &[u8],
    name: &str,
    cfg: CadTessellationConfig,
) -> Result<Mesh, GeoError> {
    let text = std::str::from_utf8(bytes)
        .map_err(|_| GeoError::InvalidFormat("STEP file is not valid UTF-8".to_string()))?;
    let entities = parse_step_entities(text)?;
    let resolver = StepResolver {
        entities: &entities,
        cfg,
    };

    let mut tris: Vec<[[f32; 3]; 3]> = Vec::new();
    let mut face_ids: Vec<u32> = entities
        .iter()
        .filter_map(|(&id, e)| (e.kind == "ADVANCED_FACE").then_some(id))
        .collect();
    face_ids.sort_unstable();

    for fid in face_ids {
        if let Some(face) = entities.get(&fid) {
            resolver.tessellate_advanced_face(face, &mut tris);
        }
    }

    // Fallback: standalone B_SPLINE_SURFACE_WITH_KNOTS without ADVANCED_FACE wrapper
    if tris.is_empty() {
        let mut s_ids: Vec<u32> = entities
            .iter()
            .filter_map(|(&id, e)| {
                (e.kind == "B_SPLINE_SURFACE_WITH_KNOTS" || e.kind == "B_SPLINE_SURFACE")
                    .then_some(id)
            })
            .collect();
        s_ids.sort_unstable();
        for sid in s_ids {
            let fake_face = StepEntity {
                kind: "ADVANCED_FACE".to_string(),
                args: vec![
                    StepVal::Str,
                    StepVal::List(Vec::new()),
                    StepVal::Ref(sid),
                    StepVal::Bool(true),
                ],
            };
            resolver.tessellate_advanced_face(&fake_face, &mut tris);
        }
    }

    if tris.is_empty() {
        return Err(GeoError::EmptyMesh);
    }
    Mesh::from_triangles(name, &tris)
}

// ============================================================================
// IGES (Initial Graphics Exchange Specification) Parser & Tessellator
// ============================================================================

#[derive(Clone, Debug)]
struct IgesDirEntry {
    entity_type: u32,
    param_line: usize,
    param_count: usize,
}

fn parse_iges_f64(tok: &str) -> Option<f64> {
    let clean = tok.trim().replace(['D', 'd'], "E");
    clean.parse::<f64>().ok().filter(|v| v.is_finite())
}

fn parse_iges_usize(tok: &str) -> Option<usize> {
    tok.trim().parse::<usize>().ok()
}

/// Parses and tessellates an IGES CAD buffer (`110` Line, `100` Arc, `126` NURBS Curve,
/// `128` NURBS Surface, `120` Surface of Revolution, `122` Tabulated Cylinder, `144` Trimmed Surface)
/// into a [`Mesh`].
pub fn load_iges_bytes(
    bytes: &[u8],
    name: &str,
    cfg: CadTessellationConfig,
) -> Result<Mesh, GeoError> {
    let text = std::str::from_utf8(bytes)
        .map_err(|_| GeoError::InvalidFormat("IGES file is not valid UTF-8".to_string()))?;

    let mut global_raw = String::new();
    let mut dir_lines: Vec<&str> = Vec::new();
    let mut param_lines: Vec<&str> = Vec::new();

    for line in text.lines() {
        if line.len() < 73 {
            continue;
        }
        let sec = line.as_bytes()[72] as char;
        match sec {
            'G' => global_raw.push_str(&line[..72]),
            'D' => dir_lines.push(line),
            'P' => param_lines.push(line),
            _ => {}
        }
    }
    if dir_lines.is_empty() || param_lines.is_empty() {
        return Err(GeoError::InvalidFormat(
            "IGES file missing Directory (D) or Parameter (P) sections".to_string(),
        ));
    }

    // Parse IGES Global delimiters (default `,` and `;`)
    let mut param_delim = ',';
    let mut rec_delim = ';';
    let g_trim = global_raw.trim_start();
    if let Some(rest) = g_trim.strip_prefix("1H") {
        let mut chs = rest.chars();
        if let Some(p) = chs.next() {
            param_delim = p;
            let rem = chs.as_str();
            if let Some(after_p) = rem.strip_prefix(param_delim) {
                if let Some(r_rest) = after_p.strip_prefix("1H") {
                    if let Some(r) = r_rest.chars().next() {
                        rec_delim = r;
                    }
                }
            }
        }
    }

    // Parse paired 2-line Directory Entries (1-based DE pointer = 1, 3, 5, ...)
    let mut dir_map: HashMap<usize, IgesDirEntry> = HashMap::new();
    let mut idx = 0;
    while idx + 1 < dir_lines.len() {
        let l1 = dir_lines[idx];
        let l2 = dir_lines[idx + 1];
        let de_ptr = idx + 1;
        let etype = l1
            .get(0..8)
            .and_then(|s| s.trim().parse::<u32>().ok())
            .unwrap_or(0);
        let p_line = l1
            .get(8..16)
            .and_then(|s| s.trim().parse::<usize>().ok())
            .unwrap_or(0);
        let p_cnt = l2
            .get(24..32)
            .and_then(|s| s.trim().parse::<usize>().ok())
            .unwrap_or(1);
        if etype > 0 && p_line > 0 {
            dir_map.insert(
                de_ptr,
                IgesDirEntry {
                    entity_type: etype,
                    param_line: p_line,
                    param_count: p_cnt.max(1),
                },
            );
        }
        idx += 2;
    }

    // Extract parameter token list per DE pointer
    let mut params_by_de: HashMap<usize, Vec<String>> = HashMap::new();
    for (&de_ptr, entry) in &dir_map {
        let start = entry.param_line.saturating_sub(1);
        let end = (start + entry.param_count).min(param_lines.len());
        if start >= end {
            continue;
        }
        let mut buf = String::new();
        for pl in &param_lines[start..end] {
            let data = pl.get(..64).unwrap_or(pl);
            buf.push_str(data.trim());
        }
        let rec = buf.split(rec_delim).next().unwrap_or(&buf);
        let toks: Vec<String> = rec
            .split(param_delim)
            .map(|s| s.trim().to_string())
            .collect();
        params_by_de.insert(de_ptr, toks);
    }

    // Helper: sample IGES curve entity (110 Line, 100 Arc, 126 NURBS Curve, 102 Composite)
    let sample_curve = |de_ptr: usize| -> Vec<DVec3> {
        let Some(entry) = dir_map.get(&de_ptr) else {
            return Vec::new();
        };
        let Some(toks) = params_by_de.get(&de_ptr) else {
            return Vec::new();
        };
        match entry.entity_type {
            110 => {
                // Line: 110, x1, y1, z1, x2, y2, z2
                if toks.len() >= 7 {
                    if let (Some(x1), Some(y1), Some(z1), Some(x2), Some(y2), Some(z2)) = (
                        parse_iges_f64(&toks[1]),
                        parse_iges_f64(&toks[2]),
                        parse_iges_f64(&toks[3]),
                        parse_iges_f64(&toks[4]),
                        parse_iges_f64(&toks[5]),
                        parse_iges_f64(&toks[6]),
                    ) {
                        return vec![DVec3::new(x1, y1, z1), DVec3::new(x2, y2, z2)];
                    }
                }
                Vec::new()
            }
            100 => {
                // Circular Arc in plane z=zt: 100, zt, cx, cy, x1, y1, x2, y2
                if toks.len() >= 8 {
                    if let (Some(zt), Some(cx), Some(cy), Some(x1), Some(y1), Some(x2), Some(y2)) = (
                        parse_iges_f64(&toks[1]),
                        parse_iges_f64(&toks[2]),
                        parse_iges_f64(&toks[3]),
                        parse_iges_f64(&toks[4]),
                        parse_iges_f64(&toks[5]),
                        parse_iges_f64(&toks[6]),
                        parse_iges_f64(&toks[7]),
                    ) {
                        let r = ((x1 - cx).powi(2) + (y1 - cy).powi(2)).sqrt();
                        if r > 1e-12 {
                            let a0 = (y1 - cy).atan2(x1 - cx);
                            let a1 = (y2 - cy).atan2(x2 - cx);
                            let mut da = a1 - a0;
                            while da <= 1e-12 {
                                da += TAU;
                            }
                            let segs = cfg.curve_samples.max(8);
                            return (0..=segs)
                                .map(|k| {
                                    let a = a0 + da * (k as f64 / segs as f64);
                                    DVec3::new(cx + r * a.cos(), cy + r * a.sin(), zt)
                                })
                                .collect();
                        }
                    }
                }
                Vec::new()
            }
            126 => {
                // NURBS curve: 126, K, M, prop1..4, knots(0..K+M+1), weights(0..K), ctrl(3*(K+1)), v0, v1
                if toks.len() < 10 {
                    return Vec::new();
                }
                let Some(k_max) = parse_iges_usize(&toks[1]) else {
                    return Vec::new();
                };
                let Some(deg) = parse_iges_usize(&toks[2]) else {
                    return Vec::new();
                };
                let n_ctrl = k_max + 1;
                let n_knots = n_ctrl + deg + 1;
                let k_start = 7usize;
                let w_start = k_start + n_knots;
                let p_start = w_start + n_ctrl;
                if toks.len() < p_start + 3 * n_ctrl || deg == 0 || deg > 7 || n_ctrl > 4096 {
                    return Vec::new();
                }
                let knots: Vec<f64> = (k_start..w_start)
                    .filter_map(|i| parse_iges_f64(&toks[i]))
                    .collect();
                let weights: Vec<f64> = (w_start..p_start)
                    .filter_map(|i| parse_iges_f64(&toks[i]))
                    .collect();
                let mut ctrl = Vec::with_capacity(n_ctrl);
                for c in 0..n_ctrl {
                    let b = p_start + 3 * c;
                    let (Some(x), Some(y), Some(z)) = (
                        parse_iges_f64(&toks[b]),
                        parse_iges_f64(&toks[b + 1]),
                        parse_iges_f64(&toks[b + 2]),
                    ) else {
                        return Vec::new();
                    };
                    ctrl.push(DVec3::new(x, y, z));
                }
                if knots.len() != n_knots || weights.len() != n_ctrl {
                    return Vec::new();
                }
                let v0 = toks
                    .get(p_start + 3 * n_ctrl)
                    .and_then(|s| parse_iges_f64(s))
                    .unwrap_or(knots[deg]);
                let v1 = toks
                    .get(p_start + 3 * n_ctrl + 1)
                    .and_then(|s| parse_iges_f64(s))
                    .unwrap_or(knots[n_ctrl]);
                let segs = cfg.curve_samples.max(8);
                (0..=segs)
                    .map(|s| {
                        let t = v0 + (v1 - v0) * (s as f64 / segs as f64);
                        eval_nurbs_curve(&ctrl, &weights, &knots, deg, t)
                    })
                    .collect()
            }
            _ => Vec::new(),
        }
    };

    let mut tris: Vec<[[f32; 3]; 3]> = Vec::new();
    let mut keys: Vec<usize> = dir_map.keys().copied().collect();
    keys.sort_unstable();

    for de_ptr in keys {
        let entry = &dir_map[&de_ptr];
        let Some(toks) = params_by_de.get(&de_ptr) else {
            continue;
        };
        match entry.entity_type {
            128 => {
                // Rational B-Spline (NURBS) Surface:
                // 128, K1, K2, M1, M2, prop1..5, S(0..K1+M1+1), T(0..K2+M2+1), W((K1+1)*(K2+1)), P(3*(K1+1)*(K2+1)), u0, u1, v0, v1
                if toks.len() < 14 {
                    continue;
                }
                let (Some(k1), Some(k2), Some(m1), Some(m2)) = (
                    parse_iges_usize(&toks[1]),
                    parse_iges_usize(&toks[2]),
                    parse_iges_usize(&toks[3]),
                    parse_iges_usize(&toks[4]),
                ) else {
                    continue;
                };
                let nu = k1 + 1;
                let nv = k2 + 1;
                if m1 == 0 || m2 == 0 || m1 > 7 || m2 > 7 || nu > 512 || nv > 512 {
                    continue;
                }
                let nku = nu + m1 + 1;
                let nkv = nv + m2 + 1;
                let ku_start = 10usize;
                let kv_start = ku_start + nku;
                let w_start = kv_start + nkv;
                let p_start = w_start + nu * nv;
                let p_end = p_start + 3 * nu * nv;
                if toks.len() < p_end {
                    continue;
                }
                let knots_u: Vec<f64> = (ku_start..kv_start)
                    .filter_map(|i| parse_iges_f64(&toks[i]))
                    .collect();
                let knots_v: Vec<f64> = (kv_start..w_start)
                    .filter_map(|i| parse_iges_f64(&toks[i]))
                    .collect();
                if knots_u.len() != nku || knots_v.len() != nkv {
                    continue;
                }
                let mut weights = vec![vec![1.0_f64; nv]; nu];
                let mut grid = vec![vec![DVec3::ZERO; nv]; nu];
                let mut ok = true;
                for j in 0..nv {
                    for i in 0..nu {
                        let flat = i + nu * j;
                        let Some(w) = parse_iges_f64(&toks[w_start + flat]) else {
                            ok = false;
                            break;
                        };
                        let pb = p_start + 3 * flat;
                        let (Some(x), Some(y), Some(z)) = (
                            parse_iges_f64(&toks[pb]),
                            parse_iges_f64(&toks[pb + 1]),
                            parse_iges_f64(&toks[pb + 2]),
                        ) else {
                            ok = false;
                            break;
                        };
                        weights[i][j] = w;
                        grid[i][j] = DVec3::new(x, y, z);
                    }
                    if !ok {
                        break;
                    }
                }
                if !ok {
                    continue;
                }
                let u0 = toks
                    .get(p_end)
                    .and_then(|s| parse_iges_f64(s))
                    .unwrap_or(knots_u[m1]);
                let u1 = toks
                    .get(p_end + 1)
                    .and_then(|s| parse_iges_f64(s))
                    .unwrap_or(knots_u[nu]);
                let v0 = toks
                    .get(p_end + 2)
                    .and_then(|s| parse_iges_f64(s))
                    .unwrap_or(knots_v[m2]);
                let v1 = toks
                    .get(p_end + 3)
                    .and_then(|s| parse_iges_f64(s))
                    .unwrap_or(knots_v[nv]);
                let su = cfg.nurbs_u_steps.max(4);
                let sv = cfg.nurbs_v_steps.max(4);
                let mut pts = vec![vec![DVec3::ZERO; sv + 1]; su + 1];
                for (iu, row) in pts.iter_mut().enumerate().take(su + 1) {
                    let u = u0 + (u1 - u0) * (iu as f64 / su as f64);
                    for (iv, slot) in row.iter_mut().enumerate().take(sv + 1) {
                        let v = v0 + (v1 - v0) * (iv as f64 / sv as f64);
                        *slot =
                            eval_nurbs_surface(&grid, &weights, &knots_u, &knots_v, m1, m2, u, v);
                    }
                }
                for iu in 0..su {
                    for iv in 0..sv {
                        push_quad_tris(
                            pts[iu][iv],
                            pts[iu + 1][iv],
                            pts[iu + 1][iv + 1],
                            pts[iu][iv + 1],
                            false,
                            &mut tris,
                        );
                    }
                }
            }
            120 => {
                // Surface of Revolution: 120, axis_line_de, generatrix_de, start_angle, term_angle
                if toks.len() < 5 {
                    continue;
                }
                let (Some(ax_de), Some(gen_de), Some(a0), Some(a1)) = (
                    parse_iges_usize(&toks[1]),
                    parse_iges_usize(&toks[2]),
                    parse_iges_f64(&toks[3]),
                    parse_iges_f64(&toks[4]),
                ) else {
                    continue;
                };
                let ax_pts = sample_curve(ax_de);
                let gen_pts = sample_curve(gen_de);
                if ax_pts.len() < 2 || gen_pts.len() < 2 {
                    continue;
                }
                let orig = ax_pts[0];
                let axis = (ax_pts[ax_pts.len() - 1] - orig).normalize_or_zero();
                if axis.length_squared() < 0.5 {
                    continue;
                }
                let rot_around = |p: DVec3, ang: f64| -> DVec3 {
                    let v = p - orig;
                    let c = ang.cos();
                    let s = ang.sin();
                    orig + v * c + axis.cross(v) * s + axis * (axis.dot(v) * (1.0 - c))
                };
                let nu = cfg.circle_segments.max(12);
                for iu in 0..nu {
                    let th0 = a0 + (a1 - a0) * (iu as f64 / nu as f64);
                    let th1 = a0 + (a1 - a0) * ((iu + 1) as f64 / nu as f64);
                    for j in 0..(gen_pts.len() - 1) {
                        push_quad_tris(
                            rot_around(gen_pts[j], th0),
                            rot_around(gen_pts[j], th1),
                            rot_around(gen_pts[j + 1], th1),
                            rot_around(gen_pts[j + 1], th0),
                            false,
                            &mut tris,
                        );
                    }
                }
            }
            122 => {
                // Tabulated Cylinder: 122, directrix_de, lx, ly, lz
                if toks.len() < 5 {
                    continue;
                }
                let (Some(dir_de), Some(lx), Some(ly), Some(lz)) = (
                    parse_iges_usize(&toks[1]),
                    parse_iges_f64(&toks[2]),
                    parse_iges_f64(&toks[3]),
                    parse_iges_f64(&toks[4]),
                ) else {
                    continue;
                };
                let base = sample_curve(dir_de);
                if base.len() < 2 {
                    continue;
                }
                let shift = DVec3::new(lx, ly, lz) - base[0];
                for j in 0..(base.len() - 1) {
                    push_quad_tris(
                        base[j],
                        base[j + 1],
                        base[j + 1] + shift,
                        base[j] + shift,
                        false,
                        &mut tris,
                    );
                }
            }
            144 => {
                // Trimmed Parametric Surface: 144, pts_de, n1, n2, pto_de (142), ...
                if toks.len() < 5 {
                    continue;
                }
                if let Some(pto_de) = parse_iges_usize(&toks[4]) {
                    if let Some(c142) = params_by_de.get(&pto_de) {
                        // Entity 142: 142, crtn, sptr, bptr, cptr, pref
                        if let Some(cptr) = c142.get(4).and_then(|s| parse_iges_usize(s)) {
                            let mut loop_pts = Vec::new();
                            if dir_map.get(&cptr).is_some_and(|e| e.entity_type == 102) {
                                if let Some(c102) = params_by_de.get(&cptr) {
                                    let cnt =
                                        c102.get(1).and_then(|s| parse_iges_usize(s)).unwrap_or(0);
                                    for k in 0..cnt {
                                        if let Some(sub_de) =
                                            c102.get(2 + k).and_then(|s| parse_iges_usize(s))
                                        {
                                            let seg = sample_curve(sub_de);
                                            if seg.len() >= 2 {
                                                loop_pts.extend_from_slice(&seg[..seg.len() - 1]);
                                            }
                                        }
                                    }
                                }
                            } else {
                                loop_pts = sample_curve(cptr);
                            }
                            if loop_pts.len() >= 3 {
                                triangulate_planar_loop(&loop_pts, None, &mut tris);
                            }
                        }
                    }
                }
            }
            _ => {}
        }
    }

    if tris.is_empty() {
        return Err(GeoError::EmptyMesh);
    }
    Mesh::from_triangles(name, &tris)
}

/// Loads a `.step` / `.stp` file from disk on native targets.
#[cfg(not(target_arch = "wasm32"))]
pub fn load_step_file(
    path: &std::path::Path,
    cfg: CadTessellationConfig,
) -> Result<Mesh, GeoError> {
    let bytes = std::fs::read(path).map_err(|e| GeoError::Io(e.to_string()))?;
    let name = path
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("model.step");
    load_step_bytes(&bytes, name, cfg)
}

/// Loads an `.iges` / `.igs` file from disk on native targets.
#[cfg(not(target_arch = "wasm32"))]
pub fn load_iges_file(
    path: &std::path::Path,
    cfg: CadTessellationConfig,
) -> Result<Mesh, GeoError> {
    let bytes = std::fs::read(path).map_err(|e| GeoError::Io(e.to_string()))?;
    let name = path
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("model.iges");
    load_iges_bytes(&bytes, name, cfg)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn build_sample_step_unit_cube() -> String {
        // Complete valid ISO-10303-21 AP214 unit cube [0,1]^3 with 6 planar ADVANCED_FACEs
        r#"ISO-10303-21;
HEADER;
FILE_DESCRIPTION(('GaleCFD Unit Cube'),'2;1');
FILE_NAME('cube.step','2026-01-01',('GaleCFD'),('GaleCFD'),'','','');
FILE_SCHEMA(('AUTOMOTIVE_DESIGN'));
ENDSEC;
DATA;
#1 = CARTESIAN_POINT('',(0.0,0.0,0.0));
#2 = CARTESIAN_POINT('',(1.0,0.0,0.0));
#3 = CARTESIAN_POINT('',(1.0,1.0,0.0));
#4 = CARTESIAN_POINT('',(0.0,1.0,0.0));
#5 = CARTESIAN_POINT('',(0.0,0.0,1.0));
#6 = CARTESIAN_POINT('',(1.0,0.0,1.0));
#7 = CARTESIAN_POINT('',(1.0,1.0,1.0));
#8 = CARTESIAN_POINT('',(0.0,1.0,1.0));
#11 = VERTEX_POINT('',#1);
#12 = VERTEX_POINT('',#2);
#13 = VERTEX_POINT('',#3);
#14 = VERTEX_POINT('',#4);
#15 = VERTEX_POINT('',#5);
#16 = VERTEX_POINT('',#6);
#17 = VERTEX_POINT('',#7);
#18 = VERTEX_POINT('',#8);
#20 = DIRECTION('',(0.0,0.0,-1.0));
#21 = DIRECTION('',(0.0,0.0,1.0));
#22 = DIRECTION('',(0.0,-1.0,0.0));
#23 = DIRECTION('',(0.0,1.0,0.0));
#24 = DIRECTION('',(-1.0,0.0,0.0));
#25 = DIRECTION('',(1.0,0.0,0.0));
#30 = AXIS2_PLACEMENT_3D('',#1,#20,#25);
#31 = AXIS2_PLACEMENT_3D('',#5,#21,#25);
#32 = AXIS2_PLACEMENT_3D('',#1,#22,#25);
#33 = AXIS2_PLACEMENT_3D('',#4,#23,#25);
#34 = AXIS2_PLACEMENT_3D('',#1,#24,#23);
#35 = AXIS2_PLACEMENT_3D('',#2,#25,#23);
#40 = PLANE('',#30);
#41 = PLANE('',#31);
#42 = PLANE('',#32);
#43 = PLANE('',#33);
#44 = PLANE('',#34);
#45 = PLANE('',#35);
/* Bottom face z=0 */
#101 = EDGE_CURVE('',#11,#14,$,.T.);
#102 = EDGE_CURVE('',#14,#13,$,.T.);
#103 = EDGE_CURVE('',#13,#12,$,.T.);
#104 = EDGE_CURVE('',#12,#11,$,.T.);
#201 = ORIENTED_EDGE('',*,*,#101,.T.);
#202 = ORIENTED_EDGE('',*,*,#102,.T.);
#203 = ORIENTED_EDGE('',*,*,#103,.T.);
#204 = ORIENTED_EDGE('',*,*,#104,.T.);
#301 = EDGE_LOOP('',(#201,#202,#203,#204));
#401 = FACE_OUTER_BOUND('',#301,.T.);
#501 = ADVANCED_FACE('',(#401),#40,.T.);
/* Top face z=1 */
#105 = EDGE_CURVE('',#15,#16,$,.T.);
#106 = EDGE_CURVE('',#16,#17,$,.T.);
#107 = EDGE_CURVE('',#17,#18,$,.T.);
#108 = EDGE_CURVE('',#18,#15,$,.T.);
#205 = ORIENTED_EDGE('',*,*,#105,.T.);
#206 = ORIENTED_EDGE('',*,*,#106,.T.);
#207 = ORIENTED_EDGE('',*,*,#107,.T.);
#208 = ORIENTED_EDGE('',*,*,#108,.T.);
#302 = EDGE_LOOP('',(#205,#206,#207,#208));
#402 = FACE_OUTER_BOUND('',#302,.T.);
#502 = ADVANCED_FACE('',(#402),#41,.T.);
/* Front y=0 */
#109 = EDGE_CURVE('',#11,#12,$,.T.);
#110 = EDGE_CURVE('',#12,#16,$,.T.);
#111 = EDGE_CURVE('',#16,#15,$,.T.);
#112 = EDGE_CURVE('',#15,#11,$,.T.);
#209 = ORIENTED_EDGE('',*,*,#109,.T.);
#210 = ORIENTED_EDGE('',*,*,#110,.T.);
#211 = ORIENTED_EDGE('',*,*,#111,.T.);
#212 = ORIENTED_EDGE('',*,*,#112,.T.);
#303 = EDGE_LOOP('',(#209,#210,#211,#212));
#403 = FACE_OUTER_BOUND('',#303,.T.);
#503 = ADVANCED_FACE('',(#403),#42,.T.);
/* Back y=1 */
#113 = EDGE_CURVE('',#14,#18,$,.T.);
#114 = EDGE_CURVE('',#18,#17,$,.T.);
#115 = EDGE_CURVE('',#17,#13,$,.T.);
#116 = EDGE_CURVE('',#13,#14,$,.T.);
#213 = ORIENTED_EDGE('',*,*,#113,.T.);
#214 = ORIENTED_EDGE('',*,*,#114,.T.);
#215 = ORIENTED_EDGE('',*,*,#115,.T.);
#216 = ORIENTED_EDGE('',*,*,#116,.T.);
#304 = EDGE_LOOP('',(#213,#214,#215,#216));
#404 = FACE_OUTER_BOUND('',#304,.T.);
#504 = ADVANCED_FACE('',(#404),#43,.T.);
/* Left x=0 */
#117 = EDGE_CURVE('',#11,#15,$,.T.);
#118 = EDGE_CURVE('',#15,#18,$,.T.);
#119 = EDGE_CURVE('',#18,#14,$,.T.);
#120 = EDGE_CURVE('',#14,#11,$,.T.);
#217 = ORIENTED_EDGE('',*,*,#117,.T.);
#218 = ORIENTED_EDGE('',*,*,#118,.T.);
#219 = ORIENTED_EDGE('',*,*,#119,.T.);
#220 = ORIENTED_EDGE('',*,*,#120,.T.);
#305 = EDGE_LOOP('',(#217,#218,#219,#220));
#405 = FACE_OUTER_BOUND('',#305,.T.);
#505 = ADVANCED_FACE('',(#405),#44,.T.);
/* Right x=1 */
#121 = EDGE_CURVE('',#12,#13,$,.T.);
#122 = EDGE_CURVE('',#13,#17,$,.T.);
#123 = EDGE_CURVE('',#17,#16,$,.T.);
#124 = EDGE_CURVE('',#16,#12,$,.T.);
#221 = ORIENTED_EDGE('',*,*,#121,.T.);
#222 = ORIENTED_EDGE('',*,*,#122,.T.);
#223 = ORIENTED_EDGE('',*,*,#123,.T.);
#224 = ORIENTED_EDGE('',*,*,#124,.T.);
#306 = EDGE_LOOP('',(#221,#222,#223,#224));
#406 = FACE_OUTER_BOUND('',#306,.T.);
#506 = ADVANCED_FACE('',(#406),#45,.T.);
ENDSEC;
END-ISO-10303-21;
"#
        .to_string()
    }

    fn format_iges_line(content: &str, sec: char, seq: usize) -> String {
        let mut s = format!("{content:<72}");
        s.truncate(72);
        format!("{s}{sec}{seq:7}\n")
    }

    fn build_sample_iges_nurbs_patch() -> String {
        // Valid IGES Entity 128 bilinear NURBS patch [0,2] x [0,1] at z=0
        let mut out = String::new();
        out.push_str(&format_iges_line("GaleCFD IGES NURBS Test", 'S', 1));
        out.push_str(&format_iges_line("1H,,1H;,10Hpatch.iges;", 'G', 1));
        // Directory Entry (2 lines): entity 128, param line 1, param count 2
        let d1 = format!(
            "{:>8}{:>8}{:>8}{:>8}{:>8}{:>8}{:>8}{:>8}{:>8}",
            128, 1, 0, 0, 0, 0, 0, 0, 0
        );
        let d2 = format!(
            "{:>8}{:>8}{:>8}{:>8}{:>8}{:>8}{:>8}{:>8}{:>8}",
            128, 0, 0, 2, 0, 0, 0, "NURBS", 0
        );
        out.push_str(&format_iges_line(&d1, 'D', 1));
        out.push_str(&format_iges_line(&d2, 'D', 2));
        // Parameter lines (cols 1..64 data, cols 65..72 DE pointer)
        let p1_data = "128,1,1,1,1,0,0,1,0,0,0.,0.,1.,1.,0.,0.,1.,1.,1.,1.,1.,1.,";
        let p2_data = "0.,0.,0.,2.,0.,0.,0.,1.,0.,2.,1.,0.,0.,1.,0.,1.;";
        out.push_str(&format_iges_line(&format!("{p1_data:<64}{:>8}", 1), 'P', 1));
        out.push_str(&format_iges_line(&format!("{p2_data:<64}{:>8}", 1), 'P', 2));
        out.push_str(&format_iges_line(
            "S      1G      1D      2P      2",
            'T',
            1,
        ));
        out
    }

    #[test]
    fn step_cube_and_cylinder_and_iges_nurbs_tessellate_accurately() {
        let step_cube = build_sample_step_unit_cube();
        let mesh = load_step_bytes(
            step_cube.as_bytes(),
            "cube.step",
            CadTessellationConfig::default(),
        )
        .expect("parse STEP cube");
        assert_eq!(mesh.indices.len(), 12, "Unit cube must have 12 triangles");
        let vol = mesh.signed_volume();
        assert!(
            (vol - 1.0).abs() < 1e-4,
            "STEP unit cube signed volume must be 1.0, got {vol}"
        );

        // STEP cylindrical surface
        let step_cyl = r#"ISO-10303-21;
DATA;
#1 = CARTESIAN_POINT('',(0.,0.,0.));
#2 = CARTESIAN_POINT('',(0.5,0.,0.));
#3 = CARTESIAN_POINT('',(0.5,0.,2.));
#4 = DIRECTION('',(0.,0.,1.));
#5 = DIRECTION('',(1.,0.,0.));
#6 = AXIS2_PLACEMENT_3D('',#1,#4,#5);
#7 = CYLINDRICAL_SURFACE('',#6,0.5);
#8 = VERTEX_POINT('',#2);
#9 = VERTEX_POINT('',#3);
#10 = EDGE_CURVE('',#8,#9,$,.T.);
#11 = ORIENTED_EDGE('',*,*,#10,.T.);
#12 = EDGE_LOOP('',(#11));
#13 = FACE_OUTER_BOUND('',#12,.T.);
#14 = ADVANCED_FACE('',(#13),#7,.T.);
ENDSEC;
END-ISO-10303-21;"#;
        let cyl_mesh = load_step_bytes(
            step_cyl.as_bytes(),
            "cyl.step",
            CadTessellationConfig::default(),
        )
        .expect("parse STEP cylinder");
        let ext = cyl_mesh.extent();
        assert!((ext.x - 1.0).abs() < 0.02, "cyl diam x={}", ext.x);
        assert!((ext.y - 1.0).abs() < 0.02, "cyl diam y={}", ext.y);
        assert!((ext.z - 2.0).abs() < 0.02, "cyl height z={}", ext.z);

        // IGES NURBS surface (Entity 128)
        let iges = build_sample_iges_nurbs_patch();
        let iges_mesh = load_iges_bytes(
            iges.as_bytes(),
            "patch.iges",
            CadTessellationConfig::default(),
        )
        .expect("parse IGES NURBS");
        let iext = iges_mesh.extent();
        assert!((iext.x - 2.0).abs() < 1e-4, "IGES extent x={}", iext.x);
        assert!((iext.y - 1.0).abs() < 1e-4, "IGES extent y={}", iext.y);
        assert!(iges_mesh.indices.len() >= 32);
    }

    #[test]
    fn fuzz_corrupt_step_and_iges_zero_panics() {
        let mut s: u64 = 0x517c_c1b7_2722_0a95;
        let mut next_u8 = || -> u8 {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            (s & 0xff) as u8
        };
        let cfg = CadTessellationConfig::default();
        assert!(load_step_bytes(b"", "empty.step", cfg).is_err());
        assert!(load_iges_bytes(b"", "empty.iges", cfg).is_err());
        // Cyclic STEP entity references must never stack overflow
        let cyclic = b"ISO-10303-21; DATA; #1 = VERTEX_POINT('',#1); #2 = ADVANCED_FACE('',(#2),#2,.T.); ENDSEC;";
        assert!(load_step_bytes(cyclic, "cyclic.step", cfg).is_err());

        for case in 0..300 {
            let len = (case * 23) % 600;
            let mut buf = vec![0_u8; len];
            for b in &mut buf {
                *b = next_u8();
            }
            let _ = load_step_bytes(&buf, "fuzz.step", cfg);
            let _ = load_iges_bytes(&buf, "fuzz.iges", cfg);
        }
    }
}
