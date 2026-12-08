//! Scientific CFD post-processing: time-series stationarity statistics, plane-mesh surface cuts
//! (`Cp(x/c)`, `Cf(x/c)` with separation detection, `y+`, `h`, `Nu`, `Tw`), volume line rakes,
//! boundary-layer wall-law transformation `u+(y+)`, and incremental online Welford turbulence stats.

use galecfd_geo::Mesh;
use glam::Vec3;

/// Summary statistics and stationarity verdict over a windowed time series `[t_start..t_end]`.
#[derive(Clone, Copy, Debug, Default)]
pub struct TimeSeriesStats {
    pub n_samples: usize,
    pub t_start: f64,
    pub t_end: f64,
    pub mean: f64,
    pub std_dev: f64,
    pub min: f64,
    pub max: f64,
    pub rms: f64,
    /// Relative drift between first and second half of the analysis window `[%]`.
    pub half_window_drift_pct: f64,
    /// Coefficient of variation `std_dev / max(|mean|, scale)` `[%]`.
    pub tail_cov_pct: f64,
    /// True when both drift and tail dispersion are below configured thresholds.
    pub is_stationary: bool,
}

/// Computes time-series summary statistics and a two-half stationarity test over samples
/// `(time_s, value)` within `[t_start, t_end]`.
#[must_use]
pub fn analyze_time_series(
    samples: &[(f64, f64)],
    t_start: f64,
    t_end: f64,
    max_drift_pct: f64,
    max_cov_pct: f64,
) -> TimeSeriesStats {
    let mut vals: Vec<(f64, f64)> = samples
        .iter()
        .copied()
        .filter(|&(t, v)| t.is_finite() && v.is_finite() && t >= t_start && t <= t_end)
        .collect();
    if vals.is_empty() {
        return TimeSeriesStats::default();
    }
    vals.sort_by(|a, b| a.0.total_cmp(&b.0));

    let n = vals.len();
    let t0 = vals.first().map_or(t_start, |p| p.0);
    let t1 = vals.last().map_or(t_end, |p| p.0);

    let mut mean = 0.0_f64;
    let mut m2 = 0.0_f64;
    let mut min_v = f64::INFINITY;
    let mut max_v = f64::NEG_INFINITY;
    let mut sum_sq = 0.0_f64;
    for (i, &(_, v)) in vals.iter().enumerate() {
        let k = (i + 1) as f64;
        let delta = v - mean;
        mean += delta / k;
        let delta2 = v - mean;
        m2 += delta * delta2;
        min_v = min_v.min(v);
        max_v = max_v.max(v);
        sum_sq += v * v;
    }
    let var = if n > 1 { m2 / ((n - 1) as f64) } else { 0.0 };
    let std_dev = var.max(0.0).sqrt();
    let rms = (sum_sq / (n as f64)).sqrt();

    let mid = n / 2;
    let (half_drift_pct, tail_cov_pct, is_stationary) = if mid >= 2 {
        let m_a: f64 = vals[..mid].iter().map(|p| p.1).sum::<f64>() / (mid as f64);
        let m_b: f64 = vals[mid..].iter().map(|p| p.1).sum::<f64>() / ((n - mid) as f64);
        let denom = mean.abs().max(rms).max(1.0e-9);
        let drift = ((m_b - m_a).abs() / denom) * 100.0;
        let cov = (std_dev / denom) * 100.0;
        let ok = drift <= max_drift_pct && cov <= max_cov_pct;
        (drift, cov, ok)
    } else {
        (0.0, 0.0, false)
    };

    TimeSeriesStats {
        n_samples: n,
        t_start: t0,
        t_end: t1,
        mean,
        std_dev,
        min: min_v,
        max: max_v,
        rms,
        half_window_drift_pct: half_drift_pct,
        tail_cov_pct,
        is_stationary,
    }
}

/// Parameters defining a plane-mesh surface cut (`Cp`, `Cf`, `y+`, `Tw`, `h`, `Nu`).
#[derive(Clone, Copy, Debug)]
pub struct SurfaceCutSpec {
    /// Any point on the slicing plane in lattice coordinates.
    pub plane_origin_lb: [f32; 3],
    /// Unit normal of the slicing plane (e.g. `[0, 0, 1]` for a spanwise `z = const` slice).
    pub plane_normal: [f32; 3],
    /// Streamwise chord axis unit vector in the slicing plane (default `[1, 0, 0]`).
    pub chord_axis: [f32; 3],
    /// Upward normal axis in the slicing plane separating upper (`+`) vs lower (`-`) surfaces (default `[0, 1, 0]`).
    pub lift_axis: [f32; 3],
    /// Reference freestream lattice density `rho_inf_lb` (typically `1.0`).
    pub rho_inf_lb: f64,
    /// Reference freestream lattice velocity `u_inf_lb`.
    pub u_inf_lb: f64,
    /// Lattice kinematic viscosity `nu_lb`.
    pub nu_lb: f64,
    /// Grid spacing `dx [m]`.
    pub dx_m: f64,
    /// Physical velocity conversion `c_u = u_phys / u_lb [m/s]`.
    pub c_u_ms: f64,
    /// Physical fluid density `[kg/m^3]`.
    pub rho_phys: f64,
    /// Reference chord/characteristic length `[m]` for `Nu = h * L / k`.
    pub char_length_m: f64,
    /// Fluid thermal conductivity `[W/(m·K)]` (used only when a temperature field is provided).
    pub k_fluid_w_mk: f64,
    /// Reference fluid temperature `[K]` (used only when a temperature field is provided).
    pub t_ref_k: f64,
}

impl Default for SurfaceCutSpec {
    fn default() -> Self {
        Self {
            plane_origin_lb: [0.0, 0.0, 0.0],
            plane_normal: [0.0, 0.0, 1.0],
            chord_axis: [1.0, 0.0, 0.0],
            lift_axis: [0.0, 1.0, 0.0],
            rho_inf_lb: 1.0,
            u_inf_lb: 0.06,
            nu_lb: 0.01,
            dx_m: 0.01,
            c_u_ms: 100.0,
            rho_phys: 1.225,
            char_length_m: 1.0,
            k_fluid_w_mk: 0.0257,
            t_ref_k: 293.15,
        }
    }
}

/// Single evaluated sample along a surface cut contour.
#[derive(Clone, Copy, Debug, Default)]
pub struct SurfaceCutPoint {
    pub pos_lb: [f32; 3],
    pub normal: [f32; 3],
    /// Arc length `s` along the respective surface `[lattice cells]`.
    pub arc_s_lb: f64,
    /// Normalized chord coordinate `x/c` in `[0, 1]`.
    pub x_over_c: f64,
    pub is_upper: bool,
    pub cp: f64,
    /// Signed wall shear stress `[Pa]` projected along streamwise tangent (`< 0` indicates reversed/separated flow).
    pub tau_w_pa: f64,
    /// Signed skin friction coefficient `tau_w / (0.5 * rho * U^2)`.
    pub cf: f64,
    /// First-cell dimensionless wall distance `y+ = u_tau * dx / nu`.
    pub y_plus: f64,
    pub t_wall_k: Option<f64>,
    pub h_w_m2k: Option<f64>,
    pub nusselt: Option<f64>,
}

/// Complete surface cut with separated upper and lower surfaces, integrated `Cp` lift, and separation points.
#[derive(Clone, Debug, Default)]
pub struct SurfaceCutResult {
    pub chord_lb: f64,
    pub x_le_lb: f64,
    pub x_te_lb: f64,
    pub upper: Vec<SurfaceCutPoint>,
    pub lower: Vec<SurfaceCutPoint>,
    /// Detected upper-surface flow separation locations `x/c` where `tau_w` crosses from `+` to `-`.
    pub upper_separation_xc: Vec<f64>,
    /// Detected lower-surface flow separation locations `x/c` where `tau_w` crosses from `+` to `-`.
    pub lower_separation_xc: Vec<f64>,
    /// Section lift coefficient integrated directly from surface pressure `Cl_p = int (Cp_lower - Cp_upper) d(x/c)`.
    pub cl_pressure_integrated: f64,
    pub cp_min: f64,
    pub cp_max: f64,
}

/// Trilinearly samples `[ux, uy, uz, rho]` from a 3D `macro_field` over valid fluid cells (`sdf >= 0`).
#[must_use]
pub fn sample_macro_trilinear(
    macro_field: &[[f32; 4]],
    sdf: &[f32],
    dims: [u32; 3],
    p: Vec3,
) -> Option<[f64; 4]> {
    let [nx, ny, nz] = dims;
    if nx < 2 || ny < 2 || nz < 1 {
        return None;
    }
    let px = p.x.clamp(0.0, (nx - 1) as f32);
    let py = p.y.clamp(0.0, (ny - 1) as f32);
    let pz = p.z.clamp(0.0, (nz - 1) as f32);

    let x0 = (px.floor() as u32).min(nx - 1);
    let y0 = (py.floor() as u32).min(ny - 1);
    let z0 = (pz.floor() as u32).min(nz - 1);
    let x1 = (x0 + 1).min(nx - 1);
    let y1 = (y0 + 1).min(ny - 1);
    let z1 = (z0 + 1).min(nz - 1);
    let tx = f64::from(px - x0 as f32);
    let ty = f64::from(py - y0 as f32);
    let tz = f64::from(pz - z0 as f32);

    let xs = [x0, x1];
    let ys = [y0, y1];
    let zs = [z0, z1];
    let wx = [1.0 - tx, tx];
    let wy = [1.0 - ty, ty];
    let wz = [1.0 - tz, tz];

    let mut acc = [0.0_f64; 4];
    let mut w_sum = 0.0_f64;
    for (iz, &z) in zs.iter().enumerate() {
        for (iy, &y) in ys.iter().enumerate() {
            for (ix, &x) in xs.iter().enumerate() {
                let idx = (x + nx * (y + ny * z)) as usize;
                if idx < sdf.len() && idx < macro_field.len() && sdf[idx] >= 0.0 {
                    let m = macro_field[idx];
                    if m.iter().all(|v| v.is_finite()) && m[3] > 0.0 {
                        let w = wx[ix] * wy[iy] * wz[iz];
                        acc[0] += w * f64::from(m[0]);
                        acc[1] += w * f64::from(m[1]);
                        acc[2] += w * f64::from(m[2]);
                        acc[3] += w * f64::from(m[3]);
                        w_sum += w;
                    }
                }
            }
        }
    }
    if w_sum > 1.0e-9 {
        Some([
            acc[0] / w_sum,
            acc[1] / w_sum,
            acc[2] / w_sum,
            acc[3] / w_sum,
        ])
    } else {
        None
    }
}

/// Trilinearly samples a scalar field (e.g., temperature `T [K]`) at point `p`.
#[must_use]
pub fn sample_scalar_trilinear(
    scalar: &[f32],
    sdf: Option<&[f32]>,
    dims: [u32; 3],
    p: Vec3,
    fluid_only: bool,
) -> Option<f64> {
    let [nx, ny, nz] = dims;
    if nx < 2 || ny < 2 || nz < 1 {
        return None;
    }
    let px = p.x.clamp(0.0, (nx - 1) as f32);
    let py = p.y.clamp(0.0, (ny - 1) as f32);
    let pz = p.z.clamp(0.0, (nz - 1) as f32);
    let x0 = (px.floor() as u32).min(nx - 1);
    let y0 = (py.floor() as u32).min(ny - 1);
    let z0 = (pz.floor() as u32).min(nz - 1);
    let x1 = (x0 + 1).min(nx - 1);
    let y1 = (y0 + 1).min(ny - 1);
    let z1 = (z0 + 1).min(nz - 1);
    let tx = f64::from(px - x0 as f32);
    let ty = f64::from(py - y0 as f32);
    let tz = f64::from(pz - z0 as f32);

    let xs = [x0, x1];
    let ys = [y0, y1];
    let zs = [z0, z1];
    let wx = [1.0 - tx, tx];
    let wy = [1.0 - ty, ty];
    let wz = [1.0 - tz, tz];

    let mut acc = 0.0_f64;
    let mut w_sum = 0.0_f64;
    for (iz, &z) in zs.iter().enumerate() {
        for (iy, &y) in ys.iter().enumerate() {
            for (ix, &x) in xs.iter().enumerate() {
                let idx = (x + nx * (y + ny * z)) as usize;
                if idx >= scalar.len() {
                    continue;
                }
                if fluid_only {
                    if let Some(s) = sdf {
                        if idx < s.len() && s[idx] < 0.0 {
                            continue;
                        }
                    }
                }
                let val = scalar[idx];
                if val.is_finite() {
                    let w = wx[ix] * wy[iy] * wz[iz];
                    acc += w * f64::from(val);
                    w_sum += w;
                }
            }
        }
    }
    (w_sum > 1.0e-9).then_some(acc / w_sum)
}

/// Evaluates surface quantities at a set of ordered `(position_lb, outward_normal)` contour points.
#[must_use]
pub fn evaluate_surface_contour_points(
    contour: &[(Vec3, Vec3)],
    macro_field: &[[f32; 4]],
    sdf: &[f32],
    temp_field: Option<&[f32]>,
    dims: [u32; 3],
    spec: &SurfaceCutSpec,
) -> SurfaceCutResult {
    if contour.is_empty() {
        return SurfaceCutResult::default();
    }
    let chord_dir = Vec3::from_array(spec.chord_axis).normalize_or_zero();
    let chord_dir = if chord_dir.length_squared() > 0.5 {
        chord_dir
    } else {
        Vec3::X
    };
    let lift_dir = Vec3::from_array(spec.lift_axis).normalize_or_zero();
    let lift_dir = if lift_dir.length_squared() > 0.5 {
        lift_dir
    } else {
        Vec3::Y
    };

    let mut x_min = f64::INFINITY;
    let mut x_max = f64::NEG_INFINITY;
    for &(p, _) in contour {
        let xc = f64::from(p.dot(chord_dir));
        x_min = x_min.min(xc);
        x_max = x_max.max(xc);
    }
    let chord_lb = (x_max - x_min).max(1.0e-6);

    let q_lb = 0.5 * spec.rho_inf_lb.max(1.0e-6) * spec.u_inf_lb.max(1.0e-5).powi(2);
    let u_phys = spec.u_inf_lb * spec.c_u_ms;
    let q_phys = (0.5 * spec.rho_phys * u_phys * u_phys).max(1.0e-12);
    let nu_phys = (spec.nu_lb * spec.dx_m * spec.c_u_ms).max(1.0e-12);
    let mu_phys = spec.rho_phys * nu_phys;

    let mut upper = Vec::new();
    let mut lower = Vec::new();
    let mut cp_min = f64::INFINITY;
    let mut cp_max = f64::NEG_INFINITY;

    for &(pos, raw_n) in contour {
        let n_out = raw_n.normalize_or_zero();
        if n_out.length_squared() < 0.25 {
            continue;
        }
        let x_over_c = ((f64::from(pos.dot(chord_dir)) - x_min) / chord_lb).clamp(0.0, 1.0);
        let is_upper = n_out.dot(lift_dir) >= 0.0;

        // Probe off-wall along outward normal at 1.25 and 2.50 lattice cells for accurate Cp and 2nd-order du_t/dn
        let d1 = 1.25_f32;
        let d2 = 2.50_f32;
        let p1 = pos + n_out * d1;
        let p2 = pos + n_out * d2;
        let m1 = sample_macro_trilinear(macro_field, sdf, dims, p1)
            .or_else(|| sample_macro_trilinear(macro_field, sdf, dims, pos + n_out * 2.0));
        let Some(m1) = m1 else {
            continue;
        };
        let m2 = sample_macro_trilinear(macro_field, sdf, dims, p2).unwrap_or(m1);

        let rho_w = m1[3];
        let cp = ((rho_w - spec.rho_inf_lb) / 3.0) / q_lb;
        cp_min = cp_min.min(cp);
        cp_max = cp_max.max(cp);

        // Streamwise wall tangent vector t_hat = normalize(chord_dir - (chord_dir . n) n)
        let t_raw = chord_dir - n_out * chord_dir.dot(n_out);
        let t_hat = if t_raw.length_squared() > 1.0e-6 {
            t_raw.normalize()
        } else {
            chord_dir
        };
        let u1_t =
            (m1[0] * f64::from(t_hat.x) + m1[1] * f64::from(t_hat.y) + m1[2] * f64::from(t_hat.z))
                * spec.c_u_ms;
        let u2_t =
            (m2[0] * f64::from(t_hat.x) + m2[1] * f64::from(t_hat.y) + m2[2] * f64::from(t_hat.z))
                * spec.c_u_ms;
        // 2nd-order one-sided derivative at y=0 with u(0)=0, y1=d1*dx, y2=2*y1:
        // du/dy|_0 = (4*u1 - u2) / (2*y1)
        let y1_m = f64::from(d1) * spec.dx_m;
        let dudn = (4.0 * u1_t - u2_t) / (2.0 * y1_m.max(1.0e-12));
        let tau_w_pa = mu_phys * dudn;
        let cf = tau_w_pa / q_phys;
        let u_tau = (tau_w_pa.abs() / spec.rho_phys.max(1.0e-12)).sqrt();
        let y_plus = u_tau * spec.dx_m / nu_phys;

        let (t_wall_k, h_w_m2k, nusselt) = if let Some(tf) = temp_field {
            let tw = sample_scalar_trilinear(tf, Some(sdf), dims, pos, false);
            let t1 = sample_scalar_trilinear(tf, Some(sdf), dims, p1, true);
            match (tw, t1) {
                (Some(tw_k), Some(t1_k)) => {
                    let q_w = -spec.k_fluid_w_mk * (t1_k - tw_k) / y1_m.max(1.0e-12);
                    let dt = tw_k - spec.t_ref_k;
                    if dt.abs() > 1.0e-4 {
                        let h = q_w / dt;
                        let nu = h * spec.char_length_m / spec.k_fluid_w_mk.max(1.0e-12);
                        (Some(tw_k), Some(h), Some(nu))
                    } else {
                        (Some(tw_k), None, None)
                    }
                }
                (Some(tw_k), None) => (Some(tw_k), None, None),
                _ => (None, None, None),
            }
        } else {
            (None, None, None)
        };

        let pt = SurfaceCutPoint {
            pos_lb: pos.to_array(),
            normal: n_out.to_array(),
            arc_s_lb: 0.0,
            x_over_c,
            is_upper,
            cp,
            tau_w_pa,
            cf,
            y_plus,
            t_wall_k,
            h_w_m2k,
            nusselt,
        };
        if is_upper {
            upper.push(pt);
        } else {
            lower.push(pt);
        }
    }

    // Sort upper and lower independently from LE (x/c=0) to TE (x/c=1) and compute arc length s
    let finalize_branch = |branch: &mut Vec<SurfaceCutPoint>| -> Vec<f64> {
        branch.sort_by(|a, b| a.x_over_c.total_cmp(&b.x_over_c));
        let mut s_acc = 0.0_f64;
        for i in 0..branch.len() {
            if i > 0 {
                let a = Vec3::from_array(branch[i - 1].pos_lb);
                let b = Vec3::from_array(branch[i].pos_lb);
                s_acc += f64::from(a.distance(b));
            }
            branch[i].arc_s_lb = s_acc;
        }
        let mut sep = Vec::new();
        for w in branch.windows(2) {
            if w[0].tau_w_pa > 0.0 && w[1].tau_w_pa <= 0.0 {
                let frac = w[0].tau_w_pa / (w[0].tau_w_pa - w[1].tau_w_pa).max(1.0e-18);
                sep.push(w[0].x_over_c + frac * (w[1].x_over_c - w[0].x_over_c));
            }
        }
        sep
    };

    let upper_separation_xc = finalize_branch(&mut upper);
    let lower_separation_xc = finalize_branch(&mut lower);

    // Integrate Cl_p = int_0^1 (Cp_lower - Cp_upper) d(x/c) via trapezoidal quadrature
    let integrate_cp = |branch: &[SurfaceCutPoint]| -> f64 {
        let mut s = 0.0_f64;
        for w in branch.windows(2) {
            let dx = w[1].x_over_c - w[0].x_over_c;
            s += 0.5 * (w[0].cp + w[1].cp) * dx;
        }
        s
    };
    let cl_pressure_integrated = integrate_cp(&lower) - integrate_cp(&upper);

    SurfaceCutResult {
        chord_lb,
        x_le_lb: x_min,
        x_te_lb: x_max,
        upper,
        lower,
        upper_separation_xc,
        lower_separation_xc,
        cl_pressure_integrated,
        cp_min: if cp_min.is_finite() { cp_min } else { 0.0 },
        cp_max: if cp_max.is_finite() { cp_max } else { 0.0 },
    }
}

/// Extracts a plane-mesh intersection contour from a `Mesh` (in lattice coordinates),
/// computes outward face normals projected onto the plane, and evaluates `Cp`, `Cf`, `y+`, `Tw`, `h`, `Nu`.
#[must_use]
pub fn extract_surface_chord_cut(
    mesh_lb: &Mesh,
    macro_field: &[[f32; 4]],
    sdf: &[f32],
    temp_field: Option<&[f32]>,
    dims: [u32; 3],
    spec: &SurfaceCutSpec,
) -> SurfaceCutResult {
    let origin = Vec3::from_array(spec.plane_origin_lb);
    let p_norm = Vec3::from_array(spec.plane_normal).normalize_or_zero();
    let p_norm = if p_norm.length_squared() > 0.5 {
        p_norm
    } else {
        Vec3::Z
    };

    let mut samples: Vec<(Vec3, Vec3)> = Vec::new();
    for tri in &mesh_lb.indices {
        let v0 = Vec3::from_array(mesh_lb.vertices[tri[0] as usize]);
        let v1 = Vec3::from_array(mesh_lb.vertices[tri[1] as usize]);
        let v2 = Vec3::from_array(mesh_lb.vertices[tri[2] as usize]);
        let f_norm = (v1 - v0).cross(v2 - v0);
        if f_norm.length_squared() < 1.0e-12 {
            continue;
        }
        let f_norm = f_norm.normalize();
        // Project surface normal into the cut plane
        let n_proj = (f_norm - p_norm * f_norm.dot(p_norm)).normalize_or_zero();
        if n_proj.length_squared() < 0.1 {
            continue;
        }

        let verts = [v0, v1, v2];
        let dists = [
            (v0 - origin).dot(p_norm),
            (v1 - origin).dot(p_norm),
            (v2 - origin).dot(p_norm),
        ];

        let mut hits = [Vec3::ZERO; 2];
        let mut n_hits = 0usize;
        for e in 0..3 {
            let a = verts[e];
            let b = verts[(e + 1) % 3];
            let da = dists[e];
            let db = dists[(e + 1) % 3];
            if (da >= 0.0 && db < 0.0) || (da < 0.0 && db >= 0.0) {
                let t = da / (da - db);
                if n_hits < 2 {
                    hits[n_hits] = a + (b - a) * t;
                    n_hits += 1;
                }
            } else if da.abs() < 1.0e-6 && db.abs() >= 1.0e-6 && n_hits < 2 {
                hits[n_hits] = a;
                n_hits += 1;
            }
        }
        if n_hits == 2 {
            let mid = 0.5 * (hits[0] + hits[1]);
            samples.push((mid, n_proj));
        }
    }

    evaluate_surface_contour_points(&samples, macro_field, sdf, temp_field, dims, spec)
}

/// Evaluates Spalding's (1961) unified law-of-the-wall `y+(u+)` using `kappa = 0.41, B = 5.2`.
#[must_use]
pub fn spalding_y_plus(u_plus: f64) -> f64 {
    const KAPPA: f64 = 0.41;
    const B: f64 = 5.2;
    let ku = KAPPA * u_plus;
    let e_kb = (-KAPPA * B).exp();
    u_plus + e_kb * (ku.exp() - 1.0 - ku - 0.5 * ku * ku - ku.powi(3) / 6.0)
}

/// Inverts Spalding's law of the wall to obtain `u+(y+)` via Newton–Raphson (exact to `< 1e-12`).
#[must_use]
pub fn spalding_u_plus(y_plus: f64) -> f64 {
    const KAPPA: f64 = 0.41;
    const B: f64 = 5.2;
    if y_plus <= 0.0 {
        return 0.0;
    }
    let e_kb = (-KAPPA * B).exp();
    let mut u = if y_plus < 11.0 {
        y_plus
    } else {
        (y_plus.ln() / KAPPA + B).max(1.0)
    };
    for _ in 0..24 {
        let ku = KAPPA * u;
        let ek = ku.exp();
        let f = u + e_kb * (ek - 1.0 - ku - 0.5 * ku * ku - ku.powi(3) / 6.0) - y_plus;
        let df = 1.0 + e_kb * KAPPA * (ek - 1.0 - ku - 0.5 * ku * ku);
        let step = f / df.max(1.0e-12);
        u -= step;
        if step.abs() < 1.0e-12 {
            break;
        }
    }
    u.max(0.0)
}

/// Single boundary-layer profile point in both physical and wall-law coordinates.
#[derive(Clone, Copy, Debug, Default)]
pub struct WallLawPoint {
    pub y_wall_m: f64,
    pub u_tangential_ms: f64,
    pub y_plus: f64,
    pub u_plus: f64,
    pub u_plus_spalding: f64,
    pub temp_k: Option<f64>,
}

/// Samples a boundary-layer / wake line rake from `p_wall_lb` to `p_end_lb` and maps tangential
/// velocity into wall coordinates `(y+, u+)` alongside the analytical Spalding reference curve.
#[must_use]
#[allow(clippy::too_many_arguments)]
pub fn sample_boundary_layer_rake(
    macro_field: &[[f32; 4]],
    sdf: &[f32],
    temp_field: Option<&[f32]>,
    dims: [u32; 3],
    p_wall_lb: Vec3,
    p_end_lb: Vec3,
    tangent_dir: Vec3,
    n_samples: usize,
    dx_m: f64,
    c_u_ms: f64,
    nu_phys: f64,
    u_tau_override_ms: Option<f64>,
) -> (f64, Vec<WallLawPoint>) {
    let n = n_samples.max(2);
    let t_hat = tangent_dir.normalize_or_zero();
    let t_hat = if t_hat.length_squared() > 0.5 {
        t_hat
    } else {
        Vec3::X
    };
    let mut raw_pts = Vec::with_capacity(n);
    for i in 0..n {
        let frac = (i as f32) / ((n - 1) as f32);
        let p = p_wall_lb.lerp(p_end_lb, frac);
        let y_m = f64::from(p.distance(p_wall_lb)) * dx_m;
        if let Some(m) = sample_macro_trilinear(macro_field, sdf, dims, p) {
            let u_t =
                (m[0] * f64::from(t_hat.x) + m[1] * f64::from(t_hat.y) + m[2] * f64::from(t_hat.z))
                    * c_u_ms;
            let temp_k =
                temp_field.and_then(|tf| sample_scalar_trilinear(tf, Some(sdf), dims, p, true));
            raw_pts.push((y_m, u_t, temp_k));
        }
    }

    let u_tau = u_tau_override_ms.unwrap_or_else(|| {
        // Estimate u_tau from nearest non-zero fluid point in the viscous sublayer: u_tau = sqrt(nu * u / y)
        raw_pts
            .iter()
            .find(|&&(y, u, _)| y > 0.25 * dx_m && u.abs() > 1.0e-9)
            .map_or(1.0e-6, |&(y, u, _)| (nu_phys * u.abs() / y).sqrt())
    });
    let u_tau = u_tau.max(1.0e-9);
    let nu_safe = nu_phys.max(1.0e-12);

    let pts = raw_pts
        .into_iter()
        .map(|(y_wall_m, u_t, temp_k)| {
            let y_plus = y_wall_m * u_tau / nu_safe;
            let u_plus = u_t / u_tau;
            WallLawPoint {
                y_wall_m,
                u_tangential_ms: u_t,
                y_plus,
                u_plus,
                u_plus_spalding: spalding_u_plus(y_plus),
                temp_k,
            }
        })
        .collect();
    (u_tau, pts)
}

/// Online turbulence statistics at a single spatial point (mean velocity, TKE `k`, Reynolds stresses).
#[derive(Clone, Copy, Debug, Default)]
pub struct TurbulencePointStats {
    pub count: u64,
    pub mean_u: [f64; 3],
    /// Reynolds normal stresses `[<u'u'>, <v'v'>, <w'w'>]`.
    pub reynolds_normal: [f64; 3],
    /// Reynolds shear stresses `[<u'v'>, <u'w'>, <v'w'>]`.
    pub reynolds_shear: [f64; 3],
    /// Turbulent kinetic energy `k = 0.5 * (<u'^2> + <v'^2> + <w'^2>)`.
    pub tke: f64,
}

/// Incremental Welford / Pébay online accumulator for mean velocity, TKE `k`, and full
/// symmetric Reynolds stress tensor `<u'_i u'_j>` across `N` probes or cells — requires
/// `O(N)` memory with zero time-history storage.
#[derive(Clone, Debug)]
pub struct WelfordTurbulenceAccumulator {
    count: u64,
    mean: Vec<[f64; 3]>,
    /// Running co-moments `C_xx, C_yy, C_zz` (divide by `count` or `count - 1`).
    c_diag: Vec<[f64; 3]>,
    /// Running co-moments `C_xy, C_xz, C_yz`.
    c_off: Vec<[f64; 3]>,
}

impl WelfordTurbulenceAccumulator {
    #[must_use]
    pub fn new(n_points: usize) -> Self {
        Self {
            count: 0,
            mean: vec![[0.0; 3]; n_points],
            c_diag: vec![[0.0; 3]; n_points],
            c_off: vec![[0.0; 3]; n_points],
        }
    }

    #[must_use]
    pub fn sample_count(&self) -> u64 {
        self.count
    }

    #[must_use]
    pub fn len(&self) -> usize {
        self.mean.len()
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.mean.is_empty()
    }

    /// Updates all points with a new instantaneous velocity snapshot `[ux, uy, uz]`.
    pub fn push_snapshot(&mut self, velocities: &[[f64; 3]]) {
        assert_eq!(
            velocities.len(),
            self.mean.len(),
            "WelfordTurbulenceAccumulator snapshot length mismatch"
        );
        self.count += 1;
        let inv_n = 1.0 / (self.count as f64);
        for (i, &u) in velocities.iter().enumerate() {
            let old = self.mean[i];
            let dx = u[0] - old[0];
            let dy = u[1] - old[1];
            let dz = u[2] - old[2];
            let nx = old[0] + dx * inv_n;
            let ny = old[1] + dy * inv_n;
            let nz = old[2] + dz * inv_n;
            self.mean[i] = [nx, ny, nz];
            let dx2 = u[0] - nx;
            let dy2 = u[1] - ny;
            let dz2 = u[2] - nz;
            self.c_diag[i][0] += dx * dx2;
            self.c_diag[i][1] += dy * dy2;
            self.c_diag[i][2] += dz * dz2;
            // Exact online co-moment update: C_xy += dx_old * dy_new
            self.c_off[i][0] += dx * dy2;
            self.c_off[i][1] += dx * dz2;
            self.c_off[i][2] += dy * dz2;
        }
    }

    /// Convenience adapter pushing a slice of `[ux, uy, uz, rho]` macro cells (e.g. direct GPU readback)
    /// scaled by `vel_scale` (`1.0` for lattice units, `c_u_ms` for physical `[m/s]`).
    pub fn push_macro_slice(
        &mut self,
        macro_cells: &[[f32; 4]],
        indices: &[usize],
        vel_scale: f64,
    ) {
        assert_eq!(indices.len(), self.mean.len());
        self.count += 1;
        let inv_n = 1.0 / (self.count as f64);
        for (i, &idx) in indices.iter().enumerate() {
            let m = macro_cells[idx];
            let u = [
                f64::from(m[0]) * vel_scale,
                f64::from(m[1]) * vel_scale,
                f64::from(m[2]) * vel_scale,
            ];
            let old = self.mean[i];
            let dx = u[0] - old[0];
            let dy = u[1] - old[1];
            let dz = u[2] - old[2];
            let nx = old[0] + dx * inv_n;
            let ny = old[1] + dy * inv_n;
            let nz = old[2] + dz * inv_n;
            self.mean[i] = [nx, ny, nz];
            let dx2 = u[0] - nx;
            let dy2 = u[1] - ny;
            let dz2 = u[2] - nz;
            self.c_diag[i][0] += dx * dx2;
            self.c_diag[i][1] += dy * dy2;
            self.c_diag[i][2] += dz * dz2;
            self.c_off[i][0] += dx * dy2;
            self.c_off[i][1] += dx * dz2;
            self.c_off[i][2] += dy * dz2;
        }
    }

    /// Returns population statistics (`1/N` Reynolds time-average) for point `i`.
    #[must_use]
    pub fn stats(&self, i: usize) -> TurbulencePointStats {
        if self.count == 0 || i >= self.mean.len() {
            return TurbulencePointStats::default();
        }
        let inv = 1.0 / (self.count as f64);
        let rn = [
            (self.c_diag[i][0] * inv).max(0.0),
            (self.c_diag[i][1] * inv).max(0.0),
            (self.c_diag[i][2] * inv).max(0.0),
        ];
        let rs = [
            self.c_off[i][0] * inv,
            self.c_off[i][1] * inv,
            self.c_off[i][2] * inv,
        ];
        let tke = 0.5 * (rn[0] + rn[1] + rn[2]);
        TurbulencePointStats {
            count: self.count,
            mean_u: self.mean[i],
            reynolds_normal: rn,
            reynolds_shear: rs,
            tke,
        }
    }

    #[must_use]
    pub fn all_stats(&self) -> Vec<TurbulencePointStats> {
        (0..self.mean.len()).map(|i| self.stats(i)).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn time_series_stationarity_distinguishes_settled_vs_drifting() {
        let steady: Vec<(f64, f64)> = (0..100)
            .map(|i| {
                let t = i as f64 * 0.01;
                (t, 1.25 + 0.005 * (t * 20.0).sin())
            })
            .collect();
        let st = analyze_time_series(&steady, 0.2, 1.0, 1.0, 2.0);
        assert!(st.is_stationary, "Expected stationary signal: {st:?}");
        assert!((st.mean - 1.25).abs() < 0.005);

        let drifting: Vec<(f64, f64)> = (0..100)
            .map(|i| {
                let t = i as f64 * 0.01;
                (t, 1.0 + 0.5 * t)
            })
            .collect();
        let dr = analyze_time_series(&drifting, 0.0, 1.0, 1.0, 5.0);
        assert!(
            !dr.is_stationary,
            "Expected drifting signal to fail stationarity"
        );
        assert!(dr.half_window_drift_pct > 15.0);
    }

    #[test]
    fn spalding_law_of_the_wall_matches_viscous_and_log_limits() {
        // Viscous sublayer: u+ = y+ for y+ <= 5
        for yp in [0.5, 1.0, 2.5, 4.0] {
            let up = spalding_u_plus(yp);
            assert!(
                (up - yp).abs() < 0.05,
                "Viscous sublayer mismatch at y+={yp}: u+={up}"
            );
            assert!((spalding_y_plus(up) - yp).abs() < 1.0e-10);
        }
        // Log-law asymptotic region: u+ -> (1/0.41)*ln(y+) + 5.2 for y+ >= 150
        for yp in [150.0, 500.0, 2000.0] {
            let up = spalding_u_plus(yp);
            let log_law = yp.ln() / 0.41 + 5.2;
            assert!(
                (up - log_law).abs() < 0.15,
                "Log-law mismatch at y+={yp}: spalding={up} vs log={log_law}"
            );
            assert!((spalding_y_plus(up) - yp).abs() < 1.0e-8);
        }
    }

    #[test]
    fn welford_online_turbulence_matches_two_pass_exact_to_machine_precision() {
        let n_steps = 250;
        let mut samples = Vec::with_capacity(n_steps);
        let mut acc = WelfordTurbulenceAccumulator::new(2);
        for k in 0..n_steps {
            let t = k as f64 * 0.17;
            let p0 = [
                10.0 + 1.2 * t.sin() + 0.3 * (2.3 * t).cos(),
                -0.5 + 0.7 * t.sin() - 0.4 * (1.7 * t).cos(),
                0.2 + 0.5 * (3.1 * t).sin(),
            ];
            let p1 = [
                5.0 + 0.4 * (1.1 * t).cos(),
                0.1 - 0.8 * (1.1 * t).cos(),
                -0.3 + 0.2 * (2.9 * t).sin(),
            ];
            samples.push([p0, p1]);
            acc.push_snapshot(&[p0, p1]);
        }

        for pt in 0..2 {
            let mut mean = [0.0; 3];
            for s in &samples {
                for a in 0..3 {
                    mean[a] += s[pt][a];
                }
            }
            for m in &mut mean {
                *m /= n_steps as f64;
            }
            let mut uu = 0.0;
            let mut vv = 0.0;
            let mut ww = 0.0;
            let mut uv = 0.0;
            let mut uw = 0.0;
            let mut vw = 0.0;
            for s in &samples {
                let du = s[pt][0] - mean[0];
                let dv = s[pt][1] - mean[1];
                let dw = s[pt][2] - mean[2];
                uu += du * du;
                vv += dv * dv;
                ww += dw * dw;
                uv += du * dv;
                uw += du * dw;
                vw += dv * dw;
            }
            let inv = 1.0 / (n_steps as f64);
            let st = acc.stats(pt);
            assert!((st.mean_u[0] - mean[0]).abs() < 1.0e-12);
            assert!((st.reynolds_normal[0] - uu * inv).abs() < 1.0e-12);
            assert!((st.reynolds_normal[1] - vv * inv).abs() < 1.0e-12);
            assert!((st.reynolds_normal[2] - ww * inv).abs() < 1.0e-12);
            assert!((st.reynolds_shear[0] - uv * inv).abs() < 1.0e-12);
            assert!((st.reynolds_shear[1] - uw * inv).abs() < 1.0e-12);
            assert!((st.reynolds_shear[2] - vw * inv).abs() < 1.0e-12);
            assert!((st.tke - 0.5 * (uu + vv + ww) * inv).abs() < 1.0e-12);
        }
    }
}
