//! Surface thermal radiation (`q_rad = ε σ (T_s^4 - T_env^4)`) and ray-traced Monte-Carlo
//! view-factor matrix `F_ij` + gray-diffuse radiosity solver for cavities and enclosures.

use crate::thermo::STEFAN_BOLTZMANN;
use glam::Vec3;

/// Net gray-diffuse surface radiation flux leaving a surface at `t_surface_k` facing an ambient
/// enclosure at `t_env_k`: `q_rad = ε σ (T_s^4 - T_env^4)` `[W/m²]` (`> 0` cools surface).
#[inline]
#[must_use]
pub fn surface_radiation_flux_w_m2(emissivity: f64, t_surface_k: f64, t_env_k: f64) -> f64 {
    let eps = emissivity.clamp(0.0, 1.0);
    let ts = t_surface_k.max(0.0);
    let te = t_env_k.max(0.0);
    eps * STEFAN_BOLTZMANN * (ts.powi(4) - te.powi(4))
}

/// Analytical radiative equilibrium temperature `[K]` of a surface in vacuum absorbing net flux
/// `q_absorbed_w_m2` while radiating with emissivity `ε` to environment `t_env_k`:
/// `T_eq = (T_env^4 + q_absorbed / (ε σ))^(1/4)`.
#[inline]
#[must_use]
pub fn vacuum_radiative_equilibrium_k(q_absorbed_w_m2: f64, emissivity: f64, t_env_k: f64) -> f64 {
    let eps = emissivity.clamp(1.0e-6, 1.0);
    let te = t_env_k.max(0.0);
    let rhs = (te.powi(4) + q_absorbed_w_m2 / (eps * STEFAN_BOLTZMANN)).max(0.0);
    rhs.powf(0.25)
}

/// Planar triangle patch used for enclosure view-factor ray tracing and radiosity balance.
#[derive(Clone, Copy, Debug)]
pub struct RadiationPatch {
    pub v0: Vec3,
    pub v1: Vec3,
    pub v2: Vec3,
    pub normal: Vec3,
    pub area: f64,
    pub emissivity: f64,
    pub temperature_k: f64,
}

impl RadiationPatch {
    #[must_use]
    pub fn from_triangle(
        v0: Vec3,
        v1: Vec3,
        v2: Vec3,
        emissivity: f64,
        temperature_k: f64,
    ) -> Self {
        let cross = (v1 - v0).cross(v2 - v0);
        let area = 0.5 * f64::from(cross.length());
        let normal = cross.normalize_or_zero();
        Self {
            v0,
            v1,
            v2,
            normal,
            area,
            emissivity: emissivity.clamp(1.0e-4, 1.0),
            temperature_k: temperature_k.max(1.0),
        }
    }
}

/// Möller–Trumbore ray-triangle intersection returning positive distance `t` if hit.
#[inline]
fn ray_triangle_hit(orig: Vec3, dir: Vec3, v0: Vec3, v1: Vec3, v2: Vec3) -> Option<f32> {
    let e1 = v1 - v0;
    let e2 = v2 - v0;
    let p = dir.cross(e2);
    let det = e1.dot(p);
    if det.abs() < 1.0e-8 {
        return None;
    }
    let inv_det = 1.0 / det;
    let tvec = orig - v0;
    let u = tvec.dot(p) * inv_det;
    if !(0.0..=1.0).contains(&u) {
        return None;
    }
    let q = tvec.cross(e1);
    let v = dir.dot(q) * inv_det;
    if v < 0.0 || u + v > 1.0 {
        return None;
    }
    let t = e2.dot(q) * inv_det;
    (t > 1.0e-5).then_some(t)
}

/// Deterministic xorshift64 PRNG for reproducible cosine-weighted hemisphere Monte-Carlo ray tracing.
#[inline]
fn next_u01(state: &mut u64) -> f32 {
    let mut x = *state;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    *state = x;
    ((x >> 40) as f32) * (1.0 / 16_777_216.0)
}

/// Computes the surface-to-surface diffuse view-factor matrix `F[i][j]` for a set of patches
/// using cosine-weighted hemisphere Monte-Carlo ray tracing (with optional reciprocity enforcement).
/// `F[i][j]` is the fraction of diffuse radiation leaving patch `i` that directly strikes patch `j`.
#[must_use]
pub fn compute_view_factors(
    patches: &[RadiationPatch],
    rays_per_patch: usize,
    enforce_reciprocity: bool,
) -> Vec<Vec<f64>> {
    let n = patches.len();
    let mut f = vec![vec![0.0_f64; n]; n];
    if n == 0 || rays_per_patch == 0 {
        return f;
    }

    for (i, pi) in patches.iter().enumerate() {
        if pi.area <= 0.0 || pi.normal.length_squared() < 0.5 {
            continue;
        }
        let nrm = pi.normal.normalize();
        let helper = if nrm.y.abs() < 0.9 { Vec3::Y } else { Vec3::X };
        let t_u = nrm.cross(helper).normalize();
        let t_v = nrm.cross(t_u).normalize();
        let mut rng = 0x9E37_79B9_7F4A_7C15_u64 ^ ((i as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9));
        let mut hits = vec![0usize; n];

        for _ in 0..rays_per_patch {
            // Uniform random point inside triangle i
            let mut r1 = next_u01(&mut rng);
            let mut r2 = next_u01(&mut rng);
            if r1 + r2 > 1.0 {
                r1 = 1.0 - r1;
                r2 = 1.0 - r2;
            }
            let orig = pi.v0 + (pi.v1 - pi.v0) * r1 + (pi.v2 - pi.v0) * r2 + nrm * 1.0e-4;

            // Cosine-weighted hemisphere direction around `nrm`
            let u1 = next_u01(&mut rng);
            let u2 = next_u01(&mut rng);
            let rad = u1.sqrt();
            let phi = std::f32::consts::TAU * u2;
            let local_x = rad * phi.cos();
            let local_y = rad * phi.sin();
            let local_z = (1.0 - u1).max(0.0).sqrt();
            let dir = (t_u * local_x + t_v * local_y + nrm * local_z).normalize();

            let mut best_t = f32::INFINITY;
            let mut best_j: Option<usize> = None;
            for (j, pj) in patches.iter().enumerate() {
                if j == i {
                    continue;
                }
                if let Some(t) = ray_triangle_hit(orig, dir, pj.v0, pj.v1, pj.v2) {
                    if t < best_t {
                        best_t = t;
                        best_j = Some(j);
                    }
                }
            }
            if let Some(j) = best_j {
                hits[j] += 1;
            }
        }
        let inv_rays = 1.0 / (rays_per_patch as f64);
        for j in 0..n {
            f[i][j] = (hits[j] as f64) * inv_rays;
        }
    }

    if enforce_reciprocity {
        // Iterative Sinkhorn-style reciprocity + closed-enclosure projection:
        // preserves exact A_i F_ij = A_j F_ji and removes Monte-Carlo row-sum leak on closed enclosures.
        let is_closed = (0..n).all(|i| {
            let s: f64 = f[i].iter().sum();
            s > 0.98
        });
        let iters = if is_closed { 25 } else { 1 };
        for _ in 0..iters {
            for i in 0..n {
                for j in (i + 1)..n {
                    let avg_af = 0.5 * (patches[i].area * f[i][j] + patches[j].area * f[j][i]);
                    if patches[i].area > 0.0 {
                        f[i][j] = avg_af / patches[i].area;
                    }
                    if patches[j].area > 0.0 {
                        f[j][i] = avg_af / patches[j].area;
                    }
                }
            }
            if is_closed {
                for row in &mut f {
                    let s: f64 = row.iter().sum();
                    if s > 1.0e-12 {
                        let inv = 1.0 / s;
                        for val in row.iter_mut() {
                            *val *= inv;
                        }
                    }
                }
            }
        }
        // Final exact reciprocity pass
        for i in 0..n {
            for j in (i + 1)..n {
                let avg_af = 0.5 * (patches[i].area * f[i][j] + patches[j].area * f[j][i]);
                if patches[i].area > 0.0 {
                    f[i][j] = avg_af / patches[i].area;
                }
                if patches[j].area > 0.0 {
                    f[j][i] = avg_af / patches[j].area;
                }
            }
        }
    }
    f
}

/// Solves gray-diffuse enclosure radiosity `(I - (1 - ε_i) F_ij) J_j = ε_i σ T_i^4 + (1 - ε_i)(1 - ∑F_ij) σ T_env^4`
/// via Gauss–Seidel iteration and returns the net outgoing radiative heat flux `q_net[i]` `[W/m²]` per patch.
#[must_use]
pub fn solve_radiosity_fluxes(
    patches: &[RadiationPatch],
    view_factors: &[Vec<f64>],
    t_env_k: f64,
) -> Vec<f64> {
    let n = patches.len();
    if n == 0 {
        return Vec::new();
    }
    let e_env = STEFAN_BOLTZMANN * t_env_k.max(0.0).powi(4);
    let mut j_rad: Vec<f64> = patches
        .iter()
        .map(|p| STEFAN_BOLTZMANN * p.temperature_k.powi(4))
        .collect();

    for _iter in 0..200 {
        let mut max_diff = 0.0_f64;
        for i in 0..n {
            let eps = patches[i].emissivity.clamp(1.0e-4, 1.0);
            let e_b = STEFAN_BOLTZMANN * patches[i].temperature_k.powi(4);
            let mut f_sum = 0.0_f64;
            let mut g_in = 0.0_f64;
            for (k, &jk) in j_rad.iter().enumerate() {
                let fik = view_factors[i][k];
                f_sum += fik;
                g_in += fik * jk;
            }
            let f_env = (1.0 - f_sum).max(0.0);
            g_in += f_env * e_env;
            let j_new = eps * e_b + (1.0 - eps) * g_in;
            max_diff = max_diff.max((j_new - j_rad[i]).abs());
            j_rad[i] = j_new;
        }
        if max_diff < 1.0e-6 {
            break;
        }
    }

    let mut q_net = vec![0.0_f64; n];
    for i in 0..n {
        let eps = patches[i].emissivity.clamp(1.0e-4, 1.0);
        let e_b = STEFAN_BOLTZMANN * patches[i].temperature_k.powi(4);
        // q_i = ε_i / (1 - ε_i) * (E_bi - J_i) when ε < 1, else E_bi - G_i
        if eps < 0.999_9 {
            q_net[i] = (eps / (1.0 - eps)) * (e_b - j_rad[i]);
        } else {
            let mut f_sum = 0.0_f64;
            let mut g_in = 0.0_f64;
            for (k, &jk) in j_rad.iter().enumerate() {
                f_sum += view_factors[i][k];
                g_in += view_factors[i][k] * jk;
            }
            g_in += (1.0 - f_sum).max(0.0) * e_env;
            q_net[i] = e_b - g_in;
        }
    }
    q_net
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn closed_cube_view_factors_satisfy_enclosure_and_reciprocity() {
        // Unit cube [0,1]^3 with inward-facing normals (12 triangles = 6 faces)
        let mut patches = Vec::new();
        let add_quad = |patches: &mut Vec<RadiationPatch>,
                        a: Vec3,
                        b: Vec3,
                        c: Vec3,
                        d: Vec3,
                        eps: f64,
                        tk: f64| {
            patches.push(RadiationPatch::from_triangle(a, b, c, eps, tk));
            patches.push(RadiationPatch::from_triangle(a, c, d, eps, tk));
        };
        let p000 = Vec3::new(0.0, 0.0, 0.0);
        let p100 = Vec3::new(1.0, 0.0, 0.0);
        let p110 = Vec3::new(1.0, 1.0, 0.0);
        let p010 = Vec3::new(0.0, 1.0, 0.0);
        let p001 = Vec3::new(0.0, 0.0, 1.0);
        let p101 = Vec3::new(1.0, 0.0, 1.0);
        let p111 = Vec3::new(1.0, 1.0, 1.0);
        let p011 = Vec3::new(0.0, 1.0, 1.0);

        // Inward normals
        add_quad(&mut patches, p000, p100, p110, p010, 0.8, 600.0); // z=0 (+Z)
        add_quad(&mut patches, p001, p011, p111, p101, 0.8, 300.0); // z=1 (-Z)
        add_quad(&mut patches, p000, p001, p101, p100, 0.8, 450.0); // y=0 (+Y)
        add_quad(&mut patches, p010, p110, p111, p011, 0.8, 450.0); // y=1 (-Y)
        add_quad(&mut patches, p000, p010, p011, p001, 0.8, 450.0); // x=0 (+X)
        add_quad(&mut patches, p100, p101, p111, p110, 0.8, 450.0); // x=1 (-X)

        let f = compute_view_factors(&patches, 4000, true);
        for (i, row) in f.iter().enumerate() {
            let s: f64 = row.iter().sum();
            assert!((s - 1.0).abs() < 0.02, "enclosure row {i} sum = {s}");
            for (j, &fij) in row.iter().enumerate() {
                let lhs = patches[i].area * fij;
                let rhs = patches[j].area * f[j][i];
                assert!((lhs - rhs).abs() < 1.0e-12, "reciprocity failed ({i},{j})");
            }
        }
        // Opposite face view factor for unit cube is exactly 0.199825
        let f_opp = f[0][2] + f[0][3] + f[1][2] + f[1][3];
        let f_face_opp = 0.5 * f_opp;
        assert!(
            (f_face_opp - 0.1998).abs() < 0.02,
            "cube opposite face F_12={f_face_opp:.4} vs 0.1998"
        );

        // Closed enclosure energy conservation: sum(A_i * q_i) == 0
        let q = solve_radiosity_fluxes(&patches, &f, 300.0);
        let q_total: f64 = patches.iter().zip(&q).map(|(p, &qi)| p.area * qi).sum();
        assert!(
            q_total.abs() < 1.0,
            "radiosity energy imbalance = {q_total} W"
        );
    }

    #[test]
    fn vacuum_radiative_equilibrium_exact() {
        let q_in = 1000.0; // W/m²
        let eps = 0.85;
        let t_env = 300.0;
        let t_eq = vacuum_radiative_equilibrium_k(q_in, eps, t_env);
        let q_out = surface_radiation_flux_w_m2(eps, t_eq, t_env);
        assert!((q_out - q_in).abs() < 1.0e-9);
    }
}
