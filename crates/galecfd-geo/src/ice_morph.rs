//! Surface ice-accretion morphing (`v1.4`): deforms a triangulated airfoil/body [`Mesh`]
//! outward along smooth area-weighted vertex normals by a spatially varying ice-thickness
//! field `delta_ice [m]`, with optional tangential Laplacian anti-foldover smoothing and
//! exact accreted ice volume / mass computation for immediate iced-wing `A/B Diff` aerodynamics.

use crate::Mesh;
use glam::Vec3;

/// Configuration for surface ice-thickness morphing.
#[derive(Clone, Copy, Debug)]
pub struct IceMorphConfig {
    /// Number of gentle tangential smoothing passes on thickness to prevent self-intersection
    /// foldovers at sharp concave horn roots (`0` = raw exact displacement).
    pub smooth_passes: usize,
    /// Smoothing weight in `[0.0, 0.5]` per pass.
    pub smooth_weight: f32,
    /// Average ice density `[kg/m^3]` used to estimate accreted ice mass (`917` glaze, `650` rime).
    pub ice_density_kg_m3: f64,
}

impl Default for IceMorphConfig {
    fn default() -> Self {
        Self {
            smooth_passes: 2,
            smooth_weight: 0.25,
            ice_density_kg_m3: 917.0,
        }
    }
}

/// Result of morphing a surface [`Mesh`] with an accreted ice-thickness distribution.
#[derive(Clone, Debug)]
pub struct IceMorphResult {
    pub morphed_mesh: Mesh,
    pub max_thickness_m: f64,
    pub mean_thickness_m: f64,
    pub volume_before_m3: f64,
    pub volume_after_m3: f64,
    pub accreted_volume_m3: f64,
    pub accreted_mass_kg: f64,
}

/// Computes area-weighted outward unit vertex normals for a [`Mesh`].
#[must_use]
pub fn compute_vertex_normals(mesh: &Mesh) -> Vec<Vec3> {
    let mut normals = vec![Vec3::ZERO; mesh.vertices.len()];
    for &[a, b, c] in &mesh.indices {
        let va = Vec3::from_array(mesh.vertices[a as usize]);
        let vb = Vec3::from_array(mesh.vertices[b as usize]);
        let vc = Vec3::from_array(mesh.vertices[c as usize]);
        // Cross product magnitude equals 2 * triangle area (area-weighted normal)
        let n = (vb - va).cross(vc - va);
        if n.is_finite() {
            normals[a as usize] += n;
            normals[b as usize] += n;
            normals[c as usize] += n;
        }
    }
    for n in &mut normals {
        let len = n.length();
        if len > 1.0e-12 {
            *n /= len;
        } else {
            *n = Vec3::Y;
        }
    }
    normals
}

/// Builds 1-ring vertex adjacency lists from a mesh's triangle index buffer.
fn vertex_neighbors(n_verts: usize, indices: &[[u32; 3]]) -> Vec<Vec<usize>> {
    let mut adj = vec![Vec::<usize>::new(); n_verts];
    for &[a, b, c] in indices {
        let [ia, ib, ic] = [a as usize, b as usize, c as usize];
        for (u, v) in [(ia, ib), (ib, ic), (ic, ia)] {
            if u < n_verts && v < n_verts {
                if !adj[u].contains(&v) {
                    adj[u].push(v);
                }
                if !adj[v].contains(&u) {
                    adj[v].push(u);
                }
            }
        }
    }
    adj
}

/// Morphs a clean [`Mesh`] outward along smooth area-weighted vertex normals by `thickness_m`
/// (`thickness_m.len() == mesh.vertices.len()`, negative/non-finite entries clamped to `0.0`).
#[must_use]
pub fn morph_mesh_by_ice_thickness(
    mesh: &Mesh,
    thickness_m: &[f32],
    cfg: IceMorphConfig,
) -> IceMorphResult {
    let n_verts = mesh.vertices.len();
    let vol_before = mesh.signed_volume().abs();
    let normals = compute_vertex_normals(mesh);

    let mut thick: Vec<f32> = (0..n_verts)
        .map(|i| {
            let v = thickness_m.get(i).copied().unwrap_or(0.0);
            if v.is_finite() && v > 0.0 {
                v
            } else {
                0.0
            }
        })
        .collect();

    if cfg.smooth_passes > 0 && cfg.smooth_weight > 0.0 {
        let w = cfg.smooth_weight.clamp(0.0, 0.5);
        let adj = vertex_neighbors(n_verts, &mesh.indices);
        for _ in 0..cfg.smooth_passes {
            let prev = thick.clone();
            for i in 0..n_verts {
                if adj[i].is_empty() {
                    continue;
                }
                let mean_nb: f32 =
                    adj[i].iter().map(|&j| prev[j]).sum::<f32>() / (adj[i].len() as f32);
                thick[i] = ((1.0 - w) * prev[i] + w * mean_nb).max(0.0);
            }
        }
    }

    let mut max_t = 0.0_f64;
    let mut sum_t = 0.0_f64;
    let mut displaced = Vec::with_capacity(n_verts);
    for i in 0..n_verts {
        let t = thick[i];
        max_t = max_t.max(f64::from(t));
        sum_t += f64::from(t);
        let v = Vec3::from_array(mesh.vertices[i]) + normals[i] * t;
        displaced.push(v.to_array());
    }

    let mut tris = Vec::with_capacity(mesh.indices.len());
    for &[a, b, c] in &mesh.indices {
        tris.push([
            displaced[a as usize],
            displaced[b as usize],
            displaced[c as usize],
        ]);
    }
    let morphed_mesh =
        Mesh::from_triangles(format!("{}_iced", mesh.name), &tris).unwrap_or_else(|_| mesh.clone());
    let vol_after = morphed_mesh.signed_volume().abs();
    let accreted_vol = (vol_after - vol_before).max(0.0);
    let accreted_mass = accreted_vol * cfg.ice_density_kg_m3.max(0.0);

    IceMorphResult {
        morphed_mesh,
        max_thickness_m: max_t,
        mean_thickness_m: sum_t / (n_verts.max(1) as f64),
        volume_before_m3: vol_before,
        volume_after_m3: vol_after,
        accreted_volume_m3: accreted_vol,
        accreted_mass_kg: accreted_mass,
    }
}

/// Maps 2D profile/chordwise ice-thickness samples `(x, y, thickness_m)` (e.g., from a Messinger
/// airfoil icing strip) onto a 3D extruded wing [`Mesh`] via nearest-profile-point interpolation
/// and returns the morphed 3D iced wing.
#[must_use]
pub fn morph_wing_from_profile_ice(
    mesh: &Mesh,
    profile_samples_xy_t: &[(f32, f32, f32)],
    influence_radius_m: f32,
    cfg: IceMorphConfig,
) -> IceMorphResult {
    let r2_max = influence_radius_m.max(1.0e-5).powi(2);
    let mut per_vert = vec![0.0_f32; mesh.vertices.len()];
    if !profile_samples_xy_t.is_empty() {
        for (i, v) in mesh.vertices.iter().enumerate() {
            let mut best_d2 = f32::INFINITY;
            let mut best_t = 0.0_f32;
            for &(px, py, t) in profile_samples_xy_t {
                let dx = v[0] - px;
                let dy = v[1] - py;
                let d2 = dx * dx + dy * dy;
                if d2 < best_d2 {
                    best_d2 = d2;
                    best_t = t;
                }
            }
            if best_d2 <= r2_max && best_t.is_finite() && best_t > 0.0 {
                per_vert[i] = best_t;
            }
        }
    }
    morph_mesh_by_ice_thickness(mesh, &per_vert, cfg)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::generate_sphere;
    use std::f64::consts::PI;

    #[test]
    fn uniform_sphere_ice_morph_matches_analytical_shell_volume() {
        let r0 = 0.5_f64;
        let dr = 0.05_f64;
        let sphere = generate_sphere(r0 as f32, 32, 64);
        let thickness = vec![dr as f32; sphere.vertices.len()];
        let res = morph_mesh_by_ice_thickness(
            &sphere,
            &thickness,
            IceMorphConfig {
                smooth_passes: 0,
                smooth_weight: 0.0,
                ice_density_kg_m3: 917.0,
            },
        );
        let expected_v0 = (4.0 / 3.0) * PI * r0.powi(3);
        let expected_v1 = (4.0 / 3.0) * PI * (r0 + dr).powi(3);
        let expected_dv = expected_v1 - expected_v0;
        let rel_err = ((res.accreted_volume_m3 - expected_dv) / expected_dv).abs();
        assert!(
            rel_err < 0.02,
            "Ice shell volume error {:.2}% (got {:.6}, expected {:.6})",
            rel_err * 100.0,
            res.accreted_volume_m3,
            expected_dv
        );
        assert!((res.max_thickness_m - dr).abs() < 1.0e-6);
        assert!((res.accreted_mass_kg - res.accreted_volume_m3 * 917.0).abs() < 1.0e-9);
    }
}
