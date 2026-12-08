//! Parametric 3D rotor, propeller, and turbomachinery impeller geometry generators (`v1.5`, pure CPU).
//! Generates watertight triangulated meshes for:
//! - Multi-blade twisted propellers (`generate_propeller_mesh`)
//! - Axial cooling-fan / compressor impellers (`generate_axial_impeller_mesh`)
//! - Backward-curved centrifugal blower impellers (`generate_centrifugal_impeller_mesh`)

use crate::{GeoError, Mesh};
use std::f32::consts::PI;

/// Specification for a multi-blade twisted propeller (axis along `+X`).
#[derive(Clone, Copy, Debug)]
pub struct PropellerGeoSpec {
    pub num_blades: u32,
    pub radius_m: f32,
    pub hub_radius_m: f32,
    pub root_chord_m: f32,
    pub tip_chord_m: f32,
    pub root_pitch_deg: f32,
    pub tip_pitch_deg: f32,
    pub thickness_ratio: f32,
    pub radial_stations: u32,
}

impl Default for PropellerGeoSpec {
    fn default() -> Self {
        Self {
            num_blades: 3,
            radius_m: 0.25,
            hub_radius_m: 0.045,
            root_chord_m: 0.055,
            tip_chord_m: 0.025,
            root_pitch_deg: 38.0,
            tip_pitch_deg: 16.0,
            thickness_ratio: 0.12,
            radial_stations: 14,
        }
    }
}

/// Specification for a 3D axial fan / turbomachinery impeller (axis along `+X`).
#[derive(Clone, Copy, Debug)]
pub struct AxialImpellerSpec {
    pub num_blades: u32,
    pub outer_radius_m: f32,
    pub hub_radius_m: f32,
    pub axial_depth_m: f32,
    pub blade_pitch_deg: f32,
    pub blade_thickness_m: f32,
}

impl Default for AxialImpellerSpec {
    fn default() -> Self {
        Self {
            num_blades: 5,
            outer_radius_m: 0.058,
            hub_radius_m: 0.020,
            axial_depth_m: 0.024,
            blade_pitch_deg: 34.0,
            blade_thickness_m: 0.0028,
        }
    }
}

fn push_closed_cylinder_x(tris: &mut Vec<[[f32; 3]; 3]>, x0: f32, x1: f32, radius: f32, segs: u32) {
    let n = segs.max(12);
    let c0 = [x0, 0.0, 0.0];
    let c1 = [x1, 0.0, 0.0];
    for i in 0..n {
        let a0 = 2.0 * PI * (i as f32) / (n as f32);
        let a1 = 2.0 * PI * ((i + 1) as f32) / (n as f32);
        let p00 = [x0, radius * a0.cos(), radius * a0.sin()];
        let p01 = [x0, radius * a1.cos(), radius * a1.sin()];
        let p10 = [x1, radius * a0.cos(), radius * a0.sin()];
        let p11 = [x1, radius * a1.cos(), radius * a1.sin()];
        // Side quads (outward normal)
        tris.push([p00, p10, p11]);
        tris.push([p00, p11, p01]);
        // Caps
        tris.push([c0, p01, p00]);
        tris.push([c1, p10, p11]);
    }
}

fn naca00xx_ring(chord: f32, thick_ratio: f32, n_half: usize) -> Vec<[f32; 2]> {
    let mut ring = Vec::with_capacity(2 * n_half);
    let half_t = |s: f32| -> f32 {
        let s = s.clamp(0.0, 1.0);
        5.0 * thick_ratio
            * chord
            * (0.2969 * s.sqrt() - 0.1260 * s - 0.3516 * s * s + 0.2843 * s.powi(3)
                - 0.1036 * s.powi(4))
    };
    for i in 0..=n_half {
        let s = 0.5 * (1.0 - (PI * (i as f32) / (n_half as f32)).cos());
        ring.push([(s - 0.35) * chord, half_t(s)]);
    }
    for i in (1..n_half).rev() {
        let s = 0.5 * (1.0 - (PI * (i as f32) / (n_half as f32)).cos());
        ring.push([(s - 0.35) * chord, -half_t(s)]);
    }
    ring
}

/// Generates a watertight 3D multi-blade twisted propeller [`Mesh`] rotating around the `+X` axis.
pub fn generate_propeller_mesh(spec: PropellerGeoSpec) -> Result<Mesh, GeoError> {
    let nb = spec.num_blades.clamp(2, 8);
    let r_tip = spec.radius_m.max(0.02);
    let r_hub = spec.hub_radius_m.clamp(0.005, 0.5 * r_tip);
    let n_rad = spec.radial_stations.clamp(6, 32) as usize;
    let n_prof = 10usize;
    let mut tris = Vec::new();

    // Central cylindrical spinner hub
    let hub_half_len = (0.65 * spec.root_chord_m).max(0.01);
    push_closed_cylinder_x(&mut tris, -hub_half_len, hub_half_len, r_hub, 24);

    for b in 0..nb {
        let az0 = 2.0 * PI * (b as f32) / (nb as f32);
        let mut rings: Vec<Vec<[f32; 3]>> = Vec::with_capacity(n_rad + 1);
        for ir in 0..=n_rad {
            let frac = (ir as f32) / (n_rad as f32);
            let r = (r_hub * 1.01) + (r_tip - r_hub * 1.01) * frac;
            // Elliptical-taper chord blending root -> tip with smooth tip rounding
            let tip_taper = if frac > 0.85 {
                let u = (frac - 0.85) / 0.15;
                (1.0 - 0.55 * u * u).max(0.25)
            } else {
                1.0
            };
            let chord = (spec.root_chord_m * (1.0 - frac) + spec.tip_chord_m * frac) * tip_taper;
            let pitch_rad =
                (spec.root_pitch_deg * (1.0 - frac) + spec.tip_pitch_deg * frac).to_radians();
            let (sp, cp) = pitch_rad.sin_cos();
            let profile = naca00xx_ring(chord, spec.thickness_ratio.clamp(0.06, 0.24), n_prof);
            let (sa, ca) = az0.sin_cos();
            let mut ring3 = Vec::with_capacity(profile.len());
            for [xc, yc] in profile {
                // Local blade frame: xc along tangential chord, yc normal to chord -> rotate by pitch into (X_axial, T_tangential)
                let x_ax = xc * sp + yc * cp;
                let t_tan = xc * cp - yc * sp;
                // Map (r, t_tan) into YZ plane rotated by blade azimuth az0
                let y = r * ca - t_tan * sa;
                let z = r * sa + t_tan * ca;
                ring3.push([x_ax, y, z]);
            }
            rings.push(ring3);
        }
        let m = rings[0].len();
        for ir in 0..n_rad {
            for k in 0..m {
                let kn = (k + 1) % m;
                let a = rings[ir][k];
                let b_pt = rings[ir][kn];
                let c = rings[ir + 1][kn];
                let d = rings[ir + 1][k];
                tris.push([a, b_pt, c]);
                tris.push([a, c, d]);
            }
        }
        // Watertight root cap + tip cap (every blade is a closed manifold for exact SDF voxelization)
        let root = &rings[0];
        let mut root_c = [0.0_f32; 3];
        for p in root {
            root_c[0] += p[0];
            root_c[1] += p[1];
            root_c[2] += p[2];
        }
        let inv = 1.0 / (m as f32);
        root_c = [root_c[0] * inv, root_c[1] * inv, root_c[2] * inv];
        for k in 0..m {
            let kn = (k + 1) % m;
            tris.push([root_c, root[kn], root[k]]);
        }
        let tip = &rings[n_rad];
        let mut tip_c = [0.0_f32; 3];
        for p in tip {
            tip_c[0] += p[0];
            tip_c[1] += p[1];
            tip_c[2] += p[2];
        }
        tip_c = [tip_c[0] * inv, tip_c[1] * inv, tip_c[2] * inv];
        for k in 0..m {
            let kn = (k + 1) % m;
            tris.push([tip_c, tip[k], tip[kn]]);
        }
    }

    Mesh::from_triangles(format!("propeller_{nb}blade"), &tris)
}

/// Generates a watertight 3D axial cooling-fan / turbomachine impeller [`Mesh`] (axis `+X`).
pub fn generate_axial_impeller_mesh(spec: AxialImpellerSpec) -> Result<Mesh, GeoError> {
    let nb = spec.num_blades.clamp(3, 12);
    let r_out = spec.outer_radius_m.max(0.015);
    let r_hub = spec.hub_radius_m.clamp(0.004, 0.65 * r_out);
    let depth = spec.axial_depth_m.max(0.008);
    let thick = spec.blade_thickness_m.clamp(0.001, 0.25 * depth);
    let pitch = spec.blade_pitch_deg.clamp(12.0, 68.0).to_radians();
    let (sp, cp) = pitch.sin_cos();
    let chord = (depth / sp.max(0.25)).min(1.6 * r_out);
    let mut tris = Vec::new();

    // Central motor hub cylinder
    push_closed_cylinder_x(&mut tris, -0.5 * depth, 0.5 * depth, r_hub, 24);

    // Swept cambered-plate blades from r_hub to r_out
    let nr = 8usize;
    let nc = 6usize;
    for b in 0..nb {
        let az_base = 2.0 * PI * (b as f32) / (nb as f32);
        let mut rings: Vec<Vec<[f32; 3]>> = Vec::with_capacity(nr + 1);
        for ir in 0..=nr {
            let fr = (ir as f32) / (nr as f32);
            let r = (r_hub * 1.01) + (r_out - r_hub * 1.01) * fr;
            let sweep = 0.18 * fr * fr; // realistic acoustic forward blade sweep
            let az = az_base + sweep;
            let (sa, ca) = az.sin_cos();
            let mut ring = Vec::with_capacity(2 * nc + 2);
            // Upper surface LE -> TE then lower surface TE -> LE
            for ic in 0..=nc {
                let s = (ic as f32) / (nc as f32);
                let xc = (s - 0.5) * chord;
                let camber = 0.08 * chord * 4.0 * s * (1.0 - s);
                let yc = camber + 0.5 * thick;
                let x_ax = xc * sp + yc * cp;
                let t_tan = xc * cp - yc * sp;
                ring.push([x_ax, r * ca - t_tan * sa, r * sa + t_tan * ca]);
            }
            for ic in (0..=nc).rev() {
                let s = (ic as f32) / (nc as f32);
                let xc = (s - 0.5) * chord;
                let camber = 0.08 * chord * 4.0 * s * (1.0 - s);
                let yc = camber - 0.5 * thick;
                let x_ax = xc * sp + yc * cp;
                let t_tan = xc * cp - yc * sp;
                ring.push([x_ax, r * ca - t_tan * sa, r * sa + t_tan * ca]);
            }
            rings.push(ring);
        }
        let m = rings[0].len();
        for ir in 0..nr {
            for k in 0..m {
                let kn = (k + 1) % m;
                tris.push([rings[ir][k], rings[ir][kn], rings[ir + 1][kn]]);
                tris.push([rings[ir][k], rings[ir + 1][kn], rings[ir + 1][k]]);
            }
        }
        let inv = 1.0 / (m as f32);
        let root = &rings[0];
        let mut rc = [0.0_f32; 3];
        for p in root {
            rc[0] += p[0];
            rc[1] += p[1];
            rc[2] += p[2];
        }
        rc = [rc[0] * inv, rc[1] * inv, rc[2] * inv];
        for k in 0..m {
            tris.push([rc, root[(k + 1) % m], root[k]]);
        }
        let tip = &rings[nr];
        let mut c = [0.0_f32; 3];
        for p in tip {
            c[0] += p[0];
            c[1] += p[1];
            c[2] += p[2];
        }
        c = [c[0] * inv, c[1] * inv, c[2] * inv];
        for k in 0..m {
            tris.push([c, tip[k], tip[(k + 1) % m]]);
        }
    }

    Mesh::from_triangles(format!("axial_impeller_{nb}blade"), &tris)
}

/// Generates a backward-curved centrifugal blower impeller [`Mesh`] (axis `+X`).
pub fn generate_centrifugal_impeller_mesh(
    num_blades: u32,
    r_in_m: f32,
    r_out_m: f32,
    width_m: f32,
    blade_thick_m: f32,
) -> Result<Mesh, GeoError> {
    let nb = num_blades.clamp(4, 16);
    let r_out = r_out_m.max(0.02);
    let r_in = r_in_m.clamp(0.005, 0.75 * r_out);
    let w = width_m.max(0.005);
    let t = blade_thick_m.clamp(0.001, 0.15 * r_out);
    let mut tris = Vec::new();

    // Solid backplate disk at x in [-0.5*w - t, -0.5*w]
    push_closed_cylinder_x(&mut tris, -0.5 * w - t, -0.5 * w, r_out, 32);

    // Backward-curved radial vanes spanning x in [-0.5*w, +0.5*w]
    let nr = 8usize;
    for b in 0..nb {
        let az0 = 2.0 * PI * (b as f32) / (nb as f32);
        let mut pts_l = Vec::with_capacity(nr + 1);
        let mut pts_r = Vec::with_capacity(nr + 1);
        for ir in 0..=nr {
            let f = (ir as f32) / (nr as f32);
            let r = r_in + (r_out - r_in) * f;
            let az = az0 - 0.45 * f * f; // backward curve
            let (sa, ca) = az.sin_cos();
            let ny = -sa;
            let nz = ca;
            pts_l.push((r * ca + 0.5 * t * ny, r * sa + 0.5 * t * nz));
            pts_r.push((r * ca - 0.5 * t * ny, r * sa - 0.5 * t * nz));
        }
        let x0 = -0.5 * w;
        let x1 = 0.5 * w;
        for ir in 0..nr {
            let (yl0, zl0) = pts_l[ir];
            let (yl1, zl1) = pts_l[ir + 1];
            let (yr0, zr0) = pts_r[ir];
            let (yr1, zr1) = pts_r[ir + 1];
            // Side faces
            tris.push([[x0, yl0, zl0], [x1, yl0, zl0], [x1, yl1, zl1]]);
            tris.push([[x0, yl0, zl0], [x1, yl1, zl1], [x0, yl1, zl1]]);
            tris.push([[x0, yr1, zr1], [x1, yr1, zr1], [x1, yr0, zr0]]);
            tris.push([[x0, yr1, zr1], [x1, yr0, zr0], [x0, yr0, zr0]]);
            // Top cap at x1
            tris.push([[x1, yl0, zl0], [x1, yr0, zr0], [x1, yr1, zr1]]);
            tris.push([[x1, yl0, zl0], [x1, yr1, zr1], [x1, yl1, zl1]]);
        }
        // Leading & trailing edge caps
        let (yl0, zl0) = pts_l[0];
        let (yr0, zr0) = pts_r[0];
        tris.push([[x0, yr0, zr0], [x1, yr0, zr0], [x1, yl0, zl0]]);
        tris.push([[x0, yr0, zr0], [x1, yl0, zl0], [x0, yl0, zl0]]);
        let (yl1, zl1) = pts_l[nr];
        let (yr1, zr1) = pts_r[nr];
        tris.push([[x0, yl1, zl1], [x1, yl1, zl1], [x1, yr1, zr1]]);
        tris.push([[x0, yl1, zl1], [x1, yr1, zr1], [x0, yr1, zr1]]);
    }

    Mesh::from_triangles(format!("centrifugal_impeller_{nb}blade"), &tris)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parametric_propeller_and_impeller_meshes_are_valid() {
        let prop = generate_propeller_mesh(PropellerGeoSpec::default()).expect("propeller");
        assert!(prop.indices.len() > 200);
        let max_r = prop
            .vertices
            .iter()
            .map(|v| v[1].hypot(v[2]))
            .fold(0.0_f32, f32::max);
        assert!((max_r - 0.25).abs() < 0.02, "prop tip radius {max_r}");

        let axial = generate_axial_impeller_mesh(AxialImpellerSpec::default()).expect("axial");
        assert!(axial.indices.len() > 200);
        assert!(axial.extent().y > 0.09);

        let cent =
            generate_centrifugal_impeller_mesh(9, 0.02, 0.06, 0.02, 0.002).expect("centrifugal");
        assert!(cent.indices.len() > 200);
        assert!((cent.extent().y - 0.12).abs() < 0.01);
    }
}
