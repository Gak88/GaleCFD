//! Procedural watertight aerodynamics test geometries:
//! Sphere, CircularCylinder, NACA 4-digit, NASA SC(2)-0714, Eppler E387, Slotted Flap,
//! hollow CoolingDuct, FpvWing, Cube, FlatPlate, and ERCOFTAC Ahmed Body (with/without 4 stilts).

use crate::{GeoError, Mesh};
use std::f32::consts::PI;

#[inline]
fn sanitize_positive(v: f32, default: f32, min_v: f32) -> f32 {
    if v.is_finite() && v > min_v {
        v
    } else {
        default
    }
}

/// Built-in geometry presets available in both desktop and WebGPU UI.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GeometryPreset {
    Naca0012,
    Naca2412,
    Naca4412,
    SlottedFlap,
    SupercriticalSc20714,
    EpplerE387,
    Sphere,
    Cylinder,
    CoolingDuct,
    PrinterDuct5015,
    ServerChassis2U,
    FpvWing,
    Ahmed25,
    Ahmed25Stilts,
    Ahmed35Stilts,
    Cube,
    FlatPlate90,
}

impl GeometryPreset {
    pub const ALL: &'static [Self] = &[
        Self::Naca0012,
        Self::Naca2412,
        Self::Naca4412,
        Self::SlottedFlap,
        Self::SupercriticalSc20714,
        Self::EpplerE387,
        Self::Sphere,
        Self::Cylinder,
        Self::CoolingDuct,
        Self::PrinterDuct5015,
        Self::ServerChassis2U,
        Self::FpvWing,
        Self::Ahmed25,
        Self::Ahmed25Stilts,
        Self::Ahmed35Stilts,
        Self::Cube,
        Self::FlatPlate90,
    ];

    #[must_use]
    pub fn build_mesh(&self) -> Mesh {
        match self {
            Self::Naca0012 => generate_naca_4digit("0012", 1.0, 2.5, 64, 12, true)
                .unwrap_or_else(|_| generate_sphere(0.5, 16, 32)),
            Self::Naca2412 => generate_naca_4digit("2412", 1.0, 2.5, 64, 12, true)
                .unwrap_or_else(|_| generate_sphere(0.5, 16, 32)),
            Self::Naca4412 => generate_naca_4digit("4412", 1.0, 2.5, 72, 12, true)
                .unwrap_or_else(|_| generate_sphere(0.5, 16, 32)),
            Self::SlottedFlap => generate_slotted_flap_wing(25.0, 0.045, 0.030, 2.5)
                .unwrap_or_else(|_| generate_sphere(0.5, 16, 32)),
            Self::SupercriticalSc20714 => generate_supercritical_sc2_0714(1.0, 2.5, 72, 12, true),
            Self::EpplerE387 => generate_eppler_e387(1.0, 2.5, 72, 12, true),
            Self::Sphere => generate_sphere(0.5, 28, 56),
            Self::Cylinder => generate_cylinder(0.5, 2.0, 64, true),
            Self::CoolingDuct => generate_cooling_duct(),
            Self::PrinterDuct5015 => generate_printer_duct_5015(),
            Self::ServerChassis2U => generate_server_chassis_2u(),
            Self::FpvWing => generate_fpv_wing(),
            Self::Ahmed25 => generate_ahmed_body(25.0),
            Self::Ahmed25Stilts => generate_ahmed_body_ercoftac(25.0),
            Self::Ahmed35Stilts => generate_ahmed_body_ercoftac(35.0),
            Self::Cube => generate_cube(1.0),
            Self::FlatPlate90 => generate_flat_plate(0.06, 1.0, 1.0),
        }
    }

    #[must_use]
    pub fn is_internal_preset(&self) -> bool {
        matches!(self, Self::PrinterDuct5015 | Self::ServerChassis2U)
    }

    #[must_use]
    pub fn is_wing_planform(&self) -> bool {
        matches!(
            self,
            Self::Naca0012
                | Self::Naca2412
                | Self::Naca4412
                | Self::SlottedFlap
                | Self::SupercriticalSc20714
                | Self::EpplerE387
                | Self::FpvWing
        )
    }

    #[must_use]
    pub fn label(&self) -> &'static str {
        match self {
            Self::Naca0012 => "NACA 0012 Wing",
            Self::Naca2412 => "NACA 2412 Cambered Wing",
            Self::Naca4412 => "NACA 4412 Cambered Wing",
            Self::SlottedFlap => "Slotted Flap (High-Lift)",
            Self::SupercriticalSc20714 => "NASA SC(2)-0714 Supercritical",
            Self::EpplerE387 => "Eppler E387 Low-Re Wing",
            Self::Sphere => "Sphere",
            Self::Cylinder => "Circular Cylinder",
            Self::CoolingDuct => "Cooling Duct (Hollow)",
            Self::PrinterDuct5015 => "5015 Part-Cooling Duct (Internal)",
            Self::ServerChassis2U => "2U Server Chassis (3× 8038 Internal)",
            Self::FpvWing => "FPV Swept Wing",
            Self::Ahmed25 => "Ahmed Body (25° Free)",
            Self::Ahmed25Stilts => "Ahmed Body (25° ERCOFTAC + Stilts)",
            Self::Ahmed35Stilts => "Ahmed Body (35° ERCOFTAC + Stilts)",
            Self::Cube => "Cube (Sharp Edges)",
            Self::FlatPlate90 => "Flat Plate 90°",
        }
    }
}

/// Generates a watertight UV sphere centered at origin with radius `r`.
#[must_use]
pub fn generate_sphere(radius: f32, lat_segs: u32, lon_segs: u32) -> Mesh {
    let radius = sanitize_positive(radius, 0.5, 1.0e-7);
    let lat_segs = lat_segs.max(8);
    let lon_segs = lon_segs.max(8);
    let mut ring_verts: Vec<Vec<[f32; 3]>> = Vec::with_capacity((lat_segs - 1) as usize);

    for i in 1..lat_segs {
        let phi = PI * (i as f32) / (lat_segs as f32);
        let y = radius * phi.cos();
        let rr = radius * phi.sin();
        let mut ring = Vec::with_capacity(lon_segs as usize);
        for j in 0..lon_segs {
            let theta = 2.0 * PI * (j as f32) / (lon_segs as f32);
            ring.push([rr * theta.cos(), y, rr * theta.sin()]);
        }
        ring_verts.push(ring);
    }

    let north = [0.0, radius, 0.0];
    let south = [0.0, -radius, 0.0];
    let mut tris = Vec::new();

    for j in 0..lon_segs as usize {
        let jn = (j + 1) % (lon_segs as usize);
        tris.push([north, ring_verts[0][jn], ring_verts[0][j]]);
        let last = ring_verts.len() - 1;
        tris.push([south, ring_verts[last][j], ring_verts[last][jn]]);
    }

    for r in 0..ring_verts.len().saturating_sub(1) {
        for j in 0..lon_segs as usize {
            let jn = (j + 1) % (lon_segs as usize);
            let a = ring_verts[r][j];
            let b = ring_verts[r][jn];
            let c = ring_verts[r + 1][jn];
            let d = ring_verts[r + 1][j];
            tris.push([a, b, c]);
            tris.push([a, c, d]);
        }
    }

    Mesh::from_triangles("Sphere", &tris).unwrap_or_else(|_| generate_box(1.0, 1.0, 1.0, "Sphere"))
}

/// Generates a circular cylinder aligned along the spanwise Z-axis (`x^2 + y^2 = r^2`).
#[must_use]
pub fn generate_cylinder(radius: f32, length_z: f32, radial_segs: u32, capped: bool) -> Mesh {
    let radius = sanitize_positive(radius, 0.5, 1.0e-7);
    let length_z = sanitize_positive(length_z, 1.0, 1.0e-7);
    let segs = radial_segs.max(12) as usize;
    let hz = 0.5 * length_z;
    let mut tris = Vec::with_capacity(segs * 4);

    for i in 0..segs {
        let a0 = 2.0 * PI * (i as f32) / (segs as f32);
        let a1 = 2.0 * PI * ((i + 1) as f32) / (segs as f32);
        let (x0, y0) = (radius * a0.cos(), radius * a0.sin());
        let (x1, y1) = (radius * a1.cos(), radius * a1.sin());

        let p00 = [x0, y0, -hz];
        let p10 = [x1, y1, -hz];
        let p01 = [x0, y0, hz];
        let p11 = [x1, y1, hz];

        tris.push([p00, p11, p10]);
        tris.push([p00, p01, p11]);

        if capped {
            tris.push([[0.0, 0.0, -hz], p00, p10]);
            tris.push([[0.0, 0.0, hz], p11, p01]);
        }
    }

    Mesh::from_triangles("Cylinder", &tris)
        .unwrap_or_else(|_| generate_box(1.0, 1.0, 1.0, "Cylinder"))
}

/// Parses 4-digit NACA string into `(m, p, t)` fractions.
fn parse_naca_digits(digits: &str) -> Result<(f32, f32, f32), GeoError> {
    let bytes = digits.trim().as_bytes();
    if bytes.len() != 4 || !bytes.iter().all(u8::is_ascii_digit) {
        return Err(GeoError::InvalidFormat(format!(
            "Expected 4-digit NACA code, got '{digits}'"
        )));
    }
    let m = (bytes[0] - b'0') as f32 / 100.0;
    let p = (bytes[1] - b'0') as f32 / 10.0;
    let t = ((bytes[2] - b'0') as f32 * 10.0 + (bytes[3] - b'0') as f32) / 100.0;
    Ok((m, p, t))
}

/// Evaluates NACA 4-digit upper and lower `(x, y)` coordinates centered at `x ∈ [-0.5, +0.5]`.
fn naca_4digit_upper_lower(
    m: f32,
    p: f32,
    t: f32,
    chord_segs: u32,
) -> (Vec<[f32; 2]>, Vec<[f32; 2]>) {
    let n = chord_segs.max(16) as usize;
    let mut upper = Vec::with_capacity(n + 1);
    let mut lower = Vec::with_capacity(n + 1);

    for i in 0..=n {
        let beta = PI * (i as f32) / (n as f32);
        let xc = 0.5 * (1.0 - beta.cos());
        let yt = 5.0
            * t
            * (0.2969 * xc.sqrt() - 0.1260 * xc - 0.3516 * xc * xc + 0.2843 * xc.powi(3)
                - 0.1036 * xc.powi(4));

        let (yc, dyc_dx) = if m > 0.0 && p > 0.0 {
            if xc < p {
                let yc = (m / (p * p)) * (2.0 * p * xc - xc * xc);
                let dy = (2.0 * m / (p * p)) * (p - xc);
                (yc, dy)
            } else {
                let yc = (m / ((1.0 - p) * (1.0 - p))) * ((1.0 - 2.0 * p) + 2.0 * p * xc - xc * xc);
                let dy = (2.0 * m / ((1.0 - p) * (1.0 - p))) * (p - xc);
                (yc, dy)
            }
        } else {
            (0.0, 0.0)
        };

        let theta = dyc_dx.atan();
        upper.push([xc - yt * theta.sin() - 0.5, yc + yt * theta.cos()]);
        lower.push([xc + yt * theta.sin() - 0.5, yc - yt * theta.cos()]);
    }
    (upper, lower)
}

/// Evaluates closed-TE NACA 4-digit upper & lower `(x, y)` coordinates centered at `x ∈ [-0.5, +0.5]`.
#[must_use]
pub fn naca_4digit_profile(m: f32, p: f32, t: f32, chord_segs: u32) -> Vec<[f32; 2]> {
    let m = if m.is_finite() {
        m.clamp(0.0, 0.2)
    } else {
        0.0
    };
    let p = if p.is_finite() {
        p.clamp(0.0, 0.9)
    } else {
        0.4
    };
    let t = if t.is_finite() {
        t.clamp(0.02, 0.4)
    } else {
        0.12
    };
    let (upper, lower) = naca_4digit_upper_lower(m, p, t, chord_segs);
    let n = upper.len() - 1;

    let mut loop_pts = Vec::with_capacity(2 * n);
    for i in (0..=n).rev() {
        loop_pts.push(upper[i]);
    }
    for pt in lower.iter().take(n).skip(1) {
        loop_pts.push(*pt);
    }
    loop_pts
}

/// Appends an extruded 2D `(upper, lower)` airfoil strip with watertight chordwise quad caps.
fn append_extruded_airfoil(
    tris: &mut Vec<[[f32; 3]; 3]>,
    upper: &[[f32; 2]],
    lower: &[[f32; 2]],
    span: f32,
    span_segs: u32,
    capped: bool,
) {
    let n = upper.len() - 1;
    let mut loop_pts = Vec::with_capacity(2 * n);
    for i in (0..=n).rev() {
        loop_pts.push(upper[i]);
    }
    for pt in lower.iter().take(n).skip(1) {
        loop_pts.push(*pt);
    }
    let m_pts = loop_pts.len();
    let s_segs = span_segs.max(1) as usize;
    let hz = 0.5 * span;

    for iz in 0..s_segs {
        let z0 = -hz + span * (iz as f32) / (s_segs as f32);
        let z1 = -hz + span * ((iz + 1) as f32) / (s_segs as f32);
        for ip in 0..m_pts {
            let ipn = (ip + 1) % m_pts;
            let [x0, y0] = loop_pts[ip];
            let [x1, y1] = loop_pts[ipn];
            let a = [x0, y0, z0];
            let b = [x1, y1, z0];
            let c = [x1, y1, z1];
            let d = [x0, y0, z1];
            tris.push([a, b, c]);
            tris.push([a, c, d]);
        }
    }

    if capped {
        for i in 0..n {
            let u0 = upper[i];
            let u1 = upper[i + 1];
            let l0 = lower[i];
            let l1 = lower[i + 1];
            if i == 0 {
                tris.push([[u0[0], u0[1], hz], [l1[0], l1[1], hz], [u1[0], u1[1], hz]]);
                tris.push([
                    [u0[0], u0[1], -hz],
                    [u1[0], u1[1], -hz],
                    [l1[0], l1[1], -hz],
                ]);
            } else if i + 1 == n {
                tris.push([[u0[0], u0[1], hz], [l0[0], l0[1], hz], [u1[0], u1[1], hz]]);
                tris.push([
                    [u0[0], u0[1], -hz],
                    [u1[0], u1[1], -hz],
                    [l0[0], l0[1], -hz],
                ]);
            } else {
                tris.push([[u0[0], u0[1], hz], [l0[0], l0[1], hz], [l1[0], l1[1], hz]]);
                tris.push([[u0[0], u0[1], hz], [l1[0], l1[1], hz], [u1[0], u1[1], hz]]);
                tris.push([
                    [u0[0], u0[1], -hz],
                    [l1[0], l1[1], -hz],
                    [l0[0], l0[1], -hz],
                ]);
                tris.push([
                    [u0[0], u0[1], -hz],
                    [u1[0], u1[1], -hz],
                    [l1[0], l1[1], -hz],
                ]);
            }
        }
    }
}

/// Generates a 3D extruded NACA 4-digit wing centered at origin (`x` chord, `y` lift, `z` span).
pub fn generate_naca_4digit(
    digits: &str,
    chord: f32,
    span: f32,
    chord_segs: u32,
    span_segs: u32,
    capped: bool,
) -> Result<Mesh, GeoError> {
    let chord = sanitize_positive(chord, 1.0, 1.0e-7);
    let span = sanitize_positive(span, 2.0, 1.0e-7);
    let (m, p, t) = parse_naca_digits(digits)?;
    let (u_raw, l_raw) = naca_4digit_upper_lower(m, p, t, chord_segs);
    let upper: Vec<[f32; 2]> = u_raw.iter().map(|&[x, y]| [x * chord, y * chord]).collect();
    let lower: Vec<[f32; 2]> = l_raw.iter().map(|&[x, y]| [x * chord, y * chord]).collect();

    let mut tris = Vec::new();
    append_extruded_airfoil(&mut tris, &upper, &lower, span, span_segs, capped);
    Mesh::from_triangles(format!("NACA {digits}"), &tris)
}

/// Generates a NASA SC(2)-0714 style supercritical wing (`t/c ≈ 0.14`, flat upper rooftop,
/// aft-loaded lower cove cusp, `Cl_design ≈ 0.70`) with watertight closed trailing edge.
#[must_use]
pub fn generate_supercritical_sc2_0714(
    chord: f32,
    span: f32,
    chord_segs: u32,
    span_segs: u32,
    capped: bool,
) -> Mesh {
    let chord = sanitize_positive(chord, 1.0, 1.0e-7);
    let span = sanitize_positive(span, 2.5, 1.0e-7);
    let n = chord_segs.max(32) as usize;
    let mut upper = Vec::with_capacity(n + 1);
    let mut lower = Vec::with_capacity(n + 1);

    for i in 0..=n {
        let beta = PI * (i as f32) / (n as f32);
        let xc = 0.5 * (1.0 - beta.cos());

        // Symmetric supercritical thickness distribution scaled to exact max t/c = 0.140 at x/c ~ 0.37
        let shape_t = 2.15 * xc.sqrt() * (1.0 - xc).powf(0.85) + 1.35 * xc * (1.0 - xc).powf(1.35);
        let yt = 0.5 * (0.14 / 1.150) * shape_t;

        // NASA SC(2)-0714 aft-loaded positive camber line (flat mid-chord rooftop + rear loading peak around x/c ~ 0.72)
        let yc = 0.016 * xc * (1.0 - xc) + 0.075 * xc.powf(2.4) * (1.0 - xc);
        let yu = yc + yt;
        // Characteristic supercritical lower-surface aft cove reflex in x ∈ [0.55, 0.96]
        let aft_cove = ((xc - 0.78) / 0.18).powi(2);
        let cove_bump = if xc > 0.55 {
            0.014 * (1.0 - aft_cove).max(0.0) * (1.0 - xc) * 3.0
        } else {
            0.0
        };
        let yl = (yc - yt + cove_bump).min(yu - 0.004);

        let x_pos = (xc - 0.5) * chord;
        if i == 0 || i == n {
            let y_end = if i == 0 { 0.0 } else { 0.5 * (yu + yl) * chord };
            upper.push([x_pos, y_end]);
            lower.push([x_pos, y_end]);
        } else {
            upper.push([x_pos, yu * chord]);
            lower.push([x_pos, yl * chord]);
        }
    }

    let mut tris = Vec::new();
    append_extruded_airfoil(&mut tris, &upper, &lower, span, span_segs, capped);
    Mesh::from_triangles("NASA SC(2)-0714", &tris)
        .unwrap_or_else(|_| generate_box(chord, 0.14 * chord, span, "NASA SC(2)-0714"))
}

/// Generates a low-Re thin laminar Eppler E387 wing (`t/c ≈ 9.07%`, camber `≈ 3.8%`, flat aft belly).
#[must_use]
pub fn generate_eppler_e387(
    chord: f32,
    span: f32,
    chord_segs: u32,
    span_segs: u32,
    capped: bool,
) -> Mesh {
    let chord = sanitize_positive(chord, 1.0, 1.0e-7);
    let span = sanitize_positive(span, 2.5, 1.0e-7);
    let (u_raw, l_raw) = naca_4digit_upper_lower(0.038, 0.40, 0.0907, chord_segs.max(32));
    let n = u_raw.len() - 1;
    let mut upper = Vec::with_capacity(n + 1);
    let mut lower = Vec::with_capacity(n + 1);

    for i in 0..=n {
        let [ux, uy] = u_raw[i];
        let [lx, ly] = l_raw[i];
        let xc = ux + 0.5;
        // Eppler E387 has a remarkably flat lower aft contour past x/c = 0.30
        let ly_flat = if xc > 0.30 && i < n {
            ly * (1.0 - 0.70 * ((xc - 0.30) / 0.70))
        } else {
            ly
        };
        upper.push([ux * chord, uy * chord]);
        lower.push([lx * chord, ly_flat * chord]);
    }

    let mut tris = Vec::new();
    append_extruded_airfoil(&mut tris, &upper, &lower, span, span_segs, capped);
    Mesh::from_triangles("Eppler E387", &tris)
        .unwrap_or_else(|_| generate_box(chord, 0.091 * chord, span, "Eppler E387"))
}

/// Generates a 2-element high-lift wing (`NACA 4412` main element + slotted `NACA 2412` flap).
pub fn generate_slotted_flap_wing(
    flap_deflection_deg: f32,
    gap_frac: f32,
    overlap_frac: f32,
    span: f32,
) -> Result<Mesh, GeoError> {
    let span = sanitize_positive(span, 2.5, 1.0e-7);
    let defl = if flap_deflection_deg.is_finite() {
        flap_deflection_deg.clamp(-45.0, 65.0)
    } else {
        25.0
    };
    let gap = if gap_frac.is_finite() {
        gap_frac.clamp(0.005, 0.25)
    } else {
        0.045
    };
    let overlap = if overlap_frac.is_finite() {
        overlap_frac.clamp(-0.2, 0.2)
    } else {
        0.030
    };

    let chord_main = 0.75_f32;
    let chord_flap = 0.30_f32;
    let (u_m, l_m) = naca_4digit_upper_lower(0.04, 0.4, 0.12, 64);
    let (u_f, l_f) = naca_4digit_upper_lower(0.02, 0.4, 0.12, 48);

    let main_upper: Vec<[f32; 2]> = u_m
        .iter()
        .map(|&[x, y]| [x * chord_main - 0.125, y * chord_main])
        .collect();
    let main_lower: Vec<[f32; 2]> = l_m
        .iter()
        .map(|&[x, y]| [x * chord_main - 0.125, y * chord_main])
        .collect();

    let main_te_x = 0.5 * chord_main - 0.125;
    let hinge_x = main_te_x - overlap;
    let hinge_y = -gap;
    let theta = -defl.to_radians();
    let (sin_t, cos_t) = theta.sin_cos();
    let xform_flap = |pt: [f32; 2]| -> [f32; 2] {
        let lx = (pt[0] + 0.5) * chord_flap;
        let ly = pt[1] * chord_flap;
        [
            hinge_x + lx * cos_t - ly * sin_t,
            hinge_y + lx * sin_t + ly * cos_t,
        ]
    };
    let flap_upper: Vec<[f32; 2]> = u_f.iter().copied().map(xform_flap).collect();
    let flap_lower: Vec<[f32; 2]> = l_f.iter().copied().map(xform_flap).collect();

    let mut tris = Vec::new();
    append_extruded_airfoil(&mut tris, &main_upper, &main_lower, span, 8, true);
    append_extruded_airfoil(&mut tris, &flap_upper, &flap_lower, span, 8, true);
    Mesh::from_triangles("Slotted Flap Wing", &tris)
}

/// Generates a swept, tapered FPV flying wing centered at the origin.
#[must_use]
pub fn generate_fpv_wing() -> Mesh {
    let profile = naca_4digit_profile(0.02, 0.35, 0.11, 40);
    let m_pts = profile.len();
    let span = 2.6_f32;
    let half_span = 0.5 * span;
    let z_stations = 16usize;

    let station = |z: f32| -> (f32, f32, f32) {
        let s = (z.abs() / half_span).clamp(0.0, 1.0);
        let chord = 0.88 * (1.0 - 0.52 * s);
        let sweep_x = 0.42 * s;
        let dihedral_y = 0.08 * s;
        (chord, sweep_x, dihedral_y)
    };

    let mut tris = Vec::new();
    for iz in 0..z_stations {
        let z0 = -half_span + span * (iz as f32) / (z_stations as f32);
        let z1 = -half_span + span * ((iz + 1) as f32) / (z_stations as f32);
        let (c0, sx0, dy0) = station(z0);
        let (c1, sx1, dy1) = station(z1);
        for ip in 0..m_pts {
            let ipn = (ip + 1) % m_pts;
            let a = [profile[ip][0] * c0 + sx0, profile[ip][1] * c0 + dy0, z0];
            let b = [profile[ipn][0] * c0 + sx0, profile[ipn][1] * c0 + dy0, z0];
            let c = [profile[ipn][0] * c1 + sx1, profile[ipn][1] * c1 + dy1, z1];
            let d = [profile[ip][0] * c1 + sx1, profile[ip][1] * c1 + dy1, z1];
            tris.push([a, b, c]);
            tris.push([a, c, d]);
        }
    }

    for &(z_tip, flip) in &[(-half_span, false), (half_span, true)] {
        let (ct, sxt, dyt) = station(z_tip);
        let cx = sxt;
        let cy = dyt + 0.01 * ct;
        for ip in 0..m_pts {
            let ipn = (ip + 1) % m_pts;
            let p0 = [profile[ip][0] * ct + sxt, profile[ip][1] * ct + dyt, z_tip];
            let p1 = [
                profile[ipn][0] * ct + sxt,
                profile[ipn][1] * ct + dyt,
                z_tip,
            ];
            if flip {
                tris.push([[cx, cy, z_tip], p0, p1]);
            } else {
                tris.push([[cx, cy, z_tip], p1, p0]);
            }
        }
    }

    Mesh::from_triangles("FPV Wing", &tris)
        .unwrap_or_else(|_| generate_box(0.88, 0.1, span, "FPV Wing"))
}

/// Generates a watertight hollow 3D-printer cooling duct / convergent nozzle aligned along +X.
#[must_use]
pub fn generate_cooling_duct() -> Mesh {
    let x_segs = 32usize;
    let theta_segs = 48usize;
    let length = 1.6_f32;

    let section = |t: f32| -> (f32, f32, f32, f32) {
        let x = (t - 0.5) * length;
        let cy = -0.14 * (0.5 * (1.0 - (PI * t).cos()));
        let r_out = 0.46 - 0.20 * (0.5 * (1.0 - (PI * t).cos()));
        let wall = 0.095;
        let r_in = r_out - wall;
        (x, cy, r_in, r_out)
    };

    let mut tris = Vec::new();
    for ix in 0..x_segs {
        let t0 = (ix as f32) / (x_segs as f32);
        let t1 = ((ix + 1) as f32) / (x_segs as f32);
        let (x0, cy0, ri0, ro0) = section(t0);
        let (x1, cy1, ri1, ro1) = section(t1);

        for it in 0..theta_segs {
            let a0 = 2.0 * PI * (it as f32) / (theta_segs as f32);
            let a1 = 2.0 * PI * ((it + 1) as f32) / (theta_segs as f32);
            let (c0, s0) = (a0.cos(), a0.sin());
            let (c1, s1) = (a1.cos(), a1.sin());

            let o00 = [x0, cy0 + ro0 * c0, ro0 * s0];
            let o10 = [x0, cy0 + ro0 * c1, ro0 * s1];
            let o01 = [x1, cy1 + ro1 * c0, ro1 * s0];
            let o11 = [x1, cy1 + ro1 * c1, ro1 * s1];
            tris.push([o00, o01, o11]);
            tris.push([o00, o11, o10]);

            let i00 = [x0, cy0 + ri0 * c0, ri0 * s0];
            let i10 = [x0, cy0 + ri0 * c1, ri0 * s1];
            let i01 = [x1, cy1 + ri1 * c0, ri1 * s0];
            let i11 = [x1, cy1 + ri1 * c1, ri1 * s1];
            tris.push([i00, i11, i01]);
            tris.push([i00, i10, i11]);
        }
    }

    let (xi, cyi, rii, roi) = section(0.0);
    let (xo, cyo, rio, roo) = section(1.0);
    for it in 0..theta_segs {
        let a0 = 2.0 * PI * (it as f32) / (theta_segs as f32);
        let a1 = 2.0 * PI * ((it + 1) as f32) / (theta_segs as f32);
        let (c0, s0) = (a0.cos(), a0.sin());
        let (c1, s1) = (a1.cos(), a1.sin());

        let ii0 = [xi, cyi + rii * c0, rii * s0];
        let ii1 = [xi, cyi + rii * c1, rii * s1];
        let io0 = [xi, cyi + roi * c0, roi * s0];
        let io1 = [xi, cyi + roi * c1, roi * s1];
        tris.push([ii0, io1, io0]);
        tris.push([ii0, ii1, io1]);

        let oi0 = [xo, cyo + rio * c0, rio * s0];
        let oi1 = [xo, cyo + rio * c1, rio * s1];
        let oo0 = [xo, cyo + roo * c0, roo * s0];
        let oo1 = [xo, cyo + roo * c1, roo * s1];
        tris.push([oi0, oo0, oo1]);
        tris.push([oi0, oo1, oi1]);
    }

    Mesh::from_triangles("Cooling Duct", &tris)
        .unwrap_or_else(|_| generate_box(length, 0.9, 0.9, "Cooling Duct"))
}

/// Shared watertight axis-aligned box helper centered at origin.
fn generate_box(sx: f32, sy: f32, sz: f32, name: &str) -> Mesh {
    let hx = 0.5 * sanitize_positive(sx, 1.0, 1.0e-7);
    let hy = 0.5 * sanitize_positive(sy, 1.0, 1.0e-7);
    let hz = 0.5 * sanitize_positive(sz, 1.0, 1.0e-7);

    let p000 = [-hx, -hy, -hz];
    let p100 = [hx, -hy, -hz];
    let p010 = [-hx, hy, -hz];
    let p110 = [hx, hy, -hz];
    let p001 = [-hx, -hy, hz];
    let p101 = [hx, -hy, hz];
    let p011 = [-hx, hy, hz];
    let p111 = [hx, hy, hz];

    let tris = [
        [p000, p001, p011],
        [p000, p011, p010],
        [p100, p110, p111],
        [p100, p111, p101],
        [p000, p100, p101],
        [p000, p101, p001],
        [p010, p011, p111],
        [p010, p111, p110],
        [p000, p010, p110],
        [p000, p110, p100],
        [p001, p101, p111],
        [p001, p111, p011],
    ];
    Mesh::from_triangles(name, &tris).unwrap_or_else(|_| Mesh {
        name: name.into(),
        vertices: vec![[-0.5, -0.5, -0.5], [0.5, -0.5, -0.5], [0.0, 0.5, 0.0]],
        normals: vec![[0.0, 0.0, 1.0]; 3],
        indices: vec![[0, 1, 2]],
        bounds_min: [-0.5, -0.5, -0.5],
        bounds_max: [0.5, 0.5, 0.0],
    })
}

/// Generates a sharp-edged 3D cube centered at the origin.
#[must_use]
pub fn generate_cube(side: f32) -> Mesh {
    let s = sanitize_positive(side, 1.0, 1.0e-7);
    generate_box(s, s, s, "Cube")
}

/// Generates a sharp-edged rectangular flat plate centered at the origin (`+X` normal thickness).
#[must_use]
pub fn generate_flat_plate(thickness: f32, height: f32, width: f32) -> Mesh {
    generate_box(thickness, height, width, "Flat Plate")
}

/// Generates a watertight straight circular pipe aligned along `+X` for Poiseuille validation.
#[must_use]
pub fn generate_circular_pipe(
    inner_radius: f32,
    outer_radius: f32,
    length_x: f32,
    radial_segs: u32,
) -> Mesh {
    let ri = sanitize_positive(inner_radius, 0.5, 1.0e-4);
    let ro = sanitize_positive(outer_radius, ri + 0.1, ri + 1.0e-3);
    let hx = 0.5 * sanitize_positive(length_x, 2.0, 1.0e-4);
    let segs = radial_segs.max(16) as usize;
    let mut tris = Vec::with_capacity(segs * 8);

    for it in 0..segs {
        let a0 = 2.0 * PI * (it as f32) / (segs as f32);
        let a1 = 2.0 * PI * ((it + 1) as f32) / (segs as f32);
        let (c0, s0) = (a0.cos(), a0.sin());
        let (c1, s1) = (a1.cos(), a1.sin());

        let o00 = [-hx, ro * c0, ro * s0];
        let o10 = [-hx, ro * c1, ro * s1];
        let o01 = [hx, ro * c0, ro * s0];
        let o11 = [hx, ro * c1, ro * s1];
        tris.push([o00, o01, o11]);
        tris.push([o00, o11, o10]);

        let i00 = [-hx, ri * c0, ri * s0];
        let i10 = [-hx, ri * c1, ri * s1];
        let i01 = [hx, ri * c0, ri * s0];
        let i11 = [hx, ri * c1, ri * s1];
        tris.push([i00, i11, i01]);
        tris.push([i00, i10, i11]);

        tris.push([i00, o10, o00]);
        tris.push([i00, i10, o10]);

        tris.push([i01, o01, o11]);
        tris.push([i01, o11, i11]);
    }

    Mesh::from_triangles("Circular Pipe", &tris)
        .unwrap_or_else(|_| generate_box(2.0 * hx, 2.0 * ro, 2.0 * ro, "Circular Pipe"))
}

fn rounded_rect_yz(
    y_bot: f32,
    y_top: f32,
    hz: f32,
    corner_r: f32,
    corner_segs: usize,
) -> Vec<[f32; 2]> {
    let segs = corner_segs.max(1);
    let half_h = 0.5 * (y_top - y_bot);
    let rc = corner_r.clamp(1.0e-4, 0.45 * half_h.min(hz));
    let mut pts = Vec::with_capacity(4 * (segs + 1));

    let corners = [
        (y_top - rc, hz - rc, 0.0_f32),
        (y_bot + rc, hz - rc, 0.5 * PI),
        (y_bot + rc, -hz + rc, PI),
        (y_top - rc, -hz + rc, 1.5 * PI),
    ];

    for (yc, zc, a0) in corners {
        for s in 0..=segs {
            let a = a0 + (0.5 * PI) * (s as f32) / (segs as f32);
            pts.push([yc + rc * a.cos(), zc + rc * a.sin()]);
        }
    }
    pts
}

fn append_ahmed_body_tris(tris: &mut Vec<[[f32; 3]; 3]>, slant_deg: f32) {
    let l = 1.044_f32;
    let w = 0.389_f32;
    let h = 0.288_f32;
    let r_front = 0.100_f32;
    let l_slant = 0.222_f32;
    let s_clamped = if slant_deg.is_finite() {
        slant_deg.clamp(5.0, 55.0)
    } else {
        25.0
    };
    let slant_rad = s_clamped.to_radians();
    let dx_slant = l_slant * slant_rad.cos();
    let dy_slant = (l_slant * slant_rad.sin()).min(h - 0.04);

    let x0 = -0.5 * l;
    let x1 = 0.5 * l;
    let hy_full = 0.5 * h;
    let hz_full = 0.5 * w;
    let hy_flat = hy_full - r_front;
    let hz_flat = hz_full - r_front;
    let corner_segs = 4usize;
    let mut stations: Vec<(f32, Vec<[f32; 2]>)> = Vec::with_capacity(16);

    let nose_steps = 10usize;
    for i in 0..=nose_steps {
        let theta = (0.5 * PI) * (i as f32) / (nose_steps as f32);
        let dx = r_front * theta.cos();
        let x = x0 + r_front - dx;
        let r_off = r_front * theta.sin();
        let hy = hy_flat + r_off;
        let hz = hz_flat + r_off;
        let rc = (0.35 * r_off * (1.0 - theta / (0.5 * PI))).max(5.0e-4);
        stations.push((x, rounded_rect_yz(-hy, hy, hz, rc, corner_segs)));
    }

    let x_slant_start = x1 - dx_slant;
    stations.push((
        x_slant_start,
        rounded_rect_yz(-hy_full, hy_full, hz_full, 5.0e-4, corner_segs),
    ));
    let slant_steps = 4usize;
    for k in 1..=slant_steps {
        let t = (k as f32) / (slant_steps as f32);
        let x = x_slant_start + t * dx_slant;
        let y_top = hy_full - t * dy_slant;
        stations.push((
            x,
            rounded_rect_yz(-hy_full, y_top, hz_full, 5.0e-4, corner_segs),
        ));
    }

    let m = stations[0].1.len();
    for s in 0..(stations.len() - 1) {
        let (xs0, ref ring0) = stations[s];
        let (xs1, ref ring1) = stations[s + 1];
        for i in 0..m {
            let j = (i + 1) % m;
            let a = [xs0, ring0[i][0], ring0[i][1]];
            let b = [xs0, ring0[j][0], ring0[j][1]];
            let c = [xs1, ring1[j][0], ring1[j][1]];
            let d = [xs1, ring1[i][0], ring1[i][1]];
            tris.push([a, b, c]);
            tris.push([a, c, d]);
        }
    }

    let (x_front, ref ring_front) = stations[0];
    let c_front = [x_front, 0.0_f32, 0.0_f32];
    for i in 0..m {
        let j = (i + 1) % m;
        let p0 = [x_front, ring_front[i][0], ring_front[i][1]];
        let p1 = [x_front, ring_front[j][0], ring_front[j][1]];
        tris.push([c_front, p1, p0]);
    }

    let (x_rear, ref ring_rear) = stations[stations.len() - 1];
    let c_rear = [x_rear, -0.5 * dy_slant, 0.0_f32];
    for i in 0..m {
        let j = (i + 1) % m;
        let p0 = [x_rear, ring_rear[i][0], ring_rear[i][1]];
        let p1 = [x_rear, ring_rear[j][0], ring_rear[j][1]];
        tris.push([c_rear, p0, p1]);
    }
}

/// Appends a watertight vertical (+Y axis) circular cylinder stilt with outward normals.
fn append_vertical_stilt(
    tris: &mut Vec<[[f32; 3]; 3]>,
    cx: f32,
    cz: f32,
    y_bot: f32,
    y_top: f32,
    radius: f32,
    segs: usize,
) {
    let c_bot = [cx, y_bot, cz];
    let c_top = [cx, y_top, cz];
    for i in 0..segs {
        let a0 = 2.0 * PI * (i as f32) / (segs as f32);
        let a1 = 2.0 * PI * ((i + 1) as f32) / (segs as f32);
        let x0 = cx + radius * a0.cos();
        let z0 = cz + radius * a0.sin();
        let x1 = cx + radius * a1.cos();
        let z1 = cz + radius * a1.sin();

        let p0_b = [x0, y_bot, z0];
        let p1_b = [x1, y_bot, z1];
        let p0_t = [x0, y_top, z0];
        let p1_t = [x1, y_top, z1];

        tris.push([p0_b, p0_t, p1_t]);
        tris.push([p0_b, p1_t, p1_b]);
        tris.push([c_bot, p0_b, p1_b]);
        tris.push([c_top, p1_t, p0_t]);
    }
}

/// Generates a watertight 3D ERCOFTAC-proportion Ahmed automotive reference body
/// (`L=1.044, W=0.389, H=0.288`, `R=0.100` 4-edge rounded nose, `L_slant=0.222` rear slant),
/// without stilts for free-stream tests.
#[must_use]
pub fn generate_ahmed_body(slant_deg: f32) -> Mesh {
    let mut tris = Vec::with_capacity(700);
    append_ahmed_body_tris(&mut tris, slant_deg);
    Mesh::from_triangles(format!("Ahmed Body {slant_deg:.0}°"), &tris)
        .unwrap_or_else(|_| generate_box(1.044, 0.288, 0.389, "Ahmed Body"))
}

/// Generates the complete ERCOFTAC Ahmed reference body with 4 cylindrical mounting stilts
/// (`d=0.030, h=0.050` below the underbody `y = -0.144`, seated at `y = -0.194`) for road/ground-plane tests.
#[must_use]
pub fn generate_ahmed_body_ercoftac(slant_deg: f32) -> Mesh {
    let mut tris = Vec::with_capacity(960);
    append_ahmed_body_tris(&mut tris, slant_deg);

    // 4 cylindrical ERCOFTAC mounting stilts (`d = 30 mm`, `h = 50 mm`).
    // Tiny 0.1 mm clearance avoids boolean overlap in X-ray parity while bonding seamlessly in SDF.
    let y_bot = -0.144 - 0.050;
    let y_top = -0.144 - 1.0e-4;
    let r_stilt = 0.015_f32;
    let x_front = -0.522 + 0.200;
    let x_rear = -0.522 + 0.700;
    let z_track = 0.5 * 0.389 - 0.045;
    for &sx in &[x_front, x_rear] {
        for &sz in &[-z_track, z_track] {
            append_vertical_stilt(&mut tris, sx, sz, y_bot, y_top, r_stilt, 16);
        }
    }

    Mesh::from_triangles(format!("Ahmed Body {slant_deg:.0}° ERCOFTAC"), &tris)
        .unwrap_or_else(|_| generate_ahmed_body(slant_deg))
}

fn append_box_bounds(
    tris: &mut Vec<[[f32; 3]; 3]>,
    x0: f32,
    x1: f32,
    y0: f32,
    y1: f32,
    z0: f32,
    z1: f32,
) {
    let p000 = [x0, y0, z0];
    let p100 = [x1, y0, z0];
    let p010 = [x0, y1, z0];
    let p110 = [x1, y1, z0];
    let p001 = [x0, y0, z1];
    let p101 = [x1, y0, z1];
    let p011 = [x0, y1, z1];
    let p111 = [x1, y1, z1];
    tris.extend_from_slice(&[
        [p000, p001, p011],
        [p000, p011, p010],
        [p100, p110, p111],
        [p100, p111, p101],
        [p000, p100, p101],
        [p000, p101, p001],
        [p010, p011, p111],
        [p010, p111, p110],
        [p000, p010, p110],
        [p000, p110, p100],
        [p001, p101, p111],
        [p001, p111, p011],
    ]);
}

/// Generates a watertight 3D printer 5015 radial-blower part-cooling duct with inlet mounting
/// flange (`20×15 mm` bore), S-bend converging nozzle aiming at a hotend tip, and print bed (`m`).
#[must_use]
pub fn generate_printer_duct_5015() -> Mesh {
    let mut tris = Vec::with_capacity(4200);
    let n_s = 36_usize;
    let wall = 0.0032_f32;
    let c_segs = 5_usize;

    let sample_curve = |t: f32| -> (f32, f32, f32, f32, f32, f32, f32, f32) {
        let s = 0.5 * (1.0 - (PI * t).cos());
        let xc = -0.042 + 0.056 * t;
        let yc = 0.017 - 0.028 * s;
        // Local centerline slope dy/dx for tilted cross sections pointing toward hotend nozzle
        let dxc_dt = 0.056;
        let dyc_dt = -0.028 * 0.5 * PI * (PI * t).sin();
        let len = (dxc_dt * dxc_dt + dyc_dt * dyc_dt).sqrt().max(1.0e-5);
        let tx = dxc_dt / len;
        let ty = dyc_dt / len;
        let hy_in = 0.0075 - 0.0046 * t;
        let hz_in = 0.0100 - 0.0018 * t;
        let flange = if t <= 0.12 {
            0.0024 * (1.0 - t / 0.12)
        } else {
            0.0
        };
        (xc, yc, tx, ty, hy_in, hz_in, wall + flange, wall * 0.85)
    };

    let build_rings = |t: f32| -> (Vec<[f32; 3]>, Vec<[f32; 3]>) {
        let (xc, yc, tx, ty, hy_in, hz_in, w_out, w_base) = sample_curve(t);
        let ny_x = -ty;
        let ny_y = tx;
        let r_c_in = (0.25 * hy_in.min(hz_in)).max(0.0008);
        let r_c_out = r_c_in + w_base;
        let loop_in = rounded_rect_yz(-hy_in, hy_in, hz_in, r_c_in, c_segs);
        let loop_out = rounded_rect_yz(
            -(hy_in + w_out),
            hy_in + w_out,
            hz_in + w_out,
            r_c_out,
            c_segs,
        );
        let to_world = |pt: [f32; 2]| -> [f32; 3] { [xc + ny_x * pt[0], yc + ny_y * pt[0], pt[1]] };
        (
            loop_in.into_iter().map(to_world).collect(),
            loop_out.into_iter().map(to_world).collect(),
        )
    };

    let mut in_rings = Vec::with_capacity(n_s + 1);
    let mut out_rings = Vec::with_capacity(n_s + 1);
    for i in 0..=n_s {
        let t = (i as f32) / (n_s as f32);
        let (ri, ro) = build_rings(t);
        in_rings.push(ri);
        out_rings.push(ro);
    }
    let m = in_rings[0].len();

    for i in 0..n_s {
        for j in 0..m {
            let jn = (j + 1) % m;
            // Outer shell (outward normal)
            let o00 = out_rings[i][j];
            let o10 = out_rings[i][jn];
            let o01 = out_rings[i + 1][j];
            let o11 = out_rings[i + 1][jn];
            tris.push([o00, o01, o11]);
            tris.push([o00, o11, o10]);

            // Inner air bore (inward normal facing the fluid lumen)
            let i00 = in_rings[i][j];
            let i10 = in_rings[i][jn];
            let i01 = in_rings[i + 1][j];
            let i11 = in_rings[i + 1][jn];
            tris.push([i00, i11, i01]);
            tris.push([i00, i10, i11]);
        }
    }

    // Watertight inlet & nozzle-exit annular wall endcaps
    for j in 0..m {
        let jn = (j + 1) % m;
        // Inlet face (-tx normal)
        tris.push([out_rings[0][j], out_rings[0][jn], in_rings[0][jn]]);
        tris.push([out_rings[0][j], in_rings[0][jn], in_rings[0][j]]);
        // Exit face (+tx normal)
        let last = n_s;
        tris.push([in_rings[last][j], in_rings[last][jn], out_rings[last][jn]]);
        tris.push([in_rings[last][j], out_rings[last][jn], out_rings[last][j]]);
    }

    // Separate watertight hotend heater block & tapered brass nozzle tip in the print zone
    append_box_bounds(&mut tris, 0.021, 0.037, -0.0085, 0.0035, -0.008, 0.008);
    let y_noz_top = -0.00855_f32;
    let y_noz_bot = -0.0205_f32;
    let cx_n = 0.029_f32;
    let cz_n = 0.0_f32;
    let r_top = 0.0042_f32;
    let r_bot = 0.0018_f32;
    let segs_n = 20_usize;
    let c_nt = [cx_n, y_noz_top, cz_n];
    let c_nb = [cx_n, y_noz_bot, cz_n];
    for i in 0..segs_n {
        let a0 = 2.0 * PI * (i as f32) / (segs_n as f32);
        let a1 = 2.0 * PI * ((i + 1) as f32) / (segs_n as f32);
        let t0 = [cx_n + r_top * a0.cos(), y_noz_top, cz_n + r_top * a0.sin()];
        let t1 = [cx_n + r_top * a1.cos(), y_noz_top, cz_n + r_top * a1.sin()];
        let b0 = [cx_n + r_bot * a0.cos(), y_noz_bot, cz_n + r_bot * a0.sin()];
        let b1 = [cx_n + r_bot * a1.cos(), y_noz_bot, cz_n + r_bot * a1.sin()];
        tris.push([b0, t0, t1]);
        tris.push([b0, t1, b1]);
        tris.push([c_nb, b0, b1]);
        tris.push([c_nt, t1, t0]);
    }

    // Watertight build plate slab underneath nozzle
    append_box_bounds(&mut tris, -0.042, 0.046, -0.0285, -0.0235, -0.022, 0.022);

    Mesh::from_triangles("5015 Printer Duct", &tris).unwrap_or_else(|_| generate_cooling_duct())
}

/// Generates a watertight 2U rack server chassis (`560×96×280 mm`) with front HDD drive cage,
/// mid-chassis 3×8038 fan baffle wall, dual finned CPU heatsinks, and rear PSU/guide baffles.
#[must_use]
pub fn generate_server_chassis_2u() -> Mesh {
    let mut tris = Vec::with_capacity(512);

    // Outer 2U enclosure walls (`5.5 mm` >= 2 cells at 256×128×128; small 0.05 mm gap avoids parity bugs)
    append_box_bounds(&mut tris, -0.28, 0.28, -0.0480, -0.0425, -0.1400, 0.1400); // floor
    append_box_bounds(&mut tris, -0.28, 0.28, 0.0425, 0.0480, -0.1400, 0.1400); // top lid
    append_box_bounds(&mut tris, -0.28, 0.28, -0.04245, 0.04245, -0.1400, -0.1345); // -Z wall
    append_box_bounds(&mut tris, -0.28, 0.28, -0.04245, 0.04245, 0.1345, 0.1400); // +Z wall

    // Front 3.5" HDD drive bay sleds (`x in [-0.255, -0.165]`) with open air slots between bays
    for &(z0, z1) in &[(-0.112, -0.072), (-0.024, 0.024), (0.072, 0.112)] {
        append_box_bounds(&mut tris, -0.255, -0.165, -0.032, 0.032, z0, z1);
    }

    // Mid-chassis fan baffle pillars (`x in [-0.115, -0.103]`) framing 3 open 8038 fan bays
    for &(z0, z1) in &[
        (-0.1344, -0.125),
        (-0.047, -0.039),
        (0.039, 0.047),
        (0.125, 0.1344),
    ] {
        append_box_bounds(&mut tris, -0.115, -0.103, -0.0424, 0.0424, z0, z1);
    }
    // Top & bottom fan baffle header rails above/below the 3 bays
    for &zc in &[-0.086_f32, 0.0_f32, 0.086_f32] {
        append_box_bounds(
            &mut tris,
            -0.115,
            -0.103,
            0.0365,
            0.0424,
            zc - 0.0389,
            zc + 0.0389,
        );
        append_box_bounds(
            &mut tris,
            -0.115,
            -0.103,
            -0.0424,
            -0.0365,
            zc - 0.0389,
            zc + 0.0389,
        );
    }

    // Dual finned CPU heatsinks (`x in [0.005, 0.160]`) with 5.6 mm fins and 13 mm clear channels
    for &z_base_center in &[-0.064_f32, 0.064_f32] {
        append_box_bounds(
            &mut tris,
            0.005,
            0.160,
            -0.0424,
            -0.0310,
            z_base_center - 0.044,
            z_base_center + 0.044,
        );
        for fi in 0..5 {
            let zc = z_base_center - 0.038 + (fi as f32) * 0.019;
            append_box_bounds(
                &mut tris,
                0.005,
                0.160,
                -0.03095,
                0.024,
                zc - 0.0028,
                zc + 0.0028,
            );
        }
    }

    // Rear PSU & airflow divider baffles (`x in [0.195, 0.268]`)
    append_box_bounds(&mut tris, 0.195, 0.268, -0.0424, 0.022, -0.1344, -0.092);
    append_box_bounds(&mut tris, 0.195, 0.268, -0.0424, 0.022, -0.004, 0.004);

    Mesh::from_triangles("2U Server Chassis", &tris)
        .unwrap_or_else(|_| generate_box(0.56, 0.096, 0.28, "2U Server Chassis"))
}
