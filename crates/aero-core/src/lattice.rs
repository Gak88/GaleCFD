//! Exact D2Q9 and D3Q19 lattice definitions, equilibrium distributions, and physical unit mappings.

/// Speed of sound squared in standard D2Q9 / D3Q19 lattices ($c_s^2 = 1/3$).
pub const CS2: f64 = 1.0 / 3.0;
pub const INV_CS2: f64 = 3.0;
pub const AIR_DENSITY_KG_M3: f64 = 1.225;
pub const AIR_KINEMATIC_VISCOSITY_M2_S: f64 = 1.5e-5;

/// D2Q9 discrete velocity vectors `[ex, ey]`.
pub const D2Q9_E: [[i32; 2]; 9] = [
    [0, 0],   // 0: rest
    [1, 0],   // 1: +X
    [-1, 0],  // 2: -X
    [0, 1],   // 3: +Y
    [0, -1],  // 4: -Y
    [1, 1],   // 5: +X+Y
    [-1, 1],  // 6: -X+Y
    [1, -1],  // 7: +X-Y
    [-1, -1], // 8: -X-Y
];

/// Opposite velocity index for each D2Q9 direction.
pub const D2Q9_OPP: [usize; 9] = [0, 2, 1, 4, 3, 8, 7, 6, 5];

/// D2Q9 lattice weights.
pub const D2Q9_W: [f64; 9] = [
    4.0 / 9.0,
    1.0 / 9.0,
    1.0 / 9.0,
    1.0 / 9.0,
    1.0 / 9.0,
    1.0 / 36.0,
    1.0 / 36.0,
    1.0 / 36.0,
    1.0 / 36.0,
];

/// Exact D3Q19 discrete velocity vectors `e[0..18]`.
pub const D3Q19_E: [[i32; 3]; 19] = [
    [0, 0, 0],   // 0: Rest
    [1, 0, 0],   // 1: Face +X
    [-1, 0, 0],  // 2: Face -X
    [0, 1, 0],   // 3: Face +Y
    [0, -1, 0],  // 4: Face -Y
    [0, 0, 1],   // 5: Face +Z
    [0, 0, -1],  // 6: Face -Z
    [1, 1, 0],   // 7: Edge +X+Y
    [-1, 1, 0],  // 8: Edge -X+Y
    [1, -1, 0],  // 9: Edge +X-Y
    [-1, -1, 0], // 10: Edge -X-Y
    [1, 0, 1],   // 11: Edge +X+Z
    [-1, 0, 1],  // 12: Edge -X+Z
    [1, 0, -1],  // 13: Edge +X-Z
    [-1, 0, -1], // 14: Edge -X-Z
    [0, 1, 1],   // 15: Edge +Y+Z
    [0, -1, 1],  // 16: Edge -Y+Z
    [0, 1, -1],  // 17: Edge +Y-Z
    [0, -1, -1], // 18: Edge -Y-Z
];

/// Exact opposite index `opp[0..18]` for D3Q19.
pub const D3Q19_OPP: [usize; 19] = [
    0, 2, 1, 4, 3, 6, 5, 10, 9, 8, 7, 14, 13, 12, 11, 18, 17, 16, 15,
];

/// Specular reflection index across Y-normal walls (`ey -> -ey`) for D3Q19.
pub const D3Q19_REFLECT_Y: [usize; 19] = [
    0, 1, 2, 4, 3, 5, 6, 9, 10, 7, 8, 11, 12, 13, 14, 16, 15, 18, 17,
];

/// Specular reflection index across Z-normal walls (`ez -> -ez`) for D3Q19.
pub const D3Q19_REFLECT_Z: [usize; 19] = [
    0, 1, 2, 3, 4, 6, 5, 7, 8, 9, 10, 13, 14, 11, 12, 17, 18, 15, 16,
];

/// Exact lattice weights `w[0..18]` for D3Q19.
pub const D3Q19_W: [f64; 19] = [
    1.0 / 3.0,  // 0
    1.0 / 18.0, // 1
    1.0 / 18.0, // 2
    1.0 / 18.0, // 3
    1.0 / 18.0, // 4
    1.0 / 18.0, // 5
    1.0 / 18.0, // 6
    1.0 / 36.0, // 7
    1.0 / 36.0, // 8
    1.0 / 36.0, // 9
    1.0 / 36.0, // 10
    1.0 / 36.0, // 11
    1.0 / 36.0, // 12
    1.0 / 36.0, // 13
    1.0 / 36.0, // 14
    1.0 / 36.0, // 15
    1.0 / 36.0, // 16
    1.0 / 36.0, // 17
    1.0 / 36.0, // 18
];

/// Evaluates D2Q9 equilibrium distribution for density `rho` and velocity `(ux, uy)`.
#[must_use]
pub fn d2q9_feq(q: usize, rho: f64, u: [f64; 2]) -> f64 {
    let e = D2Q9_E[q];
    let eu = (e[0] as f64) * u[0] + (e[1] as f64) * u[1];
    let u2 = u[0] * u[0] + u[1] * u[1];
    D2Q9_W[q] * rho * (1.0 + 3.0 * eu + 4.5 * eu * eu - 1.5 * u2)
}

/// Evaluates D3Q19 equilibrium distribution for density `rho` and velocity `(ux, uy, uz)`.
#[must_use]
pub fn d3q19_feq(q: usize, rho: f64, u: [f64; 3]) -> f64 {
    let e = D3Q19_E[q];
    let eu = (e[0] as f64) * u[0] + (e[1] as f64) * u[1] + (e[2] as f64) * u[2];
    let u2 = u[0] * u[0] + u[1] * u[1] + u[2] * u[2];
    D3Q19_W[q] * rho * (1.0 + 3.0 * eu + 4.5 * eu * eu - 1.5 * u2)
}

/// Computes physical Reynolds number in standard air ($\nu = 1.5 \times 10^{-5}\text{ m}^2/\text{s}$).
#[must_use]
pub fn reynolds_number(u_phys: f64, l_phys: f64) -> f64 {
    (u_phys * l_phys) / AIR_KINEMATIC_VISCOSITY_M2_S
}

/// Computes lattice kinematic viscosity and baseline relaxation time $\tau_0 = 3\nu_{lb} + 0.5$.
#[must_use]
pub fn physical_to_lattice_viscosity(u_lb: f64, l_lb: f64, re: f64) -> (f64, f64) {
    let nu_lb = (u_lb * l_lb) / re.max(1.0);
    let tau_0 = 3.0 * nu_lb + 0.5;
    (nu_lb, tau_0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn d2q9_lattice_invariants() {
        let sum_w: f64 = D2Q9_W.iter().sum();
        assert!((sum_w - 1.0).abs() < 1e-12, "D2Q9 weight sum: {sum_w}");

        for q in 0..9 {
            let opp = D2Q9_OPP[q];
            assert_eq!(D2Q9_OPP[opp], q);
            assert_eq!(D2Q9_E[opp][0], -D2Q9_E[q][0]);
            assert_eq!(D2Q9_E[opp][1], -D2Q9_E[q][1]);
        }

        for a in 0..2 {
            let first: f64 = D2Q9_W
                .iter()
                .zip(D2Q9_E.iter())
                .map(|(&w, e)| w * (e[a] as f64))
                .sum();
            assert!(first.abs() < 1e-12);
            for b in 0..2 {
                let second: f64 = D2Q9_W
                    .iter()
                    .zip(D2Q9_E.iter())
                    .map(|(&w, e)| w * (e[a] as f64) * (e[b] as f64))
                    .sum();
                let expected = if a == b { CS2 } else { 0.0 };
                assert!((second - expected).abs() < 1e-12);
            }
        }

        let rho = 1.03;
        let u = [0.05, -0.03];
        let mut m0 = 0.0;
        let mut mx = 0.0;
        let mut my = 0.0;
        for (q, e) in D2Q9_E.iter().enumerate() {
            let f = d2q9_feq(q, rho, u);
            m0 += f;
            mx += f * e[0] as f64;
            my += f * e[1] as f64;
        }
        assert!((m0 - rho).abs() < 1e-12);
        assert!((mx - rho * u[0]).abs() < 1e-12);
        assert!((my - rho * u[1]).abs() < 1e-12);
    }

    #[test]
    fn d3q19_lattice_invariants() {
        let sum_w: f64 = D3Q19_W.iter().sum();
        assert!((sum_w - 1.0).abs() < 1e-12, "D3Q19 weight sum: {sum_w}");

        for q in 0..19 {
            let opp = D3Q19_OPP[q];
            assert_eq!(D3Q19_OPP[opp], q);
            assert_eq!(D3Q19_E[opp][0], -D3Q19_E[q][0]);
            assert_eq!(D3Q19_E[opp][1], -D3Q19_E[q][1]);
            assert_eq!(D3Q19_E[opp][2], -D3Q19_E[q][2]);

            let ry = D3Q19_REFLECT_Y[q];
            assert_eq!(D3Q19_E[ry][0], D3Q19_E[q][0]);
            assert_eq!(D3Q19_E[ry][1], -D3Q19_E[q][1]);
            assert_eq!(D3Q19_E[ry][2], D3Q19_E[q][2]);

            let rz = D3Q19_REFLECT_Z[q];
            assert_eq!(D3Q19_E[rz][0], D3Q19_E[q][0]);
            assert_eq!(D3Q19_E[rz][1], D3Q19_E[q][1]);
            assert_eq!(D3Q19_E[rz][2], -D3Q19_E[q][2]);
        }

        for a in 0..3 {
            let first: f64 = D3Q19_W
                .iter()
                .zip(D3Q19_E.iter())
                .map(|(&w, e)| w * (e[a] as f64))
                .sum();
            assert!(first.abs() < 1e-12);
            for b in 0..3 {
                let second: f64 = D3Q19_W
                    .iter()
                    .zip(D3Q19_E.iter())
                    .map(|(&w, e)| w * (e[a] as f64) * (e[b] as f64))
                    .sum();
                let expected = if a == b { CS2 } else { 0.0 };
                assert!((second - expected).abs() < 1e-12);
            }
        }

        let rho = 0.985;
        let u = [0.06, -0.02, 0.015];
        let mut m0 = 0.0;
        let mut mom = [0.0; 3];
        for (q, e) in D3Q19_E.iter().enumerate() {
            let f = d3q19_feq(q, rho, u);
            m0 += f;
            for (m, &ei) in mom.iter_mut().zip(e.iter()) {
                *m += f * ei as f64;
            }
        }
        assert!((m0 - rho).abs() < 1e-12);
        for a in 0..3 {
            assert!((mom[a] - rho * u[a]).abs() < 1e-12);
        }
    }
}
