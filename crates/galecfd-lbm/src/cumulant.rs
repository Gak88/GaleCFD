//! Exact D3Q19 Cumulant / Central-Moment collision operator (Geier et al. 2015) with Guo (2002)
//! forcing, WALE subgrid-scale turbulence (Nicoud & Ducros 1999), Spalding wall-modeled LES,
//! and 2nd-order Quadratic Bouzidi curved wall bounce-back (2001).
//!
//! Serves as both an analytical reference and a bit-exact CPU oracle to verify GPU AA-pattern
//! compute kernels across every boundary condition and turbulence model.

use crate::lattice::{D3Q19_E, D3Q19_OPP, D3Q19_REFLECT_Y, D3Q19_REFLECT_Z, D3Q19_W};

/// Forward 19-to-19 raw moment transform matching `D3Q19_E` order in `lattice.rs`.
#[inline]
#[must_use]
pub fn raw_moments_from_f(f: &[f64; 19]) -> [f64; 19] {
    // XY diagonals: 7=(+1,+1,0), 8=(-1,+1,0), 9=(+1,-1,0), 10=(-1,-1,0)
    let xy_pp = f[7] + f[10];
    let xy_pm = f[9] + f[8];
    let xy_dp = f[7] - f[10];
    let xy_dm = f[9] - f[8];
    let m220 = xy_pp + xy_pm;
    let m110 = xy_pp - xy_pm;
    let m120 = xy_dp + xy_dm;
    let m210 = xy_dp - xy_dm;

    // XZ diagonals: 11=(+1,0,+1), 12=(-1,0,+1), 13=(+1,0,-1), 14=(-1,0,-1)
    let xz_pp = f[11] + f[14];
    let xz_pm = f[13] + f[12];
    let xz_dp = f[11] - f[14];
    let xz_dm = f[13] - f[12];
    let m202 = xz_pp + xz_pm;
    let m101 = xz_pp - xz_pm;
    let m102 = xz_dp + xz_dm;
    let m201 = xz_dp - xz_dm;

    // YZ diagonals: 15=(0,+1,+1), 16=(0,-1,+1), 17=(0,+1,-1), 18=(0,-1,-1)
    let yz_pp = f[15] + f[18];
    let yz_pm = f[17] + f[16];
    let yz_dp = f[15] - f[18];
    let yz_dm = f[17] - f[16];
    let m022 = yz_pp + yz_pm;
    let m011 = yz_pp - yz_pm;
    let m012 = yz_dp + yz_dm;
    let m021 = yz_dp - yz_dm;

    // Axial pairs
    let ax_xp = f[1] + f[2];
    let ax_xm = f[1] - f[2];
    let ax_yp = f[3] + f[4];
    let ax_ym = f[3] - f[4];
    let ax_zp = f[5] + f[6];
    let ax_zm = f[5] - f[6];

    let m200 = ax_xp + m220 + m202;
    let m100 = ax_xm + m120 + m102;
    let m020 = ax_yp + m220 + m022;
    let m010 = ax_ym + m210 + m012;
    let m002 = ax_zp + m202 + m022;
    let m001 = ax_zm + m201 + m021;
    let m000 = f[0] + ax_xp + ax_yp + ax_zp + m220 + m202 + m022;

    [
        m000, m100, m010, m001, m200, m020, m002, m110, m101, m011, m120, m102, m210, m012, m201,
        m021, m220, m202, m022,
    ]
}

/// Exact inverse 19-to-19 raw moment transform back to `f[0..18]`.
#[inline]
#[must_use]
pub fn f_from_raw_moments(m: &[f64; 19]) -> [f64; 19] {
    let [m000, m100, m010, m001, m200, m020, m002, m110, m101, m011, m120, m102, m210, m012, m201, m021, m220, m202, m022] =
        *m;

    let xy_pp = 0.5 * (m220 + m110);
    let xy_pm = 0.5 * (m220 - m110);
    let xy_dp = 0.5 * (m120 + m210);
    let xy_dm = 0.5 * (m120 - m210);
    let f7 = 0.5 * (xy_pp + xy_dp);
    let f10 = 0.5 * (xy_pp - xy_dp);
    let f9 = 0.5 * (xy_pm + xy_dm);
    let f8 = 0.5 * (xy_pm - xy_dm);

    let xz_pp = 0.5 * (m202 + m101);
    let xz_pm = 0.5 * (m202 - m101);
    let xz_dp = 0.5 * (m102 + m201);
    let xz_dm = 0.5 * (m102 - m201);
    let f11 = 0.5 * (xz_pp + xz_dp);
    let f14 = 0.5 * (xz_pp - xz_dp);
    let f13 = 0.5 * (xz_pm + xz_dm);
    let f12 = 0.5 * (xz_pm - xz_dm);

    let yz_pp = 0.5 * (m022 + m011);
    let yz_pm = 0.5 * (m022 - m011);
    let yz_dp = 0.5 * (m012 + m021);
    let yz_dm = 0.5 * (m012 - m021);
    let f15 = 0.5 * (yz_pp + yz_dp);
    let f18 = 0.5 * (yz_pp - yz_dp);
    let f17 = 0.5 * (yz_pm + yz_dm);
    let f16 = 0.5 * (yz_pm - yz_dm);

    let ax_xp = m200 - m220 - m202;
    let ax_xm = m100 - m120 - m102;
    let f1 = 0.5 * (ax_xp + ax_xm);
    let f2 = 0.5 * (ax_xp - ax_xm);

    let ax_yp = m020 - m220 - m022;
    let ax_ym = m010 - m210 - m012;
    let f3 = 0.5 * (ax_yp + ax_ym);
    let f4 = 0.5 * (ax_yp - ax_ym);

    let ax_zp = m002 - m202 - m022;
    let ax_zm = m001 - m201 - m021;
    let f5 = 0.5 * (ax_zp + ax_zm);
    let f6 = 0.5 * (ax_zp - ax_zm);

    let f0 = m000 - (ax_xp + ax_yp + ax_zp + m220 + m202 + m022);
    [
        f0, f1, f2, f3, f4, f5, f6, f7, f8, f9, f10, f11, f12, f13, f14, f15, f16, f17, f18,
    ]
}

/// Exact binomial shift of D3Q19 moments by `v = (vx, vy, vz)`:
/// `k_{abc} = sum_q (e_{qx} + vx)^a (e_{qy} + vy)^b (e_{qz} + vz)^c f_q`.
/// Calling with `-u` converts raw -> central moments; calling with `+u` converts central -> raw!
#[inline]
#[must_use]
pub fn shift_moments(m: &[f64; 19], v: [f64; 3]) -> [f64; 19] {
    let [m000, m100, m010, m001, m200, m020, m002, m110, m101, m011, m120, m102, m210, m012, m201, m021, m220, m202, m022] =
        *m;
    let [vx, vy, vz] = v;
    let vx2 = vx * vx;
    let vy2 = vy * vy;
    let vz2 = vz * vz;

    let k100 = m100 + vx * m000;
    let k010 = m010 + vy * m000;
    let k001 = m001 + vz * m000;

    let k200 = m200 + 2.0 * vx * m100 + vx2 * m000;
    let k020 = m020 + 2.0 * vy * m010 + vy2 * m000;
    let k002 = m002 + 2.0 * vz * m001 + vz2 * m000;

    let k110 = m110 + vx * m010 + vy * m100 + vx * vy * m000;
    let k101 = m101 + vx * m001 + vz * m100 + vx * vz * m000;
    let k011 = m011 + vy * m001 + vz * m010 + vy * vz * m000;

    let k120 =
        m120 + 2.0 * vy * m110 + vx * m020 + 2.0 * vx * vy * m010 + vy2 * m100 + vx * vy2 * m000;
    let k102 =
        m102 + 2.0 * vz * m101 + vx * m002 + 2.0 * vx * vz * m001 + vz2 * m100 + vx * vz2 * m000;
    let k210 =
        m210 + 2.0 * vx * m110 + vy * m200 + 2.0 * vx * vy * m100 + vx2 * m010 + vx2 * vy * m000;
    let k012 =
        m012 + 2.0 * vz * m011 + vy * m002 + 2.0 * vy * vz * m001 + vz2 * m010 + vy * vz2 * m000;
    let k201 =
        m201 + 2.0 * vx * m101 + vz * m200 + 2.0 * vx * vz * m100 + vx2 * m001 + vx2 * vz * m000;
    let k021 =
        m021 + 2.0 * vy * m011 + vz * m020 + 2.0 * vy * vz * m010 + vy2 * m001 + vy2 * vz * m000;

    let k220 = m220
        + 2.0 * vy * m210
        + 2.0 * vx * m120
        + 4.0 * vx * vy * m110
        + vy2 * m200
        + vx2 * m020
        + 2.0 * vx * vy2 * m100
        + 2.0 * vx2 * vy * m010
        + vx2 * vy2 * m000;
    let k202 = m202
        + 2.0 * vz * m201
        + 2.0 * vx * m102
        + 4.0 * vx * vz * m101
        + vz2 * m200
        + vx2 * m002
        + 2.0 * vx * vz2 * m100
        + 2.0 * vx2 * vz * m001
        + vx2 * vz2 * m000;
    let k022 = m022
        + 2.0 * vz * m021
        + 2.0 * vy * m012
        + 4.0 * vy * vz * m011
        + vz2 * m020
        + vy2 * m002
        + 2.0 * vy * vz2 * m010
        + 2.0 * vy2 * vz * m001
        + vy2 * vz2 * m000;

    [
        m000, k100, k010, k001, k200, k020, k002, k110, k101, k011, k120, k102, k210, k012, k201,
        k021, k220, k202, k022,
    ]
}

/// Single-cell D3Q19 Cumulant + Guo (2002) forcing collision step (CPU reference).
#[must_use]
pub fn collide_cumulant(f: &[f64; 19], tau_eff: f64, force: [f64; 3]) -> [f64; 19] {
    let mut m = raw_moments_from_f(f);
    let rho = m[0].max(1.0e-6);
    let inv_rho = 1.0 / rho;
    let [fx, fy, fz] = force;
    let u = [
        (m[1] + 0.5 * fx) * inv_rho,
        (m[2] + 0.5 * fy) * inv_rho,
        (m[3] + 0.5 * fz) * inv_rho,
    ];

    let mut k = shift_moments(&m, [-u[0], -u[1], -u[2]]);

    // Relaxation rates
    let omega_nu = 1.0 / tau_eff.max(0.50001);
    let omega_b = 1.0_f64; // Acoustic bulk viscosity damping
    let omega_3 = (8.0 * (2.0 - omega_nu) / (8.0 - omega_nu)).clamp(1.0, 1.9);

    // 1st order momentum jump from +F
    k[1] = 0.5 * fx;
    k[2] = 0.5 * fy;
    k[3] = 0.5 * fz;

    // 2nd order: split isotropic trace and 5 deviatoric viscous shear/normal modes
    let tr = k[4] + k[5] + k[6];
    let tr_star = (1.0 - omega_b) * tr + omega_b * rho;
    let d1 = (k[4] - k[5]) * (1.0 - omega_nu);
    let d2 = (k[4] + k[5] - 2.0 * k[6]) * (1.0 - omega_nu);
    k[4] = (2.0 * tr_star + 3.0 * d1 + d2) / 6.0;
    k[5] = (2.0 * tr_star - 3.0 * d1 + d2) / 6.0;
    k[6] = (tr_star - d2) / 3.0;

    k[7] *= 1.0 - omega_nu;
    k[8] *= 1.0 - omega_nu;
    k[9] *= 1.0 - omega_nu;

    // 3rd order central moments (TRT-matched omega_3 + 3rd-order Guo force source F_alpha / 3)
    let c3 = 1.0 - omega_3;
    let s3 = (1.0 - 0.5 * omega_3) / 3.0;
    k[10] = c3 * k[10] + s3 * fx;
    k[11] = c3 * k[11] + s3 * fx;
    k[12] = c3 * k[12] + s3 * fy;
    k[13] = c3 * k[13] + s3 * fy;
    k[14] = c3 * k[14] + s3 * fz;
    k[15] = c3 * k[15] + s3 * fz;

    // 4th order cumulants relaxed to 0 (omega_4 = 1.0): reconstruct k220* from Gaussian product
    k[16] = (k[4] * k[5] + 2.0 * k[7] * k[7]) * inv_rho;
    k[17] = (k[4] * k[6] + 2.0 * k[8] * k[8]) * inv_rho;
    k[18] = (k[5] * k[6] + 2.0 * k[9] * k[9]) * inv_rho;

    m = shift_moments(&k, u);
    f_from_raw_moments(&m)
}

/// Evaluates Nicoud & Ducros (1999) WALE subgrid-scale kinematic viscosity `nu_sgs` from `du_i/dx_j`.
#[inline]
#[must_use]
pub fn wale_nu_sgs(g: [[f64; 3]; 3], cw: f64, delta: f64) -> f64 {
    // S_ij = 0.5 * (g_ij + g_ji)
    let mut s = [[0.0_f64; 3]; 3];
    let mut g2 = [[0.0_f64; 3]; 3];
    let mut s_sq = 0.0_f64;
    for i in 0..3 {
        for j in 0..3 {
            s[i][j] = 0.5 * (g[i][j] + g[j][i]);
            s_sq += s[i][j] * s[i][j];
            let mut sum = 0.0;
            for k in 0..3 {
                sum += g[i][k] * g[k][j];
            }
            g2[i][j] = sum;
        }
    }
    if s_sq <= 1.0e-18 {
        // Zero rate-of-strain (e.g., uniform flow or pure solid-body rotation): zero eddy viscosity
        return 0.0;
    }
    let tr_g2 = (g2[0][0] + g2[1][1] + g2[2][2]) / 3.0;
    let mut sd_sq = 0.0_f64;
    for i in 0..3 {
        for j in 0..3 {
            let diag = if i == j { tr_g2 } else { 0.0 };
            let sd = 0.5 * (g2[i][j] + g2[j][i]) - diag;
            sd_sq += sd * sd;
        }
    }
    let denom = s_sq.powf(2.5) + sd_sq.powf(1.25);
    if denom <= 1.0e-15 {
        return 0.0;
    }
    (cw * delta).powi(2) * sd_sq.powf(1.5) / denom
}

/// Solves Spalding's unified algebraic wall law for effective wall-layer turbulent viscosity `nu_t`.
#[inline]
#[must_use]
pub fn spalding_wall_nu_t(u_tan: f64, y_wall: f64, nu_0: f64) -> f64 {
    if y_wall <= 1.0e-4 || u_tan <= 1.0e-6 {
        return 0.0;
    }
    let kappa = 0.41_f64;
    let b = 5.2_f64;
    let e_kb = (-kappa * b).exp();
    // Initial guess from viscous vs log-law transition
    let mut u_tau = ((u_tan * nu_0 / y_wall).sqrt()).max(0.05 * u_tan);
    for _ in 0..5 {
        let u_plus = (u_tan / u_tau.max(1.0e-8)).min(40.0);
        let y_plus = u_tau * y_wall / nu_0.max(1.0e-8);
        let ku = kappa * u_plus;
        let e_ku = ku.exp();
        let poly = 1.0 + ku + 0.5 * ku * ku + (1.0 / 6.0) * ku * ku * ku;
        let f_val = u_plus + e_kb * (e_ku - poly) - y_plus;
        let df_duplus = 1.0 + e_kb * kappa * (e_ku - 1.0 - ku - 0.5 * ku * ku);
        let df_dutau = -df_duplus * (u_plus / u_tau.max(1.0e-8)) - y_wall / nu_0.max(1.0e-8);
        if df_dutau.abs() > 1.0e-12 {
            u_tau = (u_tau - f_val / df_dutau).max(1.0e-7);
        }
    }
    let y_plus = u_tau * y_wall / nu_0.max(1.0e-8);
    if y_plus < 5.0 {
        // Deep viscous sublayer: purely molecular viscosity
        return 0.0;
    }
    (u_tau * u_tau * y_wall / u_tan - nu_0).max(0.0)
}

/// Evaluates 2nd-order Quadratic Bouzidi (2001) bounce-back with optional moving-wall Ladd term.
/// `f_out_x` is `f*_{opp(q)}(x)`, `f_out_ff` is `f*_{opp(q)}(x_ff)`, `f_out_fff` is `f*_{opp(q)}(x_fff)`,
/// `f_in_x` is `f*_q(x)`, `f_in_ff` is `f*_q(x_ff)`.
#[inline]
#[must_use]
#[allow(clippy::too_many_arguments)]
pub fn quadratic_bouzidi(
    q: usize,
    qw: f64,
    rho_x: f64,
    u_wall: [f64; 3],
    f_out_x: f64,
    f_out_ff: Option<f64>,
    f_out_fff: Option<f64>,
    f_in_x: f64,
    f_in_ff: Option<f64>,
) -> f64 {
    let e = D3Q19_E[q];
    let eu_w = (e[0] as f64) * u_wall[0] + (e[1] as f64) * u_wall[1] + (e[2] as f64) * u_wall[2];
    let w_vel = 6.0 * D3Q19_W[q] * rho_x * eu_w;

    if qw < 0.5 {
        match (f_out_ff, f_out_fff) {
            (Some(ff), Some(fff)) if qw >= 0.05 => {
                let qf = qw * (2.0 * qw + 1.0) * f_out_x + (1.0 + 2.0 * qw) * (1.0 - 2.0 * qw) * ff
                    - qw * (1.0 - 2.0 * qw) * fff
                    + w_vel;
                let lo = f_out_x.min(ff).min(fff);
                let hi = f_out_x.max(ff).max(fff);
                let pad = 0.25 * (hi - lo);
                qf.clamp(lo - pad, hi + pad)
            }
            (Some(ff), _) => 2.0 * qw * f_out_x + (1.0 - 2.0 * qw) * ff + w_vel,
            _ => f_out_x + w_vel,
        }
    } else {
        match (f_in_ff, qw >= 0.05) {
            (Some(in_ff), true) => {
                let qf = (f_out_x + w_vel) / (qw * (2.0 * qw + 1.0))
                    + ((2.0 * qw - 1.0) / qw) * f_in_x
                    - ((2.0 * qw - 1.0) / (2.0 * qw + 1.0)) * in_ff;
                let lo = (f_out_x + w_vel).min(f_in_x).min(in_ff);
                let hi = (f_out_x + w_vel).max(f_in_x).max(in_ff);
                let pad = 0.25 * (hi - lo);
                qf.clamp(lo - pad, hi + pad)
            }
            _ => 0.5 / qw * (f_out_x + w_vel) + (1.0 - 0.5 / qw) * f_in_x,
        }
    }
}

/// CPU reference solver for small 3D grids using exact in-place AA-pattern indexing + Quadratic Bouzidi
/// + moving/stationary walls, returning the final collision-time `[ux, uy, uz, rho]` macroscopic field.
#[allow(clippy::too_many_arguments)]
pub fn cpu_aa_step_sequence(
    nx: u32,
    ny: u32,
    nz: u32,
    sdf: &[f32],
    f: &mut [f64],
    tau_0: f64,
    z_periodic: bool,
    x_periodic: bool,
    y_periodic: bool,
    bottom_wall_u: Option<[f64; 3]>,
    top_wall_u: Option<[f64; 3]>,
    force: [f64; 3],
    steps: u32,
    use_quadratic: bool,
) -> Vec<[f64; 4]> {
    let n = (nx * ny * nz) as usize;
    let idx3 = |x: u32, y: u32, z: u32| -> usize { (x + nx * (y + ny * z)) as usize };
    let mut f_tmp = f.to_vec();
    let mut macro_out = vec![[0.0_f64, 0.0, 0.0, 1.0]; n];

    for step in 0..steps {
        let is_odd = step % 2 == 1;
        f_tmp.copy_from_slice(f);

        for z in 0..nz {
            for y in 0..ny {
                for x in 0..nx {
                    let idx = idx3(x, y, z);
                    if sdf[idx] < 0.0 {
                        continue;
                    }
                    let mut f_loc = [0.0_f64; 19];

                    if !is_odd {
                        // Even step: all incoming fluid & domain-wall values are already at `f_tmp[q * n + idx]`.
                        for q in 0..19 {
                            let sx = i32::try_from(x).unwrap_or(0) - D3Q19_E[q][0];
                            let sy = i32::try_from(y).unwrap_or(0) - D3Q19_E[q][1];
                            let sz = i32::try_from(z).unwrap_or(0) - D3Q19_E[q][2];

                            let bx = if x_periodic {
                                sx.rem_euclid(nx as i32)
                            } else {
                                sx
                            };
                            let by = if y_periodic {
                                sy.rem_euclid(ny as i32)
                            } else {
                                sy
                            };
                            let bz = if z_periodic {
                                sz.rem_euclid(nz as i32)
                            } else {
                                sz
                            };

                            if bx >= 0
                                && bx < nx as i32
                                && by >= 0
                                && by < ny as i32
                                && bz >= 0
                                && bz < nz as i32
                            {
                                let nb_idx = idx3(bx as u32, by as u32, bz as u32);
                                if sdf[nb_idx] < 0.0 {
                                    // Solid neighbor s = nb_idx: at t=2k after Odd push,
                                    // f_post_d(u) sits in f[d * n + (u + e_d)].
                                    let d_here = f64::from(sdf[idx]);
                                    let d_nb = f64::from(sdf[nb_idx]);
                                    let qw =
                                        (d_here / (d_here - d_nb).max(1.0e-5)).clamp(0.02, 1.0);
                                    let opp_q = D3Q19_OPP[q];
                                    let f_out_x = f_tmp[opp_q * n + nb_idx];
                                    let f_out_ff = f_tmp[opp_q * n + idx];

                                    let nb_step = |dist: i32| -> Option<u32> {
                                        let fx =
                                            i32::try_from(x).unwrap_or(0) + dist * D3Q19_E[q][0];
                                        let fy =
                                            i32::try_from(y).unwrap_or(0) + dist * D3Q19_E[q][1];
                                        let fz =
                                            i32::try_from(z).unwrap_or(0) + dist * D3Q19_E[q][2];
                                        let fx = if x_periodic {
                                            fx.rem_euclid(nx as i32)
                                        } else if fx < 0 || fx >= nx as i32 {
                                            return None;
                                        } else {
                                            fx
                                        };
                                        let fy = if y_periodic {
                                            fy.rem_euclid(ny as i32)
                                        } else if fy < 0 || fy >= ny as i32 {
                                            return None;
                                        } else {
                                            fy
                                        };
                                        let fz = if z_periodic {
                                            fz.rem_euclid(nz as i32)
                                        } else if fz < 0 || fz >= nz as i32 {
                                            return None;
                                        } else {
                                            fz
                                        };
                                        let nid = idx3(fx as u32, fy as u32, fz as u32);
                                        (sdf[nid] >= 0.0).then_some(nid as u32)
                                    };

                                    if use_quadratic {
                                        let ff = nb_step(1);
                                        let fff = nb_step(2);
                                        let f_out_fff = ff.map(|id| f_tmp[opp_q * n + id as usize]);
                                        let f_in_x = ff.map(|id| f_tmp[q * n + id as usize]);
                                        let f_in_ff = fff.map(|id| f_tmp[q * n + id as usize]);
                                        f_loc[q] = match f_in_x {
                                            Some(inx) if fff.is_some() => quadratic_bouzidi(
                                                q,
                                                qw,
                                                1.0,
                                                [0.0; 3],
                                                f_out_x,
                                                Some(f_out_ff),
                                                f_out_fff,
                                                inx,
                                                f_in_ff,
                                            ),
                                            Some(inx) => {
                                                if qw < 0.5 {
                                                    2.0 * qw * f_out_x + (1.0 - 2.0 * qw) * f_out_ff
                                                } else {
                                                    0.5 / qw * f_out_x + (1.0 - 0.5 / qw) * inx
                                                }
                                            }
                                            None => f_out_x,
                                        };
                                    } else {
                                        f_loc[q] = f_out_x;
                                    }
                                    continue;
                                }
                            }
                            f_loc[q] = f_tmp[q * n + idx];
                        }
                    } else {
                        // Odd step: f_post_d(u) sits in `f_tmp[opp(d) * n + u]`.
                        for q in 0..19 {
                            let sx = i32::try_from(x).unwrap_or(0) - D3Q19_E[q][0];
                            let sy = i32::try_from(y).unwrap_or(0) - D3Q19_E[q][1];
                            let sz = i32::try_from(z).unwrap_or(0) - D3Q19_E[q][2];

                            let bx = if x_periodic {
                                sx.rem_euclid(nx as i32)
                            } else {
                                sx
                            };
                            let by = if y_periodic {
                                sy.rem_euclid(ny as i32)
                            } else {
                                sy
                            };
                            let bz = if z_periodic {
                                sz.rem_euclid(nz as i32)
                            } else {
                                sz
                            };

                            if by < 0
                                || by >= ny as i32
                                || bz < 0
                                || bz >= nz as i32
                                || bx < 0
                                || bx >= nx as i32
                            {
                                // Outer wall boundary pull at half-way wall or free-slip
                                let mut q_src = q;
                                let mut wall_u: Option<[f64; 3]> = None;
                                if by < 0 {
                                    if let Some(wu) = bottom_wall_u {
                                        wall_u = Some(wu);
                                    } else {
                                        q_src = D3Q19_REFLECT_Y[q_src];
                                    }
                                } else if by >= ny as i32 {
                                    if let Some(wu) = top_wall_u {
                                        wall_u = Some(wu);
                                    } else {
                                        q_src = D3Q19_REFLECT_Y[q_src];
                                    }
                                }
                                if bz < 0 || bz >= nz as i32 {
                                    q_src = D3Q19_REFLECT_Z[q_src];
                                }
                                if let Some(wu) = wall_u {
                                    // Halfway bounce-back from f_post_{opp(q)}(x) = f_tmp[q * n + idx]
                                    let eu = (D3Q19_E[q][0] as f64) * wu[0]
                                        + (D3Q19_E[q][1] as f64) * wu[1]
                                        + (D3Q19_E[q][2] as f64) * wu[2];
                                    f_loc[q] = f_tmp[q * n + idx] + 6.0 * D3Q19_W[q] * eu;
                                } else {
                                    // Free-slip specular pull along clamped tangential index
                                    let rx = (i32::try_from(x).unwrap_or(0) - D3Q19_E[q_src][0])
                                        .clamp(0, nx as i32 - 1)
                                        as u32;
                                    let ry = by.clamp(0, ny as i32 - 1) as u32;
                                    let rz = bz.clamp(0, nz as i32 - 1) as u32;
                                    let r_idx = idx3(rx, ry, rz);
                                    f_loc[q] = f_tmp[D3Q19_OPP[q_src] * n + r_idx];
                                }
                                continue;
                            }

                            let nb_idx = idx3(bx as u32, by as u32, bz as u32);
                            if sdf[nb_idx] < 0.0 {
                                let d_here = f64::from(sdf[idx]);
                                let d_nb = f64::from(sdf[nb_idx]);
                                let qw = (d_here / (d_here - d_nb).max(1.0e-5)).clamp(0.02, 1.0);
                                let opp_q = D3Q19_OPP[q];
                                // In Odd step (right after Even):
                                // f_post_{opp_q}(x) is at f[q * n + x]
                                // f_post_q(x) is at f[opp_q * n + x]
                                let f_out_x = f_tmp[q * n + idx];
                                let f_in_x = f_tmp[opp_q * n + idx];

                                let sample_nb = |dist_steps: i32| -> Option<(f64, f64)> {
                                    let fx =
                                        i32::try_from(x).unwrap_or(0) + dist_steps * D3Q19_E[q][0];
                                    let fy =
                                        i32::try_from(y).unwrap_or(0) + dist_steps * D3Q19_E[q][1];
                                    let fz =
                                        i32::try_from(z).unwrap_or(0) + dist_steps * D3Q19_E[q][2];
                                    let fx = if x_periodic {
                                        fx.rem_euclid(nx as i32)
                                    } else if fx < 0 || fx >= nx as i32 {
                                        return None;
                                    } else {
                                        fx
                                    };
                                    let fy = if y_periodic {
                                        fy.rem_euclid(ny as i32)
                                    } else if fy < 0 || fy >= ny as i32 {
                                        return None;
                                    } else {
                                        fy
                                    };
                                    let fz = if z_periodic {
                                        fz.rem_euclid(nz as i32)
                                    } else if fz < 0 || fz >= nz as i32 {
                                        return None;
                                    } else {
                                        fz
                                    };
                                    let nid = idx3(fx as u32, fy as u32, fz as u32);
                                    if sdf[nid] >= 0.0 {
                                        Some((f_tmp[q * n + nid], f_tmp[opp_q * n + nid]))
                                    } else {
                                        None
                                    }
                                };

                                if use_quadratic {
                                    let ff = sample_nb(1);
                                    let fff = sample_nb(2);
                                    f_loc[q] = quadratic_bouzidi(
                                        q,
                                        qw,
                                        1.0,
                                        [0.0, 0.0, 0.0],
                                        f_out_x,
                                        ff.map(|v| v.0),
                                        fff.map(|v| v.0),
                                        f_in_x,
                                        ff.map(|v| v.1),
                                    );
                                } else {
                                    f_loc[q] = f_out_x;
                                }
                            } else {
                                let opp_q = D3Q19_OPP[q];
                                f_loc[q] = f_tmp[opp_q * n + nb_idx];
                            }
                        }
                    }

                    if step + 1 == steps {
                        let mut rho_c = 0.0;
                        let mut mx_c = 0.0;
                        let mut my_c = 0.0;
                        let mut mz_c = 0.0;
                        for (q, &fq) in f_loc.iter().enumerate() {
                            rho_c += fq;
                            mx_c += fq * (D3Q19_E[q][0] as f64);
                            my_c += fq * (D3Q19_E[q][1] as f64);
                            mz_c += fq * (D3Q19_E[q][2] as f64);
                        }
                        let inv_r = 1.0 / rho_c.max(1.0e-6);
                        macro_out[idx] = [
                            (mx_c + 0.5 * force[0]) * inv_r,
                            (my_c + 0.5 * force[1]) * inv_r,
                            (mz_c + 0.5 * force[2]) * inv_r,
                            rho_c,
                        ];
                    }

                    let f_post = collide_cumulant(&f_loc, tau_0, force);

                    if !is_odd {
                        // Even step stores opposite direction into idx in-place
                        for q in 0..19 {
                            let opp_q = D3Q19_OPP[q];
                            f[opp_q * n + idx] = f_post[q];
                        }
                    } else {
                        // Odd step pushes f_post[q] to neighbor (or reflects outer wall)
                        for q in 0..19 {
                            let dx = i32::try_from(x).unwrap_or(0) + D3Q19_E[q][0];
                            let dy = i32::try_from(y).unwrap_or(0) + D3Q19_E[q][1];
                            let dz = i32::try_from(z).unwrap_or(0) + D3Q19_E[q][2];
                            let bx = if x_periodic {
                                dx.rem_euclid(nx as i32)
                            } else {
                                dx
                            };
                            let by = if y_periodic {
                                dy.rem_euclid(ny as i32)
                            } else {
                                dy
                            };
                            let bz = if z_periodic {
                                dz.rem_euclid(nz as i32)
                            } else {
                                dz
                            };

                            if bx >= 0
                                && bx < nx as i32
                                && by >= 0
                                && by < ny as i32
                                && bz >= 0
                                && bz < nz as i32
                            {
                                let nid = idx3(bx as u32, by as u32, bz as u32);
                                f[q * n + nid] = f_post[q];
                            } else {
                                // Outer domain boundary push -> write reflected population for next Even read!
                                let mut q_ref = q;
                                let mut wall_u: Option<[f64; 3]> = None;
                                if by < 0 {
                                    if let Some(wu) = bottom_wall_u {
                                        wall_u = Some(wu);
                                    } else {
                                        q_ref = D3Q19_REFLECT_Y[q_ref];
                                    }
                                } else if by >= ny as i32 {
                                    if let Some(wu) = top_wall_u {
                                        wall_u = Some(wu);
                                    } else {
                                        q_ref = D3Q19_REFLECT_Y[q_ref];
                                    }
                                }
                                if bz < 0 || bz >= nz as i32 {
                                    q_ref = D3Q19_REFLECT_Z[q_ref];
                                }
                                if let Some(wu) = wall_u {
                                    let opp_q = D3Q19_OPP[q];
                                    let eu = (D3Q19_E[opp_q][0] as f64) * wu[0]
                                        + (D3Q19_E[opp_q][1] as f64) * wu[1]
                                        + (D3Q19_E[opp_q][2] as f64) * wu[2];
                                    f[opp_q * n + idx] = f_post[q] + 6.0 * D3Q19_W[opp_q] * eu;
                                } else {
                                    let tx = bx.clamp(0, nx as i32 - 1) as u32;
                                    let ty = by.clamp(0, ny as i32 - 1) as u32;
                                    let tz = bz.clamp(0, nz as i32 - 1) as u32;
                                    let t_idx = idx3(tx, ty, tz);
                                    f[q_ref * n + t_idx] = f_post[q];
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    macro_out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lattice::d3q19_feq;

    #[test]
    fn cumulant_moment_transform_roundtrip_and_conservation() {
        let mut f = [0.0_f64; 19];
        for (q, fq) in f.iter_mut().enumerate() {
            *fq = d3q19_feq(q, 1.03, [0.06, -0.03, 0.02]) + 1.0e-3 * ((q as f64) - 9.0).sin();
        }
        let m = raw_moments_from_f(&f);
        let f_back = f_from_raw_moments(&m);
        for q in 0..19 {
            assert!((f[q] - f_back[q]).abs() < 1e-13, "q={q} mismatch");
        }

        let u = [0.06, -0.03, 0.02];
        let k = shift_moments(&m, [-u[0], -u[1], -u[2]]);
        let m_back = shift_moments(&k, u);
        for i in 0..19 {
            assert!(
                (m[i] - m_back[i]).abs() < 1e-13,
                "moment {i} shift mismatch"
            );
        }

        let force = [2.5e-5, -1.1e-5, 0.7e-5];
        let f_post = collide_cumulant(&f, 0.65, force);
        let m_after = raw_moments_from_f(&f_post);
        assert!((m_after[0] - m[0]).abs() < 1e-14);
        assert!((m_after[1] - (m[1] + force[0])).abs() < 1e-14);
        assert!((m_after[2] - (m[2] + force[1])).abs() < 1e-14);
        assert!((m_after[3] - (m[3] + force[2])).abs() < 1e-14);
    }

    #[test]
    fn wale_vanishes_in_laminar_shear_and_solid_rotation() {
        let g_shear = [[0.0, 0.05, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]];
        let nu_shear = wale_nu_sgs(g_shear, 0.325, 1.0);
        assert!(
            nu_shear < 1e-12,
            "WALE must vanish in laminar shear, got {nu_shear}"
        );

        let g_rot = [[0.0, -0.05, 0.0], [0.05, 0.0, 0.0], [0.0, 0.0, 0.0]];
        let nu_rot = wale_nu_sgs(g_rot, 0.325, 1.0);
        assert!(
            nu_rot < 1e-12,
            "WALE must vanish in solid rotation, got {nu_rot}"
        );

        let g_turb = [
            [0.02, -0.05, 0.01],
            [0.03, -0.01, -0.02],
            [0.01, 0.02, -0.01],
        ];
        let nu_turb = wale_nu_sgs(g_turb, 0.325, 1.0);
        assert!(
            nu_turb > 1e-5,
            "Expected active WALE SGS in 3D turbulence, got {nu_turb}"
        );
    }

    #[test]
    fn cpu_aa_poiseuille_and_couette_exact_within_0_1_percent() {
        // 1. Periodic 3D Couette shear flow (H = 24, bottom stationary, top u_x = 0.05)
        let (nx, ny, nz) = (4u32, 24u32, 4u32);
        let n = (nx * ny * nz) as usize;
        let sdf = vec![3.0_f32; n];
        let mut f = vec![0.0_f64; 19 * n];
        for idx in 0..n {
            for q in 0..19 {
                f[q * n + idx] = D3Q19_W[q];
            }
        }
        let u_top = 0.05_f64;
        let macro_c = cpu_aa_step_sequence(
            nx,
            ny,
            nz,
            &sdf,
            &mut f,
            0.80,
            true,
            true,
            false,
            Some([0.0, 0.0, 0.0]),
            Some([u_top, 0.0, 0.0]),
            [0.0, 0.0, 0.0],
            9000,
            true,
        );
        let mut err2 = 0.0;
        let mut ref2 = 0.0;
        for y in 0..ny {
            let idx = (1 + nx * (y + ny)) as usize;
            let ux = macro_c[idx][0];
            let u_ex = u_top * (y as f64 + 0.5) / (ny as f64);
            err2 += (ux - u_ex).powi(2);
            ref2 += u_ex.powi(2);
        }
        let couette_l2_pct = (err2 / ref2).sqrt() * 100.0;
        assert!(
            couette_l2_pct < 0.05,
            "CPU AA Couette L2 err {couette_l2_pct:.4}% >= 0.05%"
        );

        // 2. Periodic 3D circular Poiseuille (R = 10.2, body force + Quadratic Bouzidi)
        let (nx, ny, nz) = (4u32, 26u32, 26u32);
        let n = (nx * ny * nz) as usize;
        let cy = 12.5_f64;
        let cz = 12.5_f64;
        let r_pipe = 10.2_f64;
        let mut sdf = vec![0.0_f32; n];
        for z in 0..nz {
            for y in 0..ny {
                let d = (r_pipe
                    - ((f64::from(y) - cy).powi(2) + (f64::from(z) - cz).powi(2)).sqrt())
                    as f32;
                for x in 0..nx {
                    sdf[(x + nx * (y + ny * z)) as usize] = d;
                }
            }
        }
        let mut f = vec![0.0_f64; 19 * n];
        for idx in 0..n {
            for q in 0..19 {
                f[q * n + idx] = D3Q19_W[q];
            }
        }
        let tau = 0.8_f64;
        let nu = (tau - 0.5) / 3.0;
        let u_max_target = 0.04_f64;
        let gx = 4.0 * nu * u_max_target / (r_pipe * r_pipe);
        let macro_p = cpu_aa_step_sequence(
            nx,
            ny,
            nz,
            &sdf,
            &mut f,
            tau,
            false,
            true,
            false,
            None,
            None,
            [gx, 0.0, 0.0],
            8000,
            true,
        );
        let mut err2 = 0.0;
        let mut ref2 = 0.0;
        for z in 0..nz {
            for y in 0..ny {
                let idx = (1 + nx * (y + ny * z)) as usize;
                if sdf[idx] < 0.0 {
                    continue;
                }
                let ux = macro_p[idx][0];
                let r2 = (f64::from(y) - cy).powi(2) + (f64::from(z) - cz).powi(2);
                let u_ex = u_max_target * (1.0 - r2 / (r_pipe * r_pipe));
                err2 += (ux - u_ex).powi(2);
                ref2 += u_ex.powi(2);
            }
        }
        let pois_l2_pct = (err2 / ref2).sqrt() * 100.0;
        let mid_idx = (1 + nx * (12 + ny * 12)) as usize;
        let ux_mid = macro_p[mid_idx][0];
        println!(
            "CPU_AA_POIS_L2={pois_l2_pct:.4}% ux_mid={ux_mid:.6} exact_mid={:.6} COUETTE_L2={couette_l2_pct:.4}%",
            u_max_target * (1.0 - 0.5 / (r_pipe * r_pipe))
        );
        assert!(
            pois_l2_pct < 0.1,
            "CPU AA Poiseuille L2 err {pois_l2_pct:.4}% >= 0.1%"
        );
    }
}
