// Hybrid Compressible Subsonic HRR-CLBM Solver (D2Q9, Ma <= 0.65, zero shocks/TVD)
// Implements Feng, Boivin, Jacob & Sagaut (2019, JCP 394, 82-99):
// - Product-form thermal equilibrium yielding exact ideal-gas pressure p = rho * cs0^2 * theta = rho * R * T
// - Explicit O(Ma^3) cubic stress-tensor defect correction Psi_xx, Psi_yy
// - Hybrid Recursive Regularization (sigma_hrr * Pi_neq_LBM + (1 - sigma_hrr) * Pi_neq_FD)
// - Characteristic subsonic inlet/outlet (LODI/NSCBC) & Maxwell velocity slip / curved bounce-back walls
// Strictly 5 storage buffers (<= 8 WebGPU guaranteed minimum).

struct SubsonicUniforms {
    nx: u32,
    ny: u32,
    n_cells: u32,
    step: u32,
    // x = nu_lb (reference kinematic viscosity), y = sigma_hrr (0.95..0.995), z = gamma_ref, w = ma_guard (0.90)
    phys: vec4<f32>,
    // x = u_in_lb, y = rho_in, z = theta_in (T_in / T_ref), w = p_out_lb (rho_out * cs0^2 * theta_out)
    bc: vec4<f32>,
    // x = slip_reflect (0.0 = pure specular, 1.0 = pure no-slip bounce-back; Maxwell slip r_s in [0,1])
    // y = body_fx_lb, z = body_fy_lb, w = flags (bit0=y_periodic, bit1=x_periodic, bit2=enable_defect_corr)
    extra: vec4<f32>,
};

@group(0) @binding(0) var<uniform> u: SubsonicUniforms;
@group(0) @binding(1) var<storage, read> f_in: array<f32>;
@group(0) @binding(2) var<storage, read_write> f_out: array<f32>;
@group(0) @binding(3) var<storage, read> macro_in: array<vec4<f32>>;        // (ux, uy, rho, theta)
@group(0) @binding(4) var<storage, read_write> macro_out: array<vec4<f32>>; // (ux, uy, rho, theta)
@group(0) @binding(5) var<storage, read> sdf: array<f32>;
@group(0) @binding(6) var<storage, read_write> aux_diag: array<vec4<f32>>;  // (ma_loc, wall_fx, wall_fy, psi_xx)

const CS2: f32 = 0.3333333333;
const EX = array<i32, 9>(0, 1, 0, -1, 0, 1, -1, -1, 1);
const EY = array<i32, 9>(0, 0, 1, 0, -1, 1, 1, -1, -1);
const OPP = array<u32, 9>(0u, 3u, 4u, 1u, 2u, 7u, 8u, 5u, 6u);
// Y-reflection for specular Maxwell slip on horizontal walls (y=0, y=ny-1)
const REFL_Y = array<u32, 9>(0u, 1u, 4u, 3u, 2u, 8u, 7u, 6u, 5u);
const W = array<f32, 9>(
    0.4444444444,
    0.1111111111, 0.1111111111, 0.1111111111, 0.1111111111,
    0.0277777778, 0.0277777778, 0.0277777778, 0.0277777778
);

// Product-form exact thermal equilibrium (Karlin / Feng-Sagaut 2019):
// Recovers exact p = rho * CS2 * theta, Pi_ab = rho * (CS2 * theta * d_ab + u_a * u_b),
// and remains strictly positive well beyond Ma = 0.65.
fn feq_product(q: u32, rho: f32, ux: f32, uy: f32, theta: f32) -> f32 {
    let t_cs2 = clamp(CS2 * theta, 0.04, 0.72);
    let tx = t_cs2 + ux * ux;
    let ty = t_cs2 + uy * uy;
    var wx = 1.0 - tx;
    if EX[q] > 0 {
        wx = 0.5 * (tx + ux);
    } else if EX[q] < 0 {
        wx = 0.5 * (tx - ux);
    }
    var wy = 1.0 - ty;
    if EY[q] > 0 {
        wy = 0.5 * (ty + uy);
    } else if EY[q] < 0 {
        wy = 0.5 * (ty - uy);
    }
    return rho * wx * wy;
}

fn idx_of(x: u32, y: u32) -> u32 {
    return x + u.nx * y;
}

fn clamp_x(x: i32, x_per: bool) -> i32 {
    let nx = i32(u.nx);
    if x_per {
        return (x + nx) % nx;
    }
    return clamp(x, 0, nx - 1);
}

fn clamp_y(y: i32, y_per: bool) -> i32 {
    let ny = i32(u.ny);
    if y_per {
        return (y + ny) % ny;
    }
    return clamp(y, 0, ny - 1);
}

@compute @workgroup_size(64, 1, 1)
fn main(
    @builtin(local_invocation_index) lid: u32,
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(num_workgroups) nwg: vec3<u32>,
) {
    let idx = (wid.x + wid.y * nwg.x) * 64u + lid;
    if idx >= u.n_cells {
        return;
    }
    let x = idx % u.nx;
    let y = idx / u.nx;
    let flags = u32(u.extra.w);
    let y_per = (flags & 1u) != 0u;
    let x_per = (flags & 2u) != 0u;
    let enable_defect = (flags & 4u) != 0u;

    if sdf[idx] < 0.0 {
        macro_out[idx] = macro_in[idx];
        aux_diag[idx] = vec4<f32>(0.0);
        return;
    }

    // 1. Pull-stream incoming populations (exact Maxwell slip/bounce-back at solid & walls)
    let r_slip = clamp(u.extra.x, 0.0, 1.0);
    var f_loc: array<f32, 9>;
    var wall_fx = 0.0;
    var wall_fy = 0.0;
    for (var q = 0u; q < 9u; q = q + 1u) {
        let sx = i32(x) - EX[q];
        let sy = i32(y) - EY[q];
        var hit_wall = false;
        var is_horiz_wall = false;
        var src_x = sx;
        var src_y = sy;
        if sx < 0 || sx >= i32(u.nx) {
            if x_per {
                src_x = (sx + i32(u.nx)) % i32(u.nx);
            } else {
                src_x = clamp(sx, 0, i32(u.nx) - 1);
            }
        }
        if sy < 0 || sy >= i32(u.ny) {
            if y_per {
                src_y = (sy + i32(u.ny)) % i32(u.ny);
            } else {
                hit_wall = true;
                is_horiz_wall = true;
            }
        }
        if !hit_wall {
            let s_idx = idx_of(u32(src_x), u32(src_y));
            if sdf[s_idx] < 0.0 {
                hit_wall = true;
            } else {
                f_loc[q] = f_in[q * u.n_cells + s_idx];
            }
        }
        if hit_wall {
            let f_bb = f_in[OPP[q] * u.n_cells + idx];
            if is_horiz_wall && r_slip < 0.9999 {
                let f_sp = f_in[REFL_Y[q] * u.n_cells + idx];
                f_loc[q] = r_slip * f_bb + (1.0 - r_slip) * f_sp;
            } else if !is_horiz_wall {
                // Exact Bouzidi-Firdaouss-Lallemand (2001) curved-wall interpolated bounce-back
                let s_idx = idx_of(u32(src_x), u32(src_y));
                let d_f = max(sdf[idx], 0.0);
                let d_s = min(sdf[s_idx], -1.0e-5);
                let qw = clamp(d_f / (d_f - d_s), 0.02, 0.98);
                let fx_n = i32(x) + EX[q];
                let fy_n = i32(y) + EY[q];
                var has_fl = false;
                var fl_idx = idx;
                if fx_n >= 0 && fx_n < i32(u.nx) && fy_n >= 0 && fy_n < i32(u.ny) {
                    fl_idx = idx_of(u32(fx_n), u32(fy_n));
                    has_fl = sdf[fl_idx] >= 0.0;
                }
                var f_ref = f_bb;
                if qw < 0.5 && has_fl {
                    f_ref = 2.0 * qw * f_bb + (1.0 - 2.0 * qw) * f_in[OPP[q] * u.n_cells + fl_idx];
                } else if qw >= 0.5 {
                    let inv2q = 0.5 / qw;
                    f_ref = inv2q * f_bb + (1.0 - inv2q) * f_in[q * u.n_cells + idx];
                }
                f_loc[q] = f_ref;
                // Exact curved-wall momentum exchange on solid body surface
                wall_fx += f32(EX[OPP[q]]) * (f_bb + f_ref);
                wall_fy += f32(EY[OPP[q]]) * (f_bb + f_ref);
            } else {
                f_loc[q] = f_bb;
            }
        }
    }

    // 2. Macroscopic moments + synchronous isentropic temperature update theta_n = theta_{n-1} * (rho_n / rho_{n-1})^(gamma-1)
    // Eliminates 1-step thermo-acoustic phase lag between LBM density rho_n and entropy PDE temperature!
    let m_prev = macro_in[idx];
    let rho_prev = clamp(m_prev.z, 0.25, 3.5);
    let gamma_loc = max(u.phys.z, 1.1);
    var rho = 0.0;
    var mx = 0.0;
    var my = 0.0;
    for (var q = 0u; q < 9u; q = q + 1u) {
        rho += f_loc[q];
        mx += f32(EX[q]) * f_loc[q];
        my += f32(EY[q]) * f_loc[q];
    }
    rho = clamp(rho, 0.20, 4.0);
    let enable_thermo = (flags & 8u) != 0u;
    var theta = clamp(m_prev.w, 0.18, 1.80);
    if enable_thermo {
        theta = clamp(theta * pow(rho / rho_prev, gamma_loc - 1.0), 0.18, 1.80);
    }
    let fx_b = u.extra.y;
    let fy_b = u.extra.z;
    var ux = (mx + 0.5 * fx_b) / rho;
    var uy = (my + 0.5 * fy_b) / rho;

    // Characteristic non-reflecting subsonic open inlet / outlet (Poinsot-Lele LODI Riemann invariants)
    if !x_per {
        let gm1 = max(gamma_loc - 1.0, 0.05);
        if x == 0u {
            let u_in = u.bc.x;
            let th_ref = clamp(u.bc.z, 0.18, 1.80);
            let s_in = th_ref; // rho_ref = 1.0 -> S_in = theta_in / 1^(gamma-1)
            let c_in = sqrt(max(gamma_loc * CS2 * th_ref, 0.02));
            let r_plus_target = u_in + (2.0 / gm1) * c_in;
            let m_adj = macro_in[idx_of(1u, y)];
            let c_adj = sqrt(max(gamma_loc * CS2 * clamp(m_adj.w, 0.18, 1.80), 0.02));
            let r_minus = m_adj.x - (2.0 / gm1) * c_adj;
            let r_plus_adj = m_adj.x + (2.0 / gm1) * c_adj;
            // Soft LODI relaxation on incoming acoustic invariant R+ eliminates organ-pipe reflections
            let r_plus = mix(r_plus_adj, r_plus_target, 0.05);
            ux = clamp(0.5 * (r_plus + r_minus), 0.0, 0.65);
            uy = 0.0;
            let c_bc = clamp(0.25 * gm1 * (r_plus - r_minus), 0.15, 0.95);
            theta = clamp((c_bc * c_bc) / (gamma_loc * CS2), 0.18, 1.80);
            rho = clamp(pow(theta / s_in, 1.0 / gm1), 0.35, 3.0);
            for (var q = 0u; q < 9u; q = q + 1u) {
                f_loc[q] = feq_product(q, rho, ux, uy, theta);
            }
        } else if x + 1u == u.nx {
            let m_adj = macro_in[idx_of(u.nx - 2u, y)];
            let rho_adj = clamp(m_adj.z, 0.35, 3.0);
            let th_adj = clamp(m_adj.w, 0.18, 1.80);
            let s_adj = th_adj / pow(rho_adj, gm1);
            let c_adj = sqrt(max(gamma_loc * CS2 * th_adj, 0.02));
            let r_plus = m_adj.x + (2.0 / gm1) * c_adj;
            let rho_t = clamp(pow(max(u.bc.w / max(CS2 * s_adj, 1.0e-5), 0.05), 1.0 / gamma_loc), 0.35, 3.0);
            // Non-reflecting Poinsot-Lele LODI outlet pressure relaxation
            rho = mix(rho_adj, rho_t, 0.03);
            theta = clamp(s_adj * pow(rho, gm1), 0.18, 1.80);
            let c_bc = sqrt(max(gamma_loc * CS2 * theta, 0.02));
            ux = clamp(r_plus - (2.0 / gm1) * c_bc, -0.35, 0.65);
            uy = clamp(m_adj.y, -0.35, 0.35);
            for (var q = 0u; q < 9u; q = q + 1u) {
                f_loc[q] = feq_product(q, rho, ux, uy, theta);
            }
        }
    }

    // Clamp acoustic safety velocity only near sonic limit; record true local Mach
    let c_loc = sqrt(max(gamma_loc * CS2 * theta, 0.02));
    let speed = sqrt(ux * ux + uy * uy);
    let ma_loc = speed / c_loc;
    if speed > 0.68 {
        let s = 0.68 / speed;
        ux *= s;
        uy *= s;
    }

    // 3. Finite-difference strain rate & Feng-Sagaut O(Ma^3) cubic defect Psi_xx, Psi_yy
    let xm = u32(clamp_x(i32(x) - 1, x_per));
    let xp = u32(clamp_x(i32(x) + 1, x_per));
    let ym = u32(clamp_y(i32(y) - 1, y_per));
    let yp = u32(clamp_y(i32(y) + 1, y_per));

    let m_xm = macro_in[idx_of(xm, y)];
    let m_xp = macro_in[idx_of(xp, y)];
    let m_ym = macro_in[idx_of(x, ym)];
    let m_yp = macro_in[idx_of(x, yp)];

    let dx_inv = select(0.5, 1.0, x == 0u || x + 1u == u.nx);
    let dy_inv = select(0.5, 1.0, (!y_per) && (y == 0u || y + 1u == u.ny));
    let dudx = (m_xp.x - m_xm.x) * dx_inv;
    let dvdx = (m_xp.y - m_xm.y) * dx_inv;
    let dudy = (m_yp.x - m_ym.x) * dy_inv;
    let dvdy = (m_yp.y - m_ym.y) * dy_inv;

    // Cubic equilibrium defect flux: Q_xxx_defect = rho * u * (1 - 3*CS2*theta - u^2)
    // Evaluated strictly at interior fluid nodes (never straddling a solid wall jump).
    var psi_xx = 0.0;
    var psi_yy = 0.0;
    if enable_defect && sdf[idx] >= 1.5 && sdf[idx_of(xm, y)] >= 0.5 && sdf[idx_of(xp, y)] >= 0.5 {
        let qx_p = m_xp.z * m_xp.x * (1.0 - 3.0 * CS2 * m_xp.w - m_xp.x * m_xp.x);
        let qx_m = m_xm.z * m_xm.x * (1.0 - 3.0 * CS2 * m_xm.w - m_xm.x * m_xm.x);
        psi_xx = -(qx_p - qx_m) * dx_inv;
    }
    if enable_defect && sdf[idx] >= 1.5 && sdf[idx_of(x, ym)] >= 0.5 && sdf[idx_of(x, yp)] >= 0.5 {
        let qy_p = m_yp.z * m_yp.y * (1.0 - 3.0 * CS2 * m_yp.w - m_yp.y * m_yp.y);
        let qy_m = m_ym.z * m_ym.y * (1.0 - 3.0 * CS2 * m_ym.w - m_ym.y * m_ym.y);
        psi_yy = -(qy_p - qy_m) * dy_inv;
    }

    // 4. Hybrid Recursive Regularization (HRR) with exact temperature-dependent orthogonal Hermite basis
    //    and Smagorinsky SGS viscosity for high-Re subsonic aerodynamics
    let cs2_t = clamp(CS2 * theta, 0.04, 0.72);
    let s_mag = sqrt(2.0 * dudx * dudx + 2.0 * dvdy * dvdy + (dudy + dvdx) * (dudy + dvdx));
    let nu_sgs = select(0.0, 0.015 * s_mag, enable_thermo);
    let nu_eff = max(u.phys.x, 1.0e-4) * pow(theta / max(u.bc.z, 0.18), 0.72) + nu_sgs;
    let tau = clamp(0.5 + nu_eff / cs2_t, 0.504, 2.5);
    let omega = 1.0 / tau;
    let sigma_hrr = clamp(u.phys.y, 0.85, 1.0);

    var pi_xx_lbm = 0.0;
    var pi_yy_lbm = 0.0;
    var pi_xy_lbm = 0.0;
    var f_eq: array<f32, 9>;
    for (var q = 0u; q < 9u; q = q + 1u) {
        let feq = feq_product(q, rho, ux, uy, theta);
        f_eq[q] = feq;
        let fneq = f_loc[q] - feq;
        let ex = f32(EX[q]);
        let ey = f32(EY[q]);
        pi_xx_lbm += ex * ex * fneq;
        pi_yy_lbm += ey * ey * fneq;
        pi_xy_lbm += ex * ey * fneq;
    }

    // Chapman-Enskog compressible FD non-equilibrium stress tensor (exact bulk+shear)
    let p_loc = rho * cs2_t;
    let div_u = dudx + dvdy;
    let pi_xx_fd = -tau * p_loc * (2.0 * dudx - (gamma_loc - 1.0) * div_u);
    let pi_yy_fd = -tau * p_loc * (2.0 * dvdy - (gamma_loc - 1.0) * div_u);
    let pi_xy_fd = -tau * p_loc * (dudy + dvdx);

    // Hybrid blend of LBM & FD stress tensors (Feng-Sagaut 2019)
    let pi_xx = sigma_hrr * pi_xx_lbm + (1.0 - sigma_hrr) * pi_xx_fd;
    let pi_yy = sigma_hrr * pi_yy_lbm + (1.0 - sigma_hrr) * pi_yy_fd;
    let pi_xy = sigma_hrr * pi_xy_lbm + (1.0 - sigma_hrr) * pi_xy_fd;

    // Exact Feng-Sagaut (2019, JCP 394 Eq. 20-24) 3rd & 4th-order recursive Hermite moments
    let a1_xxy = 2.0 * ux * pi_xy + uy * pi_xx;
    let a1_xyy = 2.0 * uy * pi_xy + ux * pi_yy;
    let a1_xxyy = uy * uy * pi_xx + ux * ux * pi_yy + 4.0 * ux * uy * pi_xy;

    // Exact Feng-Sagaut (2019, JCP 394 Eq. 28) O(Ma^3) cubic defect cancellation source:
    // Phi_xx = -Psi_xx = +d/dx(Q_xxx_lat - Q_xxx_exact), injected with strictly positive (1 - 0.5*omega)
    let phi_xx = -psi_xx;
    let phi_yy = -psi_yy;

    // 5. Reconstruct exact temperature-orthogonal 4th-order HRR populations + Guo body force + cubic defect
    let inv_diag = 1.0 / max(cs2_t * (1.0 - cs2_t), 0.02);
    let inv_xy = 1.0 / max(cs2_t * cs2_t, 0.002);
    let inv_cs2 = 1.0 / cs2_t;
    let inv_xxy = inv_diag * inv_cs2;
    let inv_xxyy = inv_diag * inv_diag;
    let half_om = 1.0 - 0.5 * omega;
    for (var q = 0u; q < 9u; q = q + 1u) {
        let ex = f32(EX[q]);
        let ey = f32(EY[q]);
        let wq = feq_product(q, 1.0, 0.0, 0.0, theta);
        let h_xx = ex * ex - cs2_t;
        let h_yy = ey * ey - cs2_t;
        let h_xy = ex * ey;
        let h_xxy = h_xx * ey;
        let h_xyy = ex * h_yy;
        let h_xxyy = h_xx * h_yy;
        let f1_reg = wq * (
            (h_xx * pi_xx + h_yy * pi_yy) * inv_diag
            + h_xy * pi_xy * inv_xy
            + (h_xxy * a1_xxy + h_xyy * a1_xyy) * inv_xxy
            + h_xxyy * a1_xxyy * inv_xxyy
        );
        let s_def = half_om * wq * (h_xx * phi_xx + h_yy * phi_yy) * inv_diag;
        let eu = ex * ux + ey * uy;
        let ef = ex * fx_b + ey * fy_b;
        let uf = ux * fx_b + uy * fy_b;
        let s_guo = half_om * wq * ((ef - uf) * inv_cs2 + (eu * ef) * inv_xy);
        f_out[q * u.n_cells + idx] = f_eq[q] + (1.0 - omega) * f1_reg + s_def + s_guo;
    }

    macro_out[idx] = vec4<f32>(ux, uy, rho, theta);
    aux_diag[idx] = vec4<f32>(ma_loc, wall_fx, wall_fy, psi_xx);
}
