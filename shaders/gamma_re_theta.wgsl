// GPU Transitional Turbulence Kernel: Sigma / Vreman SGS + DDES Shielding + Langtry-Menter gamma-Re_theta (v1.6)
// Transports intermittency gamma in [0, 1] and transition momentum-thickness Reynolds number Re_theta_t
// using strictly local vorticity Reynolds number Re_v = y^2 * |Omega| / nu, plus Sigma/Vreman/DDES SGS.
// Strictly 4 storage buffers (<= 8 WebGPU guaranteed minimum).

struct TransUniforms {
    nx: u32,
    ny: u32,
    nz: u32,
    n_cells: u32,
    // x = nu_lb, y = u_ref_lb, z = tu_pct (freestream turbulence intensity in %, e.g. 0.5..5.0), w = c_sgs
    phys: vec4<f32>,
    // x = sgs_mode (0=Sigma, 1=Vreman, 2=DDES), y = dt_sub (1.0), z = z_periodic (0/1), w = c_ddes (0.65)
    cfg: vec4<f32>,
};

@group(0) @binding(0) var<uniform> u: TransUniforms;
@group(0) @binding(1) var<storage, read> macro_field: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> sdf: array<f32>;
@group(0) @binding(3) var<storage, read> trans_in: array<vec4<f32>>;  // (gamma, re_theta_t, nu_t_eff, re_v_ratio)
@group(0) @binding(4) var<storage, read_write> trans_out: array<vec4<f32>>;

fn idx3(x: u32, y: u32, z: u32) -> u32 {
    return x + u.nx * (y + u.ny * z);
}

// Langtry-Menter (2009) empirical correlation Re_theta_t(Tu%) for zero pressure gradient
fn lm_re_theta_t_eq(tu_pct: f32) -> f32 {
    let tu = clamp(tu_pct, 0.027, 20.0);
    if tu <= 1.3 {
        return 1173.51 - 589.428 * tu + 0.2196 / (tu * tu);
    }
    return 331.50 * pow(max(tu - 0.5658, 0.01), -0.671);
}

// Vreman (2004, Phys. Fluids 16, 3670) eddy viscosity invariant sqrt(B_beta / alpha_ij*alpha_ij)
fn vreman_nu_t(g: mat3x3<f32>, c_v: f32) -> f32 {
    let a11 = g[0][0]; let a12 = g[1][0]; let a13 = g[2][0];
    let a21 = g[0][1]; let a22 = g[1][1]; let a23 = g[2][1];
    let a31 = g[0][2]; let a32 = g[1][2]; let a33 = g[2][2];
    let alpha2 = a11*a11 + a12*a12 + a13*a13 + a21*a21 + a22*a22 + a23*a23 + a31*a31 + a32*a32 + a33*a33;
    if alpha2 < 1.0e-18 {
        return 0.0;
    }
    let b11 = a11*a11 + a21*a21 + a31*a31;
    let b22 = a12*a12 + a22*a22 + a32*a32;
    let b33 = a13*a13 + a23*a23 + a33*a33;
    let b12 = a11*a12 + a21*a22 + a31*a32;
    let b13 = a11*a13 + a21*a23 + a31*a33;
    let b23 = a12*a13 + a22*a23 + a32*a33;
    let b_beta = max(b11*b22 - b12*b12 + b11*b33 - b13*b13 + b22*b33 - b23*b23, 0.0);
    return c_v * sqrt(b_beta / alpha2);
}

// Nicoud et al. (2011, Phys. Fluids 23, 085106) Sigma SGS model via 3x3 symmetric G = g^T g invariants
fn sigma_nu_t(g: mat3x3<f32>, c_sig: f32) -> f32 {
    let gt = transpose(g);
    let m = gt * g;
    let i1 = m[0][0] + m[1][1] + m[2][2];
    if i1 < 1.0e-18 {
        return 0.0;
    }
    let c00 = m[1][1] * m[2][2] - m[1][2] * m[2][1];
    let c11 = m[0][0] * m[2][2] - m[0][2] * m[2][0];
    let c22 = m[0][0] * m[1][1] - m[0][1] * m[1][0];
    let i2 = c00 + c11 + c22;
    let i3 = max(determinant(m), 0.0);
    // Analytic cubic eigenvalues of symmetric positive-semidefinite G (Smith 1961)
    let p1 = max(i1 * i1 / 9.0 - i2 / 3.0, 0.0);
    let p2 = i1 * i1 * i1 / 27.0 - i1 * i2 / 6.0 + 0.5 * i3;
    let sqrt_p1 = sqrt(p1);
    var phi = 0.0;
    if sqrt_p1 > 1.0e-12 {
        let arg = clamp(p2 / (p1 * sqrt_p1), -1.0, 1.0);
        phi = acos(arg) / 3.0;
    }
    let l1 = max(i1 / 3.0 + 2.0 * sqrt_p1 * cos(phi), 0.0);
    let l2 = max(i1 / 3.0 - 2.0 * sqrt_p1 * cos(phi + 1.04719755), 0.0);
    let l3 = max(i1 / 3.0 - 2.0 * sqrt_p1 * cos(phi - 1.04719755), 0.0);
    let s1 = sqrt(l1);
    let s2 = sqrt(l2);
    let s3 = sqrt(l3);
    if s1 < 1.0e-10 {
        return 0.0;
    }
    let d_sig = s3 * max(s1 - s2, 0.0) * max(s2 - s3, 0.0) / (s1 * s1);
    return (c_sig * c_sig) * d_sig;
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
    let d_wall = sdf[idx];
    if d_wall < 0.0 {
        trans_out[idx] = vec4<f32>(0.0, lm_re_theta_t_eq(u.phys.z), 0.0, 0.0);
        return;
    }

    let x = idx % u.nx;
    let tmp = idx / u.nx;
    let y = tmp % u.ny;
    let z = tmp / u.ny;
    let z_per = u.cfg.z > 0.5;

    let xm = select(x - 1u, 0u, x == 0u);
    let xp = select(x + 1u, u.nx - 1u, x + 1u == u.nx);
    let ym = select(y - 1u, 0u, y == 0u);
    let yp = select(y + 1u, u.ny - 1u, y + 1u == u.ny);
    let zm = select(select(z - 1u, 0u, z == 0u), (z + u.nz - 1u) % u.nz, z_per);
    let zp = select(select(z + 1u, u.nz - 1u, z + 1u == u.nz), (z + 1u) % u.nz, z_per);

    let m = macro_field[idx];
    let vel = m.xyz;
    let v_xm = macro_field[idx3(xm, y, z)].xyz;
    let v_xp = macro_field[idx3(xp, y, z)].xyz;
    let v_ym = macro_field[idx3(x, ym, z)].xyz;
    let v_yp = macro_field[idx3(x, yp, z)].xyz;
    let v_zm = macro_field[idx3(x, y, zm)].xyz;
    let v_zp = macro_field[idx3(x, y, zp)].xyz;

    let inv_dx = select(0.5, 1.0, x == 0u || x + 1u == u.nx);
    let inv_dy = select(0.5, 1.0, y == 0u || y + 1u == u.ny);
    let inv_dz = select(0.5, 1.0, (!z_per) && (z == 0u || z + 1u == u.nz));

    let dvdx = (v_xp - v_xm) * inv_dx;
    let dvdy = (v_yp - v_ym) * inv_dy;
    let dvdz = (v_zp - v_zm) * inv_dz;
    let g = mat3x3<f32>(dvdx, dvdy, dvdz);

    // Vorticity magnitude |Omega| and strain rate magnitude |S|
    let wx = dvdy.z - dvdz.y;
    let wy = dvdz.x - dvdx.z;
    let wz = dvdx.y - dvdy.x;
    let omega_mag = sqrt(wx * wx + wy * wy + wz * wz);
    let sxx = dvdx.x; let syy = dvdy.y; let szz = dvdz.z;
    let sxy = 0.5 * (dvdy.x + dvdx.y);
    let sxz = 0.5 * (dvdz.x + dvdx.z);
    let syz = 0.5 * (dvdz.y + dvdy.z);
    let s_mag = sqrt(2.0 * (sxx*sxx + syy*syy + szz*szz + 2.0*(sxy*sxy + sxz*sxz + syz*syz)));

    let nu = max(u.phys.x, 1.0e-6);
    let y_w = max(d_wall, 0.25);
    // Langtry-Menter local vorticity Reynolds number Re_v = y^2 * |Omega| / nu
    let re_v = y_w * y_w * omega_mag / nu;
    let st = trans_in[idx];
    let gamma_c = clamp(st.x, 0.0, 1.0);
    let re_th_c = max(st.y, 20.0);

    // Upwind advection + Laplacian diffusion for (gamma, Re_theta_t)
    let st_xm = trans_in[idx3(xm, y, z)];
    let st_xp = trans_in[idx3(xp, y, z)];
    let st_ym = trans_in[idx3(x, ym, z)];
    let st_yp = trans_in[idx3(x, yp, z)];
    let st_zm = trans_in[idx3(x, y, zm)];
    let st_zp = trans_in[idx3(x, y, zp)];

    let adv_g = max(vel.x, 0.0) * (gamma_c - st_xm.x) + min(vel.x, 0.0) * (st_xp.x - gamma_c)
              + max(vel.y, 0.0) * (gamma_c - st_ym.x) + min(vel.y, 0.0) * (st_yp.x - gamma_c)
              + max(vel.z, 0.0) * (gamma_c - st_zm.x) + min(vel.z, 0.0) * (st_zp.x - gamma_c);
    let lap_g = (st_xm.x + st_xp.x + st_ym.x + st_yp.x + st_zm.x + st_zp.x) - 6.0 * gamma_c;

    let adv_rt = max(vel.x, 0.0) * (re_th_c - st_xm.y) + min(vel.x, 0.0) * (st_xp.y - re_th_c)
               + max(vel.y, 0.0) * (re_th_c - st_ym.y) + min(vel.y, 0.0) * (st_yp.y - re_th_c)
               + max(vel.z, 0.0) * (re_th_c - st_zm.y) + min(vel.z, 0.0) * (st_zp.y - re_th_c);
    let lap_rt = (st_xm.y + st_xp.y + st_ym.y + st_yp.y + st_zm.y + st_zp.y) - 6.0 * re_th_c;

    // Critical momentum thickness Re_theta_c ~ 0.62 * Re_theta_t (Langtry-Menter 2009 Eq. 11)
    let re_theta_c = 0.62 * re_th_c;
    let re_v_ratio = re_v / max(2.193 * re_theta_c, 1.0);
    let f_onset1 = re_v_ratio;
    let f_onset2 = min(max(f_onset1, pow(f_onset1, 4.0)), 2.0);
    let f_onset = max(f_onset2 - 1.0, 0.0);

    // Separation-induced transition boost (captures laminar separation bubble reattachment!)
    let u_mag = length(vel);
    let is_sep = select(0.0, 1.0, vel.x < -0.02 * u.phys.y && y_w < 8.0);
    let gamma_sep = min(2.0 * max(re_v / max(3.235 * re_theta_c, 1.0) - 1.0, 0.0), 2.0) * is_sep;

    // Intermittency source P_gamma - E_gamma
    let p_gamma = 2.0 * s_mag * sqrt(max(gamma_c * f_onset, 0.0)) * (1.0 - gamma_c);
    let e_gamma = 0.06 * omega_mag * gamma_c * (1.0 - f_onset);

    let re_th_eq = lm_re_theta_t_eq(u.phys.z);
    let t_scale = 500.0 * nu / max(u_mag * u_mag, 1.0e-5);
    let p_theta = 0.03 * (re_th_eq - re_th_c) / max(t_scale, 2.0);

    let dt = clamp(u.cfg.y, 0.1, 1.0);
    var g_new = clamp(gamma_c + dt * (-adv_g + (nu + 0.02) * lap_g + p_gamma - e_gamma), 0.0, 1.0);
    var rt_new = clamp(re_th_c + dt * (-adv_rt + (2.0 * nu + 0.02) * lap_rt + p_theta), 20.0, 2500.0);
    if x == 0u {
        g_new = 0.05;
        rt_new = re_th_eq;
    }

    let gamma_eff = clamp(max(g_new, gamma_sep), 0.0, 1.0);

    // SGS eddy viscosity: mode 0 = Sigma (Nicoud 2011), 1 = Vreman (2004), 2 = DDES/IDDES shielded
    let sgs_mode = u32(u.cfg.x);
    let c_sgs = max(u.phys.w, 0.01);
    var nu_t_base = 0.0;
    if sgs_mode == 0u {
        nu_t_base = sigma_nu_t(g, c_sgs);
    } else if sgs_mode == 1u {
        nu_t_base = vreman_nu_t(g, c_sgs);
    } else {
        // DDES (Spalart et al. 2006) shielding function f_d = 1 - tanh((8 * r_d)^3)
        let nu_v = vreman_nu_t(g, c_sgs);
        let grad_mag = max(sqrt(s_mag * s_mag + omega_mag * omega_mag), 1.0e-7);
        let r_d = (nu + nu_v) / max(grad_mag * 0.41 * 0.41 * y_w * y_w, 1.0e-9);
        let f_d = 1.0 - tanh(pow(min(8.0 * r_d, 6.0), 3.0));
        let l_ddes = max(y_w - f_d * max(y_w - u.cfg.w, 0.0), 0.1);
        nu_t_base = min(nu_v * (l_ddes / y_w), 0.15);
    }

    let nu_t_eff = clamp(gamma_eff * nu_t_base, 0.0, 0.15);
    trans_out[idx] = vec4<f32>(g_new, rt_new, nu_t_eff, re_v_ratio);
}
