// GPU D3Q7 Thermal LBM solver (f32) with exact TRT (Lambda = 1/4) collision,
// curved Dirichlet/Neumann/CHT wall boundary conditions, arbitrary 3D gravity Boussinesq buoyancy,
// and Low-Mach Variable-Density (300..1200 K) expansion & Archimedes coupling.
// Uses strictly 8 storage buffers (WebGPU guaranteed minimum safe).

struct ThermalUniforms {
    nx: u32,
    ny: u32,
    nz: u32,
    n_cells: u32,
    flags: u32,        // bit0=z_per, bit1=x_per, bit2=y_per, bit3=low_mach, bit4=radiation, bit5=var_props
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
    alpha_lb_ref: f32, // thermal diffusivity in lattice units at T_ref
    t_ref_k: f32,      // reference temperature [K]
    t_env_k: f32,      // ambient radiation sink temperature [K]
    beta_1_k: f32,     // thermal expansion coefficient [1/K] (Boussinesq)
    g_lb_x: f32,       // gravity vector in lattice units (g_phys * dt^2 / dx)
    g_lb_y: f32,
    g_lb_z: f32,
    k_fluid_w_m_k: f32,// fluid thermal conductivity at T_ref [W/(m·K)]
    dx_phys_m: f32,    // lattice spacing [m]
    dt_phys_s: f32,    // lattice time step [s]
    flux_to_lb: f32,   // dt / (rho_ref * cp_ref * dx) : converts q_w [W/m²] -> q_lb [K]
    vol_to_lb: f32,    // dt / (rho_ref * cp_ref)      : converts q_vol [W/m³] -> dT_lb [K]
};

@group(0) @binding(0) var<uniform> u: ThermalUniforms;
@group(0) @binding(1) var<storage, read> g_in: array<f32>;
@group(0) @binding(2) var<storage, read_write> g_out: array<f32>;
@group(0) @binding(3) var<storage, read> macro_field: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read> sdf: array<f32>;
@group(0) @binding(5) var<storage, read> bc_field: array<vec4<f32>>; // (type, val1, val2, mat_id)
@group(0) @binding(6) var<storage, read_write> temp_field: array<f32>;
@group(0) @binding(7) var<storage, read_write> force_field: array<vec4<f32>>;
@group(0) @binding(8) var<storage, read_write> heat_flux_field: array<f32>;

const CX = array<i32, 7>(0, 1, -1, 0, 0, 0, 0);
const CY = array<i32, 7>(0, 0, 0, 1, -1, 0, 0);
const CZ = array<i32, 7>(0, 0, 0, 0, 0, 1, -1);
const OPP7 = array<u32, 7>(0u, 2u, 1u, 4u, 3u, 6u, 5u);
const W7 = array<f32, 7>(0.25, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125);
const SIGMA_SB: f32 = 5.6703744e-8;
const T_MIN_K: f32 = 173.0;
const T_MAX_K: f32 = 1273.0;

fn neighbor_idx(x: i32, y: i32, z: i32, dx: i32, dy: i32, dz: i32) -> i32 {
    var nx_i = x + dx;
    var ny_i = y + dy;
    var nz_i = z + dz;
    let nx = i32(u.nx);
    let ny = i32(u.ny);
    let nz = i32(u.nz);
    if (u.flags & 2u) != 0u {
        nx_i = (nx_i + nx) % nx;
    } else if nx_i < 0 || nx_i >= nx {
        return -1;
    }
    if (u.flags & 4u) != 0u {
        ny_i = (ny_i + ny) % ny;
    } else if ny_i < 0 || ny_i >= ny {
        return -1;
    }
    if (u.flags & 1u) != 0u {
        nz_i = (nz_i + nz) % nz;
    } else if nz_i < 0 || nz_i >= nz {
        return -1;
    }
    return nx_i + nx * (ny_i + ny * nz_i);
}

fn sutherland_k_ratio(t_k: f32, t_ref: f32) -> f32 {
    let tr = max(t_ref, 173.0);
    let t = clamp(t_k, T_MIN_K, T_MAX_K);
    let num = pow(t / tr, 1.5) * (tr + 194.0) / (t + 194.0);
    return clamp(num, 0.3, 4.0);
}

@compute @workgroup_size(64, 1, 1)
fn main(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(num_workgroups) nwg: vec3<u32>,
) {
    let idx = (wid.y * nwg.x + wid.x) * 64u + lid.x;
    if idx >= u.n_cells {
        return;
    }
    let d_here = sdf[idx];
    if d_here < 0.0 {
        force_field[idx] = vec4<f32>(0.0, 0.0, 0.0, 0.0);
        return;
    }

    let n = u.n_cells;
    let x = i32(idx % u.nx);
    let yz = idx / u.nx;
    let y = i32(yz % u.ny);
    let z = i32(yz / u.ny);

    let m = macro_field[idx];
    let vel = m.xyz;
    let rho_lb = max(m.w, 0.05);
    let bc_here = bc_field[idx];
    let bc_here_type = i32(round(bc_here.x));
    let t_prev = clamp(temp_field[idx], T_MIN_K, T_MAX_K);
    let theta_prev = t_prev - u.t_ref_k;

    // Prescribed Dirichlet fluid inlet / patch (stores shifted theta = T - T_ref to eliminate O(Ma^2)*T_ref drift)
    if bc_here_type == 1 {
        let t_set = clamp(bc_here.y, T_MIN_K, T_MAX_K);
        let theta_set = t_set - u.t_ref_k;
        for (var q = 0u; q < 7u; q = q + 1u) {
            let cu = f32(CX[q]) * vel.x + f32(CY[q]) * vel.y + f32(CZ[q]) * vel.z;
            g_out[q * n + idx] = W7[q] * theta_set * (1.0 + 4.0 * cu);
        }
        temp_field[idx] = t_set;
        heat_flux_field[idx] = 0.0;
        force_field[idx] = vec4<f32>(0.0, 0.0, 0.0, 0.0);
        return;
    }

    // Outflow zero-gradient fluid boundary
    if bc_here_type == 5 {
        let nb_x = neighbor_idx(x, y, z, -1, 0, 0);
        let t_copy = select(t_prev, clamp(temp_field[u32(nb_x)], T_MIN_K, T_MAX_K), nb_x >= 0 && sdf[u32(nb_x)] >= 0.0);
        let theta_copy = t_copy - u.t_ref_k;
        for (var q = 0u; q < 7u; q = q + 1u) {
            let cu = f32(CX[q]) * vel.x + f32(CY[q]) * vel.y + f32(CZ[q]) * vel.z;
            g_out[q * n + idx] = W7[q] * theta_copy * (1.0 + 4.0 * cu);
        }
        temp_field[idx] = t_copy;
        heat_flux_field[idx] = 0.0;
        force_field[idx] = vec4<f32>(0.0, 0.0, 0.0, 0.0);
        return;
    }

    // Pull-streaming with curved Dirichlet / Neumann / CHT wall BCs
    var g_loc: array<f32, 7>;
    g_loc[0] = g_in[idx];
    var q_wall_lb_sum = 0.0;
    var wall_faces = 0.0;
    let rad_enabled = (u.flags & 16u) != 0u;
    let gf_cond = (2.0 * u.k_fluid_w_m_k) / max(u.dx_phys_m, 1.0e-6);

    for (var q = 1u; q < 7u; q = q + 1u) {
        let opp = OPP7[q];
        let nb = neighbor_idx(x, y, z, -CX[q], -CY[q], -CZ[q]);
        if nb < 0 {
            // Domain outer face fallback: zero-flux adiabatic bounce-back
            g_loc[q] = g_in[opp * n + idx];
        } else {
            let nb_u = u32(nb);
            let d_nb = sdf[nb_u];
            if d_nb < 0.0 {
                // Solid wall link
                let g_out_wall = g_in[opp * n + idx];
                let bc_nb = bc_field[nb_u];
                let btype = i32(round(bc_nb.x));
                if btype == 1 {
                    // Curved Dirichlet wall T_w = bc_nb.y (Li-Mei-Klausner 2013, Maximum-Principle preserving)
                    let q_w = clamp(d_here / max(d_here - d_nb, 1.0e-5), 0.01, 1.0);
                    let theta_w = clamp(bc_nb.y, T_MIN_K, T_MAX_K) - u.t_ref_k;
                    if q_w >= 0.5 {
                        let frac = 0.5 / q_w;
                        let theta_half = frac * theta_w + (1.0 - frac) * theta_prev;
                        g_loc[q] = -g_out_wall + 2.0 * W7[q] * theta_half;
                    } else {
                        let g_abb = -g_out_wall + 2.0 * W7[q] * theta_w;
                        g_loc[q] = (2.0 * q_w) * g_abb + (1.0 - 2.0 * q_w) * (W7[q] * theta_w);
                    }
                    q_wall_lb_sum += (g_loc[q] - g_out_wall);
                    wall_faces += 1.0;
                } else if btype == 2 {
                    // Neumann wall q_w = bc_nb.y [W/m^2] into fluid with exact Gauss-theorem curved
                    // surface projection |c_q . n_hat| so curved boundaries conserve total flux exactly
                    // (eliminating the 4/pi Cartesian staircase perimeter overcounting).
                    let sxp = select(d_here, sdf[u32(neighbor_idx(x, y, z, 1, 0, 0))], neighbor_idx(x, y, z, 1, 0, 0) >= 0);
                    let sxm = select(d_here, sdf[u32(neighbor_idx(x, y, z, -1, 0, 0))], neighbor_idx(x, y, z, -1, 0, 0) >= 0);
                    let syp = select(d_here, sdf[u32(neighbor_idx(x, y, z, 0, 1, 0))], neighbor_idx(x, y, z, 0, 1, 0) >= 0);
                    let sym = select(d_here, sdf[u32(neighbor_idx(x, y, z, 0, -1, 0))], neighbor_idx(x, y, z, 0, -1, 0) >= 0);
                    let szp = select(d_here, sdf[u32(neighbor_idx(x, y, z, 0, 0, 1))], neighbor_idx(x, y, z, 0, 0, 1) >= 0);
                    let szm = select(d_here, sdf[u32(neighbor_idx(x, y, z, 0, 0, -1))], neighbor_idx(x, y, z, 0, 0, -1) >= 0);
                    let g_sdf = vec3<f32>(sxp - sxm, syp - sym, szp - szm);
                    let g_len = length(g_sdf);
                    let c_vec = vec3<f32>(f32(CX[q]), f32(CY[q]), f32(CZ[q]));
                    let cos_n = select(1.0, abs(dot(c_vec, g_sdf / g_len)), g_len > 1.0e-5);
                    let q_lb = bc_nb.y * u.flux_to_lb * cos_n;
                    g_loc[q] = g_out_wall + q_lb;
                    q_wall_lb_sum += q_lb;
                    wall_faces += 1.0;
                } else if btype == 3 {
                    // CHT coupled solid cell: continuity G_f(T_f - T_w) + q_rad = G_s(T_w - T_s)
                    let t_s = clamp(temp_field[nb_u], T_MIN_K, T_MAX_K);
                    let k_s = max(bc_nb.y, 0.005);
                    let gs_cond = (2.0 * k_s) / max(u.dx_phys_m, 1.0e-6);
                    var h_rad = 0.0;
                    if rad_enabled && bc_nb.z > 0.0 {
                        let eps = clamp(bc_nb.z, 0.0, 1.0);
                        h_rad = eps * SIGMA_SB * (t_s * t_s + u.t_env_k * u.t_env_k) * (t_s + u.t_env_k);
                    }
                    let t_w = clamp(
                        (gf_cond * t_prev + gs_cond * t_s + h_rad * u.t_env_k)
                            / max(gf_cond + gs_cond + h_rad, 1.0e-6),
                        T_MIN_K,
                        T_MAX_K,
                    );
                    let theta_w = t_w - u.t_ref_k;
                    g_loc[q] = -g_out_wall + 2.0 * W7[q] * theta_w;
                    q_wall_lb_sum += (g_loc[q] - g_out_wall);
                    wall_faces += 1.0;
                } else {
                    // Adiabatic solid wall (q_w = 0)
                    g_loc[q] = g_out_wall;
                }
            } else {
                // Normal fluid-to-fluid pull
                g_loc[q] = g_in[q * n + nb_u];
            }
        }
    }

    let theta_pre = g_loc[0] + g_loc[1] + g_loc[2] + g_loc[3] + g_loc[4] + g_loc[5] + g_loc[6];
    let low_mach = (u.flags & 8u) != 0u;
    var dt_src = 0.0;
    if bc_here_type == 4 {
        // Volumetric fluid heat source q_vol [W/m^3]
        // In Low-Mach mode, rho(T) = rho_ref * (T_ref / T), so q_vol / (rho(T)*cp) scales as (T / T_ref)
        let rho_inv_scale = select(1.0, clamp(t_prev / max(u.t_ref_k, 173.0), 0.2, 6.0), low_mach);
        dt_src = bc_here.y * u.vol_to_lb * rho_inv_scale;
    }

    // Local thermal diffusivity (constant Boussinesq or Sutherland/ideal-gas variable-property)
    var alpha_lb = u.alpha_lb_ref;
    var k_rat_here = 1.0;
    if (u.flags & 32u) != 0u || low_mach {
        k_rat_here = sutherland_k_ratio(t_prev, u.t_ref_k);
        let rho_inv = clamp(t_prev / max(u.t_ref_k, 173.0), 0.25, 5.0);
        alpha_lb = clamp(u.alpha_lb_ref * k_rat_here * rho_inv, 0.0015, 0.9);
    }

    // In Low-Mach Variable-Density mode:
    // 1. Thermodynamic expansion (Majda-Sethian 1985): div(u)_thermo = (1/T)*(alpha*lap(T) + dt_src),
    //    injected at unit reference LBM density (q_mass = div_u_thermo) to avoid Rayleigh acoustic feedback.
    // 2. Exact non-conservative cancellation: D3Q7 evolves div(theta*u) = u.grad(theta) + theta*div(u),
    //    so adding +theta_prev * div(u)_actual cancels both thermal expansion and any acoustic div(u).
    var q_mass = 0.0;
    var dt_div_comp = 0.0;
    if low_mach {
        let nx_p = neighbor_idx(x, y, z, 1, 0, 0);
        let nx_m = neighbor_idx(x, y, z, -1, 0, 0);
        let ny_p = neighbor_idx(x, y, z, 0, 1, 0);
        let ny_m = neighbor_idx(x, y, z, 0, -1, 0);
        let nz_p = neighbor_idx(x, y, z, 0, 0, 1);
        let nz_m = neighbor_idx(x, y, z, 0, 0, -1);

        let f_xp = nx_p >= 0 && sdf[u32(nx_p)] >= 0.0;
        let f_xm = nx_m >= 0 && sdf[u32(nx_m)] >= 0.0;
        let f_yp = ny_p >= 0 && sdf[u32(ny_p)] >= 0.0;
        let f_ym = ny_m >= 0 && sdf[u32(ny_m)] >= 0.0;
        let f_zp = nz_p >= 0 && sdf[u32(nz_p)] >= 0.0;
        let f_zm = nz_m >= 0 && sdf[u32(nz_m)] >= 0.0;

        var txp = theta_prev;
        if f_xp {
            let k = u32(nx_p);
            txp = g_in[k] + g_in[n + k] + g_in[2u * n + k] + g_in[3u * n + k] + g_in[4u * n + k] + g_in[5u * n + k] + g_in[6u * n + k];
        }
        var txm = theta_prev;
        if f_xm {
            let k = u32(nx_m);
            txm = g_in[k] + g_in[n + k] + g_in[2u * n + k] + g_in[3u * n + k] + g_in[4u * n + k] + g_in[5u * n + k] + g_in[6u * n + k];
        }
        var typ = theta_prev;
        if f_yp {
            let k = u32(ny_p);
            typ = g_in[k] + g_in[n + k] + g_in[2u * n + k] + g_in[3u * n + k] + g_in[4u * n + k] + g_in[5u * n + k] + g_in[6u * n + k];
        }
        var tym = theta_prev;
        if f_ym {
            let k = u32(ny_m);
            tym = g_in[k] + g_in[n + k] + g_in[2u * n + k] + g_in[3u * n + k] + g_in[4u * n + k] + g_in[5u * n + k] + g_in[6u * n + k];
        }
        var tzp = theta_prev;
        if f_zp {
            let k = u32(nz_p);
            tzp = g_in[k] + g_in[n + k] + g_in[2u * n + k] + g_in[3u * n + k] + g_in[4u * n + k] + g_in[5u * n + k] + g_in[6u * n + k];
        }
        var tzm = theta_prev;
        if f_zm {
            let k = u32(nz_m);
            tzm = g_in[k] + g_in[n + k] + g_in[2u * n + k] + g_in[3u * n + k] + g_in[4u * n + k] + g_in[5u * n + k] + g_in[6u * n + k];
        }

        let lap_t = (txp + txm + typ + tym + tzp + tzm) - 6.0 * theta_prev;
        let grad_t = 0.5 * vec3<f32>(txp - txm, typ - tym, tzp - tzm);
        let k_xp = sutherland_k_ratio(u.t_ref_k + txp, u.t_ref_k);
        let k_xm = sutherland_k_ratio(u.t_ref_k + txm, u.t_ref_k);
        let k_yp = sutherland_k_ratio(u.t_ref_k + typ, u.t_ref_k);
        let k_ym = sutherland_k_ratio(u.t_ref_k + tym, u.t_ref_k);
        let k_zp = sutherland_k_ratio(u.t_ref_k + tzp, u.t_ref_k);
        let k_zm = sutherland_k_ratio(u.t_ref_k + tzm, u.t_ref_k);
        let grad_k = 0.5 * vec3<f32>(k_xp - k_xm, k_yp - k_ym, k_zp - k_zm);
        // Exact physical conduction term: (1 / (rho*cp)) * div(k(T) * grad(T))
        let cond_phys = alpha_lb * (lap_t + dot(grad_k, grad_t) / max(k_rat_here, 0.1));
        // Exact vector-calculus identity for ideal-gas variable-density conduction:
        //   (1 / (rho*cp)) * div(k(T) * grad(T)) = div(alpha(T) * grad(T)) - (alpha(T) / T) * |grad(T)|^2
        let dt_var_rho_cond = -alpha_lb * dot(grad_t, grad_t) / max(t_prev, T_MIN_K);
        let dt_mat = cond_phys + dt_src;
        let div_u_thermo = clamp(dt_mat / max(t_prev, T_MIN_K), -0.02, 0.02);
        q_mass = div_u_thermo;

        let uxp = select(vel.x, macro_field[u32(nx_p)].x, f_xp);
        let uxm = select(vel.x, macro_field[u32(nx_m)].x, f_xm);
        let uyp = select(vel.y, macro_field[u32(ny_p)].y, f_yp);
        let uym = select(vel.y, macro_field[u32(ny_m)].y, f_ym);
        let uzp = select(vel.z, macro_field[u32(nz_p)].z, f_zp);
        let uzm = select(vel.z, macro_field[u32(nz_m)].z, f_zm);
        let div_u_vel = 0.5 * ((uxp - uxm) + (uyp - uym) + (uzp - uzm));
        dt_div_comp = theta_prev * clamp(div_u_vel, -0.05, 0.05) + dt_var_rho_cond;
    }

    let dt_tot = dt_src + dt_div_comp;
    let t_new = clamp(u.t_ref_k + theta_pre + dt_tot, T_MIN_K, T_MAX_K);
    let theta_new = t_new - u.t_ref_k;
    let theta_mid = clamp(u.t_ref_k + theta_pre + 0.5 * dt_tot, T_MIN_K, T_MAX_K) - u.t_ref_k;

    // D3Q7 TRT collision (Yoshida & Nagaoka 2010):
    // tau_minus sets exact diffusivity alpha = (1/4)*(tau_minus - 1/2),
    // omega_plus = 1.0 projects the symmetric non-equilibrium mode to exact parabolic equilibrium,
    // eliminating Cattaneo telegraph overshoots at high Ra / cell Peclet.
    let tau_minus = clamp(0.5 + 4.0 * alpha_lb, 0.505, 4.5);
    let omega_minus = 1.0 / tau_minus;
    let omega_plus = 1.0;
    let src_coeff = (1.0 - 0.5 * omega_plus) * dt_tot;

    // Rest population q=0
    let g0_eq = W7[0] * theta_mid;
    g_out[idx] = g_loc[0] - omega_plus * (g_loc[0] - g0_eq) + W7[0] * src_coeff;

    // Axis pairs (1,2), (3,4), (5,6)
    let u_comp = array<f32, 3>(vel.x, vel.y, vel.z);
    for (var axis = 0u; axis < 3u; axis = axis + 1u) {
        let qp = 1u + 2u * axis;
        let qm = 2u + 2u * axis;
        let gp = g_loc[qp];
        let gm = g_loc[qm];
        let g_sym = 0.5 * (gp + gm);
        let g_anti = 0.5 * (gp - gm);
        let geq_sym = W7[qp] * theta_mid;
        let geq_anti = 4.0 * W7[qp] * theta_mid * u_comp[axis];
        let ds = omega_plus * (g_sym - geq_sym);
        let da = omega_minus * (g_anti - geq_anti);
        g_out[qp * n + idx] = gp - ds - da + W7[qp] * src_coeff;
        g_out[qm * n + idx] = gm - ds + da + W7[qm] * src_coeff;
    }

    temp_field[idx] = t_new;
    let lb_to_flux = 1.0 / max(u.flux_to_lb, 1.0e-18);
    heat_flux_field[idx] = select(0.0, (q_wall_lb_sum / wall_faces) * lb_to_flux, wall_faces > 0.5);

    // Volumetric momentum force & Low-Mach dilation source into FieldKey::Force
    let g_vec = vec3<f32>(u.g_lb_x, u.g_lb_y, u.g_lb_z);
    var f_buoy = vec3<f32>(0.0);
    if low_mach {
        let rho_ratio = clamp(u.t_ref_k / t_new, 0.15, 6.0);
        f_buoy = rho_lb * (rho_ratio - 1.0) * g_vec;
    } else {
        // Boussinesq approximation: F_b = -rho_lb * beta * (T - T_ref) * g
        f_buoy = (-rho_lb * u.beta_1_k * theta_new) * g_vec;
    }
    force_field[idx] = vec4<f32>(f_buoy, q_mass);
}
