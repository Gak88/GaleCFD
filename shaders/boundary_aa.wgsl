// Race-free 2nd-order Quadratic Bouzidi (2001) + MEM force reduction over sparse solid-fluid links (f32 AA-pattern).

struct AaUniforms {
    nx: u32,
    ny: u32,
    nz: u32,
    n_cells: u32,
    step: u32,
    ramp_start_step: u32,
    ramp_steps: u32,
    flags: u32,
    num_active_tiles: u32,
    num_boundary_links: u32,
    num_boundary_wgs: u32,
    body_filter_id: u32,
    u_lb: f32,
    u_prev_lb: f32,
    tau_0: f32,
    smagorinsky_cs: f32,
    force_x: f32,
    force_y: f32,
    force_z: f32,
    _pad_f0: f32,
    bottom_ux: f32,
    bottom_uy: f32,
    bottom_uz: f32,
    _pad_f1: f32,
    top_ux: f32,
    top_uy: f32,
    top_uz: f32,
    _pad_f2: f32,
};

struct BoundaryLink {
    fluid_idx: u32,
    solid_idx: u32,
    ff_idx: u32,
    fff_idx: u32,
    q: u32,
    opp_q: u32,
    qw: f32,
    body_id: u32,
    nx_w: f32,
    ny_w: f32,
    nz_w: f32,
    link_flags: u32,
};

struct PartialReduce {
    fx: f32,
    fy: f32,
    fz: f32,
    mass: f32,
    fluid_count: u32,
    bad_count: u32,
    fan_rho_sum: f32,
    fan_u_sum: f32,
    fan_cell_count: u32,
    amb_rho_sum: f32,
    amb_cell_count: u32,
    peak_u_lb: f32,
    jet_u_sum: f32,
    jet_cell_count: u32,
    _pad0: u32,
    _pad1: u32,
    mx: f32,
    my: f32,
    mz: f32,
    _pad_m: f32,
};

@group(0) @binding(0) var<uniform> u: AaUniforms;
@group(0) @binding(1) var<storage, read_write> f_buf_a: array<f32>;
@group(0) @binding(2) var<storage, read> links: array<BoundaryLink>;
@group(0) @binding(3) var<storage, read_write> bouzidi_vals: array<f32>;
@group(0) @binding(4) var<storage, read_write> partial_reduce: array<PartialReduce>;
@group(0) @binding(5) var<storage, read_write> f_buf_b: array<f32>;
@group(0) @binding(6) var<storage, read> vel_in: array<vec4<f32>>;
@group(0) @binding(7) var<storage, read> sdf: array<f32>;

fn unpack_vel(idx: u32) -> vec3<f32> {
    return vel_in[idx].xyz;
}

fn unpack_drho(idx: u32) -> f32 {
    return vel_in[idx].w;
}

fn wrap_i(c_in: i32, dim: i32, periodic: bool) -> i32 {
    var c = c_in;
    if periodic {
        if c < 0 { c = c + dim; } else if c >= dim { c = c - dim; }
    }
    return clamp(c, 0, dim - 1);
}

fn sample_vel_trilinear(p: vec3<f32>) -> vec4<f32> {
    let nxi = i32(u.nx);
    let nyi = i32(u.ny);
    let nzi = i32(u.nz);
    let px = clamp(p.x, 0.0, f32(nxi - 1));
    let py = clamp(p.y, 0.0, f32(nyi - 1));
    let z_per = (u.flags & 1u) != 0u;
    let pz = select(clamp(p.z, 0.0, f32(nzi - 1)), p.z, z_per);

    let x0_f = floor(px);
    let y0_f = floor(py);
    let z0_f = floor(pz);
    let tx = px - x0_f;
    let ty = py - y0_f;
    let tz = pz - z0_f;

    let x0_r = i32(x0_f);
    let y0_r = i32(y0_f);
    let z0_r = i32(z0_f);
    let x_per = (u.flags & 2u) != 0u;
    let y_per = (u.flags & 4u) != 0u;

    let xs = array<i32, 2>(wrap_i(x0_r, nxi, x_per), wrap_i(x0_r + 1, nxi, x_per));
    let ys = array<i32, 2>(wrap_i(y0_r, nyi, y_per), wrap_i(y0_r + 1, nyi, y_per));
    let zs = array<i32, 2>(wrap_i(z0_r, nzi, z_per), wrap_i(z0_r + 1, nzi, z_per));
    let wx = array<f32, 2>(1.0 - tx, tx);
    let wy = array<f32, 2>(1.0 - ty, ty);
    let wz = array<f32, 2>(1.0 - tz, tz);

    var u_acc = vec3<f32>(0.0);
    var w_sum = 0.0;
    let sy = u.nx;
    let sz = u.nx * u.ny;
    for (var dz = 0u; dz < 2u; dz = dz + 1u) {
        for (var dy = 0u; dy < 2u; dy = dy + 1u) {
            for (var dx = 0u; dx < 2u; dx = dx + 1u) {
                let c_idx = u32(xs[dx]) + sy * u32(ys[dy]) + sz * u32(zs[dz]);
                if sdf[c_idx] >= 0.0 {
                    let w = wx[dx] * wy[dy] * wz[dz];
                    u_acc = u_acc + w * unpack_vel(c_idx);
                    w_sum = w_sum + w;
                }
            }
        }
    }
    return vec4<f32>(u_acc, w_sum);
}

fn sample_drho_trilinear(p: vec3<f32>) -> vec2<f32> {
    let nxi = i32(u.nx);
    let nyi = i32(u.ny);
    let nzi = i32(u.nz);
    let px = clamp(p.x, 0.0, f32(nxi - 1));
    let py = clamp(p.y, 0.0, f32(nyi - 1));
    let z_per = (u.flags & 1u) != 0u;
    let pz = select(clamp(p.z, 0.0, f32(nzi - 1)), p.z, z_per);

    let x0_f = floor(px);
    let y0_f = floor(py);
    let z0_f = floor(pz);
    let tx = px - x0_f;
    let ty = py - y0_f;
    let tz = pz - z0_f;

    let x0_r = i32(x0_f);
    let y0_r = i32(y0_f);
    let z0_r = i32(z0_f);
    let x_per = (u.flags & 2u) != 0u;
    let y_per = (u.flags & 4u) != 0u;

    let xs = array<i32, 2>(wrap_i(x0_r, nxi, x_per), wrap_i(x0_r + 1, nxi, x_per));
    let ys = array<i32, 2>(wrap_i(y0_r, nyi, y_per), wrap_i(y0_r + 1, nyi, y_per));
    let zs = array<i32, 2>(wrap_i(z0_r, nzi, z_per), wrap_i(z0_r + 1, nzi, z_per));
    let wx = array<f32, 2>(1.0 - tx, tx);
    let wy = array<f32, 2>(1.0 - ty, ty);
    let wz = array<f32, 2>(1.0 - tz, tz);

    var dr_acc = 0.0;
    var w_sum = 0.0;
    let sy = u.nx;
    let sz = u.nx * u.ny;
    for (var dz = 0u; dz < 2u; dz = dz + 1u) {
        for (var dy = 0u; dy < 2u; dy = dy + 1u) {
            for (var dx = 0u; dx < 2u; dx = dx + 1u) {
                let c_idx = u32(xs[dx]) + sy * u32(ys[dy]) + sz * u32(zs[dz]);
                if sdf[c_idx] >= 0.0 {
                    let w = wx[dx] * wy[dy] * wz[dz];
                    dr_acc = dr_acc + w * unpack_drho(c_idx);
                    w_sum = w_sum + w;
                }
            }
        }
    }
    return vec2<f32>(dr_acc, w_sum);
}

fn read_slot(q: u32, cell: u32) -> f32 {
    if q < 10u {
        return f_buf_a[q * u.n_cells + cell];
    }
    return f_buf_b[(q - 10u) * u.n_cells + cell];
}

fn write_slot(q: u32, cell: u32, val: f32) {
    if q < 10u {
        f_buf_a[q * u.n_cells + cell] = val;
    } else {
        f_buf_b[(q - 10u) * u.n_cells + cell] = val;
    }
}

const EX = array<i32, 19>(0, 1, -1, 0, 0, 0, 0, 1, -1, 1, -1, 1, -1, 1, -1, 0, 0, 0, 0);
const EY = array<i32, 19>(0, 0, 0, 1, -1, 0, 0, 1, 1, -1, -1, 0, 0, 0, 0, 1, -1, 1, -1);
const EZ = array<i32, 19>(0, 0, 0, 0, 0, 1, -1, 0, 0, 0, 0, 1, 1, -1, -1, 1, 1, -1, -1);
const W = array<f32, 19>(
    0.3333333333,
    0.0555555556, 0.0555555556, 0.0555555556, 0.0555555556, 0.0555555556, 0.0555555556,
    0.0277777778, 0.0277777778, 0.0277777778, 0.0277777778,
    0.0277777778, 0.0277777778, 0.0277777778, 0.0277777778,
    0.0277777778, 0.0277777778, 0.0277777778, 0.0277777778
);

var<workgroup> wg_fx: array<f32, 64>;
var<workgroup> wg_fy: array<f32, 64>;
var<workgroup> wg_fz: array<f32, 64>;
var<workgroup> wg_mx: array<f32, 64>;
var<workgroup> wg_my: array<f32, 64>;
var<workgroup> wg_mz: array<f32, 64>;

struct WmlesWallState {
    u_slip: vec3<f32>,
    n_w: vec3<f32>,
    u_ex_hat: vec3<f32>,
    u_tau: f32,
    alpha: f32,
};

fn compute_wmles_slip(link: BoundaryLink) -> WmlesWallState {
    let fluid_idx = link.fluid_idx;
    let q = link.q;
    let nx = u.nx;
    let ny = u.ny;
    let nz = u.nz;
    let sy = nx;
    let sz = nx * ny;
    let x = fluid_idx % nx;
    let tmp = fluid_idx / nx;
    let y = tmp % ny;
    let z = tmp / ny;
    let c_len = length(vec3<f32>(f32(EX[q]), f32(EY[q]), f32(EZ[q])));
    let d_here = select(
        max(sdf[fluid_idx], 0.0),
        clamp(link.qw * c_len, 0.02, 1.415),
        (link.link_flags & 2u) != 0u,
    );

    var n_w = vec3<f32>(link.nx_w, link.ny_w, link.nz_w);
    if (link.link_flags & 1u) != 0u && length(n_w) > 0.5 {
        n_w = normalize(n_w);
    } else {
        var grad_d = vec3<f32>(0.0);
        if x > 0u && x + 1u < nx {
            grad_d.x = 0.5 * (sdf[fluid_idx + 1u] - sdf[fluid_idx - 1u]);
        } else if (u.flags & 2u) != 0u {
            let xp_i = select(fluid_idx + 1u, sy * y + sz * z, x + 1u >= nx);
            let xm_i = select(fluid_idx - 1u, (nx - 1u) + sy * y + sz * z, x == 0u);
            grad_d.x = 0.5 * (sdf[xp_i] - sdf[xm_i]);
        } else if x + 1u < nx {
            grad_d.x = sdf[fluid_idx + 1u] - sdf[fluid_idx];
        } else if x > 0u {
            grad_d.x = sdf[fluid_idx] - sdf[fluid_idx - 1u];
        }

        if y > 0u && y + 1u < ny {
            grad_d.y = 0.5 * (sdf[fluid_idx + sy] - sdf[fluid_idx - sy]);
        } else if y + 1u < ny {
            grad_d.y = sdf[fluid_idx + sy] - sdf[fluid_idx];
        } else if y > 0u {
            grad_d.y = sdf[fluid_idx] - sdf[fluid_idx - sy];
        }

        if z > 0u && z + 1u < nz {
            grad_d.z = 0.5 * (sdf[fluid_idx + sz] - sdf[fluid_idx - sz]);
        } else if (u.flags & 1u) != 0u {
            let zp_i = select(fluid_idx + sz, x + sy * y, z + 1u >= nz);
            let zm_i = select(fluid_idx - sz, x + sy * y + sz * (nz - 1u), z == 0u);
            grad_d.z = 0.5 * (sdf[zp_i] - sdf[zm_i]);
        } else if z + 1u < nz {
            grad_d.z = sdf[fluid_idx + sz] - sdf[fluid_idx];
        } else if z > 0u {
            grad_d.z = sdf[fluid_idx] - sdf[fluid_idx - sz];
        }

        let g_len = length(grad_d);
        let n_fallback = normalize(vec3<f32>(f32(EX[q]), f32(EY[q]), f32(EZ[q])));
        n_w = select(n_fallback, grad_d / max(g_len, 1.0e-5), g_len > 1.0e-4);
    }

    let step_n = max(2.0 - d_here, 1.0);
    var y_ex = d_here + step_n;
    let p_ex = vec3<f32>(f32(x), f32(y), f32(z)) + step_n * n_w;
    let s_ex = sample_vel_trilinear(p_ex);
    var u_ex = vec3<f32>(0.0);
    if s_ex.w > 1.0e-4 {
        u_ex = s_ex.xyz / s_ex.w;
    } else {
        u_ex = unpack_vel(fluid_idx);
        y_ex = max(d_here, 0.5);
    }

    let u_ex_tan_vec = u_ex - dot(u_ex, n_w) * n_w;
    let u_tan = length(u_ex_tan_vec);
    if u_tan <= 1.0e-5 {
        return WmlesWallState(vec3<f32>(0.0), n_w, vec3<f32>(0.0), 0.0, 0.0);
    }

    let nu0 = max((u.tau_0 - 0.5) * 0.3333333333, 1.0e-8);
    let kappa = 0.41;
    let e_kb = 0.1185999; // exp(-0.41 * 5.2)
    var u_tau = max(sqrt(u_tan * nu0 / y_ex), 0.045 * u_tan);
    for (var it = 0u; it < 5u; it = it + 1u) {
        let u_plus = min(u_tan / max(u_tau, 1.0e-7), 45.0);
        let y_plus = u_tau * y_ex / nu0;
        let ku = kappa * u_plus;
        let e_ku = exp(ku);
        let poly = 1.0 + ku + 0.5 * ku * ku + 0.16666667 * ku * ku * ku;
        let f_v = u_plus + e_kb * (e_ku - poly) - y_plus;
        let df_du = 1.0 + e_kb * kappa * (e_ku - 1.0 - ku - 0.5 * ku * ku);
        let df_dt = -df_du * (u_plus / max(u_tau, 1.0e-7)) - y_ex / nu0;
        if abs(df_dt) > 1.0e-12 {
            u_tau = max(u_tau - f_v / df_dt, 1.0e-7);
        }
    }

    let y_plus_ex = u_tau * y_ex / nu0;
    if y_plus_ex <= 11.63 {
        return WmlesWallState(vec3<f32>(0.0), n_w, vec3<f32>(0.0), u_tau, 0.0);
    }

    // Smooth C1 ramp from the viscous sublayer cutoff (y_ex+ = 11.63) to full log-layer (y_ex+ = 30.0)
    let t = clamp((y_plus_ex - 11.63) / (30.0 - 11.63), 0.0, 1.0);
    let w_wm = t * t * (3.0 - 2.0 * t);

    // Evaluate Reichardt (1951) law of the wall and its exact analytical tangent intercept
    // u_slip+(y_ref+) = u+(y_ref+) - y_ref+ * (du+/dy+)(y_ref+) at the fixed cell-1 outer
    // height y_ref = 1.0 (midpoint of y_ex = 2.0) so wall slip is 100% grid-shift invariant.
    let y_ref_plus = u_tau * 1.0 / nu0;
    let e1 = exp(-y_ref_plus / 11.0);
    let e2 = exp(-0.33 * y_ref_plus);
    let u_ref_plus = (1.0 / kappa) * log(1.0 + kappa * y_ref_plus)
        + 7.8 * (1.0 - e1 - (y_ref_plus / 11.0) * e2);
    let du_ref_plus = 1.0 / (1.0 + kappa * y_ref_plus)
        + 7.8 * ((1.0 / 11.0) * e1 - (1.0 / 11.0) * e2 + (0.33 * y_ref_plus / 11.0) * e2);
    let u_slip_ref = u_tau * max(u_ref_plus - y_ref_plus * du_ref_plus, 0.0);

    let u_ex_hat = u_ex_tan_vec / u_tan;
    let u_slip_eq = min(u_slip_ref, 0.85 * u_tan);

    // Non-equilibrium streamwise pressure-gradient correction using the exact Duprat et al. (2011)
    // pressure-gradient velocity scale u_p = (nu_0 * |dp/ds|)^(1/3) (grid-height independent):
    // Under zero/favorable PG (dp/ds <= 0), apg_factor = 1.0 identically.
    // Under strong adverse PG approaching separation (u_p >= u_tau), apg_factor = u_tau^2 / (u_tau^2 + u_p^2)
    // smoothly relaxes both u_slip and alpha toward exact no-slip MEM without perturbing attached airfoils.
    let s_dr_p = sample_drho_trilinear(p_ex + u_ex_hat);
    let s_dr_m = sample_drho_trilinear(p_ex - u_ex_hat);
    var u_tau_eff = u_tau;
    var apg_factor = 1.0;
    if s_dr_p.y > 0.25 && s_dr_m.y > 0.25 {
        let dp_ds = (1.0 / 6.0) * (s_dr_p.x / s_dr_p.y - s_dr_m.x / s_dr_m.y);
        if dp_ds > 0.0 {
            let u_p = pow(nu0 * dp_ds, 0.33333334);
            let u_tau2 = u_tau * u_tau;
            let u_p2 = u_p * u_p;
            apg_factor = clamp(u_tau2 / max(u_tau2 + u_p2, 1.0e-12), 0.15, 1.0);
            u_tau_eff = u_tau * sqrt(apg_factor);
        }
    }

    let u_slip_target = u_slip_eq * apg_factor;

    // Smooth shear-preserving passive-wall separation guard (grid-shift invariant, zero ratchet):
    // Along an attached linear/concave-down profile from u_slip_target at y=0 to u_tan at y=y_ex,
    // cell 1 satisfies u1_proj >= u_slip_target + (d_here / y_ex) * (u_tan - u_slip_target), so
    // u_passive >= u_slip_target identically for all d_here ∈ [0, 1]. Under adverse pressure
    // gradient, u_passive enforces non-zero physical wall drag (never free-slip or forward thrust)
    // and collapses smoothly to no-slip (0) prior to flow reversal.
    let u1 = unpack_vel(fluid_idx);
    let u1_tan_vec = u1 - dot(u1, n_w) * n_w;
    let u1_tan = length(u1_tan_vec);
    let u1_proj = dot(u1_tan_vec, u_ex_hat);
    let align_cos = u1_proj / max(u1_tan, 1.0e-8);
    let w_align = smoothstep(0.0, 0.5, align_cos);
    let shear_drop = (min(d_here, y_ex) / max(y_ex, 0.5)) * max(u_tan - u_slip_eq, 0.0);
    let u_passive = max(u1_proj - shear_drop, 0.0);

    let u_slip_mag = min(w_wm * w_align * min(u_slip_target, u_passive), 0.15);
    let alpha = clamp(u_slip_mag / max(u_slip_eq, 1.0e-8), 0.0, 1.0);
    return WmlesWallState(u_ex_hat * u_slip_mag, n_w, u_ex_hat, u_tau_eff, alpha);
}

@compute @workgroup_size(64, 1, 1)
fn boundary_pre_main(
    @builtin(local_invocation_index) lid: u32,
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(num_workgroups) nwg: vec3<u32>,
) {
    let wg_linear = wid.x + wid.y * nwg.x;
    let id = wg_linear * 64u + lid;
    let collect_forces = (u.flags & 128u) != 0u;

    var fx = 0.0;
    var fy = 0.0;
    var fz = 0.0;
    var mx = 0.0;
    var my = 0.0;
    var mz = 0.0;

    if id < u.num_boundary_links {
        let link = links[id];
        let n = u.n_cells;
        let parity = (u.flags >> 15u) & 1u;
        let has_ff = link.ff_idx != 0xffffffffu;
        let has_fff = link.fff_idx != 0xffffffffu;

        var f_out_x = 0.0;
        var f_out_ff = 0.0;
        var f_out_fff = 0.0;
        var f_in_x = 0.0;
        var f_in_ff = 0.0;

        if parity == 0u {
            f_out_x = read_slot(link.opp_q, link.solid_idx);
            f_out_ff = read_slot(link.opp_q, link.fluid_idx);
            if has_ff {
                f_out_fff = read_slot(link.opp_q, link.ff_idx);
                f_in_x = read_slot(link.q, link.ff_idx);
                if has_fff {
                    f_in_ff = read_slot(link.q, link.fff_idx);
                }
            }
        } else {
            f_out_x = read_slot(link.q, link.fluid_idx);
            f_in_x = read_slot(link.opp_q, link.fluid_idx);
            if has_ff {
                f_out_ff = read_slot(link.q, link.ff_idx);
                f_in_ff = read_slot(link.opp_q, link.ff_idx);
                if has_fff {
                    f_out_fff = read_slot(link.q, link.fff_idx);
                }
            }
        }

        let wq = W[link.q];
        let c_vec = vec3<f32>(f32(EX[link.q]), f32(EY[link.q]), f32(EZ[link.q]));
        var wmles = WmlesWallState(vec3<f32>(0.0), vec3<f32>(0.0), vec3<f32>(0.0), 0.0, 0.0);
        var delta_u = 0.0;
        if ((u.flags >> 12u) & 3u) == 3u && (u.flags & 16384u) != 0u {
            wmles = compute_wmles_slip(link);
            delta_u = 6.0 * wq * dot(c_vec, wmles.u_slip);
        }

        var f_in = f_out_x + delta_u;
        if (u.flags & 8u) != 0u && has_ff {
            let qw = link.qw;
            if qw < 0.5 {
                let f_lin = 2.0 * qw * f_out_x + (1.0 - 2.0 * qw) * f_out_ff;
                if (u.flags & 16u) != 0u && has_fff && qw >= 0.05 {
                    let f_quad = qw * (2.0 * qw + 1.0) * f_out_x
                        + (1.0 + 2.0 * qw) * (1.0 - 2.0 * qw) * f_out_ff
                        - qw * (1.0 - 2.0 * qw) * f_out_fff;
                    let lo = min(f_out_x, min(f_out_ff, f_out_fff));
                    let hi = max(f_out_x, max(f_out_ff, f_out_fff));
                    let pad = 0.10 * (hi - lo);
                    f_in = clamp(f_quad, lo - pad, hi + pad) + delta_u;
                } else {
                    f_in = f_lin + delta_u;
                }
            } else {
                let f_out_mov = f_out_x + delta_u;
                let inv_2q = 0.5 / qw;
                let f_lin = inv_2q * f_out_mov + (1.0 - inv_2q) * f_in_x;
                if (u.flags & 16u) != 0u && has_fff && qw >= 0.05 {
                    let f_quad = f_out_mov / (qw * (2.0 * qw + 1.0))
                        + ((2.0 * qw - 1.0) / qw) * f_in_x
                        - ((2.0 * qw - 1.0) / (2.0 * qw + 1.0)) * f_in_ff;
                    let lo = min(f_out_mov, min(f_in_x, f_in_ff));
                    let hi = max(f_out_mov, max(f_in_x, f_in_ff));
                    let pad = 0.10 * (hi - lo);
                    f_in = clamp(f_quad, lo - pad, hi + pad);
                } else {
                    f_in = f_lin;
                }
            }
            f_in = max(f_in, 0.0);
        } else {
            f_in = max(f_in, 0.0);
        }

        bouzidi_vals[id] = f_in;

        let include_body = (u.body_filter_id == 0u) || (link.body_id == u.body_filter_id);
        if collect_forces && include_body {
            let imp = -((f_out_x - wq) + (f_in - wq));
            let f_mem = imp * c_vec;
            if wmles.alpha > 0.0 {
                // Separate normal pressure force and replace slipped-wall tangential MEM with
                // physical Spalding turbulent wall shear stress tau_w = rho_0 * u_tau^2 using
                // exact D3Q19 second-moment isotropic link surface weight 6 * w_q * max(c_q . n_w, 0).
                let fn_vec = dot(f_mem, wmles.n_w) * wmles.n_w;
                let ft_mem = f_mem - fn_vec;
                let area_q = 6.0 * wq * max(dot(c_vec, wmles.n_w), 0.0);
                let ft_wm = (wmles.u_tau * wmles.u_tau * area_q) * wmles.u_ex_hat;
                let f_link = fn_vec + mix(ft_mem, ft_wm, wmles.alpha);
                fx = f_link.x;
                fy = f_link.y;
                fz = f_link.z;
            } else {
                fx = f_mem.x;
                fy = f_mem.y;
                fz = f_mem.z;
            }
            // Exact sub-voxel Bouzidi wall point lever arm relative to domain center (0.5*nx, 0.5*ny, 0.5*nz)
            let xf = f32(link.fluid_idx % u.nx);
            let yz_f = link.fluid_idx / u.nx;
            let yf = f32(yz_f % u.ny);
            let zf = f32(yz_f / u.ny);
            let r_w = vec3<f32>(xf, yf, zf) - link.qw * c_vec
                - vec3<f32>(0.5 * f32(u.nx), 0.5 * f32(u.ny), 0.5 * f32(u.nz));
            let m_link = cross(r_w, vec3<f32>(fx, fy, fz));
            mx = m_link.x;
            my = m_link.y;
            mz = m_link.z;
        }
    }

    if collect_forces && wg_linear < u.num_boundary_wgs {
        wg_fx[lid] = fx;
        wg_fy[lid] = fy;
        wg_fz[lid] = fz;
        wg_mx[lid] = mx;
        wg_my[lid] = my;
        wg_mz[lid] = mz;
        workgroupBarrier();

        for (var s = 32u; s > 0u; s = s >> 1u) {
            if lid < s {
                wg_fx[lid] = wg_fx[lid] + wg_fx[lid + s];
                wg_fy[lid] = wg_fy[lid] + wg_fy[lid + s];
                wg_fz[lid] = wg_fz[lid] + wg_fz[lid + s];
                wg_mx[lid] = wg_mx[lid] + wg_mx[lid + s];
                wg_my[lid] = wg_my[lid] + wg_my[lid + s];
                wg_mz[lid] = wg_mz[lid] + wg_mz[lid + s];
            }
            workgroupBarrier();
        }
        if lid == 0u {
            partial_reduce[wg_linear] = PartialReduce(
                wg_fx[0], wg_fy[0], wg_fz[0], 0.0, 0u, 0u,
                0.0, 0.0, 0u, 0.0, 0u, 0.0, 0.0, 0u, 0u, 0u,
                wg_mx[0], wg_my[0], wg_mz[0], 0.0
            );
        }
    }
}

@compute @workgroup_size(64, 1, 1)
fn boundary_apply_main(
    @builtin(local_invocation_index) lid: u32,
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(num_workgroups) nwg: vec3<u32>,
) {
    let id = (wid.x + wid.y * nwg.x) * 64u + lid;
    if id >= u.num_boundary_links {
        return;
    }
    let link = links[id];
    let val = bouzidi_vals[id];
    let parity = (u.flags >> 15u) & 1u;
    if parity == 0u {
        write_slot(link.q, link.fluid_idx, val);
    } else {
        write_slot(link.opp_q, link.solid_idx, val);
    }
}
