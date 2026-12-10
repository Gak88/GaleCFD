// Race-free 2nd-order Quadratic Bouzidi + Exact BVH Normals + Double-Sided Thin Baffles +
// Duprat Non-Equilibrium WMLES + 6-DoF MEM Force Reduction over 8x8x8 Sparse Brick Pools.

struct SparseBndUniforms {
    nx: u32,
    ny: u32,
    nz: u32,
    pool_cells: u32,
    bx: u32,
    by: u32,
    bz: u32,
    num_links: u32,
    num_wgs: u32,
    flags: u32,
    body_filter_id: u32,
    _pad0: u32,
    tau_0: f32,
    _pad1: f32,
    _pad2: f32,
    _pad3: f32,
};

struct SparseBoundaryLink {
    fluid_pool_idx: u32,
    solid_pool_idx: u32,
    ff_pool_idx: u32,
    fff_pool_idx: u32,
    q: u32,
    opp_q: u32,
    qw: f32,
    body_id: u32,
    nx_w: f32,
    ny_w: f32,
    nz_w: f32,
    link_flags: u32, // bit0: exact BVH normal, bit1: double-sided thin baffle
    gx: u32,
    gy: u32,
    gz: u32,
    _pad: u32,
};

struct SparseForcePartial {
    fx: f32,
    fy: f32,
    fz: f32,
    _pad0: f32,
    mx: f32,
    my: f32,
    mz: f32,
    _pad1: f32,
};

@group(0) @binding(0) var<uniform> u: SparseBndUniforms;
@group(0) @binding(1) var<storage, read_write> f_buf_a: array<f32>;
@group(0) @binding(2) var<storage, read_write> f_buf_b: array<f32>;
@group(0) @binding(3) var<storage, read> links: array<SparseBoundaryLink>;
@group(0) @binding(4) var<storage, read_write> bouzidi_vals: array<f32>;
@group(0) @binding(5) var<storage, read_write> force_partials: array<SparseForcePartial>;
@group(0) @binding(6) var<storage, read> brick_table: array<i32>;
@group(0) @binding(7) var<storage, read> vel_in: array<vec4<f32>>;
@group(0) @binding(8) var<storage, read> sdf_pool: array<f32>;

const EX = array<i32, 19>(0, 1, -1, 0, 0, 0, 0, 1, -1, 1, -1, 1, -1, 1, -1, 0, 0, 0, 0);
const EY = array<i32, 19>(0, 0, 0, 1, -1, 0, 0, 1, 1, -1, -1, 0, 0, 0, 0, 1, -1, 1, -1);
const EZ = array<i32, 19>(0, 0, 0, 0, 0, 1, -1, 0, 0, 0, 0, 1, 1, -1, -1, 1, 1, -1, -1);
const W = array<f32, 19>(
    0.3333333333,
    0.0555555556, 0.0555555556, 0.0555555556, 0.0555555556, 0.0555555556, 0.0555555556,
    0.0277777778, 0.0277777778, 0.0277777778, 0.0277777778,
    0.0277777778, 0.0277777778, 0.0277777778, 0.0277777778,
    0.0277777778, 0.0277777778, 0.0277777778, 0.0277777778,
);

fn read_slot(q: u32, p_idx: u32) -> f32 {
    if q < 10u {
        return f_buf_a[q * u.pool_cells + p_idx];
    }
    return f_buf_b[(q - 10u) * u.pool_cells + p_idx];
}

fn write_slot(q: u32, p_idx: u32, val: f32) {
    if q < 10u {
        f_buf_a[q * u.pool_cells + p_idx] = val;
    } else {
        f_buf_b[(q - 10u) * u.pool_cells + p_idx] = val;
    }
}

fn lookup_pool(gx: i32, gy: i32, gz: i32) -> i32 {
    if gx < 0 || gy < 0 || gz < 0 || gx >= i32(u.nx) || gy >= i32(u.ny) || gz >= i32(u.nz) {
        return -1;
    }
    let bix = u32(gx) >> 3u;
    let biy = u32(gy) >> 3u;
    let biz = u32(gz) >> 3u;
    let slot = brick_table[bix + u.bx * (biy + u.by * biz)];
    if slot < 0 {
        return -1;
    }
    let lx = u32(gx) & 7u;
    let ly = u32(gy) & 7u;
    let lz = u32(gz) & 7u;
    return slot * 512 + i32(lx + 8u * ly + 64u * lz);
}

fn unpack_vel_drho(p_idx: u32) -> vec4<f32> {
    return vel_in[p_idx];
}

fn wrap_i(c_in: i32, dim: i32, periodic: bool) -> i32 {
    var c = c_in;
    if periodic {
        if c < 0 { c = c + dim; } else if c >= dim { c = c - dim; }
    }
    return clamp(c, 0, dim - 1);
}

// Trilinear sample returning vec4(u_acc.xyz, w_sum) and drho_acc separately via helper
fn sample_sparse_vel(p: vec3<f32>) -> vec4<f32> {
    let nxi = i32(u.nx);
    let nyi = i32(u.ny);
    let nzi = i32(u.nz);
    let x_per = (u.flags & 2u) != 0u;
    let y_per = (u.flags & 4u) != 0u;
    let z_per = (u.flags & 1u) != 0u;

    let px = clamp(p.x, 0.0, f32(nxi - 1));
    let py = clamp(p.y, 0.0, f32(nyi - 1));
    let pz = select(clamp(p.z, 0.0, f32(nzi - 1)), p.z, z_per);
    let x0_f = floor(px); let y0_f = floor(py); let z0_f = floor(pz);
    let tx = px - x0_f; let ty = py - y0_f; let tz = pz - z0_f;
    let xs = array<i32, 2>(wrap_i(i32(x0_f), nxi, x_per), wrap_i(i32(x0_f) + 1, nxi, x_per));
    let ys = array<i32, 2>(wrap_i(i32(y0_f), nyi, y_per), wrap_i(i32(y0_f) + 1, nyi, y_per));
    let zs = array<i32, 2>(wrap_i(i32(z0_f), nzi, z_per), wrap_i(i32(z0_f) + 1, nzi, z_per));
    let wx = array<f32, 2>(1.0 - tx, tx);
    let wy = array<f32, 2>(1.0 - ty, ty);
    let wz = array<f32, 2>(1.0 - tz, tz);

    var u_acc = vec3<f32>(0.0);
    var w_sum = 0.0;
    for (var dz = 0u; dz < 2u; dz = dz + 1u) {
        for (var dy = 0u; dy < 2u; dy = dy + 1u) {
            for (var dx = 0u; dx < 2u; dx = dx + 1u) {
                let pi = lookup_pool(xs[dx], ys[dy], zs[dz]);
                if pi >= 0 && sdf_pool[u32(pi)] >= 0.0 {
                    let w = wx[dx] * wy[dy] * wz[dz];
                    u_acc = u_acc + w * unpack_vel_drho(u32(pi)).xyz;
                    w_sum = w_sum + w;
                }
            }
        }
    }
    return vec4<f32>(u_acc, w_sum);
}

fn sample_sparse_drho(p: vec3<f32>) -> vec2<f32> {
    let nxi = i32(u.nx);
    let nyi = i32(u.ny);
    let nzi = i32(u.nz);
    let x_per = (u.flags & 2u) != 0u;
    let y_per = (u.flags & 4u) != 0u;
    let z_per = (u.flags & 1u) != 0u;

    let px = clamp(p.x, 0.0, f32(nxi - 1));
    let py = clamp(p.y, 0.0, f32(nyi - 1));
    let pz = select(clamp(p.z, 0.0, f32(nzi - 1)), p.z, z_per);
    let x0_f = floor(px); let y0_f = floor(py); let z0_f = floor(pz);
    let tx = px - x0_f; let ty = py - y0_f; let tz = pz - z0_f;
    let xs = array<i32, 2>(wrap_i(i32(x0_f), nxi, x_per), wrap_i(i32(x0_f) + 1, nxi, x_per));
    let ys = array<i32, 2>(wrap_i(i32(y0_f), nyi, y_per), wrap_i(i32(y0_f) + 1, nyi, y_per));
    let zs = array<i32, 2>(wrap_i(i32(z0_f), nzi, z_per), wrap_i(i32(z0_f) + 1, nzi, z_per));
    let wx = array<f32, 2>(1.0 - tx, tx);
    let wy = array<f32, 2>(1.0 - ty, ty);
    let wz = array<f32, 2>(1.0 - tz, tz);

    var dr_acc = 0.0;
    var w_sum = 0.0;
    for (var dz = 0u; dz < 2u; dz = dz + 1u) {
        for (var dy = 0u; dy < 2u; dy = dy + 1u) {
            for (var dx = 0u; dx < 2u; dx = dx + 1u) {
                let pi = lookup_pool(xs[dx], ys[dy], zs[dz]);
                if pi >= 0 && sdf_pool[u32(pi)] >= 0.0 {
                    let w = wx[dx] * wy[dy] * wz[dz];
                    dr_acc = dr_acc + w * unpack_vel_drho(u32(pi)).w;
                    w_sum = w_sum + w;
                }
            }
        }
    }
    return vec2<f32>(dr_acc, w_sum);
}

struct WmlesWallState {
    u_slip: vec3<f32>,
    n_w: vec3<f32>,
    u_ex_hat: vec3<f32>,
    u_tau: f32,
    alpha: f32,
};

fn compute_sparse_wmles(link: SparseBoundaryLink) -> WmlesWallState {
    let q = link.q;
    let c_len = length(vec3<f32>(f32(EX[q]), f32(EY[q]), f32(EZ[q])));
    let d_here = select(
        max(sdf_pool[link.fluid_pool_idx], 0.0),
        clamp(link.qw * c_len, 0.02, 1.415),
        (link.link_flags & 2u) != 0u,
    );

    var n_w = vec3<f32>(link.nx_w, link.ny_w, link.nz_w);
    if (link.link_flags & 1u) != 0u && length(n_w) > 0.5 {
        n_w = normalize(n_w);
    } else {
        let gxi = i32(link.gx); let gyi = i32(link.gy); let gzi = i32(link.gz);
        let pxp = lookup_pool(gxi + 1, gyi, gzi);
        let pxm = lookup_pool(gxi - 1, gyi, gzi);
        let pyp = lookup_pool(gxi, gyi + 1, gzi);
        let pym = lookup_pool(gxi, gyi - 1, gzi);
        let pzp = lookup_pool(gxi, gyi, gzi + 1);
        let pzm = lookup_pool(gxi, gyi, gzi - 1);
        let gx_d = select(0.0, 0.5 * (sdf_pool[u32(pxp)] - sdf_pool[u32(pxm)]), pxp >= 0 && pxm >= 0);
        let gy_d = select(0.0, 0.5 * (sdf_pool[u32(pyp)] - sdf_pool[u32(pym)]), pyp >= 0 && pym >= 0);
        let gz_d = select(0.0, 0.5 * (sdf_pool[u32(pzp)] - sdf_pool[u32(pzm)]), pzp >= 0 && pzm >= 0);
        let grad_d = vec3<f32>(gx_d, gy_d, gz_d);
        let n_fb = normalize(vec3<f32>(f32(EX[q]), f32(EY[q]), f32(EZ[q])));
        n_w = select(n_fb, grad_d / max(length(grad_d), 1.0e-5), length(grad_d) > 1.0e-4);
    }

    let step_n = max(2.0 - d_here, 1.0);
    var y_ex = d_here + step_n;
    let p_ex = vec3<f32>(f32(link.gx), f32(link.gy), f32(link.gz)) + step_n * n_w;
    let s_ex = sample_sparse_vel(p_ex);
    var u_ex = vec3<f32>(0.0);
    if s_ex.w > 1.0e-4 {
        u_ex = s_ex.xyz / s_ex.w;
    } else {
        u_ex = unpack_vel_drho(link.fluid_pool_idx).xyz;
        y_ex = max(d_here, 0.5);
    }

    let u_ex_tan_vec = u_ex - dot(u_ex, n_w) * n_w;
    let u_tan = length(u_ex_tan_vec);
    if u_tan <= 1.0e-5 {
        return WmlesWallState(vec3<f32>(0.0), n_w, vec3<f32>(0.0), 0.0, 0.0);
    }

    let nu0 = max((u.tau_0 - 0.5) * 0.3333333333, 1.0e-8);
    let kappa = 0.41;
    let e_kb = 0.1185999;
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

    let t = clamp((y_plus_ex - 11.63) / (30.0 - 11.63), 0.0, 1.0);
    let w_wm = t * t * (3.0 - 2.0 * t);

    let y_ref_plus = u_tau / nu0;
    let e1 = exp(-y_ref_plus / 11.0);
    let e2 = exp(-0.33 * y_ref_plus);
    let u_ref_plus = (1.0 / kappa) * log(1.0 + kappa * y_ref_plus)
        + 7.8 * (1.0 - e1 - (y_ref_plus / 11.0) * e2);
    let du_ref_plus = 1.0 / (1.0 + kappa * y_ref_plus)
        + 7.8 * ((1.0 / 11.0) * e1 - (1.0 / 11.0) * e2 + (0.33 * y_ref_plus / 11.0) * e2);
    let u_slip_ref = u_tau * max(u_ref_plus - y_ref_plus * du_ref_plus, 0.0);
    let u_ex_hat = u_ex_tan_vec / u_tan;
    let u_slip_eq = min(u_slip_ref, 0.85 * u_tan);

    // Duprat (2011) non-equilibrium pressure-gradient scaling u_p = (nu0 * dp/ds)^(1/3)
    let s_dr_p = sample_sparse_drho(p_ex + u_ex_hat);
    let s_dr_m = sample_sparse_drho(p_ex - u_ex_hat);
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
    let u1 = unpack_vel_drho(link.fluid_pool_idx).xyz;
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

var<workgroup> wg_fx: array<f32, 64>;
var<workgroup> wg_fy: array<f32, 64>;
var<workgroup> wg_fz: array<f32, 64>;
var<workgroup> wg_mx: array<f32, 64>;
var<workgroup> wg_my: array<f32, 64>;
var<workgroup> wg_mz: array<f32, 64>;

@compute @workgroup_size(64, 1, 1)
fn sparse_boundary_pre_main(
    @builtin(local_invocation_index) lid: u32,
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(num_workgroups) nwg: vec3<u32>,
) {
    let wg_linear = wid.x + wid.y * nwg.x;
    let id = wg_linear * 64u + lid;
    let collect_forces = (u.flags & 128u) != 0u;

    var fx = 0.0; var fy = 0.0; var fz = 0.0;
    var mx = 0.0; var my = 0.0; var mz = 0.0;

    if id < u.num_links {
        let link = links[id];
        let parity = (u.flags >> 15u) & 1u;
        let has_ff = link.ff_pool_idx != 0xffffffffu;
        let has_fff = link.fff_pool_idx != 0xffffffffu;

        var f_out_x = 0.0;
        var f_out_ff = 0.0;
        var f_out_fff = 0.0;
        var f_in_x = 0.0;
        var f_in_ff = 0.0;

        if parity == 0u {
            f_out_x = read_slot(link.opp_q, link.solid_pool_idx);
            f_out_ff = read_slot(link.opp_q, link.fluid_pool_idx);
            if has_ff {
                f_out_fff = read_slot(link.opp_q, link.ff_pool_idx);
                f_in_x = read_slot(link.q, link.ff_pool_idx);
                if has_fff {
                    f_in_ff = read_slot(link.q, link.fff_pool_idx);
                }
            }
        } else {
            f_out_x = read_slot(link.q, link.fluid_pool_idx);
            f_in_x = read_slot(link.opp_q, link.fluid_pool_idx);
            if has_ff {
                f_out_ff = read_slot(link.q, link.ff_pool_idx);
                f_in_ff = read_slot(link.opp_q, link.ff_pool_idx);
                if has_fff {
                    f_out_fff = read_slot(link.q, link.fff_pool_idx);
                }
            }
        }

        let wq = W[link.q];
        let c_vec = vec3<f32>(f32(EX[link.q]), f32(EY[link.q]), f32(EZ[link.q]));
        var wmles = WmlesWallState(vec3<f32>(0.0), vec3<f32>(0.0), vec3<f32>(0.0), 0.0, 0.0);
        var delta_u = 0.0;
        if ((u.flags >> 12u) & 3u) == 3u && (u.flags & 16384u) != 0u {
            wmles = compute_sparse_wmles(link);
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
        }
        f_in = max(f_in, 0.0);
        bouzidi_vals[id] = f_in;

        let include_body = (u.body_filter_id == 0u) || (link.body_id == u.body_filter_id);
        if collect_forces && include_body {
            let imp = -((f_out_x - wq) + (f_in - wq));
            let f_mem = imp * c_vec;
            if wmles.alpha > 0.0 {
                let fn_vec = dot(f_mem, wmles.n_w) * wmles.n_w;
                let ft_mem = f_mem - fn_vec;
                let area_q = 6.0 * wq * max(dot(c_vec, wmles.n_w), 0.0);
                let ft_wm = (wmles.u_tau * wmles.u_tau * area_q) * wmles.u_ex_hat;
                let f_link = fn_vec + mix(ft_mem, ft_wm, wmles.alpha);
                fx = f_link.x; fy = f_link.y; fz = f_link.z;
            } else {
                fx = f_mem.x; fy = f_mem.y; fz = f_mem.z;
            }
            let r_w = vec3<f32>(f32(link.gx), f32(link.gy), f32(link.gz)) - link.qw * c_vec
                - vec3<f32>(0.5 * f32(u.nx), 0.5 * f32(u.ny), 0.5 * f32(u.nz));
            let m_link = cross(r_w, vec3<f32>(fx, fy, fz));
            mx = m_link.x; my = m_link.y; mz = m_link.z;
        }
    }

    if collect_forces && wg_linear < u.num_wgs {
        wg_fx[lid] = fx; wg_fy[lid] = fy; wg_fz[lid] = fz;
        wg_mx[lid] = mx; wg_my[lid] = my; wg_mz[lid] = mz;
        workgroupBarrier();
        for (var s = 32u; s > 0u; s = s >> 1u) {
            if lid < s {
                wg_fx[lid] += wg_fx[lid + s];
                wg_fy[lid] += wg_fy[lid + s];
                wg_fz[lid] += wg_fz[lid + s];
                wg_mx[lid] += wg_mx[lid + s];
                wg_my[lid] += wg_my[lid + s];
                wg_mz[lid] += wg_mz[lid + s];
            }
            workgroupBarrier();
        }
        if lid == 0u {
            force_partials[wg_linear] = SparseForcePartial(
                wg_fx[0], wg_fy[0], wg_fz[0], 0.0,
                wg_mx[0], wg_my[0], wg_mz[0], 0.0,
            );
        }
    }
}

@compute @workgroup_size(64, 1, 1)
fn sparse_boundary_apply_main(
    @builtin(local_invocation_index) lid: u32,
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(num_workgroups) nwg: vec3<u32>,
) {
    let id = (wid.x + wid.y * nwg.x) * 64u + lid;
    if id >= u.num_links {
        return;
    }
    let link = links[id];
    let val = bouzidi_vals[id];
    let parity = (u.flags >> 15u) & 1u;
    if parity == 0u {
        write_slot(link.q, link.fluid_pool_idx, val);
    } else {
        write_slot(link.opp_q, link.solid_pool_idx, val);
    }
}
