// In-place AA-pattern D3Q19 solver (f32): scalarized registers, active X-tiles,
// exact 19-moment Cumulant + Guo forcing, WALE (Nicoud & Ducros 1999), and Spalding Wall Model.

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
    _pad_u0: u32,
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
    fan_p_cell_count: u32,
    mx: f32,
    my: f32,
    mz: f32,
    _pad_m: f32,
};

struct FanPortGpu {
    center_ra: vec4<f32>,
    rb_hub_u_swirl: vec4<f32>,
    u_ramp: vec4<f32>,
    port_cfg: vec4<u32>,
};

struct FanPortsUniform {
    num_ports: u32,
    ambient_face_mask: u32,
    ramp_start: u32,
    ramp_len: u32,
    ports: array<FanPortGpu, 8>,
};

struct PorousZoneGpu {
    center_shape: vec4<f32>,
    half_extents: vec4<f32>,
    e1: vec4<f32>,
    e2: vec4<f32>,
    e3: vec4<f32>,
    d_lb: vec4<f32>,
    f_lb: vec4<f32>,
};

struct MultiZoneUniform {
    num_porous: u32,
    duct_inlet_mode: u32,
    duct_outlet_mode: u32,
    _pad0: u32,
    inlet_rho_lb: f32,
    outlet_rho_lb: f32,
    inlet_u_lb: f32,
    _pad1: f32,
    inlet_box_min: vec4<f32>,
    inlet_box_max: vec4<f32>,
    outlet_box_min: vec4<f32>,
    outlet_box_max: vec4<f32>,
    zones: array<PorousZoneGpu, 8>,
};

struct Pop19 {
    f0: f32,  f1: f32,  f2: f32,  f3: f32,  f4: f32,
    f5: f32,  f6: f32,  f7: f32,  f8: f32,  f9: f32,
    f10: f32, f11: f32, f12: f32, f13: f32, f14: f32,
    f15: f32, q16: f32, f17: f32, f18: f32,
};

@group(0) @binding(0) var<uniform> u: AaUniforms;
@group(0) @binding(1) var<storage, read_write> f_buf_a: array<f32>;
@group(0) @binding(2) var<storage, read> sdf: array<f32>;
@group(0) @binding(3) var<storage, read_write> macro_field: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read> active_tiles: array<u32>;
@group(0) @binding(5) var<storage, read> vel_in: array<vec2<u32>>;
@group(0) @binding(6) var<storage, read_write> vel_out: array<vec2<u32>>;
@group(0) @binding(7) var<storage, read_write> partial_reduce: array<PartialReduce>;
@group(0) @binding(8) var<storage, read_write> f_buf_b: array<f32>;
@group(0) @binding(9) var<uniform> fan_cfg: FanPortsUniform;
@group(0) @binding(10) var<uniform> zones_cfg: MultiZoneUniform;

const EX = array<i32, 19>(0, 1, -1, 0, 0, 0, 0, 1, -1, 1, -1, 1, -1, 1, -1, 0, 0, 0, 0);
const EY = array<i32, 19>(0, 0, 0, 1, -1, 0, 0, 1, 1, -1, -1, 0, 0, 0, 0, 1, -1, 1, -1);
const EZ = array<i32, 19>(0, 0, 0, 0, 0, 1, -1, 0, 0, 0, 0, 1, 1, -1, -1, 1, 1, -1, -1);
const OPP = array<u32, 19>(
    0u, 2u, 1u, 4u, 3u, 6u, 5u, 10u, 9u, 8u, 7u, 14u, 13u, 12u, 11u, 18u, 17u, 16u, 15u
);
const REFLECT_Y = array<u32, 19>(
    0u, 1u, 2u, 4u, 3u, 5u, 6u, 9u, 10u, 7u, 8u, 11u, 12u, 13u, 14u, 16u, 15u, 18u, 17u
);
const REFLECT_Z = array<u32, 19>(
    0u, 1u, 2u, 3u, 4u, 6u, 5u, 7u, 8u, 9u, 10u, 13u, 14u, 11u, 12u, 17u, 18u, 15u, 16u
);
const W = array<f32, 19>(
    0.3333333333,
    0.0555555556, 0.0555555556, 0.0555555556, 0.0555555556, 0.0555555556, 0.0555555556,
    0.0277777778, 0.0277777778, 0.0277777778, 0.0277777778,
    0.0277777778, 0.0277777778, 0.0277777778, 0.0277777778,
    0.0277777778, 0.0277777778, 0.0277777778, 0.0277777778
);

var<workgroup> wg_mass: array<f32, 64>;
var<workgroup> wg_fluid: array<u32, 64>;
var<workgroup> wg_bad: array<u32, 64>;
var<workgroup> wg_fan_rho: array<f32, 64>;
var<workgroup> wg_fan_u: array<f32, 64>;
var<workgroup> wg_fan_cnt: array<u32, 64>;
var<workgroup> wg_amb_rho: array<f32, 64>;
var<workgroup> wg_amb_cnt: array<u32, 64>;
var<workgroup> wg_peak_u: array<f32, 64>;
var<workgroup> wg_jet_u: array<f32, 64>;
var<workgroup> wg_jet_cnt: array<u32, 64>;
var<workgroup> wg_fan_p_cnt: array<u32, 64>;

fn read_f(slot_offset: u32, q: u32) -> f32 {
    if q < 10u {
        return f_buf_a[slot_offset];
    }
    return f_buf_b[slot_offset - 10u * u.n_cells];
}

fn write_f(slot_offset: u32, q: u32, val: f32) {
    if q < 10u {
        f_buf_a[slot_offset] = val;
    } else {
        f_buf_b[slot_offset - 10u * u.n_cells] = val;
    }
}

fn feq_s(w: f32, ex: f32, ey: f32, ez: f32, rho: f32, ux: f32, uy: f32, uz: f32, u2: f32) -> f32 {
    let eu = ex * ux + ey * uy + ez * uz;
    return w * rho * (1.0 + 3.0 * eu + 4.5 * eu * eu - 1.5 * u2);
}

fn feq_pop(rho: f32, ux: f32, uy: f32, uz: f32) -> Pop19 {
    let u2 = ux * ux + uy * uy + uz * uz;
    let w0 = 0.3333333333;
    let wa = 0.0555555556;
    let wd = 0.0277777778;
    var r: Pop19;
    r.f0  = w0 * rho * (1.0 - 1.5 * u2);
    r.f1  = feq_s(wa,  1.0,  0.0,  0.0, rho, ux, uy, uz, u2);
    r.f2  = feq_s(wa, -1.0,  0.0,  0.0, rho, ux, uy, uz, u2);
    r.f3  = feq_s(wa,  0.0,  1.0,  0.0, rho, ux, uy, uz, u2);
    r.f4  = feq_s(wa,  0.0, -1.0,  0.0, rho, ux, uy, uz, u2);
    r.f5  = feq_s(wa,  0.0,  0.0,  1.0, rho, ux, uy, uz, u2);
    r.f6  = feq_s(wa,  0.0,  0.0, -1.0, rho, ux, uy, uz, u2);
    r.f7  = feq_s(wd,  1.0,  1.0,  0.0, rho, ux, uy, uz, u2);
    r.f8  = feq_s(wd, -1.0,  1.0,  0.0, rho, ux, uy, uz, u2);
    r.f9  = feq_s(wd,  1.0, -1.0,  0.0, rho, ux, uy, uz, u2);
    r.f10 = feq_s(wd, -1.0, -1.0,  0.0, rho, ux, uy, uz, u2);
    r.f11 = feq_s(wd,  1.0,  0.0,  1.0, rho, ux, uy, uz, u2);
    r.f12 = feq_s(wd, -1.0,  0.0,  1.0, rho, ux, uy, uz, u2);
    r.f13 = feq_s(wd,  1.0,  0.0, -1.0, rho, ux, uy, uz, u2);
    r.f14 = feq_s(wd, -1.0,  0.0, -1.0, rho, ux, uy, uz, u2);
    r.f15 = feq_s(wd,  0.0,  1.0,  1.0, rho, ux, uy, uz, u2);
    r.q16 = feq_s(wd,  0.0, -1.0,  1.0, rho, ux, uy, uz, u2);
    r.f17 = feq_s(wd,  0.0,  1.0, -1.0, rho, ux, uy, uz, u2);
    r.f18 = feq_s(wd,  0.0, -1.0, -1.0, rho, ux, uy, uz, u2);
    return r;
}

fn unpack_vel(idx: u32) -> vec3<f32> {
    let p = vel_in[idx];
    let xy = unpack2x16float(p.x);
    let zw = unpack2x16float(p.y);
    return vec3<f32>(xy.x, xy.y, zw.x);
}

fn pack_vel(v: vec3<f32>) -> vec2<u32> {
    return vec2<u32>(pack2x16float(vec2<f32>(v.x, v.y)), pack2x16float(vec2<f32>(v.z, 0.0)));
}

struct TurbResult {
    nu_t: f32,
    s_xx: f32,
    s_yy: f32,
    s_zz: f32,
    s_xy: f32,
    s_xz: f32,
    s_yz: f32,
};

fn grad_1d_bnd(
    uc: vec3<f32>,
    d_here: f32,
    has_p: bool, ip: u32,
    has_m: bool, im: u32,
    allow_wall_slip: bool,
) -> vec3<f32> {
    let fp = has_p && sdf[ip] >= 0.0;
    let fm = has_m && sdf[im] >= 0.0;
    if fp && fm {
        return 0.5 * (unpack_vel(ip) - unpack_vel(im));
    }
    if fp && has_m {
        if allow_wall_slip {
            return unpack_vel(ip) - uc;
        }
        let qw = clamp(d_here / max(d_here - sdf[im], 1.0e-4), 0.35, 1.0);
        let up = unpack_vel(ip);
        return (qw / (1.0 + qw)) * (up - uc) + (1.0 / (qw * (1.0 + qw))) * uc;
    }
    if fm && has_p {
        if allow_wall_slip {
            return uc - unpack_vel(im);
        }
        let qw = clamp(d_here / max(d_here - sdf[ip], 1.0e-4), 0.35, 1.0);
        let um = unpack_vel(im);
        return (qw / (1.0 + qw)) * (uc - um) - (1.0 / (qw * (1.0 + qw))) * uc;
    }
    if fp {
        return unpack_vel(ip) - uc;
    }
    if fm {
        return uc - unpack_vel(im);
    }
    return vec3<f32>(0.0);
}

fn wale_nu(x: u32, y: u32, z: u32, idx: u32, pure_interior: bool, d_here: f32) -> TurbResult {
    let uc = unpack_vel(idx);
    let nx = u.nx;
    let ny = u.ny;
    let nz = u.nz;
    let sy = nx;
    let sz = nx * ny;

    var dudx = vec3<f32>(0.0);
    var dudy = vec3<f32>(0.0);
    var dudz = vec3<f32>(0.0);

    if pure_interior {
        let up_x = unpack_vel(idx + 1u);
        let um_x = unpack_vel(idx - 1u);
        let up_y = unpack_vel(idx + sy);
        let um_y = unpack_vel(idx - sy);
        let up_z = unpack_vel(idx + sz);
        let um_z = unpack_vel(idx - sz);
        dudx = 0.5 * (up_x - um_x);
        dudy = 0.5 * (up_y - um_y);
        dudz = 0.5 * (up_z - um_z);
    } else {
        let allow_wall_slip = ((u.flags >> 12u) & 3u) == 3u;
        var has_xp = false;
        var has_xm = false;
        var ix_p = idx;
        var ix_m = idx;
        if x + 1u < nx {
            ix_p = idx + 1u;
            has_xp = true;
        } else if (u.flags & 2u) != 0u {
            ix_p = sy * y + sz * z;
            has_xp = true;
        }
        if x > 0u {
            ix_m = idx - 1u;
            has_xm = true;
        } else if (u.flags & 2u) != 0u {
            ix_m = (nx - 1u) + sy * y + sz * z;
            has_xm = true;
        }
        dudx = grad_1d_bnd(uc, d_here, has_xp, ix_p, has_xm, ix_m, allow_wall_slip);

        var has_yp = false;
        var has_ym = false;
        var iy_p = idx;
        var iy_m = idx;
        if y + 1u < ny {
            iy_p = idx + sy;
            has_yp = true;
        } else if (u.flags & 4u) != 0u {
            iy_p = x + sz * z;
            has_yp = true;
        }
        if y > 0u {
            iy_m = idx - sy;
            has_ym = true;
        } else if (u.flags & 4u) != 0u {
            iy_m = x + sy * (ny - 1u) + sz * z;
            has_ym = true;
        }
        dudy = grad_1d_bnd(uc, d_here, has_yp, iy_p, has_ym, iy_m, allow_wall_slip);

        var has_zp = false;
        var has_zm = false;
        var iz_p = idx;
        var iz_m = idx;
        if z + 1u < nz {
            iz_p = idx + sz;
            has_zp = true;
        } else if (u.flags & 1u) != 0u {
            iz_p = x + sy * y;
            has_zp = true;
        }
        if z > 0u {
            iz_m = idx - sz;
            has_zm = true;
        } else if (u.flags & 1u) != 0u {
            iz_m = x + sy * y + sz * (nz - 1u);
            has_zm = true;
        }
        dudz = grad_1d_bnd(uc, d_here, has_zp, iz_p, has_zm, iz_m, allow_wall_slip);
    }

    // Velocity gradient matrix g[row][col] = d u_row / d x_col
    let g00 = dudx.x; let g01 = dudy.x; let g02 = dudz.x;
    let g10 = dudx.y; let g11 = dudy.y; let g12 = dudz.y;
    let g20 = dudx.z; let g21 = dudy.z; let g22 = dudz.z;

    let s01 = 0.5 * (g01 + g10);
    let s02 = 0.5 * (g02 + g20);
    let s12 = 0.5 * (g12 + g21);
    let s_sq = g00 * g00 + g11 * g11 + g22 * g22 + 2.0 * (s01 * s01 + s02 * s02 + s12 * s12);
    var nu_t = 0.0;
    if s_sq > 1.0e-18 {
        let h00 = g00 * g00 + g01 * g10 + g02 * g20;
        let h01 = g00 * g01 + g01 * g11 + g02 * g21;
        let h02 = g00 * g02 + g01 * g12 + g02 * g22;
        let h10 = g10 * g00 + g11 * g10 + g12 * g20;
        let h11 = g10 * g01 + g11 * g11 + g12 * g21;
        let h12 = g10 * g02 + g11 * g12 + g12 * g22;
        let h20 = g20 * g00 + g21 * g10 + g22 * g20;
        let h21 = g20 * g01 + g21 * g11 + g22 * g21;
        let h22 = g20 * g02 + g21 * g12 + g22 * g22;

        let tr3 = (h00 + h11 + h22) * 0.3333333333;
        let sd00 = h00 - tr3;
        let sd11 = h11 - tr3;
        let sd22 = h22 - tr3;
        let sd01 = 0.5 * (h01 + h10);
        let sd02 = 0.5 * (h02 + h20);
        let sd12 = 0.5 * (h12 + h21);
        let sd_sq = sd00 * sd00 + sd11 * sd11 + sd22 * sd22
            + 2.0 * (sd01 * sd01 + sd02 * sd02 + sd12 * sd12);

        let s_sq_sqrt = sqrt(s_sq);
        let sd_sq_sqrt = sqrt(sd_sq);
        let denom = (s_sq * s_sq * s_sq_sqrt) + (sd_sq * sqrt(sd_sq_sqrt));
        if denom > 1.0e-15 {
            // C_w = 0.325 => C_w^2 = 0.105625
            nu_t = 0.105625 * (sd_sq * sd_sq_sqrt) / denom;
        }
    }
    return TurbResult(nu_t, g00, g11, g22, s01, s02, s12);
}

fn apply_porous_forcing(
    x: u32,
    y: u32,
    z: u32,
    rho: f32,
    m100: f32,
    m010: f32,
    m001: f32,
    f_ext: vec3<f32>,
) -> vec3<f32> {
    let n_pz = min(zones_cfg.num_porous, 8u);
    if n_pz == 0u {
        return f_ext;
    }
    var f_cur = f_ext;
    let inv_rho = 1.0 / max(rho, 0.05);
    let pos = vec3<f32>(f32(x), f32(y), f32(z));
    for (var zi = 0u; zi < n_pz; zi = zi + 1u) {
        let pz = zones_cfg.zones[zi];
        if pz.half_extents.w < 0.5 {
            continue;
        }
        let dpos = pos - pz.center_shape.xyz;
        let lx = dot(dpos, pz.e1.xyz);
        let ly = dot(dpos, pz.e2.xyz);
        let lz = dot(dpos, pz.e3.xyz);
        var inside = false;
        if pz.center_shape.w < 0.5 {
            inside = abs(lx) <= pz.half_extents.x
                && abs(ly) <= pz.half_extents.y
                && abs(lz) <= pz.half_extents.z;
        } else {
            inside = abs(lx) <= pz.half_extents.x
                && (ly * ly + lz * lz) <= (pz.half_extents.y * pz.half_extents.y);
        }
        if !inside {
            continue;
        }
        let v_unforced = (vec3<f32>(m100, m010, m001) + 0.5 * f_cur) * inv_rho;
        let v_loc = vec3<f32>(
            dot(v_unforced, pz.e1.xyz),
            dot(v_unforced, pz.e2.xyz),
            dot(v_unforced, pz.e3.xyz),
        );
        let alpha = vec3<f32>(1.0) + 0.5 * max(pz.d_lb.xyz, vec3<f32>(0.0));
        let beta = 0.5 * max(pz.f_lb.xyz, vec3<f32>(0.0));
        let v_mag = length(v_loc);
        let a_avg = (alpha.x + alpha.y + alpha.z) * 0.3333333333;
        let b_avg = (beta.x + beta.y + beta.z) * 0.3333333333;
        var s = 2.0 * v_mag / max(a_avg + sqrt(max(a_avg * a_avg + 4.0 * b_avg * v_mag, 0.0)), 1.0e-12);
        for (var it = 0u; it < 4u; it = it + 1u) {
            let denom = max(alpha + beta * s, vec3<f32>(1.0e-6));
            let u_tmp = v_loc / denom;
            let u_norm = length(u_tmp);
            let g = u_norm - s;
            let term = u_tmp * u_tmp * beta / denom;
            let deriv_sum = term.x + term.y + term.z;
            let g_prime = -1.0 - deriv_sum / max(u_norm, 1.0e-12);
            s = max(s - g / min(g_prime, -1.0), 0.0);
        }
        let u_loc = v_loc / max(alpha + beta * s, vec3<f32>(1.0e-6));
        let u_world = pz.e1.xyz * u_loc.x + pz.e2.xyz * u_loc.y + pz.e3.xyz * u_loc.z;
        f_cur = f_cur + 2.0 * rho * (u_world - v_unforced);
    }
    return f_cur;
}

fn collide_cumulant_cell(
    p: Pop19,
    x: u32,
    y: u32,
    z: u32,
    idx: u32,
    d_here: f32,
    pure_interior: bool,
) -> Pop19 {
    // 1. Forward 19-to-19 raw moments matching D3Q19_E
    let xy_pp = p.f7 + p.f10;
    let xy_pm = p.f9 + p.f8;
    let xy_dp = p.f7 - p.f10;
    let xy_dm = p.f9 - p.f8;
    let m220 = xy_pp + xy_pm;
    let m110 = xy_pp - xy_pm;
    let m120 = xy_dp + xy_dm;
    let m210 = xy_dp - xy_dm;

    let xz_pp = p.f11 + p.f14;
    let xz_pm = p.f13 + p.f12;
    let xz_dp = p.f11 - p.f14;
    let xz_dm = p.f13 - p.f12;
    let m202 = xz_pp + xz_pm;
    let m101 = xz_pp - xz_pm;
    let m102 = xz_dp + xz_dm;
    let m201 = xz_dp - xz_dm;

    let yz_pp = p.f15 + p.f18;
    let yz_pm = p.f17 + p.q16;
    let yz_dp = p.f15 - p.f18;
    let yz_dm = p.f17 - p.q16;
    let m022 = yz_pp + yz_pm;
    let m011 = yz_pp - yz_pm;
    let m012 = yz_dp + yz_dm;
    let m021 = yz_dp - yz_dm;

    let ax_xp = p.f1 + p.f2;
    let ax_xm = p.f1 - p.f2;
    let ax_yp = p.f3 + p.f4;
    let ax_ym = p.f3 - p.f4;
    let ax_zp = p.f5 + p.f6;
    let ax_zm = p.f5 - p.f6;

    let m200 = ax_xp + m220 + m202;
    let m100 = ax_xm + m120 + m102;
    let m020 = ax_yp + m220 + m022;
    let m010 = ax_ym + m210 + m012;
    let m002 = ax_zp + m202 + m022;
    let m001 = ax_zm + m201 + m021;
    let rho = p.f0 + ax_xp + ax_yp + ax_zp + m220 + m202 + m022;

    let inv_rho = 1.0 / max(rho, 0.05);
    var f_tot = vec3<f32>(u.force_x, u.force_y, u.force_z);
    if (u.flags & 131072u) != 0u {
        f_tot = apply_porous_forcing(x, y, z, rho, m100, m010, m001, f_tot);
    }
    let fx = f_tot.x;
    let fy = f_tot.y;
    let fz = f_tot.z;
    let ux = (m100 + 0.5 * fx) * inv_rho;
    let uy = (m010 + 0.5 * fy) * inv_rho;
    let uz = (m001 + 0.5 * fz) * inv_rho;

    if (u.flags & 64u) != 0u {
        macro_field[idx] = vec4<f32>(ux, uy, uz, rho);
    }
    if (u.flags & 16384u) != 0u {
        vel_out[idx] = pack_vel(vec3<f32>(ux, uy, uz));
    }

    // 2. Shift raw moments to co-moving central frame (-ux, -uy, -uz)
    let vx = -ux;
    let vy = -uy;
    let vz = -uz;
    let vx2 = vx * vx;
    let vy2 = vy * vy;
    let vz2 = vz * vz;

    var k200 = m200 + 2.0 * vx * m100 + vx2 * rho;
    var k020 = m020 + 2.0 * vy * m010 + vy2 * rho;
    var k002 = m002 + 2.0 * vz * m001 + vz2 * rho;

    var k110 = m110 + vx * m010 + vy * m100 + vx * vy * rho;
    var k101 = m101 + vx * m001 + vz * m100 + vx * vz * rho;
    var k011 = m011 + vy * m001 + vz * m010 + vy * vz * rho;

    var k120 = m120 + 2.0 * vy * m110 + vx * m020 + 2.0 * vx * vy * m010 + vy2 * m100 + vx * vy2 * rho;
    var k102 = m102 + 2.0 * vz * m101 + vx * m002 + 2.0 * vx * vz * m001 + vz2 * m100 + vx * vz2 * rho;
    var k210 = m210 + 2.0 * vx * m110 + vy * m200 + 2.0 * vx * vy * m100 + vx2 * m010 + vx2 * vy * rho;
    var k012 = m012 + 2.0 * vz * m011 + vy * m002 + 2.0 * vy * vz * m001 + vz2 * m010 + vy * vz2 * rho;
    var k201 = m201 + 2.0 * vx * m101 + vz * m200 + 2.0 * vx * vz * m100 + vx2 * m001 + vx2 * vz * rho;
    var k021 = m021 + 2.0 * vy * m011 + vz * m020 + 2.0 * vy * vz * m010 + vy2 * m001 + vy2 * vz * rho;

    // 3. Turbulence viscosity + sponge layer relaxation
    let turb_mode = (u.flags >> 12u) & 3u;
    var tau_eff = clamp(u.tau_0, 0.500001, 5.0);
    var tr_res = TurbResult(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
    var hrr_active = false;
    if turb_mode == 1u {
        let tr = k200 + k020 + k002;
        let tr3 = tr * 0.3333333333;
        let dxx = k200 - tr3;
        let dyy = k020 - tr3;
        let dzz = k002 - tr3;
        let pi_sq = dxx * dxx + dyy * dyy + dzz * dzz + 2.0 * (k110 * k110 + k101 * k101 + k011 * k011);
        let pi_norm = sqrt(max(2.0 * pi_sq, 0.0));
        let wd = clamp((d_here + 0.5) / 2.5, 0.30, 1.0);
        let cs = u.smagorinsky_cs * wd;
        let tau_sgs = 0.5 * (u.tau_0 + sqrt(u.tau_0 * u.tau_0 + 18.0 * cs * cs * pi_norm * inv_rho));
        tau_eff = clamp(tau_sgs, max(0.500001, u.tau_0), 5.0);
    } else if turb_mode >= 2u {
        tr_res = wale_nu(x, y, z, idx, pure_interior, d_here);
        tau_eff = clamp(u.tau_0 + 3.0 * tr_res.nu_t, 0.500001, 5.0);
        hrr_active = true;
    }

    var rho_target = rho;
    var uy_eff = uy;
    // Keep outlet/top/bottom sponges active for external porous flows (screens, radiators, porous bodies);
    // only skip sponges when explicit duct inlet/outlet BCs or domain-wide flags control the boundaries.
    let has_duct_bc = zones_cfg.duct_inlet_mode != 0u || zones_cfg.duct_outlet_mode != 0u;
    let skip_sponges = (u.flags & 68610u) != 0u || has_duct_bc; // x_periodic | is_nested | disable_sponges | internal_flow | duct_bc
    if !skip_sponges {
        if x < 4u {
            let s_in = 1.0 - f32(x) * 0.25;
            tau_eff = max(tau_eff, mix(tau_eff, 0.54, s_in));
        }
        let ny_sp = select(0u, min(14u, max(6u, u.ny / 10u)), u.ny >= 64u);
        var s_y = 0.0;
        if ny_sp > 0u && (u.flags & 4u) == 0u {
            if y < ny_sp && (u.flags & 256u) == 0u {
                s_y = f32(ny_sp - y) / f32(ny_sp);
            } else if y + ny_sp >= u.ny && (u.flags & 512u) == 0u {
                s_y = f32(y + ny_sp + 1u - u.ny) / f32(ny_sp);
            }
        }
        var s_out = 0.0;
        let nx_sp = min(24u, max(12u, u.nx / 8u));
        if x + nx_sp >= u.nx {
            s_out = f32(x + nx_sp + 1u - u.nx) / f32(nx_sp);
        }
        if s_out > 0.0 || s_y > 0.0 {
            tau_eff = min(tau_eff + 0.70 * s_out * s_out + 0.45 * s_y * s_y, 2.5);
            let alpha_rho = max(0.12 * s_out * s_out, 0.04 * s_y * s_y);
            rho_target = mix(rho, 1.0, alpha_rho);
            uy_eff = mix(uy, 0.0, 0.22 * s_y * s_y);
        }
    } else if (u.flags & 65536u) != 0u {
        let amb = fan_cfg.ambient_face_mask;
        if amb != 0u {
            let sp_w = min(6u, max(3u, min(u.nx, min(u.ny, u.nz)) / 8u));
            var s_amb = 0.0;
            if (amb & 1u) != 0u && zones_cfg.duct_inlet_mode == 0u && x < sp_w {
                s_amb = max(s_amb, f32(sp_w - x) / f32(sp_w));
            }
            if (amb & 2u) != 0u && zones_cfg.duct_outlet_mode == 0u && x + sp_w >= u.nx {
                s_amb = max(s_amb, f32(x + sp_w + 1u - u.nx) / f32(sp_w));
            }
            if (amb & 4u) != 0u && y < sp_w {
                s_amb = max(s_amb, f32(sp_w - y) / f32(sp_w));
            }
            if (amb & 8u) != 0u && y + sp_w >= u.ny {
                s_amb = max(s_amb, f32(y + sp_w + 1u - u.ny) / f32(sp_w));
            }
            if (amb & 16u) != 0u && z < sp_w {
                s_amb = max(s_amb, f32(sp_w - z) / f32(sp_w));
            }
            if (amb & 32u) != 0u && z + sp_w >= u.nz {
                s_amb = max(s_amb, f32(z + sp_w + 1u - u.nz) / f32(sp_w));
            }
            if s_amb > 0.0 {
                let s2 = s_amb * s_amb;
                tau_eff = max(tau_eff, 0.50 + 0.02 * s2);
                rho_target = mix(rho, 1.0, 0.12 * s2);
            }
        }
    }

    // 4. Relax central moments (with HRR stress blend when WALE/WMLES active) & 4th-order cumulants
    let omega_nu = 1.0 / tau_eff;
    let omega_b = 1.0;
    let omega_3_raw = clamp(8.0 * (2.0 - omega_nu) / (8.0 - omega_nu), 1.0, 1.9);
    let omega_3 = select(omega_3_raw, 1.0, hrr_active);

    let k100 = 0.5 * fx;
    let k010 = 0.5 * fy;
    let k001 = 0.5 * fz;

    let tr = k200 + k020 + k002;
    let tr3 = tr * 0.3333333333;
    var dev_xx = k200 - tr3;
    var dev_yy = k020 - tr3;
    var dev_zz = k002 - tr3;
    if hrr_active {
        let div_u = tr_res.s_xx + tr_res.s_yy + tr_res.s_zz;
        let div3 = div_u * 0.3333333333;
        let fac = -0.6666666667 * rho * tau_eff;
        let fd_xx = fac * (tr_res.s_xx - div3);
        let fd_yy = fac * (tr_res.s_yy - div3);
        let fd_zz = fac * (tr_res.s_zz - div3);
        let fd_xy = fac * tr_res.s_xy;
        let fd_xz = fac * tr_res.s_xz;
        let fd_yz = fac * tr_res.s_yz;
        let d_xx = dev_xx - fd_xx;
        let d_yy = dev_yy - fd_yy;
        let d_zz = dev_zz - fd_zz;
        let d_xy = k110 - fd_xy;
        let d_xz = k101 - fd_xz;
        let d_yz = k011 - fd_yz;
        let diff_sq = d_xx * d_xx + d_yy * d_yy + d_zz * d_zz
            + 2.0 * (d_xy * d_xy + d_xz * d_xz + d_yz * d_yz);
        let ref_sq = dev_xx * dev_xx + dev_yy * dev_yy + dev_zz * dev_zz
            + 2.0 * (k110 * k110 + k101 * k101 + k011 * k011)
            + fd_xx * fd_xx + fd_yy * fd_yy + fd_zz * fd_zz
            + 2.0 * (fd_xy * fd_xy + fd_xz * fd_xz + fd_yz * fd_yz);
        let mismatch = diff_sq / (ref_sq + 1.0e-10);
        let sigma = clamp(0.985 - 0.14 * mismatch, 0.85, 0.985);
        let one_m = 1.0 - sigma;
        dev_xx = sigma * dev_xx + one_m * fd_xx;
        dev_yy = sigma * dev_yy + one_m * fd_yy;
        dev_zz = sigma * dev_zz + one_m * fd_zz;
        k110 = sigma * k110 + one_m * fd_xy;
        k101 = sigma * k101 + one_m * fd_xz;
        k011 = sigma * k011 + one_m * fd_yz;
    }
    let tr_star = (1.0 - omega_b) * tr + omega_b * rho_target;
    let shear_keep = 1.0 - omega_nu;
    k200 = tr_star * 0.3333333333 + shear_keep * dev_xx;
    k020 = tr_star * 0.3333333333 + shear_keep * dev_yy;
    k002 = tr_star * 0.3333333333 + shear_keep * dev_zz;
    k110 = k110 * shear_keep;
    k101 = k101 * shear_keep;
    k011 = k011 * shear_keep;

    let c3 = 1.0 - omega_3;
    let s3 = (1.0 - 0.5 * omega_3) * 0.3333333333;
    k120 = c3 * k120 + s3 * fx;
    k102 = c3 * k102 + s3 * fx;
    k210 = c3 * k210 + s3 * fy;
    k012 = c3 * k012 + s3 * fy;
    k201 = c3 * k201 + s3 * fz;
    k021 = c3 * k021 + s3 * fz;

    let inv_rt = 1.0 / max(rho_target, 0.05);
    let k220 = (k200 * k020 + 2.0 * k110 * k110) * inv_rt;
    let k202 = (k200 * k002 + 2.0 * k101 * k101) * inv_rt;
    let k022 = (k020 * k002 + 2.0 * k011 * k011) * inv_rt;

    // 5. Shift central -> raw moments (+ux, +uy_eff, +uz)
    let ux2 = ux * ux;
    let uy2 = uy_eff * uy_eff;
    let uz2 = uz * uz;

    let r100 = k100 + ux * rho_target;
    let r010 = k010 + uy_eff * rho_target;
    let r001 = k001 + uz * rho_target;

    let r200 = k200 + 2.0 * ux * k100 + ux2 * rho_target;
    let r020 = k020 + 2.0 * uy_eff * k010 + uy2 * rho_target;
    let r002 = k002 + 2.0 * uz * k001 + uz2 * rho_target;

    let r110 = k110 + ux * k010 + uy_eff * k100 + ux * uy_eff * rho_target;
    let r101 = k101 + ux * k001 + uz * k100 + ux * uz * rho_target;
    let r011 = k011 + uy_eff * k001 + uz * k010 + uy_eff * uz * rho_target;

    let r120 = k120 + 2.0 * uy_eff * k110 + ux * k020 + 2.0 * ux * uy_eff * k010 + uy2 * k100 + ux * uy2 * rho_target;
    let r102 = k102 + 2.0 * uz * k101 + ux * k002 + 2.0 * ux * uz * k001 + uz2 * k100 + ux * uz2 * rho_target;
    let r210 = k210 + 2.0 * ux * k110 + uy_eff * k200 + 2.0 * ux * uy_eff * k100 + ux2 * k010 + ux2 * uy_eff * rho_target;
    let r012 = k012 + 2.0 * uz * k011 + uy_eff * k002 + 2.0 * uy_eff * uz * k001 + uz2 * k010 + uy_eff * uz2 * rho_target;
    let r201 = k201 + 2.0 * ux * k101 + uz * k200 + 2.0 * ux * uz * k100 + ux2 * k001 + ux2 * uz * rho_target;
    let r021 = k021 + 2.0 * uy_eff * k011 + uz * k020 + 2.0 * uy_eff * uz * k010 + uy2 * k001 + uy2 * uz * rho_target;

    let r220 = k220
        + 2.0 * uy_eff * k210
        + 2.0 * ux * k120
        + 4.0 * ux * uy_eff * k110
        + uy2 * k200
        + ux2 * k020
        + 2.0 * ux * uy2 * k100
        + 2.0 * ux2 * uy_eff * k010
        + ux2 * uy2 * rho_target;
    let r202 = k202
        + 2.0 * uz * k201
        + 2.0 * ux * k102
        + 4.0 * ux * uz * k101
        + uz2 * k200
        + ux2 * k002
        + 2.0 * ux * uz2 * k100
        + 2.0 * ux2 * uz * k001
        + ux2 * uz2 * rho_target;
    let r022 = k022
        + 2.0 * uz * k021
        + 2.0 * uy_eff * k012
        + 4.0 * uy_eff * uz * k011
        + uz2 * k020
        + uy2 * k002
        + 2.0 * uy_eff * uz2 * k010
        + 2.0 * uy2 * uz * k001
        + uy2 * uz2 * rho_target;

    // 6. Invert exact 19-to-19 raw moments back to post-collision populations
    let o_xy_pp = 0.5 * (r220 + r110);
    let o_xy_pm = 0.5 * (r220 - r110);
    let o_xy_dp = 0.5 * (r120 + r210);
    let o_xy_dm = 0.5 * (r120 - r210);

    let o_xz_pp = 0.5 * (r202 + r101);
    let o_xz_pm = 0.5 * (r202 - r101);
    let o_xz_dp = 0.5 * (r102 + r201);
    let o_xz_dm = 0.5 * (r102 - r201);

    let o_yz_pp = 0.5 * (r022 + r011);
    let o_yz_pm = 0.5 * (r022 - r011);
    let o_yz_dp = 0.5 * (r012 + r021);
    let o_yz_dm = 0.5 * (r012 - r021);

    let o_ax_xp = r200 - r220 - r202;
    let o_ax_xm = r100 - r120 - r102;
    let o_ax_yp = r020 - r220 - r022;
    let o_ax_ym = r010 - r210 - r012;
    let o_ax_zp = r002 - r202 - r022;
    let o_ax_zm = r001 - r201 - r021;

    var out_p: Pop19;
    out_p.f0  = rho_target - (o_ax_xp + o_ax_yp + o_ax_zp + r220 + r202 + r022);
    out_p.f1  = 0.5 * (o_ax_xp + o_ax_xm);
    out_p.f2  = 0.5 * (o_ax_xp - o_ax_xm);
    out_p.f3  = 0.5 * (o_ax_yp + o_ax_ym);
    out_p.f4  = 0.5 * (o_ax_yp - o_ax_ym);
    out_p.f5  = 0.5 * (o_ax_zp + o_ax_zm);
    out_p.f6  = 0.5 * (o_ax_zp - o_ax_zm);
    out_p.f7  = 0.5 * (o_xy_pp + o_xy_dp);
    out_p.f10 = 0.5 * (o_xy_pp - o_xy_dp);
    out_p.f9  = 0.5 * (o_xy_pm + o_xy_dm);
    out_p.f8  = 0.5 * (o_xy_pm - o_xy_dm);
    out_p.f11 = 0.5 * (o_xz_pp + o_xz_dp);
    out_p.f14 = 0.5 * (o_xz_pp - o_xz_dp);
    out_p.f13 = 0.5 * (o_xz_pm + o_xz_dm);
    out_p.f12 = 0.5 * (o_xz_pm - o_xz_dm);
    out_p.f15 = 0.5 * (o_yz_pp + o_yz_dp);
    out_p.f18 = 0.5 * (o_yz_pp - o_yz_dp);
    out_p.f17 = 0.5 * (o_yz_pm + o_yz_dm);
    out_p.q16 = 0.5 * (o_yz_pm - o_yz_dm);
    return out_p;
}

fn axis_unit_dir(axis: u32) -> vec3<f32> {
    switch axis {
        case 0u: { return vec3<f32>(1.0, 0.0, 0.0); }
        case 1u: { return vec3<f32>(-1.0, 0.0, 0.0); }
        case 2u: { return vec3<f32>(0.0, 1.0, 0.0); }
        case 3u: { return vec3<f32>(0.0, -1.0, 0.0); }
        case 4u: { return vec3<f32>(0.0, 0.0, 1.0); }
        default: { return vec3<f32>(0.0, 0.0, -1.0); }
    }
}

fn axis_split_sums(p: Pop19, axis_pair: u32) -> vec3<f32> {
    if axis_pair == 0u {
        let s0 = p.f0 + p.f3 + p.f4 + p.f5 + p.f6 + p.f15 + p.q16 + p.f17 + p.f18;
        let sp = p.f1 + p.f7 + p.f9 + p.f11 + p.f13;
        let sm = p.f2 + p.f8 + p.f10 + p.f12 + p.f14;
        return vec3<f32>(s0, sp, sm);
    } else if axis_pair == 1u {
        let s0 = p.f0 + p.f1 + p.f2 + p.f5 + p.f6 + p.f11 + p.f12 + p.f13 + p.f14;
        let sp = p.f3 + p.f7 + p.f8 + p.f15 + p.f17;
        let sm = p.f4 + p.f9 + p.f10 + p.q16 + p.f18;
        return vec3<f32>(s0, sp, sm);
    }
    let s0 = p.f0 + p.f1 + p.f2 + p.f3 + p.f4 + p.f7 + p.f8 + p.f9 + p.f10;
    let sp = p.f5 + p.f11 + p.f12 + p.f15 + p.q16;
    let sm = p.f6 + p.f13 + p.f14 + p.f17 + p.f18;
    return vec3<f32>(s0, sp, sm);
}

fn set_dir_pops(p_in: Pop19, axis_pair: u32, sign_val: i32, eq: Pop19) -> Pop19 {
    var p = p_in;
    if axis_pair == 0u {
        if sign_val > 0 {
            p.f1 = eq.f1; p.f7 = eq.f7; p.f9 = eq.f9; p.f11 = eq.f11; p.f13 = eq.f13;
        } else {
            p.f2 = eq.f2; p.f8 = eq.f8; p.f10 = eq.f10; p.f12 = eq.f12; p.f14 = eq.f14;
        }
    } else if axis_pair == 1u {
        if sign_val > 0 {
            p.f3 = eq.f3; p.f7 = eq.f7; p.f8 = eq.f8; p.f15 = eq.f15; p.f17 = eq.f17;
        } else {
            p.f4 = eq.f4; p.f9 = eq.f9; p.f10 = eq.f10; p.q16 = eq.q16; p.f18 = eq.f18;
        }
    } else {
        if sign_val > 0 {
            p.f5 = eq.f5; p.f11 = eq.f11; p.f12 = eq.f12; p.f15 = eq.f15; p.q16 = eq.q16;
        } else {
            p.f6 = eq.f6; p.f13 = eq.f13; p.f14 = eq.f14; p.f17 = eq.f17; p.f18 = eq.f18;
        }
    }
    return p;
}

// Returns 0: none, 1: discharge aperture, 2: axial motor hub, 3: suction layer
fn classify_port_cell(x: u32, y: u32, z: u32, fp: FanPortGpu) -> u32 {
    let axis = fp.port_cfg.x;
    let axis_pair = axis >> 1u;
    let dir_s = select(-1, 1, (axis & 1u) == 0u);
    let plane = i32(fp.port_cfg.z);
    let has_suction = (fp.port_cfg.w & 1u) != 0u;

    var coord_n = i32(z);
    var da = f32(x) - fp.center_ra.x;
    var db = f32(y) - fp.center_ra.y;
    if axis_pair == 0u {
        coord_n = i32(x);
        da = f32(y) - fp.center_ra.y;
        db = f32(z) - fp.center_ra.z;
    } else if axis_pair == 1u {
        coord_n = i32(y);
        da = f32(x) - fp.center_ra.x;
        db = f32(z) - fp.center_ra.z;
    }

    let is_dis = coord_n == plane;
    let is_suc = has_suction && coord_n == (plane - dir_s);
    if !is_dis && !is_suc {
        return 0u;
    }

    let ra = fp.center_ra.w;
    if fp.port_cfg.y == 0u {
        let r = sqrt(da * da + db * db);
        if r > ra {
            return 0u;
        }
        if r < fp.rb_hub_u_swirl.y {
            return 2u;
        }
    } else {
        let rb = fp.rb_hub_u_swirl.x;
        if abs(da) > ra || abs(db) > rb {
            return 0u;
        }
    }
    return select(3u, 1u, is_dis);
}

fn apply_internal_bcs(p_in: Pop19, x: u32, y: u32, z: u32, d_here: f32) -> Pop19 {
    var p = p_in;
    let np = min(fan_cfg.num_ports, 8u);
    let t_ramp = clamp(
        f32(u.step - min(u.step, fan_cfg.ramp_start)) / max(f32(fan_cfg.ramp_len), 1.0),
        0.0, 1.0
    );
    let blend = 0.5 * (1.0 - cos(3.14159265 * t_ramp));

    for (var i = 0u; i < np; i = i + 1u) {
        let fp = fan_cfg.ports[i];
        let kind = classify_port_cell(x, y, z, fp);
        if kind == 0u {
            continue;
        }
        if kind == 2u {
            let rho_loc = clamp(
                p.f0 + p.f1 + p.f2 + p.f3 + p.f4 + p.f5 + p.f6
                + p.f7 + p.f8 + p.f9 + p.f10 + p.f11 + p.f12 + p.f13 + p.f14
                + p.f15 + p.q16 + p.f17 + p.f18,
                0.85, 1.15
            );
            return feq_pop(rho_loc, 0.0, 0.0, 0.0);
        }
        let axis = fp.port_cfg.x;
        let axis_pair = axis >> 1u;
        let dir_f = select(-1.0, 1.0, (axis & 1u) == 0u);
        let dir_vec = axis_unit_dir(axis);
        let wall_taper = clamp(d_here / 1.2, 0.0, 1.0);
        let u_target = mix(fp.u_ramp.x, fp.rb_hub_u_swirl.z, blend) * wall_taper;
        let rho_op_raw = mix(fp.u_ramp.z, fp.u_ramp.y, blend);
        let rho_op = select(1.0, rho_op_raw, rho_op_raw > 0.5);
        let sums = axis_split_sums(p, axis_pair);
        let s_down = select(sums.y, sums.z, dir_f > 0.0);
        let s_up = select(sums.z, sums.y, dir_f > 0.0);
        if kind == 1u {
            var rho_dis = 1.0;
            var u_n = u_target;
            if d_here >= 1.2 {
                let s_zh = sums.x + 2.0 * s_down;
                let cs = 0.57735027;
                let b_q = 1.0 - u_target - cs * rho_op;
                let disc = max(b_q * b_q + 4.0 * cs * s_zh, 0.0);
                rho_dis = clamp((-b_q + sqrt(disc)) / (2.0 * cs), 0.75, 1.35);
                u_n = clamp(u_target - cs * (rho_dis - rho_op), -0.02, 0.14);
            } else {
                rho_dis = clamp((sums.x + 2.0 * s_down) / max(1.0 - u_target, 0.2), 0.75, 1.35);
            }
            var u_vec = dir_vec * u_n;
            if fp.port_cfg.y == 0u && fp.rb_hub_u_swirl.w > 0.0 {
                let rad_vec = vec3<f32>(f32(x), f32(y), f32(z)) - fp.center_ra.xyz;
                let tan_vec = cross(dir_vec, rad_vec) / max(fp.center_ra.w, 1.0);
                u_vec = u_vec + tan_vec * (u_n * fp.rb_hub_u_swirl.w);
            }
            return feq_pop(rho_dis, u_vec.x, u_vec.y, u_vec.z);
        } else {
            let u_vec = dir_vec * u_target;
            let rho_suc = clamp((sums.x + 2.0 * s_up) / max(1.0 + u_target, 0.2), 0.75, 1.35);
            return feq_pop(rho_suc, u_vec.x, u_vec.y, u_vec.z);
        }
    }

    if x == 0u && zones_cfg.duct_inlet_mode != 0u
        && point_in_patch(x, y, z, zones_cfg.inlet_box_min, zones_cfg.inlet_box_max)
    {
        return apply_open_x_bcs(p, x, y, z);
    }
    if x + 1u == u.nx && zones_cfg.duct_outlet_mode != 0u
        && point_in_patch(x, y, z, zones_cfg.outlet_box_min, zones_cfg.outlet_box_max)
    {
        return apply_open_x_bcs(p, x, y, z);
    }

    let amb = fan_cfg.ambient_face_mask;
    if amb == 0u {
        return p;
    }
    let hit_xm = x == 0u && (amb & 1u) != 0u;
    let hit_xp = x + 1u == u.nx && (amb & 2u) != 0u;
    let hit_ym = y == 0u && (amb & 4u) != 0u;
    let hit_yp = y + 1u == u.ny && (amb & 8u) != 0u;
    let hit_zm = z == 0u && (amb & 16u) != 0u;
    let hit_zp = z + 1u == u.nz && (amb & 32u) != 0u;

    let hit_cnt = u32(hit_xm) + u32(hit_xp) + u32(hit_ym) + u32(hit_yp) + u32(hit_zm) + u32(hit_zp);
    if hit_cnt == 0u {
        return p;
    }
    if hit_cnt >= 2u {
        return feq_pop(1.0, 0.0, 0.0, 0.0);
    }

    var axis_pair = 0u;
    var out_sign = 1;
    if hit_xm { axis_pair = 0u; out_sign = -1; }
    else if hit_xp { axis_pair = 0u; out_sign = 1; }
    else if hit_ym { axis_pair = 1u; out_sign = -1; }
    else if hit_yp { axis_pair = 1u; out_sign = 1; }
    else if hit_zm { axis_pair = 2u; out_sign = -1; }
    else { axis_pair = 2u; out_sign = 1; }

    let sums = axis_split_sums(p, axis_pair);
    let s_out = select(sums.z, sums.y, out_sign > 0);
    let u_out = clamp(-1.0 + sums.x + 2.0 * s_out, -0.15, 0.25);
    var v_vec = vec3<f32>(0.0);
    let u_signed = u_out * f32(out_sign);
    if axis_pair == 0u {
        v_vec.x = u_signed;
        v_vec.y = clamp(0.75 * ((p.f3 - p.f4) + (p.f15 - p.q16) + (p.f17 - p.f18)), -0.08, 0.08);
        v_vec.z = clamp(0.75 * ((p.f5 - p.f6) + (p.f15 - p.f17) + (p.q16 - p.f18)), -0.08, 0.08);
    } else if axis_pair == 1u {
        v_vec.y = u_signed;
        v_vec.x = clamp(0.75 * ((p.f1 - p.f2) + (p.f11 - p.f12) + (p.f13 - p.f14)), -0.08, 0.08);
        v_vec.z = clamp(0.75 * ((p.f5 - p.f6) + (p.f11 - p.f13) + (p.f12 - p.f14)), -0.08, 0.08);
    } else {
        v_vec.z = u_signed;
        v_vec.x = clamp(0.75 * ((p.f1 - p.f2) + (p.f7 - p.f8) + (p.f9 - p.f10)), -0.08, 0.08);
        v_vec.y = clamp(0.75 * ((p.f3 - p.f4) + (p.f7 - p.f9) + (p.f8 - p.f10)), -0.08, 0.08);
    }
    return feq_pop(1.0, v_vec.x, v_vec.y, v_vec.z);
}

fn point_in_patch(x: u32, y: u32, z: u32, bmin: vec4<f32>, bmax: vec4<f32>) -> bool {
    if bmin.w < 0.5 {
        return true;
    }
    let fx = f32(x);
    let fy = f32(y);
    let fz = f32(z);
    return fx >= bmin.x && fx <= bmax.x
        && fy >= bmin.y && fy <= bmax.y
        && fz >= bmin.z && fz <= bmax.z;
}

fn apply_open_x_bcs(p_in: Pop19, x: u32, y: u32, z: u32) -> Pop19 {
    var p = p_in;
    let is_open_x = (u.flags & 1026u) == 0u; // !x_periodic && !is_nested
    if !is_open_x {
        return p;
    }
    if x == 0u {
        let elapsed = f32(u.step - min(u.step, u.ramp_start_step));
        let t_norm = min(elapsed / max(f32(u.ramp_steps), 1.0), 1.0);
        let blend = 0.5 * (1.0 - cos(3.14159265 * t_norm));
        if zones_cfg.duct_inlet_mode == 1u {
            if !point_in_patch(x, y, z, zones_cfg.inlet_box_min, zones_cfg.inlet_box_max) {
                return p;
            }
            let j_x = clamp(zones_cfg.inlet_u_lb, -0.25, 0.25);
            let s0 = p.f0 + p.f3 + p.f4 + p.f5 + p.f6 + p.f15 + p.q16 + p.f17 + p.f18;
            let sm = p.f2 + p.f8 + p.f10 + p.f12 + p.f14;
            let rho_in = clamp(s0 + 2.0 * sm + j_x, 0.5, 2.0);
            let u_in = clamp(j_x / rho_in, -0.25, 0.25);
            return feq_pop(rho_in, u_in, 0.0, 0.0);
        } else if zones_cfg.duct_inlet_mode == 2u {
            if !point_in_patch(x, y, z, zones_cfg.inlet_box_min, zones_cfg.inlet_box_max) {
                return p;
            }
            let rho_in = mix(1.0, clamp(zones_cfg.inlet_rho_lb, 0.5, 2.0), blend);
            let s0 = p.f0 + p.f3 + p.f4 + p.f5 + p.f6 + p.f15 + p.q16 + p.f17 + p.f18;
            let sm = p.f2 + p.f8 + p.f10 + p.f12 + p.f14;
            let ux_in = clamp(1.0 - (s0 + 2.0 * sm) / max(rho_in, 0.5), -0.25, 0.25);
            return feq_pop(rho_in, ux_in, 0.0, 0.0);
        } else if (u.flags & 65536u) == 0u {
            let u_in = mix(u.u_prev_lb, u.u_lb, blend);
            let s0 = p.f0 + p.f3 + p.f4 + p.f5 + p.f6 + p.f15 + p.q16 + p.f17 + p.f18;
            let sm = p.f2 + p.f8 + p.f10 + p.f12 + p.f14;
            let rho_in = (s0 + 2.0 * sm) / max(1.0 - u_in, 0.1);
            return feq_pop(rho_in, u_in, 0.0, 0.0);
        }
        return p;
    }
    if x + 1u == u.nx {
        if zones_cfg.duct_outlet_mode == 1u {
            if !point_in_patch(x, y, z, zones_cfg.outlet_box_min, zones_cfg.outlet_box_max) {
                return p;
            }
            let rho_out = clamp(zones_cfg.outlet_rho_lb, 0.5, 2.0);
            let s0 = p.f0 + p.f3 + p.f4 + p.f5 + p.f6 + p.f15 + p.q16 + p.f17 + p.f18;
            let sp = p.f1 + p.f7 + p.f9 + p.f11 + p.f13;
            let ux_out = clamp(-1.0 + (s0 + 2.0 * sp) / rho_out, -0.20, 0.25);
            let uy_t = clamp(0.75 * ((p.f3 - p.f4) + (p.f15 - p.q16) + (p.f17 - p.f18)), -0.08, 0.08);
            let uz_t = clamp(0.75 * ((p.f5 - p.f6) + (p.f15 - p.f17) + (p.q16 - p.f18)), -0.08, 0.08);
            return feq_pop(rho_out, ux_out, uy_t, uz_t);
        } else if (u.flags & 65536u) == 0u {
            let s0 = p.f0 + p.f3 + p.f4 + p.f5 + p.f6 + p.f15 + p.q16 + p.f17 + p.f18;
            let sp = p.f1 + p.f7 + p.f9 + p.f11 + p.f13;
            let ux_out = clamp(-1.0 + s0 + 2.0 * sp, 0.0, 0.25);
            let eq = feq_pop(1.0, ux_out, 0.0, 0.0);
            p.f2 = eq.f2;
            p.f8 = eq.f8;
            p.f10 = eq.f10;
            p.f12 = eq.f12;
            p.f14 = eq.f14;
        }
    }
    return p;
}

@compute @workgroup_size(64, 1, 1)
fn even_main(
    @builtin(local_invocation_index) lid: u32,
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(num_workgroups) nwg: vec3<u32>,
) {
    let tile_idx = wid.x + wid.y * nwg.x;
    if tile_idx >= u.num_active_tiles {
        return;
    }
    let packed = active_tiles[tile_idx];
    let tile_x = (packed & 0xffu) * 64u;
    let x = tile_x + lid;
    if x >= u.nx {
        return;
    }
    let y = (packed >> 8u) & 0x7ffu;
    let z = (packed >> 19u) & 0x7ffu;
    let flag = packed >> 30u;

    let n = u.n_cells;
    let idx = x + u.nx * (y + u.ny * z);
    var d_here = 3.0;
    let pure_interior = flag == 0u;
    if !pure_interior {
        d_here = sdf[idx];
        if d_here < 0.0 {
            return;
        }
    }

    var p: Pop19;
    p.f0  = read_f(idx, 0u);
    p.f1  = read_f(1u * n + idx, 1u);
    p.f2  = read_f(2u * n + idx, 2u);
    p.f3  = read_f(3u * n + idx, 3u);
    p.f4  = read_f(4u * n + idx, 4u);
    p.f5  = read_f(5u * n + idx, 5u);
    p.f6  = read_f(6u * n + idx, 6u);
    p.f7  = read_f(7u * n + idx, 7u);
    p.f8  = read_f(8u * n + idx, 8u);
    p.f9  = read_f(9u * n + idx, 9u);
    p.f10 = read_f(10u * n + idx, 10u);
    p.f11 = read_f(11u * n + idx, 11u);
    p.f12 = read_f(12u * n + idx, 12u);
    p.f13 = read_f(13u * n + idx, 13u);
    p.f14 = read_f(14u * n + idx, 14u);
    p.f15 = read_f(15u * n + idx, 15u);
    p.q16 = read_f(16u * n + idx, 16u);
    p.f17 = read_f(17u * n + idx, 17u);
    p.f18 = read_f(18u * n + idx, 18u);

    if !pure_interior {
        if (u.flags & 65536u) != 0u {
            p = apply_internal_bcs(p, x, y, z, d_here);
        } else {
            p = apply_open_x_bcs(p, x, y, z);
        }
    }

    let post = collide_cumulant_cell(p, x, y, z, idx, d_here, pure_interior);

    // Even AA step stores f_post[q] into opposite slot `opp(q)` in place
    write_f(idx, 0u, post.f0);
    write_f(2u * n + idx, 2u, post.f1);
    write_f(1u * n + idx, 1u, post.f2);
    write_f(4u * n + idx, 4u, post.f3);
    write_f(3u * n + idx, 3u, post.f4);
    write_f(6u * n + idx, 6u, post.f5);
    write_f(5u * n + idx, 5u, post.f6);
    write_f(10u * n + idx, 10u, post.f7);
    write_f(9u * n + idx, 9u, post.f8);
    write_f(8u * n + idx, 8u, post.f9);
    write_f(7u * n + idx, 7u, post.f10);
    write_f(14u * n + idx, 14u, post.f11);
    write_f(13u * n + idx, 13u, post.f12);
    write_f(12u * n + idx, 12u, post.f13);
    write_f(11u * n + idx, 11u, post.f14);
    write_f(18u * n + idx, 18u, post.f15);
    write_f(17u * n + idx, 17u, post.q16);
    write_f(16u * n + idx, 16u, post.f17);
    write_f(15u * n + idx, 15u, post.f18);
}

fn pull_odd_boundary(x: u32, y: u32, z: u32, idx: u32, q: u32) -> f32 {
    let n = u.n_cells;
    let nx = i32(u.nx);
    let ny = i32(u.ny);
    let nz = i32(u.nz);

    var bx = i32(x) - EX[q];
    var by = i32(y) - EY[q];
    var bz = i32(z) - EZ[q];

    if (u.flags & 2u) != 0u {
        if bx < 0 { bx = bx + nx; } else if bx >= nx { bx = bx - nx; }
    }
    if (u.flags & 4u) != 0u {
        if by < 0 { by = by + ny; } else if by >= ny { by = by - ny; }
    }
    if (u.flags & 1u) != 0u {
        if bz < 0 { bz = bz + nz; } else if bz >= nz { bz = bz - nz; }
    }

    if bx >= 0 && bx < nx && by >= 0 && by < ny && bz >= 0 && bz < nz {
        let nb_idx = u32(bx) + u.nx * (u32(by) + u.ny * u32(bz));
        let opp_q = OPP[q];
        return read_f(opp_q * n + nb_idx, opp_q);
    }

    if (u.flags & 65536u) != 0u {
        let amb = fan_cfg.ambient_face_mask;
        var crossed_noslip = false;
        if bx < 0 && (amb & 1u) == 0u { crossed_noslip = true; }
        if bx >= nx && (amb & 2u) == 0u { crossed_noslip = true; }
        if by < 0 && (amb & 4u) == 0u { crossed_noslip = true; }
        if by >= ny && (amb & 8u) == 0u { crossed_noslip = true; }
        if bz < 0 && (amb & 16u) == 0u { crossed_noslip = true; }
        if bz >= nz && (amb & 32u) == 0u { crossed_noslip = true; }
        if crossed_noslip {
            return read_f(q * n + idx, q);
        }
        return W[q];
    }

    if by < 0 && (u.flags & 256u) != 0u && bx >= 0 && bx < nx && bz >= 0 && bz < nz {
        let eu = f32(EX[q]) * u.bottom_ux + f32(EZ[q]) * u.bottom_uz;
        return read_f(q * n + idx, q) + 6.0 * W[q] * eu;
    }

    if (u.flags & 1024u) == 0u && (bx < 0 || bx >= nx) {
        return W[q];
    }
    if bx < 0 || bx >= nx || ((u.flags & 1024u) != 0u) {
        let opp_q = OPP[q];
        return read_f(opp_q * n + idx, opp_q);
    }

    var q_src = q;
    if by < 0 {
        if (u.flags & 256u) != 0u {
            let eu = f32(EX[q]) * u.bottom_ux + f32(EZ[q]) * u.bottom_uz;
            return read_f(q * n + idx, q) + 6.0 * W[q] * eu;
        }
        q_src = REFLECT_Y[q_src];
    } else if by >= ny {
        if (u.flags & 512u) != 0u {
            let eu = f32(EX[q]) * u.top_ux + f32(EZ[q]) * u.top_uz;
            return read_f(q * n + idx, q) + 6.0 * W[q] * eu;
        }
        q_src = REFLECT_Y[q_src];
    }
    if bz < 0 || bz >= nz {
        q_src = REFLECT_Z[q_src];
    }

    var rx = i32(x) - EX[q_src];
    if (u.flags & 2u) != 0u {
        if rx < 0 { rx = rx + nx; } else if rx >= nx { rx = rx - nx; }
    } else {
        rx = clamp(rx, 0, nx - 1);
    }
    let ry = clamp(by, 0, ny - 1);
    let rz = clamp(bz, 0, nz - 1);
    let r_idx = u32(rx) + u.nx * (u32(ry) + u.ny * u32(rz));
    let opp_src = OPP[q_src];
    return read_f(opp_src * n + r_idx, opp_src);
}

fn push_odd_boundary(x: u32, y: u32, z: u32, idx: u32, q: u32, val: f32) {
    let n = u.n_cells;
    let nx = i32(u.nx);
    let ny = i32(u.ny);
    let nz = i32(u.nz);

    var bx = i32(x) + EX[q];
    var by = i32(y) + EY[q];
    var bz = i32(z) + EZ[q];

    if (u.flags & 2u) != 0u {
        if bx < 0 { bx = bx + nx; } else if bx >= nx { bx = bx - nx; }
    }
    if (u.flags & 4u) != 0u {
        if by < 0 { by = by + ny; } else if by >= ny { by = by - ny; }
    }
    if (u.flags & 1u) != 0u {
        if bz < 0 { bz = bz + nz; } else if bz >= nz { bz = bz - nz; }
    }

    if bx >= 0 && bx < nx && by >= 0 && by < ny && bz >= 0 && bz < nz {
        let t_idx = u32(bx) + u.nx * (u32(by) + u.ny * u32(bz));
        write_f(q * n + t_idx, q, val);
        return;
    }

    if (u.flags & 65536u) != 0u {
        let amb = fan_cfg.ambient_face_mask;
        var crossed_noslip = false;
        if bx < 0 && (amb & 1u) == 0u { crossed_noslip = true; }
        if bx >= nx && (amb & 2u) == 0u { crossed_noslip = true; }
        if by < 0 && (amb & 4u) == 0u { crossed_noslip = true; }
        if by >= ny && (amb & 8u) == 0u { crossed_noslip = true; }
        if bz < 0 && (amb & 16u) == 0u { crossed_noslip = true; }
        if bz >= nz && (amb & 32u) == 0u { crossed_noslip = true; }
        if crossed_noslip {
            let opp_q = OPP[q];
            write_f(opp_q * n + idx, opp_q, val);
        }
        return;
    }

    if bx < 0 || bx >= nx {
        return;
    }

    var q_ref = q;
    if by < 0 {
        if (u.flags & 256u) != 0u {
            let opp_q = OPP[q];
            let eu = f32(EX[opp_q]) * u.bottom_ux + f32(EZ[opp_q]) * u.bottom_uz;
            write_f(opp_q * n + idx, opp_q, val + 6.0 * W[opp_q] * eu);
            return;
        }
        q_ref = REFLECT_Y[q_ref];
    } else if by >= ny {
        if (u.flags & 512u) != 0u {
            let opp_q = OPP[q];
            let eu = f32(EX[opp_q]) * u.top_ux + f32(EZ[opp_q]) * u.top_uz;
            write_f(opp_q * n + idx, opp_q, val + 6.0 * W[opp_q] * eu);
            return;
        }
        q_ref = REFLECT_Y[q_ref];
    }
    if bz < 0 || bz >= nz {
        q_ref = REFLECT_Z[q_ref];
    }

    let tx = clamp(bx, 0, nx - 1);
    let ty = clamp(by, 0, ny - 1);
    let tz = clamp(bz, 0, nz - 1);
    let t_idx = u32(tx) + u.nx * (u32(ty) + u.ny * u32(tz));
    write_f(q_ref * n + t_idx, q_ref, val);
}

@compute @workgroup_size(64, 1, 1)
fn odd_main(
    @builtin(local_invocation_index) lid: u32,
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(num_workgroups) nwg: vec3<u32>,
) {
    let tile_idx = wid.x + wid.y * nwg.x;
    if tile_idx >= u.num_active_tiles {
        return;
    }
    let packed = active_tiles[tile_idx];
    let tile_x = (packed & 0xffu) * 64u;
    let x = tile_x + lid;
    if x >= u.nx {
        return;
    }
    let y = (packed >> 8u) & 0x7ffu;
    let z = (packed >> 19u) & 0x7ffu;
    let flag = packed >> 30u;

    let n = u.n_cells;
    let nx_u = u.nx;
    let sy = nx_u;
    let sz = nx_u * u.ny;
    let idx = x + sy * y + sz * z;
    let pure_interior = flag == 0u;

    var d_here = 3.0;
    var p: Pop19;

    if pure_interior {
        // Pure interior fast path: zero SDF reads, zero bounds checks
        p.f0  = read_f(idx, 0u);
        p.f1  = read_f(2u * n + idx - 1u, 2u);
        p.f2  = read_f(1u * n + idx + 1u, 1u);
        p.f3  = read_f(4u * n + idx - sy, 4u);
        p.f4  = read_f(3u * n + idx + sy, 3u);
        p.f5  = read_f(6u * n + idx - sz, 6u);
        p.f6  = read_f(5u * n + idx + sz, 5u);
        p.f7  = read_f(10u * n + idx - 1u - sy, 10u);
        p.f8  = read_f(9u * n + idx + 1u - sy, 9u);
        p.f9  = read_f(8u * n + idx - 1u + sy, 8u);
        p.f10 = read_f(7u * n + idx + 1u + sy, 7u);
        p.f11 = read_f(14u * n + idx - 1u - sz, 14u);
        p.f12 = read_f(13u * n + idx + 1u - sz, 13u);
        p.f13 = read_f(12u * n + idx - 1u + sz, 12u);
        p.f14 = read_f(11u * n + idx + 1u + sz, 11u);
        p.f15 = read_f(18u * n + idx - sy - sz, 18u);
        p.q16 = read_f(17u * n + idx + sy - sz, 17u);
        p.f17 = read_f(16u * n + idx - sy + sz, 16u);
        p.f18 = read_f(15u * n + idx + sy + sz, 15u);

        let post = collide_cumulant_cell(p, x, y, z, idx, 3.0, true);

        write_f(idx, 0u, post.f0);
        write_f(1u * n + idx + 1u, 1u, post.f1);
        write_f(2u * n + idx - 1u, 2u, post.f2);
        write_f(3u * n + idx + sy, 3u, post.f3);
        write_f(4u * n + idx - sy, 4u, post.f4);
        write_f(5u * n + idx + sz, 5u, post.f5);
        write_f(6u * n + idx - sz, 6u, post.f6);
        write_f(7u * n + idx + 1u + sy, 7u, post.f7);
        write_f(8u * n + idx - 1u + sy, 8u, post.f8);
        write_f(9u * n + idx + 1u - sy, 9u, post.f9);
        write_f(10u * n + idx - 1u - sy, 10u, post.f10);
        write_f(11u * n + idx + 1u + sz, 11u, post.f11);
        write_f(12u * n + idx - 1u + sz, 12u, post.f12);
        write_f(13u * n + idx + 1u - sz, 13u, post.f13);
        write_f(14u * n + idx - 1u - sz, 14u, post.f14);
        write_f(15u * n + idx + sy + sz, 15u, post.f15);
        write_f(16u * n + idx - sy + sz, 16u, post.q16);
        write_f(17u * n + idx + sy - sz, 17u, post.f17);
        write_f(18u * n + idx - sy - sz, 18u, post.f18);
    } else {
        d_here = sdf[idx];
        if d_here < 0.0 {
            return;
        }
        p.f0  = read_f(idx, 0u);
        p.f1  = pull_odd_boundary(x, y, z, idx, 1u);
        p.f2  = pull_odd_boundary(x, y, z, idx, 2u);
        p.f3  = pull_odd_boundary(x, y, z, idx, 3u);
        p.f4  = pull_odd_boundary(x, y, z, idx, 4u);
        p.f5  = pull_odd_boundary(x, y, z, idx, 5u);
        p.f6  = pull_odd_boundary(x, y, z, idx, 6u);
        p.f7  = pull_odd_boundary(x, y, z, idx, 7u);
        p.f8  = pull_odd_boundary(x, y, z, idx, 8u);
        p.f9  = pull_odd_boundary(x, y, z, idx, 9u);
        p.f10 = pull_odd_boundary(x, y, z, idx, 10u);
        p.f11 = pull_odd_boundary(x, y, z, idx, 11u);
        p.f12 = pull_odd_boundary(x, y, z, idx, 12u);
        p.f13 = pull_odd_boundary(x, y, z, idx, 13u);
        p.f14 = pull_odd_boundary(x, y, z, idx, 14u);
        p.f15 = pull_odd_boundary(x, y, z, idx, 15u);
        p.q16 = pull_odd_boundary(x, y, z, idx, 16u);
        p.f17 = pull_odd_boundary(x, y, z, idx, 17u);
        p.f18 = pull_odd_boundary(x, y, z, idx, 18u);

        if (u.flags & 65536u) != 0u {
            p = apply_internal_bcs(p, x, y, z, d_here);
        } else {
            p = apply_open_x_bcs(p, x, y, z);
        }
        let post = collide_cumulant_cell(p, x, y, z, idx, d_here, false);

        write_f(idx, 0u, post.f0);
        push_odd_boundary(x, y, z, idx, 1u, post.f1);
        push_odd_boundary(x, y, z, idx, 2u, post.f2);
        push_odd_boundary(x, y, z, idx, 3u, post.f3);
        push_odd_boundary(x, y, z, idx, 4u, post.f4);
        push_odd_boundary(x, y, z, idx, 5u, post.f5);
        push_odd_boundary(x, y, z, idx, 6u, post.f6);
        push_odd_boundary(x, y, z, idx, 7u, post.f7);
        push_odd_boundary(x, y, z, idx, 8u, post.f8);
        push_odd_boundary(x, y, z, idx, 9u, post.f9);
        push_odd_boundary(x, y, z, idx, 10u, post.f10);
        push_odd_boundary(x, y, z, idx, 11u, post.f11);
        push_odd_boundary(x, y, z, idx, 12u, post.f12);
        push_odd_boundary(x, y, z, idx, 13u, post.f13);
        push_odd_boundary(x, y, z, idx, 14u, post.f14);
        push_odd_boundary(x, y, z, idx, 15u, post.f15);
        push_odd_boundary(x, y, z, idx, 16u, post.q16);
        push_odd_boundary(x, y, z, idx, 17u, post.f17);
        push_odd_boundary(x, y, z, idx, 18u, post.f18);
    }
}

@compute @workgroup_size(64, 1, 1)
fn macro_stats_main(
    @builtin(local_invocation_index) lid: u32,
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(num_workgroups) nwg: vec3<u32>,
) {
    let wg_linear = wid.x + wid.y * nwg.x;
    let idx = wg_linear * 64u + lid;
    var m = 0.0;
    var fl = 0u;
    var bad = 0u;
    var f_rho = 0.0;
    var f_u = 0.0;
    var f_cnt = 0u;
    var a_rho = 0.0;
    var a_cnt = 0u;
    var pk_u = 0.0;
    var j_u = 0.0;
    var j_cnt = 0u;
    var f_p_cnt = 0u;

    let internal_mode = (u.flags & 65536u) != 0u;
    let np = select(0u, min(fan_cfg.num_ports, 8u), internal_mode);
    var max_port_u = 0.0;
    var any_suction = false;
    if internal_mode {
        for (var pi = 0u; pi < np; pi = pi + 1u) {
            max_port_u = max(max_port_u, fan_cfg.ports[pi].rb_hub_u_swirl.z);
            if (fan_cfg.ports[pi].port_cfg.w & 1u) != 0u {
                any_suction = true;
            }
        }
    }

    if idx < u.n_cells && sdf[idx] >= 0.0 {
        fl = 1u;
        let mf = macro_field[idx];
        let bad_x = (bitcast<u32>(mf.x) & 0x7f800000u) == 0x7f800000u;
        let bad_y = (bitcast<u32>(mf.y) & 0x7f800000u) == 0x7f800000u;
        let bad_z = (bitcast<u32>(mf.z) & 0x7f800000u) == 0x7f800000u;
        let bad_w = (bitcast<u32>(mf.w) & 0x7f800000u) == 0x7f800000u;
        let is_bad = bad_x || bad_y || bad_z || bad_w
            || mf.w <= 0.01 || abs(mf.x) > 1.0e5 || abs(mf.y) > 1.0e5 || abs(mf.z) > 1.0e5 || abs(mf.w) > 1.0e5;
        if is_bad {
            bad = 1u;
        } else {
            m = mf.w;
            if internal_mode {
                let nx_u = u.nx;
                let ny_u = u.ny;
                let x = idx % nx_u;
                let rem = idx / nx_u;
                let y = rem % ny_u;
                let z = rem / ny_u;

                var port_kind = 0u;
                var port_dir = vec3<f32>(0.0);
                var port_cfg_w = 0u;
                for (var pi = 0u; pi < np; pi = pi + 1u) {
                    let fp = fan_cfg.ports[pi];
                    let k = classify_port_cell(x, y, z, fp);
                    if k != 0u {
                        port_kind = k;
                        port_dir = axis_unit_dir(fp.port_cfg.x);
                        port_cfg_w = fp.port_cfg.w;
                        break;
                    }
                }
                if port_kind == 1u {
                    if (port_cfg_w & 2u) == 0u {
                        f_u = dot(mf.xyz, port_dir);
                        f_cnt = 1u;
                        if sdf[idx] >= 1.2 {
                            f_rho = mf.w;
                            f_p_cnt = 1u;
                        }
                    }
                } else if port_kind == 3u {
                    if any_suction {
                        a_rho = mf.w;
                        a_cnt = 1u;
                    }
                } else if port_kind == 0u {
                    let amb = fan_cfg.ambient_face_mask;
                    var on_amb = false;
                    var out_u = -1.0;
                    if x == 0u && (amb & 1u) != 0u { on_amb = true; out_u = max(out_u, -mf.x); }
                    if x + 1u == nx_u && (amb & 2u) != 0u { on_amb = true; out_u = max(out_u, mf.x); }
                    if y == 0u && (amb & 4u) != 0u { on_amb = true; out_u = max(out_u, -mf.y); }
                    if y + 1u == ny_u && (amb & 8u) != 0u { on_amb = true; out_u = max(out_u, mf.y); }
                    if z == 0u && (amb & 16u) != 0u { on_amb = true; out_u = max(out_u, -mf.z); }
                    if z + 1u == u.nz && (amb & 32u) != 0u { on_amb = true; out_u = max(out_u, mf.z); }
                    if on_amb && !any_suction {
                        a_rho = mf.w;
                        a_cnt = 1u;
                    }
                    let spd = length(mf.xyz);
                    pk_u = spd;
                    let exit_thresh = max(0.25 * max_port_u, 0.0005);
                    let core_thresh = max(1.25 * max_port_u, 0.004);
                    if on_amb && out_u > exit_thresh {
                        j_u = out_u;
                        j_cnt = 1u;
                    } else if spd > core_thresh {
                        j_u = spd;
                        j_cnt = 1u;
                    }
                }
            }
        }
    }

    wg_mass[lid] = m;
    wg_fluid[lid] = fl;
    wg_bad[lid] = bad;
    wg_fan_rho[lid] = f_rho;
    wg_fan_u[lid] = f_u;
    wg_fan_cnt[lid] = f_cnt;
    wg_amb_rho[lid] = a_rho;
    wg_amb_cnt[lid] = a_cnt;
    wg_peak_u[lid] = pk_u;
    wg_jet_u[lid] = j_u;
    wg_jet_cnt[lid] = j_cnt;
    wg_fan_p_cnt[lid] = f_p_cnt;
    workgroupBarrier();

    for (var s = 32u; s > 0u; s = s >> 1u) {
        if lid < s {
            wg_mass[lid] = wg_mass[lid] + wg_mass[lid + s];
            wg_fluid[lid] = wg_fluid[lid] + wg_fluid[lid + s];
            wg_bad[lid] = wg_bad[lid] + wg_bad[lid + s];
            wg_fan_rho[lid] = wg_fan_rho[lid] + wg_fan_rho[lid + s];
            wg_fan_u[lid] = wg_fan_u[lid] + wg_fan_u[lid + s];
            wg_fan_cnt[lid] = wg_fan_cnt[lid] + wg_fan_cnt[lid + s];
            wg_amb_rho[lid] = wg_amb_rho[lid] + wg_amb_rho[lid + s];
            wg_amb_cnt[lid] = wg_amb_cnt[lid] + wg_amb_cnt[lid + s];
            wg_peak_u[lid] = max(wg_peak_u[lid], wg_peak_u[lid + s]);
            wg_jet_u[lid] = wg_jet_u[lid] + wg_jet_u[lid + s];
            wg_jet_cnt[lid] = wg_jet_cnt[lid] + wg_jet_cnt[lid + s];
            wg_fan_p_cnt[lid] = wg_fan_p_cnt[lid] + wg_fan_p_cnt[lid + s];
        }
        workgroupBarrier();
    }

    let num_macro_wgs = (u.n_cells + 63u) >> 6u;
    if lid == 0u && wg_linear < num_macro_wgs {
        partial_reduce[u.num_boundary_wgs + wg_linear] = PartialReduce(
            0.0,
            0.0,
            0.0,
            wg_mass[0],
            wg_fluid[0],
            wg_bad[0],
            wg_fan_rho[0],
            wg_fan_u[0],
            wg_fan_cnt[0],
            wg_amb_rho[0],
            wg_amb_cnt[0],
            wg_peak_u[0],
            wg_jet_u[0],
            wg_jet_cnt[0],
            0u,
            wg_fan_p_cnt[0],
            0.0,
            0.0,
            0.0,
            0.0,
        );
    }
}
