// Production 8x8x8 Sparse Brick In-Place AA-Pattern D3Q19 HRR-Cumulant + WALE GPU LBM Shader.
// Only active bricks (fluid + 1-brick wall/octree halo) occupy distribution VRAM.
// Solid interior and quiescent far-field bricks carry slot = -1 (ZERO VRAM in f_buf_a/f_buf_b/macro/vel!).
// Supports full Dynamic HRR-Cumulant collision, WALE SGS turbulence across brick boundaries,
// Zou-He inlet, convective/sponge outlet, MovingBelt/NoSlip/FreeSlip ground, periodic walls,
// and GPU per-brick Q-criterion / vorticity error indicator for dynamic 3D Octree AMR.

struct SparseAaUniforms {
    nx: u32,                // Global virtual grid nx (multiple of 8)
    ny: u32,                // Global virtual grid ny (multiple of 8)
    nz: u32,                // Global virtual grid nz (multiple of 8)
    pool_cells: u32,        // num_active_bricks * 512
    bx: u32,                // nx / 8
    by: u32,                // ny / 8
    bz: u32,                // nz / 8
    num_active_bricks: u32,
    step: u32,
    ramp_start_step: u32,
    ramp_steps: u32,
    // bit0: z_per, bit1: x_per, bit2: y_per, bit3: use_bouzidi, bit4: use_quad_bouzidi,
    // bit5: cumulant, bit6: write_macro, bit7: collect_forces, bit8: bottom_noslip,
    // bit9: top_noslip, bit10: is_octree_child, bit11: disable_sponges,
    // bits 12..13: turb_mode (0=none, 1=smag, 2=wale, 3=wmles),
    // bit14: has_vel_buf, bit15: parity (0=even, 1=odd)
    flags: u32,
    u_lb: f32,
    u_prev_lb: f32,
    tau_0: f32,
    smagorinsky_cs: f32,
    force_x: f32,
    force_y: f32,
    force_z: f32,
    _pad0: f32,
    bottom_ux: f32,
    bottom_uy: f32,
    bottom_uz: f32,
    _pad1: f32,
    top_ux: f32,
    top_uy: f32,
    top_uz: f32,
    _pad2: f32,
};

@group(0) @binding(0) var<uniform> u: SparseAaUniforms;
@group(0) @binding(1) var<storage, read_write> f_buf_a: array<f32>;        // [10 * pool_cells]
@group(0) @binding(2) var<storage, read_write> f_buf_b: array<f32>;        // [9 * pool_cells]
@group(0) @binding(3) var<storage, read> brick_neighbors: array<i32>;      // [num_active_bricks * 27]
@group(0) @binding(4) var<storage, read> brick_coords: array<vec4<u32>>;   // [num_active_bricks] -> (bix,biy,biz,flags)
@group(0) @binding(5) var<storage, read> sdf_pool: array<f32>;             // [pool_cells]
@group(0) @binding(6) var<storage, read_write> macro_pool: array<vec4<f32>>; // [pool_cells]
@group(0) @binding(7) var<storage, read> vel_in: array<vec4<f32>>;         // [pool_cells]
@group(0) @binding(8) var<storage, read_write> vel_out: array<vec4<f32>>;  // [pool_cells]
@group(0) @binding(9) var<storage, read_write> brick_metrics: array<vec4<f32>>; // [num_active_bricks]

const BRICK_CELLS: u32 = 512u;

const EX = array<i32, 19>(0, 1, -1, 0, 0, 0, 0, 1, -1, 1, -1, 1, -1, 1, -1, 0, 0, 0, 0);
const EY = array<i32, 19>(0, 0, 0, 1, -1, 0, 0, 1, 1, -1, -1, 0, 0, 0, 0, 1, -1, 1, -1);
const EZ = array<i32, 19>(0, 0, 0, 0, 0, 1, -1, 0, 0, 0, 0, 1, 1, -1, -1, 1, 1, -1, -1);
const OPP = array<u32, 19>(0u, 2u, 1u, 4u, 3u, 6u, 5u, 10u, 9u, 8u, 7u, 14u, 13u, 12u, 11u, 18u, 17u, 16u, 15u);
const REFLECT_Y = array<u32, 19>(0u, 1u, 2u, 4u, 3u, 5u, 6u, 9u, 10u, 7u, 8u, 11u, 12u, 13u, 14u, 16u, 15u, 18u, 17u);
const REFLECT_Z = array<u32, 19>(0u, 1u, 2u, 3u, 4u, 6u, 5u, 7u, 8u, 9u, 10u, 13u, 14u, 11u, 12u, 17u, 18u, 15u, 16u);
const W = array<f32, 19>(
    0.3333333333,
    0.0555555556, 0.0555555556, 0.0555555556, 0.0555555556, 0.0555555556, 0.0555555556,
    0.0277777778, 0.0277777778, 0.0277777778, 0.0277777778,
    0.0277777778, 0.0277777778, 0.0277777778, 0.0277777778,
    0.0277777778, 0.0277777778, 0.0277777778, 0.0277777778,
);

struct Pop19 {
    f0: f32,
    f1: f32, f2: f32, f3: f32, f4: f32, f5: f32, f6: f32,
    f7: f32, f8: f32, f9: f32, f10: f32,
    f11: f32, f12: f32, f13: f32, f14: f32,
    f15: f32, q16: f32, f17: f32, f18: f32,
};

struct TurbResult {
    nu_t: f32,
    s_xx: f32,
    s_yy: f32,
    s_zz: f32,
    s_xy: f32,
    s_xz: f32,
    s_yz: f32,
};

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

fn unpack_vel(p_idx: u32) -> vec3<f32> {
    return vel_in[p_idx].xyz;
}

fn pack_vel(v: vec3<f32>, drho: f32) -> vec4<f32> {
    return vec4<f32>(v.x, v.y, v.z, drho);
}

// Fast O(1) brick-local neighbor pool index lookup via L1-cached 27-entry neighbor table.
// Returns -1 if neighbor brick is not allocated or outside non-periodic domain.
fn neighbor_pool_idx(slot: u32, lx: i32, ly: i32, lz: i32, dx: i32, dy: i32, dz: i32) -> i32 {
    let nlx = lx + dx;
    let nly = ly + dy;
    let nlz = lz + dz;
    var dbx = 1;
    var dby = 1;
    var dbz = 1;
    var flx = nlx;
    var fly = nly;
    var flz = nlz;
    if nlx < 0 { dbx = 0; flx = 7; } else if nlx >= 8 { dbx = 2; flx = 0; }
    if nly < 0 { dby = 0; fly = 7; } else if nly >= 8 { dby = 2; fly = 0; }
    if nlz < 0 { dbz = 0; flz = 7; } else if nlz >= 8 { dbz = 2; flz = 0; }
    let nb_slot = select(
        brick_neighbors[slot * 27u + u32(dbx + 3 * (dby + 3 * dbz))],
        i32(slot),
        dbx == 1 && dby == 1 && dbz == 1,
    );
    if nb_slot < 0 {
        return -1;
    }
    return nb_slot * 512 + flx + 8 * fly + 64 * flz;
}

fn grad_1d_sparse(
    uc: vec3<f32>,
    d_here: f32,
    ip: i32,
    im: i32,
    allow_wall_slip: bool,
) -> vec3<f32> {
    let has_p = ip >= 0;
    let has_m = im >= 0;
    let fp = has_p && sdf_pool[u32(ip)] >= 0.0;
    let fm = has_m && sdf_pool[u32(im)] >= 0.0;
    if fp && fm {
        return 0.5 * (unpack_vel(u32(ip)) - unpack_vel(u32(im)));
    }
    if fp && has_m {
        if allow_wall_slip {
            return unpack_vel(u32(ip)) - uc;
        }
        let qw = clamp(d_here / max(d_here - sdf_pool[u32(im)], 1.0e-4), 0.35, 1.0);
        let up = unpack_vel(u32(ip));
        return (qw / (1.0 + qw)) * (up - uc) + (1.0 / (qw * (1.0 + qw))) * uc;
    }
    if fm && has_p {
        if allow_wall_slip {
            return uc - unpack_vel(u32(im));
        }
        let qw = clamp(d_here / max(d_here - sdf_pool[u32(ip)], 1.0e-4), 0.35, 1.0);
        let um = unpack_vel(u32(im));
        return (qw / (1.0 + qw)) * (uc - um) - (1.0 / (qw * (1.0 + qw))) * uc;
    }
    if fp {
        return unpack_vel(u32(ip)) - uc;
    }
    if fm {
        return uc - unpack_vel(u32(im));
    }
    return vec3<f32>(0.0);
}

fn wale_nu_sparse(slot: u32, lx: i32, ly: i32, lz: i32, p_idx: u32, d_here: f32) -> TurbResult {
    let uc = unpack_vel(p_idx);
    let allow_wall_slip = ((u.flags >> 12u) & 3u) == 3u;

    let ixp = neighbor_pool_idx(slot, lx, ly, lz,  1,  0,  0);
    let ixm = neighbor_pool_idx(slot, lx, ly, lz, -1,  0,  0);
    let iyp = neighbor_pool_idx(slot, lx, ly, lz,  0,  1,  0);
    let iym = neighbor_pool_idx(slot, lx, ly, lz,  0, -1,  0);
    let izp = neighbor_pool_idx(slot, lx, ly, lz,  0,  0,  1);
    let izm = neighbor_pool_idx(slot, lx, ly, lz,  0,  0, -1);

    let dudx = grad_1d_sparse(uc, d_here, ixp, ixm, allow_wall_slip);
    let dudy = grad_1d_sparse(uc, d_here, iyp, iym, allow_wall_slip);
    let dudz = grad_1d_sparse(uc, d_here, izp, izm, allow_wall_slip);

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
            nu_t = 0.105625 * (sd_sq * sd_sq_sqrt) / denom;
        }
    }
    return TurbResult(nu_t, g00, g11, g22, s01, s02, s12);
}

fn collide_hrr_cumulant_sparse(
    p: Pop19,
    slot: u32,
    lx: i32,
    ly: i32,
    lz: i32,
    gx: u32,
    gy: u32,
    p_idx: u32,
    d_here: f32,
) -> Pop19 {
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
    let fx = u.force_x;
    let fy = u.force_y;
    let fz = u.force_z;
    let ux = (m100 + 0.5 * fx) * inv_rho;
    let uy = (m010 + 0.5 * fy) * inv_rho;
    let uz = (m001 + 0.5 * fz) * inv_rho;

    if (u.flags & 64u) != 0u {
        macro_pool[p_idx] = vec4<f32>(ux, uy, uz, rho);
    }
    if (u.flags & 16384u) != 0u {
        vel_out[p_idx] = pack_vel(vec3<f32>(ux, uy, uz), rho - 1.0);
    }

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
    } else if turb_mode >= 2u && (u.flags & 16384u) != 0u {
        tr_res = wale_nu_sparse(slot, lx, ly, lz, p_idx, d_here);
        tau_eff = clamp(u.tau_0 + 3.0 * tr_res.nu_t, 0.500001, 5.0);
        hrr_active = true;
    }

    var rho_target = rho;
    var uy_eff = uy;
    let skip_sponges = (u.flags & 3074u) != 0u; // x_periodic | is_octree_child | disable_sponges
    if !skip_sponges {
        if gx < 4u {
            let s_in = 1.0 - f32(gx) * 0.25;
            tau_eff = max(tau_eff, mix(tau_eff, 0.54, s_in));
        }
        let ny_sp = select(0u, min(14u, max(6u, u.ny / 10u)), u.ny >= 64u);
        var s_y = 0.0;
        if ny_sp > 0u && (u.flags & 4u) == 0u {
            if gy < ny_sp && (u.flags & 256u) == 0u {
                s_y = f32(ny_sp - gy) / f32(ny_sp);
            } else if gy + ny_sp >= u.ny && (u.flags & 512u) == 0u {
                s_y = f32(gy + ny_sp + 1u - u.ny) / f32(ny_sp);
            }
        }
        var s_out = 0.0;
        let nx_sp = min(24u, max(12u, u.nx / 8u));
        if gx + nx_sp >= u.nx {
            s_out = f32(gx + nx_sp + 1u - u.nx) / f32(nx_sp);
        }
        if s_out > 0.0 || s_y > 0.0 {
            tau_eff = min(tau_eff + 0.70 * s_out * s_out + 0.45 * s_y * s_y, 2.5);
            let alpha_rho = max(0.12 * s_out * s_out, 0.04 * s_y * s_y);
            rho_target = mix(rho, 1.0, alpha_rho);
            uy_eff = mix(uy, 0.0, 0.22 * s_y * s_y);
        }
    }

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

    let r220 = k220 + 2.0 * uy_eff * k210 + 2.0 * ux * k120 + 4.0 * ux * uy_eff * k110
        + uy2 * k200 + ux2 * k020 + 2.0 * ux * uy2 * k100 + 2.0 * ux2 * uy_eff * k010 + ux2 * uy2 * rho_target;
    let r202 = k202 + 2.0 * uz * k201 + 2.0 * ux * k102 + 4.0 * ux * uz * k101
        + uz2 * k200 + ux2 * k002 + 2.0 * ux * uz2 * k100 + 2.0 * ux2 * uz * k001 + ux2 * uz2 * rho_target;
    let r022 = k022 + 2.0 * uz * k021 + 2.0 * uy_eff * k012 + 4.0 * uy_eff * uz * k011
        + uz2 * k020 + uy2 * k002 + 2.0 * uy_eff * uz2 * k010 + 2.0 * uy2 * uz * k001 + uy2 * uz2 * rho_target;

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

fn apply_open_x_bcs_sparse(p_in: Pop19, gx: u32, gy: u32) -> Pop19 {
    var p = p_in;
    if (u.flags & 1026u) != 0u {
        return p; // x_periodic or octree_child
    }
    if gx == 0u {
        let elapsed = f32(u.step - min(u.step, u.ramp_start_step));
        let t_norm = min(elapsed / max(f32(u.ramp_steps), 1.0), 1.0);
        let blend = 0.5 * (1.0 - cos(3.14159265 * t_norm));
        var ux_i = mix(u.u_prev_lb, u.u_lb, blend);
        if (u.flags & 256u) != 0u && gy == 0u {
            ux_i = u.bottom_ux;
        } else if (u.flags & 512u) != 0u && gy + 1u == u.ny {
            ux_i = u.top_ux;
        }
        let s0 = p.f0 + p.f3 + p.f4 + p.f5 + p.f6 + p.f15 + p.q16 + p.f17 + p.f18;
        let sm = p.f2 + p.f8 + p.f10 + p.f12 + p.f14;
        let rho_in = (s0 + 2.0 * sm) / max(1.0 - ux_i, 0.1);
        return feq_pop(rho_in, ux_i, 0.0, 0.0);
    }
    if gx + 1u == u.nx {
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
    return p;
}

// EVEN STEP: 100% brick-local AA collision (zero neighbor lookups!)
@compute @workgroup_size(64, 1, 1)
fn sparse_even_main(
    @builtin(local_invocation_index) lid: u32,
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(num_workgroups) nwg: vec3<u32>,
) {
    let cell_idx = (wid.x + wid.y * nwg.x) * 64u + lid;
    if cell_idx >= u.pool_cells {
        return;
    }
    let d_here = sdf_pool[cell_idx];
    if d_here < 0.0 {
        if (u.flags & 64u) != 0u {
            macro_pool[cell_idx] = vec4<f32>(0.0, 0.0, 0.0, 1.0);
        }
        if (u.flags & 16384u) != 0u {
            vel_out[cell_idx] = pack_vel(vec3<f32>(0.0), 0.0);
        }
        return;
    }

    let slot = cell_idx / BRICK_CELLS;
    let local = cell_idx % BRICK_CELLS;
    let lx = i32(local & 7u);
    let ly = i32((local >> 3u) & 7u);
    let lz = i32(local >> 6u);
    let bc = brick_coords[slot];
    let gx = bc.x * 8u + u32(lx);
    let gy = bc.y * 8u + u32(ly);

    var p: Pop19;
    p.f0  = read_slot(0u,  cell_idx);
    p.f1  = read_slot(1u,  cell_idx);
    p.f2  = read_slot(2u,  cell_idx);
    p.f3  = read_slot(3u,  cell_idx);
    p.f4  = read_slot(4u,  cell_idx);
    p.f5  = read_slot(5u,  cell_idx);
    p.f6  = read_slot(6u,  cell_idx);
    p.f7  = read_slot(7u,  cell_idx);
    p.f8  = read_slot(8u,  cell_idx);
    p.f9  = read_slot(9u,  cell_idx);
    p.f10 = read_slot(10u, cell_idx);
    p.f11 = read_slot(11u, cell_idx);
    p.f12 = read_slot(12u, cell_idx);
    p.f13 = read_slot(13u, cell_idx);
    p.f14 = read_slot(14u, cell_idx);
    p.f15 = read_slot(15u, cell_idx);
    p.q16 = read_slot(16u, cell_idx);
    p.f17 = read_slot(17u, cell_idx);
    p.f18 = read_slot(18u, cell_idx);

    p = apply_open_x_bcs_sparse(p, gx, gy);
    let q_out = collide_hrr_cumulant_sparse(p, slot, lx, ly, lz, gx, gy, cell_idx, d_here);

    // AA even write: store post-collision f_q* into OPP[q] at same cell
    write_slot(0u,  cell_idx, q_out.f0);
    write_slot(2u,  cell_idx, q_out.f1);
    write_slot(1u,  cell_idx, q_out.f2);
    write_slot(4u,  cell_idx, q_out.f3);
    write_slot(3u,  cell_idx, q_out.f4);
    write_slot(6u,  cell_idx, q_out.f5);
    write_slot(5u,  cell_idx, q_out.f6);
    write_slot(10u, cell_idx, q_out.f7);
    write_slot(9u,  cell_idx, q_out.f8);
    write_slot(8u,  cell_idx, q_out.f9);
    write_slot(7u,  cell_idx, q_out.f10);
    write_slot(14u, cell_idx, q_out.f11);
    write_slot(13u, cell_idx, q_out.f12);
    write_slot(12u, cell_idx, q_out.f13);
    write_slot(11u, cell_idx, q_out.f14);
    write_slot(18u, cell_idx, q_out.f15);
    write_slot(17u, cell_idx, q_out.q16);
    write_slot(16u, cell_idx, q_out.f17);
    write_slot(15u, cell_idx, q_out.f18);
}

fn pull_sparse_odd(
    slot: u32,
    lx: i32, ly: i32, lz: i32,
    gx: i32, gy: i32, gz: i32,
    cell_idx: u32,
    q: u32,
) -> f32 {
    let ex = EX[q];
    let ey = EY[q];
    let ez = EZ[q];
    let bx = gx - ex;
    let by = gy - ey;
    let bz = gz - ez;
    let nx = i32(u.nx);
    let ny = i32(u.ny);
    let nz = i32(u.nz);

    let x_ok = (bx >= 0 && bx < nx) || ((u.flags & 2u) != 0u);
    let y_ok = (by >= 0 && by < ny) || ((u.flags & 4u) != 0u);
    let z_ok = (bz >= 0 && bz < nz) || ((u.flags & 1u) != 0u);

    if x_ok && y_ok && z_ok {
        let nb_idx = neighbor_pool_idx(slot, lx, ly, lz, -ex, -ey, -ez);
        if nb_idx >= 0 {
            return read_slot(OPP[q], u32(nb_idx));
        }
        // Unallocated octree exterior halo fallback: safe zero-gradient self-pull
        return read_slot(OPP[q], cell_idx);
    }

    if !x_ok && (u.flags & 1024u) == 0u {
        return W[q];
    }
    if !x_ok {
        return read_slot(OPP[q], cell_idx);
    }

    var q_src = q;
    if !y_ok {
        if by < 0 && (u.flags & 256u) != 0u {
            let eu = f32(ex) * u.bottom_ux + f32(ez) * u.bottom_uz;
            return read_slot(q, cell_idx) + 6.0 * W[q] * eu;
        }
        if by >= ny && (u.flags & 512u) != 0u {
            let eu = f32(ex) * u.top_ux + f32(ez) * u.top_uz;
            return read_slot(q, cell_idx) + 6.0 * W[q] * eu;
        }
        q_src = REFLECT_Y[q_src];
    }
    if !z_ok {
        q_src = REFLECT_Z[q_src];
    }
    let rdx = select(0, -EX[q_src], (gx - EX[q_src] >= 0 && gx - EX[q_src] < nx) || ((u.flags & 2u) != 0u));
    let rdy = select(0, -EY[q_src], by >= 0 && by < ny);
    let rdz = select(0, -EZ[q_src], bz >= 0 && bz < nz);
    let r_idx = neighbor_pool_idx(slot, lx, ly, lz, rdx, rdy, rdz);
    if r_idx >= 0 {
        return read_slot(OPP[q_src], u32(r_idx));
    }
    return read_slot(OPP[q_src], cell_idx);
}

fn push_sparse_odd(
    slot: u32,
    lx: i32, ly: i32, lz: i32,
    gx: i32, gy: i32, gz: i32,
    cell_idx: u32,
    q: u32,
    val: f32,
) {
    let ex = EX[q];
    let ey = EY[q];
    let ez = EZ[q];
    let bx = gx + ex;
    let by = gy + ey;
    let bz = gz + ez;
    let nx = i32(u.nx);
    let ny = i32(u.ny);
    let nz = i32(u.nz);

    let x_ok = (bx >= 0 && bx < nx) || ((u.flags & 2u) != 0u);
    let y_ok = (by >= 0 && by < ny) || ((u.flags & 4u) != 0u);
    let z_ok = (bz >= 0 && bz < nz) || ((u.flags & 1u) != 0u);

    if x_ok && y_ok && z_ok {
        let t_idx = neighbor_pool_idx(slot, lx, ly, lz, ex, ey, ez);
        if t_idx >= 0 {
            write_slot(q, u32(t_idx), val);
        }
        return;
    }
    if !x_ok {
        return;
    }
    if !y_ok && by < 0 && (u.flags & 256u) != 0u {
        let opp_q = OPP[q];
        let eu = f32(EX[opp_q]) * u.bottom_ux + f32(EZ[opp_q]) * u.bottom_uz;
        write_slot(opp_q, cell_idx, val + 6.0 * W[opp_q] * eu);
        return;
    }
    if !y_ok && by >= ny && (u.flags & 512u) != 0u {
        let opp_q = OPP[q];
        let eu = f32(EX[opp_q]) * u.top_ux + f32(EZ[opp_q]) * u.top_uz;
        write_slot(opp_q, cell_idx, val + 6.0 * W[opp_q] * eu);
        return;
    }
    var q_ref = q;
    if !y_ok { q_ref = REFLECT_Y[q_ref]; }
    if !z_ok { q_ref = REFLECT_Z[q_ref]; }
    let rdx = select(0, ex, (gx + ex >= 0 && gx + ex < nx) || ((u.flags & 2u) != 0u));
    let rdy = select(0, ey, by >= 0 && by < ny);
    let rdz = select(0, ez, bz >= 0 && bz < nz);
    let t_idx = neighbor_pool_idx(slot, lx, ly, lz, rdx, rdy, rdz);
    if t_idx >= 0 {
        write_slot(q_ref, u32(t_idx), val);
    }
}

// ODD STEP: pull from 8x8x8 neighbor bricks via L1-cached brick_neighbors, collide, push back.
@compute @workgroup_size(64, 1, 1)
fn sparse_odd_main(
    @builtin(local_invocation_index) lid: u32,
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(num_workgroups) nwg: vec3<u32>,
) {
    let cell_idx = (wid.x + wid.y * nwg.x) * 64u + lid;
    if cell_idx >= u.pool_cells {
        return;
    }
    let d_here = sdf_pool[cell_idx];
    if d_here < 0.0 {
        if (u.flags & 64u) != 0u {
            macro_pool[cell_idx] = vec4<f32>(0.0, 0.0, 0.0, 1.0);
        }
        if (u.flags & 16384u) != 0u {
            vel_out[cell_idx] = pack_vel(vec3<f32>(0.0), 0.0);
        }
        return;
    }

    let slot = cell_idx / BRICK_CELLS;
    let local = cell_idx % BRICK_CELLS;
    let lx = i32(local & 7u);
    let ly = i32((local >> 3u) & 7u);
    let lz = i32(local >> 6u);
    let bc = brick_coords[slot];
    let gx = i32(bc.x * 8u) + lx;
    let gy = i32(bc.y * 8u) + ly;
    let gz = i32(bc.z * 8u) + lz;

    var p: Pop19;
    p.f0  = read_slot(0u, cell_idx);
    p.f1  = pull_sparse_odd(slot, lx, ly, lz, gx, gy, gz, cell_idx, 1u);
    p.f2  = pull_sparse_odd(slot, lx, ly, lz, gx, gy, gz, cell_idx, 2u);
    p.f3  = pull_sparse_odd(slot, lx, ly, lz, gx, gy, gz, cell_idx, 3u);
    p.f4  = pull_sparse_odd(slot, lx, ly, lz, gx, gy, gz, cell_idx, 4u);
    p.f5  = pull_sparse_odd(slot, lx, ly, lz, gx, gy, gz, cell_idx, 5u);
    p.f6  = pull_sparse_odd(slot, lx, ly, lz, gx, gy, gz, cell_idx, 6u);
    p.f7  = pull_sparse_odd(slot, lx, ly, lz, gx, gy, gz, cell_idx, 7u);
    p.f8  = pull_sparse_odd(slot, lx, ly, lz, gx, gy, gz, cell_idx, 8u);
    p.f9  = pull_sparse_odd(slot, lx, ly, lz, gx, gy, gz, cell_idx, 9u);
    p.f10 = pull_sparse_odd(slot, lx, ly, lz, gx, gy, gz, cell_idx, 10u);
    p.f11 = pull_sparse_odd(slot, lx, ly, lz, gx, gy, gz, cell_idx, 11u);
    p.f12 = pull_sparse_odd(slot, lx, ly, lz, gx, gy, gz, cell_idx, 12u);
    p.f13 = pull_sparse_odd(slot, lx, ly, lz, gx, gy, gz, cell_idx, 13u);
    p.f14 = pull_sparse_odd(slot, lx, ly, lz, gx, gy, gz, cell_idx, 14u);
    p.f15 = pull_sparse_odd(slot, lx, ly, lz, gx, gy, gz, cell_idx, 15u);
    p.q16 = pull_sparse_odd(slot, lx, ly, lz, gx, gy, gz, cell_idx, 16u);
    p.f17 = pull_sparse_odd(slot, lx, ly, lz, gx, gy, gz, cell_idx, 17u);
    p.f18 = pull_sparse_odd(slot, lx, ly, lz, gx, gy, gz, cell_idx, 18u);

    p = apply_open_x_bcs_sparse(p, u32(gx), u32(gy));
    let q_out = collide_hrr_cumulant_sparse(p, slot, lx, ly, lz, u32(gx), u32(gy), cell_idx, d_here);

    write_slot(0u, cell_idx, q_out.f0);
    push_sparse_odd(slot, lx, ly, lz, gx, gy, gz, cell_idx, 1u,  q_out.f1);
    push_sparse_odd(slot, lx, ly, lz, gx, gy, gz, cell_idx, 2u,  q_out.f2);
    push_sparse_odd(slot, lx, ly, lz, gx, gy, gz, cell_idx, 3u,  q_out.f3);
    push_sparse_odd(slot, lx, ly, lz, gx, gy, gz, cell_idx, 4u,  q_out.f4);
    push_sparse_odd(slot, lx, ly, lz, gx, gy, gz, cell_idx, 5u,  q_out.f5);
    push_sparse_odd(slot, lx, ly, lz, gx, gy, gz, cell_idx, 6u,  q_out.f6);
    push_sparse_odd(slot, lx, ly, lz, gx, gy, gz, cell_idx, 7u,  q_out.f7);
    push_sparse_odd(slot, lx, ly, lz, gx, gy, gz, cell_idx, 8u,  q_out.f8);
    push_sparse_odd(slot, lx, ly, lz, gx, gy, gz, cell_idx, 9u,  q_out.f9);
    push_sparse_odd(slot, lx, ly, lz, gx, gy, gz, cell_idx, 10u, q_out.f10);
    push_sparse_odd(slot, lx, ly, lz, gx, gy, gz, cell_idx, 11u, q_out.f11);
    push_sparse_odd(slot, lx, ly, lz, gx, gy, gz, cell_idx, 12u, q_out.f12);
    push_sparse_odd(slot, lx, ly, lz, gx, gy, gz, cell_idx, 13u, q_out.f13);
    push_sparse_odd(slot, lx, ly, lz, gx, gy, gz, cell_idx, 14u, q_out.f14);
    push_sparse_odd(slot, lx, ly, lz, gx, gy, gz, cell_idx, 15u, q_out.f15);
    push_sparse_odd(slot, lx, ly, lz, gx, gy, gz, cell_idx, 16u, q_out.q16);
    push_sparse_odd(slot, lx, ly, lz, gx, gy, gz, cell_idx, 17u, q_out.f17);
    push_sparse_odd(slot, lx, ly, lz, gx, gy, gz, cell_idx, 18u, q_out.f18);
}

// Per-brick GPU error indicator (1 workgroup of 64 threads per active brick, 8 z-layers per thread):
// computes max positive Q-criterion, max vorticity |omega|, fluid mass sum, and bad-cell count
// for dynamic wake/vortex 3D Octree AMR adaptation with < 64 KB readback.
var<workgroup> wg_qmax: array<f32, 64>;
var<workgroup> wg_wmax: array<f32, 64>;
var<workgroup> wg_mass: array<f32, 64>;
var<workgroup> wg_bad: array<f32, 64>;

@compute @workgroup_size(64, 1, 1)
fn sparse_brick_metrics_main(
    @builtin(local_invocation_index) lid: u32,
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(num_workgroups) nwg: vec3<u32>,
) {
    let slot = wid.x + wid.y * nwg.x;
    if slot >= u.num_active_bricks {
        return;
    }
    let lx = i32(lid & 7u);
    let ly = i32(lid >> 3u);
    var q_max = 0.0;
    var w_max = 0.0;
    var mass = 0.0;
    var bad = 0.0;

    for (var lz = 0; lz < 8; lz = lz + 1) {
        let p_idx = slot * BRICK_CELLS + u32(lx + 8 * ly + 64 * lz);
        let d = sdf_pool[p_idx];
        if d < 0.0 {
            continue;
        }
        let m = macro_pool[p_idx];
        let spd = length(m.xyz);
        let is_bad = !(m.w > 0.2 && m.w < 3.0 && spd < 0.85);
        if is_bad {
            bad = bad + 1.0;
        } else {
            mass = mass + m.w;
        }
        let ixp = neighbor_pool_idx(slot, lx, ly, lz,  1,  0,  0);
        let ixm = neighbor_pool_idx(slot, lx, ly, lz, -1,  0,  0);
        let iyp = neighbor_pool_idx(slot, lx, ly, lz,  0,  1,  0);
        let iym = neighbor_pool_idx(slot, lx, ly, lz,  0, -1,  0);
        let izp = neighbor_pool_idx(slot, lx, ly, lz,  0,  0,  1);
        let izm = neighbor_pool_idx(slot, lx, ly, lz,  0,  0, -1);
        if ixp >= 0 && ixm >= 0 && iyp >= 0 && iym >= 0 && izp >= 0 && izm >= 0 {
            if sdf_pool[u32(ixp)] >= 0.0 && sdf_pool[u32(ixm)] >= 0.0
                && sdf_pool[u32(iyp)] >= 0.0 && sdf_pool[u32(iym)] >= 0.0
                && sdf_pool[u32(izp)] >= 0.0 && sdf_pool[u32(izm)] >= 0.0
            {
                let dudx = 0.5 * (macro_pool[u32(ixp)].xyz - macro_pool[u32(ixm)].xyz);
                let dudy = 0.5 * (macro_pool[u32(iyp)].xyz - macro_pool[u32(iym)].xyz);
                let dudz = 0.5 * (macro_pool[u32(izp)].xyz - macro_pool[u32(izm)].xyz);
                let wx = dudy.z - dudz.y;
                let wy = dudz.x - dudx.z;
                let wz = dudx.y - dudy.x;
                let w_mag = sqrt(wx * wx + wy * wy + wz * wz);
                w_max = max(w_max, w_mag);
                let s01 = 0.5 * (dudy.x + dudx.y);
                let s02 = 0.5 * (dudz.x + dudx.z);
                let s12 = 0.5 * (dudz.y + dudy.z);
                let s_norm2 = dudx.x * dudx.x + dudy.y * dudy.y + dudz.z * dudz.z
                    + 2.0 * (s01 * s01 + s02 * s02 + s12 * s12);
                let o_norm2 = 0.5 * (wx * wx + wy * wy + wz * wz);
                let q_val = 0.5 * (o_norm2 - s_norm2);
                q_max = max(q_max, max(q_val, 0.0));
            }
        }
    }

    wg_qmax[lid] = q_max;
    wg_wmax[lid] = w_max;
    wg_mass[lid] = mass;
    wg_bad[lid] = bad;
    workgroupBarrier();

    for (var s = 32u; s > 0u; s = s >> 1u) {
        if lid < s {
            wg_qmax[lid] = max(wg_qmax[lid], wg_qmax[lid + s]);
            wg_wmax[lid] = max(wg_wmax[lid], wg_wmax[lid + s]);
            wg_mass[lid] = wg_mass[lid] + wg_mass[lid + s];
            wg_bad[lid] = wg_bad[lid] + wg_bad[lid + s];
        }
        workgroupBarrier();
    }
    if lid == 0u {
        brick_metrics[slot] = vec4<f32>(wg_qmax[0], wg_wmax[0], wg_mass[0], wg_bad[0]);
    }
}
