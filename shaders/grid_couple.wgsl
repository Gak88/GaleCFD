// Conservative 2:1 nested-grid LBM coupling (f32 AA-pattern):
// - coarse_to_fine_main: trilinear spatial interpolation + non-eq scaling tau_f / (2 * tau_c) on 2-cell halo
// - fine_to_coarse_main: volumetric 2x2x2 restriction + non-eq scaling (2 * tau_c) / tau_f on covered coarse core
// Uses explicit periodic bounds checks (never `%` on negative `i32`) and full AA parity awareness.

struct CoupleUniforms {
    nx_c: u32,
    ny_c: u32,
    nz_c: u32,
    n_c: u32,
    nx_f: u32,
    ny_f: u32,
    nz_f: u32,
    n_f: u32,
    ox: u32,
    oy: u32,
    oz: u32,
    flags: u32,     // bit0: z_per, bit1: x_per, bit2: y_per, bit3: coarse_parity, bit4: phys_bot, bit5: bottom_no_slip
    tau_c: f32,
    tau_f: f32,
    scale_c2f: f32, // tau_f / (2.0 * tau_c)
    scale_f2c: f32, // (2.0 * tau_c) / tau_f
    bottom_ux: f32,
    bottom_uz: f32,
    _pad0: f32,
    _pad1: f32,
};

@group(0) @binding(0) var<uniform> u: CoupleUniforms;
@group(0) @binding(1) var<storage, read_write> c_f_a: array<f32>;
@group(0) @binding(2) var<storage, read_write> c_f_b: array<f32>;
@group(0) @binding(3) var<storage, read_write> f_f_a: array<f32>;
@group(0) @binding(4) var<storage, read_write> f_f_b: array<f32>;
@group(0) @binding(5) var<storage, read> sdf_c: array<f32>;
@group(0) @binding(6) var<storage, read> sdf_f: array<f32>;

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

fn read_c_slot(q: u32, cell: u32) -> f32 {
    if q < 10u {
        return c_f_a[q * u.n_c + cell];
    }
    return c_f_b[(q - 10u) * u.n_c + cell];
}

fn write_c_slot(q: u32, cell: u32, val: f32) {
    if q < 10u {
        c_f_a[q * u.n_c + cell] = val;
    } else {
        c_f_b[(q - 10u) * u.n_c + cell] = val;
    }
}

fn read_f_slot(q: u32, cell: u32) -> f32 {
    if q < 10u {
        return f_f_a[q * u.n_f + cell];
    }
    return f_f_b[(q - 10u) * u.n_f + cell];
}

fn write_f_slot(q: u32, cell: u32, val: f32) {
    if q < 10u {
        f_f_a[q * u.n_f + cell] = val;
    } else {
        f_f_b[(q - 10u) * u.n_f + cell] = val;
    }
}

fn wrap_coord(c_in: i32, dim: i32, periodic: bool) -> i32 {
    var c = c_in;
    if periodic {
        if c < 0 {
            c = c + dim;
        } else if c >= dim {
            c = c - dim;
        }
    }
    return c;
}

fn read_coarse_logical(cx: i32, cy: i32, cz: i32, q: u32) -> f32 {
    let idx = u32(cx) + u.nx_c * (u32(cy) + u.ny_c * u32(cz));
    let c_par = (u.flags >> 3u) & 1u;
    if c_par == 0u {
        return read_c_slot(q, idx);
    }

    let nx = i32(u.nx_c);
    let ny = i32(u.ny_c);
    let nz = i32(u.nz_c);
    let bx = wrap_coord(cx - EX[q], nx, (u.flags & 2u) != 0u);
    let by = wrap_coord(cy - EY[q], ny, (u.flags & 4u) != 0u);
    let bz = wrap_coord(cz - EZ[q], nz, (u.flags & 1u) != 0u);

    if bx >= 0 && bx < nx && by >= 0 && by < ny && bz >= 0 && bz < nz {
        let nb_idx = u32(bx) + u.nx_c * (u32(by) + u.ny_c * u32(bz));
        if sdf_c[nb_idx] < 0.0 {
            return read_c_slot(q, idx);
        }
        let opp_q = OPP[q];
        return read_c_slot(opp_q, nb_idx);
    }
    if by < 0 && (u.flags & 32u) != 0u && bx >= 0 && bx < nx && bz >= 0 && bz < nz {
        let eu = f32(EX[q]) * u.bottom_ux + f32(EZ[q]) * u.bottom_uz;
        return read_c_slot(q, idx) + 6.0 * W[q] * eu;
    }
    if bx < 0 || bx >= nx {
        let opp_q = OPP[q];
        return read_c_slot(opp_q, idx);
    }
    var q_src = q;
    if by < 0 || by >= ny {
        q_src = REFLECT_Y[q_src];
    }
    if bz < 0 || bz >= nz {
        q_src = REFLECT_Z[q_src];
    }
    let rx = clamp(wrap_coord(cx - EX[q_src], nx, (u.flags & 2u) != 0u), 0, nx - 1);
    let ry = clamp(by, 0, ny - 1);
    let rz = clamp(bz, 0, nz - 1);
    let r_idx = u32(rx) + u.nx_c * (u32(ry) + u.ny_c * u32(rz));
    let opp_src = OPP[q_src];
    return read_c_slot(opp_src, r_idx);
}

fn write_coarse_logical(cx: i32, cy: i32, cz: i32, q: u32, val: f32) {
    let c_par = (u.flags >> 3u) & 1u;
    if c_par == 0u {
        let idx = u32(cx) + u.nx_c * (u32(cy) + u.ny_c * u32(cz));
        write_c_slot(q, idx, val);
        return;
    }

    let nx = i32(u.nx_c);
    let ny = i32(u.ny_c);
    let nz = i32(u.nz_c);
    let bx = wrap_coord(cx - EX[q], nx, (u.flags & 2u) != 0u);
    let by = wrap_coord(cy - EY[q], ny, (u.flags & 4u) != 0u);
    let bz = wrap_coord(cz - EZ[q], nz, (u.flags & 1u) != 0u);
    if bx >= 0 && bx < nx && by >= 0 && by < ny && bz >= 0 && bz < nz {
        let nb_idx = u32(bx) + u.nx_c * (u32(by) + u.ny_c * u32(bz));
        if sdf_c[nb_idx] >= 0.0 {
            let opp_q = OPP[q];
            write_c_slot(opp_q, nb_idx, val);
        }
        return;
    }
    if by < 0 && (u.flags & 32u) != 0u && bx >= 0 && bx < nx && bz >= 0 && bz < nz {
        let idx = u32(cx) + u.nx_c * (u32(cy) + u.ny_c * u32(cz));
        let eu = f32(EX[q]) * u.bottom_ux + f32(EZ[q]) * u.bottom_uz;
        write_c_slot(q, idx, val - 6.0 * W[q] * eu);
    }
}

fn feq(q: u32, rho: f32, ux: f32, uy: f32, uz: f32, u2: f32) -> f32 {
    let eu = f32(EX[q]) * ux + f32(EY[q]) * uy + f32(EZ[q]) * uz;
    return W[q] * rho * (1.0 + 3.0 * eu + 4.5 * eu * eu - 1.5 * u2);
}

@compute @workgroup_size(64, 1, 1)
fn coarse_to_fine_main(
    @builtin(local_invocation_index) lid: u32,
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(num_workgroups) nwg: vec3<u32>,
) {
    let f_idx = (wid.x + wid.y * nwg.x) * 64u + lid;
    if f_idx >= u.n_f {
        return;
    }
    if sdf_f[f_idx] < 0.0 {
        return;
    }

    let xf = f_idx % u.nx_f;
    let tmp = f_idx / u.nx_f;
    let yf = tmp % u.ny_f;
    let zf = tmp / u.ny_f;

    let z_per = (u.flags & 1u) != 0u;
    let phys_bot = (u.flags & 16u) != 0u;
    let on_halo = xf < 2u
        || xf + 2u >= u.nx_f
        || (!phys_bot && yf < 2u)
        || yf + 2u >= u.ny_f
        || (!z_per && (zf < 2u || zf + 2u >= u.nz_f));
    if !on_halo {
        return;
    }

    let xc = f32(u.ox) + 0.5 * f32(xf) - 0.25;
    let yc = f32(u.oy) + 0.5 * f32(yf) - 0.25;
    let zc = f32(u.oz) + 0.5 * f32(zf) - 0.25;

    let x0_f = floor(xc);
    let y0_f = floor(yc);
    let z0_f = floor(zc);
    let tx = xc - x0_f;
    let ty = yc - y0_f;
    let tz = zc - z0_f;

    let x0_raw = i32(x0_f);
    let y0_raw = i32(y0_f);
    let z0_raw = i32(z0_f);

    let nxi = i32(u.nx_c);
    let nyi = i32(u.ny_c);
    let nzi = i32(u.nz_c);
    let x_per = (u.flags & 2u) != 0u;
    let y_per = (u.flags & 4u) != 0u;

    var c_x: array<i32, 2>;
    var c_y: array<i32, 2>;
    var c_z: array<i32, 2>;
    c_x[0] = clamp(wrap_coord(x0_raw, nxi, x_per), 0, nxi - 1);
    c_x[1] = clamp(wrap_coord(x0_raw + 1, nxi, x_per), 0, nxi - 1);
    c_y[0] = clamp(wrap_coord(y0_raw, nyi, y_per), 0, nyi - 1);
    c_y[1] = clamp(wrap_coord(y0_raw + 1, nyi, y_per), 0, nyi - 1);
    c_z[0] = clamp(wrap_coord(z0_raw, nzi, z_per), 0, nzi - 1);
    c_z[1] = clamp(wrap_coord(z0_raw + 1, nzi, z_per), 0, nzi - 1);

    let wx = array<f32, 2>(1.0 - tx, tx);
    let wy = array<f32, 2>(1.0 - ty, ty);
    let wz = array<f32, 2>(1.0 - tz, tz);

    var f_acc: array<f32, 19>;
    for (var q = 0u; q < 19u; q = q + 1u) {
        f_acc[q] = 0.0;
    }

    var w_sum = 0.0;
    for (var dz = 0u; dz < 2u; dz = dz + 1u) {
        for (var dy = 0u; dy < 2u; dy = dy + 1u) {
            for (var dx = 0u; dx < 2u; dx = dx + 1u) {
                let cx = c_x[dx];
                let cy = c_y[dy];
                let cz = c_z[dz];
                let c_idx = u32(cx) + u.nx_c * (u32(cy) + u.ny_c * u32(cz));
                if sdf_c[c_idx] >= 0.0 {
                    let w = wx[dx] * wy[dy] * wz[dz];
                    w_sum = w_sum + w;
                    for (var q = 0u; q < 19u; q = q + 1u) {
                        f_acc[q] = f_acc[q] + w * read_coarse_logical(cx, cy, cz, q);
                    }
                }
            }
        }
    }

    if w_sum <= 1.0e-6 {
        return;
    }

    let inv_w = 1.0 / w_sum;
    var rho = 0.0;
    var mx = 0.0;
    var my = 0.0;
    var mz = 0.0;
    for (var q = 0u; q < 19u; q = q + 1u) {
        f_acc[q] = f_acc[q] * inv_w;
        let fq = f_acc[q];
        rho = rho + fq;
        mx = mx + fq * f32(EX[q]);
        my = my + fq * f32(EY[q]);
        mz = mz + fq * f32(EZ[q]);
    }

    let inv_r = 1.0 / max(rho, 0.05);
    let ux = mx * inv_r;
    let uy = my * inv_r;
    let uz = mz * inv_r;
    let u2 = ux * ux + uy * uy + uz * uz;

    for (var q = 0u; q < 19u; q = q + 1u) {
        let fe = feq(q, rho, ux, uy, uz, u2);
        let val = fe + u.scale_c2f * (f_acc[q] - fe);
        write_f_slot(q, f_idx, val);
    }
}

@compute @workgroup_size(64, 1, 1)
fn fine_to_coarse_main(
    @builtin(local_invocation_index) lid: u32,
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(num_workgroups) nwg: vec3<u32>,
) {
    let half_x = u.nx_f >> 1u;
    let half_y = u.ny_f >> 1u;
    let half_z = u.nz_f >> 1u;
    let total_blocks = half_x * half_y * half_z;
    let bid = (wid.x + wid.y * nwg.x) * 64u + lid;
    if bid >= total_blocks {
        return;
    }

    let i = bid % half_x;
    let tmp = bid / half_x;
    let j = tmp % half_y;
    let k = tmp / half_y;

    let z_per = (u.flags & 1u) != 0u;
    let phys_bot = (u.flags & 16u) != 0u;
    if i < 1u || i + 1u >= half_x || (!phys_bot && j < 1u) || j + 1u >= half_y {
        return;
    }
    if !z_per && (k < 1u || k + 1u >= half_z) {
        return;
    }

    let cx_u = u.ox + i;
    let cy_u = u.oy + j;
    var cz_u = u.oz + k;
    if z_per && cz_u >= u.nz_c {
        cz_u = cz_u - u.nz_c;
    }
    if cx_u >= u.nx_c || cy_u >= u.ny_c || cz_u >= u.nz_c {
        return;
    }
    let c_idx = cx_u + u.nx_c * (cy_u + u.ny_c * cz_u);
    if sdf_c[c_idx] < 0.0 {
        return;
    }

    let fx0 = i * 2u;
    let fy0 = j * 2u;
    let fz0 = k * 2u;
    let sy_f = u.nx_f;
    let sz_f = u.nx_f * u.ny_f;

    var f_avg: array<f32, 19>;
    for (var q = 0u; q < 19u; q = q + 1u) {
        f_avg[q] = 0.0;
    }

    for (var dz = 0u; dz < 2u; dz = dz + 1u) {
        for (var dy = 0u; dy < 2u; dy = dy + 1u) {
            for (var dx = 0u; dx < 2u; dx = dx + 1u) {
                let f_idx = (fx0 + dx) + sy_f * (fy0 + dy) + sz_f * (fz0 + dz);
                if sdf_f[f_idx] < 0.0 {
                    return;
                }
                for (var q = 0u; q < 19u; q = q + 1u) {
                    f_avg[q] = f_avg[q] + 0.125 * read_f_slot(q, f_idx);
                }
            }
        }
    }

    var rho = 0.0;
    var mx = 0.0;
    var my = 0.0;
    var mz = 0.0;
    for (var q = 0u; q < 19u; q = q + 1u) {
        let fq = f_avg[q];
        rho = rho + fq;
        mx = mx + fq * f32(EX[q]);
        my = my + fq * f32(EY[q]);
        mz = mz + fq * f32(EZ[q]);
    }

    let inv_r = 1.0 / max(rho, 0.05);
    let ux = mx * inv_r;
    let uy = my * inv_r;
    let uz = mz * inv_r;
    let u2 = ux * ux + uy * uy + uz * uz;

    let cx = i32(cx_u);
    let cy = i32(cy_u);
    let cz = i32(cz_u);
    for (var q = 0u; q < 19u; q = q + 1u) {
        let fe = feq(q, rho, ux, uy, uz, u2);
        let val = fe + u.scale_f2c * (f_avg[q] - fe);
        write_coarse_logical(cx, cy, cz, q, val);
    }
}
