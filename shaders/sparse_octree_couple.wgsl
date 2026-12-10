// Conservative 2:1 Multi-Level 3D Sparse Octree Brick Coupling (AA-Pattern, f32):
// - octree_coarse_to_fine_main: trilinear spatial prolongation + Dupuis-Chopard/Rohde non-eq
//   viscous stress rescaling (`tau_f / (2 * tau_c)`) onto irregular halo bricks (`brick_flag & 1`)
//   or newly refined Dynamic AMR bricks (`brick_flag & 2`).
// - octree_fine_to_coarse_main: volumetric 2x2x2 conservative restriction + non-eq rescaling
//   (`(2 * tau_c) / tau_f`) from every active interior fine brick (`(brick_flag & 1) == 0`)
//   back into its parent coarse 8x8x8 brick.
// - Exact AA-pattern parity awareness matching `grid_couple.wgsl` (< 1e-5 freestream invariance).

struct OctreeCoupleUniforms {
    nx_c: u32,
    ny_c: u32,
    nz_c: u32,
    pool_c: u32,
    bx_c: u32,
    by_c: u32,
    bz_c: u32,
    num_fine_bricks: u32,
    pool_f: u32,
    // bit0: z_per, bit1: x_per, bit2: y_per, bit3: coarse_parity,
    // bit4: bottom_no_slip, bit5: prolongate_new_only (Dynamic AMR spawn)
    flags: u32,
    tau_c: f32,
    tau_f: f32,
    scale_c2f: f32, // tau_f / (2.0 * tau_c)
    scale_f2c: f32, // (2.0 * tau_c) / tau_f
    bottom_ux: f32,
    bottom_uz: f32,
};

@group(0) @binding(0) var<uniform> u: OctreeCoupleUniforms;
@group(0) @binding(1) var<storage, read_write> c_f_a: array<f32>;
@group(0) @binding(2) var<storage, read_write> c_f_b: array<f32>;
@group(0) @binding(3) var<storage, read_write> f_f_a: array<f32>;
@group(0) @binding(4) var<storage, read_write> f_f_b: array<f32>;
@group(0) @binding(5) var<storage, read> c_brick_table: array<i32>;     // [bx_c * by_c * bz_c]
@group(0) @binding(6) var<storage, read> f_brick_coords: array<vec4<u32>>; // [num_fine_bricks] -> (bix_f,biy_f,biz_f,flags)
@group(0) @binding(7) var<storage, read> c_sdf_pool: array<f32>;
@group(0) @binding(8) var<storage, read> f_sdf_pool: array<f32>;
@group(0) @binding(9) var<storage, read_write> f_macro_pool: array<vec4<f32>>;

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

fn read_c_slot(q: u32, p_idx: u32) -> f32 {
    if q < 10u { return c_f_a[q * u.pool_c + p_idx]; }
    return c_f_b[(q - 10u) * u.pool_c + p_idx];
}

fn write_c_slot(q: u32, p_idx: u32, val: f32) {
    if q < 10u { c_f_a[q * u.pool_c + p_idx] = val; }
    else { c_f_b[(q - 10u) * u.pool_c + p_idx] = val; }
}

fn read_f_slot(q: u32, p_idx: u32) -> f32 {
    if q < 10u { return f_f_a[q * u.pool_f + p_idx]; }
    return f_f_b[(q - 10u) * u.pool_f + p_idx];
}

fn write_f_slot(q: u32, p_idx: u32, val: f32) {
    if q < 10u { f_f_a[q * u.pool_f + p_idx] = val; }
    else { f_f_b[(q - 10u) * u.pool_f + p_idx] = val; }
}

fn wrap_coord(c_in: i32, dim: i32, periodic: bool) -> i32 {
    var c = c_in;
    if periodic {
        if c < 0 { c = c + dim; } else if c >= dim { c = c - dim; }
    }
    return c;
}

fn lookup_coarse_pool(cx: i32, cy: i32, cz: i32) -> i32 {
    if cx < 0 || cy < 0 || cz < 0 || cx >= i32(u.nx_c) || cy >= i32(u.ny_c) || cz >= i32(u.nz_c) {
        return -1;
    }
    let bix = u32(cx) >> 3u;
    let biy = u32(cy) >> 3u;
    let biz = u32(cz) >> 3u;
    let slot = c_brick_table[bix + u.bx_c * (biy + u.by_c * biz)];
    if slot < 0 {
        return -1;
    }
    let lx = u32(cx) & 7u;
    let ly = u32(cy) & 7u;
    let lz = u32(cz) & 7u;
    return slot * 512 + i32(lx + 8u * ly + 64u * lz);
}

fn read_coarse_logical(cx: i32, cy: i32, cz: i32, q: u32) -> f32 {
    let idx = lookup_coarse_pool(cx, cy, cz);
    if idx < 0 {
        return W[q];
    }
    let c_par = (u.flags >> 3u) & 1u;
    if c_par == 0u {
        return read_c_slot(q, u32(idx));
    }

    let nx = i32(u.nx_c);
    let ny = i32(u.ny_c);
    let nz = i32(u.nz_c);
    let bx = wrap_coord(cx - EX[q], nx, (u.flags & 2u) != 0u);
    let by = wrap_coord(cy - EY[q], ny, (u.flags & 4u) != 0u);
    let bz = wrap_coord(cz - EZ[q], nz, (u.flags & 1u) != 0u);

    if bx >= 0 && bx < nx && by >= 0 && by < ny && bz >= 0 && bz < nz {
        let nb = lookup_coarse_pool(bx, by, bz);
        if nb < 0 || c_sdf_pool[u32(nb)] < 0.0 {
            return read_c_slot(q, u32(idx));
        }
        return read_c_slot(OPP[q], u32(nb));
    }
    if by < 0 && (u.flags & 16u) != 0u && bx >= 0 && bx < nx && bz >= 0 && bz < nz {
        let eu = f32(EX[q]) * u.bottom_ux + f32(EZ[q]) * u.bottom_uz;
        return read_c_slot(q, u32(idx)) + 6.0 * W[q] * eu;
    }
    if bx < 0 || bx >= nx {
        return read_c_slot(OPP[q], u32(idx));
    }
    var q_src = q;
    if by < 0 || by >= ny { q_src = REFLECT_Y[q_src]; }
    if bz < 0 || bz >= nz { q_src = REFLECT_Z[q_src]; }
    let rx = clamp(wrap_coord(cx - EX[q_src], nx, (u.flags & 2u) != 0u), 0, nx - 1);
    let ry = clamp(by, 0, ny - 1);
    let rz = clamp(bz, 0, nz - 1);
    let r_nb = lookup_coarse_pool(rx, ry, rz);
    if r_nb >= 0 {
        return read_c_slot(OPP[q_src], u32(r_nb));
    }
    return read_c_slot(OPP[q_src], u32(idx));
}

fn write_coarse_logical(cx: i32, cy: i32, cz: i32, q: u32, val: f32) {
    let idx = lookup_coarse_pool(cx, cy, cz);
    if idx < 0 {
        return;
    }
    let c_par = (u.flags >> 3u) & 1u;
    if c_par == 0u {
        write_c_slot(q, u32(idx), val);
        return;
    }

    let nx = i32(u.nx_c);
    let ny = i32(u.ny_c);
    let nz = i32(u.nz_c);
    let bx = wrap_coord(cx - EX[q], nx, (u.flags & 2u) != 0u);
    let by = wrap_coord(cy - EY[q], ny, (u.flags & 4u) != 0u);
    let bz = wrap_coord(cz - EZ[q], nz, (u.flags & 1u) != 0u);
    if bx >= 0 && bx < nx && by >= 0 && by < ny && bz >= 0 && bz < nz {
        let nb = lookup_coarse_pool(bx, by, bz);
        if nb >= 0 && c_sdf_pool[u32(nb)] >= 0.0 {
            write_c_slot(OPP[q], u32(nb), val);
        }
        return;
    }
    if by < 0 && (u.flags & 16u) != 0u && bx >= 0 && bx < nx && bz >= 0 && bz < nz {
        let eu = f32(EX[q]) * u.bottom_ux + f32(EZ[q]) * u.bottom_uz;
        write_c_slot(q, u32(idx), val - 6.0 * W[q] * eu);
    }
}

fn feq(q: u32, rho: f32, ux: f32, uy: f32, uz: f32, u2: f32) -> f32 {
    let eu = f32(EX[q]) * ux + f32(EY[q]) * uy + f32(EZ[q]) * uz;
    return W[q] * rho * (1.0 + 3.0 * eu + 4.5 * eu * eu - 1.5 * u2);
}

// PROLONGATION (Coarse -> Fine): fills halo fine bricks (flags & 1) or newly-spawned Dynamic AMR bricks (flags & 2)
@compute @workgroup_size(64, 1, 1)
fn octree_coarse_to_fine_main(
    @builtin(local_invocation_index) lid: u32,
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(num_workgroups) nwg: vec3<u32>,
) {
    let f_cell = (wid.x + wid.y * nwg.x) * 64u + lid;
    if f_cell >= u.pool_f {
        return;
    }
    let f_slot = f_cell / BRICK_CELLS;
    let bc = f_brick_coords[f_slot];
    let want_mask = select(1u, 2u, (u.flags & 32u) != 0u);
    if (bc.w & want_mask) == 0u {
        return;
    }
    if f_sdf_pool[f_cell] < 0.0 {
        f_macro_pool[f_cell] = vec4<f32>(0.0, 0.0, 0.0, 1.0);
        return;
    }

    let local = f_cell % BRICK_CELLS;
    let lx = local & 7u;
    let ly = (local >> 3u) & 7u;
    let lz = local >> 6u;
    let xf = bc.x * 8u + lx;
    let yf = bc.y * 8u + ly;
    let zf = bc.z * 8u + lz;

    // Volumetric cell-centered mapping: fine cell (xf) center sits at 0.5*xf - 0.25 in coarse index space
    let cx_f = 0.5 * f32(xf) - 0.25;
    let cy_f = 0.5 * f32(yf) - 0.25;
    let cz_f = 0.5 * f32(zf) - 0.25;

    let x0_f = floor(cx_f); let y0_f = floor(cy_f); let z0_f = floor(cz_f);
    let tx = cx_f - x0_f; let ty = cy_f - y0_f; let tz = cz_f - z0_f;

    let nx_c = i32(u.nx_c); let ny_c = i32(u.ny_c); let nz_c = i32(u.nz_c);
    let x_per = (u.flags & 2u) != 0u;
    let y_per = (u.flags & 4u) != 0u;
    let z_per = (u.flags & 1u) != 0u;

    let xs = array<i32, 2>(
        clamp(wrap_coord(i32(x0_f), nx_c, x_per), 0, nx_c - 1),
        clamp(wrap_coord(i32(x0_f) + 1, nx_c, x_per), 0, nx_c - 1),
    );
    let ys = array<i32, 2>(
        clamp(wrap_coord(i32(y0_f), ny_c, y_per), 0, ny_c - 1),
        clamp(wrap_coord(i32(y0_f) + 1, ny_c, y_per), 0, ny_c - 1),
    );
    let zs = array<i32, 2>(
        clamp(wrap_coord(i32(z0_f), nz_c, z_per), 0, nz_c - 1),
        clamp(wrap_coord(i32(z0_f) + 1, nz_c, z_per), 0, nz_c - 1),
    );
    let wx = array<f32, 2>(1.0 - tx, tx);
    let wy = array<f32, 2>(1.0 - ty, ty);
    let wz = array<f32, 2>(1.0 - tz, tz);

    var f_interp: array<f32, 19>;
    for (var q = 0u; q < 19u; q = q + 1u) {
        f_interp[q] = 0.0;
    }
    var w_sum = 0.0;
    for (var dz = 0u; dz < 2u; dz = dz + 1u) {
        for (var dy = 0u; dy < 2u; dy = dy + 1u) {
            for (var dx = 0u; dx < 2u; dx = dx + 1u) {
                let c_pi = lookup_coarse_pool(xs[dx], ys[dy], zs[dz]);
                if c_pi >= 0 && c_sdf_pool[u32(c_pi)] >= 0.0 {
                    let w = wx[dx] * wy[dy] * wz[dz];
                    w_sum = w_sum + w;
                    for (var q = 0u; q < 19u; q = q + 1u) {
                        f_interp[q] += w * read_coarse_logical(xs[dx], ys[dy], zs[dz], q);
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
    var ux = 0.0;
    var uy = 0.0;
    var uz = 0.0;
    for (var q = 0u; q < 19u; q = q + 1u) {
        let fq = f_interp[q] * inv_w;
        f_interp[q] = fq;
        rho += fq;
        ux += f32(EX[q]) * fq;
        uy += f32(EY[q]) * fq;
        uz += f32(EZ[q]) * fq;
    }
    let inv_rho = 1.0 / max(rho, 0.05);
    ux *= inv_rho; uy *= inv_rho; uz *= inv_rho;
    let u2 = ux * ux + uy * uy + uz * uz;
    f_macro_pool[f_cell] = vec4<f32>(ux, uy, uz, rho);

    for (var q = 0u; q < 19u; q = q + 1u) {
        let eq = feq(q, rho, ux, uy, uz, u2);
        let f_new = eq + u.scale_c2f * (f_interp[q] - eq);
        write_f_slot(q, f_cell, f_new);
    }
}

// RESTRICTION (Fine -> Coarse): 1 workgroup of 64 threads (4x4x4 coarse cells) per interior fine brick.
// Every active interior fine brick (flags & 1 == 0) restricts its 8x8x8 fine cells conservatively
// into its exact 4x4x4 octant inside the parent coarse brick (zero races, arbitrary octree shapes!).
@compute @workgroup_size(64, 1, 1)
fn octree_fine_to_coarse_main(
    @builtin(local_invocation_index) lid: u32,
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(num_workgroups) nwg: vec3<u32>,
) {
    let f_slot = wid.x + wid.y * nwg.x;
    if f_slot >= u.num_fine_bricks {
        return;
    }
    let bc = f_brick_coords[f_slot];
    if (bc.w & 1u) != 0u {
        return; // Halo fine bricks are owned by coarse, not restricted back
    }

    let sub_x = lid & 3u;
    let sub_y = (lid >> 2u) & 3u;
    let sub_z = lid >> 4u;

    let cx = i32((bc.x * 8u) / 2u + sub_x);
    let cy = i32((bc.y * 8u) / 2u + sub_y);
    let cz = i32((bc.z * 8u) / 2u + sub_z);
    let c_pi = lookup_coarse_pool(cx, cy, cz);
    if c_pi < 0 || c_sdf_pool[u32(c_pi)] < 0.0 {
        return;
    }

    var f_sum: array<f32, 19>;
    for (var q = 0u; q < 19u; q = q + 1u) {
        f_sum[q] = 0.0;
    }
    var n_fluid = 0u;
    let f_base = f_slot * BRICK_CELLS;
    for (var dz = 0u; dz < 2u; dz = dz + 1u) {
        let lzf = sub_z * 2u + dz;
        for (var dy = 0u; dy < 2u; dy = dy + 1u) {
            let lyf = sub_y * 2u + dy;
            for (var dx = 0u; dx < 2u; dx = dx + 1u) {
                let lxf = sub_x * 2u + dx;
                let f_cell = f_base + lxf + 8u * lyf + 64u * lzf;
                if f_sdf_pool[f_cell] >= 0.0 {
                    n_fluid += 1u;
                    for (var q = 0u; q < 19u; q = q + 1u) {
                        f_sum[q] += read_f_slot(q, f_cell);
                    }
                }
            }
        }
    }
    // Only overwrite coarse cell when all 8 fine sub-cells are fluid (preserves coarse wall Bouzidi stability)
    if n_fluid < 8u {
        return;
    }

    let inv_8 = 0.125;
    var rho = 0.0;
    var ux = 0.0;
    var uy = 0.0;
    var uz = 0.0;
    for (var q = 0u; q < 19u; q = q + 1u) {
        let fq = f_sum[q] * inv_8;
        f_sum[q] = fq;
        rho += fq;
        ux += f32(EX[q]) * fq;
        uy += f32(EY[q]) * fq;
        uz += f32(EZ[q]) * fq;
    }
    let inv_rho = 1.0 / max(rho, 0.05);
    ux *= inv_rho; uy *= inv_rho; uz *= inv_rho;
    let u2 = ux * ux + uy * uy + uz * uz;

    for (var q = 0u; q < 19u; q = q + 1u) {
        let eq = feq(q, rho, ux, uy, uz, u2);
        let f_c = eq + u.scale_f2c * (f_sum[q] - eq);
        write_coarse_logical(cx, cy, cz, q, f_c);
    }
}
