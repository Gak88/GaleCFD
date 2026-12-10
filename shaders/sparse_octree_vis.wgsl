// GPU helpers for 3D Sparse Octree Brick Migration (live Dynamic AMR) & Multi-Level Render Compositing.

// 1. Live Dynamic AMR Brick Migration: copies surviving 8x8x8 bricks from old pool -> new pool on GPU
//    without reading populations back to CPU (`old_slot_for_new[new_slot] >= 0`).
struct MigrateUniforms {
    num_new_bricks: u32,
    old_pool_cells: u32,
    new_pool_cells: u32,
    _pad0: u32,
};

@group(0) @binding(0) var<uniform> mig: MigrateUniforms;
@group(0) @binding(1) var<storage, read> old_slot_for_new: array<i32>;
@group(0) @binding(2) var<storage, read> old_f_a: array<f32>;
@group(0) @binding(3) var<storage, read> old_f_b: array<f32>;
@group(0) @binding(4) var<storage, read_write> new_f_a: array<f32>;
@group(0) @binding(5) var<storage, read_write> new_f_b: array<f32>;
@group(0) @binding(6) var<storage, read> old_macro: array<vec4<f32>>;
@group(0) @binding(7) var<storage, read_write> new_macro: array<vec4<f32>>;
@group(0) @binding(8) var<storage, read> old_vel: array<vec4<f32>>;
@group(0) @binding(9) var<storage, read_write> new_vel: array<vec4<f32>>;

const BRICK_CELLS: u32 = 512u;

@compute @workgroup_size(64, 1, 1)
fn octree_migrate_bricks_main(
    @builtin(local_invocation_index) lid: u32,
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(num_workgroups) nwg: vec3<u32>,
) {
    let new_cell = (wid.x + wid.y * nwg.x) * 64u + lid;
    if new_cell >= mig.new_pool_cells {
        return;
    }
    let new_slot = new_cell / BRICK_CELLS;
    let old_slot = old_slot_for_new[new_slot];
    if old_slot < 0 {
        return;
    }
    let local = new_cell % BRICK_CELLS;
    let old_cell = u32(old_slot) * BRICK_CELLS + local;
    for (var q = 0u; q < 10u; q = q + 1u) {
        new_f_a[q * mig.new_pool_cells + new_cell] = old_f_a[q * mig.old_pool_cells + old_cell];
    }
    for (var q = 0u; q < 9u; q = q + 1u) {
        new_f_b[q * mig.new_pool_cells + new_cell] = old_f_b[q * mig.old_pool_cells + old_cell];
    }
    new_macro[new_cell] = old_macro[old_cell];
    new_vel[new_cell] = old_vel[old_cell];
}

// 2. Scatter / Composite a single Sparse Brick Level onto a dense visualization grid
//    (`macro_vis`, `sdf_vis`, `level_vis`) so `galecfd-render` (slices, 200k streamlines,
//    volumetric Q-criterion, surface Cp, and live Octree Level heatmap) renders multi-level
//    3D Sparse Octrees seamlessly at zero dense-LBM VRAM cost!
struct CompositeUniforms {
    vis_nx: u32,
    vis_ny: u32,
    vis_nz: u32,
    lvl_nx: u32,
    lvl_ny: u32,
    lvl_nz: u32,
    lvl_bx: u32,
    lvl_by: u32,
    lvl_bz: u32,
    level_index: u32,
    max_level: u32,
    _pad0: u32,
};

@group(0) @binding(0) var<uniform> cmp: CompositeUniforms;
@group(0) @binding(1) var<storage, read> lvl_brick_table: array<i32>;
@group(0) @binding(2) var<storage, read> lvl_brick_coords: array<vec4<u32>>;
@group(0) @binding(3) var<storage, read> lvl_macro_pool: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read> lvl_sdf_pool: array<f32>;
@group(0) @binding(5) var<storage, read_write> vis_macro: array<vec4<f32>>;
@group(0) @binding(6) var<storage, read_write> vis_sdf: array<f32>;
@group(0) @binding(7) var<storage, read_write> vis_level_scalar: array<f32>;

@compute @workgroup_size(64, 1, 1)
fn octree_composite_vis_main(
    @builtin(local_invocation_index) lid: u32,
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(num_workgroups) nwg: vec3<u32>,
) {
    let total = cmp.vis_nx * cmp.vis_ny * cmp.vis_nz;
    let v_idx = (wid.x + wid.y * nwg.x) * 64u + lid;
    if v_idx >= total {
        return;
    }
    let vx = v_idx % cmp.vis_nx;
    let tmp = v_idx / cmp.vis_nx;
    let vy = tmp % cmp.vis_ny;
    let vz = tmp / cmp.vis_ny;

    // Map visualization cell center into this octree level's virtual lattice coordinates
    if cmp.lvl_nx > cmp.vis_nx {
        // Conservative fluid-aware 2x2x2 box downsample from finer octree level -> vis grid
        // (eliminates nearest-neighbor aliasing & solid-cell pollution on curved surface Cp!).
        let ratio = cmp.lvl_nx / cmp.vis_nx;
        let x0 = vx * ratio;
        let y0 = vy * ratio;
        let z0 = vz * ratio;
        let stride = max(ratio / 2u, 1u);
        var m_sum = vec4<f32>(0.0);
        var n_fluid = 0u;
        var d_sum = 0.0;
        var n_valid = 0u;
        for (var dz = 0u; dz < 2u; dz = dz + 1u) {
            let gz = min(z0 + dz * stride, cmp.lvl_nz - 1u);
            for (var dy = 0u; dy < 2u; dy = dy + 1u) {
                let gy = min(y0 + dy * stride, cmp.lvl_ny - 1u);
                for (var dx = 0u; dx < 2u; dx = dx + 1u) {
                    let gx = min(x0 + dx * stride, cmp.lvl_nx - 1u);
                    let slot = lvl_brick_table[(gx >> 3u) + cmp.lvl_bx * ((gy >> 3u) + cmp.lvl_by * (gz >> 3u))];
                    if slot < 0 {
                        continue;
                    }
                    let b_flags = lvl_brick_coords[u32(slot)].w;
                    if cmp.level_index > 0u && (b_flags & 1u) != 0u {
                        continue;
                    }
                    let p_cell = u32(slot) * BRICK_CELLS + (gx & 7u) + 8u * (gy & 7u) + 64u * (gz & 7u);
                    let d = lvl_sdf_pool[p_cell];
                    d_sum = d_sum + d;
                    n_valid = n_valid + 1u;
                    if d >= 0.0 {
                        m_sum = m_sum + lvl_macro_pool[p_cell];
                        n_fluid = n_fluid + 1u;
                    }
                }
            }
        }
        if n_valid == 0u {
            return;
        }
        let scale_sdf = f32(cmp.vis_nx) / f32(cmp.lvl_nx);
        let d_avg = (d_sum / f32(n_valid)) * scale_sdf;
        vis_sdf[v_idx] = d_avg;
        if n_fluid > 0u {
            vis_macro[v_idx] = m_sum / f32(n_fluid);
        } else {
            vis_macro[v_idx] = vec4<f32>(0.0, 0.0, 0.0, 1.0);
        }
        let denom = f32(max(cmp.max_level, 1u));
        vis_level_scalar[v_idx] = f32(cmp.level_index) / denom;
        return;
    }

    let lx_f = ((f32(vx) + 0.5) / f32(cmp.vis_nx)) * f32(cmp.lvl_nx) - 0.5;
    let ly_f = ((f32(vy) + 0.5) / f32(cmp.vis_ny)) * f32(cmp.lvl_ny) - 0.5;
    let lz_f = ((f32(vz) + 0.5) / f32(cmp.vis_nz)) * f32(cmp.lvl_nz) - 0.5;

    let gx = u32(clamp(round(lx_f), 0.0, f32(cmp.lvl_nx - 1u)));
    let gy = u32(clamp(round(ly_f), 0.0, f32(cmp.lvl_ny - 1u)));
    let gz = u32(clamp(round(lz_f), 0.0, f32(cmp.lvl_nz - 1u)));

    let bix = gx >> 3u;
    let biy = gy >> 3u;
    let biz = gz >> 3u;
    let slot = lvl_brick_table[bix + cmp.lvl_bx * (biy + cmp.lvl_by * biz)];
    if slot < 0 {
        if cmp.level_index == 0u {
            vis_macro[v_idx] = vec4<f32>(0.0, 0.0, 0.0, 1.0);
            vis_sdf[v_idx] = -2.0;
            vis_level_scalar[v_idx] = 0.0;
        }
        return;
    }
    // Skip exterior halo bricks on refined child levels so interior restriction/display stays crisp
    let b_flags = lvl_brick_coords[u32(slot)].w;
    if cmp.level_index > 0u && (b_flags & 1u) != 0u {
        return;
    }

    let p_cell = u32(slot) * BRICK_CELLS + (gx & 7u) + 8u * (gy & 7u) + 64u * (gz & 7u);
    let m = lvl_macro_pool[p_cell];
    let d = lvl_sdf_pool[p_cell];
    vis_macro[v_idx] = m;
    // Rescale SDF into vis_grid units for clean surface clipping & particle wall collision
    let scale_sdf = f32(cmp.vis_nx) / f32(cmp.lvl_nx);
    vis_sdf[v_idx] = d * scale_sdf;
    let denom = f32(max(cmp.max_level, 1u));
    vis_level_scalar[v_idx] = f32(cmp.level_index) / denom;
}
