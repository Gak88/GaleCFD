//! Production `8×8×8` Sparse Brick In-Place AA-Pattern D3Q19 GPU LBM Solver
//! (`shaders/sparse_aa_lbm.wgsl` + `shaders/sparse_boundary.wgsl`).
//!
//! Allocates GPU distribution, macro, velocity, and SDF VRAM **only** for active `8×8×8` bricks
//! (fluid + 1-cell wall envelope / irregular octree refinement shells), leaving solid interiors
//! and quiescent far-field bricks at `brick_table = -1` (**zero bytes of distribution VRAM**).
//!
//! Supports full GaleCFD physics parity:
//! - In-place AA-pattern `D3Q19` Dynamic HRR-Cumulant collision + exact Guo forcing
//! - WALE SGS turbulence across `8×8×8` brick boundaries via L1-cached 27-neighbor table
//! - Race-free 2nd-order TVD Quadratic Bouzidi + exact BVH outward normals + double-sided thin baffles
//! - Duprat (2011) non-equilibrium pressure-gradient WMLES + 6-DoF MEM force/moment reduction
//! - Per-brick GPU Q-criterion / vorticity error indicator for Dynamic 3D Octree AMR

use crate::gpu::{GpuContext, GpuError};
use crate::lattice::{d3q19_feq, D3Q19_E, D3Q19_OPP, D3Q19_W};
#[cfg(not(target_arch = "wasm32"))]
use crate::lbm3d::ForceSample;
use crate::lbm3d::{dispatch_2d_for_wgs, AreaMode, GroundMode, Lbm3dConfig};
use bytemuck::{Pod, Zeroable};
use galecfd_geo::{Bvh, Mesh, SurfaceBoundaryHints, VoxelGrid};
use galecfd_project::{CollisionModel, TurbulenceModel};
use glam::Vec3;
#[cfg(not(target_arch = "wasm32"))]
use rayon::prelude::*;
use std::collections::{HashMap, HashSet};
use wgpu::util::DeviceExt;

const SHADER_SPARSE_AA: &str = include_str!("../../../shaders/sparse_aa_lbm.wgsl");
const SHADER_SPARSE_BND: &str = include_str!("../../../shaders/sparse_boundary.wgsl");
const SHADER_OCTREE_VIS: &str = include_str!("../../../shaders/sparse_octree_vis.wgsl");

pub const SPARSE_BRICK_SIDE: u32 = 8;
pub const SPARSE_BRICK_CELLS: usize = 512;

/// Brick flag bit 0: exterior halo brick owned by parent coarse level (prolongated, not restricted).
pub const BRICK_FLAG_HALO: u32 = 1 << 0;
/// Brick flag bit 1: newly spawned brick during live Dynamic AMR (prolongated once from parent).
pub const BRICK_FLAG_NEW: u32 = 1 << 1;

/// Metadata for a single active `8×8×8` brick in a [`SparseBrickLevel`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ActiveBrickSpec {
    pub bix: u32,
    pub biy: u32,
    pub biz: u32,
    pub flags: u32,
}

/// Memory, sparsity, and geometry diagnostics for one [`SparseBrickLevel`].
#[derive(Clone, Copy, Debug, Default)]
pub struct SparseBrickLevelStats {
    pub nx: u32,
    pub ny: u32,
    pub nz: u32,
    pub bx: u32,
    pub by: u32,
    pub bz: u32,
    pub total_bricks: u32,
    pub active_bricks: u32,
    pub interior_bricks: u32,
    pub halo_bricks: u32,
    pub boundary_links: u32,
    pub exact_normal_links: u32,
    pub thin_baffle_links: u32,
    pub sparse_vram_bytes: u64,
    pub dense_equiv_vram_bytes: u64,
    pub vram_savings_ratio: f64,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
struct SparseAaUniformsRaw {
    nx: u32,
    ny: u32,
    nz: u32,
    pool_cells: u32,
    bx: u32,
    by: u32,
    bz: u32,
    num_active_bricks: u32,
    step: u32,
    ramp_start_step: u32,
    ramp_steps: u32,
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
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
struct SparseBndUniformsRaw {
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
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
struct SparseBoundaryLinkRaw {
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
    link_flags: u32,
    gx: u32,
    gy: u32,
    gz: u32,
    _pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
struct SparseForcePartialRaw {
    fx: f32,
    fy: f32,
    fz: f32,
    _pad0: f32,
    mx: f32,
    my: f32,
    mz: f32,
    _pad1: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
struct MigrateUniformsRaw {
    num_new_bricks: u32,
    old_pool_cells: u32,
    new_pool_cells: u32,
    _pad0: u32,
}

/// CPU-side sparse brick voxel data evaluated ONLY on active bricks (zero dense `nx*ny*nz` RAM!).
#[derive(Clone, Debug)]
pub struct SparseBrickVoxelData {
    pub nx: u32,
    pub ny: u32,
    pub nz: u32,
    pub bx: u32,
    pub by: u32,
    pub bz: u32,
    pub bricks: Vec<ActiveBrickSpec>,
    pub brick_table: Vec<i32>,
    pub sdf_pool: Vec<f32>,
    pub exact_normals: Vec<(u32, [f32; 3])>, // (pool_cell_idx, unit_normal)
    pub thin_baffles: Vec<SparseThinBaffle>,
}

/// Double-sided sub-voxel thin baffle indexed directly into a [`SparseBrickLevel`] pool.
#[derive(Clone, Copy, Debug)]
pub struct SparseThinBaffle {
    pub fluid_pool_idx: u32,
    pub other_pool_idx: u32,
    pub gx: u32,
    pub gy: u32,
    pub gz: u32,
    pub q: u8,
    pub qw: f32,
    pub normal: [f32; 3],
    pub body_id: u16,
}

const D3Q19_HALF_EDGES: [(u8, u8, [i32; 3]); 9] = [
    (1, 2, [1, 0, 0]),
    (3, 4, [0, 1, 0]),
    (5, 6, [0, 0, 1]),
    (7, 10, [1, 1, 0]),
    (8, 9, [-1, 1, 0]),
    (11, 14, [1, 0, 1]),
    (12, 13, [-1, 0, 1]),
    (15, 18, [0, 1, 1]),
    (16, 17, [0, -1, 1]),
];

/// Evaluates exact BVH SDF, exact outward surface normals, and double-sided thin baffles **only**
/// on the requested `bricks` list (O(active bricks) RAM & CPU — never allocates a dense `nx*ny*nz` array!).
#[must_use]
pub fn voxelize_sparse_bricks_from_bvh(
    bvh: &Bvh,
    open_shell_fallback: bool,
    nx: u32,
    ny: u32,
    nz: u32,
    bricks: Vec<ActiveBrickSpec>,
) -> SparseBrickVoxelData {
    let bx = nx.div_ceil(SPARSE_BRICK_SIDE).max(1);
    let by = ny.div_ceil(SPARSE_BRICK_SIDE).max(1);
    let bz = nz.div_ceil(SPARSE_BRICK_SIDE).max(1);
    let nx = bx * SPARSE_BRICK_SIDE;
    let ny = by * SPARSE_BRICK_SIDE;
    let nz = bz * SPARSE_BRICK_SIDE;

    let mut brick_table = vec![-1_i32; (bx * by * bz) as usize];
    for (slot, b) in bricks.iter().enumerate() {
        if b.bix < bx && b.biy < by && b.biz < bz {
            let ti = (b.bix + bx * (b.biy + by * b.biz)) as usize;
            brick_table[ti] = slot as i32;
        }
    }

    let n_bricks = bricks.len();
    let pool_cells = n_bricks * SPARSE_BRICK_CELLS;
    let band = 2.6_f32;
    let band_sq = band * band;

    let eval_one_brick = |slot: usize| -> (Vec<f32>, Vec<(u32, [f32; 3])>) {
        let b = bricks[slot];
        let x0 = b.bix * 8;
        let y0 = b.biy * 8;
        let z0 = b.biz * 8;
        let bmin = Vec3::new(x0 as f32, y0 as f32, z0 as f32);
        let bmax = Vec3::new((x0 + 7) as f32, (y0 + 7) as f32, (z0 + 7) as f32);
        let near_surface = !bvh.is_empty() && bvh.overlaps_padded_box(bmin, bmax, band);

        let mut sdf_b = vec![3.0_f32; SPARSE_BRICK_CELLS];
        let mut norms_b = Vec::new();
        let mut hits = Vec::new();
        let base_pool = (slot * SPARSE_BRICK_CELLS) as u32;

        for lz in 0..8_u32 {
            let gz = z0 + lz;
            let pz = gz as f32 + 2.7183e-4;
            for ly in 0..8_u32 {
                let gy = y0 + ly;
                let py = gy as f32 + 1.3719e-4;
                if !bvh.is_empty() {
                    bvh.x_ray_intersections(py, pz, &mut hits);
                    hits.sort_by(|a, b_v| a.total_cmp(b_v));
                } else {
                    hits.clear();
                }

                for lx in 0..8_u32 {
                    let gx = x0 + lx;
                    let local = (lx + 8 * ly + 64 * lz) as usize;
                    let on_outer = gx == 0 || gx + 1 == nx || gy == 0 || gy + 1 == ny;
                    let mut inside = false;
                    if !on_outer && hits.len() >= 2 {
                        let xf = gx as f32;
                        for pair in hits.as_chunks::<2>().0 {
                            if xf >= pair[0] && xf <= pair[1] {
                                inside = true;
                                break;
                            }
                        }
                    }

                    let mut dist = 3.0_f32;
                    let mut n_unit = Vec3::ZERO;
                    if near_surface {
                        let p = Vec3::new(gx as f32, gy as f32, gz as f32);
                        if let Some(hit) = bvh.closest_surface_hit(p, band_sq) {
                            let d_raw = hit.dist_sq.sqrt();
                            if d_raw.is_finite() {
                                dist = d_raw.clamp(1.0e-4, 3.0);
                            }
                            if hit.dist_sq <= 1.85 * 1.85 {
                                let v_out = p - hit.closest_point;
                                n_unit = if v_out.length_squared() > 1.0e-8 {
                                    v_out.normalize()
                                } else if hit.tri_normal.length_squared() > 0.25 {
                                    hit.tri_normal
                                } else {
                                    Vec3::ZERO
                                };
                            }
                        }
                    }

                    let is_solid = if on_outer {
                        false
                    } else if inside {
                        true
                    } else {
                        open_shell_fallback && dist <= 0.55
                    };

                    if is_solid {
                        sdf_b[local] = -dist;
                    } else {
                        sdf_b[local] = dist;
                        if n_unit.length_squared() > 0.5 {
                            norms_b.push((base_pool + local as u32, n_unit.to_array()));
                        }
                    }
                }
            }
        }
        (sdf_b, norms_b)
    };

    type BrickEvalResult = (Vec<f32>, Vec<(u32, [f32; 3])>);
    #[cfg(not(target_arch = "wasm32"))]
    let per_brick: Vec<BrickEvalResult> =
        (0..n_bricks).into_par_iter().map(eval_one_brick).collect();
    #[cfg(target_arch = "wasm32")]
    let per_brick: Vec<BrickEvalResult> = (0..n_bricks).map(eval_one_brick).collect();

    let mut sdf_pool = Vec::with_capacity(pool_cells);
    let mut exact_normals = Vec::new();
    for (sb, nb) in per_brick {
        sdf_pool.extend_from_slice(&sb);
        exact_normals.extend(nb);
    }
    exact_normals.sort_unstable_by_key(|&(idx, _)| idx);

    // Double-sided sub-voxel thin baffles across fluid-fluid edges in active surface bricks
    let lookup_pool = |gx: i32, gy: i32, gz: i32| -> Option<u32> {
        if gx < 0 || gy < 0 || gz < 0 || gx >= nx as i32 || gy >= ny as i32 || gz >= nz as i32 {
            return None;
        }
        let s = brick_table
            [((gx as u32 >> 3) + bx * ((gy as u32 >> 3) + by * (gz as u32 >> 3))) as usize];
        if s < 0 {
            return None;
        }
        let local = (gx as u32 & 7) + 8 * (gy as u32 & 7) + 64 * (gz as u32 & 7);
        Some((s as u32) * 512 + local)
    };

    let scan_baffles_brick = |slot: usize| -> Vec<SparseThinBaffle> {
        if bvh.is_empty() {
            return Vec::new();
        }
        let b = bricks[slot];
        let x0 = b.bix * 8;
        let y0 = b.biy * 8;
        let z0 = b.biz * 8;
        let bmin = Vec3::new(x0 as f32, y0 as f32, z0 as f32);
        let bmax = Vec3::new((x0 + 7) as f32, (y0 + 7) as f32, (z0 + 7) as f32);
        if !bvh.overlaps_padded_box(bmin, bmax, 1.5) {
            return Vec::new();
        }
        let mut out = Vec::new();
        for lz in 0..8_u32 {
            let gz = z0 + lz;
            for ly in 0..8_u32 {
                let gy = y0 + ly;
                for lx in 0..8_u32 {
                    let gx = x0 + lx;
                    if gx == 0 || gx + 1 >= nx || gy == 0 || gy + 1 >= ny {
                        continue;
                    }
                    let pa_idx = (slot as u32) * 512 + lx + 8 * ly + 64 * lz;
                    let d_a = sdf_pool[pa_idx as usize];
                    if !(0.0..=1.15).contains(&d_a) {
                        continue;
                    }
                    let pa = Vec3::new(gx as f32, gy as f32, gz as f32);
                    for &(q_fwd, q_bwd, [dx, dy, dz]) in &D3Q19_HALF_EDGES {
                        let bx_c = gx as i32 + dx;
                        let by_c = gy as i32 + dy;
                        let bz_c = gz as i32 + dz;
                        if bx_c <= 0 || bx_c + 1 >= nx as i32 || by_c <= 0 || by_c + 1 >= ny as i32
                        {
                            continue;
                        }
                        let Some(pb_idx) = lookup_pool(bx_c, by_c, bz_c) else {
                            continue;
                        };
                        let d_b = sdf_pool[pb_idx as usize];
                        if !(0.0..=1.15).contains(&d_b) {
                            continue;
                        }
                        let pb = Vec3::new(bx_c as f32, by_c as f32, bz_c as f32);
                        if let Some((t_a, n_a)) = bvh.segment_first_hit(pa, pb) {
                            let (t_b, n_b) =
                                bvh.segment_first_hit(pb, pa).unwrap_or((1.0 - t_a, -n_a));
                            out.push(SparseThinBaffle {
                                fluid_pool_idx: pa_idx,
                                other_pool_idx: pb_idx,
                                gx,
                                gy,
                                gz,
                                q: q_bwd,
                                qw: t_a.clamp(0.02, 0.98),
                                normal: n_a.to_array(),
                                body_id: 1,
                            });
                            out.push(SparseThinBaffle {
                                fluid_pool_idx: pb_idx,
                                other_pool_idx: pa_idx,
                                gx: bx_c as u32,
                                gy: by_c as u32,
                                gz: bz_c as u32,
                                q: q_fwd,
                                qw: t_b.clamp(0.02, 0.98),
                                normal: n_b.to_array(),
                                body_id: 1,
                            });
                        }
                    }
                }
            }
        }
        out
    };

    #[cfg(not(target_arch = "wasm32"))]
    let thin_baffles: Vec<SparseThinBaffle> = (0..n_bricks)
        .into_par_iter()
        .flat_map(scan_baffles_brick)
        .collect();
    #[cfg(target_arch = "wasm32")]
    let thin_baffles: Vec<SparseThinBaffle> = (0..n_bricks).flat_map(scan_baffles_brick).collect();

    SparseBrickVoxelData {
        nx,
        ny,
        nz,
        bx,
        by,
        bz,
        bricks,
        brick_table,
        sdf_pool,
        exact_normals,
        thin_baffles,
    }
}

/// Builds a [`SparseBrickVoxelData`] from a dense SDF + optional hints, automatically culling
/// 100%-solid interior `8×8×8` bricks (keeping only bricks containing fluid OR within 1 brick
/// of a fluid boundary cell for exact AA Bouzidi solid slots).
#[must_use]
#[allow(clippy::too_many_arguments)]
pub fn build_sparse_voxel_data_from_dense(
    nx_in: u32,
    ny_in: u32,
    nz_in: u32,
    sdf_dense: &[f32],
    hints: Option<&SurfaceBoundaryHints>,
    x_periodic: bool,
    y_periodic: bool,
    z_periodic: bool,
) -> SparseBrickVoxelData {
    let bx = nx_in.div_ceil(SPARSE_BRICK_SIDE).max(1);
    let by = ny_in.div_ceil(SPARSE_BRICK_SIDE).max(1);
    let bz = nz_in.div_ceil(SPARSE_BRICK_SIDE).max(1);
    let nx = bx * SPARSE_BRICK_SIDE;
    let ny = by * SPARSE_BRICK_SIDE;
    let nz = bz * SPARSE_BRICK_SIDE;

    let sample_dense = |gx: u32, gy: u32, gz: u32| -> f32 {
        if gx >= nx_in || gy >= ny_in || gz >= nz_in {
            return -2.0;
        }
        let idx = (gx + nx_in * (gy + ny_in * gz)) as usize;
        sdf_dense.get(idx).copied().unwrap_or(-2.0)
    };

    let total_b = (bx * by * bz) as usize;
    let mut keep_brick = vec![false; total_b];
    for z in 0..nz {
        let lz = z & 7;
        for y in 0..ny {
            let ly = y & 7;
            for x in 0..nx {
                if sample_dense(x, y, z) < 0.0 {
                    continue;
                }
                let bi = ((x >> 3) + bx * ((y >> 3) + by * (z >> 3))) as usize;
                keep_brick[bi] = true;
                // Only fluid cells on the 1-cell border of an 8³ brick can have a D3Q19 neighbor in another brick.
                let lx = x & 7;
                if lx == 0 || lx == 7 || ly == 0 || ly == 7 || lz == 0 || lz == 7 {
                    for &[ex, ey, ez] in &D3Q19_E[1..] {
                        let gx = if x_periodic {
                            (x as i32 + ex).rem_euclid(nx as i32)
                        } else {
                            x as i32 + ex
                        };
                        let gy = if y_periodic {
                            (y as i32 + ey).rem_euclid(ny as i32)
                        } else {
                            y as i32 + ey
                        };
                        let gz = if z_periodic {
                            (z as i32 + ez).rem_euclid(nz as i32)
                        } else {
                            z as i32 + ez
                        };
                        if gx < 0
                            || gy < 0
                            || gz < 0
                            || gx >= nx as i32
                            || gy >= ny as i32
                            || gz >= nz as i32
                        {
                            continue;
                        }
                        let nbi = (((gx as u32) >> 3)
                            + bx * (((gy as u32) >> 3) + by * ((gz as u32) >> 3)))
                            as usize;
                        keep_brick[nbi] = true;
                    }
                }
            }
        }
    }

    let mut bricks = Vec::new();
    let mut brick_table = vec![-1_i32; total_b];
    for biz in 0..bz {
        for biy in 0..by {
            for bix in 0..bx {
                let bi = (bix + bx * (biy + by * biz)) as usize;
                if keep_brick[bi] {
                    let slot = bricks.len() as i32;
                    brick_table[bi] = slot;
                    bricks.push(ActiveBrickSpec {
                        bix,
                        biy,
                        biz,
                        flags: 0,
                    });
                }
            }
        }
    }

    let pool_cells = bricks.len() * SPARSE_BRICK_CELLS;
    let mut sdf_pool = vec![-2.0_f32; pool_cells];
    let mut exact_normals = Vec::new();
    for (slot, b) in bricks.iter().enumerate() {
        let base = slot * SPARSE_BRICK_CELLS;
        for lz in 0..8_u32 {
            let gz = b.biz * 8 + lz;
            for ly in 0..8_u32 {
                let gy = b.biy * 8 + ly;
                for lx in 0..8_u32 {
                    let gx = b.bix * 8 + lx;
                    let local = (lx + 8 * ly + 64 * lz) as usize;
                    let d = sample_dense(gx, gy, gz);
                    sdf_pool[base + local] = d;
                    if d >= 0.0 && gx < nx_in && gy < ny_in && gz < nz_in {
                        let d_idx = gx + nx_in * (gy + ny_in * gz);
                        if let Some(n) = hints.and_then(|h| h.normal_for_cell(d_idx)) {
                            exact_normals.push(((base + local) as u32, n));
                        }
                    }
                }
            }
        }
    }
    exact_normals.sort_unstable_by_key(|&(i, _)| i);

    let mut thin_baffles = Vec::new();
    if let Some(h) = hints {
        let dense_to_pool = |d_idx: u32| -> Option<(u32, u32, u32, u32)> {
            let gx = d_idx % nx_in;
            let tmp = d_idx / nx_in;
            let gy = tmp % ny_in;
            let gz = tmp / ny_in;
            let s = brick_table[((gx >> 3) + bx * ((gy >> 3) + by * (gz >> 3))) as usize];
            if s < 0 {
                return None;
            }
            let p = (s as u32) * 512 + (gx & 7) + 8 * (gy & 7) + 64 * (gz & 7);
            Some((p, gx, gy, gz))
        };
        for tb in &h.thin_baffles {
            if let (Some((pf, gx, gy, gz)), Some((po, _, _, _))) =
                (dense_to_pool(tb.fluid_idx), dense_to_pool(tb.other_idx))
            {
                thin_baffles.push(SparseThinBaffle {
                    fluid_pool_idx: pf,
                    other_pool_idx: po,
                    gx,
                    gy,
                    gz,
                    q: tb.q,
                    qw: tb.qw,
                    normal: tb.normal,
                    body_id: tb.body_id,
                });
            }
        }
    }

    SparseBrickVoxelData {
        nx,
        ny,
        nz,
        bx,
        by,
        bz,
        bricks,
        brick_table,
        sdf_pool,
        exact_normals,
        thin_baffles,
    }
}

/// Production single-level `8×8×8` Sparse Brick AA-HRR-Cumulant GPU LBM solver.
/// Can run standalone (culling solid interior bricks) or as any level inside [`crate::SparseOctreeSolver`].
pub struct SparseBrickLevel {
    gpu: GpuContext,
    config: Lbm3dConfig,
    bx: u32,
    by: u32,
    bz: u32,
    bricks: Vec<ActiveBrickSpec>,
    brick_table_cpu: Vec<i32>,
    stats: SparseBrickLevelStats,
    step_count: u64,
    #[cfg_attr(target_arch = "wasm32", allow(dead_code))]
    initial_mass: f64,

    f_buf_a: wgpu::Buffer,
    f_buf_b: wgpu::Buffer,
    brick_table_buf: wgpu::Buffer,
    _brick_neighbors_buf: wgpu::Buffer,
    brick_coords_buf: wgpu::Buffer,
    sdf_pool_buf: wgpu::Buffer,
    macro_pool_buf: wgpu::Buffer,
    vel_bufs: [wgpu::Buffer; 2],
    #[cfg_attr(target_arch = "wasm32", allow(dead_code))]
    brick_metrics_buf: wgpu::Buffer,

    _links_buf: wgpu::Buffer,
    _bouzidi_vals_buf: wgpu::Buffer,
    #[cfg_attr(target_arch = "wasm32", allow(dead_code))]
    force_partials_buf: wgpu::Buffer,
    num_links: u32,
    num_link_wgs: u32,

    aa_uniform_buf: wgpu::Buffer,
    bnd_uniform_buf: wgpu::Buffer,

    even_pipeline: wgpu::ComputePipeline,
    odd_pipeline: wgpu::ComputePipeline,
    metrics_pipeline: wgpu::ComputePipeline,
    bnd_pre_pipeline: wgpu::ComputePipeline,
    bnd_apply_pipeline: wgpu::ComputePipeline,
    migrate_pipeline: wgpu::ComputePipeline,
    migrate_bgl: wgpu::BindGroupLayout,

    step_bgs: [wgpu::BindGroup; 2],
    bnd_bgs: [wgpu::BindGroup; 2],
}

impl SparseBrickLevel {
    /// Builds a standalone sparse brick level from a [`VoxelGrid`], culling solid interior bricks
    /// and preserving exact BVH normals & double-sided thin baffles.
    pub fn new_from_voxel(
        gpu: GpuContext,
        mut config: Lbm3dConfig,
        voxel: &VoxelGrid,
    ) -> Result<Self, GpuError> {
        let data = build_sparse_voxel_data_from_dense(
            voxel.nx,
            voxel.ny,
            voxel.nz,
            &voxel.sdf,
            Some(&voxel.surface_hints),
            config.x_periodic,
            config.y_periodic,
            config.z_periodic,
        );
        config.nx = data.nx;
        config.ny = data.ny;
        config.nz = data.nz;
        Self::new_from_sparse_data(gpu, config, data)
    }

    /// Builds a sparse brick level directly from pre-evaluated [`SparseBrickVoxelData`]
    /// (used both for standalone domains and for surface-conforming 3D Octree child levels).
    pub fn new_from_sparse_data(
        gpu: GpuContext,
        mut config: Lbm3dConfig,
        data: SparseBrickVoxelData,
    ) -> Result<Self, GpuError> {
        if gpu.limits.max_storage_buffers_per_shader_stage < 9 {
            return Err(GpuError::Validation(format!(
                "SparseBrickLevel requires >= 9 storage buffers per stage (adapter has {})",
                gpu.limits.max_storage_buffers_per_shader_stage
            )));
        }
        if data.bricks.is_empty() {
            return Err(GpuError::Validation(
                "SparseBrickLevel requires at least 1 active 8x8x8 brick".to_string(),
            ));
        }

        config.nx = data.nx;
        config.ny = data.ny;
        config.nz = data.nz;
        let (bx, by, bz) = (data.bx, data.by, data.bz);
        let num_active = data.bricks.len() as u32;
        let pool_cells = data.bricks.len() * SPARSE_BRICK_CELLS;

        // Build L1-cached 27-neighbor brick table [slot * 27 + (dx+1) + 3*(dy+1) + 9*(dz+1)]
        let brick_neighbors = build_27_neighbor_table(
            &data.bricks,
            &data.brick_table,
            bx,
            by,
            bz,
            config.x_periodic,
            config.y_periodic,
            config.z_periodic,
        );
        let brick_coords: Vec<[u32; 4]> = data
            .bricks
            .iter()
            .map(|b| [b.bix, b.biy, b.biz, b.flags])
            .collect();

        // Build sparse Bouzidi + Exact BVH Normal + Double-Sided Thin Baffle links
        let (links, exact_normal_links, thin_baffle_links) =
            build_sparse_boundary_links(&config, &data);
        let num_links = links.len() as u32;
        let num_link_wgs = num_links.div_ceil(64).max(1);

        // Initialize AA populations (equilibrium at initial flow; non-periodic octree levels start at u_lb too)
        let u_init = if config.x_periodic {
            0.0_f32
        } else {
            config.u_lb
        };
        let mut f_a = vec![0.0_f32; 10 * pool_cells];
        let mut f_b = vec![0.0_f32; 9 * pool_cells];
        let mut macro_init = vec![[0.0_f32; 4]; pool_cells];
        let mut vel_init = vec![[0.0_f32; 4]; pool_cells];
        let mut initial_mass = 0.0_f64;

        let u_rest: [f32; 19] = std::array::from_fn(|q| D3Q19_W[q] as f32);
        let u_free: [f32; 19] =
            std::array::from_fn(|q| d3q19_feq(q, 1.0, [f64::from(u_init), 0.0, 0.0]) as f32);

        for (i, &d) in data.sdf_pool.iter().enumerate() {
            if d < 0.0 {
                macro_init[i] = [0.0, 0.0, 0.0, 1.0];
                for q in 0..10 {
                    f_a[q * pool_cells + i] = u_rest[q];
                }
                for q in 10..19 {
                    f_b[(q - 10) * pool_cells + i] = u_rest[q];
                }
            } else {
                initial_mass += 1.0;
                let ux = if u_init == 0.0 {
                    0.0
                } else if d >= 2.0 {
                    u_init
                } else {
                    u_init * (d / 2.0).clamp(0.0, 1.0)
                };
                macro_init[i] = [ux, 0.0, 0.0, 1.0];
                vel_init[i] = [ux, 0.0, 0.0, 0.0];
                for q in 0..19 {
                    let val = if u_init == 0.0 {
                        u_rest[q]
                    } else if d >= 2.0 {
                        u_free[q]
                    } else {
                        d3q19_feq(q, 1.0, [f64::from(ux), 0.0, 0.0]) as f32
                    };
                    if q < 10 {
                        f_a[q * pool_cells + i] = val;
                    } else {
                        f_b[(q - 10) * pool_cells + i] = val;
                    }
                }
            }
        }

        let f_a_bytes = (f_a.len() * 4) as u64;
        let f_b_bytes = (f_b.len() * 4) as u64;
        gpu.ensure_storage_binding_fits(f_a_bytes)?;
        gpu.ensure_storage_binding_fits(f_b_bytes)?;

        let f_buf_a = gpu
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("sparse-aa-f-a"),
                contents: bytemuck::cast_slice(&f_a),
                usage: wgpu::BufferUsages::STORAGE
                    | wgpu::BufferUsages::COPY_SRC
                    | wgpu::BufferUsages::COPY_DST,
            });
        let f_buf_b = gpu
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("sparse-aa-f-b"),
                contents: bytemuck::cast_slice(&f_b),
                usage: wgpu::BufferUsages::STORAGE
                    | wgpu::BufferUsages::COPY_SRC
                    | wgpu::BufferUsages::COPY_DST,
            });
        let brick_table_buf = gpu
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("sparse-brick-table"),
                contents: bytemuck::cast_slice(&data.brick_table),
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            });
        let brick_neighbors_buf =
            gpu.device
                .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("sparse-brick-neighbors"),
                    contents: bytemuck::cast_slice(&brick_neighbors),
                    usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                });
        let brick_coords_buf = gpu
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("sparse-brick-coords"),
                contents: bytemuck::cast_slice(&brick_coords),
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            });
        let sdf_pool_buf = gpu
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("sparse-sdf-pool"),
                contents: bytemuck::cast_slice(&data.sdf_pool),
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            });
        let macro_pool_buf = gpu
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("sparse-macro-pool"),
                contents: bytemuck::cast_slice(&macro_init),
                usage: wgpu::BufferUsages::STORAGE
                    | wgpu::BufferUsages::COPY_SRC
                    | wgpu::BufferUsages::COPY_DST,
            });
        let vel_a = gpu
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("sparse-vel-a"),
                contents: bytemuck::cast_slice(&vel_init),
                usage: wgpu::BufferUsages::STORAGE
                    | wgpu::BufferUsages::COPY_SRC
                    | wgpu::BufferUsages::COPY_DST,
            });
        let vel_b = gpu
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("sparse-vel-b"),
                contents: bytemuck::cast_slice(&vel_init),
                usage: wgpu::BufferUsages::STORAGE
                    | wgpu::BufferUsages::COPY_SRC
                    | wgpu::BufferUsages::COPY_DST,
            });
        let brick_metrics_buf = gpu.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("sparse-brick-metrics"),
            size: (num_active as u64).max(1) * 16,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });

        let mut links_padded = links;
        let links_cap = links_padded.len().max(64);
        links_padded.resize(links_cap, SparseBoundaryLinkRaw::zeroed());
        let links_buf = gpu
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("sparse-bnd-links"),
                contents: bytemuck::cast_slice(&links_padded),
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            });
        let bouzidi_vals_buf = gpu.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("sparse-bouzidi-vals"),
            size: (links_cap * 4) as u64,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });
        let force_partials_buf = gpu.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("sparse-force-partials"),
            size: (num_link_wgs as usize * std::mem::size_of::<SparseForcePartialRaw>()) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });

        // Dynamic uniform rings (2 slots: parity 0 & parity 1, plus 2 slots for write_macro / forces)
        let aa_uniform_buf = gpu.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("sparse-aa-uniforms"),
            size: 64 * 256,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let bnd_uniform_buf = gpu.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("sparse-bnd-uniforms"),
            size: 64 * 256,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let aa_shader = gpu
            .device
            .create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("sparse-aa-lbm-shader"),
                source: wgpu::ShaderSource::Wgsl(SHADER_SPARSE_AA.into()),
            });
        let bnd_shader = gpu
            .device
            .create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("sparse-boundary-shader"),
                source: wgpu::ShaderSource::Wgsl(SHADER_SPARSE_BND.into()),
            });
        let vis_shader = gpu
            .device
            .create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("sparse-octree-migrate-shader"),
                source: wgpu::ShaderSource::Wgsl(SHADER_OCTREE_VIS.into()),
            });

        let s_rw = wgpu::BufferBindingType::Storage { read_only: false };
        let s_ro = wgpu::BufferBindingType::Storage { read_only: true };
        let sb = |binding: u32, ty: wgpu::BufferBindingType| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty,
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        };
        let ub = |binding: u32, min_sz: usize, dynamic: bool| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Uniform,
                has_dynamic_offset: dynamic,
                min_binding_size: std::num::NonZeroU64::new(min_sz as u64),
            },
            count: None,
        };

        let step_bgl = gpu
            .device
            .create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("sparse-aa-bgl"),
                entries: &[
                    ub(0, std::mem::size_of::<SparseAaUniformsRaw>(), true),
                    sb(1, s_rw),
                    sb(2, s_rw),
                    sb(3, s_ro),
                    sb(4, s_ro),
                    sb(5, s_ro),
                    sb(6, s_rw),
                    sb(7, s_ro),
                    sb(8, s_rw),
                    sb(9, s_rw),
                ],
            });
        let step_pl = gpu
            .device
            .create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("sparse-aa-pl"),
                bind_group_layouts: &[&step_bgl],
                push_constant_ranges: &[],
            });
        let mk_pipe = |lbl, layout, module, entry| {
            gpu.device
                .create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                    label: Some(lbl),
                    layout: Some(layout),
                    module,
                    entry_point: Some(entry),
                    compilation_options: Default::default(),
                    cache: None,
                })
        };
        let even_pipeline = mk_pipe("sparse-aa-even", &step_pl, &aa_shader, "sparse_even_main");
        let odd_pipeline = mk_pipe("sparse-aa-odd", &step_pl, &aa_shader, "sparse_odd_main");
        let metrics_pipeline = mk_pipe(
            "sparse-brick-metrics",
            &step_pl,
            &aa_shader,
            "sparse_brick_metrics_main",
        );

        let bnd_bgl = gpu
            .device
            .create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("sparse-bnd-bgl"),
                entries: &[
                    ub(0, std::mem::size_of::<SparseBndUniformsRaw>(), true),
                    sb(1, s_rw),
                    sb(2, s_rw),
                    sb(3, s_ro),
                    sb(4, s_rw),
                    sb(5, s_rw),
                    sb(6, s_ro),
                    sb(7, s_ro),
                    sb(8, s_ro),
                ],
            });
        let bnd_pl = gpu
            .device
            .create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("sparse-bnd-pl"),
                bind_group_layouts: &[&bnd_bgl],
                push_constant_ranges: &[],
            });
        let bnd_pre_pipeline = mk_pipe(
            "sparse-bnd-pre",
            &bnd_pl,
            &bnd_shader,
            "sparse_boundary_pre_main",
        );
        let bnd_apply_pipeline = mk_pipe(
            "sparse-bnd-apply",
            &bnd_pl,
            &bnd_shader,
            "sparse_boundary_apply_main",
        );

        let migrate_bgl = gpu
            .device
            .create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("octree-migrate-bgl"),
                entries: &[
                    ub(0, std::mem::size_of::<MigrateUniformsRaw>(), false),
                    sb(1, s_ro),
                    sb(2, s_ro),
                    sb(3, s_ro),
                    sb(4, s_rw),
                    sb(5, s_rw),
                    sb(6, s_ro),
                    sb(7, s_rw),
                    sb(8, s_ro),
                    sb(9, s_rw),
                ],
            });
        let migrate_pl = gpu
            .device
            .create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("octree-migrate-pl"),
                bind_group_layouts: &[&migrate_bgl],
                push_constant_ranges: &[],
            });
        let migrate_pipeline = mk_pipe(
            "octree-migrate-bricks",
            &migrate_pl,
            &vis_shader,
            "octree_migrate_bricks_main",
        );

        let aa_u_sz = std::num::NonZeroU64::new(std::mem::size_of::<SparseAaUniformsRaw>() as u64);
        let bnd_u_sz =
            std::num::NonZeroU64::new(std::mem::size_of::<SparseBndUniformsRaw>() as u64);
        let mk_step_bg = |vel_in_b: &wgpu::Buffer, vel_out_b: &wgpu::Buffer| {
            gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("sparse-aa-bg"),
                layout: &step_bgl,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                            buffer: &aa_uniform_buf,
                            offset: 0,
                            size: aa_u_sz,
                        }),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: f_buf_a.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: f_buf_b.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: brick_neighbors_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: brick_coords_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 5,
                        resource: sdf_pool_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 6,
                        resource: macro_pool_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 7,
                        resource: vel_in_b.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 8,
                        resource: vel_out_b.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 9,
                        resource: brick_metrics_buf.as_entire_binding(),
                    },
                ],
            })
        };
        let mk_bnd_bg = |vel_in_b: &wgpu::Buffer| {
            gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("sparse-bnd-bg"),
                layout: &bnd_bgl,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                            buffer: &bnd_uniform_buf,
                            offset: 0,
                            size: bnd_u_sz,
                        }),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: f_buf_a.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: f_buf_b.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: links_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: bouzidi_vals_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 5,
                        resource: force_partials_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 6,
                        resource: brick_table_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 7,
                        resource: vel_in_b.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 8,
                        resource: sdf_pool_buf.as_entire_binding(),
                    },
                ],
            })
        };

        let step_bgs = [mk_step_bg(&vel_a, &vel_b), mk_step_bg(&vel_b, &vel_a)];
        let bnd_bgs = [mk_bnd_bg(&vel_a), mk_bnd_bg(&vel_b)];

        let total_bricks = bx * by * bz;
        let halo_bricks = data
            .bricks
            .iter()
            .filter(|b| (b.flags & BRICK_FLAG_HALO) != 0)
            .count() as u32;
        let interior_bricks = num_active.saturating_sub(halo_bricks);
        let sparse_vram_bytes = f_a_bytes
            + f_b_bytes
            + (pool_cells * (4 + 16 + 32)) as u64
            + (data.brick_table.len() * 4) as u64
            + (brick_neighbors.len() * 4) as u64
            + (brick_coords.len() * 16) as u64
            + (links_cap * std::mem::size_of::<SparseBoundaryLinkRaw>()) as u64;
        let dense_cells = (data.nx as u64) * (data.ny as u64) * (data.nz as u64);
        let dense_equiv_vram_bytes = dense_cells * (19 * 4 + 4 + 16 + 32);
        let vram_savings_ratio = dense_equiv_vram_bytes as f64 / sparse_vram_bytes.max(1) as f64;

        let stats = SparseBrickLevelStats {
            nx: data.nx,
            ny: data.ny,
            nz: data.nz,
            bx,
            by,
            bz,
            total_bricks,
            active_bricks: num_active,
            interior_bricks,
            halo_bricks,
            boundary_links: num_links,
            exact_normal_links,
            thin_baffle_links,
            sparse_vram_bytes,
            dense_equiv_vram_bytes,
            vram_savings_ratio,
        };

        Ok(Self {
            gpu,
            config,
            bx,
            by,
            bz,
            bricks: data.bricks,
            brick_table_cpu: data.brick_table,
            stats,
            step_count: 0,
            initial_mass,
            f_buf_a,
            f_buf_b,
            brick_table_buf,
            _brick_neighbors_buf: brick_neighbors_buf,
            brick_coords_buf,
            sdf_pool_buf,
            macro_pool_buf,
            vel_bufs: [vel_a, vel_b],
            brick_metrics_buf,
            _links_buf: links_buf,
            _bouzidi_vals_buf: bouzidi_vals_buf,
            force_partials_buf,
            num_links,
            num_link_wgs,
            aa_uniform_buf,
            bnd_uniform_buf,
            even_pipeline,
            odd_pipeline,
            metrics_pipeline,
            bnd_pre_pipeline,
            bnd_apply_pipeline,
            migrate_pipeline,
            migrate_bgl,
            step_bgs,
            bnd_bgs,
        })
    }

    #[must_use]
    pub fn config(&self) -> &Lbm3dConfig {
        &self.config
    }

    pub fn config_mut(&mut self) -> &mut Lbm3dConfig {
        &mut self.config
    }

    pub fn set_u_phys(&mut self, u_phys: f32) {
        self.config.u_phys = u_phys.max(0.01);
    }

    pub fn set_l_phys(&mut self, l_phys: f32) {
        self.config.l_phys = l_phys.max(1.0e-4);
    }

    pub fn set_area_mode(&mut self, mode: AreaMode) {
        self.config.area_mode = mode;
    }

    pub fn set_fluid(&mut self, fluid: crate::FluidSpec) {
        self.config.fluid = fluid;
    }

    #[must_use]
    pub fn stats(&self) -> SparseBrickLevelStats {
        self.stats
    }

    #[must_use]
    pub fn step_count(&self) -> u64 {
        self.step_count
    }

    #[must_use]
    pub fn bricks(&self) -> &[ActiveBrickSpec] {
        &self.bricks
    }

    #[must_use]
    pub fn brick_table_cpu(&self) -> &[i32] {
        &self.brick_table_cpu
    }

    #[must_use]
    pub fn pool_cells(&self) -> u32 {
        (self.bricks.len() * SPARSE_BRICK_CELLS) as u32
    }

    #[must_use]
    pub fn f_buffers(&self) -> (&wgpu::Buffer, &wgpu::Buffer) {
        (&self.f_buf_a, &self.f_buf_b)
    }

    #[must_use]
    pub fn brick_table_buffer(&self) -> &wgpu::Buffer {
        &self.brick_table_buf
    }

    #[must_use]
    pub fn brick_coords_buffer(&self) -> &wgpu::Buffer {
        &self.brick_coords_buf
    }

    #[must_use]
    pub fn sdf_pool_buffer(&self) -> &wgpu::Buffer {
        &self.sdf_pool_buf
    }

    #[must_use]
    pub fn macro_pool_buffer(&self) -> &wgpu::Buffer {
        &self.macro_pool_buf
    }

    /// Updates brick flag bits on GPU (e.g., clearing `BRICK_FLAG_NEW` after Dynamic AMR prolongation).
    pub fn clear_new_brick_flags(&mut self) {
        let mut changed = false;
        for b in &mut self.bricks {
            if (b.flags & BRICK_FLAG_NEW) != 0 {
                b.flags &= !BRICK_FLAG_NEW;
                changed = true;
            }
        }
        if changed {
            let coords: Vec<[u32; 4]> = self
                .bricks
                .iter()
                .map(|b| [b.bix, b.biy, b.biz, b.flags])
                .collect();
            self.gpu
                .queue
                .write_buffer(&self.brick_coords_buf, 0, bytemuck::cast_slice(&coords));
        }
    }

    /// Migrates surviving active `8×8×8` bricks on GPU from `old` into `self` (`old_slot >= 0`)
    /// without CPU readback of populations, leaving newly refined bricks flagged with `BRICK_FLAG_NEW`.
    pub fn migrate_surviving_bricks_from(
        &mut self,
        old: &Self,
        encoder: &mut wgpu::CommandEncoder,
    ) {
        let mut old_map: HashMap<(u32, u32, u32), i32> = HashMap::with_capacity(old.bricks.len());
        for (slot, b) in old.bricks.iter().enumerate() {
            old_map.insert((b.bix, b.biy, b.biz), slot as i32);
        }
        let mut old_slot_for_new = Vec::with_capacity(self.bricks.len());
        for b in &mut self.bricks {
            if let Some(&os) = old_map.get(&(b.bix, b.biy, b.biz)) {
                old_slot_for_new.push(os);
                b.flags &= !BRICK_FLAG_NEW;
            } else {
                old_slot_for_new.push(-1);
                b.flags |= BRICK_FLAG_NEW;
            }
        }
        let coords: Vec<[u32; 4]> = self
            .bricks
            .iter()
            .map(|b| [b.bix, b.biy, b.biz, b.flags])
            .collect();
        self.gpu
            .queue
            .write_buffer(&self.brick_coords_buf, 0, bytemuck::cast_slice(&coords));
        self.step_count = old.step_count;

        let mig_u = MigrateUniformsRaw {
            num_new_bricks: self.bricks.len() as u32,
            old_pool_cells: old.pool_cells(),
            new_pool_cells: self.pool_cells(),
            _pad0: 0,
        };
        let u_buf = self
            .gpu
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("octree-mig-u"),
                contents: bytemuck::bytes_of(&mig_u),
                usage: wgpu::BufferUsages::UNIFORM,
            });
        let map_buf = self
            .gpu
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("octree-mig-map"),
                contents: bytemuck::cast_slice(&old_slot_for_new),
                usage: wgpu::BufferUsages::STORAGE,
            });
        let vel_slot = (old.step_count & 1) as usize;
        let bg = self
            .gpu
            .device
            .create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("octree-mig-bg"),
                layout: &self.migrate_bgl,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: u_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: map_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: old.f_buf_a.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: old.f_buf_b.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: self.f_buf_a.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 5,
                        resource: self.f_buf_b.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 6,
                        resource: old.macro_pool_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 7,
                        resource: self.macro_pool_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 8,
                        resource: old.vel_bufs[vel_slot].as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 9,
                        resource: self.vel_bufs[vel_slot].as_entire_binding(),
                    },
                ],
            });
        let wg = dispatch_2d_for_wgs(self.pool_cells().div_ceil(64));
        {
            let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("octree-migrate-pass"),
                timestamp_writes: None,
            });
            cpass.set_pipeline(&self.migrate_pipeline);
            cpass.set_bind_group(0, &bg, &[]);
            cpass.dispatch_workgroups(wg.0, wg.1, 1);
        }
        encoder.copy_buffer_to_buffer(
            &self.vel_bufs[vel_slot],
            0,
            &self.vel_bufs[1 - vel_slot],
            0,
            u64::from(self.pool_cells()) * 16,
        );
    }

    fn build_flags(&self, parity: u32, write_macro: bool, collect_forces: bool) -> u32 {
        let turb_bits: u32 = match self.config.effective_turbulence() {
            TurbulenceModel::None => 0,
            TurbulenceModel::Smagorinsky => 1,
            TurbulenceModel::Wale => 2,
            TurbulenceModel::WaleWallModeled => 3,
            TurbulenceModel::Auto => 0,
        };
        let mut f = 0_u32;
        if self.config.z_periodic {
            f |= 1 << 0;
        }
        if self.config.x_periodic {
            f |= 1 << 1;
        }
        if self.config.y_periodic {
            f |= 1 << 2;
        }
        if self.config.use_bouzidi {
            f |= 1 << 3;
        }
        if self.config.use_quadratic_bouzidi {
            f |= 1 << 4;
        }
        if matches!(self.config.collision, CollisionModel::Cumulant) {
            f |= 1 << 5;
        }
        if write_macro {
            f |= 1 << 6;
        }
        if collect_forces {
            f |= 1 << 7;
        }
        if !matches!(self.config.ground_mode, GroundMode::FreeSlip) {
            f |= 1 << 8;
        }
        if self.config.top_wall_velocity.iter().any(|&v| v.abs() > 0.0) {
            f |= 1 << 9;
        }
        if self.config.is_nested_patch {
            f |= 1 << 10;
        }
        if self.config.disable_sponges {
            f |= 1 << 11;
        }
        f |= (turb_bits & 3) << 12;
        f |= 1 << 14; // vel_bufs always allocated
        f |= (parity & 1) << 15;
        f
    }

    fn write_uniform_slots(&self, steps: u32, write_macro_last: bool, collect_forces_last: bool) {
        let mut aa_ring = vec![0_u8; 64 * 256];
        let mut bnd_ring = vec![0_u8; 64 * 256];
        let bottom_ux = if matches!(self.config.ground_mode, GroundMode::MovingBelt) {
            self.config.u_lb
        } else {
            0.0
        };
        let fill_slot = |ring_a: &mut [u8],
                         ring_b: &mut [u8],
                         slot_idx: usize,
                         step_val: u64,
                         parity: u32,
                         wm: bool,
                         cf: bool| {
            let flags = self.build_flags(parity, wm, cf);
            let aa_u = SparseAaUniformsRaw {
                nx: self.config.nx,
                ny: self.config.ny,
                nz: self.config.nz,
                pool_cells: self.pool_cells(),
                bx: self.bx,
                by: self.by,
                bz: self.bz,
                num_active_bricks: self.bricks.len() as u32,
                step: step_val.min(u32::MAX as u64) as u32,
                ramp_start_step: 0,
                ramp_steps: 100,
                flags,
                u_lb: self.config.u_lb,
                u_prev_lb: self.config.u_lb,
                tau_0: self.config.tau_0(),
                smagorinsky_cs: self.config.smagorinsky_cs,
                force_x: self.config.body_force[0],
                force_y: self.config.body_force[1],
                force_z: self.config.body_force[2],
                _pad0: 0.0,
                bottom_ux,
                bottom_uy: 0.0,
                bottom_uz: 0.0,
                _pad1: 0.0,
                top_ux: self.config.top_wall_velocity[0],
                top_uy: self.config.top_wall_velocity[1],
                top_uz: self.config.top_wall_velocity[2],
                _pad2: 0.0,
            };
            let bnd_u = SparseBndUniformsRaw {
                nx: self.config.nx,
                ny: self.config.ny,
                nz: self.config.nz,
                pool_cells: self.pool_cells(),
                bx: self.bx,
                by: self.by,
                bz: self.bz,
                num_links: self.num_links,
                num_wgs: self.num_link_wgs,
                flags,
                body_filter_id: 0,
                _pad0: 0,
                tau_0: self.config.tau_0(),
                _pad1: 0.0,
                _pad2: 0.0,
                _pad3: 0.0,
            };
            let off = slot_idx * 256;
            let a_bytes = bytemuck::bytes_of(&aa_u);
            let b_bytes = bytemuck::bytes_of(&bnd_u);
            ring_a[off..off + a_bytes.len()].copy_from_slice(a_bytes);
            ring_b[off..off + b_bytes.len()].copy_from_slice(b_bytes);
        };

        let n_slots = steps.min(60);
        for i in 0..n_slots {
            let st = self.step_count + u64::from(i);
            let par = (st & 1) as u32;
            let is_last = i + 1 == steps;
            fill_slot(
                &mut aa_ring,
                &mut bnd_ring,
                i as usize,
                st,
                par,
                write_macro_last && is_last,
                collect_forces_last && is_last,
            );
        }
        // Prepare static slots 56..64 for multi-level octree batched command encoders (zero clobbering):
        //   56/57: parity 0/1, write_macro=true,  collect_forces=false
        //   58/59: parity 0/1, write_macro=false, collect_forces=true
        //   60/61: parity 0/1, write_macro=false, collect_forces=false
        //   62/63: parity 0/1, write_macro=true,  collect_forces=true
        let last_st = self.step_count + u64::from(steps.saturating_sub(1));
        fill_slot(&mut aa_ring, &mut bnd_ring, 56, last_st, 0, true, false);
        fill_slot(&mut aa_ring, &mut bnd_ring, 57, last_st, 1, true, false);
        fill_slot(&mut aa_ring, &mut bnd_ring, 58, last_st, 0, false, true);
        fill_slot(&mut aa_ring, &mut bnd_ring, 59, last_st, 1, false, true);
        fill_slot(&mut aa_ring, &mut bnd_ring, 60, last_st, 0, false, false);
        fill_slot(&mut aa_ring, &mut bnd_ring, 61, last_st, 1, false, false);
        fill_slot(
            &mut aa_ring,
            &mut bnd_ring,
            62,
            last_st,
            0,
            write_macro_last,
            collect_forces_last,
        );
        fill_slot(
            &mut aa_ring,
            &mut bnd_ring,
            63,
            last_st,
            1,
            write_macro_last,
            collect_forces_last,
        );
        self.gpu
            .queue
            .write_buffer(&self.aa_uniform_buf, 0, &aa_ring);
        self.gpu
            .queue
            .write_buffer(&self.bnd_uniform_buf, 0, &bnd_ring);
    }

    /// Writes the static dynamic-uniform slots `56..64` once before recording a recursive
    /// multi-level octree batch into a single `CommandEncoder` (avoids clobbering across substeps).
    pub fn prepare_octree_uniform_slots(&self) {
        self.write_uniform_slots(1, true, true);
    }

    /// Encodes `steps` AA-pattern sparse brick updates into `encoder` using pre-populated uniform
    /// slots `56..63` (zero `queue.write_buffer` calls; safe to call repeatedly in one encoder).
    pub fn step_in_encoder_prepared(
        &mut self,
        encoder: &mut wgpu::CommandEncoder,
        steps: u32,
        write_macro_last: bool,
        collect_forces_last: bool,
    ) {
        if steps == 0 {
            return;
        }
        let dispatch_cells = dispatch_2d_for_wgs(self.pool_cells().div_ceil(64));
        let dispatch_bnd = dispatch_2d_for_wgs(self.num_link_wgs);

        let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("sparse-aa-prepared-step-pass"),
            timestamp_writes: None,
        });
        for i in 0..steps {
            let parity = (self.step_count & 1) as u32;
            let is_last = i + 1 == steps;
            let slot_idx = if is_last && write_macro_last && collect_forces_last {
                62 + parity
            } else if is_last && write_macro_last {
                56 + parity
            } else if is_last && collect_forces_last {
                58 + parity
            } else {
                60 + parity
            };
            let dyn_off = slot_idx * 256;
            let vel_slot = parity as usize;

            if self.num_links > 0 {
                cpass.set_pipeline(&self.bnd_pre_pipeline);
                cpass.set_bind_group(0, &self.bnd_bgs[vel_slot], &[dyn_off]);
                cpass.dispatch_workgroups(dispatch_bnd.0, dispatch_bnd.1, 1);

                cpass.set_pipeline(&self.bnd_apply_pipeline);
                cpass.set_bind_group(0, &self.bnd_bgs[vel_slot], &[dyn_off]);
                cpass.dispatch_workgroups(dispatch_bnd.0, dispatch_bnd.1, 1);
            }

            if parity == 0 {
                cpass.set_pipeline(&self.even_pipeline);
            } else {
                cpass.set_pipeline(&self.odd_pipeline);
            }
            cpass.set_bind_group(0, &self.step_bgs[vel_slot], &[dyn_off]);
            cpass.dispatch_workgroups(dispatch_cells.0, dispatch_cells.1, 1);

            self.step_count += 1;
        }
    }

    /// Reads back the 6-DoF force sample and brick metrics already computed on GPU
    /// (called after `step_in_encoder_prepared(..., true, true)` + `encode_brick_metrics`).
    #[cfg(not(target_arch = "wasm32"))]
    pub fn read_last_force_sample_blocking(&self) -> Result<ForceSample, GpuError> {
        let mut encoder = self
            .gpu
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("sparse-read-force"),
            });
        self.encode_brick_metrics(&mut encoder);
        let f_bytes =
            (self.num_link_wgs as usize * std::mem::size_of::<SparseForcePartialRaw>()) as u64;
        let m_bytes = (self.bricks.len() * 16) as u64;
        let f_stage = self.gpu.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("sparse-force-stage-last"),
            size: f_bytes.max(32),
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let m_stage = self.gpu.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("sparse-metrics-stage-last"),
            size: m_bytes.max(16),
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        encoder.copy_buffer_to_buffer(&self.force_partials_buf, 0, &f_stage, 0, f_bytes);
        encoder.copy_buffer_to_buffer(&self.brick_metrics_buf, 0, &m_stage, 0, m_bytes);
        self.gpu.queue.submit(Some(encoder.finish()));

        let read_buf = |buf: &wgpu::Buffer, sz: u64| -> Result<Vec<u8>, GpuError> {
            let sl = buf.slice(0..sz);
            let (tx, rx) = std::sync::mpsc::channel();
            sl.map_async(wgpu::MapMode::Read, move |r| {
                let _ = tx.send(r);
            });
            let _ = self.gpu.device.poll(wgpu::PollType::wait_indefinitely());
            rx.recv()
                .map_err(|_| GpuError::BufferMap("readback closed".into()))?
                .map_err(|e| GpuError::BufferMap(format!("{e:?}")))?;
            let out = sl.get_mapped_range().to_vec();
            buf.unmap();
            Ok(out)
        };
        let f_raw = read_buf(&f_stage, f_bytes)?;
        let m_raw = read_buf(&m_stage, m_bytes)?;

        let partials: &[SparseForcePartialRaw] = bytemuck::cast_slice(&f_raw);
        let metrics: &[[f32; 4]] = bytemuck::cast_slice(&m_raw);
        Ok(self.partials_to_force_sample(partials, metrics))
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn partials_to_force_sample(
        &self,
        partials: &[SparseForcePartialRaw],
        metrics: &[[f32; 4]],
    ) -> ForceSample {
        let (mut fx, mut fy, mut fz, mut mx, mut my, mut mz) = (0.0_f64, 0.0, 0.0, 0.0, 0.0, 0.0);
        if self.num_links > 0 {
            for p in partials {
                fx += f64::from(p.fx);
                fy += f64::from(p.fy);
                fz += f64::from(p.fz);
                mx += f64::from(p.mx);
                my += f64::from(p.my);
                mz += f64::from(p.mz);
            }
        }
        let mut mass = 0.0_f64;
        let mut bad_cells = 0_u32;
        for m in metrics {
            mass += f64::from(m[2]);
            bad_cells += m[3].round() as u32;
        }
        let u_lb = f64::from(self.config.u_lb).max(1.0e-6);
        let q_dyn = 0.5 * u_lb * u_lb;
        let ref_area = match self.config.area_mode {
            AreaMode::Frontal => self.config.frontal_area_lb.max(1.0),
            AreaMode::Planform => self.config.planform_area_lb.max(1.0),
        };
        let denom = (q_dyn * ref_area).max(1.0e-12);
        let cd = fx / denom;
        let cl = fy / denom;
        let cs_side = fz / denom;
        let rho_phys = self.config.fluid.density_kg_m3;
        let u_phys = f64::from(self.config.u_phys);
        let l_phys = f64::from(self.config.l_phys);
        let dx_phys = l_phys / f64::from(self.config.char_length_lb.max(1.0));
        let force_scale = rho_phys * (u_phys / u_lb).powi(2) * dx_phys * dx_phys;
        let moment_scale = force_scale * dx_phys;
        let mass_drift_pct = if self.initial_mass > 0.0 {
            ((mass - self.initial_mass) / self.initial_mass * 100.0).abs()
        } else {
            0.0
        };
        ForceSample {
            step: self.step_count,
            cd,
            cl,
            cs_side,
            drag_n: fx * force_scale,
            lift_n: fy * force_scale,
            side_n: fz * force_scale,
            moment_x_nm: mx * moment_scale,
            moment_y_nm: my * moment_scale,
            moment_z_nm: mz * moment_scale,
            cm_z: mz / (denom * f64::from(self.config.char_length_lb.max(1.0))),
            x_cp_lb: (fy.abs() > 1.0e-9).then(|| 0.5 * f64::from(self.config.nx) + mz / fy),
            mass_drift_pct,
            bad_cells,
            reynolds: self.config.effective_reynolds(),
            mach: u_phys / self.config.fluid.speed_of_sound_ms.max(1.0),
            ..Default::default()
        }
    }

    /// Encodes `steps` AA-pattern sparse brick updates into `encoder`.
    pub fn step_in_encoder(
        &mut self,
        encoder: &mut wgpu::CommandEncoder,
        steps: u32,
        write_macro_last: bool,
        collect_forces_last: bool,
    ) {
        if steps == 0 {
            return;
        }
        self.write_uniform_slots(steps, write_macro_last, collect_forces_last);
        let dispatch_cells = dispatch_2d_for_wgs(self.pool_cells().div_ceil(64));
        let dispatch_bnd = dispatch_2d_for_wgs(self.num_link_wgs);

        let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("sparse-aa-step-pass"),
            timestamp_writes: None,
        });
        for i in 0..steps {
            let parity = (self.step_count & 1) as u32;
            let is_last = i + 1 == steps;
            let slot_idx = if i < 60 {
                i
            } else if is_last {
                62 + parity
            } else {
                60 + parity
            };
            let dyn_off = slot_idx * 256;
            let vel_slot = parity as usize;

            if self.num_links > 0 {
                cpass.set_pipeline(&self.bnd_pre_pipeline);
                cpass.set_bind_group(0, &self.bnd_bgs[vel_slot], &[dyn_off]);
                cpass.dispatch_workgroups(dispatch_bnd.0, dispatch_bnd.1, 1);

                cpass.set_pipeline(&self.bnd_apply_pipeline);
                cpass.set_bind_group(0, &self.bnd_bgs[vel_slot], &[dyn_off]);
                cpass.dispatch_workgroups(dispatch_bnd.0, dispatch_bnd.1, 1);
            }

            if parity == 0 {
                cpass.set_pipeline(&self.even_pipeline);
            } else {
                cpass.set_pipeline(&self.odd_pipeline);
            }
            cpass.set_bind_group(0, &self.step_bgs[vel_slot], &[dyn_off]);
            cpass.dispatch_workgroups(dispatch_cells.0, dispatch_cells.1, 1);

            self.step_count += 1;
        }
    }

    /// Evaluates GPU per-brick `[max_q, max_vort, mass_sum, bad_count]` over all active bricks.
    pub fn encode_brick_metrics(&self, encoder: &mut wgpu::CommandEncoder) {
        let dispatch_bricks = dispatch_2d_for_wgs(self.bricks.len() as u32);
        let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("sparse-brick-metrics-pass"),
            timestamp_writes: None,
        });
        cpass.set_pipeline(&self.metrics_pipeline);
        cpass.set_bind_group(0, &self.step_bgs[0], &[60 * 256]);
        cpass.dispatch_workgroups(dispatch_bricks.0, dispatch_bricks.1, 1);
    }

    /// Reads back GPU per-brick `[max_q, max_vort, mass_sum, bad_count]` (`16 B/brick`).
    #[cfg(not(target_arch = "wasm32"))]
    pub fn read_brick_metrics_blocking(&self) -> Result<Vec<[f32; 4]>, GpuError> {
        let mut encoder = self
            .gpu
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("sparse-metrics-enc"),
            });
        self.encode_brick_metrics(&mut encoder);
        let bytes = (self.bricks.len() * 16) as u64;
        let staging = self.gpu.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("sparse-metrics-staging"),
            size: bytes.max(16),
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        encoder.copy_buffer_to_buffer(&self.brick_metrics_buf, 0, &staging, 0, bytes);
        self.gpu.queue.submit(Some(encoder.finish()));

        let slice = staging.slice(0..bytes);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |r| {
            let _ = tx.send(r);
        });
        let _ = self.gpu.device.poll(wgpu::PollType::wait_indefinitely());
        rx.recv()
            .map_err(|_| GpuError::BufferMap("metrics channel closed".into()))?
            .map_err(|e| GpuError::BufferMap(format!("{e:?}")))?;
        let data = slice.get_mapped_range();
        let out: Vec<[f32; 4]> = bytemuck::cast_slice(&data).to_vec();
        drop(data);
        staging.unmap();
        Ok(out)
    }

    /// Advances `steps` steps and returns aerodynamic `ForceSample` + mass/bad-cell metrics.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn step_and_sample_force(&mut self, steps: u32) -> Result<ForceSample, GpuError> {
        let mut encoder = self
            .gpu
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("sparse-step-sample"),
            });
        self.step_in_encoder(&mut encoder, steps, true, true);
        self.encode_brick_metrics(&mut encoder);

        let f_bytes =
            (self.num_link_wgs as usize * std::mem::size_of::<SparseForcePartialRaw>()) as u64;
        let m_bytes = (self.bricks.len() * 16) as u64;
        let f_stage = self.gpu.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("sparse-force-stage"),
            size: f_bytes.max(32),
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let m_stage = self.gpu.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("sparse-metrics-stage"),
            size: m_bytes.max(16),
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        encoder.copy_buffer_to_buffer(&self.force_partials_buf, 0, &f_stage, 0, f_bytes);
        encoder.copy_buffer_to_buffer(&self.brick_metrics_buf, 0, &m_stage, 0, m_bytes);
        self.gpu.queue.submit(Some(encoder.finish()));

        let read_buf = |buf: &wgpu::Buffer, sz: u64| -> Result<Vec<u8>, GpuError> {
            let sl = buf.slice(0..sz);
            let (tx, rx) = std::sync::mpsc::channel();
            sl.map_async(wgpu::MapMode::Read, move |r| {
                let _ = tx.send(r);
            });
            let _ = self.gpu.device.poll(wgpu::PollType::wait_indefinitely());
            rx.recv()
                .map_err(|_| GpuError::BufferMap("readback closed".into()))?
                .map_err(|e| GpuError::BufferMap(format!("{e:?}")))?;
            let out = sl.get_mapped_range().to_vec();
            buf.unmap();
            Ok(out)
        };
        let f_raw = read_buf(&f_stage, f_bytes)?;
        let m_raw = read_buf(&m_stage, m_bytes)?;

        let partials: &[SparseForcePartialRaw] = bytemuck::cast_slice(&f_raw);
        let metrics: &[[f32; 4]] = bytemuck::cast_slice(&m_raw);
        Ok(self.partials_to_force_sample(partials, metrics))
    }

    /// Reads back the sparse `macro_pool` and scatters it into a dense `[nx*ny*nz]` buffer
    /// (for unit tests and dense-vs-sparse bit-parity verification).
    #[cfg(not(target_arch = "wasm32"))]
    pub fn read_macro_dense_blocking(&self) -> Result<Vec<[f32; 4]>, GpuError> {
        let bytes = (self.pool_cells() as usize * 16) as u64;
        let staging = self.gpu.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("sparse-macro-dense-stage"),
            size: bytes.max(16),
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut enc = self
            .gpu
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("sparse-macro-copy"),
            });
        enc.copy_buffer_to_buffer(&self.macro_pool_buf, 0, &staging, 0, bytes);
        self.gpu.queue.submit(Some(enc.finish()));

        let slice = staging.slice(0..bytes);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |r| {
            let _ = tx.send(r);
        });
        let _ = self.gpu.device.poll(wgpu::PollType::wait_indefinitely());
        rx.recv()
            .map_err(|_| GpuError::BufferMap("macro channel closed".into()))?
            .map_err(|e| GpuError::BufferMap(format!("{e:?}")))?;
        let data = slice.get_mapped_range();
        let pool: &[[f32; 4]] = bytemuck::cast_slice(&data);

        let (nx, ny, nz) = (self.config.nx, self.config.ny, self.config.nz);
        let mut dense = vec![[0.0_f32, 0.0, 0.0, 1.0]; (nx * ny * nz) as usize];
        for (slot, b) in self.bricks.iter().enumerate() {
            let p_base = slot * SPARSE_BRICK_CELLS;
            for lz in 0..8_u32 {
                let gz = b.biz * 8 + lz;
                for ly in 0..8_u32 {
                    let gy = b.biy * 8 + ly;
                    for lx in 0..8_u32 {
                        let gx = b.bix * 8 + lx;
                        let local = (lx + 8 * ly + 64 * lz) as usize;
                        let d_idx = (gx + nx * (gy + ny * gz)) as usize;
                        dense[d_idx] = pool[p_base + local];
                    }
                }
            }
        }
        drop(data);
        staging.unmap();
        Ok(dense)
    }
}

#[allow(clippy::too_many_arguments)]
fn build_27_neighbor_table(
    bricks: &[ActiveBrickSpec],
    brick_table: &[i32],
    bx: u32,
    by: u32,
    bz: u32,
    x_per: bool,
    y_per: bool,
    z_per: bool,
) -> Vec<i32> {
    let mut out = vec![-1_i32; bricks.len() * 27];
    let bxi = bx as i32;
    let byi = by as i32;
    let bzi = bz as i32;
    let wrap = |c: i32, dim: i32, per: bool| -> Option<u32> {
        if per {
            Some(c.rem_euclid(dim) as u32)
        } else if c >= 0 && c < dim {
            Some(c as u32)
        } else {
            None
        }
    };
    for (slot, b) in bricks.iter().enumerate() {
        let base = slot * 27;
        for dz in -1..=1_i32 {
            let nz = wrap(b.biz as i32 + dz, bzi, z_per);
            for dy in -1..=1_i32 {
                let ny = wrap(b.biy as i32 + dy, byi, y_per);
                for dx in -1..=1_i32 {
                    let nx = wrap(b.bix as i32 + dx, bxi, x_per);
                    let d_idx = ((dx + 1) + 3 * ((dy + 1) + 3 * (dz + 1))) as usize;
                    if let (Some(ux), Some(uy), Some(uz)) = (nx, ny, nz) {
                        out[base + d_idx] = brick_table[(ux + bx * (uy + by * uz)) as usize];
                    }
                }
            }
        }
    }
    out
}

fn build_sparse_boundary_links(
    config: &Lbm3dConfig,
    data: &SparseBrickVoxelData,
) -> (Vec<SparseBoundaryLinkRaw>, u32, u32) {
    let (nx, ny, nz) = (data.nx, data.ny, data.nz);
    let (bx, by) = (data.bx, data.by);
    let (nxi, nyi, nzi) = (nx as i32, ny as i32, nz as i32);

    let wrap = |c: i32, dim: i32, per: bool| -> Option<i32> {
        if per {
            Some(c.rem_euclid(dim))
        } else if c >= 0 && c < dim {
            Some(c)
        } else {
            None
        }
    };
    let lookup_pool = |gx: i32, gy: i32, gz: i32| -> Option<u32> {
        let ux = wrap(gx, nxi, config.x_periodic)? as u32;
        let uy = wrap(gy, nyi, config.y_periodic)? as u32;
        let uz = wrap(gz, nzi, config.z_periodic)? as u32;
        let s = data.brick_table[((ux >> 3) + bx * ((uy >> 3) + by * (uz >> 3))) as usize];
        if s < 0 {
            return None;
        }
        Some((s as u32) * 512 + (ux & 7) + 8 * (uy & 7) + 64 * (uz & 7))
    };
    let normal_for = |pool_idx: u32| -> Option<[f32; 3]> {
        data.exact_normals
            .binary_search_by_key(&pool_idx, |&(i, _)| i)
            .ok()
            .map(|pos| data.exact_normals[pos].1)
    };

    let mut baffle_steps: HashSet<(u32, u8)> = HashSet::with_capacity(data.thin_baffles.len() * 2);
    for b in &data.thin_baffles {
        let q = b.q as usize;
        if (1..19).contains(&q) {
            baffle_steps.insert((b.fluid_pool_idx, D3Q19_OPP[q] as u8));
            baffle_steps.insert((b.other_pool_idx, b.q));
        }
    }

    let mut links = Vec::new();
    let mut exact_normal_count = 0_u32;
    let mut thin_baffle_count = 0_u32;

    for (slot, b) in data.bricks.iter().enumerate() {
        for lz in 0..8_u32 {
            let gz = b.biz * 8 + lz;
            for ly in 0..8_u32 {
                let gy = b.biy * 8 + ly;
                for lx in 0..8_u32 {
                    let gx = b.bix * 8 + lx;
                    let p_idx = (slot as u32) * 512 + lx + 8 * ly + 64 * lz;
                    let d_here = data.sdf_pool[p_idx as usize];
                    if d_here < 0.0 {
                        continue;
                    }
                    let exact_n = normal_for(p_idx);
                    for q in 1..19 {
                        let [ex, ey, ez] = D3Q19_E[q];
                        let Some(s_pool) =
                            lookup_pool(gx as i32 - ex, gy as i32 - ey, gz as i32 - ez)
                        else {
                            continue;
                        };
                        let d_nb = data.sdf_pool[s_pool as usize];
                        if d_nb < 0.0 {
                            let qw = (d_here / (d_here - d_nb).max(1.0e-5)).clamp(0.02, 1.0);
                            let ff_pool = if baffle_steps.contains(&(p_idx, q as u8)) {
                                u32::MAX
                            } else {
                                lookup_pool(gx as i32 + ex, gy as i32 + ey, gz as i32 + ez)
                                    .filter(|&id| data.sdf_pool[id as usize] >= 0.0)
                                    .unwrap_or(u32::MAX)
                            };
                            let fff_pool = if ff_pool != u32::MAX
                                && !baffle_steps.contains(&(ff_pool, q as u8))
                            {
                                lookup_pool(
                                    gx as i32 + 2 * ex,
                                    gy as i32 + 2 * ey,
                                    gz as i32 + 2 * ez,
                                )
                                .filter(|&id| data.sdf_pool[id as usize] >= 0.0)
                                .unwrap_or(u32::MAX)
                            } else {
                                u32::MAX
                            };
                            let (nx_w, ny_w, nz_w, link_flags) = if let Some(n) = exact_n {
                                exact_normal_count += 1;
                                (n[0], n[1], n[2], 1_u32)
                            } else {
                                (0.0, 0.0, 0.0, 0_u32)
                            };
                            links.push(SparseBoundaryLinkRaw {
                                fluid_pool_idx: p_idx,
                                solid_pool_idx: s_pool,
                                ff_pool_idx: ff_pool,
                                fff_pool_idx: fff_pool,
                                q: q as u32,
                                opp_q: D3Q19_OPP[q] as u32,
                                qw,
                                body_id: 1,
                                nx_w,
                                ny_w,
                                nz_w,
                                link_flags,
                                gx,
                                gy,
                                gz,
                                _pad: 0,
                            });
                        }
                    }
                }
            }
        }
    }

    // Append double-sided sub-voxel thin baffles
    for tb in &data.thin_baffles {
        let q = tb.q as usize;
        if !(1..19).contains(&q) {
            continue;
        }
        if data.sdf_pool[tb.fluid_pool_idx as usize] < 0.0
            || data.sdf_pool[tb.other_pool_idx as usize] < 0.0
        {
            continue;
        }
        let [ex, ey, ez] = D3Q19_E[q];
        let ff_pool = if baffle_steps.contains(&(tb.fluid_pool_idx, tb.q)) {
            u32::MAX
        } else {
            lookup_pool(tb.gx as i32 + ex, tb.gy as i32 + ey, tb.gz as i32 + ez)
                .filter(|&id| data.sdf_pool[id as usize] >= 0.0)
                .unwrap_or(u32::MAX)
        };
        let fff_pool = if ff_pool != u32::MAX && !baffle_steps.contains(&(ff_pool, tb.q)) {
            lookup_pool(
                tb.gx as i32 + 2 * ex,
                tb.gy as i32 + 2 * ey,
                tb.gz as i32 + 2 * ez,
            )
            .filter(|&id| data.sdf_pool[id as usize] >= 0.0)
            .unwrap_or(u32::MAX)
        } else {
            u32::MAX
        };
        exact_normal_count += 1;
        thin_baffle_count += 1;
        links.push(SparseBoundaryLinkRaw {
            fluid_pool_idx: tb.fluid_pool_idx,
            solid_pool_idx: tb.other_pool_idx,
            ff_pool_idx: ff_pool,
            fff_pool_idx: fff_pool,
            q: q as u32,
            opp_q: D3Q19_OPP[q] as u32,
            qw: tb.qw.clamp(0.02, 0.98),
            body_id: tb.body_id.max(1) as u32,
            nx_w: tb.normal[0],
            ny_w: tb.normal[1],
            nz_w: tb.normal[2],
            link_flags: 3,
            gx: tb.gx,
            gy: tb.gy,
            gz: tb.gz,
            _pad: 0,
        });
    }

    (links, exact_normal_count, thin_baffle_count)
}

/// Scales a base-level lattice mesh (`0..nx0, 0..ny0, 0..nz0`) into octree level `level`
/// volumetric cell coordinates (`x_L = 2^L * x_0 + 0.5 * (2^L - 1)`), preserving exact
/// volumetric cell-center alignment across arbitrary octree refinement levels!
#[must_use]
pub fn scale_mesh_to_octree_level(base_mesh: &Mesh, level: u32) -> Mesh {
    if level == 0 {
        return base_mesh.clone();
    }
    let scale = (1_u32 << level) as f32;
    let shift = 0.5 * (scale - 1.0);
    let vertices = base_mesh
        .vertices
        .iter()
        .map(|&[vx, vy, vz]| [vx * scale + shift, vy * scale + shift, vz * scale + shift])
        .collect();
    let mut out = Mesh {
        name: base_mesh.name.clone(),
        vertices,
        normals: base_mesh.normals.clone(),
        indices: base_mesh.indices.clone(),
        bounds_min: [0.0; 3],
        bounds_max: [0.0; 3],
    };
    out.recompute_bounds();
    out
}

/// Builds a flat [`Bvh`] from a [`Mesh`]'s triangle soup for sparse brick SDF/baffle queries.
#[must_use]
pub fn build_bvh_from_mesh(mesh: &Mesh) -> Bvh {
    let tris: Vec<[Vec3; 3]> = mesh
        .indices
        .iter()
        .filter_map(|&[i0, i1, i2]| {
            Some([
                Vec3::from_array(*mesh.vertices.get(i0 as usize)?),
                Vec3::from_array(*mesh.vertices.get(i1 as usize)?),
                Vec3::from_array(*mesh.vertices.get(i2 as usize)?),
            ])
        })
        .collect();
    Bvh::build(&tris)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lbm3d::Lbm3dSolver;
    use galecfd_geo::{generate_sphere, voxelize_mesh, TransformConfig};

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn gpu_sparse_brick_aa_cumulant_matches_dense_and_saves_vram() {
        let gpu = GpuContext::new_headless_blocking().expect("GPU");
        // 1. Hollow circular pipe inside a thick solid block -> >65% of bricks are solid interior!
        let (nx, ny, nz) = (64_u32, 48_u32, 48_u32);
        let r_pipe = 9.0_f64;
        let cy = 23.5_f64;
        let cz = 23.5_f64;
        let mut sdf = vec![0.0_f32; (nx * ny * nz) as usize];
        for z in 0..nz {
            for y in 0..ny {
                let d = (r_pipe - (f64::from(y) - cy).hypot(f64::from(z) - cz)) as f32;
                for x in 0..nx {
                    sdf[(x + nx * (y + ny * z)) as usize] = d;
                }
            }
        }

        let nu = 0.05_f64;
        let u_max = 0.04_f64;
        let fx = (4.0 * nu * u_max / (r_pipe * r_pipe)) as f32;
        let cfg = Lbm3dConfig {
            nx,
            ny,
            nz,
            u_lb: u_max as f32,
            re_override: Some((2.0 * r_pipe * u_max / nu) as f32),
            char_length_lb: (2.0 * r_pipe) as f32,
            x_periodic: true,
            body_force: [fx, 0.0, 0.0],
            turbulence: TurbulenceModel::None,
            collision: CollisionModel::Cumulant,
            ..Default::default()
        };

        let mut dense = Lbm3dSolver::new(gpu.clone(), cfg.clone(), &sdf).expect("dense");
        let sparse_data =
            build_sparse_voxel_data_from_dense(nx, ny, nz, &sdf, None, true, false, false);
        let mut sparse =
            SparseBrickLevel::new_from_sparse_data(gpu.clone(), cfg, sparse_data).expect("sparse");

        let st = sparse.stats();
        println!(
            "SPARSE_PIPE bricks={}/{} ({:.1}% culled) vram={:.2} MiB vs dense={:.2} MiB ({:.2}x savings)",
            st.active_bricks,
            st.total_bricks,
            100.0 * (1.0 - f64::from(st.active_bricks) / f64::from(st.total_bricks)),
            st.sparse_vram_bytes as f64 / (1024.0 * 1024.0),
            st.dense_equiv_vram_bytes as f64 / (1024.0 * 1024.0),
            st.vram_savings_ratio
        );
        assert!(
            st.vram_savings_ratio >= 1.6,
            "sparse brick pipe must save significant VRAM, got {:.2}x",
            st.vram_savings_ratio
        );

        dense.step_batch(2600, true).expect("dense step");
        let _ = sparse.step_and_sample_force(2600).expect("sparse step");

        let m_dense = dense.read_macro_field().expect("dense macro");
        let m_sparse = sparse.read_macro_dense_blocking().expect("sparse macro");

        let mut max_diff = 0.0_f64;
        let mut l2_num = 0.0_f64;
        let mut l2_den = 0.0_f64;
        for z in 0..nz {
            for y in 0..ny {
                let idx = (32 + nx * (y + ny * z)) as usize;
                if sdf[idx] > 0.5 {
                    let ud = f64::from(m_dense[idx][0]);
                    let us = f64::from(m_sparse[idx][0]);
                    max_diff = max_diff.max((ud - us).abs());
                    let r2 = (f64::from(y) - cy).powi(2) + (f64::from(z) - cz).powi(2);
                    let u_ana = u_max * (1.0 - r2 / (r_pipe * r_pipe));
                    l2_num += (us - u_ana).powi(2);
                    l2_den += u_ana * u_ana;
                }
            }
        }
        let l2_err_pct = 100.0 * (l2_num / l2_den.max(1.0e-18)).sqrt();
        println!(
            "SPARSE_VS_DENSE_PIPE max_diff={:.2e} sparse_poiseuille_L2={:.3}%",
            max_diff, l2_err_pct
        );
        assert!(
            max_diff < 2.0e-4,
            "sparse AA Cumulant must match dense AA Cumulant within 2e-4, got {max_diff:.3e}"
        );
        assert!(
            l2_err_pct < 0.8,
            "sparse AA Cumulant Poiseuille L2 error must be < 0.8%, got {l2_err_pct:.3}%"
        );

        // 2. External sphere with exact BVH normals & WALE + MEM drag
        let sphere = generate_sphere(0.5, 20, 40);
        let v_sph = voxelize_mesh(
            &sphere,
            96,
            48,
            48,
            &TransformConfig {
                target_length_lb: Some(12.0),
                center_lb: Some([30.0, 23.5, 23.5]),
                ..Default::default()
            },
        );
        let cfg_s = Lbm3dConfig {
            nx: 96,
            ny: 48,
            nz: 48,
            u_lb: 0.05,
            re_override: Some(100.0),
            char_length_lb: v_sph.char_length_lb as f32,
            frontal_area_lb: v_sph.frontal_area_lb,
            planform_area_lb: v_sph.planform_area_lb,
            turbulence: TurbulenceModel::Wale,
            ..Default::default()
        };
        let mut d_sph =
            Lbm3dSolver::new_from_voxel(gpu.clone(), cfg_s.clone(), &v_sph).expect("dense sphere");
        let mut s_sph =
            SparseBrickLevel::new_from_voxel(gpu, cfg_s, &v_sph).expect("sparse sphere");
        let d_sample = d_sph
            .step_and_sample_force(1200)
            .expect("dense sphere step");
        let f_sample = s_sph
            .step_and_sample_force(1200)
            .expect("sparse sphere step");
        let metrics = s_sph.read_brick_metrics_blocking().expect("metrics");
        let peak_vort = metrics.iter().map(|m| m[1]).fold(0.0_f32, f32::max);
        let d_macro = d_sph.read_macro_field().expect("dense sphere macro");
        let s_macro = s_sph
            .read_macro_dense_blocking()
            .expect("sparse sphere macro");
        let mut sph_diff = 0.0_f32;
        for (i, &sd) in v_sph.sdf.iter().enumerate() {
            if sd >= 0.0 {
                for c in 0..4 {
                    sph_diff = sph_diff.max((d_macro[i][c] - s_macro[i][c]).abs());
                }
            }
        }
        println!(
            "SPARSE_SPHERE_RE100 sparse_Cd={:.4} dense_Cd={:.4} sparse_Cl={:.4} max_macro_diff={:.3e} bad={} exact_n={} peak_vort={:.4}",
            f_sample.cd,
            d_sample.cd,
            f_sample.cl,
            sph_diff,
            f_sample.bad_cells,
            s_sph.stats().exact_normal_links,
            peak_vort
        );
        assert_eq!(f_sample.bad_cells, 0);
        assert!(
            sph_diff < 1.0e-5,
            "sparse external WALE+HRR+Bouzidi must match dense within 1e-5, got {sph_diff:.3e}"
        );
        assert!(
            (f_sample.cd - d_sample.cd).abs() < 1.0e-4,
            "sparse sphere Cd ({:.4}) must match dense ({:.4})",
            f_sample.cd,
            d_sample.cd
        );
        assert!(
            (0.90..=1.60).contains(&f_sample.cd),
            "Cd={:.3}",
            f_sample.cd
        );
        assert!(f_sample.cl.abs() < 0.05, "Cl={:.4}", f_sample.cl);
        assert!(
            peak_vort > 1.0e-3,
            "GPU brick vorticity metric must detect wake"
        );
    }
}
