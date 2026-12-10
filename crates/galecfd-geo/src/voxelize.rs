//! Mesh normalization, AoA/Yaw/Roll rotation, BVH-accelerated parallel parity raycast,
//! and narrow-band exact signed distance field builder.

use crate::bvh::Bvh;
use crate::Mesh;
use glam::{Mat3, Vec3};

#[cfg(not(target_arch = "wasm32"))]
use rayon::prelude::*;

/// Controls how a `Mesh` is oriented, scaled, and positioned inside an `nx × ny × nz` lattice domain.
#[derive(Clone, Debug)]
pub struct TransformConfig {
    /// Angle of attack in degrees (`+AoA` pitches leading edge `-X` up toward `+Y`).
    pub pitch_aoa_deg: f32,
    /// Yaw rotation around `+Y` in degrees.
    pub yaw_deg: f32,
    /// Roll rotation around `+X` in degrees.
    pub roll_deg: f32,
    /// Target characteristic extent along X (or max XY) in lattice cells. `None` auto-fits safely.
    pub target_length_lb: Option<f32>,
    /// Obstacle center in lattice coordinates. `None` uses `(0.28*nx, 0.5*(ny-1), 0.5*(nz-1))`.
    pub center_lb: Option<[f32; 3]>,
    /// If true, stretches Z span across `[-2, nz + 1]` for spanwise-periodic 2.5D wing/cylinder setups.
    pub full_span_z: bool,
}

impl Default for TransformConfig {
    fn default() -> Self {
        Self {
            pitch_aoa_deg: 0.0,
            yaw_deg: 0.0,
            roll_deg: 0.0,
            target_length_lb: None,
            center_lb: None,
            full_span_z: false,
        }
    }
}

/// Exact double-sided sub-voxel boundary link across a fluid-to-fluid edge cut by a thin mesh
/// surface (razor-sharp trailing edge, thin duct wall, or zero-thickness sheet baffle).
#[derive(Clone, Copy, Debug)]
pub struct ThinBaffleLink {
    pub fluid_idx: u32,
    pub other_idx: u32,
    /// Incoming D3Q19 direction index (`fluid_idx - c_q == other_idx`).
    pub q: u8,
    /// Exact ray-triangle distance fraction from `fluid_idx` toward `other_idx` in `[0.02, 0.98]`.
    pub qw: f32,
    /// Outward unit triangle normal oriented toward `fluid_idx`.
    pub normal: [f32; 3],
    pub body_id: u16,
}

/// Automatically detected high-curvature / thin-edge focus bounding box in lattice coordinates
/// used by `AutoMeshPlanner` to concentrate nested refinement levels on aerodynamic features.
#[derive(Clone, Copy, Debug)]
pub struct FeatureFocusBox {
    pub bmin: [f32; 3],
    pub bmax: [f32; 3],
    pub curvature_score: f32,
    pub thin_link_count: u32,
}

/// Compact sparse surface geometry metadata computed automatically during BVH voxelization.
/// Stores zero bytes for interior/far-field cells (`< 1–2%` of grid cells).
#[derive(Clone, Debug, Default)]
pub struct SurfaceBoundaryHints {
    /// Sorted by `cell_idx`: exact BVH closest-surface outward unit normal for narrow-band
    /// fluid cells (`0 <= sdf <= 1.80`).
    pub cell_normals: Vec<(u32, [f32; 3])>,
    /// Double-sided sub-voxel Bouzidi links for fluid-fluid edges crossed by thin geometry.
    pub thin_baffles: Vec<ThinBaffleLink>,
    /// Automatically detected high-curvature / leading-edge / thin-feature cluster.
    pub feature_focus: Option<FeatureFocusBox>,
}

impl SurfaceBoundaryHints {
    /// Looks up the exact BVH outward unit normal for `cell_idx` in `O(log N_surface)`.
    #[inline]
    #[must_use]
    pub fn normal_for_cell(&self, cell_idx: u32) -> Option<[f32; 3]> {
        self.cell_normals
            .binary_search_by_key(&cell_idx, |&(idx, _)| idx)
            .ok()
            .map(|pos| self.cell_normals[pos].1)
    }
}

/// Voxelized obstacle representation + exact signed distance field (`sdf < 0` solid, `sdf > 0` fluid).
#[derive(Clone, Debug)]
pub struct VoxelGrid {
    pub nx: u32,
    pub ny: u32,
    pub nz: u32,
    /// Signed distance in lattice units (`< 0` inside solid, `> 0` in fluid), indexed `x + nx * (y + ny * z)`.
    pub sdf: Vec<f32>,
    /// Per-cell solid body ID (`0` = fluid, `1..=65535` = solid body index in `SceneTree`).
    pub body_ids: Vec<u16>,
    /// Exact BVH outward surface normals, sub-voxel thin baffles, and curvature hotspots.
    pub surface_hints: SurfaceBoundaryHints,
    pub solid_count: usize,
    pub frontal_area_lb: f64,
    pub planform_area_lb: f64,
    pub char_length_lb: f64,
    pub blockage_ratio: f64,
    pub blockage_warning: bool,
    pub warnings: Vec<String>,
    /// Mesh transformed into lattice coordinates `(0..nx, 0..ny, 0..nz)` for 3D GPU rendering.
    pub transformed_mesh: Mesh,
}

impl VoxelGrid {
    #[inline]
    #[must_use]
    pub fn is_solid(&self, x: u32, y: u32, z: u32) -> bool {
        if x >= self.nx || y >= self.ny || z >= self.nz {
            return false;
        }
        let idx = (x + self.nx * (y + self.ny * z)) as usize;
        self.sdf.get(idx).is_some_and(|&v| v < 0.0)
    }
}

#[inline]
fn sanitize_angle(deg: f32) -> f32 {
    if deg.is_finite() {
        deg.clamp(-360.0, 360.0)
    } else {
        0.0
    }
}

/// Transforms a mesh into lattice space and builds its occupancy mask and narrow-band exact SDF.
#[must_use]
pub fn voxelize_mesh(mesh: &Mesh, nx: u32, ny: u32, nz: u32, cfg: &TransformConfig) -> VoxelGrid {
    let nx = nx.max(4);
    let ny = ny.max(4);
    let nz = nz.max(4);
    let transformed_mesh = transform_mesh_to_lattice(mesh, nx, ny, nz, cfg);
    voxelize_transformed_mesh(transformed_mesh, nx, ny, nz)
}

/// Transforms a mesh from arbitrary model coordinates into lattice space `(0..nx, 0..ny, 0..nz)`.
#[must_use]
pub fn transform_mesh_to_lattice(
    mesh: &Mesh,
    nx: u32,
    ny: u32,
    nz: u32,
    cfg: &TransformConfig,
) -> Mesh {
    let nx = nx.max(4);
    let ny = ny.max(4);
    let nz = nz.max(4);

    let center_raw = if mesh.center().is_finite() {
        mesh.center()
    } else {
        Vec3::ZERO
    };
    let extent_raw = if mesh.extent().is_finite() {
        mesh.extent().max(Vec3::splat(1.0e-18))
    } else {
        Vec3::ONE
    };

    // Rotation order: Roll (X) -> Pitch/AoA (around Z, +AoA raises -X) -> Yaw (Y)
    let pitch = sanitize_angle(cfg.pitch_aoa_deg).to_radians();
    let yaw = sanitize_angle(cfg.yaw_deg).to_radians();
    let roll = sanitize_angle(cfg.roll_deg).to_radians();

    let rot =
        Mat3::from_rotation_y(yaw) * Mat3::from_rotation_z(-pitch) * Mat3::from_rotation_x(roll);

    let max_xy = extent_raw.x.max(extent_raw.y).max(1.0e-18);
    let scale = match cfg.target_length_lb {
        Some(target_len) if target_len.is_finite() && target_len > 0.0 => {
            target_len / extent_raw.x.max(1.0e-18)
        }
        _ => {
            let target_xy = 0.38 * ny as f32;
            let max_z_target = 0.72 * nz as f32;
            let s_xy = target_xy / max_xy;
            let s_z = if extent_raw.z > 1.0e-18 && !cfg.full_span_z {
                max_z_target / extent_raw.z
            } else {
                f32::INFINITY
            };
            s_xy.min(s_z)
        }
    };

    let target_center = match cfg.center_lb {
        Some(c) if c.iter().all(|v| v.is_finite()) => Vec3::from_array(c),
        _ => Vec3::new(
            nx as f32 * 0.28,
            (ny as f32 - 1.0) * 0.5,
            (nz as f32 - 1.0) * 0.5,
        ),
    };

    let z_span_scale = if cfg.full_span_z && extent_raw.z > 1.0e-18 {
        let denom = extent_raw.z * scale;
        if denom > 1.0e-12 {
            (nz as f32 + 16.0) / denom
        } else {
            1.0
        }
    } else {
        1.0
    };

    let mut vertices = Vec::with_capacity(mesh.vertices.len());
    for &v in &mesh.vertices {
        let p_in = Vec3::from_array(v);
        let p_safe = if p_in.is_finite() { p_in } else { center_raw };
        let mut p = rot * ((p_safe - center_raw) * scale);
        p.z *= z_span_scale;
        let out_p = p + target_center;
        vertices.push(if out_p.is_finite() {
            out_p.to_array()
        } else {
            target_center.to_array()
        });
    }

    let normals: Vec<[f32; 3]> = mesh
        .normals
        .iter()
        .map(|&n| {
            let rn_in = Vec3::from_array(n);
            let mut rn = if rn_in.is_finite() {
                rot * rn_in
            } else {
                Vec3::Y
            };
            if (z_span_scale - 1.0).abs() > 1.0e-6 {
                rn.z /= z_span_scale;
            }
            let norm = rn.normalize_or_zero();
            if norm.length_squared() > 0.5 {
                norm.to_array()
            } else {
                [0.0, 1.0, 0.0]
            }
        })
        .collect();

    let mut out = Mesh {
        name: mesh.name.clone(),
        vertices,
        normals,
        indices: mesh.indices.clone(),
        bounds_min: [0.0; 3],
        bounds_max: [0.0; 3],
    };
    out.recompute_bounds();
    out
}

/// Maps an already-transformed parent-grid mesh into 2:1 nested child-grid lattice coordinates
/// centered around half-voxel cell centers (`xf = 2 * (xc - ox) + 0.5`).
#[must_use]
pub fn map_mesh_to_nested_level(parent_mesh: &Mesh, origin_in_parent: [u32; 3]) -> Mesh {
    let ox = origin_in_parent[0] as f32;
    let oy = origin_in_parent[1] as f32;
    let oz = origin_in_parent[2] as f32;
    let vertices = parent_mesh
        .vertices
        .iter()
        .map(|&[vx, vy, vz]| {
            [
                2.0 * (vx - ox) + 0.5,
                2.0 * (vy - oy) + 0.5,
                2.0 * (vz - oz) + 0.5,
            ]
        })
        .collect();
    let mut out = Mesh {
        name: parent_mesh.name.clone(),
        vertices,
        normals: parent_mesh.normals.clone(),
        indices: parent_mesh.indices.clone(),
        bounds_min: [0.0; 3],
        bounds_max: [0.0; 3],
    };
    out.recompute_bounds();
    out
}

/// Voxelizes a mesh that has already been transformed into `(0..nx, 0..ny, 0..nz)` lattice coordinates.
#[must_use]
pub fn voxelize_transformed_mesh(mesh: Mesh, nx: u32, ny: u32, nz: u32) -> VoxelGrid {
    let nx = nx.max(4);
    let ny = ny.max(4);
    let nz = nz.max(4);
    let tri_verts: Vec<[Vec3; 3]> = mesh
        .indices
        .iter()
        .filter_map(|&[i0, i1, i2]| {
            let a = Vec3::from_array(*mesh.vertices.get(i0 as usize)?);
            let b = Vec3::from_array(*mesh.vertices.get(i1 as usize)?);
            let c = Vec3::from_array(*mesh.vertices.get(i2 as usize)?);
            Some([a, b, c])
        })
        .collect();

    let bvh = Bvh::build(&tri_verts);
    let n_total = (nx as usize) * (ny as usize) * (nz as usize);
    let nyz = (ny * nz) as usize;
    let nx_us = nx as usize;

    // 1. Zero-allocation parallel +X parity raycasting via flat linear BVH.
    let mut inside_mask = vec![0_u8; n_total];
    let mut row_hit_flags = vec![0_u8; nyz]; // bit 0: any hit, bit 1: odd parity hit

    let process_row = |row_idx: usize, inside_row: &mut [u8], hits: &mut Vec<f32>| -> (u8, usize) {
        let y = (row_idx as u32) % ny;
        let z = (row_idx as u32) / ny;
        // Slight irrational sub-voxel offset prevents exact mesh vertex/edge grazes
        let py = y as f32 + 1.3719e-4;
        let pz = z as f32 + 2.7183e-4;

        bvh.x_ray_intersections(py, pz, hits);
        if hits.is_empty() {
            return (0, 0);
        }
        hits.sort_by(|a, b| a.total_cmp(b));
        let mut flag = 1_u8;
        if !hits.len().is_multiple_of(2) {
            flag |= 2_u8;
        }
        let mut filled = 0usize;
        let max_x = (nx - 2) as f32;
        for pair in hits.as_chunks::<2>().0 {
            let ix0 = pair[0].ceil().max(1.0) as i32;
            let ix1 = pair[1].floor().min(max_x) as i32;
            if ix0 <= ix1 {
                for slot in &mut inside_row[(ix0 as usize)..=(ix1 as usize)] {
                    *slot = 1;
                }
                filled += (ix1 - ix0 + 1) as usize;
            }
        }
        (flag, filled)
    };

    #[cfg(not(target_arch = "wasm32"))]
    let inside_solid_count: usize = inside_mask
        .par_chunks_mut(nx_us)
        .zip(row_hit_flags.par_iter_mut())
        .enumerate()
        .map_init(Vec::new, |hits, (row_idx, (inside_row, hit_flag))| {
            let (flag, filled) = process_row(row_idx, inside_row, hits);
            *hit_flag = flag;
            filled
        })
        .sum();

    #[cfg(target_arch = "wasm32")]
    let inside_solid_count: usize = {
        let mut hits = Vec::new();
        let mut sum = 0usize;
        for (row_idx, (inside_row, hit_flag)) in inside_mask
            .chunks_mut(nx_us)
            .zip(row_hit_flags.iter_mut())
            .enumerate()
        {
            let (flag, filled) = process_row(row_idx, inside_row, &mut hits);
            *hit_flag = flag;
            sum += filled;
        }
        sum
    };

    let hit_rays = row_hit_flags.iter().filter(|&&f| (f & 1) != 0).count();
    let open_rays = row_hit_flags.iter().filter(|&&f| (f & 2) != 0).count();
    let open_shell_fallback =
        (open_rays * 10 > hit_rays.max(1) && open_rays > 0) || inside_solid_count == 0;

    // 2. Coarse 4x4x4 macro-cell BVH overlap pruning followed by exact narrow-band SDF evaluation.
    let band = 2.6_f32;
    let band_sq = band * band;
    let mx = nx.div_ceil(4) as usize;
    let my = ny.div_ceil(4) as usize;
    let mz = nz.div_ceil(4) as usize;

    let check_macro = |m_idx: usize| -> u8 {
        let cx = m_idx % mx;
        let cy = (m_idx / mx) % my;
        let cz = m_idx / (mx * my);
        let bmin = Vec3::new((cx * 4) as f32, (cy * 4) as f32, (cz * 4) as f32);
        let bmax = Vec3::new(
            ((cx * 4 + 3).min(nx as usize - 1)) as f32,
            ((cy * 4 + 3).min(ny as usize - 1)) as f32,
            ((cz * 4 + 3).min(nz as usize - 1)) as f32,
        );
        u8::from(bvh.overlaps_padded_box(bmin, bmax, band))
    };

    #[cfg(not(target_arch = "wasm32"))]
    let macro_active: Vec<u8> = (0..(mx * my * mz))
        .into_par_iter()
        .map(check_macro)
        .collect();
    #[cfg(target_arch = "wasm32")]
    let macro_active: Vec<u8> = (0..(mx * my * mz)).map(check_macro).collect();

    let mut dist2_buf = vec![9.0_f32; n_total];
    let eval_sdf_row = |row_idx: usize, dist2_row: &mut [f32]| -> Vec<(u32, [f32; 3])> {
        let y = (row_idx as u32) % ny;
        let z = (row_idx as u32) / ny;
        let cy = (y / 4) as usize;
        let cz = (z / 4) as usize;
        let m_row_base = (cy + my * cz) * mx;
        let row_cell_base = row_idx * nx_us;
        let mut row_normals = Vec::new();
        for cx in 0..mx {
            if macro_active[m_row_base + cx] == 0 {
                continue;
            }
            let x0 = cx * 4;
            let x1 = (x0 + 4).min(nx_us);
            let yf = y as f32;
            let zf = z as f32;
            for (ix, slot) in dist2_row[x0..x1].iter_mut().enumerate() {
                let x_cur = x0 + ix;
                let p = Vec3::new(x_cur as f32, yf, zf);
                if let Some(hit) = bvh.closest_surface_hit(p, band_sq) {
                    if hit.dist_sq < *slot {
                        *slot = hit.dist_sq;
                    }
                    if hit.dist_sq <= 1.85 * 1.85 {
                        let v_out = p - hit.closest_point;
                        let n_unit = if v_out.length_squared() > 1.0e-8 {
                            v_out.normalize()
                        } else if hit.tri_normal.length_squared() > 0.25 {
                            hit.tri_normal
                        } else {
                            Vec3::ZERO
                        };
                        if n_unit.length_squared() > 0.5 {
                            row_normals.push(((row_cell_base + x_cur) as u32, n_unit.to_array()));
                        }
                    }
                }
            }
        }
        row_normals
    };

    #[cfg(not(target_arch = "wasm32"))]
    let raw_normal_rows: Vec<Vec<(u32, [f32; 3])>> = dist2_buf
        .par_chunks_mut(nx_us)
        .enumerate()
        .map(|(row_idx, dist2_row)| eval_sdf_row(row_idx, dist2_row))
        .collect();
    #[cfg(target_arch = "wasm32")]
    let raw_normal_rows: Vec<Vec<(u32, [f32; 3])>> = dist2_buf
        .chunks_mut(nx_us)
        .enumerate()
        .map(|(row_idx, dist2_row)| eval_sdf_row(row_idx, dist2_row))
        .collect();

    // 3. Assemble signed distance field (`< 0` solid, `> 0` fluid) & projected areas cleanly.
    let mut sdf = vec![3.0_f32; n_total];
    let mut frontal_cols = vec![0_u8; nyz];
    let mut planform_cols = vec![0_u8; (nx * nz) as usize];
    let mut solid_count = 0usize;

    for z in 0..nz {
        for y in 0..ny {
            let row_base = (nx * (y + ny * z)) as usize;
            let f_col = (y + ny * z) as usize;
            for x in 0..nx {
                let idx = row_base + x as usize;
                let on_outer_wall = x == 0 || x + 1 == nx || y == 0 || y + 1 == ny;
                let d_raw = dist2_buf[idx].sqrt();
                let dist = if d_raw.is_finite() {
                    d_raw.clamp(1.0e-4, 3.0)
                } else {
                    3.0
                };
                let is_solid = if on_outer_wall {
                    false
                } else if inside_mask[idx] != 0 {
                    true
                } else {
                    open_shell_fallback && dist <= 0.55
                };

                if is_solid {
                    sdf[idx] = -dist;
                    solid_count += 1;
                    frontal_cols[f_col] = 1;
                    planform_cols[(x + nx * z) as usize] = 1;
                } else {
                    sdf[idx] = dist;
                }
            }
        }
    }

    let frontal_area_lb = frontal_cols.iter().filter(|&&v| v != 0).count() as f64;
    let planform_area_lb = planform_cols.iter().filter(|&&v| v != 0).count() as f64;
    let char_length_lb = (mesh.bounds_max[0] - mesh.bounds_min[0])
        .max(mesh.bounds_max[1] - mesh.bounds_min[1])
        .max(1.0) as f64;
    let blockage_ratio = frontal_area_lb / (ny as f64 * nz as f64);
    let blockage_warning = blockage_ratio > 0.08;

    let mut warnings = Vec::new();
    if blockage_ratio > 0.30 {
        warnings.push(format!(
            "Severe tunnel blockage ({:.1}% > 30%): strong wall interference expected",
            blockage_ratio * 100.0
        ));
    } else if blockage_warning {
        warnings.push(format!(
            "Elevated tunnel blockage ({:.1}% > 8%)",
            blockage_ratio * 100.0
        ));
    }
    if mesh.bounds_min[0] < 1.0
        || mesh.bounds_max[0] > (nx - 2) as f32
        || mesh.bounds_min[1] < 1.0
        || mesh.bounds_max[1] > (ny - 2) as f32
    {
        warnings.push("Mesh bounds touch or extend beyond domain walls (clamped cleanly)".into());
    }
    if open_shell_fallback {
        warnings.push(
            "Open shell or sub-voxel thin wall detected: thin-shell SDF fallback active".into(),
        );
    }

    let body_ids: Vec<u16> = sdf.iter().map(|&d| if d < 0.0 { 1 } else { 0 }).collect();

    // 4. Filter exact BVH normals to fluid narrow-band cells, detect double-sided sub-voxel
    // thin baffles (e.g. razor-sharp trailing edges & thin sheets), and locate high-curvature features.
    let mut cell_normals: Vec<(u32, [f32; 3])> = raw_normal_rows
        .into_iter()
        .flatten()
        .filter(|&(idx, _)| sdf[idx as usize] >= 0.0)
        .collect();
    cell_normals.sort_unstable_by_key(|&(idx, _)| idx);

    let thin_baffles = extract_thin_baffles(&bvh, &sdf, nx, ny, nz, 1);
    let feature_focus = detect_feature_focus(&cell_normals, &thin_baffles, &sdf, nx, ny, nz);
    let surface_hints = SurfaceBoundaryHints {
        cell_normals,
        thin_baffles,
        feature_focus,
    };

    VoxelGrid {
        nx,
        ny,
        nz,
        sdf,
        body_ids,
        surface_hints,
        solid_count,
        frontal_area_lb,
        planform_area_lb,
        char_length_lb,
        blockage_ratio,
        blockage_warning,
        warnings,
        transformed_mesh: mesh,
    }
}

/// Canonical 9 undirected D3Q19 half-edges `(q_fwd, q_bwd, [dx, dy, dz])` matching `galecfd-lbm`.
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

fn extract_thin_baffles(
    bvh: &Bvh,
    sdf: &[f32],
    nx: u32,
    ny: u32,
    nz: u32,
    body_id: u16,
) -> Vec<ThinBaffleLink> {
    if bvh.is_empty() {
        return Vec::new();
    }
    let nx_i = nx as i32;
    let ny_i = ny as i32;
    let nz_i = nz as i32;
    let nyz = (ny * nz) as usize;

    let scan_row = |row_idx: usize| -> Vec<ThinBaffleLink> {
        let y = (row_idx as u32) % ny;
        let z = (row_idx as u32) / ny;
        let yi = y as i32;
        let zi = z as i32;
        let row_base = (nx * (y + ny * z)) as usize;
        let mut out = Vec::new();

        for x in 1..nx.saturating_sub(1) {
            let idx_a = row_base + x as usize;
            let d_a = sdf[idx_a];
            if !(0.0..=1.15).contains(&d_a) {
                continue;
            }
            let xi = x as i32;
            let pa = Vec3::new(x as f32, y as f32, z as f32);
            for &(q_fwd, q_bwd, [dx, dy, dz]) in &D3Q19_HALF_EDGES {
                let bx = xi + dx;
                let by = yi + dy;
                let bz = zi + dz;
                if bx <= 0 || bx + 1 >= nx_i || by <= 0 || by + 1 >= ny_i || bz < 0 || bz >= nz_i {
                    continue;
                }
                let idx_b = (bx as u32 + nx * (by as u32 + ny * bz as u32)) as usize;
                let d_b = sdf[idx_b];
                if !(0.0..=1.15).contains(&d_b) {
                    continue;
                }
                let pb = Vec3::new(bx as f32, by as f32, bz as f32);
                if let Some((t_a, n_a)) = bvh.segment_first_hit(pa, pb) {
                    let (t_b, n_b) = bvh.segment_first_hit(pb, pa).unwrap_or((1.0 - t_a, -n_a));
                    out.push(ThinBaffleLink {
                        fluid_idx: idx_a as u32,
                        other_idx: idx_b as u32,
                        q: q_bwd,
                        qw: t_a.clamp(0.02, 0.98),
                        normal: n_a.to_array(),
                        body_id,
                    });
                    out.push(ThinBaffleLink {
                        fluid_idx: idx_b as u32,
                        other_idx: idx_a as u32,
                        q: q_fwd,
                        qw: t_b.clamp(0.02, 0.98),
                        normal: n_b.to_array(),
                        body_id,
                    });
                }
            }
        }
        out
    };

    #[cfg(not(target_arch = "wasm32"))]
    let mut baffles: Vec<ThinBaffleLink> = (0..nyz).into_par_iter().flat_map(scan_row).collect();
    #[cfg(target_arch = "wasm32")]
    let mut baffles: Vec<ThinBaffleLink> = (0..nyz).flat_map(scan_row).collect();

    baffles.sort_unstable_by_key(|b| (b.fluid_idx, b.q));
    baffles
}

/// Automatically detects high-curvature edges (leading edges, sharp corners, thin trailing edges)
/// directly from surface normal variation and thin-baffle density.
fn detect_feature_focus(
    cell_normals: &[(u32, [f32; 3])],
    thin_baffles: &[ThinBaffleLink],
    sdf: &[f32],
    nx: u32,
    ny: u32,
    nz: u32,
) -> Option<FeatureFocusBox> {
    if cell_normals.is_empty() && thin_baffles.is_empty() {
        return None;
    }
    let lookup_normal = |idx: u32| -> Option<Vec3> {
        cell_normals
            .binary_search_by_key(&idx, |&(i, _)| i)
            .ok()
            .map(|pos| Vec3::from_array(cell_normals[pos].1))
    };

    let sy = nx;
    let sz = nx * ny;
    let mut scored: Vec<(f32, [f32; 3])> = Vec::new();
    let mut max_curv = 0.0_f32;

    for &(idx, n_arr) in cell_normals {
        if sdf[idx as usize] > 1.15 {
            continue;
        }
        let x = idx % nx;
        let tmp = idx / nx;
        let y = tmp % ny;
        let z = tmp / ny;
        let n0 = Vec3::from_array(n_arr);
        let mut dev_sum = 0.0_f32;
        let mut cnt = 0u32;

        let nbs = [
            if x + 1 < nx { Some(idx + 1) } else { None },
            if x > 0 { Some(idx - 1) } else { None },
            if y + 1 < ny { Some(idx + sy) } else { None },
            if y > 0 { Some(idx - sy) } else { None },
            if z + 1 < nz { Some(idx + sz) } else { None },
            if z > 0 { Some(idx - sz) } else { None },
        ];
        for nb in nbs.into_iter().flatten() {
            if let Some(nn) = lookup_normal(nb) {
                dev_sum += (1.0 - n0.dot(nn).clamp(-1.0, 1.0)).max(0.0);
                cnt += 1;
            }
        }
        if cnt > 0 {
            let score = dev_sum / cnt as f32;
            if score > 0.14 {
                max_curv = max_curv.max(score);
                scored.push((score, [x as f32, y as f32, z as f32]));
            }
        }
    }

    for b in thin_baffles {
        let x = b.fluid_idx % nx;
        let tmp = b.fluid_idx / nx;
        let y = tmp % ny;
        let z = tmp / ny;
        max_curv = max_curv.max(0.85);
        scored.push((0.85, [x as f32, y as f32, z as f32]));
    }

    if scored.is_empty() {
        return None;
    }

    // Focus on the upper-quartile curvature cluster (leading/trailing edges & corners)
    let cutoff = (max_curv * 0.45).max(0.18);
    let mut bmin = [f32::INFINITY; 3];
    let mut bmax = [f32::NEG_INFINITY; 3];
    let mut kept = 0usize;
    let mut score_sum = 0.0_f32;

    for &(sc, p) in &scored {
        if sc >= cutoff {
            for a in 0..3 {
                bmin[a] = bmin[a].min(p[a]);
                bmax[a] = bmax[a].max(p[a]);
            }
            score_sum += sc;
            kept += 1;
        }
    }
    if kept == 0 {
        return None;
    }

    Some(FeatureFocusBox {
        bmin,
        bmax,
        curvature_score: score_sum / kept as f32,
        thin_link_count: thin_baffles.len() as u32,
    })
}

/// Input body already mapped to lattice `(0..nx, 0..ny, 0..nz)` coordinates for composite assemblies.
#[derive(Clone, Copy, Debug)]
pub struct CompositeBodyInput<'a> {
    pub body_id: u16,
    pub mesh: &'a Mesh,
    pub is_solid: bool,
}

/// Merges and voxelizes a multi-body assembly into a composite SDF (`min` CSG union of solids)
/// with per-cell `body_ids` tracking, while also retaining non-solid visual zone meshes cleanly.
#[must_use]
pub fn voxelize_composite_meshes(
    bodies: &[CompositeBodyInput<'_>],
    nx: u32,
    ny: u32,
    nz: u32,
) -> VoxelGrid {
    let nx = nx.max(4);
    let ny = ny.max(4);
    let nz = nz.max(4);
    let n_total = (nx as usize) * (ny as usize) * (nz as usize);

    let mut raw_tris = Vec::new();
    for b in bodies {
        for &[i0, i1, i2] in &b.mesh.indices {
            if let (Some(&v0), Some(&v1), Some(&v2)) = (
                b.mesh.vertices.get(i0 as usize),
                b.mesh.vertices.get(i1 as usize),
                b.mesh.vertices.get(i2 as usize),
            ) {
                raw_tris.push([v0, v1, v2]);
            }
        }
    }
    let merged_mesh = if raw_tris.is_empty() {
        crate::generate_cube(1.0)
    } else {
        Mesh::from_triangles("CompositeAssembly", &raw_tris)
            .unwrap_or_else(|_| crate::generate_cube(1.0))
    };

    let solid_bodies: Vec<&CompositeBodyInput<'_>> = bodies.iter().filter(|b| b.is_solid).collect();
    if solid_bodies.is_empty() {
        return VoxelGrid {
            nx,
            ny,
            nz,
            sdf: vec![3.0_f32; n_total],
            body_ids: vec![0_u16; n_total],
            surface_hints: SurfaceBoundaryHints::default(),
            solid_count: 0,
            frontal_area_lb: 1.0,
            planform_area_lb: 1.0,
            char_length_lb: (ny as f64) * 0.25,
            blockage_ratio: 0.0,
            blockage_warning: false,
            warnings: Vec::new(),
            transformed_mesh: merged_mesh,
        };
    }

    if solid_bodies.len() == 1 {
        let mut grid = voxelize_transformed_mesh(solid_bodies[0].mesh.clone(), nx, ny, nz);
        let bid = solid_bodies[0].body_id.max(1);
        for (slot, &d) in grid.body_ids.iter_mut().zip(grid.sdf.iter()) {
            *slot = if d < 0.0 { bid } else { 0 };
        }
        for b in &mut grid.surface_hints.thin_baffles {
            b.body_id = bid;
        }
        grid.transformed_mesh = merged_mesh;
        return grid;
    }

    let mut sdf = vec![3.0_f32; n_total];
    let mut body_ids = vec![0_u16; n_total];
    let mut warnings = Vec::new();
    let mut merged_normals: Vec<(u32, f32, [f32; 3])> = Vec::new();
    let mut merged_baffles: Vec<ThinBaffleLink> = Vec::new();

    for sb in solid_bodies {
        let single = voxelize_transformed_mesh(sb.mesh.clone(), nx, ny, nz);
        let bid = sb.body_id.max(1);
        for i in 0..n_total {
            let d = single.sdf[i];
            if d < sdf[i] {
                sdf[i] = d;
                if d < 0.0 {
                    body_ids[i] = bid;
                }
            }
        }
        for (idx, n) in single.surface_hints.cell_normals {
            merged_normals.push((idx, single.sdf[idx as usize], n));
        }
        for mut b in single.surface_hints.thin_baffles {
            b.body_id = bid;
            merged_baffles.push(b);
        }
        for w in single.warnings {
            if !warnings.contains(&w) {
                warnings.push(w);
            }
        }
    }

    merged_normals.sort_unstable_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.total_cmp(&b.1)));
    let mut cell_normals: Vec<(u32, [f32; 3])> = Vec::with_capacity(merged_normals.len());
    for (idx, _d, n) in merged_normals {
        if sdf[idx as usize] < 0.0 {
            continue;
        }
        if cell_normals.last().is_some_and(|&(prev, _)| prev == idx) {
            continue;
        }
        cell_normals.push((idx, n));
    }
    merged_baffles.retain(|b| sdf[b.fluid_idx as usize] >= 0.0 && sdf[b.other_idx as usize] >= 0.0);
    merged_baffles.sort_unstable_by_key(|b| (b.fluid_idx, b.q));
    merged_baffles.dedup_by_key(|b| (b.fluid_idx, b.q));
    let feature_focus = detect_feature_focus(&cell_normals, &merged_baffles, &sdf, nx, ny, nz);
    let surface_hints = SurfaceBoundaryHints {
        cell_normals,
        thin_baffles: merged_baffles,
        feature_focus,
    };

    let mut frontal_cols = vec![0_u8; (ny * nz) as usize];
    let mut planform_cols = vec![0_u8; (nx * nz) as usize];
    let mut solid_count = 0usize;
    for z in 0..nz {
        for y in 0..ny {
            let row = (nx * (y + ny * z)) as usize;
            let f_col = (y + ny * z) as usize;
            for x in 0..nx {
                let idx = row + x as usize;
                if sdf[idx] < 0.0 {
                    solid_count += 1;
                    frontal_cols[f_col] = 1;
                    planform_cols[(x + nx * z) as usize] = 1;
                    if body_ids[idx] == 0 {
                        body_ids[idx] = 1;
                    }
                } else {
                    body_ids[idx] = 0;
                }
            }
        }
    }

    let frontal_area_lb = (frontal_cols.iter().filter(|&&v| v != 0).count() as f64).max(1.0);
    let planform_area_lb = (planform_cols.iter().filter(|&&v| v != 0).count() as f64).max(1.0);
    let char_length_lb = (merged_mesh.bounds_max[0] - merged_mesh.bounds_min[0])
        .max(merged_mesh.bounds_max[1] - merged_mesh.bounds_min[1])
        .max(1.0) as f64;
    let blockage_ratio = frontal_area_lb / (ny as f64 * nz as f64);

    VoxelGrid {
        nx,
        ny,
        nz,
        sdf,
        body_ids,
        surface_hints,
        solid_count,
        frontal_area_lb,
        planform_area_lb,
        char_length_lb,
        blockage_ratio,
        blockage_warning: blockage_ratio > 0.08,
        warnings,
        transformed_mesh: merged_mesh,
    }
}
