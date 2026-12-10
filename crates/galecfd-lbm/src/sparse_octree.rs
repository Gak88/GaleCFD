//! Zero-Config Surface-Conforming 3D `2:1` Sparse Brick Octree AMR Solver
//! (`shaders/sparse_aa_lbm.wgsl` + `shaders/sparse_boundary.wgsl`
//!  + `shaders/sparse_octree_couple.wgsl` + `shaders/sparse_octree_vis.wgsl`).
//!
//! Preserves GaleCFD's zero-setup workflow: given a base tunnel config and a triangle [`Mesh`],
//! [`SparseOctreeSolver::new_auto`] automatically:
//! 1. Builds a 2–4 level `2:1` surface-conforming 3D octree of `8×8×8` sparse bricks hugging the
//!    actual 3D surface (`|SDF| <= shell_L`) plus an automatic wake corridor, culling 100%-solid
//!    interior bricks and capping strictly to the configured VRAM budget.
//! 2. Enforces strict 3D `2:1` grading (`|L(a) - L(b)| <= 1`) and a 26-connected 1-brick halo ring
//!    for conservative trilinear prolongation (`octree_coarse_to_fine_main`) and volumetric `2×2×2`
//!    restriction (`octree_fine_to_coarse_main`) with Dupuis-Chopard non-equilibrium stress scaling.
//! 3. Supports live **Dynamic Vorticity / Q-Criterion Wake AMR** ([`SparseOctreeSolver::adapt_dynamic_amr`])
//!    with zero-reset GPU brick migration (`octree_migrate_bricks_main`).
//! 4. Composites all octree levels into standard dense visualization buffers
//!    (`vis_macro`, `vis_sdf`, `vis_level_scalar`) for `galecfd-render` without dense-LBM VRAM blowup.

use crate::gpu::{GpuContext, GpuError};
#[cfg(not(target_arch = "wasm32"))]
use crate::lbm3d::ForceSample;
use crate::lbm3d::{dispatch_2d_for_wgs, GroundMode, Lbm3dConfig};
use crate::nested::estimate_wall_y_plus;
use crate::sparse_brick::{
    build_bvh_from_mesh, scale_mesh_to_octree_level, voxelize_sparse_bricks_from_bvh,
    ActiveBrickSpec, SparseBrickLevel, SparseBrickLevelStats, BRICK_FLAG_HALO, SPARSE_BRICK_CELLS,
    SPARSE_BRICK_SIDE,
};
use bytemuck::{Pod, Zeroable};
use galecfd_geo::{Bvh, Mesh};
use glam::Vec3;
use std::collections::HashSet;
use wgpu::util::DeviceExt;

const SHADER_OCTREE_COUPLE: &str = include_str!("../../../shaders/sparse_octree_couple.wgsl");
const SHADER_OCTREE_VIS: &str = include_str!("../../../shaders/sparse_octree_vis.wgsl");

type BrickSet = HashSet<(u32, u32, u32)>;
type ChildBrickPlan = (BrickSet, BrickSet, BrickSet);

/// Estimated GPU VRAM bytes per active `8×8×8` sparse brick (`f32` AA distributions + SDF + macro + 2×vec4<f32> vel + metadata).
const BYTES_PER_ACTIVE_BRICK: u64 = (SPARSE_BRICK_CELLS as u64) * (19 * 4 + 4 + 16 + 32) + 256;

/// Automatic configuration for [`SparseOctreeSolver::new_auto`].
#[derive(Clone, Debug)]
pub struct AutoOctreeConfig {
    /// Target Reynolds number (controls automatic level count and boundary-layer shell thickness).
    pub reynolds: f64,
    /// Maximum GPU VRAM budget for all octree levels combined (defaults to 1.5 GiB).
    pub vram_budget_bytes: u64,
    /// Optional explicit total level count (`2..=4`). `None` chooses automatically from Re & VRAM.
    pub max_levels: Option<u8>,
    /// Automatically include a refined wake corridor behind the obstacle on levels 1..=2.
    pub auto_wake_corridor: bool,
    /// Enable periodic live Dynamic Vorticity / Q-Criterion wake AMR.
    pub dynamic_amr_enabled: bool,
    /// Maximum visualization compositor cell count (`vis_nx * vis_ny * vis_nz`).
    pub max_vis_cells: usize,
}

impl Default for AutoOctreeConfig {
    fn default() -> Self {
        Self {
            reynolds: 150_000.0,
            vram_budget_bytes: 1536 * 1024 * 1024,
            max_levels: None,
            auto_wake_corridor: true,
            dynamic_amr_enabled: true,
            max_vis_cells: 4_500_000,
        }
    }
}

/// Summary telemetry of a planned or live [`SparseOctreeSolver`] hierarchy.
#[derive(Clone, Debug)]
pub struct OctreePlanSummary {
    pub num_levels: usize,
    pub max_refinement_factor: u32,
    pub force_level_idx: usize,
    pub estimated_y_plus: f64,
    pub total_active_bricks: u32,
    pub total_active_cells: u64,
    pub virtual_finest_dims: [u32; 3],
    pub total_vram_bytes: u64,
    pub dense_equiv_vram_bytes: u64,
    pub vram_savings_ratio: f64,
    pub per_level_stats: Vec<SparseBrickLevelStats>,
    pub vis_dims: [u32; 3],
}

/// Report returned by [`SparseOctreeSolver::adapt_dynamic_amr`].
#[derive(Clone, Copy, Debug, Default)]
pub struct OctreeAdaptReport {
    pub refined_bricks: u32,
    pub coarsened_bricks: u32,
    pub total_active_bricks: u32,
    pub total_vram_bytes: u64,
    pub dense_equiv_vram_bytes: u64,
    pub vram_savings_ratio: f64,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct OctreeCoupleUniformsRaw {
    nx_c: u32,
    ny_c: u32,
    nz_c: u32,
    pool_c: u32,
    bx_c: u32,
    by_c: u32,
    bz_c: u32,
    num_fine_bricks: u32,
    pool_f: u32,
    flags: u32,
    tau_c: f32,
    tau_f: f32,
    scale_c2f: f32,
    scale_f2c: f32,
    bottom_ux: f32,
    bottom_uz: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct CompositeUniformsRaw {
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
}

struct OctreeLevelCoupling {
    _uniform_buf: wgpu::Buffer,
    bind_group: wgpu::BindGroup,
}

struct OctreeVisLevelBinding {
    _uniform_buf: wgpu::Buffer,
    bind_group: wgpu::BindGroup,
}

/// Multi-level surface-conforming 3D `2:1` Sparse Brick Octree AMR solver.
#[cfg_attr(target_arch = "wasm32", allow(dead_code))]
pub struct SparseOctreeSolver {
    gpu: GpuContext,
    auto_cfg: AutoOctreeConfig,
    levels: Vec<SparseBrickLevel>,
    level_bvhs: Vec<Bvh>,
    /// Surface-conforming interior bricks per level (protected from dynamic wake coarsening).
    surface_interior: Vec<HashSet<(u32, u32, u32)>>,
    /// Current interior bricks per level (surface + dynamic wake).
    current_interior: Vec<HashSet<(u32, u32, u32)>>,
    /// Deep solid-interior bricks skipped at each level.
    solid_culled: Vec<HashSet<(u32, u32, u32)>>,
    couplings: Vec<OctreeLevelCoupling>,
    force_level_idx: usize,

    c2f_pipeline: wgpu::ComputePipeline,
    f2c_pipeline: wgpu::ComputePipeline,
    couple_bgl: wgpu::BindGroupLayout,

    vis_dims: [u32; 3],
    vis_macro_buf: wgpu::Buffer,
    vis_sdf_buf: wgpu::Buffer,
    vis_level_scalar_buf: wgpu::Buffer,
    vis_pipeline: wgpu::ComputePipeline,
    vis_bgl: wgpu::BindGroupLayout,
    vis_level_bgs: Vec<OctreeVisLevelBinding>,
    vis_vram_bytes: u64,
}

impl SparseOctreeSolver {
    /// Automatically builds an optimal multi-level surface-conforming 3D `2:1` Sparse Brick Octree
    /// around `base_mesh` (expressed in Level-0 lattice coordinates `0..nx0, 0..ny0, 0..nz0`).
    ///
    /// Pass an empty `Mesh` (`vertices.is_empty()`) with explicit custom brick sets via
    /// [`Self::new_from_brick_sets`] for freestream or benchmark tests.
    pub fn new_auto(
        gpu: GpuContext,
        mut base_config: Lbm3dConfig,
        base_mesh: &Mesh,
        auto_cfg: AutoOctreeConfig,
    ) -> Result<Self, GpuError> {
        if gpu.limits.max_storage_buffers_per_shader_stage < 9 {
            return Err(GpuError::Validation(format!(
                "SparseOctreeSolver requires >= 9 storage buffers per shader stage (adapter has {})",
                gpu.limits.max_storage_buffers_per_shader_stage
            )));
        }

        // Round base grid dims up to multiples of 8 (1 brick)
        base_config.nx = base_config.nx.div_ceil(SPARSE_BRICK_SIDE) * SPARSE_BRICK_SIDE;
        base_config.ny = base_config.ny.div_ceil(SPARSE_BRICK_SIDE) * SPARSE_BRICK_SIDE;
        base_config.nz = base_config.nz.div_ceil(SPARSE_BRICK_SIDE) * SPARSE_BRICK_SIDE;

        let target_levels = auto_cfg
            .max_levels
            .unwrap_or(if auto_cfg.reynolds >= 250_000.0 { 4 } else { 3 })
            .clamp(2, 4) as usize;

        let bx0 = base_config.nx / SPARSE_BRICK_SIDE;
        let by0 = base_config.ny / SPARSE_BRICK_SIDE;
        let bz0 = base_config.nz / SPARSE_BRICK_SIDE;

        // Precompute BVHs per candidate level (fast — milliseconds per level)
        let mut level_bvhs: Vec<Bvh> = Vec::with_capacity(target_levels);
        let mut level_meshes: Vec<Mesh> = Vec::with_capacity(target_levels);
        for lvl in 0..target_levels {
            let m = scale_mesh_to_octree_level(base_mesh, lvl as u32);
            let b = build_bvh_from_mesh(&m);
            level_meshes.push(m);
            level_bvhs.push(b);
        }

        // Reserve 20% headroom for render vis buffers & live dynamic AMR wake growth
        let max_total_bricks = ((auto_cfg.vram_budget_bytes as f64 * 0.80)
            / BYTES_PER_ACTIVE_BRICK as f64)
            .max(256.0) as usize;

        // Level 0: full domain minus deep 100%-solid interior bricks
        let (l0_interior, l0_solid) =
            plan_level0_bricks(bx0, by0, bz0, &level_bvhs[0], &level_meshes[0]);

        let mut surface_interior: Vec<HashSet<(u32, u32, u32)>> = vec![l0_interior.clone()];
        let mut planned_interior: Vec<HashSet<(u32, u32, u32)>> = vec![l0_interior];
        let mut solid_culled: Vec<HashSet<(u32, u32, u32)>> = vec![l0_solid];

        let has_geom = !base_mesh.indices.is_empty() && !base_mesh.vertices.is_empty();
        if has_geom {
            let default_shells = [0.0_f32, 12.0, 9.0, 6.0];
            for lvl in 1..target_levels {
                let bx = bx0 << lvl;
                let by = by0 << lvl;
                let bz = bz0 << lvl;

                // Try shell thickness descending until it fits cleanly inside VRAM budget
                let mut accepted: Option<ChildBrickPlan> = None;
                let base_shell = default_shells.get(lvl).copied().unwrap_or(6.0);
                for &scale_try in &[1.0_f32, 0.72, 0.50] {
                    let shell_cells = (base_shell * scale_try).max(4.0);
                    let wake_mult = if auto_cfg.auto_wake_corridor {
                        match lvl {
                            1 => 0.90 * scale_try,
                            2 => 0.30 * scale_try,
                            _ => 0.0,
                        }
                    } else {
                        0.0
                    };
                    let (surf_set, full_set, solid_set) = plan_child_surface_and_wake_bricks(
                        &base_config,
                        lvl as u32,
                        bx,
                        by,
                        bz,
                        &level_meshes[lvl],
                        &level_bvhs[lvl],
                        shell_cells,
                        wake_mult,
                    );
                    if full_set.is_empty() {
                        break;
                    }
                    // Tentatively enforce 2:1 grading & estimate total brick count across 0..=lvl
                    let mut cand_int = planned_interior.clone();
                    cand_int.push(full_set.clone());
                    let mut cand_sol = solid_culled.clone();
                    cand_sol.push(solid_set.clone());
                    enforce_2to1_grading(&base_config, bx0, by0, bz0, &mut cand_int, &cand_sol);
                    let est_bricks = estimate_total_bricks_with_halos(
                        &base_config,
                        bx0,
                        by0,
                        bz0,
                        &cand_int,
                        &cand_sol,
                    );
                    if est_bricks <= max_total_bricks || lvl == 1 && scale_try <= 0.55 {
                        accepted = Some((surf_set, full_set, solid_set));
                        break;
                    }
                }
                if let Some((surf_set, full_set, solid_set)) = accepted {
                    surface_interior.push(surf_set);
                    planned_interior.push(full_set);
                    solid_culled.push(solid_set);
                } else {
                    // Tight VRAM budget: cleanly stop at lvl - 1
                    level_bvhs.truncate(lvl);
                    break;
                }
            }
        } else {
            // Empty mesh (freestream / unit test): refine central core on level 1
            level_bvhs.truncate(2);
            let bx1 = bx0 * 2;
            let by1 = by0 * 2;
            let bz1 = bz0 * 2;
            let mut core = HashSet::new();
            let x0 = (bx1 / 4).max(2);
            let x1 = (3 * bx1 / 4).min(bx1.saturating_sub(2));
            let y0 = (by1 / 4).max(1);
            let y1 = (3 * by1 / 4).min(by1.saturating_sub(1));
            let z0 = (bz1 / 4).max(1);
            let z1 = (3 * bz1 / 4).min(bz1.saturating_sub(1));
            for bz in z0..z1 {
                for by in y0..y1 {
                    for bx in x0..x1 {
                        core.insert((bx, by, bz));
                    }
                }
            }
            surface_interior.push(core.clone());
            planned_interior.push(core);
            solid_culled.push(HashSet::new());
        }

        enforce_2to1_grading(
            &base_config,
            bx0,
            by0,
            bz0,
            &mut planned_interior,
            &solid_culled,
        );
        // Keep surface_interior synchronized with any grading additions on surface shells
        for lvl in 1..planned_interior.len() {
            for &b in &surface_interior[lvl] {
                planned_interior[lvl].insert(b);
            }
        }

        Self::build_from_planned(
            gpu,
            base_config,
            auto_cfg,
            level_bvhs,
            surface_interior,
            planned_interior,
            solid_culled,
        )
    }

    /// Builds a multi-level [`SparseOctreeSolver`] from explicit interior brick sets per level
    /// (useful for deterministic irregular-octree unit tests such as freestream invariance).
    pub fn new_from_brick_sets(
        gpu: GpuContext,
        mut base_config: Lbm3dConfig,
        base_mesh: &Mesh,
        child_interior_sets: Vec<HashSet<(u32, u32, u32)>>,
        auto_cfg: AutoOctreeConfig,
    ) -> Result<Self, GpuError> {
        if gpu.limits.max_storage_buffers_per_shader_stage < 9 {
            return Err(GpuError::Validation(format!(
                "SparseOctreeSolver requires >= 9 storage buffers per shader stage (adapter has {})",
                gpu.limits.max_storage_buffers_per_shader_stage
            )));
        }
        base_config.nx = base_config.nx.div_ceil(SPARSE_BRICK_SIDE) * SPARSE_BRICK_SIDE;
        base_config.ny = base_config.ny.div_ceil(SPARSE_BRICK_SIDE) * SPARSE_BRICK_SIDE;
        base_config.nz = base_config.nz.div_ceil(SPARSE_BRICK_SIDE) * SPARSE_BRICK_SIDE;

        let num_levels = 1 + child_interior_sets.len();
        let bx0 = base_config.nx / SPARSE_BRICK_SIDE;
        let by0 = base_config.ny / SPARSE_BRICK_SIDE;
        let bz0 = base_config.nz / SPARSE_BRICK_SIDE;

        let mut level_bvhs = Vec::with_capacity(num_levels);
        let mut level_meshes = Vec::with_capacity(num_levels);
        for lvl in 0..num_levels {
            let m = scale_mesh_to_octree_level(base_mesh, lvl as u32);
            let b = build_bvh_from_mesh(&m);
            level_meshes.push(m);
            level_bvhs.push(b);
        }

        let (l0_int, l0_sol) = plan_level0_bricks(bx0, by0, bz0, &level_bvhs[0], &level_meshes[0]);
        let mut surface_interior = vec![l0_int.clone()];
        let mut planned_interior = vec![l0_int];
        let mut solid_culled = vec![l0_sol];
        for s in child_interior_sets {
            surface_interior.push(s.clone());
            planned_interior.push(s);
            solid_culled.push(HashSet::new());
        }

        enforce_2to1_grading(
            &base_config,
            bx0,
            by0,
            bz0,
            &mut planned_interior,
            &solid_culled,
        );

        Self::build_from_planned(
            gpu,
            base_config,
            auto_cfg,
            level_bvhs,
            surface_interior,
            planned_interior,
            solid_culled,
        )
    }

    fn build_from_planned(
        gpu: GpuContext,
        base_config: Lbm3dConfig,
        auto_cfg: AutoOctreeConfig,
        level_bvhs: Vec<Bvh>,
        surface_interior: Vec<HashSet<(u32, u32, u32)>>,
        current_interior: Vec<HashSet<(u32, u32, u32)>>,
        solid_culled: Vec<HashSet<(u32, u32, u32)>>,
    ) -> Result<Self, GpuError> {
        let num_levels = current_interior.len();
        let bx0 = base_config.nx / SPARSE_BRICK_SIDE;
        let by0 = base_config.ny / SPARSE_BRICK_SIDE;
        let bz0 = base_config.nz / SPARSE_BRICK_SIDE;

        let mut levels = Vec::with_capacity(num_levels);
        for lvl in 0..num_levels {
            let cfg_l = make_level_config(&base_config, lvl as u32);
            let bx = bx0 << lvl;
            let by = by0 << lvl;
            let bz = bz0 << lvl;
            let specs = materialize_active_brick_specs(
                &cfg_l,
                lvl,
                bx,
                by,
                bz,
                &current_interior[lvl],
                &solid_culled[lvl],
            );
            let vox = voxelize_sparse_bricks_from_bvh(
                &level_bvhs[lvl],
                false,
                cfg_l.nx,
                cfg_l.ny,
                cfg_l.nz,
                specs,
            );
            let level_solver = SparseBrickLevel::new_from_sparse_data(gpu.clone(), cfg_l, vox)?;
            levels.push(level_solver);
        }

        // Finest level that wraps the full obstacle surface provides unbiased global 6-DoF MEM forces
        let force_level_idx = levels
            .iter()
            .enumerate()
            .rev()
            .find(|(_, l)| l.stats().boundary_links > 0)
            .map(|(i, _)| i)
            .unwrap_or(0);

        // Build conservative 2:1 coupling pipelines & per-pair bind groups
        let couple_shader = gpu
            .device
            .create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("sparse-octree-couple-shader"),
                source: wgpu::ShaderSource::Wgsl(SHADER_OCTREE_COUPLE.into()),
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
        let couple_bgl = gpu
            .device
            .create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("sparse-octree-couple-bgl"),
                entries: &[
                    wgpu::BindGroupLayoutEntry {
                        binding: 0,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Uniform,
                            has_dynamic_offset: true,
                            min_binding_size: std::num::NonZeroU64::new(std::mem::size_of::<
                                OctreeCoupleUniformsRaw,
                            >(
                            )
                                as u64),
                        },
                        count: None,
                    },
                    sb(1, s_rw),
                    sb(2, s_rw),
                    sb(3, s_rw),
                    sb(4, s_rw),
                    sb(5, s_ro),
                    sb(6, s_ro),
                    sb(7, s_ro),
                    sb(8, s_ro),
                    sb(9, s_rw),
                ],
            });
        let couple_pl = gpu
            .device
            .create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("sparse-octree-couple-pl"),
                bind_group_layouts: &[&couple_bgl],
                push_constant_ranges: &[],
            });
        let c2f_pipeline = gpu
            .device
            .create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("octree-c2f-pipe"),
                layout: Some(&couple_pl),
                module: &couple_shader,
                entry_point: Some("octree_coarse_to_fine_main"),
                compilation_options: Default::default(),
                cache: None,
            });
        let f2c_pipeline = gpu
            .device
            .create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("octree-f2c-pipe"),
                layout: Some(&couple_pl),
                module: &couple_shader,
                entry_point: Some("octree_fine_to_coarse_main"),
                compilation_options: Default::default(),
                cache: None,
            });

        let mut couplings = Vec::with_capacity(num_levels.saturating_sub(1));
        for i in 0..num_levels.saturating_sub(1) {
            couplings.push(build_coupling_binding(
                &gpu,
                &couple_bgl,
                &levels[i],
                &levels[i + 1],
                i,
            ));
        }

        // Build multi-level render compositor buffers (compact 1x or 2x grid for galecfd-render)
        let vis_dims = choose_vis_dims(
            base_config.nx,
            base_config.ny,
            base_config.nz,
            num_levels,
            auto_cfg.max_vis_cells,
        );
        let vis_cells = (vis_dims[0] as usize) * (vis_dims[1] as usize) * (vis_dims[2] as usize);
        let vis_macro_bytes = (vis_cells * 16) as u64;
        let vis_scalar_bytes = (vis_cells * 4) as u64;
        let vis_macro_buf = gpu.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("octree-vis-macro"),
            size: vis_macro_bytes,
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_SRC
                | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let vis_sdf_buf = gpu.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("octree-vis-sdf"),
            size: vis_scalar_bytes,
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_SRC
                | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let vis_level_scalar_buf = gpu.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("octree-vis-level-scalar"),
            size: vis_scalar_bytes,
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_SRC
                | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let vis_vram_bytes = vis_macro_bytes + 2 * vis_scalar_bytes;

        let vis_shader = gpu
            .device
            .create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("sparse-octree-vis-shader"),
                source: wgpu::ShaderSource::Wgsl(SHADER_OCTREE_VIS.into()),
            });
        let vis_bgl = gpu
            .device
            .create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("sparse-octree-vis-bgl"),
                entries: &[
                    wgpu::BindGroupLayoutEntry {
                        binding: 0,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Uniform,
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                    sb(1, s_ro),
                    sb(2, s_ro),
                    sb(3, s_ro),
                    sb(4, s_ro),
                    sb(5, s_rw),
                    sb(6, s_rw),
                    sb(7, s_rw),
                ],
            });
        let vis_pl = gpu
            .device
            .create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("sparse-octree-vis-pl"),
                bind_group_layouts: &[&vis_bgl],
                push_constant_ranges: &[],
            });
        let vis_pipeline = gpu
            .device
            .create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("octree-vis-pipe"),
                layout: Some(&vis_pl),
                module: &vis_shader,
                entry_point: Some("octree_composite_vis_main"),
                compilation_options: Default::default(),
                cache: None,
            });

        let max_level_u32 = (num_levels - 1) as u32;
        let vis_level_bgs: Vec<OctreeVisLevelBinding> = levels
            .iter()
            .enumerate()
            .map(|(lvl, solver)| {
                build_vis_level_binding(
                    &gpu,
                    &vis_bgl,
                    solver,
                    vis_dims,
                    lvl as u32,
                    max_level_u32,
                    &vis_macro_buf,
                    &vis_sdf_buf,
                    &vis_level_scalar_buf,
                )
            })
            .collect();

        let octree = Self {
            gpu,
            auto_cfg,
            levels,
            level_bvhs,
            surface_interior,
            current_interior,
            solid_culled,
            couplings,
            force_level_idx,
            c2f_pipeline,
            f2c_pipeline,
            couple_bgl,
            vis_dims,
            vis_macro_buf,
            vis_sdf_buf,
            vis_level_scalar_buf,
            vis_pipeline,
            vis_bgl,
            vis_level_bgs,
            vis_vram_bytes,
        };

        // Initial top-down halo sync + initial visualization composite
        let mut init_enc =
            octree
                .gpu
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("octree-init-sync"),
                });
        for i in 0..octree.couplings.len() {
            octree.dispatch_c2f(&mut init_enc, i, 0);
        }
        octree.encode_vis_composite(&mut init_enc);
        octree.gpu.queue.submit(Some(init_enc.finish()));
        Ok(octree)
    }

    #[must_use]
    pub fn num_levels(&self) -> usize {
        self.levels.len()
    }

    #[must_use]
    pub fn force_level_idx(&self) -> usize {
        self.force_level_idx
    }

    #[must_use]
    pub fn force_level_config(&self) -> &Lbm3dConfig {
        self.levels[self.force_level_idx].config()
    }

    #[must_use]
    pub fn dynamic_amr_enabled(&self) -> bool {
        self.auto_cfg.dynamic_amr_enabled
    }

    pub fn set_dynamic_amr_enabled(&mut self, enabled: bool) {
        self.auto_cfg.dynamic_amr_enabled = enabled;
    }

    pub fn set_u_phys(&mut self, u_phys: f32) {
        for lvl in &mut self.levels {
            lvl.set_u_phys(u_phys);
        }
    }

    pub fn set_l_phys(&mut self, l_phys: f32) {
        for lvl in &mut self.levels {
            lvl.set_l_phys(l_phys);
        }
    }

    pub fn set_area_mode(&mut self, mode: crate::lbm3d::AreaMode) {
        for lvl in &mut self.levels {
            lvl.set_area_mode(mode);
        }
    }

    pub fn set_fluid(&mut self, fluid: crate::FluidSpec) {
        for lvl in &mut self.levels {
            lvl.set_fluid(fluid.clone());
        }
    }

    /// Encodes `coarse_steps` Level-0 octree V-cycles plus multi-level visualization compositing
    /// directly into the caller's frame `CommandEncoder`, returning active fluid cell updates for MLUPS.
    pub fn step_in_encoder_gui(
        &mut self,
        encoder: &mut wgpu::CommandEncoder,
        coarse_steps: u32,
        collect_forces_last: bool,
    ) -> f64 {
        if coarse_steps == 0 {
            return 0.0;
        }
        self.prepare_all_levels_uniforms();
        for i in 0..coarse_steps {
            let is_last = i + 1 == coarse_steps;
            self.step_level_recursive(0, encoder, is_last, is_last && collect_forces_last);
        }
        self.encode_vis_composite(encoder);
        let updates_per_coarse: f64 = self
            .levels
            .iter()
            .enumerate()
            .map(|(li, lvl)| {
                let sub = f64::from(1_u32 << (li as u32));
                sub * f64::from(lvl.pool_cells())
            })
            .sum();
        updates_per_coarse * f64::from(coarse_steps)
    }

    /// Reads back the 6-DoF aerodynamic force sample from `force_level_idx` after a GPU frame
    /// that encoded `collect_forces_last = true`.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn read_last_force_sample_blocking(&self) -> Result<ForceSample, GpuError> {
        let mut sample = self.levels[self.force_level_idx].read_last_force_sample_blocking()?;
        sample.step = self.levels[0].step_count();
        Ok(sample)
    }

    #[must_use]
    pub fn level(&self, idx: usize) -> &SparseBrickLevel {
        &self.levels[idx]
    }

    #[must_use]
    pub fn coarse_step_count(&self) -> u64 {
        self.levels[0].step_count()
    }

    #[must_use]
    pub fn vis_dims(&self) -> [u32; 3] {
        self.vis_dims
    }

    #[must_use]
    pub fn vis_macro_buffer(&self) -> &wgpu::Buffer {
        &self.vis_macro_buf
    }

    #[must_use]
    pub fn vis_sdf_buffer(&self) -> &wgpu::Buffer {
        &self.vis_sdf_buf
    }

    #[must_use]
    pub fn vis_level_scalar_buffer(&self) -> &wgpu::Buffer {
        &self.vis_level_scalar_buf
    }

    #[must_use]
    pub fn total_vram_bytes(&self) -> u64 {
        let levels_vram: u64 = self
            .levels
            .iter()
            .map(|l| l.stats().sparse_vram_bytes)
            .sum();
        levels_vram + self.vis_vram_bytes
    }

    #[must_use]
    pub fn summary(&self) -> OctreePlanSummary {
        let per_level_stats: Vec<SparseBrickLevelStats> =
            self.levels.iter().map(SparseBrickLevel::stats).collect();
        let total_active_bricks: u32 = per_level_stats.iter().map(|s| s.active_bricks).sum();
        let total_active_cells = u64::from(total_active_bricks) * (SPARSE_BRICK_CELLS as u64);
        let total_vram_bytes = self.total_vram_bytes();
        let finest = per_level_stats.last().copied().unwrap_or_default();
        let dense_equiv_vram_bytes = finest.dense_equiv_vram_bytes;
        let vram_savings_ratio = dense_equiv_vram_bytes as f64 / total_vram_bytes.max(1) as f64;
        let max_refinement_factor = 1_u32 << (self.levels.len() - 1);
        let base_cfg = self.levels[0].config();
        let finest_char_lb = f64::from(base_cfg.char_length_lb) * f64::from(max_refinement_factor);
        let estimated_y_plus = estimate_wall_y_plus(base_cfg.effective_reynolds(), finest_char_lb);
        OctreePlanSummary {
            num_levels: self.levels.len(),
            max_refinement_factor,
            force_level_idx: self.force_level_idx,
            estimated_y_plus,
            total_active_bricks,
            total_active_cells,
            virtual_finest_dims: [finest.nx, finest.ny, finest.nz],
            total_vram_bytes,
            dense_equiv_vram_bytes,
            vram_savings_ratio,
            per_level_stats,
            vis_dims: self.vis_dims,
        }
    }

    /// Updates the uniform ring of all levels once before encoding a recursive multi-level batch.
    fn prepare_all_levels_uniforms(&self) {
        for lvl in &self.levels {
            lvl.prepare_octree_uniform_slots();
        }
    }

    fn dispatch_c2f(&self, encoder: &mut wgpu::CommandEncoder, pair_idx: usize, dyn_off: u32) {
        let fine_pool = self.levels[pair_idx + 1].pool_cells();
        let wg = dispatch_2d_for_wgs(fine_pool.div_ceil(64));
        let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("octree-c2f-pass"),
            timestamp_writes: None,
        });
        cpass.set_pipeline(&self.c2f_pipeline);
        cpass.set_bind_group(0, &self.couplings[pair_idx].bind_group, &[dyn_off]);
        cpass.dispatch_workgroups(wg.0, wg.1, 1);
    }

    fn dispatch_f2c(&self, encoder: &mut wgpu::CommandEncoder, pair_idx: usize, dyn_off: u32) {
        let fine_bricks = self.levels[pair_idx + 1].bricks().len() as u32;
        let wg = dispatch_2d_for_wgs(fine_bricks);
        let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("octree-f2c-pass"),
            timestamp_writes: None,
        });
        cpass.set_pipeline(&self.f2c_pipeline);
        cpass.set_bind_group(0, &self.couplings[pair_idx].bind_group, &[dyn_off]);
        cpass.dispatch_workgroups(wg.0, wg.1, 1);
    }

    /// Recursive conservative 2:1 V-cycle advancing `level` by 1 step (`2` substeps on `level + 1`).
    fn step_level_recursive(
        &mut self,
        level: usize,
        encoder: &mut wgpu::CommandEncoder,
        write_macro_all: bool,
        collect_force: bool,
    ) {
        let finest = self.levels.len() - 1;
        let collect_here = collect_force && level == self.force_level_idx;
        if level == finest {
            self.levels[level].step_in_encoder_prepared(encoder, 1, write_macro_all, collect_here);
            return;
        }

        if level + 1 == finest {
            self.levels[finest].step_in_encoder_prepared(
                encoder,
                2,
                write_macro_all,
                collect_force && finest == self.force_level_idx,
            );
        } else {
            self.step_level_recursive(level + 1, encoder, false, false);
            self.step_level_recursive(level + 1, encoder, write_macro_all, collect_force);
        }

        self.levels[level].step_in_encoder_prepared(encoder, 1, write_macro_all, collect_here);
        let new_parity = (self.levels[level].step_count() & 1) as u32;
        let dyn_off = new_parity * 256;
        self.dispatch_f2c(encoder, level, dyn_off);
        self.dispatch_c2f(encoder, level, dyn_off);
    }

    /// Encodes multi-level compositing (`L = 0 -> max_level`) into `vis_macro/vis_sdf/vis_level_scalar`.
    pub fn encode_vis_composite(&self, encoder: &mut wgpu::CommandEncoder) {
        let total = (self.vis_dims[0] * self.vis_dims[1] * self.vis_dims[2]).div_ceil(64);
        let wg = dispatch_2d_for_wgs(total);
        let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("octree-vis-composite-pass"),
            timestamp_writes: None,
        });
        cpass.set_pipeline(&self.vis_pipeline);
        for binding in &self.vis_level_bgs {
            cpass.set_bind_group(0, &binding.bind_group, &[]);
            cpass.dispatch_workgroups(wg.0, wg.1, 1);
        }
    }

    /// Advances the entire 3D octree by `coarse_steps` Level-0 steps (`2^(L-1) * coarse_steps` on
    /// finest level) and refreshes the multi-level visualization buffers for `galecfd-render`.
    pub fn step_coarse_steps(&mut self, coarse_steps: u32, refresh_vis: bool) {
        if coarse_steps == 0 {
            return;
        }
        let mut remaining = coarse_steps;
        while remaining > 0 {
            let batch = remaining.min(4);
            let is_last_batch = batch == remaining;
            self.prepare_all_levels_uniforms();
            let mut encoder =
                self.gpu
                    .device
                    .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                        label: Some("octree-step-batch"),
                    });
            for i in 0..batch {
                let is_last = is_last_batch && (i + 1 == batch);
                self.step_level_recursive(0, &mut encoder, is_last && refresh_vis, false);
            }
            if is_last_batch && refresh_vis {
                self.encode_vis_composite(&mut encoder);
            }
            self.gpu.queue.submit(Some(encoder.finish()));
            remaining -= batch;
        }
    }

    /// Advances the entire 3D octree by `coarse_steps` Level-0 steps, refreshes visualization
    /// buffers, and samples 6-DoF aerodynamic forces from `force_level_idx` + total bad cells
    /// across all octree levels.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn step_and_sample_force(&mut self, coarse_steps: u32) -> Result<ForceSample, GpuError> {
        let pre = coarse_steps.saturating_sub(1);
        if pre > 0 {
            self.step_coarse_steps(pre, false);
        }
        self.prepare_all_levels_uniforms();
        let mut encoder = self
            .gpu
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("octree-step-sample"),
            });
        self.step_level_recursive(0, &mut encoder, true, true);
        self.encode_vis_composite(&mut encoder);
        self.gpu.queue.submit(Some(encoder.finish()));

        let mut sample = self.levels[self.force_level_idx].read_last_force_sample_blocking()?;
        // Aggregate bad_cells across all octree levels so no instability anywhere goes undetected
        let mut total_bad = sample.bad_cells;
        for (i, lvl) in self.levels.iter().enumerate() {
            if i == self.force_level_idx {
                continue;
            }
            let metrics = lvl.read_brick_metrics_blocking()?;
            for m in metrics {
                total_bad += m[3].round() as u32;
            }
        }
        sample.bad_cells = total_bad;
        sample.step = self.levels[0].step_count();
        Ok(sample)
    }

    /// Runs live **Dynamic Vorticity / Q-Criterion Wake AMR** on GPU-computed per-brick indicators:
    /// - Refines wake bricks where `max_q >= q_refine` or `max_vort >= vort_refine`
    /// - Coarsens quiescent far-wake bricks (with hysteresis, never removing surface boundary-layer shells)
    /// - Enforces strict 3D `2:1` grading and `vram_budget_bytes`
    /// - Migrates all surviving bricks GPU-to-GPU without flow reset and smoothly prolongates only
    ///   newly spawned wake bricks from their parent level!
    #[cfg(not(target_arch = "wasm32"))]
    pub fn adapt_dynamic_amr(&mut self) -> Result<OctreeAdaptReport, GpuError> {
        if !self.auto_cfg.dynamic_amr_enabled || self.levels.len() < 2 {
            let s = self.summary();
            return Ok(OctreeAdaptReport {
                refined_bricks: 0,
                coarsened_bricks: 0,
                total_active_bricks: s.total_active_bricks,
                total_vram_bytes: s.total_vram_bytes,
                dense_equiv_vram_bytes: s.dense_equiv_vram_bytes,
                vram_savings_ratio: s.vram_savings_ratio,
            });
        }

        let base_cfg = self.levels[0].config().clone();
        let bx0 = base_cfg.nx / SPARSE_BRICK_SIDE;
        let by0 = base_cfg.ny / SPARSE_BRICK_SIDE;
        let bz0 = base_cfg.nz / SPARSE_BRICK_SIDE;
        let max_total_bricks = ((self.auto_cfg.vram_budget_bytes as f64 * 0.85)
            / BYTES_PER_ACTIVE_BRICK as f64)
            .max(256.0) as usize;

        let mut next_interior = self.current_interior.clone();
        // Adapt wake bricks on refined levels (Level 1, and Level 2 if 3+ levels)
        let adapt_max_lvl = (self.levels.len() - 1).min(2);
        for lvl in 1..=adapt_max_lvl {
            let parent = &self.levels[lvl - 1];
            let p_cfg = parent.config();
            let p_metrics = parent.read_brick_metrics_blocking()?;
            let p_bricks = parent.bricks();

            let s_ref = p_cfg.u_lb / (p_cfg.char_length_lb * 0.25).max(2.0);
            let vort_refine = 0.12 * s_ref;
            let q_refine = 0.010 * s_ref * s_ref;
            let vort_coarsen = 0.35 * vort_refine;
            let q_coarsen = 0.35 * q_refine;

            let bx_c = p_cfg.nx / SPARSE_BRICK_SIDE;
            let by_c = p_cfg.ny / SPARSE_BRICK_SIDE;
            let bz_c = p_cfg.nz / SPARSE_BRICK_SIDE;
            let bx_f = bx0 << lvl;
            let by_f = by0 << lvl;
            let bz_f = bz0 << lvl;

            let mut desired = self.surface_interior[lvl].clone();
            let old_set = &self.current_interior[lvl];

            for (slot, pb) in p_bricks.iter().enumerate() {
                if (pb.flags & BRICK_FLAG_HALO) != 0 {
                    continue;
                }
                // Keep 1 coarse brick away from non-periodic inlet/outlet boundaries
                if !p_cfg.x_periodic && (pb.bix == 0 || pb.bix + 1 >= bx_c) {
                    continue;
                }
                if !p_cfg.y_periodic && by_c > 2 && (pb.biy == 0 || pb.biy + 1 >= by_c) {
                    continue;
                }
                if !p_cfg.z_periodic && bz_c > 2 && (pb.biz == 0 || pb.biz + 1 >= bz_c) {
                    continue;
                }
                let m = p_metrics[slot];
                let (max_q, max_vort) = (m[0], m[1]);
                let refine_now = max_q >= q_refine || max_vort >= vort_refine;
                let keep_existing = max_q >= q_coarsen || max_vort >= vort_coarsen;

                for dz in 0..2_u32 {
                    for dy in 0..2_u32 {
                        for dx in 0..2_u32 {
                            let child = (pb.bix * 2 + dx, pb.biy * 2 + dy, pb.biz * 2 + dz);
                            if child.0 >= bx_f || child.1 >= by_f || child.2 >= bz_f {
                                continue;
                            }
                            if self.solid_culled[lvl].contains(&child) {
                                continue;
                            }
                            if refine_now || (keep_existing && old_set.contains(&child)) {
                                desired.insert(child);
                            }
                        }
                    }
                }
            }
            next_interior[lvl] = desired;
        }

        enforce_2to1_grading(
            &base_cfg,
            bx0,
            by0,
            bz0,
            &mut next_interior,
            &self.solid_culled,
        );

        // Enforce strict VRAM budget: if proposed dynamic expansion exceeds budget, keep current set
        let est_bricks = estimate_total_bricks_with_halos(
            &base_cfg,
            bx0,
            by0,
            bz0,
            &next_interior,
            &self.solid_culled,
        );
        if est_bricks > max_total_bricks {
            let s = self.summary();
            return Ok(OctreeAdaptReport {
                refined_bricks: 0,
                coarsened_bricks: 0,
                total_active_bricks: s.total_active_bricks,
                total_vram_bytes: s.total_vram_bytes,
                dense_equiv_vram_bytes: s.dense_equiv_vram_bytes,
                vram_savings_ratio: s.vram_savings_ratio,
            });
        }

        let mut total_refined = 0_u32;
        let mut total_coarsened = 0_u32;
        let max_level_u32 = (self.levels.len() - 1) as u32;

        // Rebuild only levels whose interior brick set changed, migrating surviving bricks on GPU!
        for lvl in 1..self.levels.len() {
            if next_interior[lvl] == self.current_interior[lvl] {
                continue;
            }
            let added = next_interior[lvl]
                .difference(&self.current_interior[lvl])
                .count() as u32;
            let removed = self.current_interior[lvl]
                .difference(&next_interior[lvl])
                .count() as u32;
            total_refined += added;
            total_coarsened += removed;

            let cfg_l = self.levels[lvl].config().clone();
            let bx = bx0 << lvl;
            let by = by0 << lvl;
            let bz = bz0 << lvl;
            let specs = materialize_active_brick_specs(
                &cfg_l,
                lvl,
                bx,
                by,
                bz,
                &next_interior[lvl],
                &self.solid_culled[lvl],
            );
            let vox = voxelize_sparse_bricks_from_bvh(
                &self.level_bvhs[lvl],
                false,
                cfg_l.nx,
                cfg_l.ny,
                cfg_l.nz,
                specs,
            );
            let mut new_level =
                SparseBrickLevel::new_from_sparse_data(self.gpu.clone(), cfg_l, vox)?;

            // GPU-to-GPU zero-reset migration of surviving bricks + prolongation ONLY onto newly spawned bricks
            let mut encoder =
                self.gpu
                    .device
                    .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                        label: Some("octree-dynamic-amr-migrate"),
                    });
            new_level.migrate_surviving_bricks_from(&self.levels[lvl], &mut encoder);

            let new_coupling = build_coupling_binding(
                &self.gpu,
                &self.couple_bgl,
                &self.levels[lvl - 1],
                &new_level,
                lvl - 1,
            );
            let parent_par = (self.levels[lvl - 1].step_count() & 1) as u32;
            // Slot 2 + parent_par sets `prolongate_new_only` (bit 5) so only newly spawned bricks are filled!
            let dyn_off_new = (2 + parent_par) * 256;
            let wg = dispatch_2d_for_wgs(new_level.pool_cells().div_ceil(64));
            {
                let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("octree-amr-spawn-prolong"),
                    timestamp_writes: None,
                });
                cpass.set_pipeline(&self.c2f_pipeline);
                cpass.set_bind_group(0, &new_coupling.bind_group, &[dyn_off_new]);
                cpass.dispatch_workgroups(wg.0, wg.1, 1);
            }
            // Also refresh exterior halo bricks of the rebuilt level from parent
            let dyn_off_halo = parent_par * 256;
            {
                let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("octree-amr-halo-prolong"),
                    timestamp_writes: None,
                });
                cpass.set_pipeline(&self.c2f_pipeline);
                cpass.set_bind_group(0, &new_coupling.bind_group, &[dyn_off_halo]);
                cpass.dispatch_workgroups(wg.0, wg.1, 1);
            }
            self.gpu.queue.submit(Some(encoder.finish()));

            new_level.clear_new_brick_flags();
            self.levels[lvl] = new_level;
            self.couplings[lvl - 1] = new_coupling;
            if lvl + 1 < self.levels.len() {
                self.couplings[lvl] = build_coupling_binding(
                    &self.gpu,
                    &self.couple_bgl,
                    &self.levels[lvl],
                    &self.levels[lvl + 1],
                    lvl,
                );
            }
            self.vis_level_bgs[lvl] = build_vis_level_binding(
                &self.gpu,
                &self.vis_bgl,
                &self.levels[lvl],
                self.vis_dims,
                lvl as u32,
                max_level_u32,
                &self.vis_macro_buf,
                &self.vis_sdf_buf,
                &self.vis_level_scalar_buf,
            );
            self.current_interior[lvl] = next_interior[lvl].clone();
        }

        if total_refined > 0 || total_coarsened > 0 {
            let mut vis_enc =
                self.gpu
                    .device
                    .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                        label: Some("octree-amr-vis-refresh"),
                    });
            self.encode_vis_composite(&mut vis_enc);
            self.gpu.queue.submit(Some(vis_enc.finish()));
        }

        let s = self.summary();
        Ok(OctreeAdaptReport {
            refined_bricks: total_refined,
            coarsened_bricks: total_coarsened,
            total_active_bricks: s.total_active_bricks,
            total_vram_bytes: s.total_vram_bytes,
            dense_equiv_vram_bytes: s.dense_equiv_vram_bytes,
            vram_savings_ratio: s.vram_savings_ratio,
        })
    }
}

/// Constructs an [`Lbm3dConfig`] for octree level `level` (`2^level` finer spacing & timestep,
/// keeping `u_lb` and physical `Re` invariant across all octree levels).
fn make_level_config(base: &Lbm3dConfig, level: u32) -> Lbm3dConfig {
    let scale = 1_u32 << level;
    let scale_f = scale as f32;
    let scale_area = f64::from(scale) * f64::from(scale);
    let mut cfg = base.clone();
    cfg.nx = base.nx * scale;
    cfg.ny = base.ny * scale;
    cfg.nz = base.nz * scale;
    cfg.char_length_lb = base.char_length_lb * scale_f;
    cfg.frontal_area_lb = base.frontal_area_lb * scale_area;
    cfg.planform_area_lb = base.planform_area_lb * scale_area;
    cfg.re_override = Some(base.effective_reynolds() as f32);
    if level > 0 {
        cfg.is_nested_patch = true;
        cfg.disable_sponges = true;
    }
    cfg
}

fn bvh_point_is_inside(bvh: &Bvh, p: Vec3, hits: &mut Vec<f32>) -> bool {
    if bvh.is_empty() {
        return false;
    }
    bvh.x_ray_intersections(p.y + 1.3719e-4, p.z + 2.7183e-4, hits);
    hits.sort_by(|a, b| a.total_cmp(b));
    if hits.len() < 2 {
        return false;
    }
    for pair in hits.as_chunks::<2>().0 {
        if p.x >= pair[0] && p.x <= pair[1] {
            return true;
        }
    }
    false
}

/// Level 0 brick planner: keeps all fluid + wall-envelope bricks and culls deep solid-interior bricks.
fn plan_level0_bricks(bx: u32, by: u32, bz: u32, bvh: &Bvh, mesh: &Mesh) -> (BrickSet, BrickSet) {
    let mut interior = HashSet::with_capacity((bx * by * bz) as usize);
    let mut solid_culled = HashSet::new();
    let has_geom = !mesh.indices.is_empty() && !mesh.vertices.is_empty();
    let bmin = Vec3::from_array(mesh.bounds_min);
    let bmax = Vec3::from_array(mesh.bounds_max);
    let mut hits = Vec::new();
    for biz in 0..bz {
        for biy in 0..by {
            for bix in 0..bx {
                if has_geom {
                    let b_lo = Vec3::new(bix as f32 * 8.0, biy as f32 * 8.0, biz as f32 * 8.0);
                    let b_hi = b_lo + Vec3::splat(7.0);
                    let center = b_lo + Vec3::splat(3.5);
                    if center.x > bmin.x + 8.0
                        && center.x < bmax.x - 8.0
                        && center.y > bmin.y + 8.0
                        && center.y < bmax.y - 8.0
                        && center.z > bmin.z + 8.0
                        && center.z < bmax.z - 8.0
                        && !bvh.overlaps_padded_box(b_lo, b_hi, 2.0)
                        && bvh_point_is_inside(bvh, center, &mut hits)
                    {
                        solid_culled.insert((bix, biy, biz));
                        continue;
                    }
                }
                interior.insert((bix, biy, biz));
            }
        }
    }
    (interior, solid_culled)
}

/// Plans surface-conforming boundary-layer bricks (`|SDF| <= shell_cells`) plus an optional
/// automatic downstream wake corridor at octree level `level >= 1`, skipping deep solid interiors.
#[allow(clippy::too_many_arguments)]
fn plan_child_surface_and_wake_bricks(
    base_cfg: &Lbm3dConfig,
    level: u32,
    bx: u32,
    by: u32,
    bz: u32,
    mesh_l: &Mesh,
    bvh_l: &Bvh,
    shell_cells: f32,
    wake_length_mult: f32,
) -> ChildBrickPlan {
    let mut surface_set = HashSet::new();
    let mut full_set = HashSet::new();
    let mut solid_set = HashSet::new();

    let bmin = Vec3::from_array(mesh_l.bounds_min);
    let bmax = Vec3::from_array(mesh_l.bounds_max);
    let body_len_x = (bmax.x - bmin.x).max(8.0);
    let wake_ext_x = body_len_x * wake_length_mult;

    // Domain safety margins: keep child bricks strictly inside Level-0 open-X inlet/outlet & walls
    let margin_x = if base_cfg.x_periodic {
        0
    } else {
        1_u32 << level
    };
    let min_bx = margin_x.min(bx.saturating_sub(1));
    let max_bx = bx.saturating_sub(margin_x.max(if base_cfg.x_periodic { 0 } else { 2 }));
    let min_by = if base_cfg.y_periodic || !matches!(base_cfg.ground_mode, GroundMode::FreeSlip) {
        0
    } else {
        1
    };
    let max_by = if base_cfg.y_periodic {
        by
    } else {
        by.saturating_sub(1)
    };
    let min_bz = if base_cfg.z_periodic { 0 } else { 1 };
    let max_bz = if base_cfg.z_periodic {
        bz
    } else {
        bz.saturating_sub(1)
    };

    let pad_surface = shell_cells + 7.2; // brick center-to-corner half-diagonal = sqrt(3)*3.5 ≈ 6.06
    let scan_x0 = ((bmin.x - pad_surface).max(0.0) as u32 / 8).clamp(min_bx, max_bx);
    let scan_x1 = (((bmax.x + pad_surface.max(wake_ext_x + 8.0)).max(0.0) as u32).div_ceil(8))
        .clamp(scan_x0, max_bx);
    let wake_pad_yz = (shell_cells * 0.75 + 6.0).max(8.0);
    let scan_y0 = ((bmin.y - pad_surface).max(0.0) as u32 / 8).clamp(min_by, max_by);
    let scan_y1 = (((bmax.y + pad_surface).max(0.0) as u32).div_ceil(8)).clamp(scan_y0, max_by);
    let scan_z0 = ((bmin.z - pad_surface).max(0.0) as u32 / 8).clamp(min_bz, max_bz);
    let scan_z1 = (((bmax.z + pad_surface).max(0.0) as u32).div_ceil(8)).clamp(scan_z0, max_bz);

    let mut hits = Vec::new();
    for biz in scan_z0..scan_z1 {
        for biy in scan_y0..scan_y1 {
            for bix in scan_x0..scan_x1 {
                let b_lo = Vec3::new(bix as f32 * 8.0, biy as f32 * 8.0, biz as f32 * 8.0);
                let b_hi = b_lo + Vec3::splat(7.0);
                let center = b_lo + Vec3::splat(3.5);
                let near_wall = bvh_l.overlaps_padded_box(b_lo, b_hi, 2.0);
                let deep_solid = !near_wall
                    && center.x > bmin.x + 6.0
                    && center.x < bmax.x - 6.0
                    && center.y > bmin.y + 6.0
                    && center.y < bmax.y - 6.0
                    && center.z > bmin.z + 6.0
                    && center.z < bmax.z - 6.0
                    && bvh_point_is_inside(bvh_l, center, &mut hits);
                if deep_solid {
                    solid_set.insert((bix, biy, biz));
                    continue;
                }
                let in_surface_shell =
                    near_wall || bvh_l.overlaps_padded_box(b_lo, b_hi, shell_cells);
                if in_surface_shell {
                    surface_set.insert((bix, biy, biz));
                    full_set.insert((bix, biy, biz));
                } else if wake_ext_x > 1.0
                    && center.x >= bmin.x
                    && center.x <= bmax.x + wake_ext_x
                    && center.y >= bmin.y - wake_pad_yz
                    && center.y <= bmax.y + wake_pad_yz
                    && center.z >= bmin.z - wake_pad_yz
                    && center.z <= bmax.z + wake_pad_yz
                {
                    full_set.insert((bix, biy, biz));
                }
            }
        }
    }

    (surface_set, full_set, solid_set)
}

/// Enforces strict 3D `2:1` grading top-down (`L = max_level ..= 1`): every active brick AND its
/// 1-brick halo ring at level `L` has its parent brick and all 6 face-neighbor parent bricks
/// present as interior bricks at level `L - 1`.
fn enforce_2to1_grading(
    base_cfg: &Lbm3dConfig,
    bx0: u32,
    by0: u32,
    bz0: u32,
    interior: &mut [HashSet<(u32, u32, u32)>],
    solid_culled: &[HashSet<(u32, u32, u32)>],
) {
    if interior.len() < 2 {
        return;
    }
    for lvl in (1..interior.len()).rev() {
        let bx_p = bx0 << (lvl - 1);
        let by_p = by0 << (lvl - 1);
        let bz_p = bz0 << (lvl - 1);
        let bx_f = bx0 << lvl;
        let by_f = by0 << lvl;
        let bz_f = bz0 << lvl;

        // Collect every interior + 26-neighbor halo brick at `lvl`, and ensure its parent + 6 face-neighbors exist at `lvl - 1`
        let child_bricks: Vec<(u32, u32, u32)> = interior[lvl].iter().copied().collect();
        let mut needed_parents: Vec<(u32, u32, u32)> = Vec::new();
        for (bix, biy, biz) in child_bricks {
            for dz in -1..=1_i32 {
                let Some(nz) = shift_brick(biz, dz, bz_f, base_cfg.z_periodic) else {
                    continue;
                };
                for dy in -1..=1_i32 {
                    let Some(ny) = shift_brick(biy, dy, by_f, base_cfg.y_periodic) else {
                        continue;
                    };
                    for dx in -1..=1_i32 {
                        let Some(nx) = shift_brick(bix, dx, bx_f, base_cfg.x_periodic) else {
                            continue;
                        };
                        let (px, py, pz) = (nx >> 1, ny >> 1, nz >> 1);
                        needed_parents.push((px, py, pz));
                        for (pdx, pdy, pdz) in [
                            (-1, 0, 0),
                            (1, 0, 0),
                            (0, -1, 0),
                            (0, 1, 0),
                            (0, 0, -1),
                            (0, 0, 1),
                        ] {
                            if let (Some(qx), Some(qy), Some(qz)) = (
                                shift_brick(px, pdx, bx_p, base_cfg.x_periodic),
                                shift_brick(py, pdy, by_p, base_cfg.y_periodic),
                                shift_brick(pz, pdz, bz_p, base_cfg.z_periodic),
                            ) {
                                needed_parents.push((qx, qy, qz));
                            }
                        }
                    }
                }
            }
        }
        let parent_solid = &solid_culled[lvl - 1];
        for p in needed_parents {
            if !parent_solid.contains(&p) {
                interior[lvl - 1].insert(p);
            }
        }
    }
}

fn shift_brick(coord: u32, delta: i32, dim: u32, periodic: bool) -> Option<u32> {
    let v = coord as i32 + delta;
    if v >= 0 && v < dim as i32 {
        Some(v as u32)
    } else if periodic && dim > 0 {
        Some(v.rem_euclid(dim as i32) as u32)
    } else {
        None
    }
}

/// Converts an interior brick set into the sorted [`ActiveBrickSpec`] list including the automatic
/// 26-connected 1-brick exterior halo ring (`BRICK_FLAG_HALO`) for refined levels `lvl >= 1`.
fn materialize_active_brick_specs(
    cfg: &Lbm3dConfig,
    lvl: usize,
    bx: u32,
    by: u32,
    bz: u32,
    interior: &HashSet<(u32, u32, u32)>,
    solid_culled: &HashSet<(u32, u32, u32)>,
) -> Vec<ActiveBrickSpec> {
    let mut halo: HashSet<(u32, u32, u32)> = HashSet::new();
    if lvl > 0 {
        for &(bix, biy, biz) in interior {
            for dz in -1..=1_i32 {
                let Some(nz) = shift_brick(biz, dz, bz, cfg.z_periodic) else {
                    continue;
                };
                for dy in -1..=1_i32 {
                    let Some(ny) = shift_brick(biy, dy, by, cfg.y_periodic) else {
                        continue;
                    };
                    for dx in -1..=1_i32 {
                        let Some(nx) = shift_brick(bix, dx, bx, cfg.x_periodic) else {
                            continue;
                        };
                        let nb = (nx, ny, nz);
                        if !interior.contains(&nb) && !solid_culled.contains(&nb) {
                            halo.insert(nb);
                        }
                    }
                }
            }
        }
    }

    let mut specs = Vec::with_capacity(interior.len() + halo.len());
    for &(bix, biy, biz) in interior {
        specs.push(ActiveBrickSpec {
            bix,
            biy,
            biz,
            flags: 0,
        });
    }
    for &(bix, biy, biz) in &halo {
        specs.push(ActiveBrickSpec {
            bix,
            biy,
            biz,
            flags: BRICK_FLAG_HALO,
        });
    }
    // Sort in Z-Y-X Morton-friendly order for optimal GPU L2 cache locality during streaming
    specs.sort_unstable_by_key(|b| (b.biz, b.biy, b.bix));
    specs
}

fn estimate_total_bricks_with_halos(
    base_cfg: &Lbm3dConfig,
    bx0: u32,
    by0: u32,
    bz0: u32,
    interior: &[HashSet<(u32, u32, u32)>],
    solid_culled: &[HashSet<(u32, u32, u32)>],
) -> usize {
    let mut total = 0_usize;
    for lvl in 0..interior.len() {
        let bx = bx0 << lvl;
        let by = by0 << lvl;
        let bz = bz0 << lvl;
        total += materialize_active_brick_specs(
            base_cfg,
            lvl,
            bx,
            by,
            bz,
            &interior[lvl],
            &solid_culled[lvl],
        )
        .len();
    }
    total
}

fn choose_vis_dims(
    nx0: u32,
    ny0: u32,
    nz0: u32,
    num_levels: usize,
    max_vis_cells: usize,
) -> [u32; 3] {
    let base_cells = (nx0 as usize) * (ny0 as usize) * (nz0 as usize);
    if num_levels >= 2 && base_cells.saturating_mul(8) <= max_vis_cells {
        [nx0 * 2, ny0 * 2, nz0 * 2]
    } else {
        [nx0, ny0, nz0]
    }
}

fn build_coupling_binding(
    gpu: &GpuContext,
    bgl: &wgpu::BindGroupLayout,
    coarse: &SparseBrickLevel,
    fine: &SparseBrickLevel,
    pair_idx: usize,
) -> OctreeLevelCoupling {
    let c_cfg = coarse.config();
    let f_cfg = fine.config();
    let c_st = coarse.stats();
    let f_st = fine.stats();

    let tau_c = c_cfg.tau_0();
    let tau_f = f_cfg.tau_0();
    let scale_c2f = tau_f / (2.0 * tau_c).max(1.0e-5);
    let scale_f2c = (2.0 * tau_c) / tau_f.max(1.0e-5);
    let bottom_no_slip = !c_cfg.y_periodic && !matches!(c_cfg.ground_mode, GroundMode::FreeSlip);
    let bottom_ux = if matches!(c_cfg.ground_mode, GroundMode::MovingBelt) {
        c_cfg.u_lb
    } else {
        0.0
    };

    let mut base_flags = 0_u32;
    if c_cfg.z_periodic {
        base_flags |= 1 << 0;
    }
    if c_cfg.x_periodic {
        base_flags |= 1 << 1;
    }
    if c_cfg.y_periodic {
        base_flags |= 1 << 2;
    }
    if bottom_no_slip {
        base_flags |= 1 << 4;
    }

    // 4 dynamic 256B slots:
    //   0: coarse_par=0, halo prolongation
    //   1: coarse_par=1, halo prolongation
    //   2: coarse_par=0, prolongate_new_only (Dynamic AMR spawn)
    //   3: coarse_par=1, prolongate_new_only (Dynamic AMR spawn)
    let mut ring = [0_u8; 4 * 256];
    for slot in 0..4_u32 {
        let c_par = slot & 1;
        let new_only = (slot >> 1) & 1;
        let u = OctreeCoupleUniformsRaw {
            nx_c: c_st.nx,
            ny_c: c_st.ny,
            nz_c: c_st.nz,
            pool_c: coarse.pool_cells(),
            bx_c: c_st.bx,
            by_c: c_st.by,
            bz_c: c_st.bz,
            num_fine_bricks: f_st.active_bricks,
            pool_f: fine.pool_cells(),
            flags: base_flags | (c_par << 3) | (new_only << 5),
            tau_c,
            tau_f,
            scale_c2f,
            scale_f2c,
            bottom_ux,
            bottom_uz: 0.0,
        };
        let bytes = bytemuck::bytes_of(&u);
        let off = (slot as usize) * 256;
        ring[off..off + bytes.len()].copy_from_slice(bytes);
    }

    let uniform_buf = gpu
        .device
        .create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some(&format!("octree-couple-u-{pair_idx}")),
            contents: &ring,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });
    let (c_fa, c_fb) = coarse.f_buffers();
    let (f_fa, f_fb) = fine.f_buffers();
    let u_sz = std::num::NonZeroU64::new(std::mem::size_of::<OctreeCoupleUniformsRaw>() as u64);

    let bind_group = gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some(&format!("octree-couple-bg-{pair_idx}")),
        layout: bgl,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                    buffer: &uniform_buf,
                    offset: 0,
                    size: u_sz,
                }),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: c_fa.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: c_fb.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 3,
                resource: f_fa.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 4,
                resource: f_fb.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 5,
                resource: coarse.brick_table_buffer().as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 6,
                resource: fine.brick_coords_buffer().as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 7,
                resource: coarse.sdf_pool_buffer().as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 8,
                resource: fine.sdf_pool_buffer().as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 9,
                resource: fine.macro_pool_buffer().as_entire_binding(),
            },
        ],
    });

    OctreeLevelCoupling {
        _uniform_buf: uniform_buf,
        bind_group,
    }
}

#[allow(clippy::too_many_arguments)]
fn build_vis_level_binding(
    gpu: &GpuContext,
    bgl: &wgpu::BindGroupLayout,
    level: &SparseBrickLevel,
    vis_dims: [u32; 3],
    level_index: u32,
    max_level: u32,
    vis_macro_buf: &wgpu::Buffer,
    vis_sdf_buf: &wgpu::Buffer,
    vis_level_scalar_buf: &wgpu::Buffer,
) -> OctreeVisLevelBinding {
    let st = level.stats();
    let u = CompositeUniformsRaw {
        vis_nx: vis_dims[0],
        vis_ny: vis_dims[1],
        vis_nz: vis_dims[2],
        lvl_nx: st.nx,
        lvl_ny: st.ny,
        lvl_nz: st.nz,
        lvl_bx: st.bx,
        lvl_by: st.by,
        lvl_bz: st.bz,
        level_index,
        max_level,
        _pad0: 0,
    };
    let uniform_buf = gpu
        .device
        .create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some(&format!("octree-vis-u-{level_index}")),
            contents: bytemuck::bytes_of(&u),
            usage: wgpu::BufferUsages::UNIFORM,
        });
    let bind_group = gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some(&format!("octree-vis-bg-{level_index}")),
        layout: bgl,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: uniform_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: level.brick_table_buffer().as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: level.brick_coords_buffer().as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 3,
                resource: level.macro_pool_buffer().as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 4,
                resource: level.sdf_pool_buffer().as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 5,
                resource: vis_macro_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 6,
                resource: vis_sdf_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 7,
                resource: vis_level_scalar_buf.as_entire_binding(),
            },
        ],
    });
    OctreeVisLevelBinding {
        _uniform_buf: uniform_buf,
        bind_group,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lbm3d::TurbulenceModel;
    use galecfd_geo::{
        generate_naca_4digit, generate_sphere, transform_mesh_to_lattice, TransformConfig,
    };

    fn empty_mesh() -> Mesh {
        Mesh {
            name: "empty".to_string(),
            vertices: Vec::new(),
            normals: Vec::new(),
            indices: Vec::new(),
            bounds_min: [0.0; 3],
            bounds_max: [0.0; 3],
        }
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn gpu_sparse_octree_freestream_invariance_3_levels() {
        let gpu = GpuContext::new_headless_blocking().expect("GPU");
        let cfg = Lbm3dConfig {
            nx: 64,
            ny: 48,
            nz: 48,
            u_lb: 0.05,
            re_override: Some(5000.0),
            char_length_lb: 16.0,
            turbulence: TurbulenceModel::None,
            ..Default::default()
        };
        let empty = empty_mesh();
        // L-shaped irregular brick cluster at Level 1 (bx1=16, by1=12, bz1=12) + inner cluster at Level 2!
        let mut l1 = HashSet::new();
        for z in 3..9_u32 {
            for y in 3..9_u32 {
                for x in 4..12_u32 {
                    if x < 9 || y < 7 {
                        l1.insert((x, y, z));
                    }
                }
            }
        }
        let mut l2 = HashSet::new();
        for z in 10..14_u32 {
            for y in 9..13_u32 {
                for x in 12..16_u32 {
                    l2.insert((x, y, z));
                }
            }
        }
        let mut oct = SparseOctreeSolver::new_from_brick_sets(
            gpu,
            cfg,
            &empty,
            vec![l1, l2],
            AutoOctreeConfig {
                dynamic_amr_enabled: false,
                ..Default::default()
            },
        )
        .expect("3-level irregular octree");
        let sum = oct.summary();
        println!(
            "OCTREE_FREESTREAM levels={} virtual={:?} active_bricks={} savings={:.2}x",
            sum.num_levels,
            sum.virtual_finest_dims,
            sum.total_active_bricks,
            sum.vram_savings_ratio
        );
        let sample = oct
            .step_and_sample_force(80)
            .expect("octree freestream step");
        assert_eq!(sample.bad_cells, 0, "freestream must have 0 bad cells");

        // Verify freestream velocity & density invariance across ALL 3 irregular octree levels!
        for lvl in 0..oct.num_levels() {
            let m = oct.level(lvl).read_macro_dense_blocking().expect("macro");
            let mut max_err = 0.0_f32;
            let st = oct.level(lvl).stats();
            let bt = oct.level(lvl).brick_table_cpu();
            for z in 0..st.nz {
                for y in 0..st.ny {
                    for x in 0..st.nx {
                        let slot = bt[((x >> 3) + st.bx * ((y >> 3) + st.by * (z >> 3))) as usize];
                        if slot >= 0 {
                            let c = m[(x + st.nx * (y + st.ny * z)) as usize];
                            max_err = max_err
                                .max((c[0] - 0.05).abs())
                                .max(c[1].abs())
                                .max(c[2].abs())
                                .max((c[3] - 1.0).abs());
                        }
                    }
                }
            }
            println!("OCTREE_FREESTREAM L{lvl} max_err={max_err:.3e}");
            assert!(
                max_err < 2.0e-4,
                "Level {lvl} freestream invariance error too large: {max_err:.3e}"
            );
        }
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn gpu_sparse_octree_surface_conforming_wing_vram_and_aero() {
        let gpu = GpuContext::new_headless_blocking().expect("GPU");
        let wing = generate_naca_4digit("2412", 1.0, 1.4, 36, 12, false).expect("naca2412");
        let (nx, ny, nz) = (96_u32, 48_u32, 64_u32);
        let xform = TransformConfig {
            target_length_lb: Some(18.0),
            pitch_aoa_deg: 6.0,
            center_lb: Some([30.0, 24.0, 32.0]),
            ..Default::default()
        };
        let wing_lb = transform_mesh_to_lattice(&wing, nx, ny, nz, &xform);
        let chord_lb = (wing_lb.bounds_max[0] - wing_lb.bounds_min[0]).max(1.0);
        let span_lb = (wing_lb.bounds_max[2] - wing_lb.bounds_min[2]).max(1.0);
        let thick_lb = (wing_lb.bounds_max[1] - wing_lb.bounds_min[1]).max(1.0);

        let cfg = Lbm3dConfig {
            nx,
            ny,
            nz,
            u_lb: 0.06,
            re_override: Some(120_000.0),
            char_length_lb: chord_lb,
            frontal_area_lb: f64::from(thick_lb * span_lb),
            planform_area_lb: f64::from(chord_lb * span_lb),
            area_mode: crate::lbm3d::AreaMode::Planform,
            turbulence: TurbulenceModel::WaleWallModeled,
            ..Default::default()
        };
        let mut oct = SparseOctreeSolver::new_auto(
            gpu,
            cfg,
            &wing_lb,
            AutoOctreeConfig {
                reynolds: 120_000.0,
                max_levels: Some(3),
                vram_budget_bytes: 1024 * 1024 * 1024,
                auto_wake_corridor: true,
                dynamic_amr_enabled: false,
                max_vis_cells: 2_500_000,
            },
        )
        .expect("3-level surface-conforming wing octree");

        let sum = oct.summary();
        let finest = sum.per_level_stats.last().expect("finest");
        println!(
            "OCTREE_WING levels={} ({}x) virtual={:?} active_bricks={} vram={:.1} MiB vs dense_equiv={:.1} MiB ({:.1}x savings) y+~{:.1} exact_n={} baffles={}",
            sum.num_levels,
            sum.max_refinement_factor,
            sum.virtual_finest_dims,
            sum.total_active_bricks,
            sum.total_vram_bytes as f64 / (1024.0 * 1024.0),
            sum.dense_equiv_vram_bytes as f64 / (1024.0 * 1024.0),
            sum.vram_savings_ratio,
            sum.estimated_y_plus,
            finest.exact_normal_links,
            finest.thin_baffle_links,
        );
        assert_eq!(sum.num_levels, 3, "should auto-plan 3 levels (4x BL)");
        assert!(
            sum.vram_savings_ratio >= 3.0,
            "surface-conforming 3-level wing octree must save >=3x VRAM vs dense equivalent, got {:.2}x",
            sum.vram_savings_ratio
        );
        assert!(
            finest.exact_normal_links > 1000,
            "must populate exact BVH normals on finest level"
        );

        // Advance ~3 convective chord lengths (900 * 0.06 / 18 = 3.0 c)
        let sample = oct.step_and_sample_force(900).expect("wing octree step");
        println!(
            "OCTREE_WING_AERO Cl={:.3} Cd={:.4} bad={} mass_drift={:.3}%",
            sample.cl, sample.cd, sample.bad_cells, sample.mass_drift_pct
        );
        assert_eq!(sample.bad_cells, 0, "wing octree must be 100% stable");
        assert!(
            sample.cl > 0.20,
            "cambered NACA 2412 at 6 deg AoA must generate positive lift, got {:.3}",
            sample.cl
        );
        assert!(
            sample.cd > 0.005 && sample.cd < 0.35,
            "drag must be physical, got {:.4}",
            sample.cd
        );
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn gpu_sparse_octree_dynamic_wake_amr_live_migration() {
        let gpu = GpuContext::new_headless_blocking().expect("GPU");
        let sphere = generate_sphere(0.5, 18, 36);
        let (nx, ny, nz) = (96_u32, 48_u32, 48_u32);
        let sph_lb = transform_mesh_to_lattice(
            &sphere,
            nx,
            ny,
            nz,
            &TransformConfig {
                target_length_lb: Some(12.0),
                center_lb: Some([28.0, 24.0, 24.0]),
                ..Default::default()
            },
        );
        let cfg = Lbm3dConfig {
            nx,
            ny,
            nz,
            u_lb: 0.05,
            re_override: Some(300.0),
            char_length_lb: 12.0,
            frontal_area_lb: std::f64::consts::PI * 36.0,
            planform_area_lb: std::f64::consts::PI * 36.0,
            turbulence: TurbulenceModel::Wale,
            ..Default::default()
        };
        // Start with NO static wake corridor so Dynamic Wake AMR must discover & refine the wake live!
        let mut oct = SparseOctreeSolver::new_auto(
            gpu,
            cfg,
            &sph_lb,
            AutoOctreeConfig {
                reynolds: 300.0,
                max_levels: Some(2),
                vram_budget_bytes: 512 * 1024 * 1024,
                auto_wake_corridor: false,
                dynamic_amr_enabled: true,
                max_vis_cells: 1_500_000,
            },
        )
        .expect("dynamic AMR octree");

        let before = oct.summary();
        // Develop wake past the initial boundary-layer shell (~3 sphere diameters downstream)
        let s1 = oct
            .step_and_sample_force(720)
            .expect("pre-AMR wake development");
        assert_eq!(s1.bad_cells, 0);

        let report = oct.adapt_dynamic_amr().expect("live dynamic AMR");
        let s2 = oct
            .step_and_sample_force(120)
            .expect("post-AMR live migration stability");
        println!(
            "OCTREE_DYNAMIC_AMR bricks {} -> {} (+{} refined, -{} coarsened) pre_Cd={:.3} post_Cd={:.3} bad={} drift={:.3}%",
            before.total_active_bricks,
            report.total_active_bricks,
            report.refined_bricks,
            report.coarsened_bricks,
            s1.cd,
            s2.cd,
            s2.bad_cells,
            s2.mass_drift_pct,
        );
        assert!(
            report.refined_bricks > 0,
            "Dynamic Wake AMR must detect and refine wake bricks behind the sphere!"
        );
        assert_eq!(s2.bad_cells, 0, "post-migration flow must have 0 bad cells");
        assert!(
            s2.mass_drift_pct < 2.0,
            "zero-reset brick migration must preserve mass (<2%), got {:.3}%",
            s2.mass_drift_pct
        );
    }
}
