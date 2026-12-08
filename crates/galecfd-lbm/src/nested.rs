//! Multi-level 2:1 nested grid refinement solver with conservative AA-parity GPU coupling.

use crate::fluid::FluidSpec;
use crate::gpu::{GpuContext, GpuError};
use crate::lbm3d::{
    dispatch_2d_for_wgs, AreaMode, ForceSample, GroundMode, Lbm3dConfig, Lbm3dSolver,
};
use bytemuck::{Pod, Zeroable};
use wgpu::util::DeviceExt;

const COUPLE_SHADER_F32: &str = include_str!("../../../shaders/grid_couple.wgsl");
const COUPLE_SHADER_F16: &str = include_str!("../../../shaders/grid_couple_f16.wgsl");

/// Specification of a 2× refined nested patch embedded inside its parent grid level.
#[derive(Clone, Debug)]
pub struct NestedLevelSpec {
    /// Coarse-cell origin `(ox, oy, oz)` inside the immediate parent grid.
    pub origin_in_parent: [u32; 3],
    /// Fine patch dimensions `(nx_f, ny_f, nz_f)` (all three must be even; minimum `16×16×4`).
    pub dims: [u32; 3],
    /// Signed distance field on the fine patch (`< 0` solid, `>= 0` fluid).
    pub sdf: Vec<f32>,
}

/// Computes an automatically sized 2:1 nested refinement box `(origin_in_parent, fine_dims)`
/// around an obstacle bounding box `[bmin_raw, bmax_raw]` in parent lattice units while
/// respecting `max_fine_cells` and optional ground-plane snapping.
#[must_use]
pub fn compute_auto_nested_bounds(
    coarse_dims: [u32; 3],
    bmin_raw: [f32; 3],
    bmax_raw: [f32; 3],
    ground_mode: GroundMode,
    z_periodic: bool,
    max_fine_cells: usize,
) -> ([u32; 3], [u32; 3]) {
    let nx = coarse_dims[0].max(16);
    let ny = coarse_dims[1].max(16);
    let nz = coarse_dims[2].max(4);
    let max_cells = max_fine_cells.max(16 * 16 * 8);

    let bmin = [
        if bmin_raw[0].is_finite() {
            bmin_raw[0]
        } else {
            nx as f32 * 0.25
        },
        if bmin_raw[1].is_finite() {
            bmin_raw[1]
        } else {
            ny as f32 * 0.25
        },
        if bmin_raw[2].is_finite() {
            bmin_raw[2]
        } else {
            nz as f32 * 0.25
        },
    ];
    let bmax = [
        if bmax_raw[0].is_finite() {
            bmax_raw[0].max(bmin[0] + 2.0)
        } else {
            nx as f32 * 0.50
        },
        if bmax_raw[1].is_finite() {
            bmax_raw[1].max(bmin[1] + 2.0)
        } else {
            ny as f32 * 0.75
        },
        if bmax_raw[2].is_finite() {
            bmax_raw[2].max(bmin[2] + 2.0)
        } else {
            nz as f32 * 0.75
        },
    ];

    let lx = (bmax[0] - bmin[0]).max(4.0);
    let ly = (bmax[1] - bmin[1]).max(4.0);
    let lz = (bmax[2] - bmin[2]).max(4.0);
    let pad_up = 0.35 * lx;
    let pad_wake = 0.85 * lx;
    let pad_t = 0.45 * ly.max(lz);

    let mut chosen = (
        [0_u32; 3],
        [16_u32, 16_u32, if z_periodic { 2 * nz } else { 8 }],
    );
    let mut found = false;

    for &k in &[1.0_f32, 0.75, 0.5, 0.3, 0.15, 0.05, 0.0] {
        let snap_y0 = !matches!(ground_mode, GroundMode::FreeSlip) && bmin[1] < (k * pad_t + 4.0);
        let mut x0 = (bmin[0] - k * pad_up).floor().max(2.0) as u32;
        let mut x1 = (bmax[0] + k * pad_wake).ceil().min((nx - 2) as f32) as u32;
        if x1 < x0 + 8 {
            x1 = (x0 + 8).min(nx);
            x0 = x1.saturating_sub(8);
        }

        let mut y0 = if snap_y0 {
            0
        } else {
            (bmin[1] - k * pad_t).floor().max(2.0) as u32
        };
        let mut y1 = (bmax[1] + k * pad_t).ceil().min((ny - 2) as f32) as u32;
        if y1 < y0 + 8 {
            y1 = (y0 + 8).min(ny);
            y0 = if snap_y0 { 0 } else { y1.saturating_sub(8) };
        }

        let (z0, z1) = if z_periodic {
            (0, nz)
        } else {
            let mut za = (bmin[2] - k * pad_t).floor().max(2.0) as u32;
            let mut zb = (bmax[2] + k * pad_t).ceil().min((nz - 2) as f32) as u32;
            if zb < za + 4 {
                zb = (za + 4).min(nz);
                za = zb.saturating_sub(4);
            }
            (za, zb)
        };

        let nx_f = (x1 - x0) * 2;
        let ny_f = (y1 - y0) * 2;
        let nz_f = (z1 - z0) * 2;
        chosen = ([x0, y0, z0], [nx_f, ny_f, nz_f]);
        if (nx_f as usize) * (ny_f as usize) * (nz_f as usize) <= max_cells {
            found = true;
            break;
        }
    }

    if !found {
        let ([mut x0, mut y0, mut z0], [mut nx_f, mut ny_f, mut nz_f]) = chosen;
        while (nx_f as usize) * (ny_f as usize) * (nz_f as usize) > max_cells {
            if nx_f > 24 {
                nx_f = (nx_f * 3 / 4).max(16) & !1;
                x0 = (x0 + (chosen.1[0] - nx_f) / 4).min(nx - nx_f / 2);
            } else if ny_f > 24 {
                ny_f = (ny_f * 3 / 4).max(16) & !1;
                if y0 != 0 {
                    y0 = y0.min(ny - ny_f / 2);
                }
            } else if !z_periodic && nz_f > 12 {
                nz_f = (nz_f * 3 / 4).max(8) & !1;
                z0 = z0.min(nz - nz_f / 2);
            } else {
                break;
            }
        }
        chosen = ([x0, y0, z0], [nx_f, ny_f, nz_f]);
    }
    chosen
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
struct CoupleUniformsRaw {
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
    flags: u32,
    tau_c: f32,
    tau_f: f32,
    scale_c2f: f32,
    scale_f2c: f32,
    bottom_ux: f32,
    bottom_uz: f32,
    _pad0: f32,
    _pad1: f32,
}

fn build_couple_uniform_bytes(
    c_cfg: &Lbm3dConfig,
    f_cfg: &Lbm3dConfig,
    origin: [u32; 3],
) -> [u8; 512] {
    let tau_c = c_cfg.tau_0();
    let tau_f = f_cfg.tau_0();
    let scale_c2f = tau_f / (2.0 * tau_c).max(1.0e-5);
    let scale_f2c = (2.0 * tau_c) / tau_f.max(1.0e-5);

    let phys_bot = origin[1] == 0 && !c_cfg.y_periodic;
    let bottom_no_slip = phys_bot && !matches!(c_cfg.ground_mode, GroundMode::FreeSlip);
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
    if phys_bot {
        base_flags |= 1 << 4;
    }
    if bottom_no_slip {
        base_flags |= 1 << 5;
    }

    let mk_u = |coarse_par: u32| CoupleUniformsRaw {
        nx_c: c_cfg.nx,
        ny_c: c_cfg.ny,
        nz_c: c_cfg.nz,
        n_c: c_cfg.nx * c_cfg.ny * c_cfg.nz,
        nx_f: f_cfg.nx,
        ny_f: f_cfg.ny,
        nz_f: f_cfg.nz,
        n_f: f_cfg.nx * f_cfg.ny * f_cfg.nz,
        ox: origin[0],
        oy: origin[1],
        oz: origin[2],
        flags: base_flags | ((coarse_par & 1) << 3),
        tau_c,
        tau_f,
        scale_c2f,
        scale_f2c,
        bottom_ux,
        bottom_uz: 0.0,
        _pad0: 0.0,
        _pad1: 0.0,
    };

    let mut u_bytes = [0_u8; 512];
    let u_sz = std::mem::size_of::<CoupleUniformsRaw>();
    u_bytes[0..u_sz].copy_from_slice(bytemuck::bytes_of(&mk_u(0)));
    u_bytes[256..256 + u_sz].copy_from_slice(bytemuck::bytes_of(&mk_u(1)));
    u_bytes
}

struct LevelCoupling {
    origin_in_parent: [u32; 3],
    uniform_buffer: wgpu::Buffer,
    bind_group: wgpu::BindGroup,
    fine_cells: u32,
    coarse_blocks: u32,
}

/// Hierarchical 2:1 nested-grid AA-LBM solver supporting 2 or more grid levels.
///
/// Each coarse step executes two child substeps recursively (`dt_f = dt_c / 2`), followed by
/// conservative volumetric `2×2×2` restriction (`fine_to_coarse_main`) and trilinear
/// non-equilibrium-scaled prolongation (`coarse_to_fine_main`) on the 2-cell patch halo.
pub struct NestedGridSolver {
    gpu: GpuContext,
    levels: Vec<Lbm3dSolver>,
    couplings: Vec<LevelCoupling>,
    c2f_pipeline: wgpu::ComputePipeline,
    f2c_pipeline: wgpu::ComputePipeline,
    _couple_bgl: wgpu::BindGroupLayout,
    total_vram_bytes: u64,
}

impl NestedGridSolver {
    /// Creates a nested multi-level solver starting from `base_config` (coarsest level 0)
    /// and a non-empty list of successively finer child `NestedLevelSpec` patches.
    pub fn new(
        gpu: GpuContext,
        base_config: Lbm3dConfig,
        base_sdf: &[f32],
        fine_specs: &[NestedLevelSpec],
    ) -> Result<Self, GpuError> {
        if fine_specs.is_empty() {
            return Err(GpuError::Validation(
                "NestedGridSolver requires at least one fine level".to_string(),
            ));
        }

        let mut levels = Vec::with_capacity(1 + fine_specs.len());
        let base_solver = Lbm3dSolver::new(gpu.clone(), base_config, base_sdf)?;
        let Some((_, _, base_is_f16)) = base_solver.aa_f_buffers() else {
            return Err(GpuError::Validation(
                "NestedGridSolver requires AA-pattern backend (F32 or F16 with shader-f16)"
                    .to_string(),
            ));
        };
        levels.push(base_solver);

        for (lvl_idx, spec) in fine_specs.iter().enumerate() {
            let parent_cfg = levels[lvl_idx].config().clone();
            let [nx_f, ny_f, nz_f] = spec.dims;
            let [ox, oy, oz] = spec.origin_in_parent;

            if nx_f < 16 || ny_f < 16 || nz_f < 4 || nx_f % 2 != 0 || ny_f % 2 != 0 || nz_f % 2 != 0
            {
                return Err(GpuError::Validation(format!(
                    "Nested level {} dims {}x{}x{} must be even and >= 16x16x4",
                    lvl_idx + 1,
                    nx_f,
                    ny_f,
                    nz_f
                )));
            }
            let span_z_periodic =
                parent_cfg.z_periodic && oz == 0 && nz_f == parent_cfg.nz.saturating_mul(2);
            if ox + nx_f / 2 > parent_cfg.nx
                || oy + ny_f / 2 > parent_cfg.ny
                || (!span_z_periodic && oz + nz_f / 2 > parent_cfg.nz)
            {
                return Err(GpuError::Validation(format!(
                    "Nested level {} region ({}..{}, {}..{}, {}..{}) exceeds parent {}x{}x{}",
                    lvl_idx + 1,
                    ox,
                    ox + nx_f / 2,
                    oy,
                    oy + ny_f / 2,
                    oz,
                    oz + nz_f / 2,
                    parent_cfg.nx,
                    parent_cfg.ny,
                    parent_cfg.nz
                )));
            }
            let expected_cells = (nx_f as usize) * (ny_f as usize) * (nz_f as usize);
            if spec.sdf.len() != expected_cells {
                return Err(GpuError::Validation(format!(
                    "Nested level {} SDF length {} != {}x{}x{} = {}",
                    lvl_idx + 1,
                    spec.sdf.len(),
                    nx_f,
                    ny_f,
                    nz_f,
                    expected_cells
                )));
            }

            let projected_porous = Self::project_porous_zones_to_child(
                &parent_cfg,
                spec.origin_in_parent,
                spec.dims,
                &parent_cfg.porous_zones,
            );
            let child_cfg = Lbm3dConfig {
                nx: nx_f,
                ny: ny_f,
                nz: nz_f,
                char_length_lb: parent_cfg.char_length_lb * 2.0,
                frontal_area_lb: parent_cfg.frontal_area_lb * 4.0,
                planform_area_lb: parent_cfg.planform_area_lb * 4.0,
                is_nested_patch: true,
                disable_sponges: true,
                x_periodic: false,
                y_periodic: false,
                z_periodic: span_z_periodic,
                ground_mode: if oy == 0 {
                    parent_cfg.ground_mode
                } else {
                    GroundMode::FreeSlip
                },
                top_wall_velocity: [0.0; 3],
                porous_zones: projected_porous,
                duct_bc: crate::porous::DuctBoundaryConfig::default(),
                passive_scalar: crate::scalar::PassiveScalarConfig::default(),
                ..parent_cfg
            };

            let child_solver = Lbm3dSolver::new(gpu.clone(), child_cfg, &spec.sdf)?;
            let Some((_, _, child_is_f16)) = child_solver.aa_f_buffers() else {
                return Err(GpuError::Validation(
                    "Child nested level does not use AA backend".to_string(),
                ));
            };
            if child_is_f16 != base_is_f16 {
                return Err(GpuError::Validation(
                    "Nested levels must share storage precision".to_string(),
                ));
            }
            levels.push(child_solver);
        }

        let shader_src = if base_is_f16 {
            COUPLE_SHADER_F16
        } else {
            COUPLE_SHADER_F32
        };
        let couple_shader = gpu
            .device
            .create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("grid-couple-shader"),
                source: wgpu::ShaderSource::Wgsl(shader_src.into()),
            });

        let storage_rw = wgpu::BufferBindingType::Storage { read_only: false };
        let storage_ro = wgpu::BufferBindingType::Storage { read_only: true };
        let b_entry = |binding, ty| wgpu::BindGroupLayoutEntry {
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
                label: Some("grid-couple-bgl"),
                entries: &[
                    wgpu::BindGroupLayoutEntry {
                        binding: 0,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Uniform,
                            has_dynamic_offset: true,
                            min_binding_size: std::num::NonZeroU64::new(std::mem::size_of::<
                                CoupleUniformsRaw,
                            >(
                            )
                                as u64),
                        },
                        count: None,
                    },
                    b_entry(1, storage_rw),
                    b_entry(2, storage_rw),
                    b_entry(3, storage_rw),
                    b_entry(4, storage_rw),
                    b_entry(5, storage_ro),
                    b_entry(6, storage_ro),
                ],
            });
        let couple_layout = gpu
            .device
            .create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("grid-couple-layout"),
                bind_group_layouts: &[&couple_bgl],
                push_constant_ranges: &[],
            });
        let c2f_pipeline = gpu
            .device
            .create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("grid-couple-c2f"),
                layout: Some(&couple_layout),
                module: &couple_shader,
                entry_point: Some("coarse_to_fine_main"),
                compilation_options: Default::default(),
                cache: None,
            });
        let f2c_pipeline = gpu
            .device
            .create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("grid-couple-f2c"),
                layout: Some(&couple_layout),
                module: &couple_shader,
                entry_point: Some("fine_to_coarse_main"),
                compilation_options: Default::default(),
                cache: None,
            });

        let mut couplings = Vec::with_capacity(fine_specs.len());
        let u_size = std::num::NonZeroU64::new(std::mem::size_of::<CoupleUniformsRaw>() as u64);
        let mut total_vram_bytes: u64 = levels.iter().map(Lbm3dSolver::vram_bytes).sum();

        for (i, spec) in fine_specs.iter().enumerate() {
            let coarse = &levels[i];
            let fine = &levels[i + 1];
            let c_cfg = coarse.config();
            let f_cfg = fine.config();
            let (c_fa, c_fb, _) = coarse
                .aa_f_buffers()
                .ok_or_else(|| GpuError::Validation("Coarse AA buffers missing".to_string()))?;
            let (f_fa, f_fb, _) = fine
                .aa_f_buffers()
                .ok_or_else(|| GpuError::Validation("Fine AA buffers missing".to_string()))?;

            let u_bytes = build_couple_uniform_bytes(c_cfg, f_cfg, spec.origin_in_parent);

            let uniform_buffer = gpu
                .device
                .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some(&format!("grid-couple-u-{i}")),
                    contents: &u_bytes,
                    usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                });

            let bind_group = gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some(&format!("grid-couple-bg-{i}")),
                layout: &couple_bgl,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                            buffer: &uniform_buffer,
                            offset: 0,
                            size: u_size,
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
                        resource: coarse.sdf_buffer().as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 6,
                        resource: fine.sdf_buffer().as_entire_binding(),
                    },
                ],
            });

            total_vram_bytes += 512;
            couplings.push(LevelCoupling {
                origin_in_parent: spec.origin_in_parent,
                uniform_buffer,
                bind_group,
                fine_cells: f_cfg.nx * f_cfg.ny * f_cfg.nz,
                coarse_blocks: (f_cfg.nx / 2) * (f_cfg.ny / 2) * (f_cfg.nz / 2),
            });
        }

        let solver = Self {
            gpu,
            levels,
            couplings,
            c2f_pipeline,
            f2c_pipeline,
            _couple_bgl: couple_bgl,
            total_vram_bytes,
        };
        solver.prolongate_all_halos_initial();
        Ok(solver)
    }

    fn prolongate_all_halos_initial(&self) {
        let mut encoder = self
            .gpu
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("nested-init-c2f"),
            });
        for i in 0..self.couplings.len() {
            let dyn_off = ((self.levels[i].step_count() & 1) as u32) * 256;
            self.dispatch_c2f(&mut encoder, i, dyn_off);
        }
        self.gpu.queue.submit(Some(encoder.finish()));
    }

    fn dispatch_c2f(&self, encoder: &mut wgpu::CommandEncoder, coupling_idx: usize, dyn_off: u32) {
        let c = &self.couplings[coupling_idx];
        let wg = dispatch_2d_for_wgs(c.fine_cells.div_ceil(64));
        let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("nested-c2f"),
            timestamp_writes: None,
        });
        cpass.set_pipeline(&self.c2f_pipeline);
        cpass.set_bind_group(0, &c.bind_group, &[dyn_off]);
        cpass.dispatch_workgroups(wg.0, wg.1, 1);
    }

    fn dispatch_f2c(&self, encoder: &mut wgpu::CommandEncoder, coupling_idx: usize, dyn_off: u32) {
        let c = &self.couplings[coupling_idx];
        let wg = dispatch_2d_for_wgs(c.coarse_blocks.div_ceil(64));
        let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("nested-f2c"),
            timestamp_writes: None,
        });
        cpass.set_pipeline(&self.f2c_pipeline);
        cpass.set_bind_group(0, &c.bind_group, &[dyn_off]);
        cpass.dispatch_workgroups(wg.0, wg.1, 1);
    }

    fn step_level(
        &mut self,
        level: usize,
        encoder: &mut wgpu::CommandEncoder,
        reduce_finest: bool,
    ) {
        let finest = self.levels.len() - 1;
        if level == finest {
            self.levels[level].step_in_encoder(encoder, 1, reduce_finest);
            return;
        }

        if level + 1 == finest {
            self.levels[finest].step_in_encoder(encoder, 2, reduce_finest);
        } else {
            self.step_level(level + 1, encoder, false);
            if reduce_finest {
                // Flush first branch before recording the final branch's `reduce_forces = true` uniforms.
                let finished = std::mem::replace(
                    encoder,
                    self.gpu
                        .device
                        .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                            label: Some("nested-sample-split"),
                        }),
                );
                self.gpu.queue.submit(Some(finished.finish()));
            }
            self.step_level(level + 1, encoder, reduce_finest);
        }

        self.levels[level].step_in_encoder(encoder, 1, false);
        let new_parity = (self.levels[level].step_count() & 1) as u32;
        let dyn_off = new_parity * 256;
        self.dispatch_f2c(encoder, level, dyn_off);
        self.dispatch_c2f(encoder, level, dyn_off);
    }

    /// Advances the entire nested hierarchy by `coarse_steps` steps at level 0 (`2^L` steps at finest level `L`).
    pub fn step_coarse_steps(&mut self, coarse_steps: u32) {
        let _ = &self.couplings[0].uniform_buffer;
        let mut remaining = coarse_steps;
        while remaining > 0 {
            let batch = remaining.min(4);
            let mut encoder =
                self.gpu
                    .device
                    .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                        label: Some("nested-coarse-batch"),
                    });
            for _ in 0..batch {
                self.step_level(0, &mut encoder, false);
            }
            self.gpu.queue.submit(Some(encoder.finish()));
            remaining -= batch;
        }
    }

    /// Advances by `coarse_steps` steps at level 0 and reads the MEM aerodynamic forces from the finest level.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn step_and_sample_force(&mut self, coarse_steps: u32) -> Result<ForceSample, GpuError> {
        if coarse_steps == 0 {
            return self
                .levels
                .last_mut()
                .expect("finest")
                .read_last_force_blocking();
        }
        if coarse_steps > 1 {
            self.step_coarse_steps(coarse_steps - 1);
        }
        let mut encoder = self
            .gpu
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("nested-coarse-sample"),
            });
        self.step_level(0, &mut encoder, true);
        self.gpu.queue.submit(Some(encoder.finish()));
        let finest = self.levels.len() - 1;
        self.levels[finest].read_last_force_blocking()
    }

    /// Records `coarse_steps` nested hierarchy substeps into an active command encoder (GUI/WASM path).
    pub fn step_in_encoder(
        &mut self,
        encoder: &mut wgpu::CommandEncoder,
        coarse_steps: u32,
        reduce_finest: bool,
    ) {
        if coarse_steps == 0 {
            return;
        }
        for s in 0..coarse_steps {
            let do_red = reduce_finest && (s + 1 == coarse_steps);
            self.step_level(0, encoder, do_red);
            if s + 1 < coarse_steps {
                let finished = std::mem::replace(
                    encoder,
                    self.gpu
                        .device
                        .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                            label: Some("nested-enc-step"),
                        }),
                );
                self.gpu.queue.submit(Some(finished.finish()));
            }
        }
    }

    pub fn schedule_force_readback(&mut self) {
        if let Some(finest) = self.levels.last_mut() {
            finest.schedule_force_readback();
        }
    }

    pub fn poll_force_sample(&mut self) -> Option<ForceSample> {
        self.levels.last_mut()?.poll_force_sample()
    }

    fn sync_coupling_uniforms(&self) {
        for (i, c) in self.couplings.iter().enumerate() {
            let u_bytes = build_couple_uniform_bytes(
                self.levels[i].config(),
                self.levels[i + 1].config(),
                c.origin_in_parent,
            );
            self.gpu.queue.write_buffer(&c.uniform_buffer, 0, &u_bytes);
        }
    }

    pub fn set_u_phys(&mut self, u_phys: f32) {
        for lvl in &mut self.levels {
            lvl.set_u_phys(u_phys);
        }
        self.sync_coupling_uniforms();
    }

    /// Updates reference length `l_phys` [m] across all nested levels and coupling uniforms.
    pub fn set_l_phys(&mut self, l_phys: f32) {
        for lvl in &mut self.levels {
            lvl.set_l_phys(l_phys);
        }
        self.sync_coupling_uniforms();
    }

    /// Updates working fluid across all nested levels and synchronizes coupling uniforms.
    pub fn set_fluid(&mut self, fluid: FluidSpec) {
        for lvl in &mut self.levels {
            lvl.set_fluid(fluid.clone());
        }
        self.sync_coupling_uniforms();
    }

    pub fn set_area_mode(&mut self, mode: AreaMode) {
        for lvl in &mut self.levels {
            lvl.config_mut().area_mode = mode;
        }
    }

    /// Projects active porous-media zones from parent lattice space onto a 2:1 finer child patch
    /// using the exact staggered cell correspondence `xf = 2 * (xc - origin) + 0.5` (`grid_couple.wgsl`),
    /// culling zones whose rotated conservative AABB does not intersect `[0..dims-1]`.
    #[must_use]
    pub fn project_porous_zones_to_child(
        parent_cfg: &Lbm3dConfig,
        origin_in_parent: [u32; 3],
        child_dims: [u32; 3],
        zones: &[crate::porous::PorousZone],
    ) -> Vec<crate::porous::PorousZone> {
        let fx_p = parent_cfg.nx.saturating_sub(1) as f32;
        let fy_p = parent_cfg.ny.saturating_sub(1) as f32;
        let fz_p = parent_cfg.nz.saturating_sub(1) as f32;
        let max_c = [
            child_dims[0].saturating_sub(1) as f32,
            child_dims[1].saturating_sub(1) as f32,
            child_dims[2].saturating_sub(1) as f32,
        ];
        let ox = origin_in_parent[0] as f32;
        let oy = origin_in_parent[1] as f32;
        let oz = origin_in_parent[2] as f32;

        let mut out = Vec::new();
        for zone in zones.iter().filter(|z| z.enabled) {
            let c_p = zone.center_lb_override.unwrap_or([
                zone.center_norm[0].clamp(0.0, 1.0) * fx_p,
                zone.center_norm[1].clamp(0.0, 1.0) * fy_p,
                zone.center_norm[2].clamp(0.0, 1.0) * fz_p,
            ]);
            let he_p = zone.half_extents_lb_override.unwrap_or([
                zone.half_extents_norm[0].clamp(0.001, 0.5) * parent_cfg.nx as f32,
                zone.half_extents_norm[1].clamp(0.001, 0.5) * parent_cfg.ny as f32,
                zone.half_extents_norm[2].clamp(0.001, 0.5) * parent_cfg.nz as f32,
            ]);
            let c_c = [
                2.0 * (c_p[0] - ox) + 0.5,
                2.0 * (c_p[1] - oy) + 0.5,
                2.0 * (c_p[2] - oz) + 0.5,
            ];
            let he_c = [2.0 * he_p[0], 2.0 * he_p[1], 2.0 * he_p[2]];

            let [e1, e2, e3] = zone.local_basis();
            let hz_eff = if zone.shape == crate::porous::PorousShape::Cylinder {
                he_c[1]
            } else {
                he_c[2]
            };
            let mut overlaps = true;
            for k in 0..3 {
                let span =
                    (e1[k] * he_c[0]).abs() + (e2[k] * he_c[1]).abs() + (e3[k] * hz_eff).abs();
                if c_c[k] + span < 0.0 || c_c[k] - span > max_c[k] {
                    overlaps = false;
                    break;
                }
            }
            if overlaps {
                let mut child_zone = zone.clone();
                child_zone.center_lb_override = Some(c_c);
                child_zone.half_extents_lb_override = Some(he_c);
                out.push(child_zone);
            }
        }
        out
    }

    /// Updates porous-media zones on the coarsest grid and recursively projects coordinates
    /// onto every nested child patch.
    pub fn set_porous_zones(&mut self, zones: Vec<crate::porous::PorousZone>) {
        self.levels[0].set_porous_zones(zones);
        for lvl_idx in 1..self.levels.len() {
            let origin = self.couplings[lvl_idx - 1].origin_in_parent;
            let parent_cfg = self.levels[lvl_idx - 1].config().clone();
            let child_dims = {
                let c = self.levels[lvl_idx].config();
                [c.nx, c.ny, c.nz]
            };
            let projected = Self::project_porous_zones_to_child(
                &parent_cfg,
                origin,
                child_dims,
                &parent_cfg.porous_zones,
            );
            self.levels[lvl_idx].set_porous_zones(projected);
        }
    }

    /// Updates outer-domain duct boundary conditions on the coarsest grid level
    /// (inner nested patches couple exclusively via C2F/F2C ghost cells).
    pub fn set_duct_bc(
        &mut self,
        bc: crate::porous::DuctBoundaryConfig,
        coarse_sdf: Option<&[f32]>,
    ) {
        self.levels[0].set_duct_bc(bc, coarse_sdf);
    }

    #[must_use]
    pub fn levels(&self) -> &[Lbm3dSolver] {
        &self.levels
    }

    pub fn levels_mut(&mut self) -> &mut [Lbm3dSolver] {
        &mut self.levels
    }

    #[must_use]
    pub fn coarsest(&self) -> &Lbm3dSolver {
        &self.levels[0]
    }

    pub fn coarsest_mut(&mut self) -> &mut Lbm3dSolver {
        &mut self.levels[0]
    }

    #[must_use]
    pub fn finest(&self) -> &Lbm3dSolver {
        self.levels.last().expect("at least two levels")
    }

    pub fn finest_mut(&mut self) -> &mut Lbm3dSolver {
        self.levels.last_mut().expect("at least two levels")
    }

    #[must_use]
    pub fn total_vram_bytes(&self) -> u64 {
        self.total_vram_bytes
    }

    #[must_use]
    pub fn gpu_context(&self) -> &GpuContext {
        self.levels[0].gpu_context()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lbm3d::{StoragePrecision, TurbulenceModel};
    use std::f64::consts::PI;

    #[test]
    fn nested_uniform_freestream_interface_invariance() {
        let gpu = GpuContext::new_headless_blocking().expect("GPU adapter required");
        let (nx_c, ny_c, nz_c) = (64u32, 32u32, 32u32);
        let u_lb = 0.06_f32;
        let sdf_c = vec![5.0_f32; (nx_c * ny_c * nz_c) as usize];

        let cfg = Lbm3dConfig {
            nx: nx_c,
            ny: ny_c,
            nz: nz_c,
            u_lb,
            re_override: Some(200.0),
            char_length_lb: 16.0,
            frontal_area_lb: 64.0,
            planform_area_lb: 64.0,
            smagorinsky_cs: 0.0,
            precision: StoragePrecision::F32,
            ..Default::default()
        };

        let (nx_f, ny_f, nz_f) = (48u32, 24u32, 24u32);
        let spec = NestedLevelSpec {
            origin_in_parent: [16, 10, 10],
            dims: [nx_f, ny_f, nz_f],
            sdf: vec![5.0_f32; (nx_f * ny_f * nz_f) as usize],
        };

        let mut nested =
            NestedGridSolver::new(gpu, cfg, &sdf_c, &[spec]).expect("NestedGridSolver");
        nested.step_coarse_steps(200);

        let stats_c = nested.coarsest().read_stats(&sdf_c).expect("coarse stats");
        let stats_f = nested
            .finest()
            .read_stats(&vec![5.0_f32; (nx_f * ny_f * nz_f) as usize])
            .expect("fine stats");
        assert_eq!(stats_c.bad_cells, 0, "coarse bad_cells > 0");
        assert_eq!(stats_f.bad_cells, 0, "fine bad_cells > 0");
        assert!(
            stats_c.mass_drift_pct < 0.05,
            "coarse mass_drift {:.4}% >= 0.05%",
            stats_c.mass_drift_pct
        );
        assert!(
            stats_f.mass_drift_pct < 0.05,
            "fine mass_drift {:.4}% >= 0.05%",
            stats_f.mass_drift_pct
        );

        let macro_f = nested.finest().read_macro_field().expect("fine macro");
        let mut max_rel_err = 0.0_f64;
        for z in 0..nz_f {
            for y in 0..ny_f {
                for x in 0..nx_f {
                    let i = (x + nx_f * (y + ny_f * z)) as usize;
                    let m = macro_f[i];
                    let du = (f64::from(m[0]) - f64::from(u_lb)).abs();
                    let dv = f64::from(m[1]).abs();
                    let dw = f64::from(m[2]).abs();
                    let rel = (du * du + dv * dv + dw * dw).sqrt() / f64::from(u_lb);
                    max_rel_err = max_rel_err.max(rel);
                }
            }
        }
        println!(
            "NESTED_FREESTREAM max_rel_err={max_rel_err:.3e} coarse_drift={:.5}% fine_drift={:.5}%",
            stats_c.mass_drift_pct, stats_f.mass_drift_pct
        );
        assert!(
            max_rel_err < 1.0e-3,
            "Freestream nested interface error {max_rel_err:.3e} >= 1e-3"
        );
    }

    #[test]
    fn nested_sphere_re100_accuracy() {
        let gpu = GpuContext::new_headless_blocking().expect("GPU adapter required");
        let (nx_c, ny_c, nz_c) = (224u32, 128u32, 128u32);
        let d_c = 12.0_f64;
        let r_c = d_c * 0.5;
        let (cx_c, cy_c, cz_c) = (64.0_f64, 63.5_f64, 63.5_f64);

        let mut sdf_c = vec![0.0_f32; (nx_c * ny_c * nz_c) as usize];
        for z in 0..nz_c {
            for y in 0..ny_c {
                for x in 0..nx_c {
                    let dx = f64::from(x) - cx_c;
                    let dy = f64::from(y) - cy_c;
                    let dz = f64::from(z) - cz_c;
                    let idx = (x + nx_c * (y + ny_c * z)) as usize;
                    sdf_c[idx] = ((dx * dx + dy * dy + dz * dz).sqrt() - r_c) as f32;
                }
            }
        }

        let ox = 48u32;
        let oy = 52u32;
        let oz = 52u32;
        let (nx_f, ny_f, nz_f) = (80u32, 48u32, 48u32);
        let r_f = r_c * 2.0;
        let cx_f = 2.0 * (cx_c - f64::from(ox)) + 0.5;
        let cy_f = 2.0 * (cy_c - f64::from(oy)) + 0.5;
        let cz_f = 2.0 * (cz_c - f64::from(oz)) + 0.5;

        let mut sdf_f = vec![0.0_f32; (nx_f * ny_f * nz_f) as usize];
        for z in 0..nz_f {
            for y in 0..ny_f {
                for x in 0..nx_f {
                    let dx = f64::from(x) - cx_f;
                    let dy = f64::from(y) - cy_f;
                    let dz = f64::from(z) - cz_f;
                    let idx = (x + nx_f * (y + ny_f * z)) as usize;
                    sdf_f[idx] = ((dx * dx + dy * dy + dz * dz).sqrt() - r_f) as f32;
                }
            }
        }

        let a_ref_c = PI * r_c * r_c;
        let cfg = Lbm3dConfig {
            nx: nx_c,
            ny: ny_c,
            nz: nz_c,
            u_lb: 0.06,
            re_override: Some(100.0),
            char_length_lb: d_c as f32,
            frontal_area_lb: a_ref_c,
            planform_area_lb: a_ref_c,
            smagorinsky_cs: 0.0,
            use_bouzidi: true,
            use_quadratic_bouzidi: true,
            precision: StoragePrecision::F32,
            ..Default::default()
        };

        let spec = NestedLevelSpec {
            origin_in_parent: [ox, oy, oz],
            dims: [nx_f, ny_f, nz_f],
            sdf: sdf_f,
        };
        let mut nested =
            NestedGridSolver::new(gpu, cfg, &sdf_c, &[spec]).expect("NestedGridSolver");

        nested.step_coarse_steps(2500);
        let mut cd_sum = 0.0;
        let mut cl_sum = 0.0;
        let mut cs_sum = 0.0;
        let samples = 10;
        for _ in 0..samples {
            let s = nested.step_and_sample_force(50).expect("nested sample");
            assert_eq!(s.bad_cells, 0, "nested bad_cells > 0");
            cd_sum += s.cd;
            cl_sum += s.cl;
            cs_sum += s.cs_side;
        }
        let cd = cd_sum / samples as f64;
        let cl = cl_sum / samples as f64;
        let cs = cs_sum / samples as f64;
        let err_pct = ((cd - 1.09).abs() / 1.09) * 100.0;
        println!(
            "NESTED_SPHERE_RE100 Cd={cd:.4} (err {err_pct:.2}%), Cl={cl:.6}, Cs={cs:.6}, vram={:.1} MiB",
            nested.total_vram_bytes() as f64 / (1024.0 * 1024.0)
        );
        assert!(
            err_pct < 3.0,
            "Nested Sphere Re=100 Cd={cd:.4} err {err_pct:.2}% >= 3%"
        );
        assert!(cl.abs() < 1.0e-3, "|Cl| = {cl:.6} >= 1e-3");
        assert!(cs.abs() < 1.0e-3, "|Cs| = {cs:.6} >= 1e-3");
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn nested_moving_ground_boundary_invariance() {
        let gpu = GpuContext::new_headless_blocking().expect("GPU adapter required");

        // Part A: Moving belt uniform freestream with fine patch flush on oy == 0
        let (nx_c, ny_c, nz_c) = (64u32, 32u32, 32u32);
        let u_lb = 0.06_f32;
        let sdf_c = vec![5.0_f32; (nx_c * ny_c * nz_c) as usize];
        let cfg = Lbm3dConfig {
            nx: nx_c,
            ny: ny_c,
            nz: nz_c,
            u_lb,
            re_override: Some(200.0),
            char_length_lb: 16.0,
            smagorinsky_cs: 0.0,
            turbulence: TurbulenceModel::None,
            ground_mode: GroundMode::MovingBelt,
            precision: StoragePrecision::F32,
            ..Default::default()
        };
        let (nx_f, ny_f, nz_f) = (48u32, 24u32, 24u32);
        let spec = NestedLevelSpec {
            origin_in_parent: [16, 0, 8],
            dims: [nx_f, ny_f, nz_f],
            sdf: vec![5.0_f32; (nx_f * ny_f * nz_f) as usize],
        };
        let mut nested =
            NestedGridSolver::new(gpu.clone(), cfg, &sdf_c, &[spec]).expect("MovingBelt nested");
        nested.step_coarse_steps(200);
        let stats_c = nested.coarsest().read_stats(&sdf_c).expect("coarse stats");
        let stats_f = nested
            .finest()
            .read_stats(&vec![5.0_f32; (nx_f * ny_f * nz_f) as usize])
            .expect("fine stats");
        assert_eq!(stats_c.bad_cells, 0);
        assert_eq!(stats_f.bad_cells, 0);
        assert!(stats_c.mass_drift_pct < 0.05);
        assert!(stats_f.mass_drift_pct < 0.05);

        let macro_f = nested.finest().read_macro_field().expect("fine macro");
        let mut max_rel_err = 0.0_f64;
        for m in &macro_f {
            let du = (f64::from(m[0]) - f64::from(u_lb)).abs();
            let dv = f64::from(m[1]).abs();
            let dw = f64::from(m[2]).abs();
            let rel = (du * du + dv * dv + dw * dw).sqrt() / f64::from(u_lb);
            max_rel_err = max_rel_err.max(rel);
        }
        println!(
            "NESTED_MOVING_BELT_OY0 max_rel_err={max_rel_err:.3e} coarse_drift={:.5}% fine_drift={:.5}%",
            stats_c.mass_drift_pct, stats_f.mass_drift_pct
        );
        assert!(
            max_rel_err < 1.0e-3,
            "MovingBelt oy==0 error {max_rel_err:.3e} >= 1e-3"
        );

        // Part B: Stationary floor Couette channel (oy == 0) preserves bottom shear layer
        let (cnx, cny, cnz) = (32u32, 32u32, 8u32);
        let csdf = vec![5.0_f32; (cnx * cny * cnz) as usize];
        let u_top = 0.06_f64;
        let c_cfg = Lbm3dConfig {
            nx: cnx,
            ny: cny,
            nz: cnz,
            u_lb: u_top as f32,
            re_override: Some(32.0),
            char_length_lb: cny as f32,
            x_periodic: true,
            y_periodic: false,
            z_periodic: true,
            smagorinsky_cs: 0.0,
            turbulence: TurbulenceModel::None,
            ground_mode: GroundMode::StationaryWall,
            top_wall_velocity: [u_top as f32, 0.0, 0.0],
            precision: StoragePrecision::F32,
            ..Default::default()
        };
        let (fnx, fny, fnz) = (32u32, 32u32, 16u32);
        let fspec = NestedLevelSpec {
            origin_in_parent: [8, 0, 0],
            dims: [fnx, fny, fnz],
            sdf: vec![5.0_f32; (fnx * fny * fnz) as usize],
        };
        let mut c_nested =
            NestedGridSolver::new(gpu, c_cfg, &csdf, &[fspec]).expect("Couette nested");
        c_nested.step_coarse_steps(10_000);
        let c_macro = c_nested.finest().read_macro_field().expect("Couette fine");
        let mut err_sq = 0.0_f64;
        let mut ref_sq = 0.0_f64;
        let xf = fnx / 2;
        let zf = fnz / 2;
        for yf in 0..24 {
            let idx = (xf + fnx * (yf + fny * zf)) as usize;
            let u_ex = u_top * (f64::from(yf) + 0.5) / (2.0 * f64::from(cny));
            let du = f64::from(c_macro[idx][0]) - u_ex;
            err_sq += du * du;
            ref_sq += u_ex * u_ex;
        }
        let couette_l2_pct = (err_sq / ref_sq.max(1e-18)).sqrt() * 100.0;
        println!("NESTED_COUETTE_OY0 L2={couette_l2_pct:.4}%");
        assert!(
            couette_l2_pct < 0.5,
            "Couette oy==0 bottom boundary L2 {couette_l2_pct:.4}% >= 0.5%"
        );
    }

    #[test]
    fn porous_zone_child_projection_maps_and_culls() {
        use crate::porous::{PorousPreset, PorousZone};

        let parent = Lbm3dConfig {
            nx: 64,
            ny: 32,
            nz: 32,
            ..Default::default()
        };

        let mut inside = PorousZone::from_preset(PorousPreset::Custom);
        inside.center_lb_override = Some([28.0, 16.0, 15.0]);
        inside.half_extents_lb_override = Some([3.0, 4.0, 2.5]);

        let mut outside = PorousZone::from_preset(PorousPreset::DustFilter);
        outside.center_lb_override = Some([4.0, 4.0, 4.0]);
        outside.half_extents_lb_override = Some([2.0, 2.0, 2.0]);

        let mut rotated_overlap = PorousZone::from_preset(PorousPreset::Honeycomb);
        rotated_overlap.center_lb_override = Some([19.0, 16.0, 16.0]);
        rotated_overlap.half_extents_lb_override = Some([3.0, 0.5, 0.5]);
        rotated_overlap.rotation_deg = [0.0, 0.0, 45.0];

        let mut disabled = inside.clone();
        disabled.enabled = false;

        let origin = [20, 8, 8];
        let child_dims = [32, 32, 32];
        let projected = NestedGridSolver::project_porous_zones_to_child(
            &parent,
            origin,
            child_dims,
            &[inside.clone(), outside, rotated_overlap, disabled],
        );
        assert_eq!(projected.len(), 2);

        let p0 = &projected[0];
        let c0 = p0.center_lb_override.expect("center override");
        let he0 = p0.half_extents_lb_override.expect("he override");
        assert!((c0[0] - (2.0 * (28.0 - 20.0) + 0.5)).abs() < 1.0e-5);
        assert!((c0[1] - (2.0 * (16.0 - 8.0) + 0.5)).abs() < 1.0e-5);
        assert!((c0[2] - (2.0 * (15.0 - 8.0) + 0.5)).abs() < 1.0e-5);
        assert_eq!(he0, [6.0, 8.0, 5.0]);

        // Verify 2-level cascade (lvl0 -> lvl1 -> lvl2)
        let lvl1_cfg = Lbm3dConfig {
            nx: child_dims[0],
            ny: child_dims[1],
            nz: child_dims[2],
            ..parent
        };
        let proj2 = NestedGridSolver::project_porous_zones_to_child(
            &lvl1_cfg,
            [10, 10, 10],
            [24, 24, 24],
            &projected[..1],
        );
        assert_eq!(proj2.len(), 1);
        let c2 = proj2[0].center_lb_override.unwrap();
        assert!((c2[0] - (2.0 * (c0[0] - 10.0) + 0.5)).abs() < 1.0e-5);
        assert_eq!(
            proj2[0].half_extents_lb_override.unwrap(),
            [12.0, 16.0, 10.0]
        );
    }
}
