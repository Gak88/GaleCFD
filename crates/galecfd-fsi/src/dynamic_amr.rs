//! Dynamic Multi-Level `2:1` GPU Adaptive Mesh Refinement (`shaders/amr_transfer.wgsl`).
//!
//! Combines:
//! - Multi-level `2:1` graded AMR brick hierarchy (`3–5` levels, enforcing `|L(a) - L(b)| <= 1`
//!   across every face neighbor for smooth acoustic/viscous transitions),
//! - GPU error-indicator evaluation (`|Q|`, `|grad u|`, `|grad rho|`) every `N` steps driving
//!   automatic dynamic refine / coarsen decisions,
//! - Conservative Dupuis–Chopard (2003) / Rohde (2006) volumetric coarse<->fine LBM population
//!   prolongation & restriction preserving exact mass, momentum, and viscous stress continuity!

use bytemuck::{Pod, Zeroable};
use galecfd_gpu::{GpuContext, GpuError};
#[cfg(not(target_arch = "wasm32"))]
use galecfd_lbm::lbm3d::dispatch_2d_for_wgs;
#[cfg(not(target_arch = "wasm32"))]
use wgpu::util::DeviceExt;

const SHADER_AMR_TRANSFER: &str = include_str!("../../../shaders/amr_transfer.wgsl");

/// Multi-level `2:1` graded AMR brick level map (supports `3–5` refinement levels `0..max_level`).
#[derive(Clone, Debug)]
pub struct DynamicAmrTree {
    pub bx: u32,
    pub by: u32,
    pub max_level: u8,
    /// Current refinement level `[0..=max_level]` per coarse brick (`bx * by`).
    pub levels: Vec<u8>,
    pub refine_threshold: f64,
    pub coarsen_threshold: f64,
}

impl DynamicAmrTree {
    #[must_use]
    pub fn new(
        bx: u32,
        by: u32,
        max_level: u8,
        refine_threshold: f64,
        coarsen_threshold: f64,
    ) -> Self {
        let bx = bx.max(1);
        let by = by.max(1);
        Self {
            bx,
            by,
            max_level: max_level.clamp(1, 5),
            levels: vec![0; (bx * by) as usize],
            refine_threshold: refine_threshold.max(1.0e-6),
            coarsen_threshold: coarsen_threshold.max(0.0).min(refine_threshold * 0.5),
        }
    }

    /// Updates refinement levels from per-brick error scores and enforces strict `2:1` grading
    /// (`|L(a) - L(b)| <= 1` across every 4-connected neighbor) via monotone upward relaxation.
    pub fn adapt_and_enforce_2to1(&mut self, brick_scores: &[f64]) -> (usize, usize) {
        let mut refined = 0usize;
        let mut coarsened = 0usize;
        for (lv, &sc) in self.levels.iter_mut().zip(brick_scores.iter()) {
            if sc >= self.refine_threshold && *lv < self.max_level {
                *lv += 1;
                refined += 1;
            } else if sc <= self.coarsen_threshold && *lv > 0 {
                *lv -= 1;
                coarsened += 1;
            }
        }
        // Iterative 2:1 balance propagation (guaranteed termination in <= max_level passes)
        let bx = self.bx as usize;
        let by = self.by as usize;
        for _ in 0..=self.max_level {
            let mut changed = false;
            for y in 0..by {
                for x in 0..bx {
                    let i = x + bx * y;
                    let mut req = self.levels[i];
                    if x > 0 {
                        req = req.max(self.levels[i - 1].saturating_sub(1));
                    }
                    if x + 1 < bx {
                        req = req.max(self.levels[i + 1].saturating_sub(1));
                    }
                    if y > 0 {
                        req = req.max(self.levels[i - bx].saturating_sub(1));
                    }
                    if y + 1 < by {
                        req = req.max(self.levels[i + bx].saturating_sub(1));
                    }
                    if req > self.levels[i] {
                        self.levels[i] = req;
                        changed = true;
                    }
                }
            }
            if !changed {
                break;
            }
        }
        (refined, coarsened)
    }

    /// Verifies that every adjacent brick pair satisfies the strict `2:1` grading invariant.
    #[must_use]
    pub fn is_2to1_balanced(&self) -> bool {
        let bx = self.bx as usize;
        let by = self.by as usize;
        for y in 0..by {
            for x in 0..bx {
                let l = self.levels[x + bx * y];
                if x + 1 < bx && l.abs_diff(self.levels[x + 1 + bx * y]) > 1 {
                    return false;
                }
                if y + 1 < by && l.abs_diff(self.levels[x + bx * (y + 1)]) > 1 {
                    return false;
                }
            }
        }
        true
    }

    /// Returns the bounding box `(x0, y0, width, height)` in bricks of all bricks at level `>= min_level`.
    #[must_use]
    pub fn refined_bbox(&self, min_level: u8) -> Option<(u32, u32, u32, u32)> {
        let (mut x0, mut y0) = (u32::MAX, u32::MAX);
        let (mut x1, mut y1) = (0u32, 0u32);
        let mut found = false;
        for y in 0..self.by {
            for x in 0..self.bx {
                if self.levels[(x + self.bx * y) as usize] >= min_level {
                    x0 = x0.min(x);
                    y0 = y0.min(y);
                    x1 = x1.max(x);
                    y1 = y1.max(y);
                    found = true;
                }
            }
        }
        if found {
            Some((x0, y0, x1 - x0 + 1, y1 - y0 + 1))
        } else {
            None
        }
    }
}

/// Conservative GPU AMR transfer result & diagnostics.
#[derive(Clone, Copy, Debug, Default)]
pub struct AmrConservationReport {
    pub mass_coarse_before: f64,
    pub mass_fine_prolongated: f64,
    pub mass_coarse_restricted: f64,
    pub momentum_x_before: f64,
    pub momentum_x_restricted: f64,
    pub momentum_y_before: f64,
    pub momentum_y_restricted: f64,
    pub mass_rel_err_pct: f64,
    pub momentum_rel_err_pct: f64,
    pub max_error_indicator: f64,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
struct AmrUniformsRaw {
    c_nx: u32,
    c_ny: u32,
    f_nx: u32,
    f_ny: u32,
    params: [f32; 4],
}

/// Output of a single GPU AMR cycle: `(error_indicators, fine_f, restricted_coarse_f, report)`.
pub type AmrCycleOutput = (Vec<[f32; 4]>, Vec<f32>, Vec<f32>, AmrConservationReport);

/// GPU Dynamic AMR Error-Indicator & Conservative Prolongation/Restriction Engine.
pub struct GpuAmrTransfer {
    #[cfg_attr(target_arch = "wasm32", allow(dead_code))]
    gpu: GpuContext,
    #[cfg_attr(target_arch = "wasm32", allow(dead_code))]
    err_pipe: wgpu::ComputePipeline,
    #[cfg_attr(target_arch = "wasm32", allow(dead_code))]
    prol_pipe: wgpu::ComputePipeline,
    #[cfg_attr(target_arch = "wasm32", allow(dead_code))]
    rest_pipe: wgpu::ComputePipeline,
    #[cfg_attr(target_arch = "wasm32", allow(dead_code))]
    bgl: wgpu::BindGroupLayout,
}

impl GpuAmrTransfer {
    pub fn new(gpu: GpuContext) -> Result<Self, GpuError> {
        let shader = gpu
            .device
            .create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("amr_transfer.wgsl"),
                source: wgpu::ShaderSource::Wgsl(SHADER_AMR_TRANSFER.into()),
            });
        let bgl = gpu
            .device
            .create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("amr-transfer-bgl"),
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
                    wgpu::BindGroupLayoutEntry {
                        binding: 1,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Storage { read_only: true },
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 2,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Storage { read_only: false },
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 3,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Storage { read_only: false },
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 4,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Storage { read_only: true },
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 5,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Storage { read_only: false },
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                ],
            });
        let pl = gpu
            .device
            .create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("amr-transfer-pl"),
                bind_group_layouts: &[&bgl],
                push_constant_ranges: &[],
            });
        let make_pipe = |entry: &str| {
            gpu.device
                .create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                    label: Some(entry),
                    layout: Some(&pl),
                    module: &shader,
                    entry_point: Some(entry),
                    compilation_options: Default::default(),
                    cache: None,
                })
        };
        let err_pipe = make_pipe("compute_error_indicator");
        let prol_pipe = make_pipe("prolongate_c2f");
        let rest_pipe = make_pipe("restrict_f2c");
        Ok(Self {
            gpu,
            err_pipe,
            prol_pipe,
            rest_pipe,
            bgl,
        })
    }

    /// Runs GPU error-indicator (`|Q|`, `|grad u|`, `|grad rho|`), coarse->fine prolongation,
    /// and volumetric fine->coarse restriction on a coarse patch `(x0, y0, sub_cx, sub_cy)`,
    /// returning `(error_indicators, fine_f, restricted_coarse_f, conservation_report)`.
    #[cfg(not(target_arch = "wasm32"))]
    #[allow(clippy::too_many_arguments)]
    pub fn run_cycle_blocking(
        &self,
        c_nx: u32,
        c_ny: u32,
        patch_x0: u32,
        patch_y0: u32,
        patch_w: u32,
        patch_h: u32,
        tau_c: f64,
        coarse_f: &[f32],
        coarse_macro: &[[f32; 4]],
    ) -> Result<AmrCycleOutput, GpuError> {
        let nc = (c_nx as usize) * (c_ny as usize);
        if coarse_f.len() != 9 * nc || coarse_macro.len() != nc {
            return Err(GpuError::Validation(
                "amr input buffer length mismatch".into(),
            ));
        }
        let pw = patch_w.min(c_nx.saturating_sub(patch_x0)).max(1);
        let ph = patch_h.min(c_ny.saturating_sub(patch_y0)).max(1);
        let f_nx = pw * 2;
        let f_ny = ph * 2;
        let nf = (f_nx as usize) * (f_ny as usize);
        // Acoustic diffusive LBM 2:1 scaling: nu_f = 2 * nu_c => tau_f - 0.5 = 2 * (tau_c - 0.5)
        let tau_f = 0.5 + 2.0 * (tau_c - 0.5).max(0.01);

        let uni = AmrUniformsRaw {
            c_nx,
            c_ny,
            f_nx,
            f_ny,
            params: [tau_c as f32, tau_f as f32, patch_x0 as f32, patch_y0 as f32],
        };
        let u_buf = self
            .gpu
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("amr-u"),
                contents: bytemuck::bytes_of(&uni),
                usage: wgpu::BufferUsages::UNIFORM,
            });
        let cf_buf = self
            .gpu
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("amr-cf"),
                contents: bytemuck::cast_slice(coarse_f),
                usage: wgpu::BufferUsages::STORAGE,
            });
        let ff_buf = self
            .gpu
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("amr-ff"),
                contents: bytemuck::cast_slice(&vec![0.0_f32; 9 * nf]),
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            });
        let cout_buf = self
            .gpu
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("amr-cout"),
                contents: bytemuck::cast_slice(coarse_f),
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            });
        let cm_buf = self
            .gpu
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("amr-cm"),
                contents: bytemuck::cast_slice(coarse_macro),
                usage: wgpu::BufferUsages::STORAGE,
            });
        let err_buf = self
            .gpu
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("amr-err"),
                contents: bytemuck::cast_slice(&vec![[0.0_f32; 4]; nc]),
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            });

        let bg = self
            .gpu
            .device
            .create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("amr-bg"),
                layout: &self.bgl,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: u_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: cf_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: ff_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: cout_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: cm_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 5,
                        resource: err_buf.as_entire_binding(),
                    },
                ],
            });

        let st_err = self.gpu.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("amr-st-err"),
            size: (nc * 16) as u64,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let st_ff = self.gpu.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("amr-st-ff"),
            size: (9 * nf * 4) as u64,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let st_cout = self.gpu.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("amr-st-cout"),
            size: (9 * nc * 4) as u64,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let d_c = dispatch_2d_for_wgs((nc as u32).div_ceil(64));
        let d_f = dispatch_2d_for_wgs((nf as u32).div_ceil(64));
        let d_sub = dispatch_2d_for_wgs((pw * ph).div_ceil(64));

        let mut enc = self
            .gpu
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("amr-cycle"),
            });
        {
            let mut cp = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("amr-err"),
                timestamp_writes: None,
            });
            cp.set_pipeline(&self.err_pipe);
            cp.set_bind_group(0, &bg, &[]);
            cp.dispatch_workgroups(d_c.0, d_c.1, 1);
        }
        {
            let mut cp = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("amr-prol"),
                timestamp_writes: None,
            });
            cp.set_pipeline(&self.prol_pipe);
            cp.set_bind_group(0, &bg, &[]);
            cp.dispatch_workgroups(d_f.0, d_f.1, 1);
        }
        {
            let mut cp = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("amr-rest"),
                timestamp_writes: None,
            });
            cp.set_pipeline(&self.rest_pipe);
            cp.set_bind_group(0, &bg, &[]);
            cp.dispatch_workgroups(d_sub.0, d_sub.1, 1);
        }
        enc.copy_buffer_to_buffer(&err_buf, 0, &st_err, 0, (nc * 16) as u64);
        enc.copy_buffer_to_buffer(&ff_buf, 0, &st_ff, 0, (9 * nf * 4) as u64);
        enc.copy_buffer_to_buffer(&cout_buf, 0, &st_cout, 0, (9 * nc * 4) as u64);
        self.gpu.queue.submit(Some(enc.finish()));

        let err_vec: Vec<[f32; 4]> = self.gpu.read_buffer_blocking(&st_err, nc)?;
        let fine_f: Vec<f32> = self.gpu.read_buffer_blocking(&st_ff, 9 * nf)?;
        let coarse_out: Vec<f32> = self.gpu.read_buffer_blocking(&st_cout, 9 * nc)?;

        // Compute exact conservation integrals over the refined patch!
        const EX: [f64; 9] = [0.0, 1.0, 0.0, -1.0, 0.0, 1.0, -1.0, -1.0, 1.0];
        const EY: [f64; 9] = [0.0, 0.0, 1.0, 0.0, -1.0, 1.0, 1.0, -1.0, -1.0];
        let (mut m_before, mut px_before, mut py_before) = (0.0, 0.0, 0.0);
        let (mut m_after, mut px_after, mut py_after) = (0.0, 0.0, 0.0);
        for ly in 0..ph {
            for lx in 0..pw {
                let ci = ((patch_x0 + lx) + c_nx * (patch_y0 + ly)) as usize;
                for q in 0..9 {
                    let v0 = f64::from(coarse_f[q * nc + ci]);
                    let v1 = f64::from(coarse_out[q * nc + ci]);
                    m_before += v0;
                    px_before += EX[q] * v0;
                    py_before += EY[q] * v0;
                    m_after += v1;
                    px_after += EX[q] * v1;
                    py_after += EY[q] * v1;
                }
            }
        }
        let mut m_fine = 0.0;
        for fi in 0..nf {
            for q in 0..9 {
                m_fine += 0.25 * f64::from(fine_f[q * nf + fi]);
            }
        }
        let max_ind = err_vec
            .iter()
            .map(|v| f64::from(v[3]))
            .fold(0.0_f64, f64::max);
        let mass_rel_err_pct = ((m_after - m_before) / m_before.abs().max(1.0e-12)).abs() * 100.0;
        let p_mag = px_before.hypot(py_before).max(1.0e-9);
        let momentum_rel_err_pct =
            ((px_after - px_before).hypot(py_after - py_before) / p_mag) * 100.0;

        let report = AmrConservationReport {
            mass_coarse_before: m_before,
            mass_fine_prolongated: m_fine,
            mass_coarse_restricted: m_after,
            momentum_x_before: px_before,
            momentum_x_restricted: px_after,
            momentum_y_before: py_before,
            momentum_y_restricted: py_after,
            mass_rel_err_pct,
            momentum_rel_err_pct,
            max_error_indicator: max_ind,
        };
        Ok((err_vec, fine_f, coarse_out, report))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn amr_tree_enforces_2to1_grading_across_5_levels() {
        let mut tree = DynamicAmrTree::new(16, 16, 4, 0.2, 0.05);
        let mut scores = vec![0.0; 16 * 16];
        scores[8 + 16 * 8] = 1.0;
        for _ in 0..5 {
            tree.adapt_and_enforce_2to1(&scores);
            assert!(tree.is_2to1_balanced());
        }
        assert_eq!(tree.levels[8 + 16 * 8], 4);
        assert!(tree.levels[7 + 16 * 8] >= 3);
        assert!(tree.levels[6 + 16 * 8] >= 2);
        assert!(tree.levels[5 + 16 * 8] >= 1);
        assert!(tree.refined_bbox(1).is_some());
    }
}
