//! Parametric / AoA Polar Sweep Engine with convergence auto-stop, crash-safe incremental
//! CSV persistence, and warm-start macroscopic field transfer (`2-3x` faster polar sweeps).

#[cfg(not(target_arch = "wasm32"))]
use crate::analytics::analyze_time_series;
#[cfg(not(target_arch = "wasm32"))]
use galecfd_gpu::{GpuContext, GpuError};
use galecfd_lbm::ForceSample;
#[cfg(not(target_arch = "wasm32"))]
use galecfd_lbm::{Lbm3dConfig, Lbm3dSolver};
use std::fmt::Write as _;
#[cfg(not(target_arch = "wasm32"))]
use web_time::Instant;

/// Auto-stop stationarity parameters for each sweep point.
#[derive(Clone, Copy, Debug)]
pub struct SweepStopCriteria {
    /// Minimum warmup steps executed before convergence polling begins (cold start).
    pub min_cold_steps: u32,
    /// Minimum warmup steps executed before convergence polling begins (warm start).
    pub min_warm_steps: u32,
    /// Hard upper step budget per sweep point.
    pub max_steps: u32,
    /// Steps between consecutive force samples during convergence monitoring.
    pub sample_stride: u32,
    /// Number of trailing samples evaluated for stationarity.
    pub tail_window_samples: usize,
    /// Maximum allowed half-window drift `[%]` on `Cl` and `Cd` to declare convergence.
    pub max_drift_pct: f64,
    /// Maximum allowed tail coefficient of variation `[%]` on `Cd` to declare convergence.
    pub max_cov_pct: f64,
}

impl Default for SweepStopCriteria {
    fn default() -> Self {
        Self {
            min_cold_steps: 1_200,
            min_warm_steps: 350,
            max_steps: 4_000,
            sample_stride: 40,
            tail_window_samples: 10,
            max_drift_pct: 1.5,
            max_cov_pct: 2.5,
        }
    }
}

/// Completed result for a single parameter point in a polar/parametric sweep.
#[derive(Clone, Debug)]
pub struct SweepPointResult {
    pub param_name: String,
    pub param_value: f64,
    pub warm_started: bool,
    pub steps_executed: u32,
    pub wall_time_s: f64,
    pub converged: bool,
    pub cl_mean: f64,
    pub cl_std: f64,
    pub cd_mean: f64,
    pub cd_std: f64,
    pub cm_z_mean: f64,
    pub l_over_d: f64,
    pub x_cp_lb: Option<f64>,
    pub last_sample: ForceSample,
}

/// Aggregate polar sweep output including CSV table.
#[derive(Clone, Debug, Default)]
pub struct SweepResult {
    pub points: Vec<SweepPointResult>,
    pub total_steps: u64,
    pub total_wall_time_s: f64,
    pub csv: String,
}

/// Formats completed sweep points into a portable CSV table (suitable for incremental checkpointing).
#[must_use]
pub fn sweep_points_to_csv(points: &[SweepPointResult]) -> String {
    let mut out = String::from(
        "param_name,param_value,warm_started,steps,wall_time_s,converged,cl_mean,cl_std,cd_mean,cd_std,cm_z_mean,l_over_d,x_cp_lb\n",
    );
    for p in points {
        let _ = writeln!(
            out,
            "{},{:.4},{},{},{:.4},{},{:.6},{:.6},{:.6},{:.6},{:.6},{:.5},{}",
            p.param_name,
            p.param_value,
            p.warm_started,
            p.steps_executed,
            p.wall_time_s,
            p.converged,
            p.cl_mean,
            p.cl_std,
            p.cd_mean,
            p.cd_std,
            p.cm_z_mean,
            p.l_over_d,
            p.x_cp_lb.map_or_else(String::new, |v| format!("{v:.4}"))
        );
    }
    out
}

/// Prepares a warm-start `(rho, vel)` field for a new body SDF from the previously converged
/// macroscopic field:
/// - Solid voxels (`new_sdf < 0`) are reset to `(1.0, [0, 0, 0])`.
/// - Freshly exposed fluid voxels (`prev_sdf < 0 && new_sdf >= 0`) are smoothly extrapolated
///   from neighboring valid fluid voxels (3 Jacobi passes) to avoid zero-velocity acoustic shocks.
/// - Near-wall fluid voxels (`0 <= new_sdf < 1.5`) are gently tapered for smooth Bouzidi startup.
#[must_use]
pub fn project_warm_start_field(
    prev_macro: &[[f32; 4]],
    prev_sdf: &[f32],
    new_sdf: &[f32],
    dims: [u32; 3],
) -> (Vec<f32>, Vec<[f32; 3]>) {
    let [nx, ny, nz] = dims;
    let n = (nx as usize) * (ny as usize) * (nz as usize);
    let mut rho = vec![1.0_f32; n];
    let mut vel = vec![[0.0_f32; 3]; n];
    let mut valid = vec![false; n];

    for i in 0..n
        .min(prev_macro.len())
        .min(prev_sdf.len())
        .min(new_sdf.len())
    {
        let m = prev_macro[i];
        if new_sdf[i] >= 0.0 && prev_sdf[i] >= 0.0 && m.iter().all(|v| v.is_finite()) && m[3] > 0.1
        {
            rho[i] = 1.0 + (m[3] - 1.0).clamp(-0.08, 0.08);
            vel[i] = [m[0], m[1], m[2]];
            valid[i] = true;
        }
    }

    // 3 passes of 6-neighbor extrapolation into freshly uncovered fluid cells (`prev_sdf < 0 && new_sdf >= 0`)
    let nxi = nx as i32;
    let nyi = ny as i32;
    let nzi = nz as i32;
    let offsets = [
        [1, 0, 0],
        [-1, 0, 0],
        [0, 1, 0],
        [0, -1, 0],
        [0, 0, 1],
        [0, 0, -1],
    ];
    for _ in 0..3 {
        let rho_src = rho.clone();
        let vel_src = vel.clone();
        let valid_src = valid.clone();
        for z in 0..nzi {
            for y in 0..nyi {
                for x in 0..nxi {
                    let idx = (x as u32 + nx * (y as u32 + ny * z as u32)) as usize;
                    if valid_src[idx] || idx >= new_sdf.len() || new_sdf[idx] < 0.0 {
                        continue;
                    }
                    let mut r_sum = 0.0_f32;
                    let mut u_sum = [0.0_f32; 3];
                    let mut cnt = 0_u32;
                    for [ox, oy, oz] in offsets {
                        let ax = x + ox;
                        let ay = y + oy;
                        let az = (z + oz).rem_euclid(nzi);
                        if ax < 0 || ax >= nxi || ay < 0 || ay >= nyi {
                            continue;
                        }
                        let nb = (ax as u32 + nx * (ay as u32 + ny * az as u32)) as usize;
                        if valid_src[nb] {
                            r_sum += rho_src[nb];
                            u_sum[0] += vel_src[nb][0];
                            u_sum[1] += vel_src[nb][1];
                            u_sum[2] += vel_src[nb][2];
                            cnt += 1;
                        }
                    }
                    if cnt > 0 {
                        let inv = 1.0 / (cnt as f32);
                        rho[idx] = r_sum * inv;
                        vel[idx] = [u_sum[0] * inv, u_sum[1] * inv, u_sum[2] * inv];
                        valid[idx] = true;
                    }
                }
            }
        }
    }

    // Smooth no-slip velocity taper within 1 voxel of the rotated wall while preserving wall pressure
    // (Neumann dp/dn = 0 at solid boundary — tapering rho toward 1.0 would launch a spurious pressure wave).
    for i in 0..n.min(new_sdf.len()) {
        let d = new_sdf[i];
        if d < 0.0 {
            rho[i] = 1.0;
            vel[i] = [0.0, 0.0, 0.0];
        } else if d < 1.0 {
            let t = d.clamp(0.0, 1.0);
            vel[i] = [vel[i][0] * t, vel[i][1] * t, vel[i][2] * t];
        }
    }
    (rho, vel)
}

/// Runs a GPU parametric sweep over `param_values` (e.g. angles of attack `[0.0, 2.0, 4.0, 6.0]`),
/// invoking `build_case(param_value)` to construct `(Lbm3dConfig, sdf)` for each point.
/// When `warm_start` is enabled, each point `k > 0` inherits the projected converged macroscopic field
/// from point `k - 1` via `set_initial_fields`. If `checkpoint_cb` is provided, it receives the
/// updated CSV string after every completed sweep point.
#[cfg(not(target_arch = "wasm32"))]
pub fn run_parametric_sweep<F, C>(
    gpu: &GpuContext,
    param_name: &str,
    param_values: &[f64],
    criteria: SweepStopCriteria,
    warm_start: bool,
    mut build_case: F,
    mut checkpoint_cb: Option<C>,
) -> Result<SweepResult, GpuError>
where
    F: FnMut(f64) -> (Lbm3dConfig, Vec<f32>),
    C: FnMut(&str),
{
    let t_total = Instant::now();
    let mut points = Vec::with_capacity(param_values.len());
    let mut total_steps = 0_u64;
    struct PrevWarmState {
        macro_field: Vec<[f32; 4]>,
        sdf: Vec<f32>,
        dims: [u32; 3],
    }
    let mut prev_state: Option<PrevWarmState> = None;

    for &val in param_values {
        let t_pt = Instant::now();
        let (cfg, sdf) = build_case(val);
        let dims = [cfg.nx, cfg.ny, cfg.nz];
        let mut solver = Lbm3dSolver::new(gpu.clone(), cfg, &sdf)?;

        let mut did_warm = false;
        if warm_start {
            if let Some(ref ps) = prev_state {
                if ps.dims == dims && ps.macro_field.len() == sdf.len() {
                    let (rho_ws, vel_ws) =
                        project_warm_start_field(&ps.macro_field, &ps.sdf, &sdf, dims);
                    solver.set_initial_fields(&rho_ws, &vel_ws)?;
                    did_warm = true;
                }
            }
        }

        let warmup = if did_warm {
            criteria.min_warm_steps
        } else {
            criteria.min_cold_steps
        }
        .min(criteria.max_steps);
        if warmup > 0 {
            solver.step_batch(warmup, false)?;
        }
        let mut steps_done = warmup;
        let stride = criteria.sample_stride.max(10);
        let tail_n = criteria.tail_window_samples.max(4);
        let mut hist_cl: Vec<(f64, f64)> = Vec::new();
        let mut hist_cd: Vec<(f64, f64)> = Vec::new();
        let mut hist_cmz: Vec<f64> = Vec::new();
        let mut last_sample = solver.step_and_sample_force(stride)?;
        steps_done += stride;
        hist_cl.push((steps_done as f64, last_sample.cl));
        hist_cd.push((steps_done as f64, last_sample.cd));
        hist_cmz.push(last_sample.cm_z);

        let mut converged = false;
        while steps_done < criteria.max_steps {
            let chunk = stride.min(criteria.max_steps - steps_done);
            last_sample = solver.step_and_sample_force(chunk)?;
            steps_done += chunk;
            if last_sample.bad_cells > 0 {
                return Err(GpuError::Validation(format!(
                    "Sweep point {param_name}={val} produced {} NaN/bad cells",
                    last_sample.bad_cells
                )));
            }
            hist_cl.push((steps_done as f64, last_sample.cl));
            hist_cd.push((steps_done as f64, last_sample.cd));
            hist_cmz.push(last_sample.cm_z);

            if hist_cd.len() >= tail_n {
                let start_idx = hist_cd.len() - tail_n;
                let t0 = hist_cd[start_idx].0;
                let t1 = hist_cd.last().map_or(t0, |p| p.0);
                let st_cd = analyze_time_series(
                    &hist_cd[start_idx..],
                    t0,
                    t1,
                    criteria.max_drift_pct,
                    criteria.max_cov_pct,
                );
                let st_cl = analyze_time_series(
                    &hist_cl[start_idx..],
                    t0,
                    t1,
                    criteria.max_drift_pct,
                    criteria.max_cov_pct * 2.0,
                );
                // When |Cl| is very near zero (symmetric 0 deg), check absolute Cl drift < 0.01 instead of relative %
                let cl_ok = if st_cl.mean.abs() < 0.05 {
                    st_cl.std_dev < 0.01
                } else {
                    st_cl.is_stationary
                };
                if st_cd.is_stationary && cl_ok {
                    converged = true;
                    break;
                }
            }
        }

        let tail_start = hist_cd.len().saturating_sub(tail_n);
        let t0 = hist_cd[tail_start].0;
        let t1 = hist_cd.last().map_or(t0, |p| p.0);
        let st_cd = analyze_time_series(&hist_cd[tail_start..], t0, t1, 100.0, 100.0);
        let st_cl = analyze_time_series(&hist_cl[tail_start..], t0, t1, 100.0, 100.0);
        let cm_tail = &hist_cmz[tail_start..];
        let cm_z_mean = cm_tail.iter().sum::<f64>() / (cm_tail.len().max(1) as f64);
        let l_over_d = if st_cd.mean.abs() > 1.0e-6 {
            st_cl.mean / st_cd.mean
        } else {
            0.0
        };

        if warm_start {
            prev_state = Some(PrevWarmState {
                macro_field: solver.read_macro_field()?,
                sdf,
                dims,
            });
        }

        total_steps += u64::from(steps_done);
        points.push(SweepPointResult {
            param_name: param_name.to_string(),
            param_value: val,
            warm_started: did_warm,
            steps_executed: steps_done,
            wall_time_s: t_pt.elapsed().as_secs_f64(),
            converged,
            cl_mean: st_cl.mean,
            cl_std: st_cl.std_dev,
            cd_mean: st_cd.mean,
            cd_std: st_cd.std_dev,
            cm_z_mean,
            l_over_d,
            x_cp_lb: last_sample.x_cp_lb,
            last_sample,
        });

        if let Some(cb) = checkpoint_cb.as_mut() {
            let csv_now = sweep_points_to_csv(&points);
            cb(&csv_now);
        }
    }

    let csv = sweep_points_to_csv(&points);
    Ok(SweepResult {
        points,
        total_steps,
        total_wall_time_s: t_total.elapsed().as_secs_f64(),
        csv,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn warm_start_projection_zeros_solid_and_extrapolates_fresh_fluid() {
        let prev = vec![
            [0.0, 0.0, 0.0, 1.0],
            [0.0, 0.0, 0.0, 1.0],
            [0.06, 0.01, 0.0, 1.02],
            [0.06, 0.01, 0.0, 1.02],
        ];
        let prev_sdf = vec![-1.0, -0.5, 1.5, 3.0];
        // Cell 1 was solid in prev_sdf and is fresh fluid (d=0.5) in new_sdf -> extrapolated from cell 2 and velocity tapered by 0.5
        let new_sdf = vec![-1.0, 0.5, 2.0, 3.5];
        let (rho, vel) = project_warm_start_field(&prev, &prev_sdf, &new_sdf, [4, 1, 1]);
        assert_eq!(rho[0], 1.0);
        assert_eq!(vel[0], [0.0, 0.0, 0.0]);
        assert!((vel[1][0] - 0.03).abs() < 1.0e-6);
        assert!((rho[1] - 1.02).abs() < 1.0e-6);
        assert!((vel[2][0] - 0.06).abs() < 1.0e-6);
        assert!((rho[3] - 1.02).abs() < 1.0e-6);
    }
}
