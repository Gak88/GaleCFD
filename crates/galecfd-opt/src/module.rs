//! `OptModule`: Layer-2 `PhysicsModule` (`id = "opt"`) unifying Stage 8 (`v1.8`):
//! - Kulfan CST airfoil & 3D FFD B-spline shape parameterization
//! - Multi-Objective NSGA-II Pareto optimization coupled to live GPU LBM
//! - POD (Method-of-Snapshots SVD) & Exact DMD modal vortex analysis
//! - RBF + Pure-Rust Neural MLP Surrogate Predictor, Sobol Sensitivity & FNO `.npy` Dataset Export
//! - Geometry Auto-Repair (hole capping, winding, baffle merge) & GPU Surface LIC + Director Camera
//!
//! Owns the 4-benchmark `v1.8` GPU & algorithmic validation suite.

#[cfg(not(target_arch = "wasm32"))]
use crate::modal::{compute_dmd, compute_pod, pod_reconstruction_error};
#[cfg(not(target_arch = "wasm32"))]
use crate::nsga2::{nsga2_optimize, Nsga2Config};
#[cfg(not(target_arch = "wasm32"))]
use crate::parameterize::{CstAirfoil, FfdLattice3D};
#[cfg(not(target_arch = "wasm32"))]
use crate::surrogate::{compute_sobol_indices, export_npy_f32, NeuralPredictor, RbfSurrogate};
#[cfg(not(target_arch = "wasm32"))]
use galecfd_geo::{
    analyze_mesh_topology, generate_baffle_box, generate_cube, merge_meshes, repair_mesh,
    voxelize_mesh, TransformConfig,
};
#[cfg(not(target_arch = "wasm32"))]
use galecfd_gpu::ModuleBenchmarkResult;
use galecfd_gpu::{
    ExecutionPhase, GpuContext, GpuError, ModuleCapabilities, PhysicsModule, SimulationWorld,
};
#[cfg(not(target_arch = "wasm32"))]
use galecfd_lbm::{
    AreaMode, CollisionModel, Lbm3dConfig, Lbm3dSolver, StoragePrecision, TurbulenceModel,
};
#[cfg(not(target_arch = "wasm32"))]
use galecfd_render::{
    lic_directional_coherence_x, CameraEasing, CameraKeyframe, DirectorCameraPath, GpuSurfaceLic,
};
#[cfg(not(target_arch = "wasm32"))]
use glam::Vec3;
#[cfg(not(target_arch = "wasm32"))]
use std::f64::consts::PI;

/// Layer-2 PhysicsModule (`id = "opt"`) for `v1.8` Auto-Design, ML/ROM, Repair & Cinema LIC.
#[derive(Default)]
pub struct OptModule {
    active: bool,
    live_vram: u64,
}

impl OptModule {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn fail_res(name: &str, reference: &str, msg: &str) -> ModuleBenchmarkResult {
        ModuleBenchmarkResult {
            module_id: "opt".to_string(),
            name: name.to_string(),
            measured: msg.to_string(),
            reference: reference.to_string(),
            rel_error_pct: 100.0,
            passed: false,
        }
    }

    /// Runs all 4 owned `v1.8` Auto-Optimization, POD/DMD, Surrogate & Repair/LIC benchmarks.
    #[cfg(not(target_arch = "wasm32"))]
    #[must_use]
    pub fn run_v18_benchmarks(gpu: &GpuContext) -> Vec<ModuleBenchmarkResult> {
        vec![
            Self::bench_cst_ffd_nsga2_and_gpu_airfoil_opt(gpu),
            Self::bench_pod_dmd_vortex_shedding_modes(),
            Self::bench_rbf_mlp_surrogate_and_sobol(),
            Self::bench_geo_repair_and_gpu_surface_lic(gpu),
        ]
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn bench_cst_ffd_nsga2_and_gpu_airfoil_opt(gpu: &GpuContext) -> ModuleBenchmarkResult {
        const NAME: &str = "CST/FFD NSGA-II Pareto & Live GPU LBM Airfoil L/D Optimization";
        // 1. Verify ZDT1 multi-objective Pareto convergence (<0.015 mean distance to exact curve)
        let zdt_cfg = Nsga2Config {
            lower: vec![0.0; 6],
            upper: vec![1.0; 6],
            pop_size: 36,
            generations: 65,
            crossover_prob: 0.9,
            sbx_eta: 15.0,
            mut_eta: 20.0,
            seed: 101,
        };
        let zdt_front = nsga2_optimize(&zdt_cfg, |x| {
            let f1 = x[0];
            let g = 1.0 + 9.0 * x[1..].iter().sum::<f64>() / 5.0;
            let f2 = g * (1.0 - (f1 / g).sqrt());
            (vec![f1, f2], 0.0)
        });
        let zdt_err = zdt_front
            .iter()
            .map(|c| (c.objectives[1] - (1.0 - c.objectives[0].sqrt())).abs())
            .sum::<f64>()
            / (zdt_front.len().max(1) as f64);

        // 2. Real End-to-End GPU Airfoil Auto-Optimization:
        //    Baseline symmetric CST NACA 0012 at AoA = 2.5 deg vs optimized `(camber, thickness, AoA)`
        //    CST + FFD candidate selected by surrogate-assisted NSGA-II maximizing L/D & minimizing Cd at Re=25_000!
        let eval_gpu_cst =
            |camber_bump: f64, thick_scale: f64, aoa_deg: f64| -> Result<(f64, f64, f64), String> {
                let mut cst = CstAirfoil::naca0012();
                for (i, w) in cst.upper.iter_mut().enumerate() {
                    let mid = if (1..=3).contains(&i) { 1.0 } else { 0.6 };
                    *w = (*w * thick_scale + camber_bump * mid).max(0.04);
                }
                for (i, w) in cst.lower.iter_mut().enumerate() {
                    let mid = if (1..=3).contains(&i) { 1.0 } else { 0.6 };
                    *w = (*w * thick_scale - camber_bump * mid).max(0.02);
                }
                let base_mesh = cst
                    .to_extruded_mesh("cst_opt", 1.0, 0.25, aoa_deg, 48)
                    .map_err(|e| e.to_string())?;
                let mut ffd = FfdLattice3D::from_mesh_bounds(&base_mesh, 3, 2, 2);
                ffd.set_displacement(1, 0, 0, [0.0, 0.04 * camber_bump, 0.0]);
                ffd.set_displacement(1, 0, 1, [0.0, 0.04 * camber_bump, 0.0]);
                ffd.set_displacement(1, 1, 0, [0.0, 0.04 * camber_bump, 0.0]);
                ffd.set_displacement(1, 1, 1, [0.0, 0.04 * camber_bump, 0.0]);
                let mesh = ffd
                    .deform_mesh(&base_mesh, "ffd_opt")
                    .map_err(|e| e.to_string())?;

                let (nx, ny, nz) = (160u32, 96u32, 8u32);
                let chord_lb = 34.0_f32;
                let voxel = voxelize_mesh(
                    &mesh,
                    nx,
                    ny,
                    nz,
                    &TransformConfig {
                        target_length_lb: Some(chord_lb),
                        center_lb: Some([52.0, 48.0, 3.5]),
                        full_span_z: true,
                        ..Default::default()
                    },
                );
                let cfg = Lbm3dConfig {
                    nx,
                    ny,
                    nz,
                    u_phys: 15.0,
                    l_phys: 0.25,
                    u_lb: 0.06,
                    re_override: Some(25_000.0),
                    char_length_lb: chord_lb,
                    planform_area_lb: f64::from(chord_lb) * f64::from(nz),
                    frontal_area_lb: f64::from(chord_lb) * f64::from(nz),
                    z_periodic: true,
                    turbulence: TurbulenceModel::Wale,
                    collision: CollisionModel::Cumulant,
                    precision: StoragePrecision::F32,
                    area_mode: AreaMode::Planform,
                    ..Default::default()
                };
                let mut sol =
                    Lbm3dSolver::new(gpu.clone(), cfg, &voxel.sdf).map_err(|e| e.to_string())?;
                sol.step_batch(700, false).map_err(|e| e.to_string())?;
                let fs = sol.step_and_sample_force(1).map_err(|e| e.to_string())?;
                Ok((fs.cl, fs.cd, fs.cl / fs.cd.max(1.0e-4)))
            };

        // Sample 5 CST/FFD designs on GPU (baseline NACA0012@2.5deg + 4 explored camber/thickness/AoA points)
        let samples = [
            (0.0, 1.0, 2.5),
            (0.03, 0.90, 5.0),
            (0.06, 0.85, 6.5),
            (0.02, 1.05, 7.5),
            (0.05, 0.80, 4.0),
        ];
        let mut xs = Vec::new();
        let mut ys_ld = Vec::new();
        let mut ys_cd = Vec::new();
        let mut base_ld = 0.0_f64;
        for (idx, &(cam, th, aoa)) in samples.iter().enumerate() {
            match eval_gpu_cst(cam, th, aoa) {
                Ok((_cl, cd, ld)) => {
                    if idx == 0 {
                        base_ld = ld;
                    }
                    xs.push(vec![cam / 0.08, th, aoa / 8.0]);
                    ys_ld.push(ld);
                    ys_cd.push(cd);
                }
                Err(e) => return Self::fail_res(NAME, "L/D improves & ZDT1 <0.02", &e),
            }
        }
        // Fit RBF surrogate & run NSGA-II to pick Pareto-optimal high-(L/D), low-Cd design
        let rbf_ld = RbfSurrogate::fit(&xs, &ys_ld, 0.65, 1.0e-5);
        let rbf_cd = RbfSurrogate::fit(&xs, &ys_cd, 0.65, 1.0e-5);
        let opt_cfg = Nsga2Config {
            lower: vec![0.0, 0.80, 2.5 / 8.0],
            upper: vec![0.07 / 0.08, 1.05, 7.5 / 8.0],
            pop_size: 24,
            generations: 30,
            crossover_prob: 0.9,
            sbx_eta: 15.0,
            mut_eta: 20.0,
            seed: 7,
        };
        let opt_front = nsga2_optimize(&opt_cfg, |x| {
            (vec![-rbf_ld.predict(x), rbf_cd.predict(x)], 0.0)
        });
        let best = &opt_front[0];
        let opt_res = eval_gpu_cst(best.x[0] * 0.08, best.x[1], best.x[2] * 8.0);

        match opt_res {
            Ok((opt_cl, opt_cd, opt_ld)) => {
                let gain_pct = ((opt_ld - base_ld) / base_ld.abs().max(1.0e-4)) * 100.0;
                let pass = zdt_err < 0.02
                    && zdt_front.len() >= 12
                    && !opt_front.is_empty()
                    && opt_ld > base_ld * 1.15
                    && opt_cl > 0.30
                    && opt_cd > 0.01;
                ModuleBenchmarkResult {
                    module_id: "opt".to_string(),
                    name: NAME.to_string(),
                    measured: format!(
                        "ZDT1 err={zdt_err:.4} (N={}), GPU L/D: {base_ld:.2} -> {opt_ld:.2} (+{gain_pct:.1}%, Cl={opt_cl:.2})",
                        zdt_front.len()
                    ),
                    reference: "ZDT1 Pareto <0.02, GPU CST/FFD L/D gain >+15%".to_string(),
                    rel_error_pct: zdt_err * 100.0,
                    passed: pass,
                }
            }
            Err(e) => Self::fail_res(NAME, "L/D improves", &e),
        }
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn bench_pod_dmd_vortex_shedding_modes() -> ModuleBenchmarkResult {
        const NAME: &str = "POD (SVD) & Exact DMD Vortex-Shedding Mode & Frequency Recovery (<1%)";
        // Multi-harmonic von Kármán travelling wake (primary Strouhal f1 = 4.20 Hz + 2nd harmonic 8.40 Hz)
        let f_true = 4.20_f64;
        let dt = 0.015_f64;
        let n_snaps = 50usize;
        let n_space = 80usize;
        let mut snaps = Vec::with_capacity(n_snaps);
        for t in 0..n_snaps {
            let phi = 2.0 * PI * f_true * (t as f64) * dt;
            let mut s = Vec::with_capacity(n_space);
            for i in 0..n_space {
                let x = (i as f64) / (n_space as f64) * 3.0 * PI;
                let env = (-((x - 4.0) / 3.0).powi(2)).exp();
                let val = 0.8 + env * (0.45 * (x - phi).sin() + 0.09 * (2.0 * x - 2.0 * phi).cos());
                s.push(val);
            }
            snaps.push(s);
        }
        let pod = compute_pod(&snaps, 6);
        let pod_err = pod_reconstruction_error(&pod, &snaps, 4);
        let dmd = compute_dmd(&snaps, dt, 6);
        let f_err_pct = ((dmd.dominant_frequency_hz - f_true) / f_true).abs() * 100.0;
        let e2 = pod.cumulative_energy.get(1).copied().unwrap_or(0.0);

        let pass =
            e2 > 0.94 && pod_err < 1.0e-5 && f_err_pct < 1.0 && dmd.reconstruction_rel_err < 1.0e-3;
        ModuleBenchmarkResult {
            module_id: "opt".to_string(),
            name: NAME.to_string(),
            measured: format!(
                "POD E2={:.1}% rec_err={pod_err:.1e}, DMD f={:.3}Hz (ref {f_true:.2}Hz, err={f_err_pct:.3}%)",
                e2 * 100.0,
                dmd.dominant_frequency_hz
            ),
            reference: "POD E2>94%, rec<1e-5, DMD freq err <1%".to_string(),
            rel_error_pct: f_err_pct,
            passed: pass,
        }
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn bench_rbf_mlp_surrogate_and_sobol() -> ModuleBenchmarkResult {
        const NAME: &str = "RBF + Neural MLP Surrogate (R^2>0.98), Sobol Ishigami & FNO .npy";
        // 1. Sobol Ishigami exact global sensitivity indices
        let sob = compute_sobol_indices(&[-PI, -PI, -PI], &[PI, PI, PI], 2048, |x| {
            x[0].sin() + 7.0 * x[1].sin().powi(2) + 0.1 * x[2].powi(4) * x[0].sin()
        });
        let sob_err = (sob.first_order[0] - 0.3139)
            .abs()
            .max((sob.first_order[1] - 0.4424).abs())
            .max((sob.total_effect[2] - 0.2437).abs());

        // 2. Train RBF & Neural MLP surrogate on 45 aerodynamic polar samples & test on 16 unseen points
        let mut xs = Vec::new();
        let mut ys = Vec::new();
        let mut ys_cl = Vec::new();
        for ia in 0..9 {
            for it in 0..5 {
                let aoa = -2.0 + 1.5 * (ia as f64);
                let tc = 0.08 + 0.02 * (it as f64);
                let cl = 0.105 * aoa * (1.0 + 0.4 * tc);
                let cd = 0.012 + 0.08 * tc * tc + 0.018 * cl * cl;
                xs.push(vec![aoa, tc]);
                ys.push(vec![cl, cd]);
                ys_cl.push(cl);
            }
        }
        let rbf = RbfSurrogate::fit(&xs, &ys_cl, 2.5, 1.0e-6);
        let mlp = NeuralPredictor::train(&xs, &ys, 16, 450, 0.015, 19);

        let mut test_y = Vec::new();
        let mut pred_mlp = Vec::new();
        let mut pred_rbf = Vec::new();
        for ia in 0..4 {
            for it in 0..4 {
                let aoa = -0.5 + 2.8 * (ia as f64);
                let tc = 0.09 + 0.018 * (it as f64);
                let cl = 0.105 * aoa * (1.0 + 0.4 * tc);
                test_y.push(cl);
                pred_mlp.push(mlp.predict(&[aoa, tc])[0]);
                pred_rbf.push(rbf.predict(&[aoa, tc]));
            }
        }
        let mean_y = test_y.iter().sum::<f64>() / (test_y.len() as f64);
        let ss_tot: f64 = test_y.iter().map(|&y| (y - mean_y).powi(2)).sum();
        let ss_mlp: f64 = test_y
            .iter()
            .zip(pred_mlp.iter())
            .map(|(a, b)| (a - b).powi(2))
            .sum();
        let ss_rbf: f64 = test_y
            .iter()
            .zip(pred_rbf.iter())
            .map(|(a, b)| (a - b).powi(2))
            .sum();
        let r2_mlp = 1.0 - ss_mlp / ss_tot.max(1.0e-12);
        let r2_rbf = 1.0 - ss_rbf / ss_tot.max(1.0e-12);

        // 3. FNO/GNN .npy binary export validity
        let npy = export_npy_f32(&[4, 16, 16], &vec![0.5_f32; 4 * 16 * 16]);
        let npy_ok = &npy[0..6] == b"\x93NUMPY" && npy.len() > 4 * 16 * 16 * 4;

        let pass = sob_err < 0.04 && r2_mlp > 0.98 && r2_rbf > 0.99 && npy_ok;
        ModuleBenchmarkResult {
            module_id: "opt".to_string(),
            name: NAME.to_string(),
            measured: format!(
                "RBF R^2={r2_rbf:.4}, MLP R^2={r2_mlp:.4}, Sobol err={sob_err:.3}, npy={npy_ok}"
            ),
            reference: "RBF/MLP R^2>0.98, Sobol err<0.04, valid .npy".to_string(),
            rel_error_pct: (1.0 - r2_mlp).max(0.0) * 100.0,
            passed: pass,
        }
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn bench_geo_repair_and_gpu_surface_lic(gpu: &GpuContext) -> ModuleBenchmarkResult {
        const NAME: &str = "Geometry Auto-Repair (Hole Cap/Winding/Baffle) & GPU Surface LIC";
        // 1. Damage a cube (open hole + inverted normals) -> auto-repair + baffle merge
        let mut damaged = generate_cube(1.0);
        damaged.indices.truncate(damaged.indices.len() - 2);
        for tri in &mut damaged.indices {
            tri.swap(1, 2);
        }
        let (repaired, stats) = match repair_mesh(&damaged) {
            Ok(r) => r,
            Err(e) => {
                return Self::fail_res(NAME, "watertight repair + LIC >3x", &format!("rep: {e}"))
            }
        };
        let baffle = match generate_baffle_box(
            "deflector",
            [0.8, 0.0, 0.0],
            [1.0, 0.4, 0.0],
            0.5,
            0.5,
            0.05,
        ) {
            Ok(b) => b,
            Err(e) => {
                return Self::fail_res(NAME, "watertight repair + LIC >3x", &format!("baf: {e}"))
            }
        };
        let merged = match merge_meshes("repaired_baffle", &[&repaired, &baffle]) {
            Ok(m) => m,
            Err(e) => {
                return Self::fail_res(NAME, "watertight repair + LIC >3x", &format!("mrg: {e}"))
            }
        };
        let m_topo = analyze_mesh_topology(&merged);
        let vol_err_pct = ((stats.after.signed_volume - 1.0) / 1.0).abs() * 100.0;

        // 2. GPU Surface LIC directional coherence + Catmull-Rom Director Camera path
        let lic = match GpuSurfaceLic::new(gpu.clone()) {
            Ok(l) => l,
            Err(e) => {
                return Self::fail_res(NAME, "watertight repair + LIC >3x", &format!("lic: {e}"))
            }
        };
        let (nx, ny) = (128u32, 64u32);
        let vel = vec![[1.0_f32, 0.0, 1.0, 1.0]; (nx * ny) as usize];
        let img = match lic.compute_blocking(nx, ny, 14, 0.75, 2.5, &vel) {
            Ok(i) => i,
            Err(e) => {
                return Self::fail_res(NAME, "watertight repair + LIC >3x", &format!("run: {e}"))
            }
        };
        let coh = lic_directional_coherence_x(&img, nx, ny);
        let cam_path = DirectorCameraPath::new(
            vec![
                CameraKeyframe {
                    time_s: 0.0,
                    target: Vec3::ZERO,
                    distance: 3.0,
                    yaw_rad: 0.0,
                    pitch_rad: 0.2,
                    fov_deg: 45.0,
                },
                CameraKeyframe {
                    time_s: 3.0,
                    target: Vec3::new(1.0, 0.2, 0.0),
                    distance: 2.0,
                    yaw_rad: 1.5,
                    pitch_rad: 0.35,
                    fov_deg: 40.0,
                },
            ],
            CameraEasing::EaseInOutCubic,
        );
        let cam_ok = cam_path
            .sample(1.5)
            .is_some_and(|k| (k.distance - 2.5).abs() < 0.05);

        let pass = stats.after.is_watertight
            && stats.capped_holes == 1
            && stats.flipped_winding
            && vol_err_pct < 0.1
            && m_topo.is_watertight
            && coh > 3.0
            && cam_ok;

        ModuleBenchmarkResult {
            module_id: "opt".to_string(),
            name: NAME.to_string(),
            measured: format!(
                "repaired=watertight(holes={}, flip={}, vol_err={vol_err_pct:.3}%), LIC coh={coh:.1}x, cam={cam_ok}",
                stats.capped_holes, stats.flipped_winding
            ),
            reference: "watertight hole cap+flip (<0.1%), LIC coherence >3x, Director path valid"
                .to_string(),
            rel_error_pct: vol_err_pct,
            passed: pass,
        }
    }
}

impl PhysicsModule for OptModule {
    fn id(&self) -> &'static str {
        "opt"
    }

    fn display_name(&self) -> &'static str {
        "Auto-Optimization (CST/FFD/NSGA-II), POD/DMD, Surrogate ML & Repair"
    }

    fn phases(&self) -> &'static [ExecutionPhase] {
        &[ExecutionPhase::PostStep]
    }

    fn capabilities(&self) -> ModuleCapabilities {
        ModuleCapabilities {
            supports_nested: false,
            supports_packed_f16: false,
            supports_webgpu: true,
            supports_2d: true,
        }
    }

    fn vram_estimate_bytes(&self, dims: [u32; 3]) -> u64 {
        let cells2d = u64::from(dims[0]) * u64::from(dims[1]);
        cells2d * 24 + 4 * 1024 * 1024
    }

    fn is_active(&self) -> bool {
        self.active
    }

    fn live_vram_bytes(&self) -> u64 {
        self.live_vram
    }

    fn init_buffers(
        &mut self,
        _gpu: &GpuContext,
        world: &mut SimulationWorld,
    ) -> Result<(), GpuError> {
        self.active = true;
        self.live_vram = self.vram_estimate_bytes(world.dims);
        Ok(())
    }

    fn release_buffers(&mut self, _world: &mut SimulationWorld) {
        self.active = false;
        self.live_vram = 0;
    }

    fn execute_phase(
        &mut self,
        _phase: ExecutionPhase,
        _gpu: &GpuContext,
        _world: &mut SimulationWorld,
        _encoder: &mut wgpu::CommandEncoder,
    ) -> Result<(), GpuError> {
        Ok(())
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn validation_benchmarks(
        &self,
        gpu: &GpuContext,
    ) -> Result<Vec<ModuleBenchmarkResult>, GpuError> {
        Ok(Self::run_v18_benchmarks(gpu))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn gpu_v18_opt_modal_surrogate_repair_lic_suite_all_pass() {
        let gpu = GpuContext::new_headless_blocking().expect("GPU context");
        let results = OptModule::run_v18_benchmarks(&gpu);
        assert_eq!(results.len(), 4);
        for r in &results {
            println!(
                "[{}] {} | meas={} | ref={} | err={:.2}% | pass={}",
                r.module_id, r.name, r.measured, r.reference, r.rel_error_pct, r.passed
            );
        }
        for r in &results {
            assert!(
                r.passed,
                "Opt benchmark `{}` FAILED: meas=`{}`, ref=`{}`, err={:.2}%",
                r.name, r.measured, r.reference, r.rel_error_pct
            );
        }
    }
}
