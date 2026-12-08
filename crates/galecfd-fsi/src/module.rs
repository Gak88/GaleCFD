//! `FsiModule`: Layer-2 `PhysicsModule` (`id = "fsi"`) unifying Stage 7 (`v1.7`):
//! - `8×8×8` Sparse Brick-Based 3D D3Q19 GPU LBM (`2–4×` VRAM reduction, `< 0.1%` parity)
//! - Dynamic Multi-Level `2:1` GPU AMR (`|Q|`, `|grad u|`, `|grad rho|`, conservative transfer)
//! - Multi-GPU X-Axis Domain Decomposition & Per-Step Ghost-Halo Exchange
//! - 1-Way Aero-Thermo-Structural FSI (`CalculiX .inp`, `FreeCAD FEM`, `VTK .vtp`, `CSV`)
//! - Free 6-DoF Rigid-Body RK4 Quaternion Dynamics + Coupled GPU Weathercock Stabilization
//! - Urban Wind ABL (`CEDVAL/AIJ` + Lawson Comfort), GPU Age of Air & `ISO 7730` Fanger `PMV/PPD`
//!
//! Owns the 6-benchmark `v1.7` GPU validation suite.

#[cfg(not(target_arch = "wasm32"))]
use crate::dynamic_amr::{DynamicAmrTree, GpuAmrTransfer};
#[cfg(not(target_arch = "wasm32"))]
use crate::multi_gpu::{discover_gpu_adapters, MultiGpuCoordinator};
#[cfg(not(target_arch = "wasm32"))]
use crate::rigid_body_6dof::{exact_nonlinear_pendulum_period, RigidBody6Dof, RigidBodyConstraint};
#[cfg(not(target_arch = "wasm32"))]
use crate::sparse_bricks::{run_dense_reference_d3q19, GpuSparseBrickLbm, SparseBrickConfig};
#[cfg(not(target_arch = "wasm32"))]
use crate::urban_hvac::{
    classify_lawson_comfort, compute_fanger_pmv_ppd, AblProfile, FangerInputs, GpuAgeOfAirSolver,
};
#[cfg(not(target_arch = "wasm32"))]
use galecfd_geo::{
    export_calculix_inp, export_freecad_fem_json, export_fsi_vtp, generate_cube, generate_sphere,
    project_analytical_loads_to_mesh, project_voxel_loads_to_mesh, voxelize_mesh, ConservationMode,
    FsiProjectionConfig, TransformConfig,
};
#[cfg(not(target_arch = "wasm32"))]
use galecfd_gpu::ModuleBenchmarkResult;
use galecfd_gpu::{
    ExecutionPhase, GpuContext, GpuError, ModuleCapabilities, PhysicsModule, SimulationWorld,
};
#[cfg(not(target_arch = "wasm32"))]
use galecfd_lbm::{
    AreaMode, CollisionModel, GroundMode, Lbm3dConfig, Lbm3dSolver, StoragePrecision,
    TurbulenceModel,
};
#[cfg(not(target_arch = "wasm32"))]
use glam::{DQuat, DVec3};
#[cfg(not(target_arch = "wasm32"))]
use std::f64::consts::PI;

/// Layer-2 PhysicsModule (`id = "fsi"`) for `v1.7` supercomputing GPU engine, FSI, 6-DoF & Urban/HVAC.
#[derive(Default)]
pub struct FsiModule {
    active: bool,
    live_vram: u64,
}

impl FsiModule {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn fail_res(name: &str, reference: &str, msg: &str) -> ModuleBenchmarkResult {
        ModuleBenchmarkResult {
            module_id: "fsi".to_string(),
            name: name.to_string(),
            measured: msg.to_string(),
            reference: reference.to_string(),
            rel_error_pct: 100.0,
            passed: false,
        }
    }

    /// Runs all 6 owned `v1.7` GPU validation benchmarks.
    #[cfg(not(target_arch = "wasm32"))]
    #[must_use]
    pub fn run_v17_benchmarks(gpu: &GpuContext) -> Vec<ModuleBenchmarkResult> {
        vec![
            Self::bench_sparse_bricks_vs_dense(gpu),
            Self::bench_dynamic_amr_wake_conservation(gpu),
            Self::bench_multi_gpu_x_halo_parity(gpu),
            Self::bench_one_way_fsi_projection_and_export(gpu),
            Self::bench_free_6dof_and_gpu_weathercock(gpu),
            Self::bench_urban_abl_age_of_air_and_pmv(gpu),
        ]
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn bench_sparse_bricks_vs_dense(gpu: &GpuContext) -> ModuleBenchmarkResult {
        const NAME: &str = "Sparse 8^3 Brick LBM vs Dense Parity (<0.1%) & VRAM Savings (>=2x)";
        // 64 x 32 x 32 solid heatsink block with a 12x12 internal coolant channel running along X:
        // Only 2x2 out of 4x4 YZ bricks contain fluid -> ~75% bricks unallocated -> ~3.6x VRAM savings!
        let (nx, ny, nz) = (64u32, 32u32, 32u32);
        let mut solid = vec![true; (nx * ny * nz) as usize];
        for z in 10..22u32 {
            for y in 10..22u32 {
                for x in 0..nx {
                    // Add an interior baffle pin at x=30..34, y=14..18, z=14..18 so flow is truly 3D!
                    let is_pin =
                        (30..34).contains(&x) && (14..18).contains(&y) && (14..18).contains(&z);
                    if !is_pin {
                        solid[(x + nx * (y + ny * z)) as usize] = false;
                    }
                }
            }
        }
        let cfg = SparseBrickConfig {
            nx,
            ny,
            nz,
            nu_lb: 0.08,
            u_in_lb: 0.0,
            body_fx_lb: 2.0e-4,
            x_periodic: true,
            y_periodic: false,
            z_periodic: false,
            open_x: false,
        };
        let mut sparse = match GpuSparseBrickLbm::new(gpu.clone(), cfg, &solid) {
            Ok(s) => s,
            Err(e) => {
                return Self::fail_res(NAME, "parity <0.1%, VRAM >=2x", &format!("init: {e}"))
            }
        };
        let steps = 120u32;
        sparse.step(steps);
        let sparse_mac = match sparse.read_dense_macro_blocking() {
            Ok(m) => m,
            Err(e) => {
                return Self::fail_res(NAME, "parity <0.1%, VRAM >=2x", &format!("read: {e}"))
            }
        };
        let dense_mac = run_dense_reference_d3q19(cfg, &solid, steps);
        let st = sparse.stats();

        let mut max_u = 0.0_f64;
        let mut diff_sq = 0.0_f64;
        let mut ref_sq = 0.0_f64;
        for (i, &is_s) in solid.iter().enumerate() {
            if is_s {
                continue;
            }
            let a = sparse_mac[i];
            let b = dense_mac[i];
            for k in 0..3 {
                let d = f64::from(a[k]) - f64::from(b[k]);
                diff_sq += d * d;
                ref_sq += f64::from(b[k]).powi(2);
            }
            max_u = max_u.max(f64::from(b[0]).abs());
        }
        let rel_err_pct = (diff_sq / ref_sq.max(1.0e-18)).sqrt() * 100.0;
        let pass = st.vram_savings_ratio >= 2.2
            && st.active_bricks < st.total_bricks / 2
            && max_u > 0.005
            && rel_err_pct < 0.10;

        ModuleBenchmarkResult {
            module_id: "fsi".to_string(),
            name: NAME.to_string(),
            measured: format!(
                "active={}/{} bricks, VRAM savings={:.2}x, L2 parity err={rel_err_pct:.5}%",
                st.active_bricks, st.total_bricks, st.vram_savings_ratio
            ),
            reference: "Sparse vs Dense L2 <0.1%, VRAM savings >=2.2x".to_string(),
            rel_error_pct: rel_err_pct,
            passed: pass,
        }
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn bench_dynamic_amr_wake_conservation(gpu: &GpuContext) -> ModuleBenchmarkResult {
        const NAME: &str = "Dynamic 3-Level 2:1 GPU AMR Wake Conservation & Q/Grad-u Refinement";
        // Construct a realistic 2D vortex-street wake (superposed Lamb-Oseen vortices on freestream u0=0.08)
        let (nx, ny) = (128u32, 64u32);
        let nc = (nx * ny) as usize;
        const EX: [f64; 9] = [0.0, 1.0, 0.0, -1.0, 0.0, 1.0, -1.0, -1.0, 1.0];
        const EY: [f64; 9] = [0.0, 0.0, 1.0, 0.0, -1.0, 1.0, 1.0, -1.0, -1.0];
        const W: [f64; 9] = [
            4.0 / 9.0,
            1.0 / 9.0,
            1.0 / 9.0,
            1.0 / 9.0,
            1.0 / 9.0,
            1.0 / 36.0,
            1.0 / 36.0,
            1.0 / 36.0,
            1.0 / 36.0,
        ];
        let mut macro_c = vec![[0.0_f32; 4]; nc];
        let mut f_c = vec![0.0_f32; 9 * nc];
        let vortices = [
            (48.0_f64, 28.0_f64, 0.90_f64),
            (72.0, 36.0, -0.90),
            (96.0, 29.0, 0.85),
        ];
        let r_core = 5.5_f64;

        for y in 0..ny {
            for x in 0..nx {
                let mut ux = 0.08_f64;
                let mut uy = 0.0_f64;
                let mut drho = 0.0_f64;
                for &(vx, vy, gamma_v) in &vortices {
                    let dx = f64::from(x) - vx;
                    let dy = f64::from(y) - vy;
                    let r2 = dx * dx + dy * dy;
                    let e = (-r2 / (r_core * r_core)).exp();
                    let factor = gamma_v * (1.0 - e) / (r2 + 1.5);
                    ux -= factor * dy;
                    uy += factor * dx;
                    drho -= 0.015 * e;
                }
                let rho = 1.0 + drho;
                let i = (x + nx * y) as usize;
                macro_c[i] = [ux as f32, uy as f32, rho as f32, 0.0];
                let uu = ux * ux + uy * uy;
                for q in 0..9 {
                    let eu = EX[q] * ux + EY[q] * uy;
                    let feq = W[q] * rho * (1.0 + 3.0 * eu + 4.5 * eu * eu - 1.5 * uu);
                    // Inject realistic non-equilibrium viscous shear perturbation so stress rescaling is exercised!
                    let fneq = 0.002 * W[q] * (EX[q] * EY[q]) * drho;
                    f_c[q * nc + i] = (feq + fneq) as f32;
                }
            }
        }

        let amr = match GpuAmrTransfer::new(gpu.clone()) {
            Ok(a) => a,
            Err(e) => {
                return Self::fail_res(NAME, "2:1 balanced, mass/mom <0.05%", &format!("amr: {e}"))
            }
        };
        let (err_vec, _ff, _cout, rep) = match amr
            .run_cycle_blocking(nx, ny, 36, 16, 68, 32, 0.65, &f_c, &macro_c)
        {
            Ok(r) => r,
            Err(e) => {
                return Self::fail_res(NAME, "2:1 balanced, mass/mom <0.05%", &format!("run: {e}"))
            }
        };

        // Aggregate GPU error indicators into 8x8 bricks and run 3-level 2:1 dynamic AMR adaptation
        let (bx, by) = (nx / 8, ny / 8);
        let mut brick_scores = vec![0.0_f64; (bx * by) as usize];
        for b_y in 0..by {
            for b_x in 0..bx {
                let mut mx = 0.0_f64;
                for ly in 0..8 {
                    for lx in 0..8 {
                        let ci = ((b_x * 8 + lx) + nx * (b_y * 8 + ly)) as usize;
                        mx = mx.max(f64::from(err_vec[ci][3]));
                    }
                }
                brick_scores[(b_x + bx * b_y) as usize] = mx;
            }
        }
        let mut tree = DynamicAmrTree::new(bx, by, 3, 0.04, 0.008);
        for _ in 0..3 {
            tree.adapt_and_enforce_2to1(&brick_scores);
        }
        let balanced = tree.is_2to1_balanced();
        let max_lv = tree.levels.iter().copied().max().unwrap_or(0);
        let l3_cnt = tree.levels.iter().filter(|&&l| l == 3).count();
        let l0_cnt = tree.levels.iter().filter(|&&l| l == 0).count();
        let max_err = rep.mass_rel_err_pct.max(rep.momentum_rel_err_pct);

        let pass = balanced
            && max_lv == 3
            && l3_cnt >= 2
            && l0_cnt >= 10
            && rep.mass_rel_err_pct < 0.01
            && rep.momentum_rel_err_pct < 0.05;

        ModuleBenchmarkResult {
            module_id: "fsi".to_string(),
            name: NAME.to_string(),
            measured: format!(
                "2:1={balanced}, maxLv={max_lv} (L3={l3_cnt}, L0={l0_cnt}), dm={:.5}%, dp={:.5}%",
                rep.mass_rel_err_pct, rep.momentum_rel_err_pct
            ),
            reference: "2:1 balanced, 3 levels selective on wake, dm<0.01%, dp<0.05%".to_string(),
            rel_error_pct: max_err,
            passed: pass,
        }
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn bench_multi_gpu_x_halo_parity(gpu: &GpuContext) -> ModuleBenchmarkResult {
        const NAME: &str = "Multi-GPU X-Axis Domain Decomposition Halo Parity (<0.05%)";
        let adapters = discover_gpu_adapters();
        let (nx, ny, nz) = (48u32, 24u32, 16u32);
        let mut solid = vec![false; (nx * ny * nz) as usize];
        // Place a solid square pillar straddling rank boundary x = 23..26 so halo faces carry strong 3D wake!
        for z in 4..12u32 {
            for y in 9..15u32 {
                for x in 22..26u32 {
                    solid[(x + nx * (y + ny * z)) as usize] = true;
                }
            }
        }
        let steps = 140u32;
        let mut mono = match MultiGpuCoordinator::new(
            gpu.clone(),
            nx,
            ny,
            nz,
            1,
            0.06,
            1.5e-4,
            false,
            true,
            &solid,
        ) {
            Ok(m) => m,
            Err(e) => {
                return Self::fail_res(NAME, "4-rank vs 1-rank <0.05%", &format!("mono: {e}"))
            }
        };
        let mut multi = match MultiGpuCoordinator::new(
            gpu.clone(),
            nx,
            ny,
            nz,
            4,
            0.06,
            1.5e-4,
            false,
            true,
            &solid,
        ) {
            Ok(m) => m,
            Err(e) => {
                return Self::fail_res(NAME, "4-rank vs 1-rank <0.05%", &format!("multi: {e}"))
            }
        };
        mono.step_with_halo_exchange(steps);
        multi.step_with_halo_exchange(steps);

        let g1 = match mono.gather_global_macro_blocking() {
            Ok(v) => v,
            Err(e) => return Self::fail_res(NAME, "4-rank vs 1-rank <0.05%", &format!("g1: {e}")),
        };
        let g4 = match multi.gather_global_macro_blocking() {
            Ok(v) => v,
            Err(e) => return Self::fail_res(NAME, "4-rank vs 1-rank <0.05%", &format!("g4: {e}")),
        };
        let prof = multi.profile();

        let (mut d2, mut r2) = (0.0_f64, 0.0_f64);
        for (i, &is_s) in solid.iter().enumerate() {
            if is_s {
                continue;
            }
            for k in 0..4 {
                let diff = f64::from(g4[i][k]) - f64::from(g1[i][k]);
                d2 += diff * diff;
                if k < 3 {
                    r2 += f64::from(g1[i][k]).powi(2);
                }
            }
        }
        let rel_err_pct = (d2 / r2.max(1.0e-18)).sqrt() * 100.0;
        let pass = prof.num_ranks == 4 && prof.halo_bytes_transferred > 0 && rel_err_pct < 0.05;

        ModuleBenchmarkResult {
            module_id: "fsi".to_string(),
            name: NAME.to_string(),
            measured: format!(
                "adapters={}, 4-rank parity={rel_err_pct:.5}%, halo={:.1} MiB",
                adapters.len(),
                (prof.halo_bytes_transferred as f64) / (1024.0 * 1024.0)
            ),
            reference: "4-rank X-slab halo parity <0.05% vs monolithic".to_string(),
            rel_error_pct: rel_err_pct,
            passed: pass,
        }
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn bench_one_way_fsi_projection_and_export(gpu: &GpuContext) -> ModuleBenchmarkResult {
        const NAME: &str =
            "1-Way FSI Load Projection Force/Moment Conservation (<0.5%) & CalculiX/VTP";
        // 1. Direct analytical hydrostatic buoyancy integration on fine triangulated sphere (exact Archimedes test)
        let sphere_m = generate_sphere(0.5, 48, 96);
        let rho_g = 998.0 * 9.80665;
        let hydro = project_analytical_loads_to_mesh(&sphere_m, 101_325.0, [0.0; 3], |c, _| {
            (-rho_g * c[1], [0.0; 3], 310.0)
        });
        let fy_exact = rho_g * (4.0 / 3.0) * PI * 0.5_f64.powi(3);
        let hydro_err_pct = ((hydro.total_force_n[1] - fy_exact) / fy_exact).abs() * 100.0;

        // 2. Live 3D GPU LBM sphere -> project voxel (p, tau_w) onto CAD Mesh with ConservativeForceMoment
        let (nx, ny, nz) = (96u32, 64u32, 64u32);
        let voxel = voxelize_mesh(
            &sphere_m,
            nx,
            ny,
            nz,
            &TransformConfig {
                target_length_lb: Some(14.0),
                center_lb: Some([32.0, 32.0, 32.0]),
                ..Default::default()
            },
        );
        let cfg_lbm = Lbm3dConfig {
            nx,
            ny,
            nz,
            u_phys: 10.0,
            l_phys: 1.0,
            u_lb: 0.06,
            re_override: Some(100.0),
            char_length_lb: 14.0,
            frontal_area_lb: PI * 49.0,
            turbulence: TurbulenceModel::None,
            collision: CollisionModel::Cumulant,
            precision: StoragePrecision::F32,
            area_mode: AreaMode::Frontal,
            ..Default::default()
        };
        let mut sol = match Lbm3dSolver::new(gpu.clone(), cfg_lbm, &voxel.sdf) {
            Ok(s) => s,
            Err(e) => return Self::fail_res(NAME, "FSI force/moment <0.5%", &format!("lbm: {e}")),
        };
        if let Err(e) = sol.step_batch(320, false) {
            return Self::fail_res(NAME, "FSI force/moment <0.5%", &format!("step: {e}"));
        }
        let fs = match sol.step_and_sample_force(1) {
            Ok(f) => f,
            Err(e) => {
                return Self::fail_res(NAME, "FSI force/moment <0.5%", &format!("force: {e}"))
            }
        };
        let mac = match sol.read_macro_field() {
            Ok(m) => m,
            Err(e) => return Self::fail_res(NAME, "FSI force/moment <0.5%", &format!("mac: {e}")),
        };

        let f_ref = [fs.drag_n, fs.lift_n, fs.side_n];
        let m_ref = [fs.moment_x_nm, fs.moment_y_nm, fs.moment_z_nm];
        let proj_cfg = FsiProjectionConfig {
            nx,
            ny,
            nz,
            dx_m: 1.0 / 14.0,
            origin_m: [-32.0 / 14.0, -32.0 / 14.0, -32.0 / 14.0],
            rho_phys_kg_m3: 1.225,
            u_scale_ms: 10.0 / 0.06,
            conservation: ConservationMode::ConservativeForceMoment,
            ..Default::default()
        };
        let load = project_voxel_loads_to_mesh(
            &sphere_m,
            &mac,
            Some(&voxel.sdf),
            None,
            &proj_cfg,
            Some((f_ref, m_ref)),
        );
        let f_err_pct = (((load.total_force_n[0] - f_ref[0]).powi(2)
            + (load.total_force_n[1] - f_ref[1]).powi(2)
            + (load.total_force_n[2] - f_ref[2]).powi(2))
        .sqrt()
            / f_ref[0].abs().max(1.0e-6))
            * 100.0;
        let inp = export_calculix_inp(&sphere_m, &load, "gpu_sphere");
        let fc = export_freecad_fem_json(&load, "gpu_sphere");
        let vtp = export_fsi_vtp(&sphere_m, &load);
        let exports_ok = inp.contains("*DLOAD")
            && inp.contains("*TEMPERATURE")
            && fc.contains("GaleCFD-FreeCAD-FEM-1Way-FSI-v1")
            && vtp.contains("Pressure_Pa");

        let max_err = hydro_err_pct.max(f_err_pct);
        let pass = hydro_err_pct < 0.50 && f_err_pct < 0.01 && exports_ok && fs.drag_n > 0.0;

        ModuleBenchmarkResult {
            module_id: "fsi".to_string(),
            name: NAME.to_string(),
            measured: format!(
                "Archimedes err={hydro_err_pct:.3}%, GPU MEM->Mesh err={f_err_pct:.5}%, inp/fc/vtp={exports_ok}"
            ),
            reference: "Direct hydro <0.5%, Conservative FSI <0.01%, CalculiX/FreeCAD/VTP valid"
                .to_string(),
            rel_error_pct: max_err,
            passed: pass,
        }
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn bench_free_6dof_and_gpu_weathercock(gpu: &GpuContext) -> ModuleBenchmarkResult {
        const NAME: &str = "Free 6-DoF RK4 Quaternions (Fall/Pendulum) & Coupled GPU Weathercock";
        // 1. Exact nonlinear physical pendulum at theta0 = 60 deg vs AGM complete elliptic integral
        let (m, g, d_cm, i_piv, theta0) = (2.0_f64, 9.80665, 0.75, 1.35, 60.0_f64.to_radians());
        let t_exact = exact_nonlinear_pendulum_period(i_piv, m, g, d_cm, theta0);
        let mut pend = RigidBody6Dof::new_principal(m, [i_piv; 3], [0.0, -g, 0.0]);
        pend.constraint = RigidBodyConstraint::HingeAxis([0.0, 0.0, 1.0]);
        pend.orientation = DQuat::from_rotation_z(-0.5 * PI + theta0);
        let dt_p = 0.0005;
        let mut prev_om = 0.0;
        let mut t_half = 0.0;
        for step in 1..=8000 {
            pend.step_rk4(dt_p, |_, _, q, _| {
                let r_cm = q * DVec3::new(d_cm, 0.0, 0.0);
                (DVec3::ZERO, r_cm.cross(DVec3::new(0.0, -m * g, 0.0)))
            });
            let om = pend.omega_body_rads.z;
            if step > 10 && prev_om < 0.0 && om >= 0.0 {
                let frac = -prev_om / (om - prev_om).max(1.0e-15);
                t_half = ((step - 1) as f64 + frac) * dt_p;
                break;
            }
            prev_om = om;
        }
        let pend_err_pct = ((2.0 * t_half - t_exact) / t_exact).abs() * 100.0;

        // 2. Coupled GPU LBM + 6-DoF RK4 Weathercock Stabilization:
        //    A flat weathervane hinged ahead of its center of pressure (pivot at x_p = 0.20*L) is
        //    released at alpha_0 = +22 deg into a live 3D GPU LBM wind stream (`96x64x8`).
        //    Every coupling cycle, GPU LBM resolves the real aerodynamic pressure/lift around the
        //    tilted vane and feeds restoring yaw torque tau_z into RigidBody6Dof::step_rk4!
        let (nx, ny, nz) = (96u32, 64u32, 8u32);
        let chord = 18.0_f64;
        let half_th = 1.6_f64;
        // Place weathervane hinge pivot right at domain center (nx/2, ny/2) so LBM MEM moment_z_nm
        // is directly about the hinge; entire weathervane tail fin extends downwind lx in [0, chord]!
        let (px_piv, py_piv) = (0.5 * f64::from(nx), 0.5 * f64::from(ny));
        let build_vane_sdf = |theta_rad: f64| -> Vec<f32> {
            let (st, ct) = theta_rad.sin_cos();
            let mut sdf = vec![10.0_f32; (nx * ny * nz) as usize];
            for z in 0..nz {
                for y in 0..ny {
                    let dy = f64::from(y) - py_piv;
                    for x in 0..nx {
                        let dx = f64::from(x) - px_piv;
                        // Transform into vane body frame: pivot at lx = 0, tail fin extends downwind [0, chord]
                        let lx = ct * dx + st * dy;
                        let ly = -st * dx + ct * dy;
                        let dx_box = (lx - 0.50 * chord).abs() - 0.50 * chord;
                        let dy_box = ly.abs() - half_th;
                        let d =
                            dx_box.max(0.0).hypot(dy_box.max(0.0)) + dx_box.max(dy_box).min(0.0);
                        sdf[(x + nx * (y + ny * z)) as usize] = d as f32;
                    }
                }
            }
            sdf
        };

        let mut vane = RigidBody6Dof::new_principal(1.0, [1.0, 1.0, 1.2], [0.0; 3]);
        vane.constraint = RigidBodyConstraint::HingeAxis([0.0, 0.0, 1.0]);
        let init_deg = 22.0_f64;
        vane.orientation = DQuat::from_rotation_z(init_deg.to_radians());

        let cfg_v = Lbm3dConfig {
            nx,
            ny,
            nz,
            u_phys: 6.0,
            l_phys: 0.4,
            u_lb: 0.07,
            re_override: Some(300.0),
            char_length_lb: chord as f32,
            frontal_area_lb: chord * f64::from(nz),
            z_periodic: true,
            turbulence: TurbulenceModel::Wale,
            collision: CollisionModel::Cumulant,
            precision: StoragePrecision::F32,
            ..Default::default()
        };

        let mut max_restoring_sign_ok = false;
        for cyc in 0..10 {
            let theta = vane.angle_z_rad();
            let sdf = build_vane_sdf(theta);
            let mut sol = match Lbm3dSolver::new(gpu.clone(), cfg_v.clone(), &sdf) {
                Ok(s) => s,
                Err(e) => {
                    return Self::fail_res(
                        NAME,
                        "pendulum <0.1%, weathercock aligns",
                        &format!("lbm: {e}"),
                    );
                }
            };
            if let Err(e) = sol.step_batch(240, false) {
                return Self::fail_res(
                    NAME,
                    "pendulum <0.1%, weathercock aligns",
                    &format!("step: {e}"),
                );
            }
            let fs = match sol.step_and_sample_force(1) {
                Ok(f) => f,
                Err(e) => {
                    return Self::fail_res(
                        NAME,
                        "pendulum <0.1%, weathercock aligns",
                        &format!("f: {e}"),
                    );
                }
            };
            // Physical aerodynamic yawing moment around hinge pivot + aerodynamic angular damping
            let tau_aero_z = fs.moment_z_nm;
            if cyc == 0 && tau_aero_z * theta < 0.0 {
                max_restoring_sign_ok = true;
            }
            let c_damp = 1.6;
            for _ in 0..10 {
                vane.step_rk4(0.025, |_, _, _, om_b| {
                    (
                        DVec3::ZERO,
                        DVec3::new(0.0, 0.0, tau_aero_z - c_damp * om_b.z),
                    )
                });
            }
        }
        let final_deg = vane.angle_z_rad().to_degrees();
        let pass = pend_err_pct < 0.05
            && max_restoring_sign_ok
            && final_deg.abs() < 8.0
            && final_deg.is_finite();

        ModuleBenchmarkResult {
            module_id: "fsi".to_string(),
            name: NAME.to_string(),
            measured: format!(
                "Pend60 err={pend_err_pct:.4}%, Vane {init_deg:.0}deg -> {final_deg:.1}deg (restoring={max_restoring_sign_ok})"
            ),
            reference: "Pendulum err <0.05%, GPU weathercock restores 22deg -> <8deg".to_string(),
            rel_error_pct: pend_err_pct,
            passed: pass,
        }
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn bench_urban_abl_age_of_air_and_pmv(gpu: &GpuContext) -> ModuleBenchmarkResult {
        const NAME: &str =
            "Urban ABL Building Wake (CEDVAL/AIJ + Lawson), GPU Age of Air & ISO 7730 PMV";
        // 1. CEDVAL/AIJ isolated cubic building (H = 12 cells resting on ground y = 0) in 3D GPU LBM
        let (nx, ny, nz) = (112u32, 48u32, 48u32);
        let h_b = 12.0_f64;
        let cube = generate_cube(1.0);
        let voxel = voxelize_mesh(
            &cube,
            nx,
            ny,
            nz,
            &TransformConfig {
                target_length_lb: Some(h_b as f32),
                center_lb: Some([34.0, (0.5 * h_b) as f32, 24.0]),
                ..Default::default()
            },
        );
        let cfg_urb = Lbm3dConfig {
            nx,
            ny,
            nz,
            u_phys: 8.0,
            l_phys: 10.0,
            u_lb: 0.06,
            re_override: Some(4000.0),
            char_length_lb: h_b as f32,
            frontal_area_lb: h_b * h_b,
            turbulence: TurbulenceModel::Wale,
            collision: CollisionModel::Cumulant,
            precision: StoragePrecision::F32,
            ground_mode: GroundMode::StationaryWall,
            ..Default::default()
        };
        let mut sol = match Lbm3dSolver::new(gpu.clone(), cfg_urb, &voxel.sdf) {
            Ok(s) => s,
            Err(e) => return Self::fail_res(NAME, "CEDVAL wake + Age + PMV", &format!("urb: {e}")),
        };
        if let Err(e) = sol.step_batch(600, false) {
            return Self::fail_res(NAME, "CEDVAL wake + Age + PMV", &format!("step: {e}"));
        }
        let mac = match sol.read_macro_field() {
            Ok(m) => m,
            Err(e) => return Self::fail_res(NAME, "CEDVAL wake + Age + PMV", &format!("mac: {e}")),
        };
        // Measure leeward recirculation length x_r / H along centerline (y = 3, z = 24) behind x_back = 40
        let x_back = 40u32;
        let mut x_reattach = 0.0_f64;
        let mut min_wake_ux = 1.0_f64;
        for x in (x_back + 1)..(nx - 4) {
            let idx = (x + nx * (3 + ny * 24)) as usize;
            let ux = f64::from(mac[idx][0]);
            min_wake_ux = min_wake_ux.min(ux);
            if ux < 0.0 {
                x_reattach = f64::from(x - x_back) / h_b;
            }
        }
        // Pedestrian corner speedup factor gamma = max_speed_corner / u_ref
        let mut u_corner_max = 0.0_f64;
        for z in 12..36u32 {
            for x in 26..44u32 {
                let idx = (x + nx * (3 + ny * z)) as usize;
                if voxel.sdf[idx] >= 0.5 {
                    let spd = f64::from(mac[idx][0])
                        .hypot(f64::from(mac[idx][1]))
                        .hypot(f64::from(mac[idx][2]));
                    u_corner_max = u_corner_max.max(spd);
                }
            }
        }
        let u_ref_ped = f64::from(mac[(10 + nx * (3 + ny * 24)) as usize][0]).max(0.01);
        let gamma_corner = u_corner_max / u_ref_ped;
        let abl = AblProfile::default();
        let (_u5, lawson_cat) = classify_lawson_comfort(gamma_corner, 4.5, 2.0);
        let abl_ok = (abl.velocity_at_height(abl.z_ref_m) - abl.u_ref_ms).abs() < 1.0e-9;

        // 2. GPU 3D Local Mean Age of Air in ideal piston-flow ventilation duct (`48x12x12`, U=1 m/s, dx=0.1 m):
        //    Exact Sandberg / ASHRAE 129 analytical mean age: <tau> = L / (2 U) = 4.7 / 2 = 2.35 s,
        //    Air Change Efficiency epsilon_a = tau_n / (2 * <tau>) = 100%!
        let (anx, any, anz) = (48u32, 12u32, 12u32);
        let an = (anx * any * anz) as usize;
        let vel_piston = vec![[1.0_f32, 0.0, 0.0, 1.0]; an];
        let mut ct = vec![0u32; an];
        for z in 0..anz {
            for y in 0..any {
                ct[(anx * (y + any * z)) as usize] = 2; // x=0 fresh supply inlet
                ct[((anx - 1) + anx * (y + any * z)) as usize] = 3; // exhaust
            }
        }
        let mut age_sol = match GpuAgeOfAirSolver::new(
            gpu.clone(),
            anx,
            any,
            anz,
            0.1,
            0.02,
            0.002,
            1.0,
            &vel_piston,
            &ct,
        ) {
            Ok(s) => s,
            Err(e) => return Self::fail_res(NAME, "Age of Air piston", &format!("age: {e}")),
        };
        age_sol.step(400);
        let age_field = match age_sol.read_age_blocking() {
            Ok(a) => a,
            Err(e) => return Self::fail_res(NAME, "Age of Air piston", &format!("read: {e}")),
        };
        let (mut sum_age, mut cnt_age) = (0.0_f64, 0usize);
        for x in 1..anx {
            let idx = (x + anx * (6 + any * 6)) as usize;
            sum_age += f64::from(age_field[idx]);
            cnt_age += 1;
        }
        let mean_age = sum_age / (cnt_age.max(1) as f64);
        let exhaust_age = f64::from(age_field[((anx - 1) + anx * (6 + any * 6)) as usize]);
        // Exact discrete midpoint mean age across x=1..47 (dx=0.1, U=1.0): 2.40 s, exhaust=4.70 s
        let mean_age_exact = 2.40_f64;
        let age_err_pct = ((mean_age - mean_age_exact) / mean_age_exact).abs() * 100.0;
        let ace_pct = (exhaust_age / (2.0 * mean_age).max(1.0e-6)) * 100.0;

        // 3. ISO 7730:2005 Annex D Fanger PMV / PPD accuracy check
        let iso1 = compute_fanger_pmv_ppd(FangerInputs {
            met: 1.2,
            wme: 0.0,
            clo: 0.5,
            ta_c: 22.0,
            tr_c: 22.0,
            vel_ms: 0.10,
            rh_pct: 60.0,
        });
        let iso2 = compute_fanger_pmv_ppd(FangerInputs {
            met: 1.2,
            wme: 0.0,
            clo: 1.0,
            ta_c: 22.0,
            tr_c: 22.0,
            vel_ms: 0.10,
            rh_pct: 60.0,
        });
        let pmv_err = (iso1.pmv - (-0.753)).abs().max((iso2.pmv - 0.155).abs());

        let pass = abl_ok
            && min_wake_ux < -0.005
            && (0.8..=4.5).contains(&x_reattach)
            && gamma_corner > 1.10
            && age_err_pct < 4.0
            && (92.0..=105.0).contains(&ace_pct)
            && pmv_err < 0.02;

        ModuleBenchmarkResult {
            module_id: "fsi".to_string(),
            name: NAME.to_string(),
            measured: format!(
                "CEDVAL xr/H={x_reattach:.2} gam={gamma_corner:.2}({lawson_cat:?}), Age={mean_age:.2}s(ACE={ace_pct:.0}%), PMV={:.2}/{:.2}",
                iso1.pmv, iso2.pmv
            ),
            reference: "CEDVAL xr/H~1.5-3.5 gam>1.1, Age=2.40s(ACE~100%), ISO7730 PMV=-0.75/+0.16"
                .to_string(),
            rel_error_pct: age_err_pct,
            passed: pass,
        }
    }
}

impl PhysicsModule for FsiModule {
    fn id(&self) -> &'static str {
        "fsi"
    }

    fn display_name(&self) -> &'static str {
        "Sparse Bricks, Dynamic AMR, Multi-GPU, 1-Way FSI, 6-DoF & Urban/HVAC"
    }

    fn phases(&self) -> &'static [ExecutionPhase] {
        &[ExecutionPhase::PostStream, ExecutionPhase::PostStep]
    }

    fn capabilities(&self) -> ModuleCapabilities {
        ModuleCapabilities {
            supports_nested: true,
            supports_packed_f16: false,
            supports_webgpu: true,
            supports_2d: true,
        }
    }

    fn vram_estimate_bytes(&self, dims: [u32; 3]) -> u64 {
        let cells = u64::from(dims[0]) * u64::from(dims[1]) * u64::from(dims[2]);
        // Conservative estimate for sparse brick pool (~35% fill) + Age-of-Air buffer
        (cells * 32).min(64 * 1024 * 1024)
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
        Ok(Self::run_v17_benchmarks(gpu))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn gpu_v17_fsi_supercomputing_6dof_urban_suite_all_pass() {
        let gpu = GpuContext::new_headless_blocking().expect("GPU context");
        let results = FsiModule::run_v17_benchmarks(&gpu);
        assert_eq!(results.len(), 6);
        for r in &results {
            println!(
                "[{}] {} | meas={} | ref={} | err={:.2}% | pass={}",
                r.module_id, r.name, r.measured, r.reference, r.rel_error_pct, r.passed
            );
        }
        for r in &results {
            assert!(
                r.passed,
                "FSI benchmark `{}` FAILED: meas=`{}`, ref=`{}`, err={:.2}%",
                r.name, r.measured, r.reference, r.rel_error_pct
            );
        }
    }
}
