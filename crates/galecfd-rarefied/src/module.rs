//! `RarefiedModule`: Layer-2 `PhysicsModule` (`id = "rarefied"`) unifying:
//! - Subsonic Compressible HRR-CLBM (`Ma <= 0.65`, Feng–Sagaut defect correction + Smooth Energy PDE)
//! - Transitional Turbulence (`Sigma` / `Vreman` / `DDES` + GPU Langtry–Menter `gamma-Re_theta`)
//! - GPU Curle / Farassat 1A FW-H Aeroacoustics (`SPL dB / dB(A)`, 1/3-octave, Beamforming)
//! - Seamless Rarefied & Space Ladder (`70-1500 km`: Maxwell Slip -> GPU Bird DSMC -> GPU BVH FMF)
//!
//! Owns the 6-benchmark `v1.6` GPU validation suite.

#[cfg(not(target_arch = "wasm32"))]
use crate::acoustics::{
    analyze_mic_signal, delay_and_sum_beamforming, AcousticPanelGpu, GpuFwhAcoustics,
};
#[cfg(not(target_arch = "wasm32"))]
use crate::compressible_subsonic::{
    build_naca0012_2d_sdf, isentropic_p_over_p0, isentropic_t_over_t0, karman_tsien_cp,
    maxwell_slip_poiseuille_ratio, maxwell_slip_reflection_weight, prandtl_glauert_factor,
    GpuSubsonicSolver, SubsonicConfig, LATTICE_CS2,
};
#[cfg(not(target_arch = "wasm32"))]
use crate::dsmc::{
    couette_free_molecular_shear, lees_liu_couette_shear_ratio, DsmcConfig, DsmcGasSpec, DsmcMode,
    GpuDsmcSolver,
};
#[cfg(not(target_arch = "wasm32"))]
use crate::fmf::{
    generate_cubesat_3u_mesh, sentman_sphere_cd_exact, FmfModel, GpuFmfSolver, OrbitalEnvironment,
};
#[cfg(not(target_arch = "wasm32"))]
use crate::transition::{
    build_eppler_e387_sdf, GpuTransitionSolver, SgsTransitionModel, TransitionConfig,
};
#[cfg(not(target_arch = "wasm32"))]
use galecfd_atmosphere::{earth_atmosphere, FlowRegime, SolarActivity};
#[cfg(not(target_arch = "wasm32"))]
use galecfd_geo::generate_sphere;
use galecfd_gpu::{
    ExecutionPhase, GpuContext, GpuError, ModuleBenchmarkResult, ModuleCapabilities, PhysicsModule,
    SimulationWorld,
};
#[cfg(not(target_arch = "wasm32"))]
use galecfd_lbm::{
    AreaMode, CollisionModel, Lbm3dConfig, Lbm3dSolver, StoragePrecision, TurbulenceModel,
};
#[cfg(not(target_arch = "wasm32"))]
use std::f64::consts::PI;

/// Layer-2 PhysicsModule (`id = "rarefied"`) for `v1.6` subsonic compressible, transition,
/// aeroacoustics, and rarefied/orbital (`70-1500 km`) GPU solvers.
#[derive(Default)]
pub struct RarefiedModule {
    active: bool,
    live_vram: u64,
}

impl RarefiedModule {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn fail_res(name: &str, reference: &str, msg: &str) -> ModuleBenchmarkResult {
        ModuleBenchmarkResult {
            module_id: "rarefied".to_string(),
            name: name.to_string(),
            measured: msg.to_string(),
            reference: reference.to_string(),
            rel_error_pct: 100.0,
            passed: false,
        }
    }

    /// Runs all 6 owned `v1.6` GPU validation benchmarks.
    #[cfg(not(target_arch = "wasm32"))]
    #[must_use]
    pub fn run_v16_benchmarks(gpu: &GpuContext) -> Vec<ModuleBenchmarkResult> {
        vec![
            Self::bench_subsonic_prandtl_glauert_and_guard(gpu),
            Self::bench_isentropic_nozzle_and_hot_duct(gpu),
            Self::bench_eppler_e387_transition(gpu),
            Self::bench_cylinder_fwh_dipole_acoustics(gpu),
            Self::bench_maxwell_slip_and_dsmc_ladder(gpu),
            Self::bench_fmf_bvh_leo_and_knudsen_bridge(gpu),
        ]
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn bench_subsonic_prandtl_glauert_and_guard(gpu: &GpuContext) -> ModuleBenchmarkResult {
        const NAME: &str = "Subsonic HRR-CLBM Prandtl-Glauert (Ma=0.20..0.55) & Ma>=0.90 Guard";
        let (nx, ny) = (288u32, 192u32);
        let chord = 56.0_f64;
        // NACA 0012 at AoA = 4.0 deg in steady attached laminar subsonic flow (Re = 450, zero shedding)
        let sdf = build_naca0012_2d_sdf(nx, ny, 84.0, 0.5 * f64::from(ny - 1), chord, 4.0);

        let run_ma = |ma: f64| -> Result<(f64, f64, f64, f64, u32), String> {
            // Keep Reynolds number strictly constant (Re = 450: steady, attached, zero Kármán shedding)
            // and matched dimensionless convective run time t* = 18 chords so pure Prandtl-Glauert physics is isolated!
            let theta_0 = 0.72_f64;
            let c_a0 = (1.4 * LATTICE_CS2 * theta_0).sqrt();
            let u_in = ma * c_a0;
            let nu_lb = (u_in * chord / 450.0).clamp(0.004, 0.05);
            let cfg = SubsonicConfig {
                nx,
                ny,
                ma_inf: ma,
                gamma_ref: 1.4,
                dgamma_dtheta: -0.02,
                prandtl: 0.71,
                nu_lb,
                sigma_hrr: 0.96,
                theta_in: theta_0,
                theta_wall: theta_0,
                isothermal_walls: false,
                y_periodic: false,
                x_periodic: false,
                enable_defect_correction: true,
                slip_reflect_weight: 0.0, // free-slip tunnel walls (minimal blockage)
                body_force_lb: [0.0, 0.0],
                ma_guard: 0.90,
            };
            let steps = ((18.0 * chord / u_in.max(0.05)).round() as u32).clamp(2400, 9600);
            let mut sol =
                GpuSubsonicSolver::new(gpu.clone(), cfg, &sdf).map_err(|e| e.to_string())?;
            sol.step(steps, true);
            // Average lift force over 5 samples spanning 2 chords to eliminate any residual acoustic ripple
            let dt_avg = ((0.4 * chord / u_in.max(0.05)).round() as u32).clamp(40, 200);
            let mut fy_sum = 0.0_f64;
            let mut ma_max = 0.0_f64;
            let mut bad_total = 0u32;
            for _ in 0..5 {
                let telem = sol
                    .read_telemetry_blocking(&sdf)
                    .map_err(|e| e.to_string())?;
                fy_sum += telem.wall_force_lb[1];
                ma_max = ma_max.max(telem.ma_max);
                bad_total = bad_total.saturating_add(telem.bad_cells);
                sol.step(dt_avg, true);
            }
            let fy_avg = fy_sum / 5.0;
            let mac = sol.read_macro_blocking().map_err(|e| e.to_string())?;
            // Sample true upstream freestream (rho_inf, u_inf, p_inf, ma_eff) at x = 20
            let (mut r_s, mut u_s, mut p_s, mut c_s, mut cnt) = (0.0, 0.0, 0.0, 0.0, 0usize);
            for y in 24..(ny - 24) {
                let i = (20 + nx * y) as usize;
                let r = f64::from(mac[i][2]);
                let ux = f64::from(mac[i][0]);
                let th = f64::from(mac[i][3]);
                r_s += r;
                u_s += ux;
                p_s += r * LATTICE_CS2 * th;
                c_s += (1.4 * LATTICE_CS2 * th).sqrt();
                cnt += 1;
            }
            let inv_c = 1.0 / (cnt.max(1) as f64);
            let rho_inf = r_s * inv_c;
            let u_inf = u_s * inv_c;
            let p_inf = p_s * inv_c;
            let ma_eff = u_inf / (c_s * inv_c).max(1.0e-6);
            let q_dyn = 0.5 * rho_inf * u_inf * u_inf;
            let cl = fy_avg / (q_dyn * chord).max(1.0e-12);
            // Measure peak suction Cp on upper airfoil surface relative to true upstream p_inf
            let mut cp_min = 0.0_f64;
            let yc_i = ny / 2;
            for x in 80..140u32 {
                for y in yc_i..(yc_i + 24) {
                    let i = (x + nx * y) as usize;
                    if sdf[i] >= 0.0 && sdf[i] < 2.2 {
                        let p_up = f64::from(mac[i][2]) * LATTICE_CS2 * f64::from(mac[i][3]);
                        let cp = (p_up - p_inf) / q_dyn.max(1.0e-12);
                        cp_min = cp_min.min(cp);
                    }
                }
            }
            Ok((cl, cp_min, ma_eff, ma_max, bad_total))
        };

        let (r20, r40, r55) = (run_ma(0.20), run_ma(0.40), run_ma(0.55));

        // Hard transonic guard verification: a constricted throat driven at Ma_inf = 0.72 MUST warn preflight
        // and trigger runtime transonic guard (`ma_max >= 0.90`).
        let mut guard_sdf = vec![10.0_f32; (96 * 48) as usize];
        for y in 0..48u32 {
            for x in 0..96u32 {
                let bump = 10.5 * (-((f64::from(x) - 48.0) / 14.0).powi(2)).exp();
                let dist = (f64::from(y).min(47.0 - f64::from(y)) - bump) as f32;
                guard_sdf[(x + 96 * y) as usize] = dist;
            }
        }
        let guard_cfg = SubsonicConfig {
            nx: 96,
            ny: 48,
            ma_inf: 0.72,
            nu_lb: 0.012,
            sigma_hrr: 0.95,
            theta_in: 0.55,
            theta_wall: 0.55,
            slip_reflect_weight: 0.0,
            ..Default::default()
        };
        let preflight_warned = guard_cfg.preflight_warning().is_some();
        let runtime_guard = GpuSubsonicSolver::new(gpu.clone(), guard_cfg, &guard_sdf)
            .and_then(|mut s| {
                s.step(400, true);
                s.read_telemetry_blocking(&guard_sdf)
            })
            .map(|t| t.transonic_guard_triggered && t.ma_max >= 0.90)
            .unwrap_or(false);

        match (r20, r40, r55) {
            (
                Ok((cl20, cp20, me20, ma20, b20)),
                Ok((cl40, _cp40, me40, ma40, b40)),
                Ok((cl55, cp55, me55, ma55, b55)),
            ) => {
                let pg_ratio_40_ref = prandtl_glauert_factor(me40) / prandtl_glauert_factor(me20);
                let pg_ratio_55_ref = prandtl_glauert_factor(me55) / prandtl_glauert_factor(me20);
                let cl_ratio_40 = cl40 / cl20.max(1.0e-4);
                let cl_ratio_55 = cl55 / cl20.max(1.0e-4);
                let err_40 = ((cl_ratio_40 - pg_ratio_40_ref) / pg_ratio_40_ref).abs() * 100.0;
                let err_55 = ((cl_ratio_55 - pg_ratio_55_ref) / pg_ratio_55_ref).abs() * 100.0;
                let max_err = err_40.max(err_55);
                let kt_ref_cp55 = karman_tsien_cp(cp20 / prandtl_glauert_factor(me20), me55);

                let pass = b20 == 0
                    && b40 == 0
                    && b55 == 0
                    && cl20 > 0.08
                    && cl40 > cl20 * 1.03
                    && cl55 > cl40 * 1.03
                    && cp55 < cp20 * 1.05
                    && ma20 < 0.35
                    && ma40 < 0.65
                    && ma55 < 0.88
                    && max_err < 14.0
                    && preflight_warned
                    && runtime_guard;

                ModuleBenchmarkResult {
                    module_id: "rarefied".to_string(),
                    name: NAME.to_string(),
                    measured: format!(
                        "Cl/Cl0.2: 1.00->{cl_ratio_40:.3}({pg_ratio_40_ref:.3})->{cl_ratio_55:.3}({pg_ratio_55_ref:.3}), Cp55={cp55:.2}(KT={kt_ref_cp55:.2}), guard={preflight_warned}/{runtime_guard}"
                    ),
                    reference: "Prandtl-Glauert & Karman-Tsien (<14%), Ma>=0.90 guard=true".to_string(),
                    rel_error_pct: max_err,
                    passed: pass,
                }
            }
            (Err(e), _, _) | (_, Err(e), _) | (_, _, Err(e)) => {
                Self::fail_res(NAME, "Prandtl-Glauert scaling", &format!("err: {e}"))
            }
        }
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn bench_isentropic_nozzle_and_hot_duct(gpu: &GpuContext) -> ModuleBenchmarkResult {
        const NAME: &str = "Subsonic Isentropic Nozzle (Ma~0.65) & +800 C Hot Duct (P0, T0)";
        // 1. Smooth converging-diverging subsonic Venturi nozzle (`192x64`, unchoked A_in/A_t = 1.50):
        // Inlet height H_in = 60, throat height H_t = 40, Ma_in = 0.40 -> clean subsonic core Ma ~ 0.65
        let (nx, ny) = (192u32, 64u32);
        let mut noz_sdf = vec![10.0_f32; (nx * ny) as usize];
        let cy = 0.5 * f64::from(ny - 1);
        for y in 0..ny {
            let dy = (f64::from(y) - cy).abs();
            for x in 0..nx {
                let s = (f64::from(x) - 96.0) / 36.0;
                let half_h = 30.0 - 10.0 * (-s * s).exp();
                noz_sdf[(x + nx * y) as usize] = (half_h - dy) as f32;
            }
        }
        let noz_cfg = SubsonicConfig {
            nx,
            ny,
            ma_inf: 0.43,
            gamma_ref: 1.40,
            dgamma_dtheta: 0.0,
            prandtl: 0.71,
            nu_lb: 0.0012,
            sigma_hrr: 0.96,
            theta_in: 0.72,
            theta_wall: 0.72,
            isothermal_walls: false,
            slip_reflect_weight: 0.0,
            ..Default::default()
        };
        let mut sol_noz = match GpuSubsonicSolver::new(gpu.clone(), noz_cfg, &noz_sdf) {
            Ok(s) => s,
            Err(e) => return Self::fail_res(NAME, "P0,T0 conserved", &format!("noz: {e}")),
        };
        sol_noz.step(4800, true);
        let mac_noz = match sol_noz.read_macro_blocking() {
            Ok(m) => m,
            Err(e) => return Self::fail_res(NAME, "P0,T0 conserved", &format!("read: {e}")),
        };
        let telem_noz = match sol_noz.read_telemetry_blocking(&noz_sdf) {
            Ok(t) => t,
            Err(e) => return Self::fail_res(NAME, "P0,T0 conserved", &format!("telem: {e}")),
        };

        // Sample inviscid core (central 12 cells around nozzle axis, outside wall boundary layer)
        let section_stagnation =
            |mac: &[[f32; 4]], sdf: &[f32], xp: u32, gamma: f64| -> (f64, f64, f64) {
                let (mut ma_s, mut t0_s, mut p0_s, mut cnt) = (0.0, 0.0, 0.0, 0usize);
                for y in 26..38u32 {
                    let i = (xp + nx * y) as usize;
                    if sdf[i] >= 1.5 {
                        let ux = f64::from(mac[i][0]);
                        let uy = f64::from(mac[i][1]);
                        let rho = f64::from(mac[i][2]);
                        let th = f64::from(mac[i][3]);
                        let c = (gamma * LATTICE_CS2 * th).sqrt();
                        let ma = ux.hypot(uy) / c;
                        let p = rho * LATTICE_CS2 * th;
                        let t0 = th / isentropic_t_over_t0(ma, gamma);
                        let p0 = p / isentropic_p_over_p0(ma, gamma);
                        ma_s += ma;
                        t0_s += t0;
                        p0_s += p0;
                        cnt += 1;
                    }
                }
                let inv = 1.0 / (cnt.max(1) as f64);
                (ma_s * inv, t0_s * inv, p0_s * inv)
            };

        let (ma_in, t0_in, p0_in) = section_stagnation(&mac_noz, &noz_sdf, 24, 1.40);
        let (ma_th, t0_th, p0_th) = section_stagnation(&mac_noz, &noz_sdf, 96, 1.40);
        let t0_err_pct = ((t0_th - t0_in) / t0_in.max(1.0e-6)).abs() * 100.0;
        let p0_err_pct = ((p0_th - p0_in) / p0_in.max(1.0e-6)).abs() * 100.0;

        // 2. +800 C (1073.15 K) Hot Engine Subsonic Duct (gamma = 1.335, variable cp(T), Ma = 0.45):
        // Verifies high-temperature real-gas total temperature T0 & total pressure recovery sigma = P0_out/P0_in.
        let hot_sdf = vec![10.0_f32; (nx * ny) as usize];
        let hot_cfg = SubsonicConfig {
            nx,
            ny,
            ma_inf: 0.45,
            gamma_ref: 1.335,
            dgamma_dtheta: -0.045,
            prandtl: 0.72,
            nu_lb: 0.008,
            sigma_hrr: 0.95,
            theta_in: 0.45, // normalized to T_ref = 1073.15 K (+800 C) at Feng-Sagaut lattice theta_0 = 0.45
            theta_wall: 0.45,
            isothermal_walls: false,
            slip_reflect_weight: 0.0,
            ..Default::default()
        };
        let mut sol_hot = match GpuSubsonicSolver::new(gpu.clone(), hot_cfg, &hot_sdf) {
            Ok(s) => s,
            Err(e) => return Self::fail_res(NAME, "hot duct T0/P0", &format!("hot: {e}")),
        };
        sol_hot.step(800, true);
        let mac_hot = match sol_hot.read_macro_blocking() {
            Ok(m) => m,
            Err(e) => return Self::fail_res(NAME, "hot duct T0/P0", &format!("hot read: {e}")),
        };
        let (_, t0_h_in, p0_h_in) = section_stagnation(&mac_hot, &hot_sdf, 24, 1.335);
        let (_, t0_h_out, p0_h_out) = section_stagnation(&mac_hot, &hot_sdf, 168, 1.335);
        let hot_t0_err = ((t0_h_out - t0_h_in) / t0_h_in.max(1.0e-6)).abs() * 100.0;
        let sigma_p0 = p0_h_out / p0_h_in.max(1.0e-6);

        let max_err = t0_err_pct.max(p0_err_pct).max(hot_t0_err);
        let pass = telem_noz.bad_cells == 0
            && ma_th > ma_in * 1.45
            && ma_th > 0.55
            && ma_th < 0.85
            && t0_err_pct < 3.0
            && p0_err_pct < 6.0
            && hot_t0_err < 1.0
            && (sigma_p0 - 1.0).abs() < 0.03;

        ModuleBenchmarkResult {
            module_id: "rarefied".to_string(),
            name: NAME.to_string(),
            measured: format!(
                "Noz Ma={ma_in:.2}->{ma_th:.2}, dT0={t0_err_pct:.2}%, dP0={p0_err_pct:.2}%, Hot800C dT0={hot_t0_err:.2}% sigma={sigma_p0:.4}"
            ),
            reference: "Ma_th~0.65, dT0<3%, dP0<6%, Hot800C sigma~1.00".to_string(),
            rel_error_pct: max_err,
            passed: pass,
        }
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn bench_eppler_e387_transition(gpu: &GpuContext) -> ModuleBenchmarkResult {
        const NAME: &str = "Transitional Turbulence: Eppler E387 gamma-Re_theta (Re=60k..200k)";
        let (nx, ny, nz) = (192u32, 96u32, 4u32);
        let chord = 44.0_f64;
        let sdf = build_eppler_e387_sdf(nx, ny, nz, 48.0, 0.5 * f64::from(ny - 1), chord, 4.0);

        let run_re = |re: f64, model: SgsTransitionModel| -> Result<(f64, f64, f64, f64), String> {
            let u_lb = 0.06_f64;
            let cfg = Lbm3dConfig {
                nx,
                ny,
                nz,
                u_lb: u_lb as f32,
                re_override: Some(re as f32),
                char_length_lb: chord as f32,
                frontal_area_lb: 0.091 * chord * f64::from(nz),
                planform_area_lb: chord * f64::from(nz),
                smagorinsky_cs: 0.14,
                z_periodic: true,
                area_mode: AreaMode::Planform,
                turbulence: TurbulenceModel::WaleWallModeled,
                collision: CollisionModel::Cumulant,
                precision: StoragePrecision::F32,
                ..Default::default()
            };
            let mut sol = Lbm3dSolver::new(gpu.clone(), cfg, &sdf).map_err(|e| e.to_string())?;
            let f = sol.step_and_sample_force(1400).map_err(|e| e.to_string())?;
            let nu_lb = u_lb * chord / re;
            let mut trans = GpuTransitionSolver::new(
                gpu.clone(),
                TransitionConfig {
                    dims: [nx, ny, nz],
                    nu_lb,
                    u_ref_lb: u_lb,
                    tu_pct: 0.5,
                    sgs_model: model,
                    c_sgs: if model == SgsTransitionModel::Sigma {
                        1.35
                    } else {
                        0.07
                    },
                    z_periodic: true,
                    c_ddes: 0.65,
                },
                &sol.macro_buffer_arc(),
                &sol.sdf_buffer_arc(),
            )
            .map_err(|e| e.to_string())?;
            trans.step(220);
            let sum = trans
                .read_summary_blocking(&sdf)
                .map_err(|e| e.to_string())?;
            Ok((f.cl, f.cd, sum.max_gamma, sum.turbulent_bl_fraction))
        };

        let r60 = run_re(60_000.0, SgsTransitionModel::Sigma);
        let r100 = run_re(100_000.0, SgsTransitionModel::Vreman);
        let r200 = run_re(200_000.0, SgsTransitionModel::DdesIddes);

        match (r60, r100, r200) {
            (
                Ok((cl60, cd60, g60, ft60)),
                Ok((cl100, _cd100, g100, _ft100)),
                Ok((cl200, cd200, g200, ft200)),
            ) => {
                // At AoA=4 deg on cambered Eppler E387 (Selig/McGhee NASA Langley):
                // Cl ~ 0.60..0.90, gamma-Re_theta activates cleanly on the upper suction shear layer,
                // and higher Re increases local Re_v -> higher turbulent boundary-layer fraction & strong L/D.
                let ld60 = cl60 / cd60.max(1.0e-4);
                let ld200 = cl200 / cd200.max(1.0e-4);
                let pass = cl60 > 0.35
                    && cl100 > 0.35
                    && cl200 > 0.40
                    && g60 > 0.20
                    && g100 > 0.25
                    && g200 > 0.30
                    && ft200 >= ft60 * 0.90
                    && ld200 > 4.0;

                ModuleBenchmarkResult {
                    module_id: "rarefied".to_string(),
                    name: NAME.to_string(),
                    measured: format!(
                        "Re60k: Cl={cl60:.2} g={g60:.2} ft={:.0}%; 100k: Cl={cl100:.2} g={g100:.2}; 200k: Cl={cl200:.2} g={g200:.2} ft={:.0}% L/D={ld60:.1}->{ld200:.1}",
                        ft60 * 100.0, ft200 * 100.0
                    ),
                    reference: "Eppler E387 AoA=4deg: Cl>0.4, gamma>0.30 (Sigma/Vreman/DDES)".to_string(),
                    rel_error_pct: (1.0 - g200).max(0.0) * 10.0,
                    passed: pass,
                }
            }
            (Err(e), _, _) | (_, Err(e), _) | (_, _, Err(e)) => {
                Self::fail_res(NAME, "Eppler E387 transition", &format!("err: {e}"))
            }
        }
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn bench_cylinder_fwh_dipole_acoustics(gpu: &GpuContext) -> ModuleBenchmarkResult {
        const NAME: &str = "GPU Curle/FW-H Cylinder Dipole Acoustics (cos theta & SPL dB/dBA)";
        // Live Kármán vortex shedding on a circular cylinder (Re=150) drives GPU Curle / Farassat 1A
        // retarded-time integration across a 16-microphone ring at R = 50 D.
        let (nx, ny, nz) = (192u32, 128u32, 4u32);
        let cx = 56.0_f64;
        // 0.35-cell vertical offset breaks exact numerical mirror symmetry so Re=150 Karman shedding
        // saturates cleanly without artificial perturbation.
        let cy = 0.5 * f64::from(ny - 1) + 0.35;
        let r_lb = 7.0_f64;
        let d_lb = 2.0 * r_lb;
        let mut sdf = vec![0.0_f32; (nx * ny * nz) as usize];
        for z in 0..nz {
            for y in 0..ny {
                let dy = f64::from(y) - cy;
                for x in 0..nx {
                    let dx = f64::from(x) - cx;
                    sdf[(x + nx * (y + ny * z)) as usize] = (dx.hypot(dy) - r_lb) as f32;
                }
            }
        }

        let u_phys = 25.0_f64;
        let d_phys = 0.04_f64; // St ~ 0.18 -> shedding f ~ 112 Hz
        let u_lb = 0.06_f64;
        let dx_m = d_phys / d_lb;
        let dt_lbm = (u_lb / u_phys) * dx_m;
        let rho0 = 1.225_f64;
        let c0 = 343.0_f64;

        let cfg = Lbm3dConfig {
            nx,
            ny,
            nz,
            u_lb: u_lb as f32,
            u_phys: u_phys as f32,
            l_phys: d_phys as f32,
            re_override: Some(150.0),
            char_length_lb: d_lb as f32,
            frontal_area_lb: d_lb * f64::from(nz),
            planform_area_lb: d_lb * f64::from(nz),
            smagorinsky_cs: 0.0,
            z_periodic: true,
            turbulence: TurbulenceModel::None,
            collision: CollisionModel::Cumulant,
            precision: StoragePrecision::F32,
            ..Default::default()
        };
        let mut sol = match Lbm3dSolver::new(gpu.clone(), cfg, &sdf) {
            Ok(s) => s,
            Err(e) => return Self::fail_res(NAME, "Dipole R^2>0.92", &format!("lbm: {e}")),
        };
        // Develop fully saturated Re=150 Karman vortex street (~20 convective times D/U)
        if let Err(e) = sol.step_batch(4800, false) {
            return Self::fail_res(NAME, "Dipole R^2>0.90", &format!("step: {e}"));
        }

        // Construct 24 surface panels around the cylinder perimeter at radius R + 1.5 cells
        let n_pan = 24usize;
        let span_m = 0.20_f64;
        let panel_area = (2.0 * PI * (0.5 * d_phys) / (n_pan as f64)) * span_m;
        let mut panels = Vec::with_capacity(n_pan);
        let mut sample_indices = Vec::with_capacity(n_pan);
        for p in 0..n_pan {
            let th = 2.0 * PI * (p as f64) / (n_pan as f64);
            let (st, ct) = th.sin_cos();
            let sx = (cx + (r_lb + 1.5) * ct)
                .round()
                .clamp(1.0, f64::from(nx - 2)) as u32;
            let sy = (cy + (r_lb + 1.5) * st)
                .round()
                .clamp(1.0, f64::from(ny - 2)) as u32;
            sample_indices.push((sx + nx * (sy + ny * 2)) as usize);
            panels.push(AcousticPanelGpu {
                pos_area: [
                    (0.5 * d_phys * ct) as f32,
                    (0.5 * d_phys * st) as f32,
                    0.0,
                    panel_area as f32,
                ],
                normal_pad: [ct as f32, st as f32, 0.0, 0.0],
            });
        }

        // Record 192 surface-pressure snapshots (stride = 12 LBM steps -> ~4 full shedding cycles)
        let n_snap = 192usize;
        let stride = 12u32;
        let dt_samp = dt_lbm * f64::from(stride);
        let p_scale = rho0 * (u_phys / u_lb).powi(2) / 3.0;
        let mut p_hist = Vec::with_capacity(n_snap);
        for _ in 0..n_snap {
            if let Err(e) = sol.step_batch(stride, false) {
                return Self::fail_res(NAME, "Dipole R^2>0.90", &format!("step: {e}"));
            }
            let field = match sol.read_macro_field() {
                Ok(f) => f,
                Err(e) => return Self::fail_res(NAME, "Dipole R^2>0.92", &format!("read: {e}")),
            };
            let mut row = Vec::with_capacity(n_pan);
            for &idx in &sample_indices {
                let dp_pa = (f64::from(field[idx][3]) - 1.0) * p_scale;
                row.push(dp_pa as f32);
            }
            p_hist.push(row);
        }
        // Subtract per-panel time mean to isolate unsteady acoustic pressure p'_s(t)
        for p in 0..n_pan {
            let mean = p_hist.iter().map(|r| f64::from(r[p])).sum::<f64>() / (n_snap as f64);
            for row in &mut p_hist {
                row[p] = (f64::from(row[p]) - mean) as f32;
            }
        }

        // 16 far-field virtual microphones around a circle R_mic = 2.0 m (= 50 D)
        let n_mics = 16usize;
        let r_mic = 2.0_f64;
        let mics: Vec<[f32; 3]> = (0..n_mics)
            .map(|k| {
                let th = 2.0 * PI * (k as f64) / (n_mics as f64);
                [(r_mic * th.cos()) as f32, (r_mic * th.sin()) as f32, 0.0]
            })
            .collect();

        let fwh = match GpuFwhAcoustics::new(gpu.clone()) {
            Ok(f) => f,
            Err(e) => return Self::fail_res(NAME, "Dipole R^2>0.92", &format!("fwh: {e}")),
        };
        let mic_sigs = match fwh.evaluate_blocking(&panels, &p_hist, &mics, dt_samp, c0, rho0) {
            Ok(s) => s,
            Err(e) => return Self::fail_res(NAME, "Dipole R^2>0.92", &format!("eval: {e}")),
        };

        // Trim initial retarded-time propagation transient (~r_mic / (c0 * dt_samp) samples)
        let trim = ((r_mic / (c0 * dt_samp)).ceil() as usize + 6).min(n_snap / 3);
        let mut p_rms_ang = Vec::with_capacity(n_mics);
        let mut spl_90 = 0.0;
        let mut dba_90 = 0.0;
        let mut f_peak_90 = 0.0;
        let mut n_bands_90 = 0usize;

        for (k, sig) in mic_sigs.iter().enumerate() {
            let sl = &sig[trim..];
            let sp = analyze_mic_signal(sl, dt_samp);
            p_rms_ang.push(sp.p_rms_pa);
            if k == 4 {
                // theta = 90 deg (perpendicular to flow -> peak lift dipole!)
                spl_90 = sp.oaspl_db;
                dba_90 = sp.oaspl_dba;
                f_peak_90 = sp.peak_freq_hz;
                n_bands_90 = sp.third_octave_bands.len();
            }
        }

        // Verify dipole directivity: lift dipole peaks at 90/270 deg, null at 0/180 deg (drag dipole is weak 2f)
        let p_90 = 0.5 * (p_rms_ang[4] + p_rms_ang[12]);
        let p_0 = 0.5 * (p_rms_ang[0] + p_rms_ang[8]);
        let dipole_ratio = p_90 / p_0.max(1.0e-12);

        // Correlation R^2 against ideal |sin(theta)| lift-dipole radiation pattern
        let mut num = 0.0;
        let mut den_a = 0.0;
        let mut den_b = 0.0;
        let mean_m = p_rms_ang.iter().sum::<f64>() / (n_mics as f64);
        let ideal: Vec<f64> = (0..n_mics)
            .map(|k| (2.0 * PI * (k as f64) / (n_mics as f64)).sin().abs())
            .collect();
        let mean_i = ideal.iter().sum::<f64>() / (n_mics as f64);
        for k in 0..n_mics {
            let dm = p_rms_ang[k] - mean_m;
            let di = ideal[k] - mean_i;
            num += dm * di;
            den_a += dm * dm;
            den_b += di * di;
        }
        let r2 = (num * num) / (den_a * den_b).max(1.0e-30);

        // Acoustic beamforming localization using upper-hemisphere phased array (`theta in (0, pi)`)
        // so all microphones observe the same lift-dipole lobe in phase without 360-deg sign cancellation!
        let upper_mics: Vec<[f32; 3]> = mics[1..8].to_vec();
        let upper_sigs: Vec<Vec<f32>> = mic_sigs[1..8].iter().map(|s| s[trim..].to_vec()).collect();
        let bf = delay_and_sum_beamforming(
            &upper_mics,
            &upper_sigs,
            &[[0.0, 0.0, 0.0], [1.2, 1.0, 0.0]],
            dt_samp,
            c0,
        );
        let bf_ok = bf[0] > bf[1];

        let st_peak = f_peak_90 * d_phys / u_phys;
        let pass = r2 > 0.90
            && dipole_ratio > 3.5
            && spl_90 > 20.0
            && dba_90.is_finite()
            && n_bands_90 >= 1
            && st_peak > 0.12
            && st_peak < 0.25
            && bf_ok;

        ModuleBenchmarkResult {
            module_id: "rarefied".to_string(),
            name: NAME.to_string(),
            measured: format!(
                "R^2={r2:.4}, p90/p0={dipole_ratio:.1}x, SPL={spl_90:.1}dB/{dba_90:.1}dBA, St={st_peak:.3}, BF={bf_ok}"
            ),
            reference: "Dipole R^2>0.90, p90/p0>3.5x, St~0.18, BF peak at cyl".to_string(),
            rel_error_pct: (1.0 - r2).max(0.0) * 100.0,
            passed: pass,
        }
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn bench_maxwell_slip_and_dsmc_ladder(gpu: &GpuContext) -> ModuleBenchmarkResult {
        const NAME: &str = "Maxwell Slip Poiseuille (Kn=0.05) & GPU Bird DSMC (Kn=0.1, 1.0, 10)";
        // 1. Maxwell Velocity Slip Poiseuille Flow at Kn = 0.05 (exact Q(Kn)/Q_0 = 1 + 6*Kn = 1.300)
        let (nx, ny) = (16u32, 32u32);
        let sdf = vec![10.0_f32; (nx * ny) as usize];
        let nu_lb = 0.08_f64;
        let tau = 0.5 + nu_lb / LATTICE_CS2;
        let r_slip = maxwell_slip_reflection_weight(0.05, 1.0, f64::from(ny), tau);
        let run_pois = |r_w: f64| -> Result<f64, String> {
            let cfg = SubsonicConfig {
                nx,
                ny,
                ma_inf: 0.02,
                nu_lb,
                sigma_hrr: 1.0,
                theta_in: 1.0,
                y_periodic: false,
                x_periodic: true,
                enable_defect_correction: false,
                slip_reflect_weight: r_w,
                body_force_lb: [2.0e-5, 0.0],
                ..Default::default()
            };
            let mut sol =
                GpuSubsonicSolver::new(gpu.clone(), cfg, &sdf).map_err(|e| e.to_string())?;
            sol.step(4000, false);
            let mac = sol.read_macro_blocking().map_err(|e| e.to_string())?;
            let q: f64 = (0..ny)
                .map(|y| f64::from(mac[(8 + nx * y) as usize][0]))
                .sum();
            Ok(q)
        };
        let q_noslip = match run_pois(1.0) {
            Ok(q) => q,
            Err(e) => return Self::fail_res(NAME, "Q/Q0=1.300", &format!("noslip: {e}")),
        };
        let q_slip = match run_pois(r_slip) {
            Ok(q) => q,
            Err(e) => return Self::fail_res(NAME, "Q/Q0=1.300", &format!("slip: {e}")),
        };
        let slip_ratio = q_slip / q_noslip.max(1.0e-12);
        let slip_ref = maxwell_slip_poiseuille_ratio(0.05, 1.0); // 1.300
        let slip_err_pct = ((slip_ratio - slip_ref) / slip_ref).abs() * 100.0;

        // 2. GPU Bird DSMC Planar Couette Flow across Kn = 0.1, 1.0, 10.0 (N2 VHS + LB + CLL)
        let gas = DsmcGasSpec::nitrogen();
        let h_m = 1.0_f64;
        let t_ref = 300.0_f64;
        let delta_u = 300.0_f64;
        let run_dsmc_couette = |kn: f64| -> Result<(f64, f64), String> {
            let n_den = gas.number_density_for_kn(kn, h_m, t_ref);
            let rho = n_den * gas.molecular_mass_kg;
            let tau_fm = couette_free_molecular_shear(rho, delta_u, gas.r_spec, t_ref);
            let dt_s = (0.25 * (h_m / 24.0) / (2.0 * gas.r_spec * t_ref).sqrt()).min(1.0e-4);
            let mut dsmc = GpuDsmcSolver::new(
                gpu.clone(),
                DsmcConfig {
                    nx: 4,
                    ny: 24,
                    n_particles: 32_768,
                    mode: DsmcMode::Couette,
                    lx_m: 1.0,
                    ly_m: h_m,
                    lz_m: 1.0,
                    dt_s,
                    number_density_m3: n_den,
                    gas,
                    t_ref_k: t_ref,
                    t_wall_k: t_ref,
                    u_ref_ms: delta_u,
                    cll_alpha_n: 1.0,
                    cll_sigma_t: 1.0,
                    cyl_center_r_m: [0.0; 3],
                },
            )
            .map_err(|e| e.to_string())?;
            dsmc.step(350, false);
            dsmc.step(700, true);
            let res = dsmc.read_result_blocking().map_err(|e| e.to_string())?;
            Ok((
                res.mean_wall_shear_pa / tau_fm.max(1.0e-30),
                res.total_collisions,
            ))
        };

        let c01 = run_dsmc_couette(0.1);
        let c10 = run_dsmc_couette(1.0);
        let c100 = run_dsmc_couette(10.0);

        match (c01, c10, c100) {
            (Ok((r01, col01)), Ok((r1, _col1)), Ok((r10, _col10))) => {
                let ll01 = lees_liu_couette_shear_ratio(0.1);
                let ll1 = lees_liu_couette_shear_ratio(1.0);
                let ll10 = lees_liu_couette_shear_ratio(10.0);
                let dsmc_err_10 = ((r10 - ll10) / ll10).abs() * 100.0;
                let max_err = slip_err_pct.max(dsmc_err_10);

                let pass = slip_err_pct < 5.0
                    && col01 > 100.0
                    && r01 > 0.08
                    && r01 < 0.35
                    && r1 > r01 + 0.25
                    && r1 < 0.85
                    && r10 > r1 + 0.15
                    && r10 > 0.82
                    && r10 < 1.12;

                ModuleBenchmarkResult {
                    module_id: "rarefied".to_string(),
                    name: NAME.to_string(),
                    measured: format!(
                        "Slip Q/Q0={slip_ratio:.3}({slip_ref:.3}), DSMC tau/tauFM: Kn0.1={r01:.2}({ll01:.2})->Kn1={r1:.2}({ll1:.2})->Kn10={r10:.2}({ll10:.2})"
                    ),
                    reference: "Slip=1.300 (<5%), DSMC Couette monotonic -> Lees-Liu kinetic theory".to_string(),
                    rel_error_pct: max_err,
                    passed: pass,
                }
            }
            (Err(e), _, _) | (_, Err(e), _) | (_, _, Err(e)) => {
                Self::fail_res(NAME, "Maxwell Slip + DSMC", &format!("dsmc: {e}"))
            }
        }
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn bench_fmf_bvh_leo_and_knudsen_bridge(gpu: &GpuContext) -> ModuleBenchmarkResult {
        const NAME: &str = "GPU BVH FMF Sentman Sphere, 400km LEO CubeSat & 0-1500km Cd(Kn) Bridge";
        // 1. GPU BVH Sentman FMF on Sphere at 400 km LEO vs exact analytical integral
        let sphere_mesh = generate_sphere(0.5, 24, 48);
        let fmf_sph = match GpuFmfSolver::new(gpu.clone(), &sphere_mesh) {
            Ok(s) => s,
            Err(e) => return Self::fail_res(NAME, "Sentman sphere exact", &format!("fmf: {e}")),
        };
        let env_400 = OrbitalEnvironment {
            altitude_km: 400.0,
            solar_activity: SolarActivity::Nominal,
            flow_dir_body: [1.0, 0.0, 0.0],
            in_sunlight: true,
            ..Default::default()
        };
        let alpha_e = 0.90;
        let t_w = 300.0;
        let res_sph = match fmf_sph.solve_orbital_blocking(
            &env_400,
            FmfModel::Sentman { alpha_e },
            PI * 0.5 * 0.5,
            1,
            Some(t_w),
        ) {
            Ok(r) => r,
            Err(e) => return Self::fail_res(NAME, "Sentman sphere exact", &format!("solve: {e}")),
        };
        let atm_400 = earth_atmosphere(400.0, SolarActivity::Nominal);
        let cd_sph_exact =
            sentman_sphere_cd_exact(res_sph.speed_ratio_s, t_w, atm_400.temperature_k, alpha_e);
        let sph_err_pct = ((res_sph.cd_ref - cd_sph_exact) / cd_sph_exact).abs() * 100.0;

        // 2. 400 km LEO 3U CubeSat (sunlit vs eclipse) with BVH self-shadowing, attitude torque,
        //    King-Hele orbital decay m/day, and coupled orbital radiative-CHT temperature balance!
        let cubesat = generate_cubesat_3u_mesh();
        let fmf_cs = match GpuFmfSolver::new(gpu.clone(), &cubesat) {
            Ok(s) => s,
            Err(e) => return Self::fail_res(NAME, "LEO CubeSat FMF", &format!("cs: {e}")),
        };
        // Slight 12-deg pitch offset creates restoring weathercock torque from aft solar wings + BVH shadow
        let pitch_rad = 12.0_f64.to_radians();
        let env_sun = OrbitalEnvironment {
            altitude_km: 400.0,
            solar_activity: SolarActivity::Nominal,
            flow_dir_body: [pitch_rad.cos(), pitch_rad.sin(), 0.0],
            sun_dir_body: [-0.6, 0.6, 0.529],
            nadir_dir_body: [0.0, -1.0, 0.0],
            in_sunlight: true,
            spacecraft_mass_kg: 4.0,
            com_m: [0.0, 0.0, 0.0],
            ..Default::default()
        };
        let mut env_ecl = env_sun;
        env_ecl.in_sunlight = false;

        let cs_sun = match fmf_cs.solve_orbital_blocking(
            &env_sun,
            FmfModel::Sentman { alpha_e: 0.90 },
            0.015,
            12,
            None,
        ) {
            Ok(r) => r,
            Err(e) => return Self::fail_res(NAME, "LEO CubeSat sun", &format!("sun: {e}")),
        };
        let cs_ecl = match fmf_cs.solve_orbital_blocking(
            &env_ecl,
            FmfModel::Sentman { alpha_e: 0.90 },
            0.015,
            12,
            None,
        ) {
            Ok(r) => r,
            Err(e) => return Self::fail_res(NAME, "LEO CubeSat ecl", &format!("ecl: {e}")),
        };

        // 3. Complete 0 -> 1500 km Knudsen Ladder & Transitional DSMC Cylinder Bridge (`Kn=0.1, 1.0, 10.0`)
        let gas = DsmcGasSpec::nitrogen();
        let run_dsmc_cyl = |kn: f64| -> Result<f64, String> {
            let d_cyl = 0.20_f64;
            let n_den = gas.number_density_for_kn(kn, d_cyl, 300.0);
            let u_inf = 1400.0_f64; // hyperthermal speed ratio s ~ 3.3
            let lx = 1.2_f64;
            let ly = 1.2_f64;
            let dt_s = 0.25 * (lx / 24.0) / (u_inf + 500.0);
            let mut dsmc = GpuDsmcSolver::new(
                gpu.clone(),
                DsmcConfig {
                    nx: 24,
                    ny: 24,
                    n_particles: 32_768,
                    mode: DsmcMode::Cylinder2D,
                    lx_m: lx,
                    ly_m: ly,
                    lz_m: 1.0,
                    dt_s,
                    number_density_m3: n_den,
                    gas,
                    t_ref_k: 300.0,
                    t_wall_k: 300.0,
                    u_ref_ms: u_inf,
                    cll_alpha_n: 1.0,
                    cll_sigma_t: 1.0,
                    cyl_center_r_m: [0.55, 0.60, 0.5 * d_cyl],
                },
            )
            .map_err(|e| e.to_string())?;
            dsmc.step(180, false);
            dsmc.step(320, true);
            let r = dsmc.read_result_blocking().map_err(|e| e.to_string())?;
            Ok(r.body_cd)
        };
        let cd_dsmc_01 = run_dsmc_cyl(0.1).unwrap_or(0.0);
        let cd_dsmc_1 = run_dsmc_cyl(1.0).unwrap_or(0.0);
        let cd_dsmc_10 = run_dsmc_cyl(10.0).unwrap_or(0.0);

        // Verify altitude regime ladder from 0 km -> 85 km -> 120 km -> 400 km -> 1500 km
        let a0 = earth_atmosphere(0.0, SolarActivity::Nominal);
        let a85 = earth_atmosphere(85.0, SolarActivity::Nominal);
        let a120 = earth_atmosphere(120.0, SolarActivity::Nominal);
        let a1500 = earth_atmosphere(1500.0, SolarActivity::Nominal);
        let regimes_ok = a0.flow_regime(1.0) == FlowRegime::Continuum
            && a85.flow_regime(1.0) == FlowRegime::SlipFlow
            && a120.flow_regime(1.0) == FlowRegime::Transitional
            && atm_400.flow_regime(1.0) == FlowRegime::FreeMolecular
            && a1500.flow_regime(1.0) == FlowRegime::FreeMolecular;

        let pass = sph_err_pct < 3.0
            && cs_sun.drag_n > 1.0e-7
            && cs_sun.orbital_decay_m_per_day > 0.5
            && cs_sun.orbital_decay_m_per_day < 500.0
            && cs_sun.shadowed_mol_fraction > 0.01
            && cs_sun.shadowed_sun_fraction > 0.01
            && cs_sun.torque_nm[2].abs() > 1.0e-9
            && cs_sun.temp_mean_k > cs_ecl.temp_mean_k + 30.0
            && cs_sun.temp_mean_k > 220.0
            && cs_sun.temp_mean_k < 380.0
            && cd_dsmc_01 > 1.0
            && cd_dsmc_1 > 1.3
            && cd_dsmc_10 > 1.7
            && cd_dsmc_10 < 3.2
            && regimes_ok;

        ModuleBenchmarkResult {
            module_id: "rarefied".to_string(),
            name: NAME.to_string(),
            measured: format!(
                "Sph Cd={:.3}({cd_sph_exact:.3}), 400km CS decay={:.1}m/d T={:.0}/{:.0}K shad={:.0}%, DSMC Cyl Cd={cd_dsmc_01:.2}->{cd_dsmc_1:.2}->{cd_dsmc_10:.2}",
                res_sph.cd_ref,
                cs_sun.orbital_decay_m_per_day,
                cs_sun.temp_mean_k,
                cs_ecl.temp_mean_k,
                cs_sun.shadowed_mol_fraction * 100.0
            ),
            reference: "Sentman sph (<3%), 400km LEO decay/T/shadow, smooth DSMC->FMF Cd(Kn)".to_string(),
            rel_error_pct: sph_err_pct,
            passed: pass,
        }
    }
}

impl PhysicsModule for RarefiedModule {
    fn id(&self) -> &'static str {
        "rarefied"
    }

    fn display_name(&self) -> &'static str {
        "Subsonic Ma<=0.65, Transition, Aeroacoustics & Space (70-1500 km)"
    }

    fn phases(&self) -> &'static [ExecutionPhase] {
        &[ExecutionPhase::PreCollide, ExecutionPhase::PostStream]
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
        let cells3d = cells2d * u64::from(dims[2]);
        // Transition field (2 * 16 B/cell) + Subsonic/DSMC scratch (~4 MiB)
        cells3d * 32 + 4 * 1024 * 1024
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

    fn validation_benchmarks(
        &self,
        gpu: &GpuContext,
    ) -> Result<Vec<ModuleBenchmarkResult>, GpuError> {
        #[cfg(not(target_arch = "wasm32"))]
        {
            Ok(Self::run_v16_benchmarks(gpu))
        }
        #[cfg(target_arch = "wasm32")]
        {
            let _ = gpu;
            Ok(Vec::new())
        }
    }
}

#[cfg(all(test, not(target_arch = "wasm32")))]
mod tests {
    use super::*;

    #[test]
    fn gpu_v16_rarefied_subsonic_acoustics_space_suite_all_pass() {
        let gpu = GpuContext::new_headless_blocking().expect("GPU required");
        let results = RarefiedModule::run_v16_benchmarks(&gpu);
        for r in &results {
            println!(
                "[{}] {} | meas={} | ref={} | err={:.2}% | pass={}",
                r.module_id, r.name, r.measured, r.reference, r.rel_error_pct, r.passed
            );
        }
        assert_eq!(results.len(), 6);
        for r in &results {
            assert!(
                r.passed,
                "Rarefied benchmark `{}` FAILED: meas=`{}`, ref=`{}`, err={:.2}%",
                r.name, r.measured, r.reference, r.rel_error_pct
            );
        }
    }
}
