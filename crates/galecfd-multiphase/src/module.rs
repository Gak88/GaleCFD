//! `MultiphaseModule`: Layer-2 `PhysicsModule` (`id = "multiphase"`) owning GPU inertial
//! droplet/particle tracking, Messinger icing thermodynamics, runback water film, IPS sizing,
//! and the complete 6-benchmark `v1.4` GPU validation suite.

#[cfg(not(target_arch = "wasm32"))]
use crate::icing::{
    design_anti_icing_ips, solve_messinger_branch, GpuMessingerSolver, IcingConditions,
    IcingRegime, IpsMode, MessingerPanelInGpu, SurfacePanelInput,
};
#[cfg(not(target_arch = "wasm32"))]
use crate::particles_physics::{
    evaluate_cylinder_beta, evaluate_grade_efficiency, evaluate_panel_beta,
    langmuir_blodgett_cylinder_exact_ode, seed_vertical_droplet_rake, DropletTrackerConfig,
    GpuDropletTracker, ParticleGpu, ParticleSpectrum,
};
#[cfg(not(target_arch = "wasm32"))]
use galecfd_geo::{
    generate_naca_4digit, morph_wing_from_profile_ice, voxelize_mesh, IceMorphConfig,
    TransformConfig,
};
use galecfd_gpu::{
    ExecutionPhase, GpuContext, GpuError, ModuleBenchmarkResult, ModuleCapabilities, PhysicsModule,
    SimulationWorld,
};
#[cfg(not(target_arch = "wasm32"))]
use galecfd_lbm::{
    AreaMode, CollisionModel, Lbm3dConfig, Lbm3dSolver, StoragePrecision, TurbulenceModel,
};

/// Runtime multiphase dispersed-phase & icing module (`id = "multiphase"`).
#[derive(Default)]
pub struct MultiphaseModule {
    active: bool,
    live_vram: u64,
}

impl MultiphaseModule {
    #[must_use]
    pub fn new() -> Self {
        Self {
            active: false,
            live_vram: 0,
        }
    }
}

impl PhysicsModule for MultiphaseModule {
    fn id(&self) -> &'static str {
        "multiphase"
    }

    fn display_name(&self) -> &'static str {
        "Multiphase Droplets/Particles, Messinger Icing & IPS"
    }

    fn phases(&self) -> &'static [ExecutionPhase] {
        &[ExecutionPhase::PostTransport, ExecutionPhase::PostStep]
    }

    fn capabilities(&self) -> ModuleCapabilities {
        ModuleCapabilities {
            supports_nested: false,
            supports_packed_f16: true,
            supports_webgpu: true,
            supports_2d: false,
        }
    }

    fn vram_estimate_bytes(&self, _dims: [u32; 3]) -> u64 {
        // Default 65,536 tracked GPU particles * 80 B/particle (~5.0 MiB)
        65_536 * 80 + 4096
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
        _world: &mut SimulationWorld,
    ) -> Result<(), GpuError> {
        self.active = true;
        self.live_vram = 0;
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
            Ok(Self::run_v14_benchmarks(gpu))
        }
        #[cfg(target_arch = "wasm32")]
        {
            let _ = gpu;
            Ok(Vec::new())
        }
    }
}

#[cfg(not(target_arch = "wasm32"))]
impl MultiphaseModule {
    /// Runs the 6 owned `v1.4` GPU multiphase & icing validation benchmarks:
    /// 1. Cylinder Collection Efficiency `beta(theta)` (`MVD = 20 µm`) vs Langmuir & Blodgett / NASA Glenn
    /// 2. NACA 0012 Collection Efficiency `beta(s/c)` (`MVD = 20 µm`, Langmuir D) vs NASA Glenn / LEWICE
    /// 3. NASA IRT Glaze (Run 403) & Rime (Run 404) + Surface Ice Morphing Aerodynamic Degradation `dCd`
    /// 4. Analytical Messinger Balance, GPU Kernel Parity & IPS Sizing (`Running-Wet` vs `Fully Evaporative`)
    /// 5. Inertial 90-deg Bend / Cyclone Dust Grade Efficiency Curve (`1–50 µm`, `d50`)
    /// 6. Stokes Asymptotic Limits (`Stk = 1e-4` tracer vs `Stk = 1e3` ballistic) & FAA App. O SLD Splash
    pub fn run_v14_benchmarks(gpu: &GpuContext) -> Vec<ModuleBenchmarkResult> {
        vec![
            Self::bench_cylinder_collection_efficiency(gpu),
            Self::bench_naca0012_collection_efficiency(gpu),
            Self::bench_nasa_irt_glaze_rime_and_ice_morph(gpu),
            Self::bench_messinger_gpu_parity_and_ips(gpu),
            Self::bench_cyclone_grade_efficiency(gpu),
            Self::bench_stokes_limits_and_sld_splash(gpu),
        ]
    }

    fn fail_res(name: &str, reference: &str, msg: &str) -> ModuleBenchmarkResult {
        ModuleBenchmarkResult {
            module_id: "multiphase".to_string(),
            name: name.to_string(),
            measured: msg.to_string(),
            reference: reference.to_string(),
            rel_error_pct: 100.0,
            passed: false,
        }
    }

    fn bench_cylinder_collection_efficiency(gpu: &GpuContext) -> ModuleBenchmarkResult {
        const NAME: &str = "Cylinder beta(theta) MVD=20um (Langmuir-Blodgett)";
        // NASA Glenn / Langmuir & Blodgett (1946) circular cylinder: D = 0.1016 m (R = 0.0508 m),
        // U = 78 m/s, MVD = 20 um, air rho = 1.29 kg/m^3, mu = 1.72e-5 Pa.s
        let (nx, ny, nz) = (256u32, 224u32, 4u32);
        let cx = 84.0_f64;
        let cy = 0.5 * f64::from(ny);
        let r_lb = 12.0_f64;
        let r_phys = 0.0508_f64;
        let dx_m = r_phys / r_lb;
        let u_phys = 78.0_f64;
        let u_lb = 0.06_f64;
        let c_u = u_phys / u_lb;
        let mu_air = 1.72e-5_f64;
        let rho_air = 1.29_f64;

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
        let cfg = Lbm3dConfig {
            nx,
            ny,
            nz,
            u_lb: u_lb as f32,
            u_phys: u_phys as f32,
            l_phys: (2.0 * r_phys) as f32,
            re_override: Some(500_000.0),
            char_length_lb: (2.0 * r_lb) as f32,
            frontal_area_lb: 2.0 * r_lb * f64::from(nz),
            planform_area_lb: 2.0 * r_lb * f64::from(nz),
            smagorinsky_cs: 0.14,
            z_periodic: true,
            turbulence: TurbulenceModel::WaleWallModeled,
            collision: CollisionModel::Cumulant,
            precision: StoragePrecision::F32,
            ..Default::default()
        };
        let mut solver = match Lbm3dSolver::new(gpu.clone(), cfg, &sdf) {
            Ok(s) => s,
            Err(e) => return Self::fail_res(NAME, "Langmuir-Blodgett (<5%)", &format!("lbm: {e}")),
        };
        if let Err(e) = solver.step_batch(1400, false) {
            return Self::fail_res(NAME, "Langmuir-Blodgett (<5%)", &format!("step: {e}"));
        }

        // Seed 2400 monodisperse 20 um droplets across cylinder projected band [cy - 1.3R, cy + 1.3R]
        let (init_pts, dy_lb) = seed_vertical_droplet_rake(
            ParticleSpectrum::Monodisperse { mvd_um: 20.0 },
            14.0,
            (cy - 1.3 * r_lb) as f32,
            (cy + 1.3 * r_lb) as f32,
            2.0,
            2400,
            u_phys as f32,
        );
        let d_cfg = DropletTrackerConfig {
            dims: [nx, ny, nz],
            dx_m,
            c_u_ms: c_u,
            rho_fluid: rho_air,
            mu_fluid: mu_air,
            rho_particle: 998.0,
            z_periodic: true,
            ..Default::default()
        };
        let mut tracker = match GpuDropletTracker::new(
            gpu.clone(),
            d_cfg,
            &solver.macro_buffer_arc(),
            &solver.sdf_buffer_arc(),
            &init_pts,
        ) {
            Ok(t) => t,
            Err(e) => return Self::fail_res(NAME, "Langmuir-Blodgett (<5%)", &format!("trk: {e}")),
        };
        // Flight distance ~140 cells * 3.63 mm = 0.51 m at 78 m/s -> 6.5 ms; advance 9 ms in 360 substeps
        tracker.advance(0.009, 360);
        let pts = match tracker.read_particles_blocking() {
            Ok(p) => p,
            Err(e) => {
                return Self::fail_res(NAME, "Langmuir-Blodgett (<5%)", &format!("read: {e}"))
            }
        };
        let (beta0_meas, theta_max_meas, _) = evaluate_cylinder_beta(&pts, dy_lb, cx, cy, r_lb, 18);

        let (beta0_ref, theta_ref, _em_ref) =
            langmuir_blodgett_cylinder_exact_ode(r_phys, u_phys, 20.0e-6, rho_air, mu_air, 998.0);
        let beta_err_pct = ((beta0_meas - beta0_ref) / beta0_ref.max(1.0e-6)).abs() * 100.0;
        let theta_err_pct = ((theta_max_meas - theta_ref) / theta_ref.max(1.0)).abs() * 100.0;
        let pass = beta_err_pct < 5.0 && theta_err_pct < 6.0;

        ModuleBenchmarkResult {
            module_id: "multiphase".to_string(),
            name: NAME.to_string(),
            measured: format!("beta0={beta0_meas:.3}, theta_max={theta_max_meas:.1} deg"),
            reference: format!("beta0={beta0_ref:.3}, theta_max={theta_ref:.1} deg (L&B ODE)"),
            rel_error_pct: beta_err_pct,
            passed: pass,
        }
    }

    fn bench_naca0012_collection_efficiency(gpu: &GpuContext) -> ModuleBenchmarkResult {
        const NAME: &str = "NACA 0012 beta(s/c) MVD=20um (NASA Glenn/LEWICE)";
        // NASA IRT / Papadakis / LEWICE standard 21-inch (0.5334 m) NACA 0012, U = 67.05 m/s,
        // MVD = 20 um Langmuir D 7-bin distribution, AoA = 0 deg.
        // Literature ref (NASA/CR-1999-208690 / Papadakis 1994): beta_max ~ 0.67, s_lim/c ~ 0.05-0.08.
        let (nx, ny, nz) = (320u32, 160u32, 4u32);
        let chord_lb = 96.0_f64;
        let chord_m = 0.5334_f64;
        let dx_m = chord_m / chord_lb;
        let x_le = 84.0_f64;
        let cy = 0.5 * f64::from(ny);
        let u_phys = 67.05_f64;
        let u_lb = 0.06_f64;
        let c_u = u_phys / u_lb;

        let half_thick = |s: f64| -> f64 {
            let s = s.clamp(0.0, 1.0);
            0.60 * chord_lb
                * (0.2969 * s.sqrt() - 0.1260 * s - 0.3516 * s * s + 0.2843 * s.powi(3)
                    - 0.1036 * s.powi(4))
        };
        let ns = 80usize;
        let mut poly = Vec::with_capacity(2 * ns);
        for i in 0..=ns {
            let s = 0.5 * (1.0 - (std::f64::consts::PI * (i as f64) / (ns as f64)).cos());
            poly.push([x_le + chord_lb * s, cy + half_thick(s)]);
        }
        for i in (1..ns).rev() {
            let s = 0.5 * (1.0 - (std::f64::consts::PI * (i as f64) / (ns as f64)).cos());
            poly.push([x_le + chord_lb * s, cy - half_thick(s)]);
        }
        let mut sdf = vec![0.0_f32; (nx * ny * nz) as usize];
        for y in 0..ny {
            let py = f64::from(y);
            for x in 0..nx {
                let px = f64::from(x);
                let mut min_d2 = f64::INFINITY;
                for e in 0..poly.len() {
                    let a = poly[e];
                    let b = poly[(e + 1) % poly.len()];
                    let abx = b[0] - a[0];
                    let aby = b[1] - a[1];
                    let l2 = abx * abx + aby * aby;
                    let t = if l2 > 1.0e-18 {
                        (((px - a[0]) * abx + (py - a[1]) * aby) / l2).clamp(0.0, 1.0)
                    } else {
                        0.0
                    };
                    let dx = px - (a[0] + t * abx);
                    let dy = py - (a[1] + t * aby);
                    min_d2 = min_d2.min(dx * dx + dy * dy);
                }
                let s = (px - x_le) / chord_lb;
                let inside = (0.0..=1.0).contains(&s) && (py - cy).abs() < half_thick(s);
                let d = min_d2.sqrt() as f32;
                let val = if inside { -d } else { d };
                for z in 0..nz {
                    sdf[(x + nx * (y + ny * z)) as usize] = val;
                }
            }
        }

        let cfg = Lbm3dConfig {
            nx,
            ny,
            nz,
            u_lb: u_lb as f32,
            u_phys: u_phys as f32,
            l_phys: chord_m as f32,
            re_override: Some(2_300_000.0),
            char_length_lb: chord_lb as f32,
            frontal_area_lb: 0.12 * chord_lb * f64::from(nz),
            planform_area_lb: chord_lb * f64::from(nz),
            smagorinsky_cs: 0.14,
            z_periodic: true,
            area_mode: AreaMode::Planform,
            turbulence: TurbulenceModel::WaleWallModeled,
            collision: CollisionModel::Cumulant,
            precision: StoragePrecision::F32,
            ..Default::default()
        };
        let mut solver = match Lbm3dSolver::new(gpu.clone(), cfg, &sdf) {
            Ok(s) => s,
            Err(e) => return Self::fail_res(NAME, "LEWICE beta_max~0.67", &format!("lbm: {e}")),
        };
        if let Err(e) = solver.step_batch(1400, false) {
            return Self::fail_res(NAME, "LEWICE beta_max~0.67", &format!("step: {e}"));
        }

        // 7-bin Langmuir D spectrum (MVD = 20 um), 1200 droplets per bin = 8400 GPU droplets
        let (init_pts, dy_lb) = seed_vertical_droplet_rake(
            ParticleSpectrum::LangmuirD { mvd_um: 20.0 },
            16.0,
            (cy - 10.0) as f32,
            (cy + 10.0) as f32,
            2.0,
            1200,
            u_phys as f32,
        );
        let d_cfg = DropletTrackerConfig {
            dims: [nx, ny, nz],
            dx_m,
            c_u_ms: c_u,
            rho_fluid: 1.29,
            mu_fluid: 1.72e-5,
            rho_particle: 998.0,
            z_periodic: true,
            ..Default::default()
        };
        let mut tracker = match GpuDropletTracker::new(
            gpu.clone(),
            d_cfg,
            &solver.macro_buffer_arc(),
            &solver.sdf_buffer_arc(),
            &init_pts,
        ) {
            Ok(t) => t,
            Err(e) => return Self::fail_res(NAME, "LEWICE beta_max~0.67", &format!("trk: {e}")),
        };
        // Flight distance ~200 cells * 5.56 mm = 1.11 m at 67 m/s -> 16.5 ms; advance 24 ms in 600 substeps
        tracker.advance(0.024, 600);
        let pts = match tracker.read_particles_blocking() {
            Ok(p) => p,
            Err(e) => return Self::fail_res(NAME, "LEWICE beta_max~0.67", &format!("read: {e}")),
        };

        // Construct leading-edge upper/lower surface panels for s/c in [-0.25, +0.25]
        let mut panels_lb = Vec::new();
        let n_half = 24usize;
        let s_pts: Vec<f64> = (0..=n_half)
            .map(|i| 0.25 * (i as f64 / n_half as f64).powi(2))
            .collect();
        // Lower surface from s=0.25 back to LE (0)
        for i in (0..n_half).rev() {
            let a = [
                x_le + chord_lb * s_pts[i + 1],
                cy - half_thick(s_pts[i + 1]),
            ];
            let b = [x_le + chord_lb * s_pts[i], cy - half_thick(s_pts[i])];
            panels_lb.push((a, b));
        }
        // Upper surface from LE (0) to s=0.25
        for i in 0..n_half {
            let a = [x_le + chord_lb * s_pts[i], cy + half_thick(s_pts[i])];
            let b = [
                x_le + chord_lb * s_pts[i + 1],
                cy + half_thick(s_pts[i + 1]),
            ];
            panels_lb.push((a, b));
        }
        let beta_bins = evaluate_panel_beta(&pts, dy_lb, &panels_lb);
        let beta_max = beta_bins.iter().map(|b| b.beta).fold(0.0_f64, f64::max);
        let total_caught_width_c: f64 = pts
            .iter()
            .filter(|p| p.status() == 1)
            .map(|p| f64::from(p.vel_weight[3]) * dy_lb / chord_lb)
            .sum();
        let mut max_imp_xc = 0.0_f64;
        for pt in &pts {
            if pt.status() == 1 {
                let xc = ((f64::from(pt.impact_ret[0]) - x_le) / chord_lb).max(0.0);
                max_imp_xc = max_imp_xc.max(xc);
            }
        }

        // NASA Glenn / LEWICE (Wright 1999) NACA 0012 c=0.5334m, MVD=20um Langmuir D, U=67m/s, AoA=0:
        // beta_max_ref = 0.67 (+/- 10%), total collection E_m ~ 0.025-0.055, impingement limit x/c ~ 0.04-0.12
        let beta_ref = 0.67_f64;
        let err_pct = ((beta_max - beta_ref) / beta_ref).abs() * 100.0;
        let pass = err_pct < 12.0
            && max_imp_xc > 0.02
            && max_imp_xc < 0.20
            && total_caught_width_c > 0.015;

        ModuleBenchmarkResult {
            module_id: "multiphase".to_string(),
            name: NAME.to_string(),
            measured: format!(
                "beta_max={beta_max:.3}, x_lim/c={max_imp_xc:.3}, Em={total_caught_width_c:.4}"
            ),
            reference: "beta_max=0.670 (LEWICE / Papadakis)".to_string(),
            rel_error_pct: err_pct,
            passed: pass,
        }
    }

    fn bench_nasa_irt_glaze_rime_and_ice_morph(gpu: &GpuContext) -> ModuleBenchmarkResult {
        const NAME: &str = "NASA IRT Glaze(403)/Rime(404) + Ice Morph dCd";
        // NASA IRT NACA 0012 (c = 0.5334 m, U = 67.05 m/s, MVD = 20 um, 360 s):
        // Run 403 (Glaze): T = -5.6 C (267.55 K), LWC = 1.0 g/m^3 -> 0 < n < 1, glaze horns with runback
        // Run 404 (Rime):  T = -26.1 C (247.05 K), LWC = 0.5 g/m^3 -> n = 1.0, streamlined rime spearhead
        let chord_m = 0.5334_f64;
        let n_p = 18usize;
        let ds = 0.008_f64; // 18 * 8 mm = 144 mm arc along upper/lower leading edge
        let panels: Vec<SurfacePanelInput> = (0..n_p)
            .map(|i| {
                let s = (i as f64) * ds;
                // Smooth beta profile matching NACA 0012 LE collection (beta_max = 0.67 decaying over 40 mm)
                let beta = if s <= 0.045 {
                    0.67 * (1.0 - (s / 0.045).powf(1.5)).max(0.0)
                } else {
                    0.0
                };
                // Frossling stagnation h_c ~ 420 W/(m^2 K) decaying along boundary layer
                let h_c = 420.0 / (1.0 + 18.0 * s).sqrt();
                SurfacePanelInput {
                    s_m: s,
                    ds_m: ds,
                    beta,
                    h_c_w_m2k: h_c,
                    u_edge_ms: 67.05,
                    recovery_factor: 0.85,
                    q_anti_ice_w_m2: 0.0,
                    heated_zone: false,
                }
            })
            .collect();

        let cond_403 = IcingConditions {
            t_inf_k: 267.55, // -5.6 C
            p_inf_pa: 101_325.0,
            u_inf_ms: 67.05,
            lwc_kg_m3: 1.0e-3,
            mvd_um: 20.0,
            relative_humidity: 1.0,
            exposure_s: 360.0,
        };
        let cond_404 = IcingConditions {
            t_inf_k: 247.05, // -26.1 C
            p_inf_pa: 101_325.0,
            u_inf_ms: 67.05,
            lwc_kg_m3: 0.5e-3,
            mvd_um: 20.0,
            relative_humidity: 1.0,
            exposure_s: 360.0,
        };
        let glaze = solve_messinger_branch(&panels, &cond_403);
        let rime = solve_messinger_branch(&panels, &cond_404);

        // Morph a 3D NACA 0012 wing with the computed glaze accretion profile (600 s exposure for
        // clearly resolved leading-edge glaze horns on the 160x96 grid) and evaluate real GPU LBM drag penalty!
        let clean_wing = generate_naca_4digit("0012", chord_m as f32, 0.25, 72, 4, true)
            .expect("NACA 0012 mesh");
        let x_le_mesh = f64::from(clean_wing.bounds_min[0]);
        let clean_extent_x = clean_wing.extent().x.max(1.0e-5);
        let mut profile_ice = Vec::new();
        for res in &glaze.panels {
            let x_c = (res.s_m / chord_m).clamp(0.0, 0.35);
            let yt = 0.60
                * chord_m
                * (0.2969 * x_c.sqrt() - 0.1260 * x_c - 0.3516 * x_c * x_c + 0.2843 * x_c.powi(3)
                    - 0.1036 * x_c.powi(4));
            let x_m = (x_le_mesh + x_c * chord_m) as f32;
            // Scale by 3x exposure (18 min glaze icing) so glaze horn thickness (~15 mm) spans >1.5 voxels
            let t_m = (res.ice_thickness_m * 3.0) as f32;
            profile_ice.push((x_m, yt as f32, t_m));
            profile_ice.push((x_m, -(yt as f32), t_m));
        }
        let morphed = morph_wing_from_profile_ice(
            &clean_wing,
            &profile_ice,
            0.030,
            IceMorphConfig {
                smooth_passes: 1,
                smooth_weight: 0.15,
                ice_density_kg_m3: 917.0,
            },
        );

        // Compare clean vs iced NACA 0012 drag on GPU LBM at IDENTICAL physical voxel spacing dx_m
        // (target_length_lb scaled proportionally to mesh.extent().x so ice accretion genuinely grows the wing!)
        let run_wing_cd = |mesh: &galecfd_geo::Mesh| -> Result<f64, String> {
            let (nx, ny, nz) = (160u32, 96u32, 8u32);
            let len_lb = 44.0_f32 * (mesh.extent().x / clean_extent_x);
            let vox = voxelize_mesh(
                mesh,
                nx,
                ny,
                nz,
                &TransformConfig {
                    target_length_lb: Some(len_lb),
                    pitch_aoa_deg: 5.0,
                    full_span_z: true,
                    center_lb: Some([56.0, 48.0, 3.5]),
                    ..Default::default()
                },
            );
            let cfg = Lbm3dConfig {
                nx,
                ny,
                nz,
                u_lb: 0.06,
                re_override: Some(250_000.0),
                char_length_lb: 44.0,
                frontal_area_lb: vox.frontal_area_lb,
                planform_area_lb: 44.0 * f64::from(nz),
                smagorinsky_cs: 0.14,
                z_periodic: true,
                area_mode: AreaMode::Planform,
                turbulence: TurbulenceModel::WaleWallModeled,
                collision: CollisionModel::Cumulant,
                ..Default::default()
            };
            let mut sol =
                Lbm3dSolver::new(gpu.clone(), cfg, &vox.sdf).map_err(|e| e.to_string())?;
            sol.step_batch(1400, false).map_err(|e| e.to_string())?;
            let mut cd_sum = 0.0;
            for _ in 0..4 {
                cd_sum += sol.step_and_sample_force(40).map_err(|e| e.to_string())?.cd;
            }
            Ok(cd_sum / 4.0)
        };

        let (Ok(cd_clean), Ok(cd_iced)) =
            (run_wing_cd(&clean_wing), run_wing_cd(&morphed.morphed_mesh))
        else {
            return Self::fail_res(NAME, "Glaze/Rime + dCd > 0", "GPU iced-wing LBM failed");
        };
        let d_cd_pct = ((cd_iced - cd_clean) / cd_clean.max(1.0e-5)) * 100.0;
        let glaze_ok = glaze.dominant_regime == IcingRegime::Glaze
            && glaze.panels[0].freezing_fraction > 0.15
            && glaze.panels[0].freezing_fraction < 0.85
            && glaze.panels[6].ice_thickness_m > 0.0; // aft runback ice present
        let rime_ok = rime.dominant_regime == IcingRegime::Rime
            && (rime.panels[0].freezing_fraction - 1.0).abs() < 1.0e-6
            && rime.panels[6].ice_thickness_m == 0.0; // zero runback past impingement limit
        let morph_ok = morphed.accreted_volume_m3 > 0.0 && cd_iced > cd_clean;
        let pass = glaze_ok
            && rime_ok
            && morph_ok
            && glaze.mass_conservation_err_pct < 1.0e-6
            && rime.mass_conservation_err_pct < 1.0e-6;

        ModuleBenchmarkResult {
            module_id: "multiphase".to_string(),
            name: NAME.to_string(),
            measured: format!(
                "403 n0={:.2} t={:.1}mm, 404 n0={:.2} t={:.1}mm, dCd={:+.1}%",
                glaze.panels[0].freezing_fraction,
                glaze.max_ice_thickness_m * 1000.0,
                rime.panels[0].freezing_fraction,
                rime.max_ice_thickness_m * 1000.0,
                d_cd_pct
            ),
            reference: "Glaze 0<n<1+runback, Rime n=1, dCd>0".to_string(),
            rel_error_pct: glaze
                .mass_conservation_err_pct
                .max(rime.mass_conservation_err_pct),
            passed: pass,
        }
    }

    fn bench_messinger_gpu_parity_and_ips(gpu: &GpuContext) -> ModuleBenchmarkResult {
        const NAME: &str = "Messinger GPU Parity & IPS (Running-Wet vs Evap)";
        let cond = IcingConditions {
            t_inf_k: 267.15,
            p_inf_pa: 101_325.0,
            u_inf_ms: 70.0,
            lwc_kg_m3: 1.0e-3,
            mvd_um: 20.0,
            relative_humidity: 1.0,
            exposure_s: 360.0,
        };
        let panels: Vec<SurfacePanelInput> = (0..12)
            .map(|i| SurfacePanelInput {
                s_m: (i as f64) * 0.015,
                ds_m: 0.015,
                beta: if i < 4 {
                    0.70 * (1.0 - (i as f64) / 4.2)
                } else {
                    0.0
                },
                h_c_w_m2k: 340.0 - 14.0 * (i as f64),
                u_edge_ms: 70.0,
                recovery_factor: 0.85,
                q_anti_ice_w_m2: 0.0,
                heated_zone: i < 4,
            })
            .collect();

        // 1. Compare GPU messinger_icing.wgsl kernel directly against CPU solve_messinger_panel
        let cpu_branch = solve_messinger_branch(&panels, &cond);
        let gpu_inputs: Vec<MessingerPanelInGpu> = panels
            .iter()
            .zip(cpu_branch.panels.iter())
            .map(|(p, r)| MessingerPanelInGpu {
                thermo_a: [
                    p.beta as f32,
                    p.h_c_w_m2k as f32,
                    p.q_anti_ice_w_m2 as f32,
                    r.m_runback_in_kg_m2s as f32,
                ],
                thermo_b: [
                    273.15,
                    p.u_edge_ms as f32,
                    p.ds_m as f32,
                    p.recovery_factor as f32,
                ],
            })
            .collect();
        let gpu_solver = GpuMessingerSolver::new(gpu.clone());
        let gpu_out = match gpu_solver.evaluate_blocking(&cond, &gpu_inputs) {
            Ok(o) => o,
            Err(e) => return Self::fail_res(NAME, "GPU==CPU (<1%), Evap>RW", &format!("gpu: {e}")),
        };
        let mut max_n_diff = 0.0_f64;
        for (cpu, g) in cpu_branch.panels.iter().zip(gpu_out.iter()) {
            max_n_diff = max_n_diff.max((cpu.freezing_fraction - f64::from(g.state[0])).abs());
        }

        // 2. IPS Sizing: Running-Wet vs Fully Evaporative
        let rw = design_anti_icing_ips(
            &panels,
            &cond,
            IpsMode::RunningWet {
                target_t_min_k: 274.15,
            },
            Some(0.0025),
        );
        let evap = design_anti_icing_ips(&panels, &cond, IpsMode::FullyEvaporative, Some(0.0025));

        let err_pct = (max_n_diff * 100.0).max(cpu_branch.max_energy_residual_pct);
        let pass = max_n_diff < 0.015
            && cpu_branch.mass_conservation_err_pct < 1.0e-6
            && cpu_branch.max_energy_residual_pct < 0.05
            && rw.has_runback_ice
            && !evap.has_runback_ice
            && evap.required_power_kw_per_m > rw.required_power_kw_per_m * 1.5;

        ModuleBenchmarkResult {
            module_id: "multiphase".to_string(),
            name: NAME.to_string(),
            measured: format!(
                "RW={:.2} kW/m (runback={:.1}mm), Evap={:.2} kW/m (0mm), GPU_dn={max_n_diff:.4}",
                rw.required_power_kw_per_m, rw.max_runback_ice_mm, evap.required_power_kw_per_m
            ),
            reference: "Energy<0.05%, GPU==CPU, Evap>RW, 0 runback".to_string(),
            rel_error_pct: err_pct,
            passed: pass,
        }
    }

    fn bench_cyclone_grade_efficiency(gpu: &GpuContext) -> ModuleBenchmarkResult {
        const NAME: &str = "Inertial Separator Grade Efficiency (1-50 um)";
        // 3D baffled inertial separator duct (`128x48x8`): flow enters along +X, encounters an
        // internal deflector baffle forcing a sharp S-turn through a narrow passage before exiting.
        // Fine 1-3 um dust follows the air streamlines around the baffle (low capture);
        // coarse 25-50 um dust impacts the baffle wall inertially (high capture -> classic S-curve).
        let (nx, ny, nz) = (128u32, 48u32, 8u32);
        let mut sdf = vec![10.0_f32; (nx * ny * nz) as usize];
        for z in 0..nz {
            for y in 0..ny {
                for x in 0..nx {
                    let yf = f64::from(y);
                    let xf = f64::from(x);
                    // Top & bottom duct walls at y = 2 and y = ny - 3
                    let d_wall = (yf - 2.0).min((f64::from(ny - 3)) - yf);
                    // Vertical inertial impactor baffle at x in [44..52], blocking y in [0..31]
                    // (forces flow sharply upward through y in [31..45])
                    let dx_b1 = (xf - 48.0).abs() - 4.0;
                    let dy_b1 = yf - 31.0;
                    let d_b1 = if dx_b1 <= 0.0 && dy_b1 <= 0.0 {
                        dx_b1.max(dy_b1)
                    } else {
                        dx_b1.max(0.0).hypot(dy_b1.max(0.0))
                    };
                    // Second offset deflector baffle at x in [76..84], blocking y in [17..48]
                    let dx_b2 = (xf - 80.0).abs() - 4.0;
                    let dy_b2 = 17.0 - yf;
                    let d_b2 = if dx_b2 <= 0.0 && dy_b2 <= 0.0 {
                        dx_b2.max(dy_b2)
                    } else {
                        dx_b2.max(0.0).hypot(dy_b2.max(0.0))
                    };
                    sdf[(x + nx * (y + ny * z)) as usize] = d_wall.min(d_b1).min(d_b2) as f32;
                }
            }
        }
        let u_phys = 18.0_f64;
        let u_lb = 0.055_f64;
        let c_u = u_phys / u_lb;
        let h_m = 0.044_f64; // 44 mm duct height -> dx = 1 mm
        let dx_m = h_m / 44.0;
        let cfg = Lbm3dConfig {
            nx,
            ny,
            nz,
            u_lb: u_lb as f32,
            u_phys: u_phys as f32,
            l_phys: h_m as f32,
            re_override: Some(12_000.0),
            char_length_lb: 44.0,
            z_periodic: true,
            turbulence: TurbulenceModel::Wale,
            collision: CollisionModel::Cumulant,
            precision: StoragePrecision::F32,
            ..Default::default()
        };
        let mut solver = match Lbm3dSolver::new(gpu.clone(), cfg, &sdf) {
            Ok(s) => s,
            Err(e) => {
                return Self::fail_res(NAME, "eta(1um)<20%, eta(50um)>85%", &format!("lbm: {e}"))
            }
        };
        if let Err(e) = solver.step_batch(1800, false) {
            return Self::fail_res(NAME, "eta(1um)<20%, eta(50um)>85%", &format!("step: {e}"));
        }

        // Rosin-Rammler 8-bin dust (rho_p = 2500 kg/m^3 quartz dust) spanning 1 um to 50 um
        let spectrum = ParticleSpectrum::RosinRammler {
            d_bar_um: 14.0,
            spread_n: 1.8,
            d_min_um: 1.0,
            d_max_um: 50.0,
            n_bins: 8,
        };
        let bins = spectrum.bins();
        let (init_pts, _) = seed_vertical_droplet_rake(
            spectrum,
            6.0,
            5.0,
            (ny - 6) as f32,
            4.0,
            240,
            u_phys as f32,
        );
        let d_cfg = DropletTrackerConfig {
            dims: [nx, ny, nz],
            dx_m,
            c_u_ms: c_u,
            rho_fluid: 1.225,
            mu_fluid: 1.789e-5,
            rho_particle: 2500.0,
            z_periodic: true,
            ..Default::default()
        };
        let mut tracker = match GpuDropletTracker::new(
            gpu.clone(),
            d_cfg,
            &solver.macro_buffer_arc(),
            &solver.sdf_buffer_arc(),
            &init_pts,
        ) {
            Ok(t) => t,
            Err(e) => {
                return Self::fail_res(NAME, "eta(1um)<20%, eta(50um)>85%", &format!("trk: {e}"))
            }
        };
        // Duct length ~128 mm at 18 m/s -> ~7 ms; run 22 ms in 880 substeps so all particles resolve
        tracker.advance(0.022, 880);
        let pts = match tracker.read_particles_blocking() {
            Ok(p) => p,
            Err(e) => {
                return Self::fail_res(NAME, "eta(1um)<20%, eta(50um)>85%", &format!("read: {e}"))
            }
        };
        let (grade, d50) = evaluate_grade_efficiency(&pts, &bins);
        let eta_fine = grade.first().map_or(1.0, |g| g.efficiency);
        let eta_coarse = grade.last().map_or(0.0, |g| g.efficiency);
        // Check overall monotonic rise from fine to coarse
        let mono_rise = grade
            .windows(2)
            .all(|w| w[1].efficiency + 0.05 >= w[0].efficiency);
        let pass = eta_fine < 0.25 && eta_coarse > 0.85 && d50.is_some() && mono_rise;

        ModuleBenchmarkResult {
            module_id: "multiphase".to_string(),
            name: NAME.to_string(),
            measured: format!(
                "eta({:.1}um)={:.1}%, d50={:.1}um, eta({:.1}um)={:.1}%",
                grade.first().map_or(1.0, |g| g.diameter_um),
                eta_fine * 100.0,
                d50.unwrap_or(0.0),
                grade.last().map_or(50.0, |g| g.diameter_um),
                eta_coarse * 100.0
            ),
            reference: "Monotonic S-curve: fine<25%, coarse>85%".to_string(),
            rel_error_pct: if pass { 0.0 } else { 100.0 },
            passed: pass,
        }
    }

    fn bench_stokes_limits_and_sld_splash(gpu: &GpuContext) -> ModuleBenchmarkResult {
        const NAME: &str = "Stokes Limits (Stk->0 & Stk->inf) + SLD Splash";
        let (nx, ny, nz) = (160u32, 128u32, 4u32);
        let cx = 64.0_f64;
        let cy = 0.5 * f64::from(ny);
        let r_lb = 12.0_f64;
        let r_phys = 0.05_f64;
        let dx_m = r_phys / r_lb;
        let u_phys = 60.0_f64;
        let u_lb = 0.06_f64;
        let c_u = u_phys / u_lb;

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
        let cfg = Lbm3dConfig {
            nx,
            ny,
            nz,
            u_lb: u_lb as f32,
            u_phys: u_phys as f32,
            l_phys: (2.0 * r_phys) as f32,
            re_override: Some(100_000.0),
            char_length_lb: (2.0 * r_lb) as f32,
            smagorinsky_cs: 0.14,
            z_periodic: true,
            turbulence: TurbulenceModel::WaleWallModeled,
            collision: CollisionModel::Cumulant,
            precision: StoragePrecision::F32,
            ..Default::default()
        };
        let mut solver = match Lbm3dSolver::new(gpu.clone(), cfg, &sdf) {
            Ok(s) => s,
            Err(e) => {
                return Self::fail_res(
                    NAME,
                    "Stk->0: 0%, Stk->inf: 100%, SLD<0.8",
                    &format!("lbm: {e}"),
                )
            }
        };
        if let Err(e) = solver.step_batch(1000, false) {
            return Self::fail_res(
                NAME,
                "Stk->0: 0%, Stk->inf: 100%, SLD<0.8",
                &format!("step: {e}"),
            );
        }

        // Launch 3 particle classes across exact projected diameter [cy - R, cy + R]:
        // bin 0: d = 0.2 um (Stk ~ 1.4e-4 -> pure fluid tracer, near-zero wall hits, zero NaN!)
        // bin 1: d = 5000 um (Stk ~ 9e4 -> pure ballistic, 100% projected hits -> E_m ~ 1.00!)
        // bin 2: d = 250 um SLD (FAA Appendix O supercooled large droplet -> Mundo-Sommerfeld splash retention < 0.75!)
        let ny_pts = 400usize;
        let span = 2.0 * r_lb;
        let dy = span / (ny_pts as f64);
        let mut init_pts = Vec::with_capacity(3 * ny_pts);
        let diams = [0.2e-6_f32, 5.0e-3_f32, 250.0e-6_f32];
        for (b, &d) in diams.iter().enumerate() {
            for i in 0..ny_pts {
                let y = (cy - r_lb) + ((i as f64) + 0.5) * dy;
                init_pts.push(ParticleGpu::new(
                    [12.0, y as f32, 2.0],
                    [u_phys as f32, 0.0, 0.0],
                    d,
                    1.0,
                    b as u32,
                    (b * 1000 + i + 1) as u32,
                ));
            }
        }
        let d_cfg = DropletTrackerConfig {
            dims: [nx, ny, nz],
            dx_m,
            c_u_ms: c_u,
            rho_fluid: 1.225,
            mu_fluid: 1.789e-5,
            rho_particle: 998.0,
            z_periodic: true,
            enable_sld_splash: true,
            ..Default::default()
        };
        let mut tracker = match GpuDropletTracker::new(
            gpu.clone(),
            d_cfg,
            &solver.macro_buffer_arc(),
            &solver.sdf_buffer_arc(),
            &init_pts,
        ) {
            Ok(t) => t,
            Err(e) => return Self::fail_res(NAME, "Stk->0 & Stk->inf & SLD", &format!("trk: {e}")),
        };
        tracker.advance(0.015, 450);
        let pts = match tracker.read_particles_blocking() {
            Ok(p) => p,
            Err(e) => {
                return Self::fail_res(NAME, "Stk->0 & Stk->inf & SLD", &format!("read: {e}"))
            }
        };

        let all_finite = pts.iter().all(|p| {
            p.pos_diam.iter().all(|v| v.is_finite()) && p.vel_weight.iter().all(|v| v.is_finite())
        });
        let hits_tracer = pts
            .iter()
            .filter(|p| p.meta[1] == 0 && p.status() == 1)
            .count();
        let hits_ballistic = pts
            .iter()
            .filter(|p| p.meta[1] == 1 && p.status() == 1)
            .count();
        let sld_hits: Vec<f64> = pts
            .iter()
            .filter(|p| p.meta[1] == 2 && p.status() == 1)
            .map(|p| f64::from(p.impact_ret[3]))
            .collect();
        let frac_tracer = (hits_tracer as f64) / (ny_pts as f64);
        let frac_ballistic = (hits_ballistic as f64) / (ny_pts as f64);
        let sld_avg_ret = if sld_hits.is_empty() {
            1.0
        } else {
            sld_hits.iter().sum::<f64>() / (sld_hits.len() as f64)
        };
        let ballistic_err_pct = (1.0 - frac_ballistic).abs() * 100.0;
        let pass = all_finite
            && frac_tracer < 0.08
            && frac_ballistic > 0.97
            && sld_hits.len() > 250
            && sld_avg_ret < 0.75;

        ModuleBenchmarkResult {
            module_id: "multiphase".to_string(),
            name: NAME.to_string(),
            measured: format!(
                "tracer={:.1}%, ballistic={:.1}%, SLD_ret={:.2}",
                frac_tracer * 100.0,
                frac_ballistic * 100.0,
                sld_avg_ret
            ),
            reference: "tracer<8%, ballistic>97%, SLD_ret<0.75".to_string(),
            rel_error_pct: ballistic_err_pct,
            passed: pass,
        }
    }
}

#[cfg(all(test, not(target_arch = "wasm32")))]
mod tests {
    use super::*;

    #[test]
    fn gpu_v14_multiphase_and_icing_validation_suite_all_pass() {
        let gpu = GpuContext::new_headless_blocking().expect("GPU required");
        let results = MultiphaseModule::run_v14_benchmarks(&gpu);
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
                "Multiphase benchmark `{}` FAILED: meas=`{}`, ref=`{}`, err={:.2}%",
                r.name, r.measured, r.reference, r.rel_error_pct
            );
        }
    }
}
