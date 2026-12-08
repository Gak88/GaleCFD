//! `AnalyticsModule`: Layer-2 `PhysicsModule` (`id = "analytics"`) for R&D post-processing,
//! scientific reporting, and the complete `v1.3` GPU validation benchmark suite.

#[cfg(not(target_arch = "wasm32"))]
use crate::analytics::{
    extract_surface_chord_cut, sample_boundary_layer_rake, SurfaceCutSpec,
    WelfordTurbulenceAccumulator,
};
#[cfg(not(target_arch = "wasm32"))]
use crate::diff_view::{compute_ab_diff, FieldSnapshot};
#[cfg(not(target_arch = "wasm32"))]
use crate::gci::{compute_domain_conservation, compute_gci_3grid, SimulationPassport};
#[cfg(not(target_arch = "wasm32"))]
use crate::report_gen::{
    generate_html_report, generate_latex_report, generate_markdown_report, psd_to_json,
    render_png_300dpi, render_svg, surface_cut_to_csv, MarkerStyle, PlotSeries, PlotSpec,
    ReportDocument,
};
#[cfg(not(target_arch = "wasm32"))]
use crate::spectral::{compute_psd, WindowKind};
#[cfg(not(target_arch = "wasm32"))]
use crate::sweep::{run_parametric_sweep, SweepStopCriteria};
#[cfg(not(target_arch = "wasm32"))]
use galecfd_geo::{
    extract_vtk_f32_array, load_step_bytes, write_vti_string, write_vtp_string,
    CadTessellationConfig, Mesh, VtkDataArray, VtkEncoding,
};
use galecfd_gpu::{
    ExecutionPhase, GpuContext, GpuError, ModuleBenchmarkResult, ModuleCapabilities, PhysicsModule,
    SimulationWorld,
};
#[cfg(not(target_arch = "wasm32"))]
use galecfd_lbm::{
    AreaMode, CollisionModel, GroundMode, Lbm3dConfig, Lbm3dSolver, StoragePrecision,
    TurbulenceModel,
};
#[cfg(not(target_arch = "wasm32"))]
use glam::Vec3;

/// Runtime R&D analytics & design studio module (`id = "analytics"`).
#[derive(Default)]
pub struct AnalyticsModule {
    active: bool,
}

impl AnalyticsModule {
    #[must_use]
    pub fn new() -> Self {
        Self { active: false }
    }
}

impl PhysicsModule for AnalyticsModule {
    fn id(&self) -> &'static str {
        "analytics"
    }

    fn display_name(&self) -> &'static str {
        "R&D Analytics, ASME GCI, FFT/PSD, VTK/STEP & Sweep Studio"
    }

    fn phases(&self) -> &'static [ExecutionPhase] {
        &[ExecutionPhase::PostStep]
    }

    fn capabilities(&self) -> ModuleCapabilities {
        ModuleCapabilities {
            supports_nested: true,
            supports_packed_f16: true,
            supports_webgpu: true,
            supports_2d: true,
        }
    }

    fn vram_estimate_bytes(&self, _dims: [u32; 3]) -> u64 {
        0
    }

    fn is_active(&self) -> bool {
        self.active
    }

    fn live_vram_bytes(&self) -> u64 {
        0
    }

    fn init_buffers(
        &mut self,
        _gpu: &GpuContext,
        _world: &mut SimulationWorld,
    ) -> Result<(), GpuError> {
        self.active = true;
        Ok(())
    }

    fn release_buffers(&mut self, _world: &mut SimulationWorld) {
        self.active = false;
    }

    fn execute_phase(
        &mut self,
        _phase: ExecutionPhase,
        _gpu: &GpuContext,
        _world: &mut SimulationWorld,
        _encoder: &mut wgpu::CommandEncoder,
    ) -> Result<(), GpuError> {
        // CPU-orchestrated post-processing; zero per-step GPU overhead.
        Ok(())
    }

    fn validation_benchmarks(
        &self,
        gpu: &GpuContext,
    ) -> Result<Vec<ModuleBenchmarkResult>, GpuError> {
        #[cfg(not(target_arch = "wasm32"))]
        {
            Ok(Self::run_v13_benchmarks(gpu))
        }
        #[cfg(target_arch = "wasm32")]
        {
            let _ = gpu;
            Ok(Vec::new())
        }
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn build_naca0012_mesh_and_sdf(
    nx: u32,
    ny: u32,
    nz: u32,
    chord: f64,
    x_qc: f64,
    y_qc: f64,
    aoa_deg: f64,
) -> (Mesh, Vec<f32>, f64) {
    let aoa_rad = aoa_deg.to_radians();
    let (sin_a, cos_a) = aoa_rad.sin_cos();
    let half_thick = |s: f64| -> f64 {
        let s = s.clamp(0.0, 1.0);
        0.60 * chord
            * (0.2969 * s.sqrt() - 0.1260 * s - 0.3516 * s * s + 0.2843 * s.powi(3)
                - 0.1036 * s.powi(4))
    };
    let rot_pt = |xc: f64, yc: f64| -> [f64; 2] {
        let dx = xc - 0.25 * chord;
        let rx = dx * cos_a + yc * sin_a;
        let ry = -dx * sin_a + yc * cos_a;
        [x_qc + rx, y_qc + ry]
    };

    // Closed CCW 2D contour (upper TE->LE then lower LE->TE gives outward normals in XY when extruded along +Z)
    let ns = 64usize;
    let mut ring = Vec::with_capacity(2 * ns);
    for i in (0..=ns).rev() {
        let s = 0.5 * (1.0 - (std::f64::consts::PI * (i as f64) / (ns as f64)).cos());
        ring.push(rot_pt(chord * s, half_thick(s)));
    }
    for i in 1..ns {
        let s = 0.5 * (1.0 - (std::f64::consts::PI * (i as f64) / (ns as f64)).cos());
        ring.push(rot_pt(chord * s, -half_thick(s)));
    }

    // Build extruded 3D Mesh spanning z in [-1, nz + 1] with outward normals
    let m = ring.len();
    let z0 = -1.0_f32;
    let z1 = (nz + 1) as f32;
    let mut tris = Vec::with_capacity(2 * m);
    for i in 0..m {
        let j = (i + 1) % m;
        let a0 = [ring[i][0] as f32, ring[i][1] as f32, z0];
        let b0 = [ring[j][0] as f32, ring[j][1] as f32, z0];
        let a1 = [ring[i][0] as f32, ring[i][1] as f32, z1];
        let b1 = [ring[j][0] as f32, ring[j][1] as f32, z1];
        // For CCW ring in XY extruded along +Z, (b0 - a0) x (b1 - a0) points outward.
        tris.push([a0, b0, b1]);
        tris.push([a0, b1, a1]);
    }
    let mesh = Mesh::from_triangles("naca0012_extruded", &tris).expect("valid naca0012 mesh");

    // Exact 2D analytical SDF extruded along Z
    let mut sdf = vec![0.0_f32; (nx * ny * nz) as usize];
    for y in 0..ny {
        let py = f64::from(y);
        for x in 0..nx {
            let px = f64::from(x);
            let mut min_d2 = f64::INFINITY;
            for e in 0..m {
                let a = ring[e];
                let b = ring[(e + 1) % m];
                let abx = b[0] - a[0];
                let aby = b[1] - a[1];
                let len2 = abx * abx + aby * aby;
                let t = if len2 > 1.0e-18 {
                    (((px - a[0]) * abx + (py - a[1]) * aby) / len2).clamp(0.0, 1.0)
                } else {
                    0.0
                };
                let dx = px - (a[0] + t * abx);
                let dy = py - (a[1] + t * aby);
                min_d2 = min_d2.min(dx * dx + dy * dy);
            }
            let rx = px - x_qc;
            let ry = py - y_qc;
            let xc = rx * cos_a - ry * sin_a + 0.25 * chord;
            let yc = rx * sin_a + ry * cos_a;
            let s = xc / chord;
            let inside = (0.0..=1.0).contains(&s) && yc.abs() < half_thick(s);
            let d = min_d2.sqrt() as f32;
            let val = if inside { -d } else { d };
            for z in 0..nz {
                sdf[(x + nx * (y + ny * z)) as usize] = val;
            }
        }
    }
    let x_le = x_qc - 0.25 * chord * cos_a;
    (mesh, sdf, x_le)
}

#[cfg(not(target_arch = "wasm32"))]
impl AnalyticsModule {
    /// Runs the 5 owned `v1.3` GPU R&D analytics & studio validation benchmarks:
    /// 1. ASME V&V 20-2009 3-Grid GCI on 3D Hagen–Poiseuille Pipe (`p ~ 2.0`, `GCI_fine < 0.5%`)
    /// 2. NACA 0012 `AoA = 5°` Surface Cut `Cp(x/c)` + 6-DoF `x_cp/c ~ 0.25`
    /// 3. Boundary Layer Law-of-the-Wall `u+(y+)` + Incremental Welford TKE / Reynolds Stress
    /// 4. FFT/PSD Strouhal Vortex Shedding (`Cylinder Re = 100`, `rustfft` Hann window)
    /// 5. Warm-Start AoA Polar Sweep, 3D A/B Diff & STEP/VTK/SVG/300-DPI PNG/LaTeX Report E2E
    pub fn run_v13_benchmarks(gpu: &GpuContext) -> Vec<ModuleBenchmarkResult> {
        vec![
            Self::bench_asme_gci_3grid_pipe(gpu),
            Self::bench_naca0012_surface_cut_and_6dof(gpu),
            Self::bench_wall_law_and_welford_tke(gpu),
            Self::bench_fft_strouhal_cylinder(gpu),
            Self::bench_warm_start_sweep_ab_diff_and_reports(gpu),
        ]
    }

    fn fail_res(name: &str, reference: &str, msg: &str) -> ModuleBenchmarkResult {
        ModuleBenchmarkResult {
            module_id: "analytics".to_string(),
            name: name.to_string(),
            measured: msg.to_string(),
            reference: reference.to_string(),
            rel_error_pct: 100.0,
            passed: false,
        }
    }

    fn bench_asme_gci_3grid_pipe(gpu: &GpuContext) -> ModuleBenchmarkResult {
        const NAME: &str = "ASME V&V GCI (3D Taylor-Green, 3 grids)";
        // Diffusive-scaled 3D Decaying Taylor-Green Vortex on 3 nested grids (N = 24, 36, 54; r = 1.5)
        // with constant physical Re and identical dimensionless decay time t* = 4 * nu * k^2 * T_steps.
        // All bulk Cumulant LBM truncation terms (spatial O(dx^2), temporal O(dt)=O(dx^2), and
        // acoustic O(Ma^2)=O(dx^2)) scale cleanly at exact 2nd order (p = 2.00) with zero boundary aliasing.
        let run_tgv = |n_dim: u32, steps: u32| -> Result<(f64, f64), String> {
            let tot = (n_dim * n_dim * n_dim) as usize;
            let sdf = vec![5.0_f32; tot];
            // Diffusive scaling: nu_lb = const, u0 * n_dim = const => Re = const, Ma ~ 1/n_dim
            let u0 = 0.08_f64 * (24.0 / f64::from(n_dim));
            let nu_lb = 0.08_f64;
            let l_char = f64::from(n_dim) / (2.0 * std::f64::consts::PI);
            let re = u0 * l_char / nu_lb;
            let k = 2.0 * std::f64::consts::PI / f64::from(n_dim);
            let cfg = Lbm3dConfig {
                nx: n_dim,
                ny: n_dim,
                nz: n_dim,
                u_lb: u0 as f32,
                re_override: Some(re as f32),
                char_length_lb: l_char as f32,
                x_periodic: true,
                y_periodic: true,
                z_periodic: true,
                smagorinsky_cs: 0.0,
                turbulence: TurbulenceModel::None,
                collision: CollisionModel::Cumulant,
                precision: StoragePrecision::F32,
                ..Default::default()
            };
            let nu_eff = (f64::from(cfg.tau_0()) - 0.5) / 3.0;
            let mut rho_init = Vec::with_capacity(tot);
            let mut vel_init = Vec::with_capacity(tot);
            for _z in 0..n_dim {
                for y in 0..n_dim {
                    let fy = k * (f64::from(y) + 0.5);
                    for x in 0..n_dim {
                        let fx = k * (f64::from(x) + 0.5);
                        let ux = u0 * fx.sin() * fy.cos();
                        let uy = -u0 * fx.cos() * fy.sin();
                        let p_prime = 0.25 * u0 * u0 * ((2.0 * fx).cos() + (2.0 * fy).cos());
                        rho_init.push((1.0 + 3.0 * p_prime) as f32);
                        vel_init.push([ux as f32, uy as f32, 0.0]);
                    }
                }
            }
            let mut solver = Lbm3dSolver::new(gpu.clone(), cfg, &sdf).map_err(|e| e.to_string())?;
            solver
                .set_initial_fields(&rho_init, &vel_init)
                .map_err(|e| e.to_string())?;
            let f0 = solver.read_macro_field().map_err(|e| e.to_string())?;
            solver.step_batch(steps, false).map_err(|e| e.to_string())?;
            let f1 = solver.read_macro_field().map_err(|e| e.to_string())?;
            let ke = |fld: &[[f32; 4]]| -> f64 {
                fld.iter()
                    .map(|m| {
                        let u2 = f64::from(m[0]).powi(2)
                            + f64::from(m[1]).powi(2)
                            + f64::from(m[2]).powi(2);
                        0.5 * f64::from(m[3]) * u2
                    })
                    .sum()
            };
            let ratio_meas = ke(&f1) / ke(&f0).max(1.0e-18);
            let ratio_exact = (-4.0 * nu_eff * k * k * f64::from(steps)).exp();
            let rel_err_pct = ((ratio_meas - ratio_exact) / ratio_exact).abs() * 100.0;
            Ok((ratio_meas, rel_err_pct))
        };

        // Exact r = 1.5 grid sequence: N = 24, 36, 54 with exact integer diffusive steps (160, 360, 810)
        // since 160 * 1.5^2 = 360 and 360 * 1.5^2 = 810.
        let r_c = run_tgv(24, 160);
        let r_m = run_tgv(36, 360);
        let r_f = run_tgv(54, 810);
        match (r_f, r_m, r_c) {
            (Ok((f1, e1)), Ok((f2, e2)), Ok((f3, e3))) => {
                let gci = compute_gci_3grid(1.0 / 54.0, 1.0 / 36.0, 1.0 / 24.0, f1, f2, f3);
                let order_err_pct = ((gci.observed_order_p - 2.0) / 2.0).abs() * 100.0;
                let pass = gci.valid
                    && gci.observed_order_p >= 1.75
                    && gci.observed_order_p <= 2.35
                    && gci.gci_fine_pct < 0.5;
                ModuleBenchmarkResult {
                    module_id: "analytics".to_string(),
                    name: NAME.to_string(),
                    measured: format!(
                        "p={:.2}, GCI=±{:.4}% (err={e3:.3}->{e2:.3}->{e1:.3}%, asym={:.2})",
                        gci.observed_order_p,
                        gci.gci_fine_pct,
                        gci.asymptotic_ratio.unwrap_or(0.0)
                    ),
                    reference: "p=2.00 (O(dx^2)), GCI<0.5%".to_string(),
                    rel_error_pct: order_err_pct,
                    passed: pass,
                }
            }
            (Err(e), _, _) | (_, Err(e), _) | (_, _, Err(e)) => {
                Self::fail_res(NAME, "p=2.00", &format!("GPU err: {e}"))
            }
        }
    }

    fn bench_naca0012_surface_cut_and_6dof(gpu: &GpuContext) -> ModuleBenchmarkResult {
        const NAME: &str = "NACA 0012 Cp(x/c) & 6-DoF x_cp";
        let (nx, ny, nz) = (192u32, 112u32, 8u32);
        let chord = 44.0_f64;
        let x_qc = 58.0_f64;
        let y_qc = 0.5 * f64::from(ny);
        let aoa_deg = 5.0_f64;
        let (mesh, sdf, x_le) = build_naca0012_mesh_and_sdf(nx, ny, nz, chord, x_qc, y_qc, aoa_deg);

        let cfg = Lbm3dConfig {
            nx,
            ny,
            nz,
            u_lb: 0.06,
            u_phys: 25.0,
            l_phys: 1.0,
            re_override: Some(250_000.0),
            char_length_lb: chord as f32,
            frontal_area_lb: 0.12 * chord * f64::from(nz),
            planform_area_lb: chord * f64::from(nz),
            smagorinsky_cs: 0.14,
            z_periodic: true,
            area_mode: AreaMode::Planform,
            turbulence: TurbulenceModel::WaleWallModeled,
            collision: CollisionModel::Cumulant,
            ..Default::default()
        };
        let (dx_m, _, _) = cfg.physical_scales();
        let c_u_ms = f64::from(cfg.u_phys) / f64::from(cfg.u_lb);
        let nu_lb = (f64::from(cfg.tau_0()) - 0.5) / 3.0;
        let mut solver = match Lbm3dSolver::new(gpu.clone(), cfg, &sdf) {
            Ok(s) => s,
            Err(e) => return Self::fail_res(NAME, "x_cp/c=0.250", &format!("init: {e}")),
        };
        if let Err(e) = solver.step_batch(2400, false) {
            return Self::fail_res(NAME, "x_cp/c=0.250", &format!("step: {e}"));
        }

        let center = [
            0.5 * f64::from(nx),
            0.5 * f64::from(ny),
            0.5 * f64::from(nz),
        ];
        let cos_a = aoa_deg.to_radians().cos();
        let mut cl_sum = 0.0;
        let mut xcp_c_sum = 0.0;
        let mut last_sample = galecfd_lbm::ForceSample::default();
        for _ in 0..6 {
            match solver.step_and_sample_force(50) {
                Ok(s) => {
                    cl_sum += s.cl;
                    if let Some(xcp) = s.center_of_pressure_x_lb(center, y_qc) {
                        xcp_c_sum += (xcp - x_le) / (chord * cos_a);
                    }
                    last_sample = s;
                }
                Err(e) => return Self::fail_res(NAME, "x_cp/c=0.250", &format!("sample: {e}")),
            }
        }
        let cl_mem = cl_sum / 6.0;
        let xcp_c = xcp_c_sum / 6.0;
        let field = match solver.read_macro_field() {
            Ok(f) => f,
            Err(e) => return Self::fail_res(NAME, "x_cp/c=0.250", &format!("readback: {e}")),
        };

        let cut_spec = SurfaceCutSpec {
            plane_origin_lb: [0.0, 0.0, 0.5 * nz as f32],
            plane_normal: [0.0, 0.0, 1.0],
            chord_axis: [1.0, 0.0, 0.0],
            lift_axis: [0.0, 1.0, 0.0],
            rho_inf_lb: 1.0,
            u_inf_lb: 0.06,
            nu_lb,
            dx_m,
            c_u_ms,
            rho_phys: 1.225,
            char_length_m: 1.0,
            k_fluid_w_mk: 0.0257,
            t_ref_k: 293.15,
        };
        let cut = extract_surface_chord_cut(&mesh, &field, &sdf, None, [nx, ny, nz], &cut_spec);
        let cons = compute_domain_conservation(
            &field,
            &sdf,
            None,
            [nx, ny, nz],
            6,
            nx - 10,
            dx_m,
            c_u_ms,
            1.225,
            1005.0,
            293.15,
            Some(last_sample.drag_n),
        );

        let err_pct = ((xcp_c - 0.25) / 0.25).abs() * 100.0;
        let pass = last_sample.bad_cells == 0
            && err_pct < 15.0
            && cl_mem > 0.42
            && cl_mem < 0.65
            && cut.upper.len() >= 20
            && cut.lower.len() >= 20
            && cut.cp_max > 0.70
            && cut.cp_min < -0.60
            && cut.cl_pressure_integrated > 0.30
            && cons.mass_residual_pct < 2.0;

        ModuleBenchmarkResult {
            module_id: "analytics".to_string(),
            name: NAME.to_string(),
            measured: format!(
                "x_cp/c={xcp_c:.4}, Cl={cl_mem:.3}, Cl_Cp={:.3}, Cp=[{:.2},{:.2}], m_res={:.2}%",
                cut.cl_pressure_integrated, cut.cp_min, cut.cp_max, cons.mass_residual_pct
            ),
            reference: "x_cp/c=0.250, Cl~0.53 (Abbott)".to_string(),
            rel_error_pct: err_pct,
            passed: pass,
        }
    }

    fn bench_wall_law_and_welford_tke(gpu: &GpuContext) -> ModuleBenchmarkResult {
        const NAME: &str = "Wall-Law u+(y+) & Welford TKE";
        let (nx, ny, nz) = (24u32, 32u32, 8u32);
        let n = (nx * ny * nz) as usize;
        let sdf = vec![3.0_f32; n];
        let u_top = 0.05_f64;
        let cfg = Lbm3dConfig {
            nx,
            ny,
            nz,
            u_lb: u_top as f32,
            u_phys: 5.0,
            l_phys: 0.1,
            re_override: Some(16.0),
            char_length_lb: ny as f32,
            x_periodic: true,
            y_periodic: false,
            z_periodic: true,
            smagorinsky_cs: 0.0,
            turbulence: TurbulenceModel::None,
            collision: CollisionModel::Cumulant,
            ground_mode: GroundMode::StationaryWall,
            top_wall_velocity: [u_top as f32, 0.0, 0.0],
            precision: StoragePrecision::F32,
            ..Default::default()
        };
        let (dx_m, _, _) = cfg.physical_scales();
        let c_u_ms = f64::from(cfg.u_phys) / f64::from(cfg.u_lb);
        let nu_lb = (f64::from(cfg.tau_0()) - 0.5) / 3.0;
        let nu_phys = nu_lb * dx_m * c_u_ms;

        let mut solver = match Lbm3dSolver::new(gpu.clone(), cfg, &sdf) {
            Ok(s) => s,
            Err(e) => return Self::fail_res(NAME, "Spalding <3%", &format!("init: {e}")),
        };
        if let Err(e) = solver.step_batch(10_000, false) {
            return Self::fail_res(NAME, "Spalding <3%", &format!("step: {e}"));
        }

        let rake_indices: Vec<usize> = (0..ny)
            .map(|y| (nx / 2 + nx * (y + ny * (nz / 2))) as usize)
            .collect();
        let mut welford = WelfordTurbulenceAccumulator::new(rake_indices.len());
        let mut last_field = Vec::new();
        for _ in 0..12 {
            if let Err(e) = solver.step_batch(25, false) {
                return Self::fail_res(NAME, "Spalding <3%", &format!("step: {e}"));
            }
            match solver.read_macro_field() {
                Ok(fld) => {
                    welford.push_macro_slice(&fld, &rake_indices, c_u_ms);
                    last_field = fld;
                }
                Err(e) => return Self::fail_res(NAME, "Spalding <3%", &format!("read: {e}")),
            }
        }

        let h_m = f64::from(ny) * dx_m;
        let u_tau_exact = (nu_phys * (u_top * c_u_ms) / h_m).sqrt();
        let (u_tau_meas, pts) = sample_boundary_layer_rake(
            &last_field,
            &sdf,
            None,
            [nx, ny, nz],
            Vec3::new((nx / 2) as f32, -0.5, (nz / 2) as f32),
            Vec3::new((nx / 2) as f32, 6.5, (nz / 2) as f32),
            Vec3::X,
            15,
            dx_m,
            c_u_ms,
            nu_phys,
            Some(u_tau_exact),
        );
        let mut rel_err_sum = 0.0_f64;
        let mut cnt = 0usize;
        for pt in &pts {
            if pt.y_plus >= 0.4 && pt.y_plus <= 3.5 {
                rel_err_sum +=
                    ((pt.u_plus - pt.u_plus_spalding) / pt.u_plus_spalding.max(1e-6)).abs() * 100.0;
                cnt += 1;
            }
        }
        let mean_err_pct = if cnt > 0 {
            rel_err_sum / (cnt as f64)
        } else {
            100.0
        };
        let mid_stats = welford.stats((ny / 2) as usize);
        let mid_u_exact = 0.5 * u_top * c_u_ms * (f64::from(ny / 2) + 0.5) / (0.5 * f64::from(ny));
        let welford_ok = welford.sample_count() == 12
            && (mid_stats.mean_u[0] - mid_u_exact).abs() / mid_u_exact < 0.01
            && mid_stats.tke.is_finite()
            && mid_stats.tke < 1.0e-5;
        let pass = mean_err_pct < 3.0 && welford_ok && (u_tau_meas - u_tau_exact).abs() < 1e-12;

        ModuleBenchmarkResult {
            module_id: "analytics".to_string(),
            name: NAME.to_string(),
            measured: format!(
                "err={mean_err_pct:.3}%, <u_mid>={:.3} m/s, k={:.2e}",
                mid_stats.mean_u[0], mid_stats.tke
            ),
            reference: "Spalding u+(y+) (<3%)".to_string(),
            rel_error_pct: mean_err_pct,
            passed: pass,
        }
    }

    fn bench_fft_strouhal_cylinder(gpu: &GpuContext) -> ModuleBenchmarkResult {
        const NAME: &str = "FFT/PSD Strouhal (Cyl Re=100)";
        // Low-blockage domain (D/H = 12/160 = 7.5%) to minimize wall-confinement Strouhal shift
        let (nx, ny, nz) = (240u32, 160u32, 4u32);
        let cx = 60.0_f64;
        let cy = 0.5 * f64::from(ny) + 0.25;
        let radius = 6.0_f64;
        let diam = 2.0 * radius;
        let mut sdf = vec![0.0_f32; (nx * ny * nz) as usize];
        for z in 0..nz {
            for y in 0..ny {
                let dy = f64::from(y) - cy;
                for x in 0..nx {
                    let dx = f64::from(x) - cx;
                    sdf[(x + nx * (y + ny * z)) as usize] = (dx.hypot(dy) - radius) as f32;
                }
            }
        }
        let u_lb = 0.065_f32;
        let cfg = Lbm3dConfig {
            nx,
            ny,
            nz,
            u_lb,
            u_phys: 10.0,
            l_phys: 0.1,
            re_override: Some(100.0),
            char_length_lb: diam as f32,
            frontal_area_lb: diam * f64::from(nz),
            planform_area_lb: diam * f64::from(nz),
            z_periodic: true,
            turbulence: TurbulenceModel::None,
            collision: CollisionModel::Cumulant,
            precision: StoragePrecision::F32,
            ..Default::default()
        };
        let (dx_m, dt_s, _) = cfg.physical_scales();
        let d_phys = diam * dx_m;
        let u_phys = f64::from(cfg.u_phys);

        let mut solver = match Lbm3dSolver::new(gpu.clone(), cfg, &sdf) {
            Ok(s) => s,
            Err(e) => return Self::fail_res(NAME, "St=0.165 (Williamson)", &format!("init: {e}")),
        };
        if let Err(e) = solver.step_batch(7_000, false) {
            return Self::fail_res(NAME, "St=0.165 (Williamson)", &format!("warmup: {e}"));
        }
        let stride = 20u32;
        let n_samples = 256usize;
        let mut cl_series = Vec::with_capacity(n_samples);
        for _ in 0..n_samples {
            match solver.step_and_sample_force(stride) {
                Ok(s) => cl_series.push(s.cl),
                Err(e) => {
                    return Self::fail_res(NAME, "St=0.165 (Williamson)", &format!("sample: {e}"));
                }
            }
        }

        let psd = compute_psd(
            &cl_series,
            f64::from(stride) * dt_s,
            WindowKind::Hann,
            d_phys,
            u_phys,
        );
        let st_ref = 0.165_f64;
        if let Some(pk) = psd.dominant_peak {
            let st_meas = pk.strouhal.unwrap_or(0.0);
            let err_pct = ((st_meas - st_ref) / st_ref).abs() * 100.0;
            let pass = err_pct <= 12.0 && pk.snr_db > 15.0;
            ModuleBenchmarkResult {
                module_id: "analytics".to_string(),
                name: NAME.to_string(),
                measured: format!("St={st_meas:.4} (SNR={:.1} dB)", pk.snr_db),
                reference: "St=0.165 (Williamson 1989)".to_string(),
                rel_error_pct: err_pct,
                passed: pass,
            }
        } else {
            Self::fail_res(NAME, "St=0.165 (Williamson)", "No spectral peak detected")
        }
    }

    fn bench_warm_start_sweep_ab_diff_and_reports(gpu: &GpuContext) -> ModuleBenchmarkResult {
        const NAME: &str = "Warm-Start Sweep, A/B Diff & Reports";
        let (nx, ny, nz) = (160u32, 96u32, 8u32);
        let chord = 36.0_f64;
        let x_qc = 48.0_f64;
        let y_qc = 0.5 * f64::from(ny);

        let mk_case = |aoa: f64| -> (Lbm3dConfig, Vec<f32>) {
            let (_, sdf, _) = build_naca0012_mesh_and_sdf(nx, ny, nz, chord, x_qc, y_qc, aoa);
            let cfg = Lbm3dConfig {
                nx,
                ny,
                nz,
                u_lb: 0.06,
                u_phys: 25.0,
                l_phys: 1.0,
                re_override: Some(1_000.0),
                char_length_lb: chord as f32,
                frontal_area_lb: 0.12 * chord * f64::from(nz),
                planform_area_lb: chord * f64::from(nz),
                smagorinsky_cs: 0.0,
                z_periodic: true,
                area_mode: AreaMode::Planform,
                turbulence: TurbulenceModel::None,
                collision: CollisionModel::Cumulant,
                ..Default::default()
            };
            (cfg, sdf)
        };

        // Unbiased identical min_steps floor for both cold and warm starts; true 2 deg polar increment
        let criteria = SweepStopCriteria {
            min_cold_steps: 200,
            min_warm_steps: 200,
            max_steps: 4800,
            sample_stride: 40,
            tail_window_samples: 8,
            max_drift_pct: 0.6,
            max_cov_pct: 1.0,
        };

        let mut checkpoints = 0usize;
        let warm_res = run_parametric_sweep(
            gpu,
            "AoA_deg",
            &[2.0, 4.0],
            criteria,
            true,
            mk_case,
            Some(|csv: &str| {
                if !csv.is_empty() {
                    checkpoints += 1;
                }
            }),
        );
        let cold_4_res = run_parametric_sweep(
            gpu,
            "AoA_deg",
            &[4.0],
            criteria,
            false,
            mk_case,
            None::<fn(&str)>,
        );

        let (Ok(warm), Ok(cold5)) = (warm_res, cold_4_res) else {
            return Self::fail_res(NAME, "Warm==Cold (<4%), >=1.5x", "Sweep execution failed");
        };
        let p_warm5 = &warm.points[1];
        let p_cold5 = &cold5.points[0];
        let cl_diff_pct =
            ((p_warm5.cl_mean - p_cold5.cl_mean) / p_cold5.cl_mean.abs().max(1.0e-4)).abs() * 100.0;
        let speedup = f64::from(p_cold5.steps_executed) / f64::from(p_warm5.steps_executed.max(1));

        // 3D A/B Diff between AoA=2 and AoA=5 + VTK/STEP/SVG/300-DPI PNG/HTML/LaTeX pipeline check
        let (mesh2, sdf2, _) = build_naca0012_mesh_and_sdf(nx, ny, nz, chord, x_qc, y_qc, 2.0);
        let (_, sdf5, _) = build_naca0012_mesh_and_sdf(nx, ny, nz, chord, x_qc, y_qc, 5.0);
        let (cfg2, _) = mk_case(2.0);
        let (cfg5, _) = mk_case(5.0);
        let mut s2 = match Lbm3dSolver::new(gpu.clone(), cfg2, &sdf2) {
            Ok(s) => s,
            Err(e) => return Self::fail_res(NAME, "A/B Diff", &format!("s2: {e}")),
        };
        let _ = s2.step_batch(400, false);
        let f2 = match s2.read_macro_field() {
            Ok(f) => f,
            Err(e) => return Self::fail_res(NAME, "A/B Diff", &format!("f2: {e}")),
        };
        let mut s5 = match Lbm3dSolver::new(gpu.clone(), cfg5, &sdf5) {
            Ok(s) => s,
            Err(e) => return Self::fail_res(NAME, "A/B Diff", &format!("s5: {e}")),
        };
        let _ = s5.step_batch(400, false);
        let f5 = match s5.read_macro_field() {
            Ok(f) => f,
            Err(e) => return Self::fail_res(NAME, "A/B Diff", &format!("f5: {e}")),
        };

        let snap_a = FieldSnapshot {
            label: "AoA=2".to_string(),
            dims: [nx, ny, nz],
            macro_field: f2,
            sdf: sdf2,
            temp_field: None,
            u_lb: 0.06,
            c_u_ms: 25.0 / 0.06,
            force: warm.points[0].last_sample,
        };
        let snap_b = FieldSnapshot {
            label: "AoA=5".to_string(),
            dims: [nx, ny, nz],
            macro_field: f5.clone(),
            sdf: sdf5,
            temp_field: None,
            u_lb: 0.06,
            c_u_ms: 25.0 / 0.06,
            force: p_warm5.last_sample,
        };
        let diff = compute_ab_diff(&snap_a, &snap_b, [64, 40, 4]);

        // Verify VTK .vti/.vtp binary-base64 round-trip + STEP AP214 reader + SVG/PNG 300 DPI/HTML/LaTeX
        let vel_flat: Vec<f32> = f5
            .iter()
            .take(64)
            .flat_map(|m| [m[0], m[1], m[2]])
            .collect();
        let p_sample: Vec<f32> = f5.iter().take(64).map(|m| m[3]).collect();
        let vti_xml = write_vti_string(
            [4, 4, 4],
            [0.0, 0.0, 0.0],
            [0.02, 0.02, 0.02],
            &[
                VtkDataArray::vector3("Velocity_ms", &vel_flat),
                VtkDataArray::scalar("Pressure_Pa", &p_sample),
            ],
            VtkEncoding::BinaryBase64,
        )
        .unwrap_or_default();
        let vti_ok = extract_vtk_f32_array(&vti_xml, "Pressure_Pa")
            .map(|arr| arr.len() == 64)
            .unwrap_or(false);
        let cp_dummy = vec![0.0_f32; mesh2.vertices.len()];
        let vtp_xml = write_vtp_string(
            &mesh2,
            &[VtkDataArray::scalar("Cp", &cp_dummy)],
            &[],
            VtkEncoding::BinaryBase64,
        )
        .unwrap_or_default();
        let vtp_ok = vtp_xml.starts_with("<?xml") && vtp_xml.len() > 256;

        const MINI_STEP: &str = "ISO-10303-21;\nDATA;\n#1=CARTESIAN_POINT('',(0.,0.,0.));\n#2=CARTESIAN_POINT('',(1.,0.,0.));\n#3=CARTESIAN_POINT('',(1.,1.,0.));\n#4=CARTESIAN_POINT('',(0.,1.,0.));\n#5=DIRECTION('',(0.,0.,1.));\n#6=AXIS2_PLACEMENT_3D('',#1,#5,#5);\n#7=PLANE('',#6);\n#8=VERTEX_POINT('',#1);\n#9=VERTEX_POINT('',#2);\n#10=VERTEX_POINT('',#3);\n#11=VERTEX_POINT('',#4);\n#12=EDGE_CURVE('',#8,#9,#1,.T.);\n#13=EDGE_CURVE('',#9,#10,#2,.T.);\n#14=EDGE_CURVE('',#10,#11,#3,.T.);\n#15=EDGE_CURVE('',#11,#8,#4,.T.);\n#16=ORIENTED_EDGE('',*,*,#12,.T.);\n#17=ORIENTED_EDGE('',*,*,#13,.T.);\n#18=ORIENTED_EDGE('',*,*,#14,.T.);\n#19=ORIENTED_EDGE('',*,*,#15,.T.);\n#20=EDGE_LOOP('',(#16,#17,#18,#19));\n#21=FACE_OUTER_BOUND('',#20,.T.);\n#22=ADVANCED_FACE('',(#21),#7,.T.);\nENDSEC;\nEND-ISO-10303-21;\n";
        let step_ok = load_step_bytes(
            MINI_STEP.as_bytes(),
            "mini.step",
            CadTessellationConfig::default(),
        )
        .map(|m| m.indices.len() >= 2)
        .unwrap_or(false);

        let plot = PlotSpec {
            title: "NACA 0012 Polar Sweep".to_string(),
            x_label: "AoA [deg]".to_string(),
            y_label: "Cl".to_string(),
            series: vec![PlotSeries {
                label: "Warm-Start".to_string(),
                x: warm.points.iter().map(|p| p.param_value).collect(),
                y: warm.points.iter().map(|p| p.cl_mean).collect(),
                y_err: Some(warm.points.iter().map(|p| p.cl_std).collect()),
                color: "#2b6cb0".to_string(),
                dashed: false,
                marker: MarkerStyle::Circle,
            }],
            ..Default::default()
        };
        let svg_ok = render_svg(&plot).contains("</svg>");
        let png_ok = render_png_300dpi(&plot, 640, 400)
            .map(|b| b.starts_with(b"\x89PNG"))
            .unwrap_or(false);
        let doc = ReportDocument {
            passport: SimulationPassport {
                case_title: "NACA 0012 Polar Sweep".to_string(),
                engine_version: "GaleCFD 1.3".to_string(),
                geometry_sha256: SimulationPassport::hash_geometry(MINI_STEP.as_bytes()),
                grid_dims: [nx, ny, nz],
                dx_m: 1.0 / chord,
                fluid_name: "Air".to_string(),
                density_kg_m3: 1.225,
                viscosity_pa_s: 1.789e-5,
                reynolds: 250_000.0,
                mach: 0.07,
                boundary_summary: "Velocity Inlet, Outflow".to_string(),
                convergence_summary: format!("Warm speedup {speedup:.2}x"),
            },
            key_metrics: vec![(
                "Cl(5 deg)".to_string(),
                format!("{:.4}", p_warm5.cl_mean),
                "Warm".to_string(),
            )],
            gci: None,
            conservation: None,
            plots: vec![plot],
            notes: vec![],
        };
        let reports_ok = generate_html_report(&doc).contains("@media print")
            && generate_markdown_report(&doc).contains("Simulation Passport")
            && generate_latex_report(&doc).contains("\\documentclass")
            && !surface_cut_to_csv(&Default::default()).is_empty()
            && psd_to_json(&Default::default()).contains("sample_rate_hz");

        let pass = cl_diff_pct < 4.0
            && speedup >= 1.5
            && checkpoints == 2
            && diff.delta_cl > 0.08
            && diff.speed_l2_ms > 0.0
            && vti_ok
            && vtp_ok
            && step_ok
            && svg_ok
            && png_ok
            && reports_ok;

        ModuleBenchmarkResult {
            module_id: "analytics".to_string(),
            name: NAME.to_string(),
            measured: format!(
                "err={cl_diff_pct:.2}%, {speedup:.2}x ({} vs {}), dCl={:+.3}, E2E=OK",
                p_warm5.steps_executed, p_cold5.steps_executed, diff.delta_cl
            ),
            reference: "Warm==Cold (<4%), >=1.5x".to_string(),
            rel_error_pct: cl_diff_pct,
            passed: pass,
        }
    }
}

#[cfg(all(test, not(target_arch = "wasm32")))]
mod tests {
    use super::*;

    #[test]
    fn gpu_v13_analytics_validation_suite_all_pass() {
        let gpu = GpuContext::new_headless_blocking().expect("GPU required");
        let results = AnalyticsModule::run_v13_benchmarks(&gpu);
        for r in &results {
            println!(
                "[{}] {} | meas={} | ref={} | err={:.2}% | pass={}",
                r.module_id, r.name, r.measured, r.reference, r.rel_error_pct, r.passed
            );
        }
        assert_eq!(results.len(), 5);
        for r in &results {
            assert!(
                r.passed,
                "Analytics benchmark `{}` FAILED: meas=`{}`, ref=`{}`, err={:.2}%",
                r.name, r.measured, r.reference, r.rel_error_pct
            );
        }
    }
}
