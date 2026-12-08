//! Automated scientific validation suite (`--validate`) and GPU throughput benchmarks (`--bench`).

use crate::cli::write_telemetry_csv;
use anyhow::Result;
use galecfd_geo::{
    generate_cube, generate_cylinder, generate_naca_4digit, generate_sphere, load_3mf_bytes,
    voxelize_mesh, write_stored_3mf_bytes, TransformConfig,
};
use galecfd_lbm::{
    analytical_darcy_forchheimer_dp, earth_atmosphere, find_fan_preset, AreaMode, DomainWallMode,
    DuctBoundaryConfig, DuctInletMode, DuctOutletMode, FanPort, FanPortRole, FlowAxis, FlowRegime,
    FluidPreset, FluidSpec, FluxPlaneSpec, ForceSample, GpuContext, GridPreset, Lbm3dConfig,
    Lbm3dSolver, LineRakeSpec, PassiveScalarConfig, PorousPreset, PorousZone, ProbeEvalRequest,
    ProbeEvaluator, ScalarSourceMode, SimulationMode, SolarActivity, StoragePrecision,
    TurbulenceModel,
};
use galecfd_project::{ObjectTransform, ProjectFile, ProjectRuntimeSnapshot, SceneTree};
use galecfd_render::{ClipBox, OrbitCamera};
use rustfft::{num_complex::Complex, FftPlanner};
use std::f64::consts::PI;
use std::fmt::Write as _;
use std::path::Path;
use web_time::Instant;

#[derive(Clone, Debug)]
struct BenchSummary {
    name: String,
    grid: String,
    reynolds: String,
    measured: String,
    literature: String,
    pass_band: String,
    error_pct: String,
    mlups: f64,
    vram_mib: f64,
    passed: bool,
}

fn compute_dominant_strouhal(cl_series: &[f64], dt_steps: f64, d_lb: f64, u_lb: f64) -> f64 {
    let n = cl_series.len();
    if n < 16 {
        return 0.0;
    }
    let mean = cl_series.iter().sum::<f64>() / (n as f64);
    let n_fft = (n * 4).next_power_of_two().max(4096);
    let mut buf = vec![Complex::new(0.0_f64, 0.0_f64); n_fft];

    for (i, &val) in cl_series.iter().enumerate() {
        let hann = 0.5 * (1.0 - (2.0 * PI * (i as f64) / ((n - 1) as f64)).cos());
        buf[i].re = (val - mean) * hann;
    }

    let mut planner = FftPlanner::<f64>::new();
    let fft = planner.plan_fft_forward(n_fft);
    fft.process(&mut buf);

    let half = n_fft / 2;
    let mut best_k = 1usize;
    let mut best_mag = -1.0_f64;
    for (k, c) in buf.iter().enumerate().take(half).skip(1) {
        let mag2 = c.norm_sqr();
        if mag2 > best_mag {
            best_mag = mag2;
            best_k = k;
        }
    }

    // Parabolic interpolation around peak bin for sub-bin frequency accuracy
    let mut k_interp = best_k as f64;
    if best_k > 1 && best_k + 1 < half {
        let m_l = buf[best_k - 1].norm();
        let m_c = buf[best_k].norm();
        let m_r = buf[best_k + 1].norm();
        let denom = m_l - 2.0 * m_c + m_r;
        if denom.abs() > 1e-12 {
            let delta = 0.5 * (m_l - m_r) / denom;
            k_interp += delta.clamp(-0.5, 0.5);
        }
    }

    let f_shed = k_interp / ((n_fft as f64) * dt_steps);
    f_shed * d_lb / u_lb
}

fn run_cylinder_re100(gpu: &GpuContext) -> Result<BenchSummary> {
    let (nx, ny, nz) = (320u32, 192u32, 4u32);
    let d_lb = 16.0_f64;
    let u_lb = 0.06_f32;
    let cyl = generate_cylinder(0.5, 2.0, 96, false);
    let voxel = voxelize_mesh(
        &cyl,
        nx,
        ny,
        nz,
        &TransformConfig {
            target_length_lb: Some(d_lb as f32),
            // +0.5 lattice offset from exact midplane seeds natural vortex shedding
            center_lb: Some([80.0, 96.0, 1.5]),
            full_span_z: true,
            ..Default::default()
        },
    );

    let a_ref = d_lb * f64::from(nz);
    let cfg = Lbm3dConfig {
        nx,
        ny,
        nz,
        u_lb,
        re_override: Some(100.0),
        char_length_lb: d_lb as f32,
        frontal_area_lb: a_ref,
        planform_area_lb: a_ref,
        smagorinsky_cs: 0.0, // Re=100 laminar DNS validation
        z_periodic: true,
        use_trt: true,
        use_bouzidi: true,
        precision: StoragePrecision::F32,
        area_mode: AreaMode::Frontal,
        ..Default::default()
    };

    let mut solver = Lbm3dSolver::new(gpu.clone(), cfg, &voxel.sdf)?;
    let total_steps = 24_000_u32;
    let sample_interval = 10_u32;
    let mut samples: Vec<ForceSample> =
        Vec::with_capacity((total_steps / sample_interval) as usize);

    let t0 = Instant::now();
    for _ in 0..(total_steps / sample_interval) {
        let s = solver.step_and_sample_force(sample_interval)?;
        samples.push(s);
    }
    let elapsed = t0.elapsed().as_secs_f64();
    let mlups = f64::from(nx * ny * nz) * f64::from(total_steps) / (elapsed * 1e6);

    write_telemetry_csv(Path::new("docs/validation/cylinder_re100.csv"), &samples)?;

    // Discard first 10,000 steps (1000 samples)
    let steady = &samples[1000..];
    let cd_mean = steady.iter().map(|s| s.cd).sum::<f64>() / (steady.len() as f64);
    let cl_vals: Vec<f64> = steady.iter().map(|s| s.cl).collect();
    let st = compute_dominant_strouhal(&cl_vals, f64::from(sample_interval), d_lb, f64::from(u_lb));

    let passed = (0.145..=0.185).contains(&st) && (1.15..=1.55).contains(&cd_mean);
    let cd_err = ((cd_mean - 1.33).abs() / 1.33) * 100.0;
    let st_err = ((st - 0.164).abs() / 0.164) * 100.0;

    println!(
        "[Benchmark 1] Cylinder Re=100: Cd={cd_mean:.4} (err {cd_err:.1}%), St={st:.4} (err {st_err:.1}%), MLUPS/s={mlups:.1} -> {}",
        if passed { "PASS" } else { "FAIL" }
    );

    Ok(BenchSummary {
        name: "1. Cylinder (Z-periodic)".to_string(),
        grid: format!("{nx}×{ny}×{nz}"),
        reynolds: "100".to_string(),
        measured: format!("Cd={cd_mean:.3}, St={st:.4}"),
        literature: "Cd=1.33, St=0.164".to_string(),
        pass_band: "Cd∈[1.15,1.55], St∈[0.145,0.185]".to_string(),
        error_pct: format!("Cd {cd_err:.1}%, St {st_err:.1}%"),
        mlups,
        vram_mib: solver.vram_bytes() as f64 / (1024.0 * 1024.0),
        passed,
    })
}

fn run_sphere_re100(gpu: &GpuContext) -> Result<BenchSummary> {
    let (nx, ny, nz) = (192u32, 96u32, 96u32);
    let d_lb = 18.0_f64;
    let r_lb = 0.5 * d_lb;
    let u_lb = 0.06_f32;
    let sphere = generate_sphere(0.5, 40, 80);
    let voxel = voxelize_mesh(
        &sphere,
        nx,
        ny,
        nz,
        &TransformConfig {
            target_length_lb: Some(d_lb as f32),
            center_lb: Some([54.0, 47.5, 47.5]),
            ..Default::default()
        },
    );

    let a_ref = PI * r_lb * r_lb;
    let cfg = Lbm3dConfig {
        nx,
        ny,
        nz,
        u_lb,
        re_override: Some(100.0),
        char_length_lb: d_lb as f32,
        frontal_area_lb: a_ref,
        planform_area_lb: a_ref,
        smagorinsky_cs: 0.0,
        z_periodic: false,
        use_trt: true,
        use_bouzidi: true,
        precision: StoragePrecision::F32,
        area_mode: AreaMode::Frontal,
        ..Default::default()
    };

    let mut solver = Lbm3dSolver::new(gpu.clone(), cfg, &voxel.sdf)?;
    let total_steps = 6_000_u32;
    let sample_interval = 50_u32;
    let mut samples = Vec::new();
    let t0 = Instant::now();
    for _ in 0..(total_steps / sample_interval) {
        samples.push(solver.step_and_sample_force(sample_interval)?);
    }
    let elapsed = t0.elapsed().as_secs_f64();
    let mlups = f64::from(nx * ny * nz) * f64::from(total_steps) / (elapsed * 1e6);

    write_telemetry_csv(Path::new("docs/validation/sphere_re100.csv"), &samples)?;

    // Average steps 4000..6000 (samples 80..120)
    let steady = &samples[80..];
    let cd_mean = steady.iter().map(|s| s.cd).sum::<f64>() / (steady.len() as f64);
    let cl_mean = steady.iter().map(|s| s.cl).sum::<f64>() / (steady.len() as f64);
    let passed = (0.95..=1.25).contains(&cd_mean) && cl_mean.abs() < 0.03;
    let err = ((cd_mean - 1.09).abs() / 1.09) * 100.0;

    println!(
        "[Benchmark 2] Sphere Re=100: Cd={cd_mean:.4} (err {err:.1}%), Cl={cl_mean:.5}, MLUPS/s={mlups:.1} -> {}",
        if passed { "PASS" } else { "FAIL" }
    );

    Ok(BenchSummary {
        name: "2. 3D Sphere".to_string(),
        grid: format!("{nx}×{ny}×{nz}"),
        reynolds: "100".to_string(),
        measured: format!("Cd={cd_mean:.3}, |Cl|={:.4}", cl_mean.abs()),
        literature: "Cd=1.09, Cl=0.000".to_string(),
        pass_band: "Cd∈[0.95,1.25], |Cl|<0.03".to_string(),
        error_pct: format!("{err:.1}%"),
        mlups,
        vram_mib: solver.vram_bytes() as f64 / (1024.0 * 1024.0),
        passed,
    })
}

fn run_sphere_re1000(gpu: &GpuContext) -> Result<BenchSummary> {
    let (nx, ny, nz) = (256u32, 128u32, 128u32);
    let d_lb = 24.0_f64;
    let r_lb = 0.5 * d_lb;
    let u_lb = 0.06_f32;
    let sphere = generate_sphere(0.5, 40, 80);
    let voxel = voxelize_mesh(
        &sphere,
        nx,
        ny,
        nz,
        &TransformConfig {
            target_length_lb: Some(d_lb as f32),
            center_lb: Some([68.0, 63.5, 63.5]),
            ..Default::default()
        },
    );

    let a_ref = PI * r_lb * r_lb;
    let cfg = Lbm3dConfig {
        nx,
        ny,
        nz,
        u_lb,
        re_override: Some(1000.0),
        char_length_lb: d_lb as f32,
        frontal_area_lb: a_ref,
        planform_area_lb: a_ref,
        smagorinsky_cs: 0.16,
        z_periodic: false,
        use_trt: true,
        use_bouzidi: true,
        precision: StoragePrecision::F32,
        area_mode: AreaMode::Frontal,
        ..Default::default()
    };

    let mut solver = Lbm3dSolver::new(gpu.clone(), cfg, &voxel.sdf)?;
    let total_steps = 10_000_u32;
    let sample_interval = 25_u32;
    let mut samples = Vec::with_capacity((total_steps / sample_interval) as usize);
    let t0 = Instant::now();
    for _ in 0..(total_steps / sample_interval) {
        samples.push(solver.step_and_sample_force(sample_interval)?);
    }
    let elapsed = t0.elapsed().as_secs_f64();
    let mlups = f64::from(nx * ny * nz) * f64::from(total_steps) / (elapsed * 1e6);

    write_telemetry_csv(Path::new("docs/validation/sphere_re1000.csv"), &samples)?;

    // Average steps 5000..10000 (samples 200..400)
    let steady = &samples[200..];
    let cd_mean = steady.iter().map(|s| s.cd).sum::<f64>() / (steady.len() as f64);
    let passed = (0.38..=0.58).contains(&cd_mean);
    let err = ((cd_mean - 0.47).abs() / 0.47) * 100.0;

    println!(
        "[Benchmark 3] Sphere Re=1000 (LES): Cd={cd_mean:.4} (err {err:.1}%), MLUPS/s={mlups:.1} -> {}",
        if passed { "PASS" } else { "FAIL" }
    );

    Ok(BenchSummary {
        name: "3. 3D Sphere (LES)".to_string(),
        grid: format!("{nx}×{ny}×{nz}"),
        reynolds: "1000".to_string(),
        measured: format!("Cd={cd_mean:.3}"),
        literature: "Cd=0.47".to_string(),
        pass_band: "Cd∈[0.38,0.58]".to_string(),
        error_pct: format!("{err:.1}%"),
        mlups,
        vram_mib: solver.vram_bytes() as f64 / (1024.0 * 1024.0),
        passed,
    })
}

fn run_naca0012_sweep(gpu: &GpuContext) -> Result<BenchSummary> {
    let (nx, ny, nz) = (576u32, 256u32, 4u32);
    let chord_lb = 128.0_f64;
    let u_lb = 0.06_f32;
    let wing = generate_naca_4digit("0012", 1.0, 2.0, 96, 4, true)?;
    let a_ref = chord_lb * f64::from(nz);

    let aoas = [0.0_f32, 5.0_f32, 10.0_f32];
    let mut cls = Vec::with_capacity(3);
    let mut cds = Vec::with_capacity(3);
    let mut mlups_sum = 0.0;
    let mut vram_mib = 0.0;

    for &aoa in &aoas {
        let voxel = voxelize_mesh(
            &wing,
            nx,
            ny,
            nz,
            &TransformConfig {
                pitch_aoa_deg: aoa,
                target_length_lb: Some(chord_lb as f32),
                center_lb: Some([160.0, 127.5, 1.5]),
                full_span_z: true,
                ..Default::default()
            },
        );
        let cfg = Lbm3dConfig {
            nx,
            ny,
            nz,
            u_lb,
            re_override: Some(50_000.0),
            char_length_lb: chord_lb as f32,
            frontal_area_lb: voxel.frontal_area_lb,
            planform_area_lb: a_ref,
            smagorinsky_cs: 0.14,
            z_periodic: true,
            use_trt: true,
            use_bouzidi: true,
            precision: StoragePrecision::F32,
            area_mode: AreaMode::Planform,
            ..Default::default()
        };

        let mut solver = Lbm3dSolver::new(gpu.clone(), cfg, &voxel.sdf)?;
        vram_mib = solver.vram_bytes() as f64 / (1024.0 * 1024.0);
        let total_steps = 8_000_u32;
        let sample_interval = 40_u32;
        let mut samples = Vec::with_capacity((total_steps / sample_interval) as usize);
        let t0 = Instant::now();
        for _ in 0..(total_steps / sample_interval) {
            samples.push(solver.step_and_sample_force(sample_interval)?);
        }
        let elapsed = t0.elapsed().as_secs_f64();
        mlups_sum += f64::from(nx * ny * nz) * f64::from(total_steps) / (elapsed * 1e6);

        let csv_path = format!("docs/validation/naca0012_aoa_{:.0}.csv", aoa);
        write_telemetry_csv(Path::new(&csv_path), &samples)?;

        // Average steps 4000..8000 (samples 100..200)
        let steady = &samples[100..];
        let cl_mean = steady.iter().map(|s| s.cl).sum::<f64>() / (steady.len() as f64);
        let cd_mean = steady.iter().map(|s| s.cd).sum::<f64>() / (steady.len() as f64);
        cls.push(cl_mean);
        cds.push(cd_mean);
    }

    let mlups = mlups_sum / 3.0;
    let passed = cls[0].abs() < 0.05 && cls[1] > 0.35 && cls[2] > cls[1];

    // Thin-airfoil reference Cl(5°) ~ 0.55, Cl(10°) ~ 1.05 at attached wind-tunnel Re
    println!(
        "[Benchmark 4] NACA 0012 (Re=50000): Cl(0°)={:.4}, Cl(5°)={:.4}, Cl(10°)={:.4} (Cd={:.3}/{:.3}/{:.3}), MLUPS/s={mlups:.1} -> {}",
        cls[0], cls[1], cls[2], cds[0], cds[1], cds[2],
        if passed { "PASS" } else { "FAIL" }
    );

    Ok(BenchSummary {
        name: "4. NACA 0012 (Z-periodic)".to_string(),
        grid: format!("{nx}×{ny}×{nz}"),
        reynolds: "50000".to_string(),
        measured: format!("Cl={:.3} / {:.3} / {:.3}", cls[0], cls[1], cls[2]),
        literature: "Cl(0°)=0, Cl(5°)≈0.55, Cl(10°)>Cl(5°)".to_string(),
        pass_band: "|Cl(0°)|<0.05, Cl(5°)>0.35, Cl(10°)>Cl(5°)".to_string(),
        error_pct: format!("ΔCl(0°)={:.3}", cls[0].abs()),
        mlups,
        vram_mib,
        passed,
    })
}

fn run_atmosphere_validation() -> BenchSummary {
    let checkpoints = [
        (0.0_f64, 288.15_f64, 101_325.0_f64, 1.225_f64),
        (11.0, 216.77, 22_700.0, 0.3648),
        (20.0, 216.65, 5_529.3, 0.08891),
        (50.0, 270.65, 79.779, 1.0269e-3),
        (86.0, 186.946, 0.3734, 6.958e-6),
    ];
    let mut max_rel_err = 0.0_f64;
    for &(h, t_ref, p_ref, rho_ref) in &checkpoints {
        let s = earth_atmosphere(h, SolarActivity::Nominal);
        max_rel_err = max_rel_err
            .max(((s.temperature_k - t_ref) / t_ref).abs())
            .max(((s.pressure_pa - p_ref) / p_ref).abs())
            .max(((s.density_kg_m3 - rho_ref) / rho_ref).abs());
    }

    let mut upper_ok = true;
    for &h in &[100.0, 200.0, 400.0, 800.0, 1500.0] {
        let low = earth_atmosphere(h, SolarActivity::Low);
        let nom = earth_atmosphere(h, SolarActivity::Nominal);
        let high = earth_atmosphere(h, SolarActivity::High);
        if !(low.density_kg_m3.is_finite()
            && nom.density_kg_m3 > 0.0
            && high.density_kg_m3.is_finite())
        {
            upper_ok = false;
        }
        if h >= 140.0
            && !(low.density_kg_m3 < nom.density_kg_m3 && nom.density_kg_m3 < high.density_kg_m3)
        {
            upper_ok = false;
        }
    }
    let a1500 = earth_atmosphere(1500.0, SolarActivity::Nominal);
    upper_ok &= a1500.molar_mass_kg_kmol < 5.0;
    let regimes_ok = earth_atmosphere(0.0, SolarActivity::Nominal).flow_regime(0.25)
        == FlowRegime::Continuum
        && earth_atmosphere(85.0, SolarActivity::Nominal).flow_regime(0.25) == FlowRegime::SlipFlow
        && earth_atmosphere(115.0, SolarActivity::Nominal).flow_regime(0.25)
            == FlowRegime::Transitional
        && earth_atmosphere(400.0, SolarActivity::Nominal).flow_regime(0.25)
            == FlowRegime::FreeMolecular;

    let err_pct = max_rel_err * 100.0;
    let passed = err_pct <= 0.5 && upper_ok && regimes_ok;

    BenchSummary {
        name: "5. Atmosphere 0–1500 km + Kn".to_string(),
        grid: "analytical".to_string(),
        reynolds: "Kn: 1e-7..1e6".to_string(),
        measured: format!(
            "max_err={err_pct:.3}%, M1500={:.2}",
            a1500.molar_mass_kg_kmol
        ),
        literature: "GOST 4401-81 / US76".to_string(),
        pass_band: "err<=0.5%, solar order, 4 Kn".to_string(),
        error_pct: format!("{err_pct:.3}%"),
        mlups: 0.0,
        vram_mib: 0.0,
        passed,
    }
}

fn run_porous_darcy_forchheimer_benchmark(gpu: &GpuContext) -> Result<BenchSummary> {
    let (nx, ny, nz) = (64_u32, 12_u32, 12_u32);
    let sdf = vec![4.0_f32; (nx * ny * nz) as usize];
    let slab_len_cells = 20.0_f64;
    let dx_m = 0.001_f64;
    let length_m = slab_len_cells * dx_m;
    let fluid = FluidSpec::default();
    let mean_comp_slice = |macro_f: &[[f32; 4]], xs: std::ops::Range<u32>, comp: usize| -> f64 {
        let mut sum = 0.0_f64;
        let mut cnt = 0usize;
        for z in 0..nz {
            for y in 0..ny {
                for x in xs.clone() {
                    let idx = (x + nx * (y + ny * z)) as usize;
                    sum += f64::from(macro_f[idx][comp]);
                    cnt += 1;
                }
            }
        }
        sum / (cnt.max(1) as f64)
    };

    let mut pz_lin = PorousZone::from_preset(PorousPreset::Custom);
    pz_lin.center_lb_override = Some([31.5, 5.5, 5.5]);
    pz_lin.half_extents_lb_override = Some([9.99, 6.0, 6.0]);
    pz_lin.viscous_d = [1.5e7; 3];
    pz_lin.inertial_f = [0.0; 3];
    let cfg_lin = Lbm3dConfig {
        nx,
        ny,
        nz,
        u_phys: 1.0,
        u_lb: 0.02,
        l_phys: length_m as f32,
        char_length_lb: slab_len_cells as f32,
        z_periodic: true,
        y_periodic: true,
        turbulence: TurbulenceModel::None,
        disable_sponges: true,
        precision: StoragePrecision::F32,
        fluid: fluid.clone(),
        porous_zones: vec![pz_lin],
        ..Default::default()
    };
    let cfg_lin_f16 = Lbm3dConfig {
        precision: StoragePrecision::F16,
        ..cfg_lin.clone()
    };
    let mut solver_lin = Lbm3dSolver::new(gpu.clone(), cfg_lin, &sdf)?;
    let t0 = Instant::now();
    solver_lin.step_batch(2000, true)?;
    let c_u_lin = f64::from(solver_lin.config().u_phys) / f64::from(solver_lin.config().u_lb);
    let c_p_lin = fluid.density_kg_m3 * c_u_lin * c_u_lin;
    let (mut dp_sum_lin, mut u_sum_lin) = (0.0_f64, 0.0_f64);
    for _ in 0..8 {
        solver_lin.step_batch(56, true)?;
        let mf = solver_lin.read_macro_field()?;
        dp_sum_lin +=
            ((mean_comp_slice(&mf, 8..14, 3) - mean_comp_slice(&mf, 50..56, 3)) / 3.0) * c_p_lin;
        u_sum_lin += mean_comp_slice(&mf, 22..42, 0) * c_u_lin;
    }
    let elapsed = t0.elapsed().as_secs_f64();
    let vram_mib = solver_lin.vram_bytes() as f64 / (1024.0 * 1024.0);
    let mlups = f64::from(nx * ny * nz) * 2448.0 / (elapsed.max(1e-6) * 1e6);
    let dp_gpu_lin = dp_sum_lin / 8.0;
    let u_slab_lin = u_sum_lin / 8.0;
    let dp_ana_lin = analytical_darcy_forchheimer_dp(
        fluid.dynamic_viscosity_pa_s,
        fluid.density_kg_m3,
        1.5e7,
        0.0,
        u_slab_lin,
        length_m,
    );
    let err_lin = ((dp_gpu_lin - dp_ana_lin) / dp_ana_lin.abs().max(1e-9)).abs() * 100.0;

    let mut solver_f16 = Lbm3dSolver::new(gpu.clone(), cfg_lin_f16, &sdf)?;
    solver_f16.step_batch(2000, true)?;
    let (mut dp_sum_f16, mut u_sum_f16) = (0.0_f64, 0.0_f64);
    for _ in 0..8 {
        solver_f16.step_batch(56, true)?;
        let mf = solver_f16.read_macro_field()?;
        dp_sum_f16 +=
            ((mean_comp_slice(&mf, 8..14, 3) - mean_comp_slice(&mf, 50..56, 3)) / 3.0) * c_p_lin;
        u_sum_f16 += mean_comp_slice(&mf, 22..42, 0) * c_u_lin;
    }
    let stats_f16 = solver_f16.read_stats(&sdf)?;
    let dp_gpu_f16 = dp_sum_f16 / 8.0;
    let dp_ana_f16 = analytical_darcy_forchheimer_dp(
        fluid.dynamic_viscosity_pa_s,
        fluid.density_kg_m3,
        1.5e7,
        0.0,
        u_sum_f16 / 8.0,
        length_m,
    );
    let err_lin_f16 = ((dp_gpu_f16 - dp_ana_f16) / dp_ana_f16.abs().max(1e-9)).abs() * 100.0;

    let mut pz_quad = PorousZone::from_preset(PorousPreset::Custom);
    pz_quad.center_lb_override = Some([31.5, 5.5, 5.5]);
    pz_quad.half_extents_lb_override = Some([9.99, 6.0, 6.0]);
    pz_quad.viscous_d = [0.0; 3];
    pz_quad.inertial_f = [80.0; 3];
    let cfg_quad = Lbm3dConfig {
        nx,
        ny,
        nz,
        u_phys: 4.0,
        u_lb: 0.04,
        l_phys: length_m as f32,
        char_length_lb: slab_len_cells as f32,
        z_periodic: true,
        y_periodic: true,
        turbulence: TurbulenceModel::None,
        disable_sponges: true,
        precision: StoragePrecision::F32,
        fluid: fluid.clone(),
        porous_zones: vec![pz_quad],
        ..Default::default()
    };
    let mut solver_quad = Lbm3dSolver::new(gpu.clone(), cfg_quad, &sdf)?;
    solver_quad.step_batch(2000, true)?;
    let c_u_q = f64::from(solver_quad.config().u_phys) / f64::from(solver_quad.config().u_lb);
    let c_p_q = fluid.density_kg_m3 * c_u_q * c_u_q;
    let (mut dp_sum_q, mut u_sum_q) = (0.0_f64, 0.0_f64);
    for _ in 0..8 {
        solver_quad.step_batch(56, true)?;
        let mf = solver_quad.read_macro_field()?;
        dp_sum_q +=
            ((mean_comp_slice(&mf, 8..14, 3) - mean_comp_slice(&mf, 50..56, 3)) / 3.0) * c_p_q;
        u_sum_q += mean_comp_slice(&mf, 22..42, 0) * c_u_q;
    }
    let dp_gpu_q = dp_sum_q / 8.0;
    let u_slab_q = u_sum_q / 8.0;
    let dp_ana_q = analytical_darcy_forchheimer_dp(
        fluid.dynamic_viscosity_pa_s,
        fluid.density_kg_m3,
        0.0,
        80.0,
        u_slab_q,
        length_m,
    );
    let err_quad = ((dp_gpu_q - dp_ana_q) / dp_ana_q.abs().max(1e-9)).abs() * 100.0;

    let mut pz_rot = PorousZone::from_preset(PorousPreset::Custom);
    pz_rot.center_lb_override = Some([31.5, 5.5, 5.5]);
    pz_rot.half_extents_lb_override = Some([9.99, 6.0, 6.0]);
    pz_rot.rotation_deg = [0.0, 0.0, 45.0];
    pz_rot.viscous_d = [5.0e4, 5.0e8, 5.0e4];
    pz_rot.inertial_f = [0.0; 3];
    let cfg_rot = Lbm3dConfig {
        nx,
        ny,
        nz,
        u_phys: 2.0,
        u_lb: 0.03,
        l_phys: length_m as f32,
        char_length_lb: slab_len_cells as f32,
        z_periodic: true,
        y_periodic: true,
        turbulence: TurbulenceModel::None,
        disable_sponges: true,
        precision: StoragePrecision::F32,
        fluid,
        porous_zones: vec![pz_rot],
        ..Default::default()
    };
    let mut solver_rot = Lbm3dSolver::new(gpu.clone(), cfg_rot, &sdf)?;
    solver_rot.step_batch(500, true)?;
    let mf_rot = solver_rot.read_macro_field()?;
    let (mut sum_ux, mut sum_uy) = (0.0_f64, 0.0_f64);
    for z in 0..nz {
        for y in 0..ny {
            let idx = (32 + nx * (y + ny * z)) as usize;
            sum_ux += f64::from(mf_rot[idx][0]);
            sum_uy += f64::from(mf_rot[idx][1]);
        }
    }
    let defl = (sum_uy / sum_ux.abs().max(1e-9)).abs();
    let max_err = err_lin.max(err_quad).max(err_lin_f16);
    let passed = stats_f16.bad_cells == 0
        && err_lin < 1.0
        && err_quad < 1.0
        && err_lin_f16 < 1.5
        && (0.85..=1.15).contains(&defl);

    Ok(BenchSummary {
        name: "6. Porous Darcy-Forchheimer + 45°".to_string(),
        grid: format!("{nx}x{ny}x{nz}"),
        reynolds: "Darcy+Quad+45deg+F16".to_string(),
        measured: format!(
            "lin={err_lin:.2}%, quad={err_quad:.2}%, f16={err_lin_f16:.2}%, |uy/ux|={defl:.3}"
        ),
        literature: "ΔP=(μDu+½ρFu²)L, tan45°=1.0".to_string(),
        pass_band: "<1% F32, <1.5% F16, [0.85,1.15]".to_string(),
        error_pct: format!("{max_err:.3}%"),
        mlups,
        vram_mib,
        passed,
    })
}

fn run_real_fluid_multifan_benchmark(gpu: &GpuContext) -> Result<BenchSummary> {
    let fan_spec = find_fan_preset("5015").ok_or_else(|| anyhow::anyhow!("Missing 5015 preset"))?;
    let air_rho = FluidSpec::default().density_kg_m3;
    let water = FluidSpec::from_preset(FluidPreset::Water, 0.0, SolarActivity::Nominal, 20.0);
    let dp_air = fan_spec.pressure_at_flow_pa_density(1.0, 100.0, air_rho);
    let dp_water = fan_spec.pressure_at_flow_pa_density(1.0, 100.0, water.density_kg_m3);
    let scale_ratio = dp_water / dp_air.max(1e-9);
    let expected_ratio = water.density_kg_m3 / air_rho;
    let scale_err_pct = ((scale_ratio - expected_ratio) / expected_ratio).abs() * 100.0;

    let (nx, ny, nz) = (48_u32, 32_u32, 32_u32);
    let mut sdf = vec![0.0_f32; (nx * ny * nz) as usize];
    for z in 0..nz {
        for y in 0..ny {
            for x in 0..nx {
                let wall = y <= 1 || y + 2 >= ny || z <= 1 || z + 2 >= nz;
                sdf[(x + nx * (y + ny * z)) as usize] = if wall { -1.0 } else { 3.0 };
            }
        }
    }
    let mut intake = FanPort::new(fan_spec.clone(), [0.06, 0.5, 0.5], FlowAxis::PosX, 100.0);
    intake.role = FanPortRole::Intake;
    intake.has_suction = false;
    let mut exhaust = FanPort::new(fan_spec, [0.94, 0.5, 0.5], FlowAxis::PosX, 100.0);
    exhaust.role = FanPortRole::Exhaust;
    exhaust.has_suction = true;

    let mut cfg = Lbm3dConfig {
        nx,
        ny,
        nz,
        u_phys: 6.0,
        u_lb: 0.06,
        l_phys: 0.14,
        char_length_lb: 28.0,
        precision: StoragePrecision::F32,
        simulation_mode: SimulationMode::InternalFlow,
        fluid: water,
        ..Default::default()
    };
    cfg.internal_flow.ports = vec![intake, exhaust];
    cfg.internal_flow.face_modes = [
        DomainWallMode::AmbientOutlet,
        DomainWallMode::AmbientOutlet,
        DomainWallMode::NoSlip,
        DomainWallMode::NoSlip,
        DomainWallMode::NoSlip,
        DomainWallMode::NoSlip,
    ];
    cfg.internal_flow.dx_phys_override = Some(0.004);

    let mut solver = Lbm3dSolver::new(gpu.clone(), cfg, &sdf)?;
    let t0 = Instant::now();
    let mut sample = ForceSample::default();
    let mut telem = galecfd_lbm::InternalFlowTelemetry::default();
    for _ in 0..60 {
        let (s, tm) = solver.step_and_update_internal_flow(15)?;
        sample = s;
        telem = tm;
    }
    let elapsed = t0.elapsed().as_secs_f64();
    let mlups = f64::from(nx * ny * nz) * 900.0 / (elapsed.max(1e-6) * 1e6);
    let vram_mib = solver.vram_bytes() as f64 / (1024.0 * 1024.0);
    let passed = scale_err_pct < 0.1
        && sample.bad_cells == 0
        && telem.flow_cfm > 0.5
        && telem.mass_flow_kg_s > 0.1;

    Ok(BenchSummary {
        name: "7. Water & Dual Intake/Exhaust Fans".to_string(),
        grid: format!("{nx}x{ny}x{nz}"),
        reynolds: "ρ=998.2 kg/m³".to_string(),
        measured: format!(
            "Q={:.2} CFM ({:.3} kg/s)",
            telem.flow_cfm, telem.mass_flow_kg_s
        ),
        literature: format!("ΔP_scale={expected_ratio:.1}×"),
        pass_band: "scale<0.1%, bad=0, Q>0".to_string(),
        error_pct: format!("{scale_err_pct:.4}%"),
        mlups,
        vram_mib,
        passed,
    })
}

fn run_flux_plane_conservation_benchmark(gpu: &GpuContext) -> Result<BenchSummary> {
    let (nx, ny, nz) = (64_u32, 24_u32, 24_u32);
    let mut sdf = vec![0.0_f32; (nx * ny * nz) as usize];
    for z in 0..nz {
        for y in 0..ny {
            let is_wall = y == 0 || y + 1 == ny || z == 0 || z + 1 == nz;
            let dy = (y.min(ny - 1 - y)) as f32;
            let dz = (z.min(nz - 1 - z)) as f32;
            let val = if is_wall { -1.0 } else { dy.min(dz) };
            for x in 0..nx {
                sdf[(x + nx * (y + ny * z)) as usize] = val;
            }
        }
    }
    let duct_bc = DuctBoundaryConfig {
        inlet: DuctInletMode::MassFlow {
            mass_flow_kg_s: 0.05,
        },
        outlet: DuctOutletMode::Pressure {
            gauge_pressure_pa: 0.0,
        },
        ..Default::default()
    };
    let cfg = Lbm3dConfig {
        nx,
        ny,
        nz,
        u_phys: 4.0,
        u_lb: 0.05,
        l_phys: 0.11,
        char_length_lb: 22.0,
        re_override: Some(250.0),
        turbulence: TurbulenceModel::None,
        disable_sponges: true,
        precision: StoragePrecision::F32,
        duct_bc,
        ..Default::default()
    };
    let cfg_f16 = Lbm3dConfig {
        precision: StoragePrecision::F16,
        ..cfg.clone()
    };
    let mut solver = Lbm3dSolver::new(gpu.clone(), cfg, &sdf)?;
    let t0 = Instant::now();
    solver.step_batch(3500, true)?;
    let elapsed = t0.elapsed().as_secs_f64();
    let mlups = f64::from(nx * ny * nz) * 3500.0 / (elapsed.max(1e-6) * 1e6);
    let vram_mib = solver.vram_bytes() as f64 / (1024.0 * 1024.0);
    let stats = solver.read_stats(&sdf)?;

    let mut eval = ProbeEvaluator::new(gpu);
    let planes_req = ProbeEvalRequest {
        point: None,
        rake: None,
        flux_planes: vec![
            FluxPlaneSpec {
                name: "Up".into(),
                center_norm: [0.25, 0.5, 0.5],
                ..Default::default()
            },
            FluxPlaneSpec {
                name: "Mid".into(),
                center_norm: [0.50, 0.5, 0.5],
                ..Default::default()
            },
            FluxPlaneSpec {
                name: "Down".into(),
                center_norm: [0.75, 0.5, 0.5],
                ..Default::default()
            },
        ],
    };
    let res = eval.eval_batch_blocking(&solver, &planes_req)?;
    let m0 = res.flux_planes[0].mass_flow_kg_s;
    let m1 = res.flux_planes[1].mass_flow_kg_s;
    let m2 = res.flux_planes[2].mass_flow_kg_s;
    let drift_01 = ((m1 - m0) / m0.abs().max(1e-9)).abs() * 100.0;
    let drift_12 = ((m2 - m1) / m0.abs().max(1e-9)).abs() * 100.0;
    let max_drift = drift_01.max(drift_12);
    let target_err = ((m1 - 0.05) / 0.05).abs() * 100.0;

    let mut solver_f16 = Lbm3dSolver::new(gpu.clone(), cfg_f16, &sdf)?;
    solver_f16.step_batch(3500, true)?;
    let stats_f16 = solver_f16.read_stats(&sdf)?;
    let res_f16 = eval.eval_batch_blocking(&solver_f16, &planes_req)?;
    let m0_f16 = res_f16.flux_planes[0].mass_flow_kg_s;
    let m1_f16 = res_f16.flux_planes[1].mass_flow_kg_s;
    let m2_f16 = res_f16.flux_planes[2].mass_flow_kg_s;
    let drift_01_f16 = ((m1_f16 - m0_f16) / m0_f16.abs().max(1e-9)).abs() * 100.0;
    let drift_12_f16 = ((m2_f16 - m1_f16) / m0_f16.abs().max(1e-9)).abs() * 100.0;
    let max_drift_f16 = drift_01_f16.max(drift_12_f16);
    let target_err_f16 = ((m1_f16 - 0.05) / 0.05).abs() * 100.0;

    let passed = stats.bad_cells == 0
        && max_drift < 0.5
        && target_err < 1.0
        && stats_f16.bad_cells == 0
        && max_drift_f16 < 0.5
        && target_err_f16 < 1.0;

    Ok(BenchSummary {
        name: "8. FluxPlane Mass Conservation".to_string(),
        grid: format!("{nx}x{ny}x{nz}"),
        reynolds: "m_dot=0.05 kg/s (F32+F16)".to_string(),
        measured: format!("m0={m0:.5}, m1={m1:.5}, m2={m2:.5}, f16_drift={max_drift_f16:.3}%"),
        literature: "∇·(ρu)=0 (m_dot=0.05000)".to_string(),
        pass_band: "drift<0.5%, target<1% (F32/F16)".to_string(),
        error_pct: format!("{:.3}%", max_drift.max(max_drift_f16)),
        mlups,
        vram_mib,
        passed,
    })
}

fn run_scalar_3mf_project_benchmark(gpu: &GpuContext) -> Result<BenchSummary> {
    let (nx, ny, nz) = (64_u32, 24_u32, 24_u32);
    let sdf = vec![4.0_f32; (nx * ny * nz) as usize];
    let sc_cfg = PassiveScalarConfig {
        enabled: true,
        schmidt_number: 0.71,
        source_mode: ScalarSourceMode::InletTopHalf,
        ambient_rh_pct: 35.0,
        source_rh_pct: 90.0,
    };
    let cfg = Lbm3dConfig {
        nx,
        ny,
        nz,
        u_phys: 6.0,
        u_lb: 0.08,
        l_phys: 0.2,
        char_length_lb: 20.0,
        z_periodic: true,
        turbulence: TurbulenceModel::None,
        precision: StoragePrecision::F32,
        passive_scalar: sc_cfg,
        ..Default::default()
    };
    let mut solver = Lbm3dSolver::new(gpu.clone(), cfg, &sdf)?;
    let t0 = Instant::now();
    solver.step_batch(450, true)?;
    let elapsed = t0.elapsed().as_secs_f64();
    let mlups = f64::from(nx * ny * nz) * 450.0 / (elapsed.max(1e-6) * 1e6);
    let vram_mib = solver.vram_bytes() as f64 / (1024.0 * 1024.0);
    let c = solver.read_scalar_field()?;
    let (mut c_min, mut c_max) = (f32::INFINITY, f32::NEG_INFINITY);
    for &v in &c {
        c_min = c_min.min(v);
        c_max = c_max.max(v);
    }

    let mut eval = ProbeEvaluator::new(gpu);
    let pr = eval.eval_batch_blocking(
        &solver,
        &ProbeEvalRequest {
            point: None,
            rake: Some(LineRakeSpec {
                name: "ScalarRake".into(),
                start_norm: [0.44, 0.15, 0.5],
                end_norm: [0.44, 0.85, 0.5],
                num_samples: 16,
            }),
            flux_planes: Vec::new(),
        },
    )?;
    let rake_pts = pr.rake.as_ref().map_or(&[][..], |r| &r.points);
    let c_bot = rake_pts.first().map_or(1.0, |p| p.scalar_c);
    let c_top = rake_pts.last().map_or(0.0, |p| p.scalar_c);

    // Verify .3mf assembly & .galecfd roundtrip
    let m1 = generate_cube(1.0);
    let m2 = generate_sphere(0.4, 8, 12);
    let id_t = [
        1.0_f32, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0,
    ];
    let shift_t = [
        1.0_f32, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 2.0, 0.0, 0.0,
    ];
    let bytes_3mf = write_stored_3mf_bytes(&[("BodyA", &m1, id_t), ("BodyB", &m2, shift_t)]);
    let parsed_3mf = load_3mf_bytes(&bytes_3mf, "val.3mf")?;
    let mut tree = SceneTree::default();
    tree.add_3mf_parts(parsed_3mf.clone());
    if let Some(obj) = tree.objects.first_mut() {
        obj.transform = ObjectTransform {
            translate: [1.0, 0.0, 0.0],
            rotate_deg: [0.0, 15.0, 0.0],
            ..Default::default()
        };
    }
    let c = solver.config();
    let proj = ProjectFile::from_snapshot(
        &ProjectRuntimeSnapshot {
            simulation_mode: c.simulation_mode,
            nx: c.nx,
            ny: c.ny,
            nz: c.nz,
            u_phys: c.u_phys,
            u_lb: c.u_lb,
            l_phys: c.l_phys,
            re_override: c.re_override,
            turbulence: c.turbulence,
            ground_mode: c.ground_mode,
            precision: c.precision,
            fluid: &c.fluid,
            ports: &c.internal_flow.ports,
            duct_bc: &c.duct_bc,
            porous_zones: &c.porous_zones,
            passive_scalar: c.passive_scalar,
        },
        GridPreset::Fast,
        4.0,
        &tree,
        None,
        None,
        Vec::new(),
        ClipBox::default(),
        &OrbitCamera::default(),
        std::collections::BTreeMap::new(),
    );
    let json = proj.to_json();
    let parsed_proj = ProjectFile::from_json(&json).map_err(|e| anyhow::anyhow!("{e}"))?;
    let io_ok = parsed_3mf.len() == 2
        && parsed_proj.objects.len() == 2
        && parsed_proj.passive_scalar.enabled;

    let passed = c_min >= 0.0 && c_max <= 1.0 && c_top > 0.75 && c_bot < 0.25 && io_ok;

    Ok(BenchSummary {
        name: "9. Scalar + 3MF + .galecfd".to_string(),
        grid: format!("{nx}x{ny}x{nz}"),
        reynolds: "Sc=0.71".to_string(),
        measured: format!("c=[{c_min:.3},{c_max:.3}], top={c_top:.3}, bot={c_bot:.3}"),
        literature: "c∈[0,1], shear mix, 2 parts".to_string(),
        pass_band: "top>0.75, bot<0.25, I/O ok".to_string(),
        error_pct: if passed {
            "0.00%".into()
        } else {
            "FAIL".into()
        },
        mlups,
        vram_mib,
        passed,
    })
}

pub fn run_validation_suite() -> Result<bool> {
    let gpu = GpuContext::new_headless_blocking()?;
    let mut results = vec![
        run_cylinder_re100(&gpu)?,
        run_sphere_re100(&gpu)?,
        run_sphere_re1000(&gpu)?,
        run_naca0012_sweep(&gpu)?,
        run_atmosphere_validation(),
        run_porous_darcy_forchheimer_benchmark(&gpu)?,
        run_real_fluid_multifan_benchmark(&gpu)?,
        run_flux_plane_conservation_benchmark(&gpu)?,
        run_scalar_3mf_project_benchmark(&gpu)?,
    ];

    // Collect owned PhysicsModule benchmarks from compiled Layer-2 crates
    #[allow(unused_mut)]
    let mut module_results: Vec<galecfd_gpu::ModuleBenchmarkResult> = Vec::new();
    #[cfg(feature = "internal")]
    {
        use galecfd_gpu::PhysicsModule;
        let m = galecfd_internal::InternalFlowModule::default();
        module_results.extend(m.validation_benchmarks(&gpu)?);
    }
    #[cfg(feature = "transport")]
    {
        use galecfd_gpu::PhysicsModule;
        let m = galecfd_transport::TransportModule::default();
        module_results.extend(m.validation_benchmarks(&gpu)?);
    }
    #[cfg(feature = "thermal")]
    {
        use galecfd_gpu::PhysicsModule;
        let m = galecfd_thermal::ThermalModule::default();
        module_results.extend(m.validation_benchmarks(&gpu)?);
    }
    #[cfg(feature = "analytics")]
    {
        use galecfd_gpu::PhysicsModule;
        let m = galecfd_analytics::AnalyticsModule::default();
        module_results.extend(m.validation_benchmarks(&gpu)?);
    }
    #[cfg(feature = "multiphase")]
    {
        use galecfd_gpu::PhysicsModule;
        let m = galecfd_multiphase::MultiphaseModule::default();
        module_results.extend(m.validation_benchmarks(&gpu)?);
    }
    #[cfg(feature = "rotors")]
    {
        use galecfd_gpu::PhysicsModule;
        let m = galecfd_rotors::RotorsModule::default();
        module_results.extend(m.validation_benchmarks(&gpu)?);
    }
    #[cfg(feature = "rarefied")]
    {
        use galecfd_gpu::PhysicsModule;
        let m = galecfd_rarefied::RarefiedModule::default();
        module_results.extend(m.validation_benchmarks(&gpu)?);
    }
    #[cfg(feature = "fsi")]
    {
        use galecfd_gpu::PhysicsModule;
        let m = galecfd_fsi::FsiModule::default();
        module_results.extend(m.validation_benchmarks(&gpu)?);
    }
    #[cfg(feature = "opt")]
    {
        use galecfd_gpu::PhysicsModule;
        let m = galecfd_opt::OptModule::default();
        module_results.extend(m.validation_benchmarks(&gpu)?);
    }
    for mr in module_results {
        results.push(BenchSummary {
            name: format!("[{}] {}", mr.module_id, mr.name),
            grid: "module".to_string(),
            reynolds: "owned".to_string(),
            measured: mr.measured,
            literature: mr.reference,
            pass_band: "module gate".to_string(),
            error_pct: format!("{:.2}%", mr.rel_error_pct),
            mlups: 0.0,
            vram_mib: 0.0,
            passed: mr.passed,
        });
    }

    let all_passed = results.iter().all(|r| r.passed);
    let total_benchmarks = results.len();

    let mut md = String::new();
    writeln!(md, "# GaleCFD Scientific Validation Report\n")?;
    writeln!(
        md,
        "Automated GPU validation results running In-Place AA-Pattern `D3Q19` **HRR-Cumulant (Geier et al. 2015 + Jacob et al. 2018)** + **TVD 2nd-order Quadratic Bouzidi SDF** + **WALE (Nicoud & Ducros 1999) & Spalding Wall-Modeled LES** + **Momentum Exchange Method (MEM)** force reduction.\n"
    )?;
    writeln!(
        md,
        "- **GPU:** `{}` (`{:?}`)",
        gpu.adapter_info.name, gpu.adapter_info.backend
    )?;
    let status_banner = if all_passed {
        format!("ALL {total_benchmarks} BENCHMARKS PASSED")
    } else {
        "ONE OR MORE BENCHMARKS FAILED".to_string()
    };
    writeln!(md, "- **Overall Status:** **{status_banner}**\n")?;
    writeln!(
        md,
        "| Benchmark | Grid | Re | Measured | Literature Ref | Pass Band | Rel Error | Speed (MLUPS/s) | VRAM (MiB) | Status |"
    )?;
    writeln!(
        md,
        "| :--- | :--- | :--- | :--- | :--- | :--- | :--- | ---: | ---: | :---: |"
    )?;
    for r in &results {
        writeln!(
            md,
            "| {} | `{}` | {} | {} | {} | {} | {} | {:.1} | {:.1} | **{}** |",
            r.name,
            r.grid,
            r.reynolds,
            r.measured,
            r.literature,
            r.pass_band,
            r.error_pct,
            r.mlups,
            r.vram_mib,
            if r.passed { "PASS" } else { "FAIL" }
        )?;
    }

    writeln!(md, "\n## Time-Series Artifacts\n")?;
    writeln!(
        md,
        "- [cylinder_re100.csv](validation/cylinder_re100.csv)\n\
         - [sphere_re100.csv](validation/sphere_re100.csv)\n\
         - [sphere_re1000.csv](validation/sphere_re1000.csv)\n\
         - [naca0012_aoa_0.csv](validation/naca0012_aoa_0.csv), [naca0012_aoa_5.csv](validation/naca0012_aoa_5.csv), [naca0012_aoa_10.csv](validation/naca0012_aoa_10.csv)"
    )?;

    std::fs::create_dir_all("docs")?;
    std::fs::write("docs/VALIDATION.md", md)?;
    println!("Wrote docs/VALIDATION.md");

    Ok(all_passed)
}

pub fn run_gpu_benchmark() -> Result<()> {
    let gpu = GpuContext::new_headless_blocking()?;

    // 1. CPU BVH Voxelizer stress benchmark (522k+ triangles on Default 256x128x128)
    let dense_sphere = generate_sphere(0.5, 256, 1024);
    let t_vox = Instant::now();
    let vox_dense = voxelize_mesh(
        &dense_sphere,
        256,
        128,
        128,
        &TransformConfig {
            target_length_lb: Some(32.0),
            ..Default::default()
        },
    );
    let vox_ms = t_vox.elapsed().as_secs_f64() * 1000.0;
    let tri_per_s = (dense_sphere.indices.len() as f64) / (vox_ms * 1e-3);
    println!(
        "CPU_BVH_VOXELIZE tris={} grid=256x128x128 time_ms={vox_ms:.2} throughput_Mtri_s={:.2} char_L={:.2}",
        dense_sphere.indices.len(),
        tri_per_s / 1e6,
        vox_dense.char_length_lb
    );

    // 2. GPU Roofline AA-pattern benchmark (672 GB/s peak DRAM bandwidth on RTX 4070 Ti SUPER)
    const PEAK_BW_GBPS: f64 = 672.0;
    let sphere = generate_sphere(0.5, 24, 48);

    let cases: [(&str, GridPreset, StoragePrecision, TurbulenceModel, u32); 11] = [
        (
            "Fast",
            GridPreset::Fast,
            StoragePrecision::F32,
            TurbulenceModel::None,
            800,
        ),
        (
            "Fast",
            GridPreset::Fast,
            StoragePrecision::F16,
            TurbulenceModel::None,
            800,
        ),
        (
            "Default",
            GridPreset::Default,
            StoragePrecision::F32,
            TurbulenceModel::None,
            400,
        ),
        (
            "Default",
            GridPreset::Default,
            StoragePrecision::F16,
            TurbulenceModel::None,
            400,
        ),
        (
            "High",
            GridPreset::High,
            StoragePrecision::F32,
            TurbulenceModel::None,
            240,
        ),
        (
            "High",
            GridPreset::High,
            StoragePrecision::F16,
            TurbulenceModel::None,
            240,
        ),
        (
            "High-WALE",
            GridPreset::High,
            StoragePrecision::F16,
            TurbulenceModel::Wale,
            240,
        ),
        (
            "Ultra",
            GridPreset::Ultra,
            StoragePrecision::F32,
            TurbulenceModel::None,
            120,
        ),
        (
            "Ultra",
            GridPreset::Ultra,
            StoragePrecision::F16,
            TurbulenceModel::None,
            120,
        ),
        (
            "Max-2GiB",
            GridPreset::Custom(640, 320, 272),
            StoragePrecision::F16,
            TurbulenceModel::None,
            60,
        ),
        (
            "Ultra+",
            GridPreset::Custom(768, 384, 352),
            StoragePrecision::F16,
            TurbulenceModel::None,
            40,
        ),
    ];

    println!(
        "GPU_BENCHMARK adapter=\"{}\" peak_bw={PEAK_BW_GBPS:.1} GB/s",
        gpu.adapter_info.name
    );
    println!(
        "{:<10} | {:<4} | {:>13} | {:>10} | {:>9} | {:>9} | {:>8} | {:>7} | {:>9}",
        "Tier",
        "Prec",
        "Grid",
        "B/cell/st",
        "Roof(M/s)",
        "Meas(M/s)",
        "BW GB/s",
        "%Peak",
        "VRAM MiB"
    );
    println!("{}", "-".repeat(97));

    for (tier, preset, precision, turbulence, steps) in cases {
        let (nx, ny, nz) = preset.dims();
        let n_cells = (nx as usize) * (ny as usize) * (nz as usize);
        let (sdf, char_l, area) = if n_cells >= 40_000_000 {
            let mut sdf_buf = vec![6.0_f32; n_cells];
            let r = (ny as f64) * 0.12;
            let cx = (nx as f64) * 0.30;
            let cy = (ny as f64) * 0.50;
            let cz = (nz as f64) * 0.50;
            let z0 = (cz - r - 5.0).max(0.0) as u32;
            let z1 = ((cz + r + 5.0).ceil() as u32).min(nz);
            let y0 = (cy - r - 5.0).max(0.0) as u32;
            let y1 = ((cy + r + 5.0).ceil() as u32).min(ny);
            let x0 = (cx - r - 5.0).max(0.0) as u32;
            let x1 = ((cx + r + 5.0).ceil() as u32).min(nx);
            for z in z0..z1 {
                let dz = (z as f64) - cz;
                for y in y0..y1 {
                    let dy = (y as f64) - cy;
                    for x in x0..x1 {
                        let dx = (x as f64) - cx;
                        let idx = (x + nx * (y + ny * z)) as usize;
                        sdf_buf[idx] = ((dx * dx + dy * dy + dz * dz).sqrt() - r) as f32;
                    }
                }
            }
            (sdf_buf, 2.0 * r, std::f64::consts::PI * r * r)
        } else {
            let vox = voxelize_mesh(
                &sphere,
                nx,
                ny,
                nz,
                &TransformConfig {
                    target_length_lb: Some((ny as f32) * 0.25),
                    ..Default::default()
                },
            );
            (vox.sdf, vox.char_length_lb, vox.frontal_area_lb)
        };

        let cfg = Lbm3dConfig {
            nx,
            ny,
            nz,
            precision,
            turbulence,
            char_length_lb: char_l as f32,
            frontal_area_lb: area,
            planform_area_lb: area,
            ..Default::default()
        };
        match Lbm3dSolver::new(gpu.clone(), cfg, &sdf) {
            Ok(mut solver) => {
                let bpcs = solver.bytes_per_cell_step();
                let roof_mlups = (PEAK_BW_GBPS * 1000.0) / bpcs;
                solver.step_batch(16, true)?;
                solver.step_batch(steps, true)?;
                let meas_mlups = solver.last_mlups();
                let eff_bw = (meas_mlups * bpcs) / 1000.0;
                let pct_peak = (eff_bw / PEAK_BW_GBPS) * 100.0;
                let vram_mib = solver.vram_bytes() as f64 / (1024.0 * 1024.0);
                let sample = solver.step_and_sample_force(1)?;
                println!(
                    "{:<10} | {:<4} | {:>13} | {:>10.1} | {:>9.1} | {:>9.1} | {:>8.1} | {:>6.1}% | {:>9.1} (bad={}, drift={:.4}%)",
                    tier,
                    if precision == StoragePrecision::F16 { "F16" } else { "F32" },
                    format!("{nx}x{ny}x{nz}"),
                    bpcs,
                    roof_mlups,
                    meas_mlups,
                    eff_bw,
                    pct_peak,
                    vram_mib,
                    sample.bad_cells,
                    sample.mass_drift_pct,
                );
            }
            Err(e) => {
                println!(
                    "{:<10} | {:<4} | {:>13} | SKIPPED: {e}",
                    tier,
                    if precision == StoragePrecision::F16 {
                        "F16"
                    } else {
                        "F32"
                    },
                    format!("{nx}x{ny}x{nz}"),
                );
            }
        }
    }
    Ok(())
}
