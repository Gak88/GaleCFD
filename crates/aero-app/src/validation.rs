//! Automated scientific validation suite (`--validate`) and GPU throughput benchmarks (`--bench`).

use crate::cli::write_telemetry_csv;
use aero_core::{
    AreaMode, ForceSample, GpuContext, GridPreset, Lbm3dConfig, Lbm3dSolver, StoragePrecision,
    TurbulenceModel,
};
use aero_geo::{
    generate_cylinder, generate_naca_4digit, generate_sphere, voxelize_mesh, TransformConfig,
};
use anyhow::Result;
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

pub fn run_validation_suite() -> Result<bool> {
    let gpu = GpuContext::new_headless_blocking()?;
    let results = vec![
        run_cylinder_re100(&gpu)?,
        run_sphere_re100(&gpu)?,
        run_sphere_re1000(&gpu)?,
        run_naca0012_sweep(&gpu)?,
    ];

    let all_passed = results.iter().all(|r| r.passed);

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
    writeln!(
        md,
        "- **Overall Status:** **{}**\n",
        if all_passed {
            "ALL 4 BENCHMARKS PASSED"
        } else {
            "ONE OR MORE BENCHMARKS FAILED"
        }
    )?;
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
