use super::config::f32_to_f16_bits;
use super::*;
use crate::cumulant::cpu_aa_step_sequence;
use crate::fans::find_fan_preset;
use crate::fluid::FluidSpec;
use crate::gpu::GpuContext;
use crate::lattice::D3Q19_W;
use crate::porous::{DuctBoundaryConfig, DuctInletMode, DuctOutletMode, PorousZone};
use crate::scalar::PassiveScalarConfig;

#[test]
fn f16_bit_packing_matches_ieee754() {
    assert_eq!(f32_to_f16_bits(0.0), 0x0000);
    assert_eq!(f32_to_f16_bits(1.0), 0x3c00);
    assert_eq!(f32_to_f16_bits(-2.0), 0xc000);
    assert_eq!(f32_to_f16_bits(0.5), 0x3800);
}

#[cfg(not(target_arch = "wasm32"))]
#[test]
fn gpu_aa_matches_cpu_oracle_step_by_step() {
    let gpu = GpuContext::new_headless_blocking().expect("GPU required");
    let (nx, ny, nz) = (20u32, 20u32, 20u32);
    let n = (nx * ny * nz) as usize;

    // Build pipe/cylinder solid SDF + body force for non-trivial Quadratic Bouzidi + Cumulant parity
    let mut sdf = vec![3.0_f32; n];
    for z in 0..nz {
        for y in 0..ny {
            let dy = f64::from(y) - 9.5;
            let dz = f64::from(z) - 9.5;
            let d = (6.8 - (dy * dy + dz * dz).sqrt()) as f32;
            for x in 0..nx {
                sdf[(x + nx * (y + ny * z)) as usize] = d;
            }
        }
    }

    let cfg = Lbm3dConfig {
        nx,
        ny,
        nz,
        u_lb: 0.04,
        re_override: Some(40.0),
        char_length_lb: 13.6,
        x_periodic: true,
        z_periodic: false,
        y_periodic: false,
        smagorinsky_cs: 0.0,
        turbulence: TurbulenceModel::None,
        collision: CollisionModel::Cumulant,
        use_bouzidi: true,
        use_quadratic_bouzidi: true,
        body_force: [4.0e-5, 0.0, 0.0],
        precision: StoragePrecision::F32,
        ..Default::default()
    };
    let tau = f64::from(cfg.tau_0());

    let mut solver = Lbm3dSolver::new(gpu.clone(), cfg, &sdf).expect("GPU AA solver");
    // Perform 21 steps (ends cleanly after both Even and Odd cycles!)
    let _ = solver.step_and_sample_force(21).expect("step 21");
    let gpu_macro = solver.read_macro_field().expect("read GPU macro");

    let mut f_cpu = vec![0.0_f64; 19 * n];
    for idx in 0..n {
        for q in 0..19 {
            f_cpu[q * n + idx] = D3Q19_W[q];
        }
    }
    let cpu_macro = cpu_aa_step_sequence(
        nx,
        ny,
        nz,
        &sdf,
        &mut f_cpu,
        tau,
        false,
        true,
        false,
        None,
        None,
        [4.0e-5, 0.0, 0.0],
        21,
        true,
    );

    let mut max_diff = 0.0_f64;
    for (i, (&gm, &cm)) in gpu_macro.iter().zip(cpu_macro.iter()).enumerate() {
        if sdf[i] < 0.0 {
            continue;
        }
        for c in 0..4 {
            max_diff = max_diff.max((f64::from(gm[c]) - cm[c]).abs());
        }
    }
    println!("GPU_VS_CPU_AA_MAX_DIFF={max_diff:.3e}");
    assert!(
        max_diff < 1.0e-5,
        "GPU AA diverged from CPU AA oracle: max_diff={max_diff:.3e}"
    );

    // Also test Couette moving top wall + stationary bottom wall (odd/even reflection check)
    let sdf_box = vec![3.0_f32; n];
    let cfg_c = Lbm3dConfig {
        nx,
        ny,
        nz,
        u_lb: 0.05,
        re_override: Some(30.0),
        char_length_lb: ny as f32,
        x_periodic: true,
        z_periodic: true,
        y_periodic: false,
        smagorinsky_cs: 0.0,
        turbulence: TurbulenceModel::None,
        ground_mode: GroundMode::StationaryWall,
        top_wall_velocity: [0.05, 0.0, 0.0],
        precision: StoragePrecision::F32,
        ..Default::default()
    };
    let tau_c = f64::from(cfg_c.tau_0());
    let mut sol_c = Lbm3dSolver::new(gpu, cfg_c, &sdf_box).expect("GPU Couette");
    let _ = sol_c.step_and_sample_force(20).expect("step 20");
    let gpu_mc = sol_c.read_macro_field().expect("read Couette macro");
    let mut f_cpu_c = vec![0.0_f64; 19 * n];
    for idx in 0..n {
        for q in 0..19 {
            f_cpu_c[q * n + idx] = D3Q19_W[q];
        }
    }
    let cpu_mc = cpu_aa_step_sequence(
        nx,
        ny,
        nz,
        &sdf_box,
        &mut f_cpu_c,
        tau_c,
        true,
        true,
        false,
        Some([0.0, 0.0, 0.0]),
        Some([0.05, 0.0, 0.0]),
        [0.0, 0.0, 0.0],
        20,
        true,
    );
    let mut max_diff_c = 0.0_f64;
    for (&gm, &cm) in gpu_mc.iter().zip(cpu_mc.iter()) {
        for c in 0..4 {
            max_diff_c = max_diff_c.max((f64::from(gm[c]) - cm[c]).abs());
        }
    }
    println!("GPU_VS_CPU_COUETTE_MAX_DIFF={max_diff_c:.3e}");
    assert!(
        max_diff_c < 1.0e-5,
        "GPU Couette AA diverged from CPU oracle: max_diff={max_diff_c:.3e}"
    );
}

#[cfg(not(target_arch = "wasm32"))]
#[test]
fn solver_edge_cases_and_extreme_regimes_never_panic() {
    let gpu = GpuContext::new_headless_blocking().expect("GPU required");

    let tiny_cfg = Lbm3dConfig {
        nx: 8,
        ny: 4,
        nz: 4,
        ..Default::default()
    };
    assert!(Lbm3dSolver::new(gpu.clone(), tiny_cfg, &[1.0; 128]).is_err());

    let min_cfg = Lbm3dConfig {
        nx: 16,
        ny: 16,
        nz: 4,
        ..Default::default()
    };
    assert!(Lbm3dSolver::new(gpu.clone(), min_cfg.clone(), &[1.0; 10]).is_err());

    let mut nan_sdf = vec![1.0_f32; 16 * 16 * 4];
    nan_sdf[0] = f32::NAN;
    assert!(Lbm3dSolver::new(gpu.clone(), min_cfg.clone(), &nan_sdf).is_err());

    let huge_cfg = Lbm3dConfig {
        nx: 4096,
        ny: 4096,
        nz: 256,
        ..Default::default()
    };
    assert!(Lbm3dSolver::new(gpu.clone(), huge_cfg, &[]).is_err());

    let mut solver =
        Lbm3dSolver::new(gpu.clone(), min_cfg, &vec![3.0_f32; 16 * 16 * 4]).expect("min grid");
    let s0 = solver.step_and_sample_force(0).expect("0 steps");
    assert_eq!(s0.step, 0);
    let s1 = solver.step_and_sample_force(1).expect("1 step");
    assert_eq!(s1.step, 1);

    for (re, u_lb) in [(1.0_f32, 0.005_f32), (1.0e6_f32, 0.12_f32)] {
        for z_per in [false, true] {
            for prec in [StoragePrecision::F32, StoragePrecision::F16] {
                let cfg = Lbm3dConfig {
                    nx: 32,
                    ny: 24,
                    nz: 8,
                    u_lb,
                    re_override: Some(re),
                    char_length_lb: 8.0,
                    z_periodic: z_per,
                    precision: prec,
                    ..Default::default()
                };
                let mut sdf = vec![3.0_f32; 32 * 24 * 8];
                sdf[10 + 32 * (12 + 24 * 4)] = -0.5;
                let mut sol = Lbm3dSolver::new(gpu.clone(), cfg, &sdf).expect("regime solver");
                let s = sol.step_and_sample_force(40).expect("step regime");
                assert_eq!(
                    s.bad_cells, 0,
                    "Bad cells at Re={re} u_lb={u_lb} z={z_per} {prec:?}"
                );
                sol.set_u_lb(0.08);
                sol.step_batch(10, true).expect("live u_lb ramp");
                assert!(sol.reset_with_sdf(&[1.0; 5], 8.0, 1.0, 1.0).is_err());
                sol.reset_with_sdf(&sdf, 8.0, 4.0, 4.0)
                    .expect("valid reset");
            }
        }
    }
}

#[cfg(not(target_arch = "wasm32"))]
#[test]
fn gpu_analytical_navier_stokes_and_convergence_within_0_1_percent() {
    let gpu = GpuContext::new_headless_blocking().expect("GPU required");

    // 1. 3D Hagen-Poiseuille Pipe & Richardson O(dx^2) spatial convergence
    let run_pipe = |radius: f64, nyz: u32, steps: u32| -> (f64, f64) {
        let nx = 16u32;
        let n = (nx * nyz * nyz) as usize;
        let cy = 0.5 * f64::from(nyz - 1);
        let cz = cy;
        let mut sdf = vec![0.0_f32; n];
        for z in 0..nyz {
            for y in 0..nyz {
                let dy = f64::from(y) - cy;
                let dz = f64::from(z) - cz;
                let d = (radius - (dy * dy + dz * dz).sqrt()) as f32;
                for x in 0..nx {
                    sdf[(x + nx * (y + nyz * z)) as usize] = d;
                }
            }
        }
        let u_max = 0.04_f64;
        let nu = 0.08_f64;
        let re = 2.0 * radius * u_max / nu;
        let fx = (4.0 * nu * u_max / (radius * radius)) as f32;
        let cfg = Lbm3dConfig {
            nx,
            ny: nyz,
            nz: nyz,
            u_lb: u_max as f32,
            re_override: Some(re as f32),
            char_length_lb: (2.0 * radius) as f32,
            x_periodic: true,
            y_periodic: false,
            z_periodic: false,
            smagorinsky_cs: 0.0,
            turbulence: TurbulenceModel::None,
            collision: CollisionModel::Cumulant,
            use_bouzidi: true,
            use_quadratic_bouzidi: true,
            body_force: [fx, 0.0, 0.0],
            precision: StoragePrecision::F32,
            ..Default::default()
        };
        let mut solver = Lbm3dSolver::new(gpu.clone(), cfg, &sdf).expect("pipe solver");
        let sample = solver.step_and_sample_force(steps).expect("pipe steps");
        let field = solver.read_macro_field().expect("pipe macro");

        let mut err_sq = 0.0_f64;
        let mut ref_sq = 0.0_f64;
        let x_mid = (nx / 2) as usize;
        for z in 0..nyz {
            for y in 0..nyz {
                let idx = x_mid + (nx as usize) * (y as usize + (nyz as usize) * (z as usize));
                if sdf[idx] < 0.0 {
                    continue;
                }
                let dy = f64::from(y) - cy;
                let dz = f64::from(z) - cz;
                let r2 = dy * dy + dz * dz;
                let u_ex = u_max * (1.0 - r2 / (radius * radius)).max(0.0);
                let du = f64::from(field[idx][0]) - u_ex;
                err_sq += du * du;
                ref_sq += u_ex * u_ex;
            }
        }
        let l2_pct = (err_sq / ref_sq.max(1e-18)).sqrt() * 100.0;
        (l2_pct, sample.mass_drift_pct)
    };

    let (e8, d8) = run_pipe(8.3, 24, 3_000);
    let (e16, d16) = run_pipe(16.6, 40, 10_000);
    let (e32, d32) = run_pipe(33.2, 74, 32_000);
    let order_mean = 0.5 * (e8 / e32.max(1e-9)).log2();
    let order_16_32 = (e16 / e32.max(1e-9)).log2();
    println!(
            "GPU_POISEUILLE: R=8.3 L2={e8:.4}% (drift={d8:.5}%), R=16.6 L2={e16:.4}% (drift={d16:.5}%), R=33.2 L2={e32:.4}% (drift={d32:.5}%), order_mean={order_mean:.2} order_16_32={order_16_32:.2}"
        );
    assert!(e16 < 0.1, "R=16.6 Poiseuille L2 {e16:.4}% >= 0.1%");
    assert!(e32 < 0.05, "R=33.2 Poiseuille L2 {e32:.4}% >= 0.05%");
    assert!(
        d8 < 0.01 && d16 < 0.01 && d32 < 0.01,
        "Poiseuille mass drift exceeded 0.01%"
    );
    assert!(
        order_mean >= 1.8 && order_16_32 >= 1.8,
        "Expected O(dx^2) convergence, got mean={order_mean:.2}, 16->32={order_16_32:.2}"
    );

    // 2. 3D Couette Shear Channel (H = 32)
    let (cnx, cny, cnz) = (16u32, 32u32, 8u32);
    let cn = (cnx * cny * cnz) as usize;
    let sdf_c = vec![3.0_f32; cn];
    let u_top = 0.05_f64;
    let cfg_c = Lbm3dConfig {
        nx: cnx,
        ny: cny,
        nz: cnz,
        u_lb: u_top as f32,
        re_override: Some(16.0),
        char_length_lb: cny as f32,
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
    let mut sol_c = Lbm3dSolver::new(gpu.clone(), cfg_c, &sdf_c).expect("Couette solver");
    let s_c = sol_c.step_and_sample_force(12_000).expect("Couette steps");
    let m_c = sol_c.read_macro_field().expect("Couette macro");
    let mut cerr_sq = 0.0_f64;
    let mut cref_sq = 0.0_f64;
    for y in 0..cny {
        let idx = (cnx / 2 + cnx * (y + cny * (cnz / 2))) as usize;
        let u_ex = u_top * (f64::from(y) + 0.5) / f64::from(cny);
        let du = f64::from(m_c[idx][0]) - u_ex;
        cerr_sq += du * du;
        cref_sq += u_ex * u_ex;
    }
    let couette_l2 = (cerr_sq / cref_sq.max(1e-18)).sqrt() * 100.0;
    println!(
        "GPU_COUETTE: H=32 L2={couette_l2:.5}% drift={:.5}%",
        s_c.mass_drift_pct
    );
    assert!(couette_l2 < 0.1, "Couette L2 {couette_l2:.5}% >= 0.1%");
    assert!(s_c.mass_drift_pct < 0.01);

    // 3. 3D Decaying Taylor-Green Vortex (64^3, Re = 100)
    let n_tg = 64u32;
    let tot_tg = (n_tg * n_tg * n_tg) as usize;
    let sdf_tg = vec![5.0_f32; tot_tg];
    let u0 = 0.03_f64;
    let k = 2.0 * std::f64::consts::PI / f64::from(n_tg);
    let re_tg = 100.0_f64;
    let cfg_tg = Lbm3dConfig {
        nx: n_tg,
        ny: n_tg,
        nz: n_tg,
        u_lb: u0 as f32,
        re_override: Some(re_tg as f32),
        char_length_lb: (f64::from(n_tg) / (2.0 * std::f64::consts::PI)) as f32,
        x_periodic: true,
        y_periodic: true,
        z_periodic: true,
        smagorinsky_cs: 0.0,
        turbulence: TurbulenceModel::None,
        collision: CollisionModel::Cumulant,
        precision: StoragePrecision::F32,
        ..Default::default()
    };
    let nu_tg = (f64::from(cfg_tg.tau_0()) - 0.5) / 3.0;
    let mut rho_init = Vec::with_capacity(tot_tg);
    let mut vel_init = Vec::with_capacity(tot_tg);
    for z in 0..n_tg {
        for y in 0..n_tg {
            let fy = k * (f64::from(y) + 0.5);
            for x in 0..n_tg {
                let fx = k * (f64::from(x) + 0.5);
                let _ = z;
                let ux = u0 * fx.sin() * fy.cos();
                let uy = -u0 * fx.cos() * fy.sin();
                let p_prime = 0.25 * u0 * u0 * ((2.0 * fx).cos() + (2.0 * fy).cos());
                rho_init.push((1.0 + 3.0 * p_prime) as f32);
                vel_init.push([ux as f32, uy as f32, 0.0]);
            }
        }
    }
    let mut sol_tg = Lbm3dSolver::new(gpu, cfg_tg, &sdf_tg).expect("TGV solver");
    sol_tg
        .set_initial_fields(&rho_init, &vel_init)
        .expect("TGV init");
    // Settle initial equilibrium projection (100 steps), then measure decay across 800 steps
    let _ = sol_tg.step_and_sample_force(100).expect("TGV settle");
    let f1 = sol_tg.read_macro_field().expect("TGV macro t1");
    let ke = |fld: &[[f32; 4]]| -> f64 {
        fld.iter()
            .map(|m| {
                let u2 =
                    f64::from(m[0]).powi(2) + f64::from(m[1]).powi(2) + f64::from(m[2]).powi(2);
                0.5 * f64::from(m[3]) * u2
            })
            .sum()
    };
    let e1 = ke(&f1);
    let s_tg = sol_tg.step_and_sample_force(800).expect("TGV evolve");
    let f2 = sol_tg.read_macro_field().expect("TGV macro t2");
    let e2 = ke(&f2);
    let decay_meas = e2 / e1;
    let decay_exact = (-4.0 * nu_tg * k * k * 800.0).exp();
    let decay_err_pct = ((decay_meas - decay_exact) / decay_exact).abs() * 100.0;
    println!(
            "GPU_TGV_DECAY: meas={decay_meas:.6} exact={decay_exact:.6} err={decay_err_pct:.5}% drift={:.5}%",
            s_tg.mass_drift_pct
        );
    assert!(
        decay_err_pct < 0.1,
        "TGV KE decay error {decay_err_pct:.5}% >= 0.1%"
    );
    assert!(s_tg.mass_drift_pct < 0.01);
}

#[cfg(not(target_arch = "wasm32"))]
#[test]
fn slip_wmles_laminar_sublayer_zero_perturbation() {
    let gpu = GpuContext::new_headless_blocking().expect("GPU required");
    let (nx, nyz) = (16u32, 40u32);
    let radius = 16.6_f64;
    let cy = 0.5 * f64::from(nyz - 1);
    let cz = cy;
    let n = (nx * nyz * nyz) as usize;
    let mut sdf = vec![0.0_f32; n];
    for z in 0..nyz {
        for y in 0..nyz {
            let dy = f64::from(y) - cy;
            let dz = f64::from(z) - cz;
            let d = (radius - (dy * dy + dz * dz).sqrt()) as f32;
            for x in 0..nx {
                sdf[(x + nx * (y + nyz * z)) as usize] = d;
            }
        }
    }

    let u_max = 0.04_f64;
    let nu = 0.08_f64;
    let re = 2.0 * radius * u_max / nu; // Re = 16.6 (deep laminar sublayer y_plus_ex << 11.63)
    let fx = (4.0 * nu * u_max / (radius * radius)) as f32;
    let cfg = Lbm3dConfig {
        nx,
        ny: nyz,
        nz: nyz,
        u_lb: u_max as f32,
        re_override: Some(re as f32),
        char_length_lb: (2.0 * radius) as f32,
        x_periodic: true,
        y_periodic: false,
        z_periodic: false,
        smagorinsky_cs: 0.16,
        turbulence: TurbulenceModel::WaleWallModeled,
        collision: CollisionModel::Cumulant,
        use_bouzidi: true,
        use_quadratic_bouzidi: true,
        body_force: [fx, 0.0, 0.0],
        precision: StoragePrecision::F32,
        ..Default::default()
    };
    let mut solver = Lbm3dSolver::new(gpu, cfg, &sdf).expect("pipe WMLES solver");
    let sample = solver
        .step_and_sample_force(10_000)
        .expect("pipe WMLES steps");
    let field = solver.read_macro_field().expect("pipe WMLES macro");
    let mut err_sq = 0.0_f64;
    let mut ref_sq = 0.0_f64;
    let x_mid = (nx / 2) as usize;
    for z in 0..nyz {
        for y in 0..nyz {
            let idx = x_mid + (nx as usize) * (y as usize + (nyz as usize) * (z as usize));
            if sdf[idx] < 0.0 {
                continue;
            }
            let dy = f64::from(y) - cy;
            let dz = f64::from(z) - cz;
            let r2 = dy * dy + dz * dz;
            let u_ex = u_max * (1.0 - r2 / (radius * radius)).max(0.0);
            let du = f64::from(field[idx][0]) - u_ex;
            err_sq += du * du;
            ref_sq += u_ex * u_ex;
        }
    }
    let l2_pct = (err_sq / ref_sq.max(1e-18)).sqrt() * 100.0;
    println!(
        "SLIP_WMLES_LAMINAR_POISEUILLE R=16.6 L2={l2_pct:.4}% drift={:.5}% bad={}",
        sample.mass_drift_pct, sample.bad_cells
    );
    assert_eq!(sample.bad_cells, 0);
    assert!(
        l2_pct < 0.15,
        "Slip WMLES perturbed laminar Poiseuille: L2={l2_pct:.4}% >= 0.15%"
    );
}

#[cfg(not(target_arch = "wasm32"))]
#[test]
fn internal_flow_fan_pq_throttling() {
    let gpu = GpuContext::new_headless_blocking().expect("GPU required");
    let fan = crate::fans::find_fan_preset("4028").expect("4028 fan preset");
    let (nx, ny, nz) = (128_u32, 48_u32, 48_u32);
    let r_pipe = 15.0_f32;
    let cy = 0.5 * (ny - 1) as f32;
    let cz = 0.5 * (nz - 1) as f32;
    let dx_m = 0.040_f64 / f64::from(2.0 * r_pipe);

    let build_pipe_sdf = |orifice_radius: Option<f32>| -> Vec<f32> {
        let mut sdf = vec![0.0_f32; (nx * ny * nz) as usize];
        for z in 0..nz {
            for y in 0..ny {
                let dy = y as f32 - cy;
                let dz = z as f32 - cz;
                let r = (dy * dy + dz * dz).sqrt();
                let d_pipe = r_pipe - r;
                for x in 0..nx {
                    let mut d = d_pipe;
                    if let Some(r_orif) = orifice_radius {
                        let dx_plate = (58.0 - x as f32).max(x as f32 - 68.0);
                        let dr_plate = r_orif - r;
                        let d_outside = if dx_plate > 0.0 && -dr_plate > 0.0 {
                            (dx_plate * dx_plate + dr_plate * dr_plate).sqrt()
                        } else if dx_plate > 0.0 {
                            dx_plate
                        } else if dr_plate < 0.0 {
                            dx_plate.max(dr_plate)
                        } else {
                            // Open orifice bore inside x in [58..68]: distance to bore rim & ends
                            dr_plate.max(dx_plate)
                        };
                        // Smooth solid disk annulus for x in [58..68], r > r_orif
                        let d_orif_region = if dx_plate <= 0.0 && dr_plate <= 0.0 {
                            dx_plate.max(dr_plate)
                        } else {
                            d_outside
                        };
                        d = d.min(d_orif_region);
                    }
                    sdf[(x + nx * (y + ny * z)) as usize] = d;
                }
            }
        }
        sdf
    };

    let make_cfg = || {
        let mut port = FanPort::new(fan.clone(), [0.0, 0.5, 0.5], FlowAxis::PosX, 100.0);
        port.has_suction = false;
        Lbm3dConfig {
            nx,
            ny,
            nz,
            u_phys: fan.open_air_velocity_ms(100.0) as f32,
            l_phys: 0.040,
            u_lb: fan.recommended_u_lb(100.0),
            char_length_lb: 2.0 * r_pipe,
            smagorinsky_cs: 0.16,
            turbulence: TurbulenceModel::Wale,
            collision: CollisionModel::Cumulant,
            simulation_mode: SimulationMode::InternalFlow,
            internal_flow: InternalFlowConfig {
                face_modes: [
                    DomainWallMode::NoSlip,
                    DomainWallMode::AmbientOutlet,
                    DomainWallMode::NoSlip,
                    DomainWallMode::NoSlip,
                    DomainWallMode::NoSlip,
                    DomainWallMode::NoSlip,
                ],
                ports: vec![port],
                dx_phys_override: Some(dx_m),
                pq_relaxation: 0.35,
            },
            ..Default::default()
        }
    };

    // Case A: Open unobstructed straight pipe (zero-lag characteristic P-Q convergence)
    let sdf_open = build_pipe_sdf(None);
    let mut solver_open =
        Lbm3dSolver::new(gpu.clone(), make_cfg(), &sdf_open).expect("open pipe solver");
    let mut sample_open = ForceSample::default();
    let mut telem_open = InternalFlowTelemetry::default();
    for k in 0..360 {
        let (s, t) = solver_open
            .step_and_update_internal_flow(15)
            .expect("open pipe step");
        sample_open = s;
        telem_open = t;
        if k % 60 == 59 {
            println!(
                "OPEN k={k:3} step={:4} Q={:.2} dP={:.1} u_lb={:.5} fan_rho={:.6} drift={:.4}%",
                t.step,
                t.flow_cfm,
                t.delta_p_pa,
                t.operating_u_lb,
                t.fan_rho_mean,
                s.mass_drift_pct
            );
        }
        assert_eq!(sample_open.bad_cells, 0, "NaN in open pipe");
    }

    // Case B: Pipe throttled by rigid 3D orifice plate (R_orifice = 7.0)
    let sdf_orif = build_pipe_sdf(Some(7.0));
    let mut solver_orif =
        Lbm3dSolver::new(gpu, make_cfg(), &sdf_orif).expect("throttled pipe solver");
    let mut sample_orif = ForceSample::default();
    let mut telem_orif = InternalFlowTelemetry::default();
    for k in 0..360 {
        let (s, t) = solver_orif
            .step_and_update_internal_flow(15)
            .expect("throttled pipe step");
        sample_orif = s;
        telem_orif = t;
        if k % 60 == 59 {
            println!(
                "ORIF k={k:3} step={:4} Q={:.2} dP={:.1} u_lb={:.5} fan_rho={:.6} drift={:.4}%",
                t.step,
                t.flow_cfm,
                t.delta_p_pa,
                t.operating_u_lb,
                t.fan_rho_mean,
                s.mass_drift_pct
            );
        }
        assert_eq!(sample_orif.bad_cells, 0, "NaN in throttled pipe");
    }

    let p_max = fan.p_max_pa_at_pwm(100.0);
    let pq_open_err =
        (telem_open.delta_p_pa - fan.pressure_at_flow_pa(telem_open.flow_cfm, 100.0)).abs() / p_max;
    let pq_orif_err =
        (telem_orif.delta_p_pa - fan.pressure_at_flow_pa(telem_orif.flow_cfm, 100.0)).abs() / p_max;

    println!(
            "INTERNAL_PQ_OPEN: Q={:.2} CFM ({:.1}% Qmax) dP={:.1} Pa v_exit={:.2} m/s drift={:.4}% pq_err={:.2}%",
            telem_open.flow_cfm,
            telem_open.flow_pct_qmax,
            telem_open.delta_p_pa,
            telem_open.mean_exit_vel_ms,
            sample_open.mass_drift_pct,
            pq_open_err * 100.0
        );
    println!(
            "INTERNAL_PQ_THROTTLED: Q={:.2} CFM ({:.1}% Qmax) dP={:.1} Pa v_peak={:.2} m/s drift={:.4}% pq_err={:.2}%",
            telem_orif.flow_cfm,
            telem_orif.flow_pct_qmax,
            telem_orif.delta_p_pa,
            telem_orif.peak_exit_vel_ms,
            sample_orif.mass_drift_pct,
            pq_orif_err * 100.0
        );

    assert_eq!(sample_open.bad_cells, 0);
    assert_eq!(sample_orif.bad_cells, 0);
    assert!(
        sample_open.mass_drift_pct < 0.2,
        "Open pipe mass drift {:.4}% >= 0.2%",
        sample_open.mass_drift_pct
    );
    assert!(
        sample_orif.mass_drift_pct < 0.2,
        "Throttled pipe mass drift {:.4}% >= 0.2%",
        sample_orif.mass_drift_pct
    );
    assert!(
        telem_open.flow_pct_qmax > 75.0,
        "Open pipe flow too low: {:.1}%",
        telem_open.flow_pct_qmax
    );
    assert!(
        telem_open.delta_p_pa < 0.35 * p_max,
        "Open pipe dP too high: {:.1} Pa",
        telem_open.delta_p_pa
    );
    assert!(
        telem_orif.flow_cfm < 0.72 * telem_open.flow_cfm,
        "Orifice failed to throttle flow: Q_orif={:.2} vs Q_open={:.2}",
        telem_orif.flow_cfm,
        telem_open.flow_cfm
    );
    assert!(
        telem_orif.delta_p_pa > 2.0 * telem_open.delta_p_pa.max(1.0)
            && telem_orif.delta_p_pa > 0.30 * p_max,
        "Orifice failed to build backpressure: dP_orif={:.1} vs dP_open={:.1}",
        telem_orif.delta_p_pa,
        telem_open.delta_p_pa
    );
    assert!(
        pq_open_err < 0.08 && pq_orif_err < 0.08,
        "P-Q operating point off fan curve: open_err={:.2}% orif_err={:.2}%",
        pq_open_err * 100.0,
        pq_orif_err * 100.0
    );
}

#[cfg(not(target_arch = "wasm32"))]
#[test]
fn gpu_darcy_forchheimer_linear_quadratic_and_anisotropic() {
    use crate::porous::{analytical_darcy_forchheimer_dp, PorousPreset};

    let gpu = GpuContext::new_headless_blocking().expect("GPU context");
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

    // 1. Linear Darcy test (F = 0)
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
    let mut solver_lin = Lbm3dSolver::new(gpu.clone(), cfg_lin, &sdf).expect("linear porous");
    solver_lin
        .step_batch(2000, true)
        .expect("warmup linear porous");
    let c_u_lin = f64::from(solver_lin.config().u_phys) / f64::from(solver_lin.config().u_lb);
    let c_p_lin = fluid.density_kg_m3 * c_u_lin * c_u_lin;
    let mut dp_sum_lin = 0.0_f64;
    let mut u_sum_lin = 0.0_f64;
    for _ in 0..8 {
        solver_lin.step_batch(56, true).expect("avg linear porous");
        let mf = solver_lin.read_macro_field().expect("readback lin");
        let rho_up = mean_comp_slice(&mf, 8..14, 3);
        let rho_dn = mean_comp_slice(&mf, 50..56, 3);
        dp_sum_lin += ((rho_up - rho_dn) / 3.0) * c_p_lin;
        u_sum_lin += mean_comp_slice(&mf, 22..42, 0) * c_u_lin;
    }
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
    let err_lin = ((dp_gpu_lin - dp_ana_lin) / dp_ana_lin.abs().max(1e-9)).abs();
    println!(
            "POROUS_DARCY_LINEAR: dp_gpu={dp_gpu_lin:.4} Pa dp_ana={dp_ana_lin:.4} Pa u_slab={u_slab_lin:.4} m/s err={:.3}%",
            err_lin * 100.0
        );
    assert!(
        err_lin < 0.01,
        "Linear Darcy error {:.3}% >= 1%",
        err_lin * 100.0
    );

    // 2. Quadratic Forchheimer test (D = 0)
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
    let mut solver_quad = Lbm3dSolver::new(gpu.clone(), cfg_quad, &sdf).expect("quad porous");
    solver_quad
        .step_batch(2000, true)
        .expect("warmup quad porous");
    let c_u_q = f64::from(solver_quad.config().u_phys) / f64::from(solver_quad.config().u_lb);
    let c_p_q = fluid.density_kg_m3 * c_u_q * c_u_q;
    let mut dp_sum_quad = 0.0_f64;
    let mut u_sum_quad = 0.0_f64;
    for _ in 0..8 {
        solver_quad.step_batch(56, true).expect("avg quad porous");
        let mf = solver_quad.read_macro_field().expect("readback quad");
        dp_sum_quad +=
            ((mean_comp_slice(&mf, 8..14, 3) - mean_comp_slice(&mf, 50..56, 3)) / 3.0) * c_p_q;
        u_sum_quad += mean_comp_slice(&mf, 22..42, 0) * c_u_q;
    }
    let dp_gpu_quad = dp_sum_quad / 8.0;
    let u_slab_quad = u_sum_quad / 8.0;
    let dp_ana_quad = analytical_darcy_forchheimer_dp(
        fluid.dynamic_viscosity_pa_s,
        fluid.density_kg_m3,
        0.0,
        80.0,
        u_slab_quad,
        length_m,
    );
    let err_quad = ((dp_gpu_quad - dp_ana_quad) / dp_ana_quad.abs().max(1e-9)).abs();
    println!(
            "POROUS_FORCHHEIMER_QUAD: dp_gpu={dp_gpu_quad:.4} Pa dp_ana={dp_ana_quad:.4} Pa u_slab={u_slab_quad:.4} m/s err={:.3}%",
            err_quad * 100.0
        );
    assert!(
        err_quad < 0.01,
        "Quadratic Forchheimer error {:.3}% >= 1%",
        err_quad * 100.0
    );

    // 3. 45-degree rotated anisotropic vane deflection + ultra-stiff stability check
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
    let mut solver_rot = Lbm3dSolver::new(gpu, cfg_rot, &sdf).expect("aniso porous");
    solver_rot.step_batch(500, true).expect("run aniso porous");
    let mf_rot = solver_rot.read_macro_field().expect("readback rot");
    let mut sum_ux = 0.0_f64;
    let mut sum_uy = 0.0_f64;
    for z in 0..nz {
        for y in 0..ny {
            let idx = (32 + nx * (y + ny * z)) as usize;
            sum_ux += f64::from(mf_rot[idx][0]);
            sum_uy += f64::from(mf_rot[idx][1]);
        }
    }
    let ratio = (sum_uy / sum_ux.abs().max(1e-9)).abs();
    println!("POROUS_ANISO_45_DEFLECTION: |uy/ux|={ratio:.3}");
    assert!(
        ratio > 0.20,
        "45-deg anisotropic porous vane failed to deflect flow: ratio={ratio:.3}"
    );

    // Ultra-stiff resistance stability test (D = 1e10)
    let mut pz_stiff = PorousZone::from_preset(PorousPreset::Custom);
    pz_stiff.center_lb_override = Some([31.5, 5.5, 5.5]);
    pz_stiff.half_extents_lb_override = Some([4.0, 4.0, 4.0]);
    pz_stiff.viscous_d = [1.0e10; 3];
    pz_stiff.inertial_f = [1.0e6; 3];
    solver_rot.set_porous_zones(vec![pz_stiff]);
    let s_stiff = solver_rot
        .step_and_sample_force(150)
        .expect("stiff stability");
    assert_eq!(s_stiff.bad_cells, 0, "Stiff porous media triggered NaN");
}

#[cfg(not(target_arch = "wasm32"))]
#[test]
fn gpu_flux_plane_mass_conservation_and_duct_bcs() {
    use crate::probes::{
        FluxPlaneSpec, LineRakeSpec, PointProbeSpec, ProbeEvalRequest, ProbeEvaluator,
    };

    let gpu = GpuContext::new_headless_blocking().expect("GPU context");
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
        inlet_area_m2_override: None,
        inlet_patch_bounds_lb: None,
        outlet_patch_bounds_lb: None,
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
    let mut solver = Lbm3dSolver::new(gpu.clone(), cfg, &sdf).expect("duct solver");
    solver.step_batch(3500, true).expect("run duct");
    let stats = solver.read_stats(&sdf).expect("duct stats");
    assert_eq!(stats.bad_cells, 0, "Duct solver produced bad cells");

    let mut eval = ProbeEvaluator::new(&gpu);
    let res = eval
        .eval_batch_blocking(
            &solver,
            &ProbeEvalRequest {
                point: Some(PointProbeSpec::default()),
                rake: Some(LineRakeSpec::default()),
                flux_planes: vec![
                    FluxPlaneSpec {
                        name: "Up".into(),
                        center_norm: [0.25, 0.5, 0.5],
                        normal: [1.0, 0.0, 0.0],
                        span_u: 1.0,
                        span_v: 1.0,
                    },
                    FluxPlaneSpec {
                        name: "Mid".into(),
                        center_norm: [0.50, 0.5, 0.5],
                        normal: [1.0, 0.0, 0.0],
                        span_u: 1.0,
                        span_v: 1.0,
                    },
                    FluxPlaneSpec {
                        name: "Down".into(),
                        center_norm: [0.75, 0.5, 0.5],
                        normal: [1.0, 0.0, 0.0],
                        span_u: 1.0,
                        span_v: 1.0,
                    },
                ],
            },
        )
        .expect("probe eval");

    let m0 = res.flux_planes[0].mass_flow_kg_s;
    let m1 = res.flux_planes[1].mass_flow_kg_s;
    let m2 = res.flux_planes[2].mass_flow_kg_s;
    let drift_01 = ((m1 - m0) / m0.abs().max(1e-9)).abs() * 100.0;
    let drift_12 = ((m2 - m1) / m0.abs().max(1e-9)).abs() * 100.0;
    let target_err = ((m1 - 0.05) / 0.05).abs() * 100.0;
    println!(
            "FLUX_PLANE_DUCT: m0={m0:.5} m1={m1:.5} m2={m2:.5} drift_01={drift_01:.3}% drift_12={drift_12:.3}% target_err={target_err:.2}%"
        );
    assert!(
        drift_01 < 0.5 && drift_12 < 0.5,
        "Mass conservation drift >= 0.5%"
    );
    assert!(
        target_err < 2.0,
        "Prescribed MassFlowInlet mismatch {target_err:.2}%"
    );
    assert!(res
        .point
        .as_ref()
        .is_some_and(|p| p.in_fluid && p.speed_ms > 1.0));
    assert!(res
        .rake
        .as_ref()
        .is_some_and(|rk| rk.to_csv().lines().count() >= 32));
}

#[cfg(not(target_arch = "wasm32"))]
#[test]
fn gpu_passive_scalar_boundedness_and_transport() {
    use crate::scalar::ScalarSourceMode;
    let gpu = GpuContext::new_headless_blocking().expect("GPU context");
    let (nx, ny, nz) = (64_u32, 24_u32, 24_u32);
    let sdf = vec![4.0_f32; (nx * ny * nz) as usize];
    let sc_cfg = PassiveScalarConfig {
        enabled: true,
        schmidt_number: 0.71,
        source_mode: ScalarSourceMode::InletTopHalf,
        ambient_rh_pct: 30.0,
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
        y_periodic: false,
        turbulence: TurbulenceModel::None,
        precision: StoragePrecision::F32,
        passive_scalar: sc_cfg,
        ..Default::default()
    };
    let mut solver = Lbm3dSolver::new(gpu, cfg, &sdf).expect("scalar solver");
    solver.step_batch(450, true).expect("run scalar");
    let c = solver.read_scalar_field().expect("read scalar");
    assert_eq!(c.len(), (nx * ny * nz) as usize);
    let mut c_min = f32::INFINITY;
    let mut c_max = f32::NEG_INFINITY;
    for &v in &c {
        assert!(v.is_finite(), "Passive scalar NaN");
        c_min = c_min.min(v);
        c_max = c_max.max(v);
    }
    let idx_top = (28 + nx * (18 + ny * 12)) as usize;
    let idx_bot = (28 + nx * (4 + ny * 12)) as usize;
    println!(
        "PASSIVE_SCALAR: min={c_min:.4} max={c_max:.4} top_x28={:.4} bot_x28={:.4}",
        c[idx_top], c[idx_bot]
    );
    assert!(
        c_min >= 0.0 && c_max <= 1.0,
        "Scalar out of bounds [{c_min}, {c_max}]"
    );
    assert!(c[idx_top] > 0.5 && c[idx_top] > c[idx_bot] + 0.3);
}

#[cfg(not(target_arch = "wasm32"))]
#[test]
fn gpu_fluid_density_scaling_and_dual_fans() {
    let gpu = GpuContext::new_headless_blocking().expect("GPU context");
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
    let fan_spec = find_fan_preset("5015").expect("5015");
    let mut intake = FanPort::new(fan_spec.clone(), [0.06, 0.5, 0.5], FlowAxis::PosX, 100.0);
    intake.role = FanPortRole::Intake;
    intake.has_suction = false;
    let mut exhaust = FanPort::new(fan_spec.clone(), [0.94, 0.5, 0.5], FlowAxis::PosX, 100.0);
    exhaust.role = FanPortRole::Exhaust;
    exhaust.has_suction = true;

    let mut water = FluidSpec::from_preset(
        crate::FluidPreset::Water,
        0.0,
        crate::SolarActivity::Nominal,
        20.0,
    );
    water.relative_humidity_pct = 100.0;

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
        fluid: water.clone(),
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

    let mut solver = Lbm3dSolver::new(gpu, cfg, &sdf).expect("water dual fan");
    let mut sample = ForceSample::default();
    let mut telem = InternalFlowTelemetry::default();
    for _ in 0..160 {
        let res = solver.step_and_update_internal_flow(15).expect("step fans");
        sample = res.0;
        telem = res.1;
    }
    println!(
        "WATER_DUAL_FANS: Q={:.2} CFM ({:.3} kg/s) p_max={:.1} Pa bad={}",
        telem.flow_cfm, telem.mass_flow_kg_s, telem.fan_p_max_pa, sample.bad_cells
    );
    assert_eq!(sample.bad_cells, 0);
    let q_single_max = fan_spec.q_max_cfm_at_pwm(100.0);
    let expected_pmax = fan_spec.p_max_pa_at_pwm_density(100.0, water.density_kg_m3);
    assert!((telem.fan_p_max_pa - expected_pmax).abs() < 1.0);
    assert!(telem.flow_cfm > 0.35 * q_single_max && telem.flow_cfm <= 1.3 * q_single_max);
    assert!(telem.mass_flow_kg_s > 0.5);
}

#[cfg(not(target_arch = "wasm32"))]
#[test]
fn gpu_passive_scalar_multifan_intake_only_source() {
    use crate::scalar::ScalarSourceMode;
    let gpu = GpuContext::new_headless_blocking().expect("GPU context");
    let (nx, ny, nz) = (64_u32, 32_u32, 48_u32);
    let mut sdf = vec![0.0_f32; (nx * ny * nz) as usize];
    for z in 0..nz {
        for y in 0..ny {
            for x in 0..nx {
                let wall = y <= 1 || y + 2 >= ny || z <= 1 || z + 2 >= nz;
                sdf[(x + nx * (y + ny * z)) as usize] = if wall { -1.0 } else { 3.0 };
            }
        }
    }
    let fan_spec = find_fan_preset("4010").expect("4010");
    let mut intake_a = FanPort::new(fan_spec.clone(), [0.08, 0.5, 0.22], FlowAxis::PosX, 100.0);
    intake_a.role = FanPortRole::Intake;
    intake_a.size_lb_override = Some([8.0, 8.0]);
    let mut intake_b = FanPort::new(fan_spec.clone(), [0.08, 0.5, 0.78], FlowAxis::PosX, 100.0);
    intake_b.role = FanPortRole::Intake;
    intake_b.size_lb_override = Some([8.0, 8.0]);
    let mut exhaust = FanPort::new(fan_spec, [0.92, 0.5, 0.50], FlowAxis::PosX, 100.0);
    exhaust.role = FanPortRole::Exhaust;
    exhaust.size_lb_override = Some([8.0, 8.0]);

    let mut cfg = Lbm3dConfig {
        nx,
        ny,
        nz,
        u_phys: 6.0,
        u_lb: 0.06,
        l_phys: 0.2,
        char_length_lb: 28.0,
        precision: StoragePrecision::F32,
        simulation_mode: SimulationMode::InternalFlow,
        passive_scalar: PassiveScalarConfig {
            enabled: true,
            schmidt_number: 0.71,
            source_mode: ScalarSourceMode::FanPorts,
            ambient_rh_pct: 30.0,
            source_rh_pct: 90.0,
        },
        ..Default::default()
    };
    cfg.internal_flow.ports = vec![intake_a, intake_b, exhaust];
    cfg.internal_flow.face_modes = [
        DomainWallMode::AmbientOutlet,
        DomainWallMode::AmbientOutlet,
        DomainWallMode::NoSlip,
        DomainWallMode::NoSlip,
        DomainWallMode::NoSlip,
        DomainWallMode::NoSlip,
    ];
    cfg.internal_flow.dx_phys_override = Some(0.003);

    let mut solver = Lbm3dSolver::new(gpu, cfg, &sdf).expect("multifan scalar solver");
    solver
        .step_and_update_internal_flow(12)
        .expect("step multifan");
    let c = solver.read_scalar_field().expect("read scalar");

    let at = |x: u32, y: u32, z: u32| -> f32 { c[(x + nx * (y + ny * z)) as usize] };
    let c_intake_a = at(5, 16, 10);
    let c_intake_b = at(5, 16, 37);
    let c_between_intakes = at(5, 16, 24);
    let c_mid_enclosure = at(32, 16, 24);
    let c_exhaust = at(58, 16, 24);

    assert!(
        c_intake_a >= 0.99,
        "Intake A should inject c=1.0, got {c_intake_a}"
    );
    assert!(
        c_intake_b >= 0.99,
        "Intake B should inject c=1.0, got {c_intake_b}"
    );
    assert!(
        c_between_intakes < 0.05,
        "Gap between separate intakes must not be merged into source, got {c_between_intakes}"
    );
    assert!(
            c_mid_enclosure < 0.05,
            "Enclosure interior between intake and exhaust must not be forced to 1.0, got {c_mid_enclosure}"
        );
    assert!(
        c_exhaust < 0.05,
        "Exhaust fan port must not inject passive scalar, got {c_exhaust}"
    );
}

#[test]
fn auto_turbulence_threshold_uses_wale_at_re_100k() {
    let mut cfg = Lbm3dConfig {
        turbulence: TurbulenceModel::Auto,
        smagorinsky_cs: 0.16,
        ..Default::default()
    };
    cfg.re_override = Some(400.0);
    assert_eq!(cfg.effective_turbulence(), TurbulenceModel::None);
    cfg.re_override = Some(100_000.0);
    assert_eq!(cfg.effective_turbulence(), TurbulenceModel::Wale);
    cfg.re_override = Some(250_000.0);
    assert_eq!(cfg.effective_turbulence(), TurbulenceModel::Wale);
    cfg.re_override = Some(350_000.0);
    assert_eq!(cfg.effective_turbulence(), TurbulenceModel::WaleWallModeled);
}

#[cfg(not(target_arch = "wasm32"))]
#[test]
fn gpu_wmles_naca0012_zero_aoa_positive_drag_and_symmetry() {
    let gpu = GpuContext::new_headless_blocking().expect("GPU context");
    let (nx, ny, nz) = (384_u32, 160_u32, 4_u32);
    let chord = 96.0_f64;
    let x_le = 120.0_f64;
    let cy = 0.5 * f64::from(ny - 1);

    // Closed NACA 0012 polyline (upper TE->LE, lower LE->TE) for exact 2D signed distance
    let n_half = 80_usize;
    let half_thick = |s: f64| -> f64 {
        5.0 * 0.12
            * chord
            * (0.2969 * s.sqrt() - 0.1260 * s - 0.3516 * s * s + 0.2843 * s.powi(3)
                - 0.1036 * s.powi(4))
    };
    let mut poly: Vec<[f64; 2]> = Vec::with_capacity(2 * n_half + 1);
    for k in 0..=n_half {
        let beta = std::f64::consts::PI * (k as f64) / (n_half as f64);
        let s = 0.5 * (1.0 - beta.cos());
        let yt = if k == n_half { 0.0 } else { half_thick(s) };
        poly.push([x_le + chord * s, cy + yt]);
    }
    for k in (1..n_half).rev() {
        let beta = std::f64::consts::PI * (k as f64) / (n_half as f64);
        let s = 0.5 * (1.0 - beta.cos());
        poly.push([x_le + chord * s, cy - half_thick(s)]);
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
            let s = (px - x_le) / chord;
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
        u_lb: 0.06,
        re_override: Some(250_000.0),
        char_length_lb: chord as f32,
        frontal_area_lb: 0.12 * chord * f64::from(nz),
        planform_area_lb: chord * f64::from(nz),
        smagorinsky_cs: 0.14,
        turbulence: TurbulenceModel::WaleWallModeled,
        collision: CollisionModel::Cumulant,
        z_periodic: true,
        area_mode: AreaMode::Planform,
        ..Default::default()
    };
    let mut solver = Lbm3dSolver::new(gpu, cfg, &sdf).expect("wmles naca0012 solver");
    solver.step_batch(2000, false).expect("warmup");
    let mut cd_sum = 0.0;
    let mut cl_sum = 0.0;
    for _ in 0..8 {
        let s = solver.step_and_sample_force(50).expect("sample");
        assert_eq!(s.bad_cells, 0);
        cd_sum += s.cd;
        cl_sum += s.cl;
    }
    let cd = cd_sum / 8.0;
    let cl = cl_sum / 8.0;
    println!("GPU_WMLES_NACA0012_0DEG Cd={cd:.4} Cl={cl:.4}");
    assert!(
        cd > 0.005 && cd < 0.06,
        "Expected positive NACA 0012 WMLES Cd in (0.005, 0.06), got {cd:.4}"
    );
    assert!(
        cl.abs() < 0.02,
        "Expected symmetric NACA 0012 |Cl| < 0.02, got {cl:.4}"
    );
}

#[test]
fn fluid_density_extrema_ignores_solid_cells_and_finds_min_max() {
    let field = [
        [0.0, 0.0, 0.0, 0.40], // solid cell (sdf < 0) — ignored
        [0.0, 0.0, 0.0, 0.96], // min valid fluid cell
        [0.0, 0.0, 0.0, 1.00], // boundary fluid cell (sdf == 0)
        [0.0, 0.0, 0.0, 1.29], // max valid fluid cell
        [0.0, 0.0, 0.0, f32::NAN],
        [0.0, 0.0, 0.0, 0.0],
    ];
    let sdf = [-0.5, 1.0, 0.0, 0.25, 0.5, 0.5];
    let extrema = fluid_density_extrema(&field, &sdf).expect("valid fluid cells");
    assert!((extrema.0 - 0.96).abs() < 1e-6);
    assert!((extrema.1 - 1.29).abs() < 1e-6);
    assert!(fluid_density_extrema(&field[..2], &sdf).is_none());
    assert!(fluid_density_extrema(&[[0.0, 0.0, 0.0, 1.0]], &[-1.0]).is_none());
}

#[cfg(not(target_arch = "wasm32"))]
#[test]
fn gpu_6dof_per_body_mem_sum_and_parallel_axis_and_naca0012_xcp() {
    let gpu = GpuContext::new_headless_blocking().expect("GPU required");

    // Part 1: Two asymmetric cylinders with distinct body_id = 1 and body_id = 2
    // Verify sum(per-body 6-DoF) == total 6-DoF in BOTH F32 and F16, plus parallel-axis exactness.
    for prec in [StoragePrecision::F32, StoragePrecision::F16] {
        if prec == StoragePrecision::F16 && !gpu.has_shader_f16 {
            continue;
        }
        let (nx, ny, nz) = (96u32, 64u32, 8u32);
        let n = (nx * ny * nz) as usize;
        let mut sdf = vec![0.0_f32; n];
        let mut body_ids = vec![0_u16; n];
        let c1 = (30.0_f64, 22.0_f64, 5.5_f64);
        let c2 = (54.0_f64, 42.0_f64, 6.5_f64);
        for z in 0..nz {
            for y in 0..ny {
                for x in 0..nx {
                    let d1 = ((f64::from(x) - c1.0).hypot(f64::from(y) - c1.1) - c1.2) as f32;
                    let d2 = ((f64::from(x) - c2.0).hypot(f64::from(y) - c2.1) - c2.2) as f32;
                    let idx = (x + nx * (y + ny * z)) as usize;
                    if d1 < d2 {
                        sdf[idx] = d1;
                        if d1 < 0.0 {
                            body_ids[idx] = 1;
                        }
                    } else {
                        sdf[idx] = d2;
                        if d2 < 0.0 {
                            body_ids[idx] = 2;
                        }
                    }
                }
            }
        }
        let cfg = Lbm3dConfig {
            nx,
            ny,
            nz,
            u_lb: 0.05,
            re_override: Some(80.0),
            char_length_lb: 12.0,
            frontal_area_lb: 12.0 * f64::from(nz),
            planform_area_lb: 12.0 * f64::from(nz),
            z_periodic: true,
            turbulence: TurbulenceModel::None,
            collision: CollisionModel::Cumulant,
            precision: prec,
            ..Default::default()
        };
        let mut solver = Lbm3dSolver::new(gpu.clone(), cfg, &sdf).expect("two-body solver");
        solver.set_body_ids(&body_ids, &sdf).expect("set_body_ids");
        assert_eq!(solver.active_body_ids(), &[1, 2]);
        solver.step_batch(250, false).expect("steps");

        let total = solver.sample_forces_6dof_now().expect("total 6dof");
        let center = [
            0.5 * f64::from(nx),
            0.5 * f64::from(ny),
            0.5 * f64::from(nz),
        ];
        let pivot_a = [36.0, 28.0, 4.0];
        let pivot_b = [60.0, 15.0, 2.0];
        let bodies_a = solver
            .sample_body_forces_6dof(pivot_a)
            .expect("bodies pivot a");
        let bodies_b = solver
            .sample_body_forces_6dof(pivot_b)
            .expect("bodies pivot b");
        assert_eq!(bodies_a.len(), 2);
        assert!(bodies_a[0].force_lb[0] > 0.0 && bodies_a[1].force_lb[0] > 0.0);

        // Sum of per-body forces & moments must equal total assembly 6-DoF
        let sum_f = [
            bodies_a[0].force_lb[0] + bodies_a[1].force_lb[0],
            bodies_a[0].force_lb[1] + bodies_a[1].force_lb[1],
            bodies_a[0].force_lb[2] + bodies_a[1].force_lb[2],
        ];
        let sum_m = [
            bodies_a[0].moment_lb[0] + bodies_a[1].moment_lb[0],
            bodies_a[0].moment_lb[1] + bodies_a[1].moment_lb[1],
            bodies_a[0].moment_lb[2] + bodies_a[1].moment_lb[2],
        ];
        let tot_m_a = total.moment_lb_about(center, pivot_a);
        let f_scale = total.fx_lb.abs().max(1.0e-4);
        let m_scale = tot_m_a[2].abs().max(f_scale * 10.0);
        for axis in 0..3 {
            let tot_f = [total.fx_lb, total.fy_lb, total.fz_lb][axis];
            assert!(
                (sum_f[axis] - tot_f).abs() / f_scale < 1.0e-4,
                "{prec:?} force axis {axis} mismatch: sum={} vs tot={}",
                sum_f[axis],
                tot_f
            );
            assert!(
                (sum_m[axis] - tot_m_a[axis]).abs() / m_scale < 1.0e-4,
                "{prec:?} moment axis {axis} mismatch: sum={} vs tot={}",
                sum_m[axis],
                tot_m_a[axis]
            );
        }

        // Parallel-axis theorem between pivot_a and pivot_b must hold to machine epsilon
        for k in 0..2 {
            let r = [
                pivot_a[0] - pivot_b[0],
                pivot_a[1] - pivot_b[1],
                pivot_a[2] - pivot_b[2],
            ];
            let f = bodies_a[k].force_lb;
            let expected_mb = [
                bodies_a[k].moment_lb[0] + (r[1] * f[2] - r[2] * f[1]),
                bodies_a[k].moment_lb[1] + (r[2] * f[0] - r[0] * f[2]),
                bodies_a[k].moment_lb[2] + (r[0] * f[1] - r[1] * f[0]),
            ];
            for axis in 0..3 {
                assert!(
                    (bodies_b[k].moment_lb[axis] - expected_mb[axis]).abs() < 1.0e-9,
                    "Parallel-axis mismatch on body {} axis {axis}",
                    bodies_a[k].body_id
                );
            }
        }
        // Body 1 is below center (y=22 < 32), so positive drag Fx creates positive Mz around center (+r_x*Fy - r_y*Fx > 0)
        // Body 2 is above center (y=42 > 32), so positive drag Fx creates negative Mz around center (-r_y*Fx < 0)
        let bodies_c = solver
            .sample_body_forces_6dof(center)
            .expect("bodies center");
        assert!(
            bodies_c[0].moment_lb[2] > 0.0 && bodies_c[1].moment_lb[2] < 0.0,
            "Expected opposite Mz torque signs for bodies below/above center, got {} and {}",
            bodies_c[0].moment_lb[2],
            bodies_c[1].moment_lb[2]
        );
    }

    // Part 2: NACA 0012 at AoA = 5 deg -> verify aerodynamic center of pressure x_cp near 0.25c
    let (nx, ny, nz) = (192u32, 112u32, 8u32);
    let chord = 44.0_f64;
    let x_qc = 58.0_f64; // quarter-chord pivot
    let y_qc = 0.5 * f64::from(ny);
    let aoa_rad = 5.0_f64.to_radians();
    let (sin_a, cos_a) = aoa_rad.sin_cos();
    let half_thick = |s: f64| -> f64 {
        let s = s.clamp(0.0, 1.0);
        0.60 * chord
            * (0.2969 * s.sqrt() - 0.1260 * s - 0.3516 * s * s + 0.2843 * s.powi(3)
                - 0.1036 * s.powi(4))
    };
    let mut poly = Vec::new();
    let ns = 80usize;
    let rot_pt = |xc: f64, yc: f64| -> [f64; 2] {
        // Nose-up AoA: rotate airfoil clockwise (leading edge up, trailing edge down)
        let dx = xc - 0.25 * chord;
        let rx = dx * cos_a + yc * sin_a;
        let ry = -dx * sin_a + yc * cos_a;
        [x_qc + rx, y_qc + ry]
    };
    for i in 0..=ns {
        let s = 0.5 * (1.0 - (std::f64::consts::PI * (i as f64) / (ns as f64)).cos());
        poly.push(rot_pt(chord * s, half_thick(s)));
    }
    for i in (1..ns).rev() {
        let s = 0.5 * (1.0 - (std::f64::consts::PI * (i as f64) / (ns as f64)).cos());
        poly.push(rot_pt(chord * s, -half_thick(s)));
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
            // Inverse rotate back into chord frame to test interior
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
    let cfg = Lbm3dConfig {
        nx,
        ny,
        nz,
        u_lb: 0.06,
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
    let mut solver = Lbm3dSolver::new(gpu, cfg, &sdf).expect("naca0012 aoa5 solver");
    solver.step_batch(2400, false).expect("warmup");
    let mut cl_sum = 0.0;
    let mut xcp_norm_sum = 0.0;
    let x_le = x_qc - 0.25 * chord * cos_a;
    let center = [
        0.5 * f64::from(nx),
        0.5 * f64::from(ny),
        0.5 * f64::from(nz),
    ];
    for _ in 0..6 {
        let s = solver.step_and_sample_force(50).expect("sample");
        assert_eq!(s.bad_cells, 0);
        cl_sum += s.cl;
        let xcp = s
            .center_of_pressure_x_lb(center, y_qc)
            .expect("nonzero lift");
        xcp_norm_sum += (xcp - x_le) / (chord * cos_a);
    }
    let cl_avg = cl_sum / 6.0;
    let xcp_c = xcp_norm_sum / 6.0;
    println!("GPU_6DOF_NACA0012_AOA5 Cl={cl_avg:.4} x_cp/c={xcp_c:.4}");
    assert!(
        cl_avg > 0.30,
        "Expected positive lift Cl > 0.30, got {cl_avg:.4}"
    );
    assert!(
        (xcp_c - 0.25).abs() < 0.09,
        "Expected NACA 0012 x_cp/c near 0.25, got {xcp_c:.4}"
    );
}
