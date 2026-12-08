//! GaleCFD Layer-2 Thermal Physics Module (`galecfd-thermal`, Stage 2 `v1.2`):
//! - High-temperature fluid thermodynamics (`173 K – 1273 K`, NASA Glenn polynomials + Sutherland + NIST liquids)
//! - Solid material database (`10` presets) & thin contact interface resistance `R_contact`
//! - GPU `D3Q7` TRT thermal LBM (`F32` & `F16`) with curved Dirichlet/Neumann/CHT walls
//! - Arbitrary 3D gravity vector Boussinesq buoyancy (`-g_y`, `+g_y`, `0g`, arbitrary 3D)
//! - Low-Mach Variable-Density (`300 K – 1200 K`: `rho = p_0 / (R T)`, `div(u) = (1/T) DT/Dt`)
//! - GPU 3D Solid Conjugate Heat Transfer (CHT) with automatic sub-stepping & Stefan–Boltzmann radiation
//! - Ray-traced enclosure view factors & gray-diffuse radiosity solver
//! - Engineering metrics (`T_max`, `h(s)`, `Nu`, `R_th`, Flux-Plane thermal power `Q_dot`)

pub mod cht;
pub mod materials;
pub mod metrics;
pub mod module;
pub mod radiation;
pub mod thermal;
pub mod thermo;

pub use cht::{ChtConfig, ChtSolidCell, ChtSolidSolver};
pub use materials::{ContactInterface, SolidMaterial, SolidMaterialPreset};
pub use metrics::{
    compute_cavity_nusselt_avg, compute_thermal_metrics, integrate_x_plane_thermal_power_w,
    ThermalMetrics,
};
pub use module::ThermalModule;
pub use radiation::{
    compute_view_factors, solve_radiosity_fluxes, surface_radiation_flux_w_m2,
    vacuum_radiative_equilibrium_k, RadiationPatch,
};
pub use thermal::{ThermalBcCell, ThermalConfig, ThermalD3Q7Solver, ThermalDensityMode};
pub use thermo::{
    air_cp_enthalpy, evaluate_thermo, sutherland_mu, ThermoState, R_UNIVERSAL, STEFAN_BOLTZMANN,
    T_MAX_K, T_MIN_K,
};

#[cfg(test)]
mod tests {
    use super::*;
    use galecfd_gpu::{FieldKey, GpuContext, PhysicsModule, SimulationWorld};

    #[test]
    fn thermal_module_lazy_vram_alloc_and_100pct_release() {
        let mut module = ThermalModule::default();
        assert_eq!(module.id(), "thermal");
        assert!(!module.is_active());
        assert_eq!(module.live_vram_bytes(), 0);
        assert!(module.vram_estimate_bytes([64, 32, 32]) > 0);
        assert_eq!(module.visual_fields().len(), 2);
        assert_eq!(module.overlays().len(), 1);

        let Ok(gpu) = GpuContext::new_headless_blocking() else {
            return;
        };
        let mut world = SimulationWorld::new(32, 16, 16, 0.002, 1e-4);
        assert_eq!(world.total_vram_bytes(), 0);

        module.init_buffers(&gpu, &mut world).expect("init thermal");
        assert!(module.is_active());
        assert!(module.live_vram_bytes() > 0);
        assert!(world.contains(&FieldKey::Temperature));
        assert!(world.contains(&FieldKey::SurfaceHeatFlux));
        assert!(world.contains(&FieldKey::Force));

        // Disabling releases 100% of VRAM immediately
        module.release_buffers(&mut world);
        assert!(!module.is_active());
        assert_eq!(module.live_vram_bytes(), 0);
        assert_eq!(world.total_vram_bytes(), 0);
        assert!(!world.contains(&FieldKey::Temperature));
        assert!(!world.contains(&FieldKey::Force));
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn gpu_thermal_full_validation_suite_passes() {
        let Ok(gpu) = GpuContext::new_headless_blocking() else {
            return;
        };
        let module = ThermalModule::default();
        let results = module
            .validation_benchmarks(&gpu)
            .expect("thermal validation suite");
        for r in &results {
            println!(
                "[THERMAL BENCH] {:<52} | {:<36} | {:<28} | err={:>6.2}% | {}",
                r.name,
                r.measured,
                r.reference,
                r.rel_error_pct,
                if r.passed { "PASS" } else { "FAIL" }
            );
        }
        for r in &results {
            assert!(
                r.passed,
                "Thermal benchmark `{}` FAILED: measured={}, ref={}, err={:.2}%",
                r.name, r.measured, r.reference, r.rel_error_pct
            );
        }
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn gpu_thermal_edge_cases_cryo_173k_hot_1273k_tilted_3d_gravity_and_coupled_cht() {
        use galecfd_fluids::FluidPreset;
        use galecfd_lbm::{Lbm3dConfig, Lbm3dSolver};
        use galecfd_project::{StoragePrecision, TurbulenceModel};
        let Ok(gpu) = GpuContext::new_headless_blocking() else {
            return;
        };

        // 1. Cryogenic 173 K and ultra-hot 1273 K stability + arbitrary tilted 3D gravity [5.0, 5.0, -5.0]
        for &(label, t_lo, t_hi, g_vec) in &[
            ("cryo-173K-tilted-g", 173.0_f64, 193.0_f64, [5.0, 5.0, -5.0]),
            (
                "hot-1273K-upward-g",
                1233.0_f64,
                1273.0_f64,
                [0.0, 9.81, 0.0],
            ),
            ("zero-g-microgravity", 290.0_f64, 310.0_f64, [0.0, 0.0, 0.0]),
        ] {
            let (nx, ny, nz) = (24_u32, 24_u32, 24_u32);
            let n = (nx * ny * nz) as usize;
            let t_ref = 0.5 * (t_lo + t_hi);
            let mut sdf = vec![1.0_f32; n];
            let mut bc = vec![ThermalBcCell::fluid(); n];
            let mut init_t = vec![t_ref as f32; n];
            for z in 0..nz {
                for y in 0..ny {
                    for x in 0..nx {
                        let i = (x + nx * (y + ny * z)) as usize;
                        if x == 0 || x + 1 == nx || y == 0 || y + 1 == ny || z == 0 || z + 1 == nz {
                            sdf[i] = -1.0;
                            if x == 0 && y > 0 && y + 1 < ny && z > 0 && z + 1 < nz {
                                bc[i] = ThermalBcCell::dirichlet(t_hi as f32);
                                init_t[i] = t_hi as f32;
                            } else if x + 1 == nx && y > 0 && y + 1 < ny && z > 0 && z + 1 < nz {
                                bc[i] = ThermalBcCell::dirichlet(t_lo as f32);
                                init_t[i] = t_lo as f32;
                            }
                        } else {
                            let dx = x.min(nx - 1 - x);
                            let dy = y.min(ny - 1 - y);
                            let dz = z.min(nz - 1 - z);
                            sdf[i] = dx.min(dy).min(dz) as f32;
                        }
                    }
                }
            }
            let mut lbm = Lbm3dSolver::new(
                gpu.clone(),
                Lbm3dConfig {
                    nx,
                    ny,
                    nz,
                    u_phys: 0.5,
                    u_lb: 0.04,
                    l_phys: 0.05,
                    char_length_lb: 22.0,
                    re_override: Some(30.0),
                    turbulence: TurbulenceModel::None,
                    disable_sponges: true,
                    precision: StoragePrecision::F32,
                    ..Default::default()
                },
                &sdf,
            )
            .expect("lbm edge case init");
            lbm.set_initial_fields(&vec![1.0_f32; n], &vec![[0.0_f32; 3]; n])
                .expect("rest init");
            let mut th = ThermalD3Q7Solver::new(
                &mut lbm,
                ThermalConfig {
                    nx,
                    ny,
                    nz,
                    fluid_preset: FluidPreset::AirAtmosphere,
                    t_ref_k: t_ref,
                    t_env_k: t_ref,
                    gravity_m_s2: g_vec,
                    alpha_lb_override: Some(0.05),
                    dx_phys_m: 0.002,
                    dt_phys_s: 1.0e-4,
                    density_mode: ThermalDensityMode::Boussinesq,
                    enable_variable_properties: true,
                    precision: StoragePrecision::F32,
                    ..Default::default()
                },
                &init_t,
                &bc,
            )
            .expect("thermal edge case init");
            th.step_coupled(&mut lbm, 400, true).expect("step edge");
            let tf = th.read_temperature_field().expect("read temp");
            let mf = lbm.read_macro_field().expect("read macro");
            let mut u_max = 0.0_f32;
            for i in 0..n {
                assert!(tf[i].is_finite(), "{label}: non-finite T at {i}");
                assert!(
                    tf[i] >= (t_lo - 1.0) as f32 && tf[i] <= (t_hi + 1.0) as f32,
                    "{label}: T={} out of bounds [{t_lo}, {t_hi}]",
                    tf[i]
                );
                assert!(
                    mf[i].iter().all(|v| v.is_finite()),
                    "{label}: non-finite macro at {i}"
                );
                if sdf[i] >= 0.0 {
                    let s =
                        (mf[i][0] * mf[i][0] + mf[i][1] * mf[i][1] + mf[i][2] * mf[i][2]).sqrt();
                    u_max = u_max.max(s);
                }
            }
            if g_vec.iter().all(|&c| c == 0.0) {
                assert!(
                    u_max < 1.0e-5,
                    "0g case must remain quiescent, got u_max={u_max}"
                );
            } else {
                assert!(
                    u_max > 1.0e-5,
                    "{label} must induce natural convection, got u_max={u_max}"
                );
            }
        }

        // 2. Coupled Fluid (Air D3Q7) + Solid (Copper CHT) interface heat-flux continuity
        {
            let (nx, ny, nz) = (24_u32, 8_u32, 8_u32);
            let n = (nx * ny * nz) as usize;
            let dx_m = 0.002_f64;
            let dt_s = 1.0e-4_f64;
            let cu = SolidMaterial::from_preset(SolidMaterialPreset::CopperC110);
            let k_cu = cu.conductivity(350.0);
            let st_air = evaluate_thermo(FluidPreset::AirAtmosphere, 325.0, 101_325.0);
            let k_air = st_air.k_w_m_k;

            let mut sdf = vec![1.0_f32; n];
            let mut bc = vec![ThermalBcCell::fluid(); n];
            let mut solid_cells = vec![ChtSolidCell::default(); n];
            let mut init_t = vec![325.0_f32; n];

            // x=0: Dirichlet solid 400 K, x=1..8: Copper CHT solid, x=9..22: Air fluid, x=23: Dirichlet solid 300 K
            for z in 0..nz {
                for y in 0..ny {
                    for x in 0..nx {
                        let i = (x + nx * (y + ny * z)) as usize;
                        if x == 0 {
                            sdf[i] = -1.0;
                            solid_cells[i] = ChtSolidCell::dirichlet_solid(1, k_cu as f32, 400.0);
                            init_t[i] = 400.0;
                        } else if x <= 8 {
                            sdf[i] = -(9.0 - x as f32);
                            solid_cells[i] = ChtSolidCell::conducting(1, &cu, 350.0, 0.0);
                            bc[i] = ThermalBcCell::cht_solid(k_cu as f32, 0.0, 1);
                            init_t[i] = 395.0;
                        } else if x == nx - 1 {
                            sdf[i] = -1.0;
                            bc[i] = ThermalBcCell::dirichlet(300.0);
                            solid_cells[i] = ChtSolidCell::dirichlet_solid(2, k_air as f32, 300.0);
                            init_t[i] = 300.0;
                        } else {
                            sdf[i] = (x - 8).min(nx - 1 - x) as f32;
                            init_t[i] = 350.0;
                        }
                    }
                }
            }
            let mut lbm = Lbm3dSolver::new(
                gpu.clone(),
                Lbm3dConfig {
                    nx,
                    ny,
                    nz,
                    u_phys: 0.1,
                    u_lb: 0.02,
                    l_phys: 0.02,
                    char_length_lb: 10.0,
                    re_override: Some(10.0),
                    y_periodic: true,
                    z_periodic: true,
                    turbulence: TurbulenceModel::None,
                    disable_sponges: true,
                    ..Default::default()
                },
                &sdf,
            )
            .expect("coupled cht lbm");
            lbm.set_initial_fields(&vec![1.0_f32; n], &vec![[0.0_f32; 3]; n])
                .expect("rest");
            let mut th = ThermalD3Q7Solver::new(
                &mut lbm,
                ThermalConfig {
                    nx,
                    ny,
                    nz,
                    fluid_preset: FluidPreset::AirAtmosphere,
                    t_ref_k: 325.0,
                    t_env_k: 300.0,
                    gravity_m_s2: [0.0, 0.0, 0.0],
                    alpha_lb_override: Some(0.15),
                    dx_phys_m: dx_m,
                    dt_phys_s: dt_s,
                    y_periodic: true,
                    z_periodic: true,
                    ..Default::default()
                },
                &init_t,
                &bc,
            )
            .expect("coupled cht thermal");
            let cht = ChtSolidSolver::new(
                gpu.clone(),
                ChtConfig {
                    nx,
                    ny,
                    nz,
                    dx_phys_m: dx_m,
                    dt_phys_s: dt_s,
                    k_fluid_w_m_k: k_air,
                    y_periodic: true,
                    z_periodic: true,
                    ..Default::default()
                },
                lbm.sdf_buffer(),
                th.temp_buffer_arc(),
                &th.heat_flux_buffer_arc(),
                &solid_cells,
            )
            .expect("coupled cht solid");
            let mut enc = gpu
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("coupled-cht-test"),
                });
            for _ in 0..800 {
                th.encode_step(&mut enc);
                cht.encode_step(&mut enc);
            }
            gpu.queue.submit(Some(enc.finish()));
            let _ = gpu.device.poll(wgpu::PollType::wait_indefinitely());
            let tf = th.read_temperature_field().expect("read coupled cht temp");
            let t_cu_iface = f64::from(tf[(8 + nx * (4 + ny * 4)) as usize]);
            let t_air_mid = f64::from(tf[(15 + nx * (4 + ny * 4)) as usize]);
            // Because k_Cu / k_Air > 13,000, Copper stays almost isothermal (~399.9 K) while Air drops linearly to 300 K!
            assert!(
                t_cu_iface > 395.0 && t_cu_iface <= 400.1,
                "Copper side of Cu-Air interface must remain nearly isothermal (~400 K), got {t_cu_iface:.2} K"
            );
            assert!(
                t_air_mid > 330.0 && t_air_mid < 375.0,
                "Air mid-layer must conduct smoothly between 400 K and 300 K, got {t_air_mid:.2} K"
            );
        }
    }
}
