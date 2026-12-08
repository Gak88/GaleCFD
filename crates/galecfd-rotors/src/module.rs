//! `RotorsModule`: Layer-2 `PhysicsModule` (`id = "rotors"`) for BEMT Actuator Disk / ALM,
//! Rotating Wall (Magnus), MRF, GPU unsteady Sliding Mesh, Moving Solid IBM, and the
//! complete 5-benchmark `v1.5` GPU validation suite.

#[cfg(not(target_arch = "wasm32"))]
use crate::ibm_moving::{
    dynamic_stall_loop_area, GpuMovingSolidSolver, MovingSolidConfig, PrescribedMotion,
};
#[cfg(not(target_arch = "wasm32"))]
use crate::rotors::{froude_far_wake_velocity, ActuatorRotorConfig, GpuActuatorRotor, RotorModel};
#[cfg(not(target_arch = "wasm32"))]
use crate::sliding_mesh::{
    GpuMrfSolver, GpuSlidingMeshSolver, MrfConfig, MrfMode, SlidingMeshConfig,
};
#[cfg(not(target_arch = "wasm32"))]
use galecfd_geo::{
    generate_axial_impeller_mesh, voxelize_mesh, AxialImpellerSpec, TransformConfig,
};
use galecfd_gpu::{
    ExecutionPhase, GpuContext, GpuError, ModuleBenchmarkResult, ModuleCapabilities, PhysicsModule,
    SimulationWorld,
};
#[cfg(not(target_arch = "wasm32"))]
use galecfd_lbm::{
    AreaMode, CollisionModel, ForceInjectMode, Lbm3dConfig, Lbm3dSolver, PorousShape, PorousZone,
    StoragePrecision, TurbulenceModel,
};
#[cfg(not(target_arch = "wasm32"))]
use std::f64::consts::PI;

/// Runtime rotors, turbomachinery & moving-solid module (`id = "rotors"`).
#[derive(Default)]
pub struct RotorsModule {
    active: bool,
    live_vram: u64,
}

impl RotorsModule {
    #[must_use]
    pub fn new() -> Self {
        Self {
            active: false,
            live_vram: 0,
        }
    }
}

impl PhysicsModule for RotorsModule {
    fn id(&self) -> &'static str {
        "rotors"
    }

    fn display_name(&self) -> &'static str {
        "Rotors (BEMT/ALM), MRF, Sliding Mesh & Moving Solid"
    }

    fn phases(&self) -> &'static [ExecutionPhase] {
        &[
            ExecutionPhase::PreGeometry,
            ExecutionPhase::PreCollide,
            ExecutionPhase::PostStream,
        ]
    }

    fn capabilities(&self) -> ModuleCapabilities {
        ModuleCapabilities {
            supports_nested: false,
            supports_packed_f16: false,
            supports_webgpu: true,
            supports_2d: false,
        }
    }

    fn vram_estimate_bytes(&self, dims: [u32; 3]) -> u64 {
        let cells = u64::from(dims[0]) * u64::from(dims[1]) * u64::from(dims[2]);
        // Shared FieldKey::Force vec4<f32> (16 B/cell) + local rotor SDF (~1 MiB)
        cells * 16 + 1_048_576
    }

    fn is_active(&self) -> bool {
        self.active
    }

    fn live_vram_bytes(&self) -> u64 {
        self.live_vram
    }

    fn init_buffers(
        &mut self,
        gpu: &GpuContext,
        world: &mut SimulationWorld,
    ) -> Result<(), GpuError> {
        let _ = world.ensure_force_field(gpu)?;
        self.active = true;
        self.live_vram = (world.n_cells() * 16) as u64;
        Ok(())
    }

    fn release_buffers(&mut self, world: &mut SimulationWorld) {
        world.release_field(&galecfd_gpu::FieldKey::Force);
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
            Ok(Self::run_v15_benchmarks(gpu))
        }
        #[cfg(target_arch = "wasm32")]
        {
            let _ = gpu;
            Ok(Vec::new())
        }
    }
}

#[cfg(not(target_arch = "wasm32"))]
impl RotorsModule {
    /// Runs the 5 owned `v1.5` GPU rotor, turbomachinery & moving-solid benchmarks:
    /// 1. Froude Momentum Theory & BEMT Actuator Disk / 3-Blade Actuator Line Efficiency
    /// 2. Rotating Cylinder Magnus Effect (`spin = 0, 1.0, 2.0`, Mittal & Kumar 2003)
    /// 3. MRF Coriolis + Centrifugal Radial Pressure Equilibrium (`dp/dr = rho * omega^2 * r`)
    /// 4. 3D 5-Blade Axial Impeller Direct GPU Sliding Mesh `P-Q` Curve & Mass Conservation
    /// 5. Oscillating NACA 0012 Dynamic Stall Hysteresis Loop (`k = 0.15`, Moving Solid IBM)
    pub fn run_v15_benchmarks(gpu: &GpuContext) -> Vec<ModuleBenchmarkResult> {
        vec![
            Self::bench_bemt_froude_actuator_disk_and_alm(gpu),
            Self::bench_rotating_cylinder_magnus(gpu),
            Self::bench_mrf_centrifugal_pressure(gpu),
            Self::bench_sliding_mesh_impeller_pq(gpu),
            Self::bench_dynamic_stall_naca0012(gpu),
        ]
    }

    fn fail_res(name: &str, reference: &str, msg: &str) -> ModuleBenchmarkResult {
        ModuleBenchmarkResult {
            module_id: "rotors".to_string(),
            name: name.to_string(),
            measured: msg.to_string(),
            reference: reference.to_string(),
            rel_error_pct: 100.0,
            passed: false,
        }
    }

    fn bench_bemt_froude_actuator_disk_and_alm(gpu: &GpuContext) -> ModuleBenchmarkResult {
        const NAME: &str = "Froude / BEMT Actuator Disk & ALM Efficiency";
        let (nx, ny, nz) = (128u32, 64u32, 64u32);
        let n = (nx * ny * nz) as usize;
        let sdf = vec![10.0_f32; n];
        let r_lb = 12.0_f32;
        let cfg = Lbm3dConfig {
            nx,
            ny,
            nz,
            u_lb: 0.05,
            u_phys: 12.0,
            l_phys: 0.40,
            re_override: Some(50_000.0),
            char_length_lb: 2.0 * r_lb,
            z_periodic: false,
            turbulence: TurbulenceModel::Wale,
            collision: CollisionModel::Cumulant,
            precision: StoragePrecision::F32,
            ..Default::default()
        };
        let (dx_m, dt_s, _) = cfg.physical_scales();
        let c_u = f64::from(cfg.u_phys) / f64::from(cfg.u_lb);
        let rho = cfg.fluid.density_kg_m3;

        // 1. Actuator Disk BEMT run
        let mut sol_disk = match Lbm3dSolver::new(gpu.clone(), cfg.clone(), &sdf) {
            Ok(s) => s,
            Err(e) => {
                return Self::fail_res(NAME, "Froude wake (<10%), eta<eta_F", &format!("lbm: {e}"))
            }
        };
        let disk_cfg = ActuatorRotorConfig {
            model: RotorModel::ActuatorDisk,
            num_blades: 3,
            center_lb: [44.0, 31.5, 31.5],
            axis: [1.0, 0.0, 0.0],
            radius_lb: r_lb,
            hub_radius_lb: 2.2,
            rpm: 2800.0,
            root_chord_lb: 2.2,
            tip_chord_lb: 1.3,
            root_pitch_deg: 36.0,
            tip_pitch_deg: 20.0,
            eps_lb: 2.0,
            cl_alpha: 5.5,
            cd0: 0.015,
            force_clamp_lb: 0.005,
        };
        let mut rotor_disk = match GpuActuatorRotor::new(
            gpu.clone(),
            [nx, ny, nz],
            dt_s,
            disk_cfg,
            &sol_disk.macro_buffer_arc(),
            &sol_disk.sdf_buffer_arc(),
        ) {
            Ok(r) => r,
            Err(e) => return Self::fail_res(NAME, "Froude wake (<10%)", &format!("disk: {e}")),
        };
        sol_disk.attach_force_field(Some(rotor_disk.force_buffer_arc()));
        rotor_disk.step_coupled(&mut sol_disk, 1200);
        let telem_disk = match rotor_disk.read_telemetry_blocking(&sol_disk) {
            Ok(t) => t,
            Err(e) => return Self::fail_res(NAME, "Froude wake (<10%)", &format!("telem: {e}")),
        };
        let field_disk = match sol_disk.read_macro_field() {
            Ok(f) => f,
            Err(e) => return Self::fail_res(NAME, "Froude wake (<10%)", &format!("read: {e}")),
        };

        // Measure average downstream slipstream axial velocity & tangential swirl at x = 44 + 2.5*R = 74
        let x_wake = 74u32;
        let cy = 31.5_f64;
        let cz = 31.5_f64;
        let mut u_wake_sum = 0.0_f64;
        let mut swirl_sum = 0.0_f64;
        let mut wake_cnt = 0usize;
        for z in 0..nz {
            let dz = f64::from(z) - cz;
            for y in 0..ny {
                let dy = f64::from(y) - cy;
                let r = dy.hypot(dz);
                if r >= 3.0 && r <= 0.78 * f64::from(r_lb) {
                    let idx = (x_wake + nx * (y + ny * z)) as usize;
                    let m = field_disk[idx];
                    u_wake_sum += f64::from(m[0]) * c_u;
                    // Right-hand swirl around +X: t_hat = (0, -dz/r, +dy/r)
                    let u_tan = (-dz * f64::from(m[1]) + dy * f64::from(m[2])) / r * c_u;
                    swirl_sum += u_tan;
                    wake_cnt += 1;
                }
            }
        }
        let u_wake_meas = u_wake_sum / (wake_cnt.max(1) as f64);
        let u_swirl_meas = swirl_sum / (wake_cnt.max(1) as f64);
        let r_m = f64::from(r_lb) * dx_m;
        let area_m2 = PI * r_m * r_m;
        let u_wake_froude =
            froude_far_wake_velocity(f64::from(cfg.u_phys), telem_disk.thrust_n, rho, area_m2);
        let wake_err_pct = ((u_wake_meas - u_wake_froude) / u_wake_froude.max(1e-6)).abs() * 100.0;

        // 2. Also verify 3-Blade Actuator Line (ALM) produces positive thrust, swirl & realistic efficiency
        let mut sol_alm = match Lbm3dSolver::new(gpu.clone(), cfg, &sdf) {
            Ok(s) => s,
            Err(e) => return Self::fail_res(NAME, "ALM", &format!("alm lbm: {e}")),
        };
        let mut alm_cfg = disk_cfg;
        alm_cfg.model = RotorModel::ActuatorLine;
        alm_cfg.eps_lb = 2.4;
        let mut rotor_alm = match GpuActuatorRotor::new(
            gpu.clone(),
            [nx, ny, nz],
            dt_s,
            alm_cfg,
            &sol_alm.macro_buffer_arc(),
            &sol_alm.sdf_buffer_arc(),
        ) {
            Ok(r) => r,
            Err(e) => return Self::fail_res(NAME, "ALM", &format!("alm: {e}")),
        };
        sol_alm.attach_force_field(Some(rotor_alm.force_buffer_arc()));
        rotor_alm.step_coupled(&mut sol_alm, 600);
        let telem_alm = match rotor_alm.read_telemetry_blocking(&sol_alm) {
            Ok(t) => t,
            Err(e) => return Self::fail_res(NAME, "ALM", &format!("alm telem: {e}")),
        };

        let pass = telem_disk.thrust_n > 0.5
            && telem_disk.torque_nm > 0.0
            && u_swirl_meas > 0.1
            && wake_err_pct < 10.0
            && telem_disk.eta_propulsive > 0.25
            && telem_disk.eta_propulsive <= telem_disk.eta_froude_ideal + 0.02
            && telem_alm.thrust_n > 0.3
            && telem_alm.eta_propulsive > 0.20
            && telem_alm.eta_propulsive <= telem_alm.eta_froude_ideal + 0.03;

        ModuleBenchmarkResult {
            module_id: "rotors".to_string(),
            name: NAME.to_string(),
            measured: format!(
                "Uw={u_wake_meas:.2} m/s (F={u_wake_froude:.2}), eta={:.2}/{:.2}, swirl={u_swirl_meas:.2} m/s, ALM_T={:.1}N",
                telem_disk.eta_propulsive, telem_disk.eta_froude_ideal, telem_alm.thrust_n
            ),
            reference: "Froude Uw (<10%), 0.25<eta<=eta_F, swirl>0".to_string(),
            rel_error_pct: wake_err_pct,
            passed: pass,
        }
    }

    fn bench_rotating_cylinder_magnus(gpu: &GpuContext) -> ModuleBenchmarkResult {
        const NAME: &str = "Rotating Cylinder Magnus Effect (spin=0,1,2)";
        // Circular cylinder Re = 100 at spin ratios alpha = omega*R/U = 0.0, 1.0, 2.0.
        // Literature (Kang et al. 1999 / Mittal & Kumar 2003, Re=100-200):
        //   alpha=0.0 -> Cl = 0.00
        //   alpha=1.0 -> Cl ~ 2.48 (pass band [1.5, 3.4])
        //   alpha=2.0 -> Cl ~ 4.8-5.5 (pass band [3.2, 6.8], monotonic > Cl(1.0) + 1.4)
        let (nx, ny, nz) = (192u32, 144u32, 4u32);
        let n = (nx * ny * nz) as usize;
        let sdf = vec![10.0_f32; n]; // Rotating-wall IBM cylinder sits inside fluid domain
        let r_lb = 6.0_f64;
        let u_lb = 0.08_f64;
        let d_lb = 2.0 * r_lb;
        let a_ref = d_lb * f64::from(nz);
        let q_dyn = 0.5 * u_lb * u_lb * a_ref;

        let run_spin = |alpha_spin: f64| -> Result<(f64, f64), String> {
            let cfg = Lbm3dConfig {
                nx,
                ny,
                nz,
                u_lb: u_lb as f32,
                re_override: Some(100.0),
                char_length_lb: d_lb as f32,
                frontal_area_lb: a_ref,
                planform_area_lb: a_ref,
                smagorinsky_cs: 0.0,
                z_periodic: true,
                turbulence: TurbulenceModel::None,
                collision: CollisionModel::Cumulant,
                precision: StoragePrecision::F32,
                ..Default::default()
            };
            let mut sol = Lbm3dSolver::new(gpu.clone(), cfg, &sdf).map_err(|e| e.to_string())?;
            // Clockwise rotation (omega_z < 0) moves top of cylinder downstream (+X) -> positive lift (+Y)
            let omega_z = -(alpha_spin * u_lb / r_lb) as f32;
            let mrf_cfg = MrfConfig {
                mode: MrfMode::RotatingWall,
                center_lb: [54.0, 0.5 * (ny - 1) as f32, 2.0],
                radius_lb: r_lb as f32,
                omega_lb: [0.0, 0.0, omega_z],
                half_length_lb: -1.0,
                shell_width_lb: 1.0,
                forcing_relax: 1.0,
                force_clamp_lb: 0.25,
            };
            let mrf = GpuMrfSolver::new(
                gpu.clone(),
                [nx, ny, nz],
                mrf_cfg,
                &sol.macro_buffer_arc(),
                &sol.sdf_buffer_arc(),
            )
            .map_err(|e| e.to_string())?;
            sol.attach_force_field_with_mode(
                Some(mrf.force_buffer_arc()),
                ForceInjectMode::DirectForcingIbm,
            );
            // Develop through 40 convective time units (D/U = 150 steps -> 6000 steps) so starting
            // vortex clears the wake and Magnus lift settles to true periodic/steady state.
            mrf.step_coupled(&mut sol, 6000);
            let mut cl_sum = 0.0;
            let mut cd_sum = 0.0;
            for _ in 0..16 {
                mrf.step_coupled(&mut sol, 60);
                let f = mrf
                    .read_body_force_lb_blocking()
                    .map_err(|e| e.to_string())?;
                cd_sum += f[0] / q_dyn;
                cl_sum += f[1] / q_dyn;
            }
            Ok((cl_sum / 16.0, cd_sum / 16.0))
        };

        let (r0, r1, r2) = (run_spin(0.0), run_spin(1.0), run_spin(2.0));
        match (r0, r1, r2) {
            (Ok((cl0, _)), Ok((cl1, _)), Ok((cl2, _))) => {
                // Compare alpha=1.0 against Kang et al. (1999) Re=100 Cl(1.0) = 2.48
                let ref_cl1 = 2.48_f64;
                let err_pct = ((cl1 - ref_cl1) / ref_cl1).abs() * 100.0;
                let pass =
                    cl0.abs() < 0.05 && cl1 > 1.5 && cl1 < 3.4 && cl2 > cl1 + 1.4 && cl2 < 7.2;
                ModuleBenchmarkResult {
                    module_id: "rotors".to_string(),
                    name: NAME.to_string(),
                    measured: format!("Cl(0)={cl0:+.3}, Cl(1)={cl1:.2}, Cl(2)={cl2:.2}"),
                    reference: "Cl(0)=0, Cl(1)~2.48, Cl(2)~4.8 (Kang/Mittal)".to_string(),
                    rel_error_pct: err_pct,
                    passed: pass,
                }
            }
            (Err(e), _, _) | (_, Err(e), _) | (_, _, Err(e)) => {
                Self::fail_res(NAME, "Cl(1)~2.48", &format!("err: {e}"))
            }
        }
    }

    fn bench_mrf_centrifugal_pressure(gpu: &GpuContext) -> ModuleBenchmarkResult {
        const NAME: &str = "MRF Centrifugal Radial Pressure Equilibrium";
        // Closed cylindrical centrifuge vessel in a rotating frame (u_rel = 0 at solid no-slip wall
        // r = R_wall) develops exact hydrostatic centrifugal pressure profile:
        //   p(r2) - p(r1) = 0.5 * rho * omega^2 * (r2^2 - r1^2).
        let (nx, ny, nz) = (64u32, 64u32, 4u32);
        let n = (nx * ny * nz) as usize;
        let cx = 31.5_f64;
        let cy = 31.5_f64;
        let r_wall = 22.0_f64;
        let mut sdf = vec![0.0_f32; n];
        for z in 0..nz {
            for y in 0..ny {
                let dy = f64::from(y) - cy;
                for x in 0..nx {
                    let dx = f64::from(x) - cx;
                    sdf[(x + nx * (y + ny * z)) as usize] = (r_wall - dx.hypot(dy)) as f32;
                }
            }
        }
        let cfg = Lbm3dConfig {
            nx,
            ny,
            nz,
            u_lb: 0.04,
            re_override: Some(8.0),
            char_length_lb: 32.0,
            x_periodic: true,
            y_periodic: true,
            z_periodic: true,
            smagorinsky_cs: 0.0,
            turbulence: TurbulenceModel::None,
            collision: CollisionModel::Cumulant,
            precision: StoragePrecision::F32,
            ..Default::default()
        };
        let mut sol = match Lbm3dSolver::new(gpu.clone(), cfg, &sdf) {
            Ok(s) => s,
            Err(e) => {
                return Self::fail_res(NAME, "dp = 0.5*rho*w^2*(r2^2-r1^2)", &format!("lbm: {e}"))
            }
        };
        if let Err(e) = sol.set_initial_fields(&vec![1.0_f32; n], &vec![[0.0_f32; 3]; n]) {
            return Self::fail_res(NAME, "dp = 0.5*rho*w^2*(r2^2-r1^2)", &format!("init: {e}"));
        }
        let omega = 0.006_f64;
        let mrf = match GpuMrfSolver::new(
            gpu.clone(),
            [nx, ny, nz],
            MrfConfig {
                mode: MrfMode::MultipleReferenceFrame,
                center_lb: [cx as f32, cy as f32, 2.0],
                radius_lb: 26.0,
                omega_lb: [0.0, 0.0, omega as f32],
                half_length_lb: -1.0,
                shell_width_lb: 1.5,
                forcing_relax: 1.0,
                force_clamp_lb: 0.05,
            },
            &sol.macro_buffer_arc(),
            &sol.sdf_buffer_arc(),
        ) {
            Ok(m) => m,
            Err(e) => return Self::fail_res(NAME, "dp exact (<6%)", &format!("mrf: {e}")),
        };
        sol.attach_force_field(Some(mrf.force_buffer_arc()));
        mrf.step_coupled(&mut sol, 2600);
        let field = match sol.read_macro_field() {
            Ok(f) => f,
            Err(e) => return Self::fail_res(NAME, "dp exact (<6%)", &format!("read: {e}")),
        };

        let sample_ring_rho = |r_target: f64| -> f64 {
            let mut sum = 0.0;
            let mut cnt = 0usize;
            let z = 2u32;
            for y in 0..ny {
                for x in 0..nx {
                    let r = (f64::from(x) - cx).hypot(f64::from(y) - cy);
                    if (r - r_target).abs() < 0.75 {
                        sum += f64::from(field[(x + nx * (y + ny * z)) as usize][3]);
                        cnt += 1;
                    }
                }
            }
            sum / (cnt.max(1) as f64)
        };
        let r1 = 4.0_f64;
        let r2 = 16.0_f64;
        let rho1 = sample_ring_rho(r1);
        let rho2 = sample_ring_rho(r2);
        let rho_avg = 0.5 * (rho1 + rho2);
        let dp_meas = (rho2 - rho1) / 3.0;
        let dp_exact = 0.5 * rho_avg * omega * omega * (r2 * r2 - r1 * r1);
        let err_pct = ((dp_meas - dp_exact) / dp_exact.max(1.0e-12)).abs() * 100.0;
        let pass = err_pct < 6.0 && dp_meas > 0.0;

        ModuleBenchmarkResult {
            module_id: "rotors".to_string(),
            name: NAME.to_string(),
            measured: format!("dP_lb={dp_meas:.6}"),
            reference: format!("dP_lb={dp_exact:.6} (0.5*rho*w^2*dr^2)"),
            rel_error_pct: err_pct,
            passed: pass,
        }
    }

    fn bench_sliding_mesh_impeller_pq(gpu: &GpuContext) -> ModuleBenchmarkResult {
        const NAME: &str = "3D Axial Impeller GPU Sliding Mesh P-Q Curve";
        // Generate real 5-blade 3D axial impeller with voxel-resolved blade thickness (~2.2 cells)
        // and voxelize into rotor-local SDF (`30x38x38`).
        let impeller_mesh = generate_axial_impeller_mesh(AxialImpellerSpec {
            num_blades: 5,
            outer_radius_m: 0.06,
            hub_radius_m: 0.016,
            axial_depth_m: 0.028,
            blade_thickness_m: 0.0065,
            blade_pitch_deg: 38.0,
        })
        .expect("impeller mesh");
        let (lnx, lny, lnz) = (28u32, 38u32, 38u32);
        // `voxelize_mesh` scales `extent.x` to `target_length_lb`, so compute the exact X length
        // corresponding to a 28.0-cell rotor outer diameter (`2 * outer_radius_m`).
        let ext = impeller_mesh.extent();
        let target_x_lb = 28.0 * (ext.x / ext.y.max(1.0e-6));
        let local_vox = voxelize_mesh(
            &impeller_mesh,
            lnx,
            lny,
            lnz,
            &TransformConfig {
                target_length_lb: Some(target_x_lb),
                center_lb: Some([13.5, 18.5, 18.5]),
                ..Default::default()
            },
        );

        // Standard square-shrouded axial fan housing (`80x38x38`, interior `34x34` with exact
        // halfway bounce-back walls so duct-wall mass conservation is exact to machine precision).
        let (nx, ny, nz) = (80u32, 38u32, 38u32);
        let cy = 0.5 * f64::from(ny - 1);
        let cz = 0.5 * f64::from(nz - 1);
        let half_w = 16.5_f64;
        let mut duct_sdf = vec![0.0_f32; (nx * ny * nz) as usize];
        for z in 0..nz {
            let dz = (f64::from(z) - cz).abs();
            for y in 0..ny {
                let dy = (f64::from(y) - cy).abs();
                let d = (half_w - dy.max(dz)) as f32;
                for x in 0..nx {
                    duct_sdf[(x + nx * (y + ny * z)) as usize] = d;
                }
            }
        }

        let run_load = |porous_d: f64, porous_f: f64| -> Result<(f64, f64, f64), String> {
            let mut porous_zones = Vec::new();
            if porous_d > 0.0 || porous_f > 0.0 {
                porous_zones.push(PorousZone {
                    name: "ThrottleScreen".to_string(),
                    enabled: true,
                    shape: PorousShape::Box,
                    center_norm: [0.78, 0.5, 0.5],
                    half_extents_norm: [0.06, 0.45, 0.45],
                    viscous_d: [porous_d, porous_d, porous_d],
                    inertial_f: [porous_f, porous_f, porous_f],
                    ..Default::default()
                });
            }
            let cfg = Lbm3dConfig {
                nx,
                ny,
                nz,
                u_lb: 0.03,
                u_phys: 6.0,
                l_phys: 0.12,
                re_override: Some(8_000.0),
                char_length_lb: (2.0 * half_w) as f32,
                x_periodic: true,
                y_periodic: false,
                z_periodic: false,
                smagorinsky_cs: 0.14,
                turbulence: TurbulenceModel::Wale,
                collision: CollisionModel::Cumulant,
                porous_zones,
                precision: StoragePrecision::F32,
                ..Default::default()
            };
            let mut sol =
                Lbm3dSolver::new(gpu.clone(), cfg, &duct_sdf).map_err(|e| e.to_string())?;
            let n_tot = (nx * ny * nz) as usize;
            sol.set_initial_fields(&vec![1.0_f32; n_tot], &vec![[0.0_f32; 3]; n_tot])
                .map_err(|e| e.to_string())?;
            let slide_cfg = SlidingMeshConfig {
                global_dims: [nx, ny, nz],
                local_dims: [lnx, lny, lnz],
                global_center_lb: [32.0, cy as f32, cz as f32],
                local_center_lb: [13.5, 18.5, 18.5],
                r_slide_lb: 14.5,
                axial_half_len_lb: 10.5,
                // Negative omega_x sweeps the pitched blades to pump air cleanly in +X toward the throttle screen
                omega_x_lb: -0.014,
                smooth_width_lb: 1.2,
                forcing_relax: 1.0,
                force_clamp_lb: 0.25,
            };
            let mut slider = GpuSlidingMeshSolver::new(
                gpu.clone(),
                slide_cfg,
                &local_vox.sdf,
                &sol.macro_buffer_arc(),
            )
            .map_err(|e| e.to_string())?;
            sol.attach_force_field_with_mode(
                Some(slider.force_buffer_arc()),
                ForceInjectMode::DirectForcingIbm,
            );
            slider.step_coupled(&mut sol, 3600);

            // Average true mass flux m_dot = sum(rho * u_x) and static pressure across
            // one full 360° impeller revolution (~448 steps ≈ 3.2 longitudinal acoustic cycles)
            // so blade-passing and longitudinal acoustic waves cancel cleanly.
            let mut m_up_sum = 0.0;
            let mut m_dn_sum = 0.0;
            let mut rho_up_sum = 0.0;
            let mut rho_dn_sum = 0.0;
            let n_avg = 16usize;
            for _ in 0..n_avg {
                slider.step_coupled(&mut sol, 28);
                let field = sol.read_macro_field().map_err(|e| e.to_string())?;
                let plane_stats = |xp: u32| -> (f64, f64) {
                    let mut m_dot = 0.0;
                    let mut rho_sum = 0.0;
                    let mut cnt = 0usize;
                    for z in 0..nz {
                        for y in 0..ny {
                            let idx = (xp + nx * (y + ny * z)) as usize;
                            if duct_sdf[idx] >= 0.0 {
                                let rho = f64::from(field[idx][3]);
                                m_dot += rho * f64::from(field[idx][0]);
                                rho_sum += rho;
                                cnt += 1;
                            }
                        }
                    }
                    (m_dot, rho_sum / (cnt.max(1) as f64))
                };
                let (mu, ru) = plane_stats(14);
                let (md, rd) = plane_stats(50);
                m_up_sum += mu;
                m_dn_sum += md;
                rho_up_sum += ru;
                rho_dn_sum += rd;
            }
            let q_up = m_up_sum / (n_avg as f64);
            let q_dn = m_dn_sum / (n_avg as f64);
            let rho_up = rho_up_sum / (n_avg as f64);
            let rho_dn = rho_dn_sum / (n_avg as f64);
            let q_abs = 0.5 * (q_up.abs() + q_dn.abs());
            let mass_err_pct = ((q_dn - q_up).abs() / q_abs.max(1.0e-6)) * 100.0;
            // Static pressure rise in direction of pumped flow
            let dp_lb = ((rho_dn - rho_up) / 3.0) * if q_up >= 0.0 { 1.0 } else { -1.0 };
            Ok((q_abs, dp_lb, mass_err_pct))
        };

        let r_free = run_load(0.0, 0.0);
        let r_throttled = run_load(2.5e7, 120.0);
        match (r_free, r_throttled) {
            (Ok((q_free, dp_free, m_err0)), Ok((q_load, dp_load, m_err1))) => {
                let max_m_err = m_err0.max(m_err1);
                let pass = q_free > 0.5
                    && q_load > 0.05
                    && q_free > q_load * 1.15
                    && dp_load > dp_free
                    && max_m_err < 3.0;
                ModuleBenchmarkResult {
                    module_id: "rotors".to_string(),
                    name: NAME.to_string(),
                    measured: format!(
                        "Q: {q_free:.2}->{q_load:.2}, dP_lb: {dp_free:+.5}->{dp_load:+.5}, m_err={max_m_err:.2}%"
                    ),
                    reference: "Q_free>Q_load, dP_load>dP_free, m_err<3%".to_string(),
                    rel_error_pct: max_m_err,
                    passed: pass,
                }
            }
            (Err(e), _) | (_, Err(e)) => {
                Self::fail_res(NAME, "P-Q slope + mass cons", &format!("err: {e}"))
            }
        }
    }

    fn bench_dynamic_stall_naca0012(gpu: &GpuContext) -> ModuleBenchmarkResult {
        const NAME: &str = "Oscillating NACA 0012 Dynamic Stall (k=0.15)";
        let (nx, ny, nz) = (160u32, 96u32, 4u32);
        let n = (nx * ny * nz) as usize;
        let domain_sdf = vec![10.0_f32; n];
        let chord = 32.0_f64;
        let u_lb = 0.055_f64;

        // Build clean body-local NACA 0012 SDF centered on quarter-chord pivot (16, 12, 2)
        let (lnx, lny, lnz) = (48u32, 24u32, 4u32);
        let px_loc = 16.0_f64;
        let py_loc = 12.0_f64;
        let x_le_loc = px_loc - 0.25 * chord;
        let half_t = |s: f64| -> f64 {
            let s = s.clamp(0.0, 1.0);
            0.60 * chord
                * (0.2969 * s.sqrt() - 0.1260 * s - 0.3516 * s * s + 0.2843 * s.powi(3)
                    - 0.1036 * s.powi(4))
        };
        let mut poly = Vec::new();
        for i in 0..=48 {
            let s = 0.5 * (1.0 - (PI * (i as f64) / 48.0).cos());
            poly.push([x_le_loc + chord * s, py_loc + half_t(s)]);
        }
        for i in (1..48).rev() {
            let s = 0.5 * (1.0 - (PI * (i as f64) / 48.0).cos());
            poly.push([x_le_loc + chord * s, py_loc - half_t(s)]);
        }
        let mut local_sdf = vec![0.0_f32; (lnx * lny * lnz) as usize];
        for y in 0..lny {
            let py = f64::from(y);
            for x in 0..lnx {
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
                    min_d2 = min_d2
                        .min((px - (a[0] + t * abx)).powi(2) + (py - (a[1] + t * aby)).powi(2));
                }
                let s = (px - x_le_loc) / chord;
                let inside = (0.0..=1.0).contains(&s) && (py - py_loc).abs() < half_t(s);
                let d = min_d2.sqrt() as f32;
                let val = if inside { -d } else { d };
                for z in 0..lnz {
                    local_sdf[(x + lnx * (y + lny * z)) as usize] = val;
                }
            }
        }

        // Reduced frequency k = omega * c / (2 * U) = 0.15 -> omega_lb = 2 * k * u_lb / chord
        let k_red = 0.15_f64;
        let omega_lb = 2.0 * k_red * u_lb / chord;
        let period_steps = (2.0 * PI / omega_lb).round() as u32;

        let cfg = Lbm3dConfig {
            nx,
            ny,
            nz,
            u_lb: u_lb as f32,
            re_override: Some(2_000.0),
            char_length_lb: chord as f32,
            frontal_area_lb: 0.12 * chord * f64::from(nz),
            planform_area_lb: chord * f64::from(nz),
            smagorinsky_cs: 0.12,
            z_periodic: true,
            area_mode: AreaMode::Planform,
            turbulence: TurbulenceModel::Wale,
            collision: CollisionModel::Cumulant,
            precision: StoragePrecision::F32,
            ..Default::default()
        };
        let mut sol = match Lbm3dSolver::new(gpu.clone(), cfg, &domain_sdf) {
            Ok(s) => s,
            Err(e) => return Self::fail_res(NAME, "Hysteresis loop > 0", &format!("lbm: {e}")),
        };
        let m_cfg = MovingSolidConfig {
            global_dims: [nx, ny, nz],
            local_dims: [lnx, lny, lnz],
            local_pivot_lb: [px_loc as f32, py_loc as f32, 2.0],
            bounding_radius_lb: 30.0,
            smooth_width_lb: 1.5,
            forcing_relax: 0.9,
            force_clamp_lb: 0.05,
            motion: PrescribedMotion::HarmonicPitch {
                pivot_lb: [52.0, 47.5, 2.0],
                mean_aoa_deg: 10.0,
                amp_aoa_deg: 10.0,
                omega_lb,
                phase_rad: 0.0,
            },
        };
        let mut moving = match GpuMovingSolidSolver::new(
            gpu.clone(),
            m_cfg,
            &local_sdf,
            &sol.macro_buffer_arc(),
        ) {
            Ok(m) => m,
            Err(e) => return Self::fail_res(NAME, "Hysteresis loop > 0", &format!("mov: {e}")),
        };
        sol.attach_force_field_with_mode(
            Some(moving.force_buffer_arc()),
            ForceInjectMode::DirectForcingIbm,
        );

        // Run 1 full warmup period, then sample 24 points across the 2nd full pitching cycle
        moving.step_coupled(&mut sol, period_steps);
        let n_samp = 24u32;
        let stride = (period_steps / n_samp).max(1);
        let mut cycle_samples = Vec::with_capacity(n_samp as usize);
        for _ in 0..n_samp {
            moving.step_coupled(&mut sol, stride);
            match moving.read_body_force_blocking(&sol) {
                Ok(s) => cycle_samples.push(s),
                Err(e) => {
                    return Self::fail_res(NAME, "Hysteresis loop > 0", &format!("read: {e}"))
                }
            }
        }
        let stats = match sol.read_stats(&domain_sdf) {
            Ok(st) => st,
            Err(e) => return Self::fail_res(NAME, "Hysteresis loop > 0", &format!("stats: {e}")),
        };

        let loop_area = dynamic_stall_loop_area(&cycle_samples);
        let cl_max = cycle_samples
            .iter()
            .map(|s| s.cl)
            .fold(f64::NEG_INFINITY, f64::max);
        let cl_min = cycle_samples
            .iter()
            .map(|s| s.cl)
            .fold(f64::INFINITY, f64::min);
        let pass = stats.bad_cells == 0
            && stats.mass_drift_pct < 1.5
            && loop_area.abs() > 0.015
            && cl_max > 0.70
            && (cl_max - cl_min) > 0.55;

        ModuleBenchmarkResult {
            module_id: "rotors".to_string(),
            name: NAME.to_string(),
            measured: format!(
                "loop_area={loop_area:+.4}, Cl=[{cl_min:.2},{cl_max:.2}], drift={:.3}%",
                stats.mass_drift_pct
            ),
            reference: "|loop|>0.015, Cl_max>0.70, drift<1.5%".to_string(),
            rel_error_pct: stats.mass_drift_pct,
            passed: pass,
        }
    }
}

#[cfg(all(test, not(target_arch = "wasm32")))]
mod tests {
    use super::*;

    #[test]
    fn gpu_v15_rotors_and_moving_bodies_validation_suite_all_pass() {
        let gpu = GpuContext::new_headless_blocking().expect("GPU required");
        let results = RotorsModule::run_v15_benchmarks(&gpu);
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
                "Rotors benchmark `{}` FAILED: meas=`{}`, ref=`{}`, err={:.2}%",
                r.name, r.measured, r.reference, r.rel_error_pct
            );
        }
    }
}
