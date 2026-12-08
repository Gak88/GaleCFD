//! `ThermalModule`: Layer-2 `PhysicsModule` (`id = "thermal"`) with lazy GPU VRAM allocation &
//! 100% release, declarative `VisualFieldDesc` exports (`Temperature`, `Heat Flux`, `Density ρ/ρ∞`),
//! 3D gravity overlay, and complete owned validation benchmarks (De Vahl Davis `Ra=10^3..10^6`,
//! mirror gravity `+9.81/-9.81/0g`, circular pipe `Nu=4.364`, CHT composite wall + `R_contact`,
//! Low-Mach `300K->1200K` heated duct, vacuum Stefan-Boltzmann equilibrium, and `F16` vs `F32` parity).

use crate::thermal::{ThermalConfig, ThermalD3Q7Solver};
#[cfg(not(target_arch = "wasm32"))]
use galecfd_gpu::ModuleBenchmarkResult;
use galecfd_gpu::{
    ExecutionPhase, FieldColormapHint, FieldKey, GpuContext, GpuError, ModuleCapabilities,
    OverlayPrimitive, PhysicsModule, SimulationWorld, VisualFieldDesc,
};
use wgpu::util::DeviceExt;

/// Runtime thermal physics module (`id = "thermal"`).
#[derive(Default)]
pub struct ThermalModule {
    pub config: ThermalConfig,
    pub enable_cht: bool,
    solver: Option<ThermalD3Q7Solver>,
    active: bool,
    live_vram: u64,
}

impl ThermalModule {
    #[must_use]
    pub fn new(config: ThermalConfig, enable_cht: bool) -> Self {
        Self {
            config,
            enable_cht,
            solver: None,
            active: false,
            live_vram: 0,
        }
    }
}

impl PhysicsModule for ThermalModule {
    fn id(&self) -> &'static str {
        "thermal"
    }

    fn display_name(&self) -> &'static str {
        "Thermal D3Q7, Buoyancy, CHT, Radiation & Low-Mach"
    }

    fn phases(&self) -> &'static [ExecutionPhase] {
        &[
            ExecutionPhase::PreCollide,
            ExecutionPhase::PostTransport,
            ExecutionPhase::PostStep,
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
        let g_elem = if self.config.precision == galecfd_project::StoragePrecision::F16 {
            2_u64
        } else {
            4_u64
        };
        // 2x D3Q7 ping-pong + bc(vec4) + temp(f32) + force(vec4) + heat_flux(f32)
        let d3q7 = cells * (14 * g_elem + 16 + 4 + 16 + 4);
        let cht = if self.enable_cht { cells * (4 + 32) } else { 0 };
        d3q7 + cht + 512
    }

    fn is_active(&self) -> bool {
        self.active
    }

    fn live_vram_bytes(&self) -> u64 {
        if let Some(s) = &self.solver {
            s.vram_bytes()
        } else if self.active {
            self.live_vram
        } else {
            0
        }
    }

    fn init_buffers(
        &mut self,
        gpu: &GpuContext,
        world: &mut SimulationWorld,
    ) -> Result<(), GpuError> {
        let _ = world.ensure_force_field(gpu)?;
        let n = world.n_cells();
        let temp_bytes = (n * 4) as u64;
        gpu.ensure_storage_binding_fits(temp_bytes)?;
        let init_t = vec![self.config.t_ref_k as f32; n];
        let temp_buf = std::sync::Arc::new(gpu.device.create_buffer_init(
            &wgpu::util::BufferInitDescriptor {
                label: Some("thermal-mod-temp"),
                contents: bytemuck::cast_slice(&init_t),
                usage: wgpu::BufferUsages::STORAGE
                    | wgpu::BufferUsages::COPY_SRC
                    | wgpu::BufferUsages::COPY_DST,
            },
        ));
        let flux_zeros = vec![0.0_f32; n];
        let flux_buf = std::sync::Arc::new(gpu.device.create_buffer_init(
            &wgpu::util::BufferInitDescriptor {
                label: Some("thermal-mod-flux"),
                contents: bytemuck::cast_slice(&flux_zeros),
                usage: wgpu::BufferUsages::STORAGE
                    | wgpu::BufferUsages::COPY_SRC
                    | wgpu::BufferUsages::COPY_DST,
            },
        ));
        world.register_field(
            FieldKey::Temperature,
            temp_buf,
            temp_bytes,
            n,
            "Temperature_K",
        );
        world.register_field(
            FieldKey::SurfaceHeatFlux,
            flux_buf,
            temp_bytes,
            n,
            "SurfaceHeatFlux_Wm2",
        );
        self.active = true;
        self.live_vram = 2 * temp_bytes + (n * 16) as u64;
        Ok(())
    }

    fn release_buffers(&mut self, world: &mut SimulationWorld) {
        self.solver = None;
        self.active = false;
        self.live_vram = 0;
        let _ = world.release_field(&FieldKey::Temperature);
        let _ = world.release_field(&FieldKey::SolidTemp);
        let _ = world.release_field(&FieldKey::SurfaceHeatFlux);
        let _ = world.release_force_field();
    }

    fn execute_phase(
        &mut self,
        phase: ExecutionPhase,
        _gpu: &GpuContext,
        _world: &mut SimulationWorld,
        encoder: &mut wgpu::CommandEncoder,
    ) -> Result<(), GpuError> {
        if !self.active {
            return Ok(());
        }
        if phase == ExecutionPhase::PostTransport {
            if let Some(solver) = &mut self.solver {
                solver.encode_step(encoder);
            }
        }
        Ok(())
    }

    fn visual_fields(&self) -> Vec<VisualFieldDesc> {
        vec![
            VisualFieldDesc {
                id: "temperature_k".to_string(),
                label: "Temperature".to_string(),
                units: "K".to_string(),
                field_key: FieldKey::Temperature,
                min_value: (self.config.t_ref_k - 20.0).max(173.0) as f32,
                max_value: (self.config.t_ref_k + 80.0).min(1273.0) as f32,
                colormap: FieldColormapHint::Inferno,
            },
            VisualFieldDesc {
                id: "surface_heat_flux".to_string(),
                label: "Heat Flux".to_string(),
                units: "W/m²".to_string(),
                field_key: FieldKey::SurfaceHeatFlux,
                min_value: -500.0,
                max_value: 500.0,
                colormap: FieldColormapHint::Coolwarm,
            },
        ]
    }

    fn overlays(&self) -> Vec<OverlayPrimitive> {
        let g = self.config.gravity_m_s2;
        let g_mag = (g[0] * g[0] + g[1] * g[1] + g[2] * g[2]).sqrt();
        if g_mag < 1.0e-6 {
            return Vec::new();
        }
        vec![OverlayPrimitive::DiskArrow {
            center_norm: [0.92, 0.88, 0.5],
            normal: [
                (g[0] / g_mag) as f32,
                (g[1] / g_mag) as f32,
                (g[2] / g_mag) as f32,
            ],
            radius_norm: 0.045,
            color_rgba: [1.0, 0.55, 0.15, 0.90],
        }]
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn validation_benchmarks(
        &self,
        gpu: &GpuContext,
    ) -> Result<Vec<ModuleBenchmarkResult>, GpuError> {
        run_all_thermal_benchmarks(gpu)
    }
}

/// Output bundle `(Nu_avg, temp_field_k, macro_field)` from a De Vahl Davis natural convection run.
pub type CavityRunOutput = (f64, Vec<f32>, Vec<[f32; 4]>);

/// Runs a single De Vahl Davis differentially heated square cavity simulation at arbitrary `Ra`,
/// arbitrary gravity sign `g_sign_y` (`-1.0` downward, `+1.0` upward, `0.0` microgravity), and precision.
#[cfg(not(target_arch = "wasm32"))]
#[allow(clippy::too_many_arguments)]
pub fn run_de_vahl_davis_case(
    gpu: &GpuContext,
    interior_n: u32,
    rayleigh: f64,
    prandtl: f64,
    u_char_lb: f64,
    g_sign_y: f64,
    steps: u32,
    precision: galecfd_project::StoragePrecision,
) -> Result<CavityRunOutput, GpuError> {
    use crate::metrics::compute_cavity_nusselt_avg;
    use crate::thermal::{ThermalBcCell, ThermalDensityMode};
    use galecfd_lbm::{Lbm3dConfig, Lbm3dSolver};
    use galecfd_project::TurbulenceModel;

    let nx = interior_n + 2;
    let ny = interior_n + 2;
    let nz = 4_u32;
    let n_cells = (nx * ny * nz) as usize;
    let l_lb = f64::from(interior_n);

    // Exact Euclidean SDF: -1.0 on cavity walls (x=0, x=nx-1, y=0, y=ny-1), positive distance inside
    // -> half-way walls at x=0.5, x=nx-1.5, y=0.5, y=ny-1.5 (exact cavity width = interior_n).
    let mut sdf = vec![0.0_f32; n_cells];
    let mut bc_cells = vec![ThermalBcCell::fluid(); n_cells];
    let t_cold = 295.0_f64;
    let t_hot = 305.0_f64;
    let t_ref = 0.5 * (t_cold + t_hot);
    let dt = t_hot - t_cold;
    let mut init_t = vec![t_ref as f32; n_cells];

    for z in 0..nz {
        for y in 0..ny {
            for x in 0..nx {
                let idx = (x + nx * (y + ny * z)) as usize;
                let is_x_wall = x == 0 || x + 1 == nx;
                let is_y_wall = y == 0 || y + 1 == ny;
                if is_x_wall || is_y_wall {
                    sdf[idx] = -1.0;
                    if x == 0 && !is_y_wall {
                        bc_cells[idx] = ThermalBcCell::dirichlet(t_hot as f32);
                        init_t[idx] = t_hot as f32;
                    } else if x + 1 == nx && !is_y_wall {
                        bc_cells[idx] = ThermalBcCell::dirichlet(t_cold as f32);
                        init_t[idx] = t_cold as f32;
                    } else {
                        // Top and bottom walls are adiabatic (bc_type = 0)
                        bc_cells[idx] = ThermalBcCell::fluid();
                    }
                } else {
                    let dx_w = x.min(nx - 1 - x) as f32;
                    let dy_w = y.min(ny - 1 - y) as f32;
                    sdf[idx] = dx_w.min(dy_w);
                    // Linear conduction initial guess accelerates convergence without biasing final steady state
                    let frac = (f64::from(x) - 0.5) / l_lb;
                    init_t[idx] = (t_hot - dt * frac) as f32;
                }
            }
        }
    }

    // Exact dimensionless similarity:
    //   nu_lb = U_char * L * sqrt(Pr / Ra)
    //   alpha_lb = nu_lb / Pr
    //   g_lb * beta * dT = U_char^2 / L
    let ra_eff = rayleigh.max(1.0);
    let nu_lb = u_char_lb * l_lb * (prandtl / ra_eff).sqrt();
    let alpha_lb = nu_lb / prandtl;
    let beta = 1.0 / t_ref;
    let g_lb_mag = if g_sign_y.abs() > 1.0e-9 {
        (u_char_lb * u_char_lb) / (l_lb * beta * dt)
    } else {
        0.0
    };
    let re_lbm = (u_char_lb * l_lb / nu_lb) as f32;

    let lbm_cfg = Lbm3dConfig {
        nx,
        ny,
        nz,
        u_phys: 1.0,
        u_lb: u_char_lb as f32,
        l_phys: 0.1,
        char_length_lb: l_lb as f32,
        re_override: Some(re_lbm),
        z_periodic: true,
        turbulence: TurbulenceModel::None,
        disable_sponges: true,
        precision,
        ..Default::default()
    };
    let mut lbm = Lbm3dSolver::new(gpu.clone(), lbm_cfg, &sdf)?;
    // Start cavity fluid from exact quiescent rest (rho = 1, u = 0)
    lbm.set_initial_fields(&vec![1.0_f32; n_cells], &vec![[0.0_f32; 3]; n_cells])?;

    let th_cfg = ThermalConfig {
        nx,
        ny,
        nz,
        t_ref_k: t_ref,
        t_env_k: t_ref,
        alpha_lb_override: Some(alpha_lb),
        beta_override: Some(beta),
        gravity_lb_override: Some([0.0, g_sign_y * g_lb_mag, 0.0]),
        density_mode: ThermalDensityMode::Boussinesq,
        z_periodic: true,
        precision,
        ..Default::default()
    };
    let mut thermal = ThermalD3Q7Solver::new(&mut lbm, th_cfg, &init_t, &bc_cells)?;
    // Advance in chunks until genuine thermal steady state (|ΔNu|/Nu < 3e-4) or max_steps
    let chunk = 6_000_u32.min(steps.max(1));
    let mut done = 0_u32;
    let mut prev_nu = 0.0_f64;
    let mut temp_field = Vec::new();
    let mut macro_field = Vec::new();
    let mut nu_avg = 0.0_f64;
    while done < steps {
        let batch = chunk.min(steps - done);
        thermal.step_coupled(&mut lbm, batch, true)?;
        done += batch;
        temp_field = thermal.read_temperature_field()?;
        macro_field = lbm.read_macro_field()?;
        nu_avg = compute_cavity_nusselt_avg(
            &macro_field,
            &temp_field,
            nx,
            ny,
            nz,
            t_hot,
            t_cold,
            alpha_lb,
        );
        if done >= 18_000 && prev_nu > 0.5 && (nu_avg - prev_nu).abs() / nu_avg.max(1e-6) < 3.0e-4 {
            break;
        }
        prev_nu = nu_avg;
    }
    Ok((nu_avg, temp_field, macro_field))
}

/// Executes the complete Stage 2 (`v1.2`) scientific validation suite on GPU.
#[cfg(not(target_arch = "wasm32"))]
pub fn run_all_thermal_benchmarks(
    gpu: &GpuContext,
) -> Result<Vec<ModuleBenchmarkResult>, GpuError> {
    use crate::cht::{ChtConfig, ChtSolidCell, ChtSolidSolver};
    use crate::materials::{SolidMaterial, SolidMaterialPreset};
    use crate::radiation::vacuum_radiative_equilibrium_k;
    use crate::thermal::{ThermalBcCell, ThermalDensityMode};
    use crate::thermo::evaluate_thermo;
    use galecfd_fluids::FluidPreset;
    use galecfd_lbm::{Lbm3dConfig, Lbm3dSolver};
    use galecfd_project::{StoragePrecision, TurbulenceModel};

    let mut results = Vec::new();

    // 1. De Vahl Davis Natural Convection Cavity: Ra = 10^3, 10^4, 10^5, 10^6 (Pr = 0.71)
    let dvd_cases: [(u32, f64, f64, u32, f64); 4] = [
        (64, 1.0e3, 0.04, 24_000, 1.118),
        (64, 1.0e4, 0.06, 36_000, 2.243),
        (96, 1.0e5, 0.08, 120_000, 4.519),
        (128, 1.0e6, 0.08, 240_000, 8.800),
    ];
    let mut t_ra4_neg: Option<(f64, Vec<f32>, Vec<[f32; 4]>)> = None;
    for &(n_int, ra, u_ch, steps, nu_ref) in &dvd_cases {
        let (nu, t_f, m_f) = run_de_vahl_davis_case(
            gpu,
            n_int,
            ra,
            0.71,
            u_ch,
            -1.0,
            steps,
            StoragePrecision::F32,
        )?;
        let err_pct = ((nu - nu_ref).abs() / nu_ref) * 100.0;
        results.push(ModuleBenchmarkResult {
            module_id: "thermal".to_string(),
            name: format!("De Vahl Davis Cavity Ra={ra:.0e} (F32)"),
            measured: format!("Nu_avg={nu:.4}"),
            reference: format!("Nu_avg={nu_ref:.3} (<1.5%)"),
            rel_error_pct: err_pct,
            passed: err_pct < 1.5,
        });
        if (ra - 1.0e4).abs() < 1.0 {
            t_ra4_neg = Some((nu, t_f, m_f));
        }
    }

    // 1b. F16 vs F32 parity on De Vahl Davis Ra = 10^4
    if gpu.has_shader_f16 {
        let (nu_f16, _, _) = run_de_vahl_davis_case(
            gpu,
            64,
            1.0e4,
            0.71,
            0.06,
            -1.0,
            36_000,
            StoragePrecision::F16,
        )?;
        let nu_f32 = t_ra4_neg.as_ref().map_or(2.243, |x| x.0);
        let f16_err = ((nu_f16 - nu_f32).abs() / nu_f32) * 100.0;
        results.push(ModuleBenchmarkResult {
            module_id: "thermal".to_string(),
            name: "De Vahl Davis Ra=1e4 F16 vs F32 Parity".to_string(),
            measured: format!("Nu_f16={nu_f16:.4} vs Nu_f32={nu_f32:.4}"),
            reference: "<1.0% F16/F32 parity".to_string(),
            rel_error_pct: f16_err,
            passed: f16_err < 1.0,
        });
    }

    // 2. Mirror Gravity Symmetry (+9.81 vs -9.81) & 0g Microgravity Conduction
    let (nu_pos, t_pos, m_pos) = run_de_vahl_davis_case(
        gpu,
        64,
        1.0e4,
        0.71,
        0.06,
        1.0,
        18_000,
        StoragePrecision::F32,
    )?;
    let (nu_neg, ref t_neg, ref m_neg) = t_ra4_neg.expect("Ra=1e4 ran");
    let nu_sym_err = ((nu_pos - nu_neg).abs() / nu_neg.max(1e-6)) * 100.0;
    let nx = 66_u32;
    let ny = 66_u32;
    let mut max_t_diff = 0.0_f64;
    let mut max_uy_diff = 0.0_f64;
    for y in 1..(ny - 1) {
        let ym = ny - 1 - y;
        for x in 1..(nx - 1) {
            let i_a = (x + nx * y) as usize;
            let i_b = (x + nx * ym) as usize;
            max_t_diff = max_t_diff.max(f64::from((t_pos[i_a] - t_neg[i_b]).abs()) / 10.0);
            max_uy_diff = max_uy_diff.max(f64::from((m_pos[i_a][1] + m_neg[i_b][1]).abs()) / 0.06);
        }
    }
    let (nu_0g, _, _) = run_de_vahl_davis_case(
        gpu,
        48,
        1.0e4,
        0.71,
        0.05,
        0.0,
        6_000,
        StoragePrecision::F32,
    )?;
    let err_0g = ((nu_0g - 1.0).abs()) * 100.0;
    results.push(ModuleBenchmarkResult {
        module_id: "thermal".to_string(),
        name: "Mirror Gravity (+9.81 vs -9.81) & 0g Conduction".to_string(),
        measured: format!(
            "Nu(+g)={nu_pos:.4}, Nu(-g)={nu_neg:.4}, dT_mir={max_t_diff:.5}, Nu(0g)={nu_0g:.4}"
        ),
        reference: "sym <0.1%, Nu(0g)=1.000".to_string(),
        rel_error_pct: nu_sym_err.max(err_0g),
        passed: nu_sym_err < 0.1 && max_t_diff < 0.005 && max_uy_diff < 0.005 && err_0g < 0.5,
    });

    // 3. Laminar Pipe with Constant Wall Heat Flux q_w = const (Analytical Nu = 48/11 = 4.3636)
    {
        let (pnx, pny, pnz) = (128_u32, 30_u32, 30_u32);
        let pn = (pnx * pny * pnz) as usize;
        let cy = 0.5 * (pny - 1) as f64;
        let cz = 0.5 * (pnz - 1) as f64;
        let rad = 12.0_f64;
        let diam_lb = 2.0 * rad;
        let dx_m = 0.001_f64;
        let t_in = 300.0_f64;
        let q_w_phys = 100.0_f64; // W/m^2

        let mut sdf = vec![0.0_f32; pn];
        let mut bc_cells = vec![ThermalBcCell::fluid(); pn];
        let mut init_t = vec![t_in as f32; pn];

        for z in 0..pnz {
            for y in 0..pny {
                let r = ((f64::from(y) - cy).powi(2) + (f64::from(z) - cz).powi(2)).sqrt();
                let d_val = (rad - r) as f32;
                for x in 0..pnx {
                    let idx = (x + pnx * (y + pny * z)) as usize;
                    sdf[idx] = d_val;
                    if d_val < 0.0 {
                        bc_cells[idx] = ThermalBcCell::neumann_flux(q_w_phys as f32);
                    } else if x == 0 {
                        bc_cells[idx] = ThermalBcCell::dirichlet(t_in as f32);
                    } else if x + 1 == pnx {
                        bc_cells[idx] = ThermalBcCell::outflow();
                    }
                    init_t[idx] = t_in as f32;
                }
            }
        }
        let u_lb = 0.04_f32;
        let re_pipe = 25.0_f32;
        let nu_lb = f64::from(u_lb) * diam_lb / f64::from(re_pipe);
        let pr = 0.71_f64;
        let alpha_lb = nu_lb / pr;
        let st_air = evaluate_thermo(FluidPreset::AirAtmosphere, t_in, 101_325.0);
        let dt_phys = alpha_lb * dx_m * dx_m / st_air.alpha_m2_s;

        let lbm_cfg = Lbm3dConfig {
            nx: pnx,
            ny: pny,
            nz: pnz,
            u_phys: (f64::from(u_lb) * dx_m / dt_phys) as f32,
            u_lb,
            l_phys: (diam_lb * dx_m) as f32,
            char_length_lb: diam_lb as f32,
            re_override: Some(re_pipe),
            turbulence: TurbulenceModel::None,
            disable_sponges: true,
            precision: StoragePrecision::F32,
            ..Default::default()
        };
        let mut lbm = Lbm3dSolver::new(gpu.clone(), lbm_cfg, &sdf)?;
        // Warm up velocity profile to Hagen-Poiseuille parabola first
        lbm.step_batch(3000, true)?;

        let th_cfg = ThermalConfig {
            nx: pnx,
            ny: pny,
            nz: pnz,
            fluid_preset: FluidPreset::AirAtmosphere,
            t_ref_k: t_in,
            t_env_k: t_in,
            gravity_m_s2: [0.0, 0.0, 0.0],
            alpha_lb_override: Some(alpha_lb),
            dx_phys_m: dx_m,
            dt_phys_s: dt_phys,
            density_mode: ThermalDensityMode::Boussinesq,
            precision: StoragePrecision::F32,
            ..Default::default()
        };
        let mut thermal = ThermalD3Q7Solver::new(&mut lbm, th_cfg, &init_t, &bc_cells)?;
        thermal.step_coupled(&mut lbm, 5000, true)?;

        let t_field = thermal.read_temperature_field()?;
        let m_field = lbm.read_macro_field()?;
        // Evaluate fully developed Nu at x = 96 (x/D = 4.0 >> 0.05 * Re * Pr = 0.89)
        let x_eval = 96_u32;
        let mut u_t_sum = 0.0_f64;
        let mut u_sum = 0.0_f64;
        let mut t_wall_sum = 0.0_f64;
        let mut t_wall_cnt = 0usize;
        let dtdr_wall = q_w_phys * dx_m / st_air.k_w_m_k; // exact radial slope at wall [K/cell]
        for z in 1..(pnz - 1) {
            for y in 1..(pny - 1) {
                let idx = (x_eval + pnx * (y + pny * z)) as usize;
                if sdf[idx] < 0.0 {
                    continue;
                }
                let ux = f64::from(m_field[idx][0]).max(0.0);
                let tf = f64::from(t_field[idx]);
                u_t_sum += ux * tf;
                u_sum += ux;
                // Boundary fluid cells adjacent to wall (0 <= sdf < 1.0): extrapolate exact wall T_w = T_f + sdf * (q_w * dx / k_f)
                if sdf[idx] < 1.0 {
                    t_wall_sum += tf + f64::from(sdf[idx]) * dtdr_wall;
                    t_wall_cnt += 1;
                }
            }
        }
        let t_bulk = u_t_sum / u_sum.max(1.0e-12);
        let t_wall = t_wall_sum / t_wall_cnt.max(1) as f64;
        let nu_pipe =
            (q_w_phys * (diam_lb * dx_m)) / (st_air.k_w_m_k * (t_wall - t_bulk).max(1e-6));
        let nu_ref = 48.0 / 11.0; // 4.3636
        let pipe_err = ((nu_pipe - nu_ref).abs() / nu_ref) * 100.0;
        results.push(ModuleBenchmarkResult {
            module_id: "thermal".to_string(),
            name: "Circular Pipe Constant Heat Flux (qw=const)".to_string(),
            measured: format!("Nu={nu_pipe:.3} (Tw-Tb={:.3} K)", t_wall - t_bulk),
            reference: format!("Nu={nu_ref:.3} (48/11 exact)"),
            rel_error_pct: pipe_err,
            passed: pipe_err < 5.0,
        });
    }

    // 4. Composite 3D CHT Solid Wall (Copper + R_contact + Stainless Steel)
    {
        let (cnx, cny, cnz) = (22_u32, 4_u32, 4_u32);
        let cn = (cnx * cny * cnz) as usize;
        let dx_m = 0.002_f64;
        let cu = SolidMaterial::from_preset(SolidMaterialPreset::CopperC110);
        let ss = SolidMaterial::from_preset(SolidMaterialPreset::StainlessSteel304);
        let k_cu = cu.conductivity(350.0);
        let k_ss = ss.conductivity(350.0);
        let r_contact = 5.0e-3_f64; // m^2 K / W
        let t_hot = 400.0_f64;
        let t_cold = 300.0_f64;

        let sdf = vec![-1.0_f32; cn];
        let mut cells = vec![ChtSolidCell::default(); cn];
        let mut init_t = vec![350.0_f32; cn];
        // x=0: Dirichlet 400 K (body 1), x=1..10: Copper (body 1, 10 cells), x=11..20: Steel (body 2, 10 cells), x=21: Dirichlet 300 K (body 2)
        for z in 0..cnz {
            for y in 0..cny {
                for x in 0..cnx {
                    let idx = (x + cnx * (y + cny * z)) as usize;
                    if x == 0 {
                        cells[idx] = ChtSolidCell::dirichlet_solid(1, k_cu as f32, t_hot as f32);
                        init_t[idx] = t_hot as f32;
                    } else if x == cnx - 1 {
                        cells[idx] = ChtSolidCell::dirichlet_solid(2, k_ss as f32, t_cold as f32);
                        init_t[idx] = t_cold as f32;
                    } else if x <= 10 {
                        cells[idx] = ChtSolidCell::conducting(1, &cu, 350.0, 0.0);
                    } else {
                        cells[idx] = ChtSolidCell::conducting(2, &ss, 350.0, 0.0);
                    }
                }
            }
        }
        let sdf_buf = gpu
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("cht-bench-sdf"),
                contents: bytemuck::cast_slice(&sdf),
                usage: wgpu::BufferUsages::STORAGE,
            });
        let temp_buf = std::sync::Arc::new(gpu.device.create_buffer_init(
            &wgpu::util::BufferInitDescriptor {
                label: Some("cht-bench-temp"),
                contents: bytemuck::cast_slice(&init_t),
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            },
        ));
        let flux_buf = gpu
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("cht-bench-flux"),
                contents: bytemuck::cast_slice(&vec![0.0_f32; cn]),
                usage: wgpu::BufferUsages::STORAGE,
            });
        let cht = ChtSolidSolver::new(
            gpu.clone(),
            ChtConfig {
                nx: cnx,
                ny: cny,
                nz: cnz,
                dx_phys_m: dx_m,
                dt_phys_s: 0.25, // forces stiff Copper automatic sub-stepping!
                r_contact_m2_k_w: r_contact,
                y_periodic: true,
                z_periodic: true,
                enable_radiation: false,
                ..Default::default()
            },
            &sdf_buf,
            temp_buf,
            &flux_buf,
            &cells,
        )?;
        assert!(
            cht.substeps_per_step() >= 2,
            "Copper stiffness must trigger sub-stepping"
        );
        cht.step_standalone(2000, true)?;
        let tf = cht.read_temperature_field()?;
        let t10 = f64::from(tf[10]); // last Copper cell center (x=10)
        let t11 = f64::from(tf[11]); // first Steel cell center (x=11)
                                     // Exact finite-volume total resistance from center x=0 to center x=21:
                                     // 10.5 cells Copper + R_contact + 10.5 cells Steel
        let r_tot = (10.5 * dx_m / k_cu) + r_contact + (10.5 * dx_m / k_ss);
        let q_exact = (t_hot - t_cold) / r_tot;
        let dt_exact_10_11 = q_exact * (0.5 * dx_m / k_cu + r_contact + 0.5 * dx_m / k_ss);
        let dt_sim_10_11 = t10 - t11;
        let cht_err = ((dt_sim_10_11 - dt_exact_10_11).abs() / dt_exact_10_11) * 100.0;
        results.push(ModuleBenchmarkResult {
            module_id: "thermal".to_string(),
            name: "Composite CHT Wall (Cu + R_contact + Steel)".to_string(),
            measured: format!(
                "dT_jump={dt_sim_10_11:.2} K, substeps={}",
                cht.substeps_per_step()
            ),
            reference: format!("dT_jump={dt_exact_10_11:.2} K (<1%)"),
            rel_error_pct: cht_err,
            passed: cht_err < 1.0,
        });
    }

    // 5. Low-Mach Variable-Density Heated Duct (300 K -> 1200 K: 4x density drop & 4x velocity speedup)
    {
        let (dnx, dny, dnz) = (96_u32, 8_u32, 8_u32);
        let dn = (dnx * dny * dnz) as usize;
        let sdf = vec![10.0_f32; dn]; // periodic Y/Z 1D heated channel
        let mut bc_cells = vec![ThermalBcCell::fluid(); dn];
        let t_in = 300.0_f64;
        let t_out_target = 1200.0_f64;
        let u_in_lb = 0.015_f64;
        let dx_m = 0.002_f64;
        let u_in_phys = 1.5_f64;
        let dt_phys = (u_in_lb / u_in_phys) * dx_m;
        let st_in = evaluate_thermo(FluidPreset::AirAtmosphere, t_in, 101_325.0);
        // Heat uniformly over x in [12..60) (48 cells = 0.096 m):
        // Energy balance: rho_in * u_in * cp * (T_out - T_in) = q_vol * L_heat
        let l_heat_m = 48.0 * dx_m;
        let q_vol =
            st_in.density_kg_m3 * u_in_phys * st_in.cp_j_kg_k * (t_out_target - t_in) / l_heat_m;

        for z in 0..dnz {
            for y in 0..dny {
                for x in 0..dnx {
                    let idx = (x + dnx * (y + dny * z)) as usize;
                    if x <= 2 {
                        bc_cells[idx] = ThermalBcCell::dirichlet(t_in as f32);
                    } else if (12..60).contains(&x) {
                        bc_cells[idx] = ThermalBcCell::volumetric_source(q_vol as f32);
                    } else if x >= dnx - 2 {
                        bc_cells[idx] = ThermalBcCell::outflow();
                    }
                }
            }
        }
        let lbm_cfg = Lbm3dConfig {
            nx: dnx,
            ny: dny,
            nz: dnz,
            u_phys: u_in_phys as f32,
            u_lb: u_in_lb as f32,
            l_phys: (f64::from(dny) * dx_m) as f32,
            char_length_lb: dny as f32,
            re_override: Some(20.0),
            y_periodic: true,
            z_periodic: true,
            turbulence: TurbulenceModel::None,
            disable_sponges: false,
            precision: StoragePrecision::F32,
            ..Default::default()
        };
        let mut lbm = Lbm3dSolver::new(gpu.clone(), lbm_cfg, &sdf)?;
        let th_cfg = ThermalConfig {
            nx: dnx,
            ny: dny,
            nz: dnz,
            fluid_preset: FluidPreset::AirAtmosphere,
            t_ref_k: t_in,
            t_env_k: t_in,
            gravity_m_s2: [0.0, 0.0, 0.0],
            alpha_lb_override: Some(0.01),
            dx_phys_m: dx_m,
            dt_phys_s: dt_phys,
            density_mode: ThermalDensityMode::LowMachVariableDensity,
            y_periodic: true,
            z_periodic: true,
            precision: StoragePrecision::F32,
            ..Default::default()
        };
        let mut thermal =
            ThermalD3Q7Solver::new(&mut lbm, th_cfg, &vec![t_in as f32; dn], &bc_cells)?;
        thermal.step_coupled(&mut lbm, 6000, true)?;

        let tf = thermal.read_temperature_field()?;
        let mf = lbm.read_macro_field()?;
        let avg_x = |x: u32| -> (f64, f64) {
            let mut ts = 0.0_f64;
            let mut us = 0.0_f64;
            let mut c = 0usize;
            for z in 0..dnz {
                for y in 0..dny {
                    let i = (x + dnx * (y + dny * z)) as usize;
                    ts += f64::from(tf[i]);
                    us += f64::from(mf[i][0]);
                    c += 1;
                }
            }
            (ts / c as f64, us / c as f64)
        };
        let (t_up, u_up) = avg_x(6);
        let (t_dn, u_dn) = avg_x(76);
        let temp_ratio = t_dn / t_up.max(1.0);
        let vel_ratio = u_dn / u_up.max(1e-6);
        let rho_ratio = t_up / t_dn.max(1.0); // ideal gas rho_dn / rho_up
                                              // Continuity check: (rho_dn * u_dn) / (rho_up * u_up) == 1.0 -> vel_ratio / temp_ratio == 1.0
        let cont_err = ((vel_ratio - temp_ratio).abs() / temp_ratio) * 100.0;
        let t_target_err = ((t_dn - t_out_target).abs() / t_out_target) * 100.0;
        results.push(ModuleBenchmarkResult {
            module_id: "thermal".to_string(),
            name: "Low-Mach Heated Duct (300K -> 1200K, 4x expansion)".to_string(),
            measured: format!("T_out={t_dn:.1} K, rho_rat={rho_ratio:.3}, u_rat={vel_ratio:.3}x"),
            reference: "T=1200 K, rho=0.25x, u=4.00x".to_string(),
            rel_error_pct: cont_err.max(t_target_err),
            passed: cont_err < 5.0 && t_target_err < 5.0 && vel_ratio > 3.7 && rho_ratio < 0.27,
        });
    }

    // 6. Vacuum Radiative Plate Equilibrium (Stefan-Boltzmann q_in = eps * sigma * (T^4 - T_env^4))
    {
        let (rnx, rny, rnz) = (6_u32, 4_u32, 4_u32);
        let rn = (rnx * rny * rnz) as usize;
        let dx_m = 0.002_f64;
        let t_env = 300.0_f64;
        let eps = 0.85_f64;
        let q_surf_target = 1000.0_f64; // W/m^2 per exposed face
                                        // Single-cell-thick plate at x=2 (fluid/vacuum at x=0,1 and x=3,4,5 -> 2 exposed faces per cell!)
                                        // Volumetric heat = 2 * q_surf_target / dx
        let q_vol = 2.0 * q_surf_target / dx_m;
        let mut al = SolidMaterial::from_preset(SolidMaterialPreset::Aluminum6061);
        al.emissivity = eps;

        let mut sdf = vec![1.0_f32; rn];
        let mut cells = vec![ChtSolidCell::default(); rn];
        let mut init_t = vec![t_env as f32; rn];
        for z in 0..rnz {
            for y in 0..rny {
                let idx = (2 + rnx * (y + rny * z)) as usize;
                sdf[idx] = -1.0;
                cells[idx] = ChtSolidCell::conducting(1, &al, 400.0, q_vol);
                init_t[idx] = 380.0;
            }
        }
        let sdf_buf = gpu
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("rad-bench-sdf"),
                contents: bytemuck::cast_slice(&sdf),
                usage: wgpu::BufferUsages::STORAGE,
            });
        let temp_buf = std::sync::Arc::new(gpu.device.create_buffer_init(
            &wgpu::util::BufferInitDescriptor {
                label: Some("rad-bench-temp"),
                contents: bytemuck::cast_slice(&init_t),
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            },
        ));
        let flux_buf = gpu
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("rad-bench-flux"),
                contents: bytemuck::cast_slice(&vec![0.0_f32; rn]),
                usage: wgpu::BufferUsages::STORAGE,
            });
        let cht = ChtSolidSolver::new(
            gpu.clone(),
            ChtConfig {
                nx: rnx,
                ny: rny,
                nz: rnz,
                dx_phys_m: dx_m,
                dt_phys_s: 2.0,
                k_fluid_w_m_k: 0.0,
                t_env_k: t_env,
                enable_radiation: true,
                vacuum_mode: true,
                y_periodic: true,
                z_periodic: true,
                max_substeps: 1024,
                ..Default::default()
            },
            &sdf_buf,
            temp_buf,
            &flux_buf,
            &cells,
        )?;
        // Time constant tau = rho*cp*dx / (2 * 4 * eps * sigma * T^3) ~ 200 s -> run 1200 s (600 steps)
        cht.step_standalone(600, true)?;
        let tf = cht.read_temperature_field()?;
        let t_sim = f64::from(tf[2]);
        let t_eq = vacuum_radiative_equilibrium_k(q_surf_target, eps, t_env);
        let rad_err = ((t_sim - t_eq).abs() / t_eq) * 100.0;
        results.push(ModuleBenchmarkResult {
            module_id: "thermal".to_string(),
            name: "Vacuum Plate Radiative Equilibrium (Stefan-Boltzmann)".to_string(),
            measured: format!("T_eq={t_sim:.2} K"),
            reference: format!("T_eq={t_eq:.2} K (<0.5%)"),
            rel_error_pct: rad_err,
            passed: rad_err < 0.5,
        });
    }

    Ok(results)
}
