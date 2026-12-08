//! `InternalFlowModule`: Layer-2 `PhysicsModule` for multi-fan P–Q arrays, porous Darcy–Forchheimer
//! zones, duct boundary conditions, declarative 3D overlays, and owned validation benchmarks.

use galecfd_fans::{FanPort, FanPortRole};
#[cfg(not(target_arch = "wasm32"))]
use galecfd_gpu::ModuleBenchmarkResult;
use galecfd_gpu::{
    ExecutionPhase, GpuContext, GpuError, ModuleCapabilities, OverlayPrimitive, PhysicsModule,
    SimulationWorld,
};
use galecfd_project::{DuctBoundaryConfig, MultiZoneUniform, PorousZone};

/// Runtime internal-flow & porous-media module (`id = "internal"`).
#[derive(Clone, Debug, Default)]
pub struct InternalFlowModule {
    pub ports: Vec<FanPort>,
    pub porous_zones: Vec<PorousZone>,
    pub duct_bc: DuctBoundaryConfig,
    active: bool,
    live_vram: u64,
}

impl InternalFlowModule {
    #[must_use]
    pub fn new(
        ports: Vec<FanPort>,
        porous_zones: Vec<PorousZone>,
        duct_bc: DuctBoundaryConfig,
    ) -> Self {
        Self {
            ports,
            porous_zones,
            duct_bc,
            active: false,
            live_vram: 0,
        }
    }
}

impl PhysicsModule for InternalFlowModule {
    fn id(&self) -> &'static str {
        "internal"
    }

    fn display_name(&self) -> &'static str {
        "Internal Fans, Porous Media & Duct BCs"
    }

    fn phases(&self) -> &'static [ExecutionPhase] {
        &[ExecutionPhase::PreCollide, ExecutionPhase::PostStep]
    }

    fn capabilities(&self) -> ModuleCapabilities {
        ModuleCapabilities {
            supports_nested: true,
            supports_packed_f16: false,
            supports_webgpu: true,
            supports_2d: false,
        }
    }

    fn vram_estimate_bytes(&self, _dims: [u32; 3]) -> u64 {
        // Compact uniform descriptors only (MultiZoneUniform + FanPortsUniform): < 4 KiB
        (std::mem::size_of::<MultiZoneUniform>() + 1024) as u64
    }

    fn is_active(&self) -> bool {
        self.active
    }

    fn live_vram_bytes(&self) -> u64 {
        if self.active {
            self.live_vram
        } else {
            0
        }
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

    fn overlays(&self) -> Vec<OverlayPrimitive> {
        let mut out = Vec::new();
        for fp in &self.ports {
            if !fp.enabled {
                continue;
            }
            let color = match fp.role {
                FanPortRole::Intake => [0.20, 0.85, 0.45, 0.85],
                FanPortRole::Exhaust => [0.95, 0.45, 0.25, 0.85],
            };
            out.push(OverlayPrimitive::DiskArrow {
                center_norm: fp.center_norm,
                normal: fp.axis.unit_vec(),
                radius_norm: 0.08,
                color_rgba: color,
            });
        }
        for pz in &self.porous_zones {
            if !pz.enabled {
                continue;
            }
            out.push(OverlayPrimitive::WireBox {
                min_norm: [
                    (pz.center_norm[0] - pz.half_extents_norm[0]).clamp(0.0, 1.0),
                    (pz.center_norm[1] - pz.half_extents_norm[1]).clamp(0.0, 1.0),
                    (pz.center_norm[2] - pz.half_extents_norm[2]).clamp(0.0, 1.0),
                ],
                max_norm: [
                    (pz.center_norm[0] + pz.half_extents_norm[0]).clamp(0.0, 1.0),
                    (pz.center_norm[1] + pz.half_extents_norm[1]).clamp(0.0, 1.0),
                    (pz.center_norm[2] + pz.half_extents_norm[2]).clamp(0.0, 1.0),
                ],
                color_rgba: [0.95, 0.78, 0.20, 0.75],
            });
        }
        out
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn validation_benchmarks(
        &self,
        gpu: &GpuContext,
    ) -> Result<Vec<ModuleBenchmarkResult>, GpuError> {
        use galecfd_atmosphere::SolarActivity;
        use galecfd_fans::{find_fan_preset, DomainWallMode, FlowAxis, InternalFlowConfig};
        use galecfd_fluids::{FluidPreset, FluidSpec};
        use galecfd_lbm::{Lbm3dConfig, Lbm3dSolver};
        use galecfd_project::{
            analytical_darcy_forchheimer_dp, PorousPreset, PorousShape, SimulationMode,
            StoragePrecision, TurbulenceModel,
        };

        let mut results = Vec::new();

        // Benchmark A: Darcy-Forchheimer linear regime analytical pressure drop (exact 20-cell slab)
        let (nx, ny, nz) = (64_u32, 12_u32, 12_u32);
        let sdf = vec![10.0_f32; (nx * ny * nz) as usize];
        let slab_len_cells = 20.0_f64;
        let dx_m = 0.001_f64;
        let len_m = slab_len_cells * dx_m;
        let mut pz = PorousZone::from_preset(PorousPreset::Custom);
        pz.shape = PorousShape::Box;
        pz.center_lb_override = Some([31.5, 5.5, 5.5]);
        pz.half_extents_lb_override = Some([9.99, 6.0, 6.0]);
        pz.viscous_d = [1.5e7; 3];
        pz.inertial_f = [0.0; 3];
        let cfg = Lbm3dConfig {
            nx,
            ny,
            nz,
            u_phys: 1.0,
            l_phys: len_m as f32,
            u_lb: 0.02,
            char_length_lb: slab_len_cells as f32,
            y_periodic: true,
            z_periodic: true,
            turbulence: TurbulenceModel::None,
            disable_sponges: true,
            precision: StoragePrecision::F32,
            porous_zones: vec![pz],
            ..Default::default()
        };
        let mut solver = Lbm3dSolver::new(gpu.clone(), cfg.clone(), &sdf)?;
        solver.step_batch(2000, true)?;
        let u_scale = f64::from(cfg.u_phys) / f64::from(cfg.u_lb);
        let c_p = cfg.fluid.density_kg_m3 * u_scale * u_scale;
        let (mut dp_sum, mut u_sum) = (0.0_f64, 0.0_f64);
        for _ in 0..8 {
            solver.step_batch(56, true)?;
            let m = solver.read_macro_field()?;
            let mean_comp = |xs: std::ops::Range<u32>, comp: usize| -> f64 {
                let mut sum = 0.0_f64;
                let mut cnt = 0usize;
                for z in 0..nz {
                    for y in 0..ny {
                        for x in xs.clone() {
                            sum += f64::from(m[((z * ny + y) * nx + x) as usize][comp]);
                            cnt += 1;
                        }
                    }
                }
                sum / cnt.max(1) as f64
            };
            dp_sum += ((mean_comp(8..14, 3) - mean_comp(50..56, 3)) / 3.0) * c_p;
            u_sum += mean_comp(22..42, 0) * u_scale;
        }
        let dp_sim = dp_sum / 8.0;
        let u_slab = u_sum / 8.0;
        let dp_theory = analytical_darcy_forchheimer_dp(
            cfg.fluid.dynamic_viscosity_pa_s,
            cfg.fluid.density_kg_m3,
            1.5e7,
            0.0,
            u_slab,
            len_m,
        );
        let rel_err = ((dp_sim - dp_theory).abs() / dp_theory.max(1e-6)) * 100.0;
        results.push(ModuleBenchmarkResult {
            module_id: self.id().to_string(),
            name: "Darcy Linear Porous Slab (F32)".to_string(),
            measured: format!("dP={dp_sim:.2} Pa"),
            reference: format!("dP={dp_theory:.2} Pa"),
            rel_error_pct: rel_err,
            passed: rel_err < 1.0,
        });

        // Benchmark B: Water density P-Q scaling check with dual Intake/Exhaust fans
        let water = FluidSpec::from_preset(FluidPreset::Water, 0.0, SolarActivity::Nominal, 20.0);
        let fan = find_fan_preset("4028").unwrap_or_else(|| FanPort::default_blower_5015().fan);
        let ratio = water.density_kg_m3 / 1.225;
        let dp_water = fan.pressure_at_flow_pa_density(0.0, 100.0, water.density_kg_m3);
        let dp_air = fan.pressure_at_flow_pa(0.0, 100.0);
        let scale_err = (((dp_water / dp_air) - ratio).abs() / ratio) * 100.0;
        let mut p_in = FanPort::new(fan.clone(), [0.10, 0.5, 0.5], FlowAxis::PosX, 100.0);
        p_in.role = FanPortRole::Intake;
        let mut p_ex = FanPort::new(fan, [0.90, 0.5, 0.5], FlowAxis::PosX, 100.0);
        p_ex.role = FanPortRole::Exhaust;
        let mut sdf_box = vec![10.0_f32; (48 * 24 * 24) as usize];
        for z in 0..24_u32 {
            for y in 0..24_u32 {
                for x in 0..48_u32 {
                    if y == 0 || y == 23 || z == 0 || z == 23 {
                        sdf_box[((z * 24 + y) * 48 + x) as usize] = -1.0;
                    }
                }
            }
        }
        let cfg_w = Lbm3dConfig {
            nx: 48,
            ny: 24,
            nz: 24,
            u_phys: 6.0,
            l_phys: 0.04,
            u_lb: 0.04,
            char_length_lb: 20.0,
            turbulence: TurbulenceModel::Wale,
            simulation_mode: SimulationMode::InternalFlow,
            internal_flow: InternalFlowConfig {
                face_modes: [
                    DomainWallMode::AmbientOutlet,
                    DomainWallMode::AmbientOutlet,
                    DomainWallMode::NoSlip,
                    DomainWallMode::NoSlip,
                    DomainWallMode::NoSlip,
                    DomainWallMode::NoSlip,
                ],
                ports: vec![p_in, p_ex],
                dx_phys_override: Some(0.002),
                pq_relaxation: 0.35,
            },
            fluid: water,
            ..Default::default()
        };
        let mut s_w = Lbm3dSolver::new(gpu.clone(), cfg_w, &sdf_box)?;
        let (_forces, telem) = s_w.step_and_update_internal_flow(300)?;
        let stats = s_w.read_stats(&sdf_box)?;
        results.push(ModuleBenchmarkResult {
            module_id: self.id().to_string(),
            name: "Water Dual Intake/Exhaust Density Scaling".to_string(),
            measured: format!(
                "Q={:.2} CFM, scale={:.1}x, bad={}",
                telem.flow_cfm,
                dp_water / dp_air,
                stats.bad_cells
            ),
            reference: format!("scale={ratio:.1}x, Q>0, bad=0"),
            rel_error_pct: scale_err,
            passed: scale_err < 0.1 && stats.bad_cells == 0 && telem.flow_cfm > 0.0,
        });

        Ok(results)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use galecfd_fans::{FanPort, FlowAxis};
    use galecfd_project::PorousPreset;

    #[test]
    fn internal_module_lazy_lifecycle_and_overlays() {
        let mut p = FanPort::default_blower_5015();
        p.axis = FlowAxis::PosX;
        let pz = PorousZone::from_preset(PorousPreset::Custom);
        let mut module = InternalFlowModule::new(vec![p], vec![pz], DuctBoundaryConfig::default());

        assert_eq!(module.id(), "internal");
        assert!(!module.is_active());
        assert_eq!(module.live_vram_bytes(), 0);
        assert!(module.vram_estimate_bytes([64, 32, 32]) > 0);
        let overlays = module.overlays();
        assert_eq!(overlays.len(), 2);

        let Ok(gpu) = GpuContext::new_headless_blocking() else {
            return;
        };
        let mut world = SimulationWorld::new(32, 16, 16, 0.01, 1e-4);
        module.init_buffers(&gpu, &mut world).expect("init");
        assert!(module.is_active());
        assert!(module.live_vram_bytes() > 0);

        module.release_buffers(&mut world);
        assert!(!module.is_active());
        assert_eq!(module.live_vram_bytes(), 0);
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn internal_module_owned_benchmarks_pass() {
        let Ok(gpu) = GpuContext::new_headless_blocking() else {
            return;
        };
        let module = InternalFlowModule::default();
        let results = module
            .validation_benchmarks(&gpu)
            .expect("internal benchmarks run");
        assert_eq!(results.len(), 2);
        for r in &results {
            assert!(
                r.passed,
                "Internal benchmark '{}' failed: measured={}, ref={}, err={:.2}%",
                r.name, r.measured, r.reference, r.rel_error_pct
            );
        }
    }
}
