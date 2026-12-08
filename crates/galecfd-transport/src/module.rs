//! `TransportModule`: Layer-2 `PhysicsModule` managing lazy passive-scalar transport (`FieldKey::Scalar`),
//! GPU 3D probes (`PointProbe`, `LineRake`, `FluxPlane`), declarative render overlays, and benchmarks.

#[cfg(not(target_arch = "wasm32"))]
use galecfd_gpu::ModuleBenchmarkResult;
use galecfd_gpu::{
    ExecutionPhase, FieldColormapHint, FieldKey, GpuContext, GpuError, ModuleCapabilities,
    OverlayPrimitive, PhysicsModule, SimulationWorld, VisualFieldDesc,
};
use galecfd_lbm::scalar::PassiveScalarState;
use galecfd_project::{FluxPlaneSpec, LineRakeSpec, PassiveScalarConfig, PointProbeSpec};

/// Runtime passive-scalar & 3D probe diagnostics module (`id = "transport"`).
pub struct TransportModule {
    pub scalar_config: PassiveScalarConfig,
    pub point_probe: Option<PointProbeSpec>,
    pub line_rake: Option<LineRakeSpec>,
    pub flux_planes: Vec<FluxPlaneSpec>,
    pub nu_lb: f32,
    pub fan_source_boxes_lb: Vec<([f32; 3], [f32; 3])>,
    scalar_state: Option<PassiveScalarState>,
    active: bool,
}

impl Default for TransportModule {
    fn default() -> Self {
        Self {
            scalar_config: PassiveScalarConfig::default(),
            point_probe: None,
            line_rake: None,
            flux_planes: Vec::new(),
            nu_lb: 0.01,
            fan_source_boxes_lb: Vec::new(),
            scalar_state: None,
            active: false,
        }
    }
}

impl PhysicsModule for TransportModule {
    fn id(&self) -> &'static str {
        "transport"
    }

    fn display_name(&self) -> &'static str {
        "Passive Scalar, Humidity (RH%) & 3D Probes"
    }

    fn phases(&self) -> &'static [ExecutionPhase] {
        &[ExecutionPhase::PostTransport, ExecutionPhase::PostStep]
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
        // Double-buffered f32 scalar field (`2 * 4 * nx * ny * nz`) + uniform buffer
        u64::from(dims[0]) * u64::from(dims[1]) * u64::from(dims[2]) * 8 + 1024
    }

    fn max_buffer_estimate_bytes(&self, dims: [u32; 3]) -> u64 {
        u64::from(dims[0]) * u64::from(dims[1]) * u64::from(dims[2]) * 4
    }

    fn is_active(&self) -> bool {
        self.active
    }

    fn live_vram_bytes(&self) -> u64 {
        self.scalar_state.as_ref().map_or(0, |s| s.vram_bytes())
    }

    fn init_buffers(
        &mut self,
        gpu: &GpuContext,
        world: &mut SimulationWorld,
    ) -> Result<(), GpuError> {
        let [nx, ny, nz] = world.dims;
        let macro_buf = world
            .get(&FieldKey::Macro)
            .ok_or_else(|| {
                GpuError::Validation(
                    "TransportModule requires FieldKey::Macro registered in SimulationWorld".into(),
                )
            })?
            .buffer
            .clone();
        let sdf_buf = world
            .get(&FieldKey::Sdf)
            .ok_or_else(|| {
                GpuError::Validation(
                    "TransportModule requires FieldKey::Sdf registered in SimulationWorld".into(),
                )
            })?
            .buffer
            .clone();
        let state = PassiveScalarState::new(
            gpu,
            nx,
            ny,
            nz,
            macro_buf.as_ref(),
            sdf_buf.as_ref(),
            &self.scalar_config,
            &self.fan_source_boxes_lb,
            self.nu_lb,
        )?;
        let n = world.n_cells();
        world.register_field(
            FieldKey::Scalar,
            state.active_buffer_arc(),
            (n * 4) as u64,
            n,
            "PassiveScalar",
        );
        self.scalar_state = Some(state);
        self.active = true;
        Ok(())
    }

    fn release_buffers(&mut self, world: &mut SimulationWorld) {
        self.scalar_state = None;
        self.active = false;
        world.release_field(&FieldKey::Scalar);
    }

    fn execute_phase(
        &mut self,
        phase: ExecutionPhase,
        _gpu: &GpuContext,
        world: &mut SimulationWorld,
        encoder: &mut wgpu::CommandEncoder,
    ) -> Result<(), GpuError> {
        if phase == ExecutionPhase::PostTransport {
            if let Some(ps) = &mut self.scalar_state {
                let [nx, ny, nz] = world.dims;
                ps.step_in_encoder(encoder, nx, ny, nz);
                let n = world.n_cells();
                world.register_field(
                    FieldKey::Scalar,
                    ps.active_buffer_arc(),
                    (n * 4) as u64,
                    n,
                    "PassiveScalar",
                );
            }
        }
        Ok(())
    }

    fn visual_fields(&self) -> Vec<VisualFieldDesc> {
        if !self.active {
            return Vec::new();
        }
        vec![VisualFieldDesc {
            id: "passive_scalar".to_string(),
            label: "Passive Scalar / Smoke".to_string(),
            units: "c [0..1]".to_string(),
            field_key: FieldKey::Scalar,
            min_value: 0.0,
            max_value: 1.0,
            colormap: FieldColormapHint::Viridis,
        }]
    }

    fn overlays(&self) -> Vec<OverlayPrimitive> {
        let mut out = Vec::new();
        if let Some(pt) = &self.point_probe {
            out.push(OverlayPrimitive::PointMarker {
                pos_norm: pt.pos_norm,
                radius_norm: 0.025,
                color_rgba: [0.25, 0.90, 1.0, 0.95],
            });
        }
        if let Some(rk) = &self.line_rake {
            out.push(OverlayPrimitive::LineSegment {
                start_norm: rk.start_norm,
                end_norm: rk.end_norm,
                color_rgba: [1.0, 0.82, 0.25, 0.95],
            });
        }
        for fp in &self.flux_planes {
            out.push(OverlayPrimitive::PlaneQuad {
                center_norm: fp.center_norm,
                normal: fp.normal,
                span_u: fp.span_u,
                span_v: fp.span_v,
                color_rgba: [0.35, 0.72, 1.0, 0.75],
            });
        }
        out
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn validation_benchmarks(
        &self,
        gpu: &GpuContext,
    ) -> Result<Vec<ModuleBenchmarkResult>, GpuError> {
        use galecfd_lbm::{Lbm3dConfig, Lbm3dSolver, ProbeEvalRequest, ProbeEvaluator};
        use galecfd_project::{
            DuctBoundaryConfig, DuctInletMode, DuctOutletMode, ScalarSourceMode, StoragePrecision,
            TurbulenceModel,
        };

        let mut results = Vec::new();
        let (nx, ny, nz) = (64_u32, 24_u32, 24_u32);
        let mut sdf = vec![0.0_f32; (nx * ny * nz) as usize];
        for z in 0..nz {
            for y in 0..ny {
                let is_wall = y == 0 || y + 1 == ny || z == 0 || z + 1 == nz;
                let dy = (y.min(ny - 1 - y)) as f32;
                let dz = (z.min(nz - 1 - z)) as f32;
                let val = if is_wall { -1.0 } else { dy.min(dz) };
                for x in 0..nx {
                    sdf[((z * ny + y) * nx + x) as usize] = val;
                }
            }
        }
        let target_mdot = 0.05_f64;
        let cfg = Lbm3dConfig {
            nx,
            ny,
            nz,
            u_phys: 4.0,
            l_phys: 0.11,
            u_lb: 0.05,
            char_length_lb: (ny - 2) as f32,
            re_override: Some(250.0),
            turbulence: TurbulenceModel::None,
            disable_sponges: true,
            precision: StoragePrecision::F32,
            duct_bc: DuctBoundaryConfig {
                inlet: DuctInletMode::MassFlow {
                    mass_flow_kg_s: target_mdot,
                },
                outlet: DuctOutletMode::Pressure {
                    gauge_pressure_pa: 0.0,
                },
                ..Default::default()
            },
            passive_scalar: PassiveScalarConfig {
                enabled: true,
                schmidt_number: 0.71,
                source_mode: ScalarSourceMode::InletTopHalf,
                ambient_rh_pct: 30.0,
                source_rh_pct: 90.0,
            },
            ..Default::default()
        };
        let mut solver = Lbm3dSolver::new(gpu.clone(), cfg, &sdf)?;
        solver.step_batch(3500, true)?;

        // FluxPlane mass conservation
        let mut eval = ProbeEvaluator::new(gpu);
        let planes = vec![
            FluxPlaneSpec {
                name: "x=0.25".into(),
                center_norm: [0.25, 0.5, 0.5],
                normal: [1.0, 0.0, 0.0],
                span_u: 1.0,
                span_v: 1.0,
            },
            FluxPlaneSpec {
                name: "x=0.75".into(),
                center_norm: [0.75, 0.5, 0.5],
                normal: [1.0, 0.0, 0.0],
                span_u: 1.0,
                span_v: 1.0,
            },
        ];
        let res = eval.eval_batch_blocking(
            &solver,
            &ProbeEvalRequest {
                point: None,
                rake: None,
                flux_planes: planes,
            },
        )?;
        let m0 = res.flux_planes[0].mass_flow_kg_s;
        let m1 = res.flux_planes[1].mass_flow_kg_s;
        let err0 = ((m0 - target_mdot).abs() / target_mdot) * 100.0;
        let err1 = ((m1 - target_mdot).abs() / target_mdot) * 100.0;
        let max_err = err0.max(err1);
        results.push(ModuleBenchmarkResult {
            module_id: self.id().to_string(),
            name: "FluxPlane Mass Conservation (m_dot=0.05 kg/s)".to_string(),
            measured: format!("m0={m0:.5}, m1={m1:.5} kg/s"),
            reference: format!("target={target_mdot:.5} kg/s"),
            rel_error_pct: max_err,
            passed: max_err < 1.0,
        });

        // Scalar TVD boundedness & top/bottom separation
        let sc = solver.read_scalar_field()?;
        let (mut c_min, mut c_max) = (f32::INFINITY, f32::NEG_INFINITY);
        for (i, &c) in sc.iter().enumerate() {
            if sdf[i] >= 0.0 {
                c_min = c_min.min(c);
                c_max = c_max.max(c);
            }
        }
        let top = sc[(((nz / 2) * ny + (ny * 3 / 4)) * nx + (nx / 2)) as usize];
        let bot = sc[(((nz / 2) * ny + (ny / 4)) * nx + (nx / 2)) as usize];
        results.push(ModuleBenchmarkResult {
            module_id: self.id().to_string(),
            name: "TVD Passive Scalar Boundedness [0, 1]".to_string(),
            measured: format!("c=[{c_min:.3},{c_max:.3}], top={top:.3}, bot={bot:.3}"),
            reference: "c in [0,1], top>0.75, bot<0.25".to_string(),
            rel_error_pct: 0.0,
            passed: c_min >= 0.0 && c_max <= 1.0 && top > 0.75 && bot < 0.25,
        });
        Ok(results)
    }
}
