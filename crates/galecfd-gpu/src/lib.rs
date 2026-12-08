//! GaleCFD Layer-1 GPU foundation: `GpuContext`, `SimulationWorld`, `PhysicsModule`,
//! 6-phase deterministic `PhaseScheduler`, pre-flight VRAM checks, and WGSL hook composer.

pub mod context;
pub mod diagnostics;
pub mod module;
pub mod scheduler;
pub mod wgsl_composer;
pub mod world;

pub use context::{
    lower_grid_preset, preflight_check_with_limits, GpuContext, GpuError, PreFlightCheck,
};
pub use module::{ExecutionPhase, ModuleBenchmarkResult, ModuleCapabilities, PhysicsModule};
pub use scheduler::PhaseScheduler;
pub use wgsl_composer::{HookMask, PipelineCache, PipelineKey, WgslComposer};
pub use world::{
    FieldColormapHint, FieldEntry, FieldKey, OverlayPrimitive, SimulationWorld, VisualFieldDesc,
};

#[cfg(test)]
mod tests {
    use super::*;
    use galecfd_project::GridPreset;

    struct DummyMod {
        id: &'static str,
        deps: &'static [&'static str],
        active: bool,
        vram: u64,
        log: std::sync::Arc<std::sync::Mutex<Vec<(&'static str, ExecutionPhase)>>>,
    }

    impl PhysicsModule for DummyMod {
        fn id(&self) -> &'static str {
            self.id
        }
        fn display_name(&self) -> &'static str {
            self.id
        }
        fn depends_on(&self) -> &'static [&'static str] {
            self.deps
        }
        fn phases(&self) -> &'static [ExecutionPhase] {
            &[ExecutionPhase::PreCollide, ExecutionPhase::PostTransport]
        }
        fn vram_estimate_bytes(&self, dims: [u32; 3]) -> u64 {
            u64::from(dims[0]) * u64::from(dims[1]) * u64::from(dims[2]) * 4
        }
        fn is_active(&self) -> bool {
            self.active
        }
        fn live_vram_bytes(&self) -> u64 {
            if self.active {
                self.vram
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
            self.vram = self.vram_estimate_bytes(world.dims);
            Ok(())
        }
        fn release_buffers(&mut self, _world: &mut SimulationWorld) {
            self.active = false;
            self.vram = 0;
        }
        fn execute_phase(
            &mut self,
            phase: ExecutionPhase,
            _gpu: &GpuContext,
            _world: &mut SimulationWorld,
            _encoder: &mut wgpu::CommandEncoder,
        ) -> Result<(), GpuError> {
            self.log.lock().unwrap().push((self.id, phase));
            Ok(())
        }
    }

    #[test]
    fn scheduler_topological_order_is_insertion_order_independent_and_detects_cycles() {
        let log_a = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
        let mut s1 = PhaseScheduler::new();
        s1.register(Box::new(DummyMod {
            id: "multiphase",
            deps: &["thermal"],
            active: false,
            vram: 0,
            log: log_a.clone(),
        }));
        s1.register(Box::new(DummyMod {
            id: "thermal",
            deps: &["core"],
            active: false,
            vram: 0,
            log: log_a.clone(),
        }));
        s1.register(Box::new(DummyMod {
            id: "internal",
            deps: &["core"],
            active: false,
            vram: 0,
            log: log_a.clone(),
        }));
        s1.register(Box::new(DummyMod {
            id: "core",
            deps: &[],
            active: false,
            vram: 0,
            log: log_a.clone(),
        }));
        let order1 = s1.execution_order_ids().expect("dag order 1");

        // Register in reverse order -> identical deterministic execution order
        let mut s2 = PhaseScheduler::new();
        s2.register(Box::new(DummyMod {
            id: "core",
            deps: &[],
            active: false,
            vram: 0,
            log: log_a.clone(),
        }));
        s2.register(Box::new(DummyMod {
            id: "internal",
            deps: &["core"],
            active: false,
            vram: 0,
            log: log_a.clone(),
        }));
        s2.register(Box::new(DummyMod {
            id: "thermal",
            deps: &["core"],
            active: false,
            vram: 0,
            log: log_a.clone(),
        }));
        s2.register(Box::new(DummyMod {
            id: "multiphase",
            deps: &["thermal"],
            active: false,
            vram: 0,
            log: log_a.clone(),
        }));
        let order2 = s2.execution_order_ids().expect("dag order 2");
        assert_eq!(order1, order2);
        assert_eq!(order1, vec!["core", "internal", "thermal", "multiphase"]);

        // Cycle detection
        let mut cyc = PhaseScheduler::new();
        cyc.register(Box::new(DummyMod {
            id: "a",
            deps: &["b"],
            active: false,
            vram: 0,
            log: log_a.clone(),
        }));
        cyc.register(Box::new(DummyMod {
            id: "b",
            deps: &["a"],
            active: false,
            vram: 0,
            log: log_a,
        }));
        assert!(cyc.rebuild_schedule().is_err());
    }

    #[test]
    fn wgsl_composer_preserves_enable_f16_and_expands_hooks() {
        let mut comp = WgslComposer::new();
        comp.insert_hook("COLLIDE_EXTRA", "    force_y += buoyancy_y;");
        let tmpl = "enable f16;\n// header\nfn collide() {\n    // @HOOK:COLLIDE_EXTRA\n    // @HOOK:UNUSED\n}\n";
        let wgsl = comp.compose(tmpl, HookMask::NONE.with(HookMask::BUOYANCY));
        assert!(wgsl.starts_with("enable f16;\n"));
        assert!(wgsl.contains("const HOOK_BUOYANCY: bool = true;"));
        assert!(wgsl.contains("const HOOK_POROUS: bool = false;"));
        assert!(wgsl.contains("force_y += buoyancy_y;"));
        assert!(!wgsl.contains("@HOOK:"));
    }

    #[test]
    fn preflight_vram_check_suggests_lower_grid_when_over_budget() {
        let ok = preflight_check_with_limits(
            GridPreset::Default,
            200_000_000,
            100_000_000,
            100_000_000,
            500_000_000,
            1_000_000_000,
        );
        assert!(ok.fits);
        assert_eq!(ok.suggested_grid, None);

        let too_big = preflight_check_with_limits(
            GridPreset::High,
            700_000_000,
            400_000_000,
            400_000_000,
            500_000_000,
            1_000_000_000,
        );
        assert!(!too_big.fits);
        assert_eq!(too_big.suggested_grid, Some(GridPreset::Default));
        assert!(too_big.reason.is_some());

        let bind_overflow = preflight_check_with_limits(
            GridPreset::Ultra,
            0,
            600_000_000,
            600_000_000,
            500_000_000,
            4_000_000_000,
        );
        assert!(!bind_overflow.fits);
        assert_eq!(bind_overflow.suggested_grid, Some(GridPreset::High));
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn gpu_world_lazy_force_field_alloc_and_release() {
        let gpu = GpuContext::new_headless_blocking().expect("GPU");
        let mut world = SimulationWorld::new(32, 16, 16, 0.01, 1.0e-4);
        assert_eq!(world.total_vram_bytes(), 0);
        assert!(!world.contains(&FieldKey::Force));

        world.ensure_force_field(&gpu).expect("alloc ForceField");
        assert!(world.contains(&FieldKey::Force));
        assert_eq!(world.total_vram_bytes(), 32 * 16 * 16 * 16);

        assert!(world.release_force_field());
        assert_eq!(world.total_vram_bytes(), 0);
        assert!(!world.contains(&FieldKey::Force));
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn probe_shader_f16_support() {
        let gpu = GpuContext::new_headless_blocking().expect("GPU");
        if gpu.has_shader_f16 {
            let src = "enable f16;\n@group(0) @binding(0) var<storage, read_write> buf: array<f16>;\n@compute @workgroup_size(64,1,1) fn main(@builtin(global_invocation_id) gid: vec3<u32>) { let x = f32(buf[gid.x]); buf[gid.x] = f16(x + 1.0); }\n";
            let _sm = gpu
                .device
                .create_shader_module(wgpu::ShaderModuleDescriptor {
                    label: Some("f16-probe"),
                    source: wgpu::ShaderSource::Wgsl(src.into()),
                });
        }
    }
}
