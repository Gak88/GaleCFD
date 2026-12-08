//! GaleCFD Layer-2 transport & diagnostics module (`TransportModule`, GPU probes, passive scalar).

pub mod module;

pub use galecfd_lbm::probes::{
    FluxPlaneReading, FluxPlaneSpec, LineRakePoint, LineRakeReading, LineRakeSpec,
    PointProbeReading, PointProbeSpec, ProbeEvalRequest, ProbeEvalResults, ProbeEvaluator,
};
pub use galecfd_lbm::scalar::{PassiveScalarConfig, PassiveScalarState, ScalarSourceMode};
pub use module::TransportModule;

#[cfg(all(test, not(target_arch = "wasm32")))]
mod tests {
    use super::*;
    use galecfd_gpu::{FieldKey, GpuContext, PhysicsModule, SimulationWorld};
    use galecfd_lbm::{Lbm3dConfig, Lbm3dSolver};

    #[test]
    fn transport_module_lazy_vram_alloc_and_100pct_release() {
        let gpu = GpuContext::new_headless_blocking().expect("GPU");
        let (nx, ny, nz) = (32_u32, 16_u32, 16_u32);
        let sdf = vec![10.0_f32; (nx * ny * nz) as usize];
        let cfg = Lbm3dConfig {
            nx,
            ny,
            nz,
            ..Default::default()
        };
        let solver = Lbm3dSolver::new(gpu.clone(), cfg, &sdf).expect("solver");
        let mut world = SimulationWorld::new(nx, ny, nz, 0.01, 1e-4);
        solver.sync_world(&mut world);

        let mut tm = TransportModule::default();
        assert!(!tm.is_active());
        assert_eq!(tm.live_vram_bytes(), 0);
        assert!(!world.contains(&FieldKey::Scalar));

        tm.init_buffers(&gpu, &mut world).expect("init transport");
        assert!(tm.is_active());
        assert!(tm.live_vram_bytes() >= u64::from(nx * ny * nz) * 8);
        assert!(world.contains(&FieldKey::Scalar));
        assert_eq!(tm.visual_fields().len(), 1);

        // Release frees 100% of module VRAM and unregisters FieldKey::Scalar
        tm.release_buffers(&mut world);
        assert!(!tm.is_active());
        assert_eq!(tm.live_vram_bytes(), 0);
        assert!(!world.contains(&FieldKey::Scalar));
        assert!(tm.visual_fields().is_empty());
    }

    #[test]
    fn transport_module_owned_validation_benchmarks_pass() {
        let gpu = GpuContext::new_headless_blocking().expect("GPU");
        let tm = TransportModule::default();
        let results = tm.validation_benchmarks(&gpu).expect("benchmarks");
        assert_eq!(results.len(), 2);
        for r in &results {
            assert!(r.passed, "Benchmark `{}` failed: {}", r.name, r.measured);
        }
    }
}
