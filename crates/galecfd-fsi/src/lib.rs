//! `galecfd-fsi`: Stage 7 (`v1.7`) Layer-2 Supercomputing GPU Engine, 1-Way FSI, Free 6-DoF & Urban/HVAC crate.

pub mod dynamic_amr;
pub mod module;
pub mod multi_gpu;
pub mod rigid_body_6dof;
pub mod sparse_bricks;
pub mod urban_hvac;

pub use dynamic_amr::{AmrConservationReport, DynamicAmrTree, GpuAmrTransfer};
pub use module::FsiModule;
#[cfg(not(target_arch = "wasm32"))]
pub use multi_gpu::discover_gpu_adapters;
pub use multi_gpu::{
    partition_x_axis, DomainSlab, MultiGpuAdapterInfo, MultiGpuCoordinator, MultiGpuProfile,
};
pub use rigid_body_6dof::{exact_nonlinear_pendulum_period, RigidBody6Dof, RigidBodyConstraint};
pub use sparse_bricks::{
    run_dense_reference_d3q19, GpuSparseBrickLbm, SparseBrickConfig, SparseBrickStats, BRICK_CELLS,
    BRICK_SIDE,
};
pub use urban_hvac::{
    classify_lawson_comfort, compute_fanger_pmv_ppd, AblProfile, FangerInputs, FangerResult,
    GpuAgeOfAirSolver, LawsonComfort, VON_KARMAN,
};

#[cfg(test)]
mod edge_case_tests {
    use super::*;
    use glam::DVec3;

    #[test]
    fn fsi_extreme_edge_cases_never_panic_or_nan() {
        // Zero/huge dt, zero mass, zero inertia clamped safely
        let mut b = RigidBody6Dof::new_principal(0.0, [0.0, -1.0, 0.0], [0.0, -9.81, 0.0]);
        b.step_rk4(0.0, |_, _, _, _| (DVec3::ZERO, DVec3::ZERO));
        b.step_rk4(-1.0, |_, _, _, _| (DVec3::ZERO, DVec3::ZERO));
        b.step_rk4(f64::NAN, |_, _, _, _| (DVec3::ZERO, DVec3::ZERO));
        assert!(b.position_m.is_finite() && b.orientation.is_finite());

        // Extreme Fanger PMV climates (-20 C arctic, +50 C desert, 0% / 100% RH, 0 m/s wind)
        for &(ta, rh, vel, clo) in &[
            (-20.0, 0.0, 0.0, 0.0),
            (50.0, 100.0, 5.0, 2.5),
            (22.0, 50.0, 0.1, 0.7),
        ] {
            let r = compute_fanger_pmv_ppd(FangerInputs {
                met: 1.0,
                wme: 0.0,
                clo,
                ta_c: ta,
                tr_c: ta,
                vel_ms: vel,
                rh_pct: rh,
            });
            assert!(
                r.pmv.is_finite() && r.ppd_pct.is_finite() && (5.0..=100.0).contains(&r.ppd_pct)
            );
        }

        // Extreme ABL roughness & Lawson speedup
        let abl = AblProfile {
            u_ref_ms: 0.0,
            z_ref_m: 0.0,
            z0_m: 0.0,
        };
        assert!(abl.velocity_at_height(-5.0).is_finite());
        assert!(abl.turbulence_intensity(10.0).is_finite());
        let (u5, _) = classify_lawson_comfort(-1.0, 0.0, 0.0);
        assert!(u5.is_finite());

        // Degenerate 1x1 AMR tree
        let mut t = DynamicAmrTree::new(0, 0, 99, 0.0, 1.0);
        t.adapt_and_enforce_2to1(&[10.0]);
        assert!(t.is_2to1_balanced());
    }
}
