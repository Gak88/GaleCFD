//! GaleCFD Layer-2 rotors, propellers, turbomachinery & moving bodies module (`v1.5`):
//! - BEMT Actuator Disk & 2–6 blade Actuator Line (`rotors`, `shaders/actuator_rotor.wgsl`)
//! - Rotating Wall (Magnus / spinning wheels), MRF Coriolis+centrifugal (`sliding_mesh`, `shaders/mrf_lbm.wgsl`)
//! - GPU Unsteady Sliding Mesh rotating 3D impeller SDFs (`sliding_mesh`, `shaders/sliding_interp.wgsl`)
//! - Prescribed Rigid-Body Moving Solid IBM with conservative refill (`ibm_moving`, `shaders/moving_solid.wgsl`)

pub mod ibm_moving;
pub mod module;
pub mod rotors;
pub mod sliding_mesh;

pub use ibm_moving::{
    dynamic_stall_loop_area, GpuMovingSolidSolver, MovingBodyForceSample, MovingSolidConfig,
    PrescribedMotion, RigidPose,
};
pub use module::RotorsModule;
pub use rotors::{
    froude_far_wake_velocity, froude_ideal_efficiency, ActuatorRotorConfig, GpuActuatorRotor,
    RotorModel, RotorTelemetry,
};
pub use sliding_mesh::{GpuMrfSolver, GpuSlidingMeshSolver, MrfConfig, MrfMode, SlidingMeshConfig};

#[cfg(test)]
mod edge_case_tests {
    use super::*;

    #[test]
    fn rotors_edge_cases_never_panic() {
        assert!((froude_ideal_efficiency(-1.0) - 1.0).abs() < 1.0e-12);
        assert_eq!(froude_far_wake_velocity(0.0, 0.0, 1.225, 0.0), 0.0);
        assert_eq!(dynamic_stall_loop_area(&[]), 0.0);
        let r0 = PrescribedMotion::LinearRamp {
            start_pivot_lb: [0.0; 3],
            end_pivot_lb: [10.0, 5.0, 0.0],
            start_aoa_deg: 0.0,
            end_aoa_deg: 20.0,
            ramp_steps: 0,
        }
        .evaluate(10);
        assert!((r0.aoa_deg - 20.0).abs() < 1.0e-9);
        assert_eq!(r0.omega_z_lb, 0.0);
    }
}
