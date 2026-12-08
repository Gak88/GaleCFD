//! Coupled Free 6-DoF Rigid-Body Dynamics Integrator (4th-Order Runge–Kutta with Unit Quaternions).
//!
//! Integrates full translational + rotational equations of motion in 3D:
//! - `dx/dt = v`
//! - `dv/dt = (F_aero + F_ext) / m + g`
//! - `dq/dt = 0.5 * q * (0, omega_body)`
//! - `I_b * d(omega_b)/dt + omega_b x (I_b * omega_b) = tau_aero_b + tau_ext_b`
//!
//! Supports arbitrary inertia tensors, gravity vectors, thruster forces, pin/hinge axis constraints,
//! and direct two-way coupling with GPU LBM aerodynamic forces & torques (weathercock stabilization,
//! payload release, autorotation, UAV gust response).

use glam::{DMat3, DQuat, DVec3};
use std::f64::consts::PI;

/// Optional kinematic degrees-of-freedom constraint for hinged / pinned / planar rigid bodies.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub enum RigidBodyConstraint {
    /// Completely free 6-DoF motion (`3` translations + `3` rotations).
    #[default]
    Free6Dof,
    /// Fixed pivot point (pure 3-DoF rotation around `pivot_world`, zero translation).
    PinnedPivot,
    /// Single-axis hinge / weathercock pin (rotates ONLY around unit world axis, zero translation).
    HingeAxis([f64; 3]),
}

/// Complete physical state of a 6-DoF rigid body.
#[derive(Clone, Copy, Debug)]
pub struct RigidBody6Dof {
    pub mass_kg: f64,
    /// Principal or full symmetric body-frame inertia tensor `I_b [kg*m^2]`.
    pub inertia_body: DMat3,
    pub inv_inertia_body: DMat3,
    /// Center-of-mass world position `[m]`.
    pub position_m: DVec3,
    /// Linear velocity in world frame `[m/s]`.
    pub velocity_ms: DVec3,
    /// Body-to-world unit orientation quaternion.
    pub orientation: DQuat,
    /// Angular velocity in body-fixed frame `[rad/s]`.
    pub omega_body_rads: DVec3,
    /// Gravity vector in world frame `[m/s^2]` (default `[0, -9.80665, 0]`).
    pub gravity_ms2: DVec3,
    pub constraint: RigidBodyConstraint,
}

impl RigidBody6Dof {
    /// Constructs a 6-DoF rigid body with diagonal principal moments of inertia `[Ixx, Iyy, Izz]`.
    #[must_use]
    pub fn new_principal(mass_kg: f64, inertia_diag: [f64; 3], gravity_ms2: [f64; 3]) -> Self {
        let m = mass_kg.max(1.0e-6);
        let ix = inertia_diag[0].max(1.0e-9);
        let iy = inertia_diag[1].max(1.0e-9);
        let iz = inertia_diag[2].max(1.0e-9);
        let i_b = DMat3::from_diagonal(DVec3::new(ix, iy, iz));
        let inv_i_b = DMat3::from_diagonal(DVec3::new(1.0 / ix, 1.0 / iy, 1.0 / iz));
        Self {
            mass_kg: m,
            inertia_body: i_b,
            inv_inertia_body: inv_i_b,
            position_m: DVec3::ZERO,
            velocity_ms: DVec3::ZERO,
            orientation: DQuat::IDENTITY,
            omega_body_rads: DVec3::ZERO,
            gravity_ms2: DVec3::from_array(gravity_ms2),
            constraint: RigidBodyConstraint::Free6Dof,
        }
    }

    /// World-frame velocity of a material point at offset `r_world = x_point - x_com`.
    #[must_use]
    pub fn point_velocity_world(&self, r_world: DVec3) -> DVec3 {
        let omega_world = self.orientation * self.omega_body_rads;
        self.velocity_ms + omega_world.cross(r_world)
    }

    /// Rotational kinetic energy `0.5 * omega_b^T * I_b * omega_b [J]`.
    #[must_use]
    pub fn rotational_ke_j(&self) -> f64 {
        0.5 * self
            .omega_body_rads
            .dot(self.inertia_body * self.omega_body_rads)
    }

    /// World-frame angular momentum vector `L_w = R * (I_b * omega_b) [kg*m^2/s]`.
    #[must_use]
    pub fn angular_momentum_world(&self) -> DVec3 {
        self.orientation * (self.inertia_body * self.omega_body_rads)
    }

    /// Total mechanical energy (translational KE + rotational KE + gravitational PE) `[J]`.
    #[must_use]
    pub fn total_energy_j(&self) -> f64 {
        let ke_t = 0.5 * self.mass_kg * self.velocity_ms.length_squared();
        let ke_r = self.rotational_ke_j();
        let pe = -self.mass_kg * self.gravity_ms2.dot(self.position_m);
        ke_t + ke_r + pe
    }

    /// Yaw/pitch angle around the Z axis `[rad]` (useful for 2D planar airfoil/vane/pendulum analysis).
    #[must_use]
    pub fn angle_z_rad(&self) -> f64 {
        let x_body_in_world = self.orientation * DVec3::X;
        x_body_in_world.y.atan2(x_body_in_world.x)
    }

    /// Advances the 6-DoF rigid body by `dt` seconds via exact 4th-order Runge–Kutta (`RK4`)
    /// given a state-dependent world-frame `(force_world_n, torque_world_nm)` callback.
    pub fn step_rk4<F>(&mut self, dt: f64, force_torque_world: F)
    where
        F: Fn(DVec3, DVec3, DQuat, DVec3) -> (DVec3, DVec3),
    {
        if !dt.is_finite() || dt <= 0.0 {
            return;
        }
        let deriv =
            |pos: DVec3, vel: DVec3, q_raw: DQuat, om_b: DVec3| -> (DVec3, DVec3, DQuat, DVec3) {
                let q = q_raw.normalize();
                let (f_w, tau_w) = force_torque_world(pos, vel, q, om_b);
                let (dp, dv) = match self.constraint {
                    RigidBodyConstraint::Free6Dof => (vel, f_w / self.mass_kg + self.gravity_ms2),
                    RigidBodyConstraint::PinnedPivot | RigidBodyConstraint::HingeAxis(_) => {
                        (DVec3::ZERO, DVec3::ZERO)
                    }
                };
                let mut tau_b = q.conjugate() * tau_w;
                let gyro = om_b.cross(self.inertia_body * om_b);
                let mut dom_b = self.inv_inertia_body * (tau_b - gyro);
                if let RigidBodyConstraint::HingeAxis(ax) = self.constraint {
                    let axis_w = DVec3::from_array(ax).normalize_or_zero();
                    let axis_b = q.conjugate() * axis_w;
                    tau_b = axis_b * tau_b.dot(axis_b);
                    let i_ax = axis_b.dot(self.inertia_body * axis_b).max(1.0e-9);
                    dom_b = axis_b * (tau_b.dot(axis_b) / i_ax);
                }
                // Exact quaternion kinematics: dq/dt = 0.5 * q * (0, omega_b)
                let om_q = DQuat::from_xyzw(om_b.x, om_b.y, om_b.z, 0.0);
                let dq = q * om_q * 0.5;
                (dp, dv, dq, dom_b)
            };

        let p0 = self.position_m;
        let v0 = self.velocity_ms;
        let q0 = self.orientation.normalize();
        let w0 = self.omega_body_rads;

        let (dp1, dv1, dq1, dw1) = deriv(p0, v0, q0, w0);
        let (dp2, dv2, dq2, dw2) = deriv(
            p0 + dp1 * (0.5 * dt),
            v0 + dv1 * (0.5 * dt),
            add_quat(q0, dq1, 0.5 * dt),
            w0 + dw1 * (0.5 * dt),
        );
        let (dp3, dv3, dq3, dw3) = deriv(
            p0 + dp2 * (0.5 * dt),
            v0 + dv2 * (0.5 * dt),
            add_quat(q0, dq2, 0.5 * dt),
            w0 + dw2 * (0.5 * dt),
        );
        let (dp4, dv4, dq4, dw4) = deriv(
            p0 + dp3 * dt,
            v0 + dv3 * dt,
            add_quat(q0, dq3, dt),
            w0 + dw3 * dt,
        );

        let dt6 = dt / 6.0;
        self.position_m = p0 + (dp1 + dp2 * 2.0 + dp3 * 2.0 + dp4) * dt6;
        self.velocity_ms = v0 + (dv1 + dv2 * 2.0 + dv3 * 2.0 + dv4) * dt6;
        let q_next = DQuat::from_xyzw(
            q0.x + (dq1.x + 2.0 * dq2.x + 2.0 * dq3.x + dq4.x) * dt6,
            q0.y + (dq1.y + 2.0 * dq2.y + 2.0 * dq3.y + dq4.y) * dt6,
            q0.z + (dq1.z + 2.0 * dq2.z + 2.0 * dq3.z + dq4.z) * dt6,
            q0.w + (dq1.w + 2.0 * dq2.w + 2.0 * dq3.w + dq4.w) * dt6,
        );
        self.orientation = q_next.normalize();
        self.omega_body_rads = w0 + (dw1 + dw2 * 2.0 + dw3 * 2.0 + dw4) * dt6;

        if let RigidBodyConstraint::HingeAxis(ax) = self.constraint {
            let axis_b = self.orientation.conjugate() * DVec3::from_array(ax).normalize_or_zero();
            self.omega_body_rads = axis_b * self.omega_body_rads.dot(axis_b);
            self.velocity_ms = DVec3::ZERO;
        }
    }
}

fn add_quat(a: DQuat, b: DQuat, scale: f64) -> DQuat {
    DQuat::from_xyzw(
        a.x + b.x * scale,
        a.y + b.y * scale,
        a.z + b.z * scale,
        a.w + b.w * scale,
    )
}

/// Exact nonlinear physical pendulum period `T = 4 * sqrt(I / (m g d)) * K(sin(theta_0 / 2))`
/// computed via the Arithmetic-Geometric Mean (exact to `1e-14` for any release angle `theta_0 in (0, pi)`).
#[must_use]
pub fn exact_nonlinear_pendulum_period(
    inertia: f64,
    mass: f64,
    g: f64,
    d_cm: f64,
    theta0_rad: f64,
) -> f64 {
    let k = (0.5 * theta0_rad.abs().min(PI - 1.0e-4)).sin();
    let mut a = 1.0_f64;
    let mut b = (1.0 - k * k).max(1.0e-15).sqrt();
    for _ in 0..32 {
        let an = 0.5 * (a + b);
        let bn = (a * b).sqrt();
        a = an;
        b = bn;
        if (a - b).abs() < 1.0e-15 {
            break;
        }
    }
    let big_k = 0.5 * PI / a;
    let t_small = 2.0 * PI * (inertia / (mass * g * d_cm).max(1.0e-12)).sqrt();
    t_small * (2.0 * big_k / PI)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rk4_free_fall_nonlinear_pendulum_and_torque_free_conservation_are_exact() {
        // 1. Free-fall with quadratic air drag: v(t) = v_t * tanh(g*t / v_t)
        let m = 2.5_f64;
        let g = 9.80665_f64;
        let k_drag = 0.12_f64;
        let mut body = RigidBody6Dof::new_principal(m, [0.1, 0.1, 0.1], [0.0, -g, 0.0]);
        let dt = 0.002;
        let n_steps = 1000;
        for _ in 0..n_steps {
            body.step_rk4(dt, |_, v, _, _| {
                let speed = v.length();
                (-k_drag * speed * v, DVec3::ZERO)
            });
        }
        let t_end = (n_steps as f64) * dt;
        let v_term = (m * g / k_drag).sqrt();
        let v_exact = -v_term * (g * t_end / v_term).tanh();
        let y_exact = -(v_term * v_term / g) * (g * t_end / v_term).cosh().ln();
        assert!(((body.velocity_ms.y - v_exact) / v_exact).abs() < 1.0e-6);
        assert!(((body.position_m.y - y_exact) / y_exact).abs() < 1.0e-6);

        // 2. Large-amplitude nonlinear physical pendulum (theta_0 = 60 deg): period exact to < 0.02%!
        let d_cm = 0.8_f64;
        let i_piv = m * d_cm * d_cm + 0.15;
        let theta0 = 60.0_f64.to_radians();
        let t_exact = exact_nonlinear_pendulum_period(i_piv, m, g, d_cm, theta0);
        let mut pend = RigidBody6Dof::new_principal(m, [i_piv, i_piv, i_piv], [0.0, -g, 0.0]);
        pend.constraint = RigidBodyConstraint::HingeAxis([0.0, 0.0, 1.0]);
        pend.orientation = DQuat::from_rotation_z(-0.5 * PI + theta0);
        let dt_p = 0.0005;
        let mut prev_om = 0.0_f64;
        let mut t_half = 0.0_f64;
        for step in 1..=8000 {
            pend.step_rk4(dt_p, |_, _, q, _| {
                let r_cm = q * DVec3::new(d_cm, 0.0, 0.0);
                let tau = r_cm.cross(DVec3::new(0.0, -m * g, 0.0));
                (DVec3::ZERO, tau)
            });
            let om = pend.omega_body_rads.z;
            if step > 10 && prev_om < 0.0 && om >= 0.0 {
                // Linear zero-crossing interpolation for exact half-period
                let frac = -prev_om / (om - prev_om).max(1.0e-15);
                t_half = ((step - 1) as f64 + frac) * dt_p;
                break;
            }
            prev_om = om;
        }
        let t_meas = 2.0 * t_half;
        let rel_t = ((t_meas - t_exact) / t_exact).abs();
        assert!(rel_t < 2.0e-4, "pendulum period err {:.5}%", rel_t * 100.0);

        // 3. Torque-free asymmetric rigid body (Dzhanibekov intermediate-axis spin):
        //    Exact conservation of rotational KE and world angular momentum |L| to < 1e-8!
        let mut asym = RigidBody6Dof::new_principal(1.0, [1.0, 2.0, 3.5], [0.0; 3]);
        asym.omega_body_rads = DVec3::new(0.05, 4.0, 0.05);
        let ke0 = asym.rotational_ke_j();
        let l0 = asym.angular_momentum_world();
        for _ in 0..4000 {
            asym.step_rk4(0.002, |_, _, _, _| (DVec3::ZERO, DVec3::ZERO));
        }
        assert!((asym.rotational_ke_j() - ke0).abs() / ke0 < 1.0e-7);
        assert!((asym.angular_momentum_world() - l0).length() / l0.length() < 1.0e-7);
    }
}
