//! Feature-gated Rotating Machinery, BEMT/ALM Propellers, MRF, Sliding Mesh & Moving Body GUI panel
//! (`#[cfg(feature = "rotors")]`).

use galecfd_rotors::{froude_far_wake_velocity, froude_ideal_efficiency, RotorModel};
use std::f64::consts::PI;

/// Interactive GUI parameters for rotors, propellers, turbomachinery & prescribed moving solids.
#[derive(Clone, Debug)]
pub struct RotorsUiState {
    pub mode_idx: u8, // 0 = Actuator Disk (BEMT), 1 = Actuator Line (ALM), 2 = MRF, 3 = Sliding Mesh, 4 = Moving Solid
    pub rpm: f64,
    pub radius_m: f64,
    pub num_blades: u32,
    pub pitch_deg: f64,
    pub est_thrust_n: f64,
    pub reduced_freq_k: f64,
    pub pitch_amp_deg: f64,
}

impl Default for RotorsUiState {
    fn default() -> Self {
        Self {
            mode_idx: 0,
            rpm: 2400.0,
            radius_m: 0.25,
            num_blades: 3,
            pitch_deg: 22.0,
            est_thrust_n: 12.0,
            reduced_freq_k: 0.15,
            pitch_amp_deg: 10.0,
        }
    }
}

impl RotorsUiState {
    #[must_use]
    pub fn rotor_model(&self) -> RotorModel {
        if self.mode_idx == 1 {
            RotorModel::ActuatorLine
        } else {
            RotorModel::ActuatorDisk
        }
    }
}

/// Renders the collapsible Rotors & Moving Bodies panel when `"rotors"` is enabled.
pub fn draw_rotors_section(
    ui: &mut egui::Ui,
    state: &mut RotorsUiState,
    u_phys_ms: f64,
    rho_phys: f64,
) {
    egui::CollapsingHeader::new("Rotors, Sliding Mesh & Moving Bodies")
        .default_open(false)
        .show(ui, |ui| {
            ui.horizontal_wrapped(|ui| {
                ui.selectable_value(&mut state.mode_idx, 0, "BEMT Disk");
                ui.selectable_value(&mut state.mode_idx, 1, "ALM Blades");
                ui.selectable_value(&mut state.mode_idx, 2, "MRF");
                ui.selectable_value(&mut state.mode_idx, 3, "Sliding 3D");
                ui.selectable_value(&mut state.mode_idx, 4, "Moving IBM");
            });

            if state.mode_idx <= 3 {
                ui.add(
                    egui::Slider::new(&mut state.rpm, 100.0..=15_000.0)
                        .text("Speed [RPM]")
                        .step_by(50.0),
                );
                ui.add(
                    egui::Slider::new(&mut state.radius_m, 0.04..=1.5)
                        .text("Rotor R [m]")
                        .step_by(0.01),
                );
                ui.add(egui::Slider::new(&mut state.num_blades, 2..=8).text("Blades"));
                ui.add(
                    egui::Slider::new(&mut state.pitch_deg, 5.0..=55.0)
                        .text("Pitch [deg]")
                        .step_by(1.0),
                );
                if state.mode_idx <= 1 {
                    ui.add(
                        egui::Slider::new(&mut state.est_thrust_n, 0.5..=250.0)
                            .text("Target T [N]")
                            .step_by(0.5),
                    );
                }

                let omega = state.rpm * 2.0 * PI / 60.0;
                let v_tip = omega * state.radius_m;
                let area = PI * state.radius_m * state.radius_m;
                let rho = rho_phys.max(0.01);
                let u_inf = u_phys_ms.max(0.5);
                let j_adv = u_inf / ((state.rpm / 60.0) * 2.0 * state.radius_m).max(1.0e-6);
                let ct_disk = state.est_thrust_n / (0.5 * rho * u_inf * u_inf * area).max(1.0e-6);
                let eta_f = froude_ideal_efficiency(ct_disk);
                let u_wake = froude_far_wake_velocity(u_inf, state.est_thrust_n, rho, area);
                let _model = state.rotor_model();
                ui.label(format!(
                    "V_tip={v_tip:.1} m/s | J={j_adv:.2} | η_Froude={:.1}% | U_wake={u_wake:.1} m/s",
                    eta_f * 100.0
                ));
            } else {
                ui.add(
                    egui::Slider::new(&mut state.reduced_freq_k, 0.02..=0.50)
                        .text("Reduced freq k")
                        .step_by(0.01),
                );
                ui.add(
                    egui::Slider::new(&mut state.pitch_amp_deg, 1.0..=25.0)
                        .text("Pitch amp [deg]")
                        .step_by(0.5),
                );
                ui.label(format!(
                    "Harmonic pitch IBM: Δα=±{:.1}°, k={:.2} (zero-mass-source refill)",
                    state.pitch_amp_deg, state.reduced_freq_k
                ));
            }
        });
}
