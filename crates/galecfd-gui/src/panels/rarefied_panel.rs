//! Feature-gated Subsonic Compressible (`Ma <= 0.65`), Transitional Turbulence (`gamma-Re_theta`),
//! FW-H Aeroacoustics, and Rarefied / Space (`70-1500 km` Slip -> DSMC -> FMF) GUI panel
//! (`#[cfg(feature = "rarefied")]`).

use galecfd_atmosphere::{earth_atmosphere, FlowRegime, SolarActivity};
use galecfd_rarefied::{
    karman_tsien_cp, leo_circular_velocity, prandtl_glauert_factor, sentman_sphere_cd_exact,
    MAX_SUBSONIC_MA_INF,
};

/// Interactive GUI parameters for subsonic compressible, transition, aeroacoustics & rarefied/LEO physics.
#[derive(Clone, Debug)]
pub struct RarefiedUiState {
    /// 0 = Subsonic HRR-CLBM, 1 = Transition (`gamma-Re_theta`), 2 = FW-H Acoustics, 3 = Rarefied/LEO (`70-1500 km`)
    pub mode_idx: u8,
    pub mach_inf: f64,
    pub temp_in_c: f64,
    pub sgs_idx: u8, // 0 = Sigma, 1 = Vreman, 2 = DDES
    pub tu_pct: f64,
    pub mic_dist_m: f64,
    pub alt_km: f64,
    pub char_len_m: f64,
    pub wall_temp_k: f64,
    pub solar_idx: u8, // 0 = Low, 1 = Nominal, 2 = High
}

impl Default for RarefiedUiState {
    fn default() -> Self {
        Self {
            mode_idx: 0,
            mach_inf: 0.40,
            temp_in_c: 20.0,
            sgs_idx: 0,
            tu_pct: 0.5,
            mic_dist_m: 1.5,
            alt_km: 400.0,
            char_len_m: 0.30,
            wall_temp_k: 300.0,
            solar_idx: 1,
        }
    }
}

/// Renders the collapsible Subsonic / Acoustics / Rarefied Space panel when `"rarefied"` is enabled.
pub fn draw_rarefied_section(ui: &mut egui::Ui, state: &mut RarefiedUiState) {
    egui::CollapsingHeader::new("Subsonic (Ma<=0.65), Acoustics & Space (70-1500 km)")
        .default_open(false)
        .show(ui, |ui| {
            ui.horizontal_wrapped(|ui| {
                ui.selectable_value(&mut state.mode_idx, 0, "Subsonic Ma");
                ui.selectable_value(&mut state.mode_idx, 1, "Transition");
                ui.selectable_value(&mut state.mode_idx, 2, "FW-H Noise");
                ui.selectable_value(&mut state.mode_idx, 3, "DSMC / LEO");
            });

            match state.mode_idx {
                0 => {
                    ui.add(
                        egui::Slider::new(&mut state.mach_inf, 0.05..=0.75)
                            .text("Freestream Ma")
                            .step_by(0.01),
                    );
                    ui.add(
                        egui::Slider::new(&mut state.temp_in_c, -60.0..=900.0)
                            .text("Inlet T [C]")
                            .step_by(5.0),
                    );
                    if state.mach_inf > MAX_SUBSONIC_MA_INF {
                        ui.colored_label(
                            egui::Color32::from_rgb(255, 165, 60),
                            format!(
                                "Ma={:.2} > {:.2}: transonic guard active (shocks out of subsonic scope)",
                                state.mach_inf, MAX_SUBSONIC_MA_INF
                            ),
                        );
                    } else {
                        let pg = prandtl_glauert_factor(state.mach_inf);
                        let kt = karman_tsien_cp(-0.6, state.mach_inf);
                        ui.label(format!(
                            "HRR-CLBM + Smooth Energy | PG 1/β={pg:.3} | KT Cp(-0.6)={kt:.3}"
                        ));
                    }
                }
                1 => {
                    ui.horizontal_wrapped(|ui| {
                        ui.selectable_value(&mut state.sgs_idx, 0, "Sigma");
                        ui.selectable_value(&mut state.sgs_idx, 1, "Vreman");
                        ui.selectable_value(&mut state.sgs_idx, 2, "DDES");
                    });
                    ui.add(
                        egui::Slider::new(&mut state.tu_pct, 0.05..=5.0)
                            .text("Freestream Tu [%]")
                            .step_by(0.05),
                    );
                    ui.label(format!(
                        "Langtry-Menter γ-Re_θt transport (Tu={:.2}%, laminar separation capture)",
                        state.tu_pct
                    ));
                }
                2 => {
                    ui.add(
                        egui::Slider::new(&mut state.mic_dist_m, 0.2..=25.0)
                            .text("Virtual Mic R [m]")
                            .step_by(0.1),
                    );
                    ui.label(format!(
                        "GPU Curle / Farassat 1A FW-H @ R={:.1} m | SPL dB & dB(A), 1/3-octave, Beamforming",
                        state.mic_dist_m
                    ));
                }
                _ => {
                    ui.add(
                        egui::Slider::new(&mut state.alt_km, 70.0..=1500.0)
                            .text("Altitude [km]")
                            .step_by(5.0),
                    );
                    ui.add(
                        egui::Slider::new(&mut state.char_len_m, 0.05..=5.0)
                            .text("L_ref [m]")
                            .step_by(0.05),
                    );
                    ui.add(
                        egui::Slider::new(&mut state.wall_temp_k, 150.0..=900.0)
                            .text("T_wall [K]")
                            .step_by(10.0),
                    );
                    ui.horizontal_wrapped(|ui| {
                        ui.selectable_value(&mut state.solar_idx, 0, "Low F10.7");
                        ui.selectable_value(&mut state.solar_idx, 1, "Nominal");
                        ui.selectable_value(&mut state.solar_idx, 2, "High F10.7");
                    });
                    let solar = match state.solar_idx {
                        0 => SolarActivity::Low,
                        2 => SolarActivity::High,
                        _ => SolarActivity::Nominal,
                    };
                    let atm = earth_atmosphere(state.alt_km, solar);
                    let kn = atm.knudsen_number(state.char_len_m);
                    let regime = atm.flow_regime(state.char_len_m);
                    let solver_tag = match regime {
                        FlowRegime::Continuum => "LBM Continuum",
                        FlowRegime::SlipFlow => "LBM + Maxwell Slip",
                        FlowRegime::Transitional => "GPU Bird DSMC",
                        FlowRegime::FreeMolecular => "GPU BVH FMF (Sentman)",
                    };
                    let v_orb = leo_circular_velocity(state.alt_km);
                    let r_spec = 8_314.462_618 / atm.molar_mass_kg_kmol.max(1.0);
                    let c_mp = (2.0 * r_spec * atm.temperature_k.max(10.0)).sqrt();
                    let speed_ratio = v_orb / c_mp.max(1.0);
                    let cd_sph =
                        sentman_sphere_cd_exact(speed_ratio, state.wall_temp_k, atm.temperature_k, 0.90);
                    ui.label(format!(
                        "Kn={kn:.3e} -> {solver_tag} | v_orb={v_orb:.0} m/s | s={speed_ratio:.2} | Sentman Sph Cd={cd_sph:.2}"
                    ));
                }
            }
        });
}
