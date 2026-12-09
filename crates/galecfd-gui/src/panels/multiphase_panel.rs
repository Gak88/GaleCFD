//! Feature-gated Multiphase Droplet / Messinger Icing & IPS Sizing GUI panel (`#[cfg(feature = "multiphase")]`).

use galecfd_multiphase::{
    airfoil_convective_hc_w_m2k, design_anti_icing_ips, solve_messinger_branch, IcingConditions,
    IpsMode, SurfacePanelInput,
};

/// Interactive GUI parameters for aircraft icing & anti-icing IPS design.
#[derive(Clone, Debug)]
pub struct MultiphaseUiState {
    pub t_inf_c: f64,
    pub lwc_g_m3: f64,
    pub mvd_um: f64,
    pub exposure_s: f64,
    pub ips_mode_idx: u8, // 0=Off, 1=RunningWet (+1 C), 2=FullyEvaporative
    pub enable_sld_splash: bool,
}

impl Default for MultiphaseUiState {
    fn default() -> Self {
        Self {
            t_inf_c: -6.0,
            lwc_g_m3: 1.0,
            mvd_um: 20.0,
            exposure_s: 360.0,
            ips_mode_idx: 0,
            enable_sld_splash: false,
        }
    }
}

/// Renders the collapsible Multiphase & Icing / IPS panel when `"multiphase"` is enabled.
pub fn draw_multiphase_section(
    ui: &mut egui::Ui,
    state: &mut MultiphaseUiState,
    u_phys_ms: f64,
    p_inf_pa: f64,
) {
    egui::CollapsingHeader::new("Multiphase Droplets, Icing & IPS")
        .default_open(false)
        .show(ui, |ui| {
            ui.add(
                egui::Slider::new(&mut state.t_inf_c, -40.0..=5.0)
                    .text("OAT [°C]")
                    .step_by(0.5),
            );
            ui.add(
                egui::Slider::new(&mut state.lwc_g_m3, 0.1..=3.0)
                    .text("LWC [g/m³]")
                    .step_by(0.05),
            );
            ui.add(
                egui::Slider::new(&mut state.mvd_um, 10.0..=250.0)
                    .text("MVD [µm]")
                    .step_by(5.0),
            );
            ui.add(
                egui::Slider::new(&mut state.exposure_s, 60.0..=1800.0)
                    .text("Exposure [s]")
                    .step_by(30.0),
            );
            ui.checkbox(&mut state.enable_sld_splash, "SLD Splash (FAA App. O)");
            ui.horizontal(|ui| {
                ui.selectable_value(&mut state.ips_mode_idx, 0, "IPS Off");
                ui.selectable_value(&mut state.ips_mode_idx, 1, "Running-Wet");
                ui.selectable_value(&mut state.ips_mode_idx, 2, "Evaporative");
            });

            let cond = IcingConditions {
                t_inf_k: state.t_inf_c + 273.15,
                p_inf_pa: p_inf_pa.max(10_000.0),
                u_inf_ms: u_phys_ms.max(5.0),
                lwc_kg_m3: state.lwc_g_m3 * 1.0e-3,
                mvd_um: state.mvd_um,
                relative_humidity: 1.0,
                exposure_s: state.exposure_s,
            };
            let rho_air = cond.p_inf_pa / (287.05 * cond.t_inf_k.max(180.0));
            let roughness_k = if state.ips_mode_idx == 0 {
                5.0e-4 // Iced rough glaze/rime surface
            } else {
                4.0e-5 // Clean heated metallic anti-icing skin with thin liquid film
            };
            let panels: Vec<SurfacePanelInput> = (0..16)
                .map(|i| {
                    let s = (i as f64 + 0.5) * 0.012;
                    let u_e = cond.u_inf_ms * (0.35 + 0.80 * (1.0 - (-s / 0.025).exp()));
                    let h_c = airfoil_convective_hc_w_m2k(
                        s,
                        0.015,
                        cond.u_inf_ms,
                        u_e,
                        rho_air,
                        1.68e-5,
                        0.0235,
                        0.71,
                        roughness_k,
                    );
                    SurfacePanelInput {
                        s_m: s,
                        ds_m: 0.012,
                        beta: if i < 4 {
                            0.67 * (1.0 - (i as f64) / 4.2)
                        } else {
                            0.0
                        },
                        h_c_w_m2k: h_c,
                        u_edge_ms: u_e,
                        recovery_factor: 0.87,
                        q_anti_ice_w_m2: 0.0,
                        heated_zone: i < 6, // 72 mm heated leading-edge apron (Al-Khalil / slat scale)
                    }
                })
                .collect();

            match state.ips_mode_idx {
                0 => {
                    let br = solve_messinger_branch(&panels, &cond);
                    let n0 = br.panels.first().map_or(0.0, |p| p.freezing_fraction);
                    ui.label(format!(
                        "Regime: {:?} | n₀={n0:.2} | max δ={:.1} mm | mass={:.2} kg/m",
                        br.dominant_regime,
                        br.max_ice_thickness_m * 1000.0,
                        br.total_ice_mass_kg_per_m
                    ));
                }
                1 => {
                    let ips = design_anti_icing_ips(
                        &panels,
                        &cond,
                        IpsMode::RunningWet {
                            target_t_min_k: 274.15,
                        },
                        Some(0.00085),
                    );
                    let t_bleed_c = ips.required_bleed_temp_k.unwrap_or(273.15) - 273.15;
                    ui.label(format!(
                        "Running-Wet IPS: {:.2} kW/m (peak {:.1} kW/m², T_bleed≈{:.0}°C)",
                        ips.required_power_kw_per_m,
                        ips.peak_flux_w_m2 * 1.0e-3,
                        t_bleed_c
                    ));
                    if ips.has_runback_ice {
                        ui.colored_label(
                            egui::Color32::from_rgb(255, 165, 70),
                            format!(
                                "Warning: Aft runback barrier ice {:.1} mm!",
                                ips.max_runback_ice_mm
                            ),
                        );
                    }
                }
                _ => {
                    let ips = design_anti_icing_ips(
                        &panels,
                        &cond,
                        IpsMode::FullyEvaporative,
                        Some(0.00085),
                    );
                    let t_skin_c = ips
                        .panels
                        .iter()
                        .map(|r| r.t_surface_k - 273.15)
                        .fold(0.0_f64, f64::max);
                    let t_bleed_c = ips.required_bleed_temp_k.unwrap_or(273.15) - 273.15;
                    ui.label(format!(
                        "Fully Evaporative IPS: {:.2} kW/m (peak {:.1} kW/m², T_skin={:.0}°C, T_bleed≈{:.0}°C, 0 runback)",
                        ips.required_power_kw_per_m,
                        ips.peak_flux_w_m2 * 1.0e-3,
                        t_skin_c,
                        t_bleed_c
                    ));
                }
            }
        });
}
