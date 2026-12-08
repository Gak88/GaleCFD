//! Feature-gated Sparse Bricks / Dynamic AMR / Multi-GPU, 1-Way FSI Export, Free 6-DoF & Urban/HVAC
//! GUI panel (`#[cfg(feature = "fsi")]`).

use galecfd_fsi::{classify_lawson_comfort, compute_fanger_pmv_ppd, AblProfile, FangerInputs};

/// Interactive GUI parameters for Stage 7 (`v1.7`) Sparse/AMR, FSI, 6-DoF & Urban/HVAC.
#[derive(Clone, Debug)]
pub struct FsiUiState {
    /// 0 = Sparse/AMR/Multi-GPU, 1 = 1-Way FSI Export, 2 = Free 6-DoF, 3 = Urban ABL & HVAC PMV/PPD
    pub mode_idx: u8,
    pub amr_max_level: u8,
    pub multi_gpu_ranks: u8,
    pub fsi_conservative: bool,
    pub body_mass_kg: f64,
    pub abl_u_ref_ms: f64,
    pub abl_z0_m: f64,
    pub hvac_ta_c: f64,
    pub hvac_rh_pct: f64,
    pub hvac_clo: f64,
    pub hvac_met: f64,
}

impl Default for FsiUiState {
    fn default() -> Self {
        Self {
            mode_idx: 0,
            amr_max_level: 3,
            multi_gpu_ranks: 1,
            fsi_conservative: true,
            body_mass_kg: 2.5,
            abl_u_ref_ms: 8.0,
            abl_z0_m: 0.25,
            hvac_ta_c: 22.0,
            hvac_rh_pct: 50.0,
            hvac_clo: 0.7,
            hvac_met: 1.2,
        }
    }
}

/// Renders the collapsible FSI / Sparse / 6-DoF / Urban-HVAC panel when `"fsi"` is enabled.
pub fn draw_fsi_section(ui: &mut egui::Ui, state: &mut FsiUiState) {
    egui::CollapsingHeader::new("Sparse/AMR, 1-Way FSI, 6-DoF & Urban/HVAC")
        .default_open(false)
        .show(ui, |ui| {
            ui.horizontal_wrapped(|ui| {
                ui.selectable_value(&mut state.mode_idx, 0, "Sparse/AMR");
                ui.selectable_value(&mut state.mode_idx, 1, "1-Way FSI");
                ui.selectable_value(&mut state.mode_idx, 2, "Free 6-DoF");
                ui.selectable_value(&mut state.mode_idx, 3, "Urban/HVAC");
            });

            match state.mode_idx {
                0 => {
                    ui.add(
                        egui::Slider::new(&mut state.amr_max_level, 1..=5)
                            .text("2:1 AMR Max Level"),
                    );
                    ui.add(
                        egui::Slider::new(&mut state.multi_gpu_ranks, 1..=8)
                            .text("Multi-GPU X-Ranks"),
                    );
                    ui.label(format!(
                        "8³ Sparse Brick Pool + {}-level 2:1 AMR (|Q|, |∇u|, |∇ρ|) + {} X-slabs",
                        state.amr_max_level, state.multi_gpu_ranks
                    ));
                }
                1 => {
                    ui.checkbox(
                        &mut state.fsi_conservative,
                        "Conservative 6-DoF Force & Moment Projection (<0.01%)",
                    );
                    ui.label("Export targets: CalculiX (.inp *DLOAD/*TEMPERATURE), FreeCAD FEM JSON, VTK (.vtp), CSV");
                }
                2 => {
                    ui.add(
                        egui::Slider::new(&mut state.body_mass_kg, 0.1..=500.0)
                            .text("Rigid Body Mass [kg]")
                            .logarithmic(true),
                    );
                    ui.label(format!(
                        "RK4 Quaternion 6-DoF solver (m={:.2} kg, free-fall / hinge / coupled weathercock)",
                        state.body_mass_kg
                    ));
                }
                _ => {
                    ui.add(
                        egui::Slider::new(&mut state.abl_u_ref_ms, 1.0..=30.0)
                            .text("ABL U_ref(10m) [m/s]")
                            .step_by(0.5),
                    );
                    ui.add(
                        egui::Slider::new(&mut state.abl_z0_m, 0.01..=2.0)
                            .text("Roughness z0 [m]")
                            .logarithmic(true),
                    );
                    let abl = AblProfile {
                        u_ref_ms: state.abl_u_ref_ms,
                        z_ref_m: 10.0,
                        z0_m: state.abl_z0_m,
                    };
                    let (u5, cat) = classify_lawson_comfort(1.15, state.abl_u_ref_ms * 0.6, 2.0);
                    ui.label(format!(
                        "ABL u*={:.2} m/s | I(2m)={:.1}% | Lawson(γ=1.15): {cat:?} (U5%={u5:.1} m/s)",
                        abl.u_star_ms(),
                        abl.turbulence_intensity(2.0) * 100.0
                    ));

                    ui.separator();
                    ui.add(
                        egui::Slider::new(&mut state.hvac_ta_c, 10.0..=36.0)
                            .text("Indoor T [°C]")
                            .step_by(0.5),
                    );
                    ui.add(
                        egui::Slider::new(&mut state.hvac_rh_pct, 10.0..=90.0)
                            .text("RH [%]")
                            .step_by(5.0),
                    );
                    ui.add(
                        egui::Slider::new(&mut state.hvac_clo, 0.3..=1.5)
                            .text("Clothing [clo]")
                            .step_by(0.1),
                    );
                    let f = compute_fanger_pmv_ppd(FangerInputs {
                        met: state.hvac_met,
                        wme: 0.0,
                        clo: state.hvac_clo,
                        ta_c: state.hvac_ta_c,
                        tr_c: state.hvac_ta_c,
                        vel_ms: 0.12,
                        rh_pct: state.hvac_rh_pct,
                    });
                    ui.label(format!(
                        "ISO 7730 Fanger: PMV={:+.2} | PPD={:.1}% | GPU Age-of-Air ready",
                        f.pmv, f.ppd_pct
                    ));
                }
            }
        });
}
