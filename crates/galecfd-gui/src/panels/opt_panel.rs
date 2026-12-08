//! Feature-gated Auto-Optimization (CST/FFD/NSGA-II), POD/DMD Modal Analysis,
//! Neural MLP Surrogate Preview, Geometry Repair & Director Camera GUI panel
//! (`#[cfg(feature = "opt")]`).

use galecfd_opt::CstAirfoil;

/// Interactive GUI parameters for Stage 8 (`v1.8`) Auto-Design, ML Surrogate, Repair & Cinema.
#[derive(Clone, Debug)]
pub struct OptUiState {
    /// 0 = CST/FFD/NSGA-II, 1 = POD/DMD & Neural Preview, 2 = Geometry Repair & Baffle, 3 = LIC & Director
    pub mode_idx: u8,
    pub cst_camber: f64,
    pub cst_thick_scale: f64,
    pub nsga_pop: u32,
    pub nsga_gen: u32,
    pub pod_modes: u32,
    pub lic_half_len: u32,
    pub director_duration_s: f32,
}

impl Default for OptUiState {
    fn default() -> Self {
        Self {
            mode_idx: 0,
            cst_camber: 0.03,
            cst_thick_scale: 1.0,
            nsga_pop: 32,
            nsga_gen: 40,
            pod_modes: 6,
            lic_half_len: 14,
            director_duration_s: 6.0,
        }
    }
}

/// Renders the collapsible Auto-Optimization, ML/ROM, Repair & Cinema panel when `"opt"` is enabled.
pub fn draw_opt_section(ui: &mut egui::Ui, state: &mut OptUiState) {
    egui::CollapsingHeader::new("Auto-Optimization, ML/ROM, Repair & Surface LIC")
        .default_open(false)
        .show(ui, |ui| {
            ui.horizontal_wrapped(|ui| {
                ui.selectable_value(&mut state.mode_idx, 0, "CST/NSGA-II");
                ui.selectable_value(&mut state.mode_idx, 1, "POD/DMD/ML");
                ui.selectable_value(&mut state.mode_idx, 2, "Geo Repair");
                ui.selectable_value(&mut state.mode_idx, 3, "LIC/Director");
            });

            match state.mode_idx {
                0 => {
                    ui.add(
                        egui::Slider::new(&mut state.cst_camber, -0.05..=0.10)
                            .text("CST Camber Shift")
                            .step_by(0.005),
                    );
                    ui.add(
                        egui::Slider::new(&mut state.cst_thick_scale, 0.6..=1.4)
                            .text("Thickness Scale")
                            .step_by(0.02),
                    );
                    ui.add(egui::Slider::new(&mut state.nsga_pop, 12..=120).text("NSGA-II Pop"));
                    ui.add(egui::Slider::new(&mut state.nsga_gen, 10..=150).text("Generations"));
                    let mut cst = CstAirfoil::naca0012();
                    for w in &mut cst.upper {
                        *w = (*w * state.cst_thick_scale + state.cst_camber).max(0.03);
                    }
                    for w in &mut cst.lower {
                        *w = (*w * state.cst_thick_scale - state.cst_camber).max(0.02);
                    }
                    let (tc, cam) = cst.thickness_and_camber();
                    ui.label(format!(
                        "CST Preview: t/c={:.1}% | camber={:.2}% | 3D FFD + NSGA-II Pareto ready",
                        tc * 100.0,
                        cam * 100.0
                    ));
                }
                1 => {
                    ui.add(egui::Slider::new(&mut state.pod_modes, 2..=24).text("POD/DMD Modes"));
                    ui.label(format!(
                        "Jacobi-SVD POD ({} modes) + Exact DMD + RBF/Sobol + MLP Predictor + FNO .npy",
                        state.pod_modes
                    ));
                }
                2 => {
                    ui.label("In-Tunnel CAD Repair: auto-cap open holes, fix inverted normals, merge baffles/vanes");
                }
                _ => {
                    ui.add(
                        egui::Slider::new(&mut state.lic_half_len, 4..=32)
                            .text("Surface LIC Length"),
                    );
                    ui.add(
                        egui::Slider::new(&mut state.director_duration_s, 1.0..=30.0)
                            .text("Director Path [s]")
                            .step_by(0.5),
                    );
                    ui.label(format!(
                        "GPU Surface LIC (L={}) + Catmull-Rom Director Camera ({:.1} s)",
                        state.lic_half_len, state.director_duration_s
                    ));
                }
            }
        });
}
