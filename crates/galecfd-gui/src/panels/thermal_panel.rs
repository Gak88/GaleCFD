//! Feature-gated UI panel & declarative overlay bridge for `galecfd-thermal` (`#[cfg(feature = "thermal")]`).

use galecfd_gpu::{OverlayPrimitive, PhysicsModule, VisualFieldDesc};
use galecfd_thermal::{
    ContactInterface, SolidMaterialPreset, ThermalConfig, ThermalDensityMode, ThermalModule,
    T_MAX_K, T_MIN_K,
};

/// Interactive GUI state for the `galecfd-thermal` module (`173..1273 K`, 3D gravity, CHT, radiation).
#[derive(Clone, Debug)]
pub struct ThermalUiState {
    pub t_ref_k: f64,
    pub t_wall_k: f64,
    pub q_wall_w_m2: f64,
    pub use_flux_bc: bool,
    pub gravity_m_s2: [f64; 3],
    pub density_mode: ThermalDensityMode,
    pub solid_material: SolidMaterialPreset,
    pub contact_interface: ContactInterface,
    pub enable_radiation: bool,
    pub emissivity: f64,
    pub enable_variable_properties: bool,
}

impl Default for ThermalUiState {
    fn default() -> Self {
        Self {
            t_ref_k: 300.0,
            t_wall_k: 350.0,
            q_wall_w_m2: 500.0,
            use_flux_bc: false,
            gravity_m_s2: [0.0, -9.80665, 0.0],
            density_mode: ThermalDensityMode::Boussinesq,
            solid_material: SolidMaterialPreset::Aluminum6061,
            contact_interface: ContactInterface::ThermalPaste,
            enable_radiation: false,
            emissivity: 0.85,
            enable_variable_properties: true,
        }
    }
}

impl ThermalUiState {
    /// Builds a [`ThermalModule`] snapshot matching current GUI settings for declarative overlays & visual fields.
    #[must_use]
    pub fn to_module_snapshot(&self) -> ThermalModule {
        ThermalModule::new(
            ThermalConfig {
                t_ref_k: self.t_ref_k.clamp(T_MIN_K, T_MAX_K),
                t_env_k: self.t_ref_k.clamp(T_MIN_K, T_MAX_K),
                gravity_m_s2: self.gravity_m_s2,
                density_mode: self.density_mode,
                enable_radiation: self.enable_radiation,
                enable_variable_properties: self.enable_variable_properties,
                ..ThermalConfig::default()
            },
            true,
        )
    }

    #[must_use]
    pub fn visual_fields(&self) -> Vec<VisualFieldDesc> {
        self.to_module_snapshot().visual_fields()
    }
}

/// Collects declarative 3D overlays (arbitrary 3D gravity indicator arrow) from [`ThermalModule`].
#[must_use]
pub fn collect_thermal_overlays(state: &ThermalUiState) -> Vec<OverlayPrimitive> {
    state.to_module_snapshot().overlays()
}

/// Draws the collapsible Thermal / CHT / Gravity / Radiation controls inside the sidebar.
/// Returns `true` if any thermal parameter changed (triggering overlay/config refresh).
pub fn draw_thermal_section(ui: &mut egui::Ui, state: &mut ThermalUiState) -> bool {
    let mut changed = false;
    egui::CollapsingHeader::new("Thermal, Buoyancy & CHT (173–1273 K)")
        .default_open(false)
        .show(ui, |ui| {
            ui.horizontal(|ui| {
                ui.label("T_ref [K]:");
                changed |= ui
                    .add(
                        egui::DragValue::new(&mut state.t_ref_k)
                            .range(T_MIN_K..=T_MAX_K)
                            .speed(1.0)
                            .suffix(" K"),
                    )
                    .changed();
                ui.label(format!("({:.1} °C)", state.t_ref_k - 273.15));
            });

            ui.horizontal(|ui| {
                changed |= ui
                    .selectable_value(&mut state.use_flux_bc, false, "Dirichlet T_w")
                    .changed();
                changed |= ui
                    .selectable_value(&mut state.use_flux_bc, true, "Neumann q_w")
                    .changed();
            });
            if state.use_flux_bc {
                ui.horizontal(|ui| {
                    ui.label("q_w:");
                    changed |= ui
                        .add(
                            egui::DragValue::new(&mut state.q_wall_w_m2)
                                .range(-1.0e6..=1.0e6)
                                .speed(10.0)
                                .suffix(" W/m²"),
                        )
                        .changed();
                });
            } else {
                ui.horizontal(|ui| {
                    ui.label("T_wall [K]:");
                    changed |= ui
                        .add(
                            egui::DragValue::new(&mut state.t_wall_k)
                                .range(T_MIN_K..=T_MAX_K)
                                .speed(1.0)
                                .suffix(" K"),
                        )
                        .changed();
                    ui.label(format!("({:.1} °C)", state.t_wall_k - 273.15));
                });
            }

            ui.separator();
            ui.label("3D Gravity g [m/s²]:");
            ui.horizontal(|ui| {
                let [gx, gy, gz] = &mut state.gravity_m_s2;
                for (lbl, comp) in [("gx", gx), ("gy", gy), ("gz", gz)] {
                    ui.label(lbl);
                    changed |= ui
                        .add(egui::DragValue::new(comp).range(-100.0..=100.0).speed(0.1))
                        .changed();
                }
            });
            ui.horizontal(|ui| {
                if ui.small_button("-9.81 Y").clicked() {
                    state.gravity_m_s2 = [0.0, -9.80665, 0.0];
                    changed = true;
                }
                if ui.small_button("+9.81 Y").clicked() {
                    state.gravity_m_s2 = [0.0, 9.80665, 0.0];
                    changed = true;
                }
                if ui.small_button("0g").clicked() {
                    state.gravity_m_s2 = [0.0, 0.0, 0.0];
                    changed = true;
                }
            });

            ui.separator();
            ui.horizontal(|ui| {
                ui.label("Density:");
                changed |= ui
                    .selectable_value(
                        &mut state.density_mode,
                        ThermalDensityMode::Boussinesq,
                        "Boussinesq",
                    )
                    .changed();
                changed |= ui
                    .selectable_value(
                        &mut state.density_mode,
                        ThermalDensityMode::LowMachVariableDensity,
                        "Low-Mach (1200 K)",
                    )
                    .changed();
            });
            changed |= ui
                .checkbox(
                    &mut state.enable_variable_properties,
                    "Variable k(T), cp(T), mu(T)",
                )
                .changed();

            ui.horizontal(|ui| {
                changed |= ui
                    .checkbox(&mut state.enable_radiation, "Radiation eps*sigma*T^4")
                    .changed();
                if state.enable_radiation {
                    changed |= ui
                        .add(
                            egui::DragValue::new(&mut state.emissivity)
                                .range(0.0..=1.0)
                                .speed(0.01)
                                .prefix("eps="),
                        )
                        .changed();
                }
            });

            egui::ComboBox::from_label("CHT Solid")
                .selected_text(format!("{:?}", state.solid_material))
                .show_ui(ui, |ui| {
                    for preset in [
                        SolidMaterialPreset::Aluminum6061,
                        SolidMaterialPreset::CopperC110,
                        SolidMaterialPreset::StainlessSteel304,
                        SolidMaterialPreset::TitaniumTi6Al4V,
                        SolidMaterialPreset::SiliconDie,
                        SolidMaterialPreset::Fr4Pcb,
                        SolidMaterialPreset::Inconel718,
                        SolidMaterialPreset::AluminaCeramic,
                        SolidMaterialPreset::MineralWoolInsulation,
                    ] {
                        changed |= ui
                            .selectable_value(
                                &mut state.solid_material,
                                preset,
                                format!("{preset:?}"),
                            )
                            .changed();
                    }
                });

            egui::ComboBox::from_label("Contact R_c")
                .selected_text(format!(
                    "{:?} ({:.1e} m²K/W)",
                    state.contact_interface,
                    state.contact_interface.r_contact_m2_k_w()
                ))
                .show_ui(ui, |ui| {
                    for iface in [
                        ContactInterface::PerfectBond,
                        ContactInterface::ThermalPaste,
                        ContactInterface::ThermalPad,
                        ContactInterface::AnodizedOxide,
                        ContactInterface::DryMetalContact,
                    ] {
                        changed |= ui
                            .selectable_value(
                                &mut state.contact_interface,
                                iface,
                                format!("{iface:?}"),
                            )
                            .changed();
                    }
                });
        });
    changed
}
