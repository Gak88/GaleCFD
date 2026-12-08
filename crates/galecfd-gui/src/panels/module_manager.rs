//! Task Profile selector and live runtime Module Manager panel with pre-flight VRAM checks.

use galecfd_gpu::{preflight_check_with_limits, GpuContext, PreFlightCheck};
use galecfd_project::GridPreset;

/// High-level workflow profile selectable at startup, via CLI `--profile`, or via WebGPU `?profile=...`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TaskProfile {
    ExternalAero,
    InternalCooling,
    Lab2d,
    Custom,
}

impl TaskProfile {
    #[must_use]
    pub fn from_query_str(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "aero" | "external" | "lite" | "tunnel" => Some(Self::ExternalAero),
            "cooling" | "internal" | "full" | "fans" => Some(Self::InternalCooling),
            "2d" | "lab2d" | "2d-lab" => Some(Self::Lab2d),
            "custom" => Some(Self::Custom),
            _ => None,
        }
    }

    #[must_use]
    pub fn label(self) -> &'static str {
        match self {
            Self::ExternalAero => "External Aero",
            Self::InternalCooling => "Internal Cooling",
            Self::Lab2d => "2D Lab",
            Self::Custom => "Custom",
        }
    }
}

/// Snapshot of a single Layer-2 physics module's runtime state for the Module Manager UI.
#[derive(Clone, Debug)]
pub struct ModuleRuntimeInfo {
    pub id: &'static str,
    pub display_name: &'static str,
    pub compiled: bool,
    pub enabled: bool,
    pub estimated_vram_bytes: u64,
    pub live_vram_bytes: u64,
    pub preflight: PreFlightCheck,
}

/// Runtime state of the GUI Task Profile & Module Manager.
#[derive(Clone, Debug)]
pub struct ModuleManagerState {
    pub profile: TaskProfile,
    pub internal_enabled: bool,
    pub transport_enabled: bool,
    pub thermal_enabled: bool,
    pub analytics_enabled: bool,
    pub multiphase_enabled: bool,
    pub rotors_enabled: bool,
    pub rarefied_enabled: bool,
    pub fsi_enabled: bool,
    pub opt_enabled: bool,
    pub last_warning: Option<String>,
}

impl Default for ModuleManagerState {
    fn default() -> Self {
        Self {
            profile: TaskProfile::ExternalAero,
            internal_enabled: cfg!(feature = "internal"),
            transport_enabled: cfg!(feature = "transport"),
            thermal_enabled: false,
            analytics_enabled: cfg!(feature = "analytics"),
            multiphase_enabled: false,
            rotors_enabled: false,
            rarefied_enabled: false,
            fsi_enabled: false,
            opt_enabled: false,
            last_warning: None,
        }
    }
}

impl ModuleManagerState {
    /// Applies a [`TaskProfile`], updating enabled runtime modules to match compiled capabilities.
    pub fn apply_profile(&mut self, profile: TaskProfile) {
        self.profile = profile;
        self.last_warning = None;
        match profile {
            TaskProfile::ExternalAero => {
                self.internal_enabled = false;
                self.transport_enabled = cfg!(feature = "transport");
                self.thermal_enabled = false;
                self.analytics_enabled = cfg!(feature = "analytics");
                self.multiphase_enabled = false;
                self.rotors_enabled = false;
                self.rarefied_enabled = false;
                self.fsi_enabled = false;
                self.opt_enabled = false;
            }
            TaskProfile::InternalCooling => {
                self.internal_enabled = cfg!(feature = "internal");
                self.transport_enabled = cfg!(feature = "transport");
                self.thermal_enabled = cfg!(feature = "thermal");
                self.analytics_enabled = cfg!(feature = "analytics");
                self.multiphase_enabled = false;
                self.rotors_enabled = false;
                self.rarefied_enabled = false;
                self.fsi_enabled = false;
                self.opt_enabled = false;
            }
            TaskProfile::Lab2d => {
                self.internal_enabled = false;
                self.transport_enabled = false;
                self.thermal_enabled = false;
                self.analytics_enabled = cfg!(feature = "analytics");
                self.multiphase_enabled = false;
                self.rotors_enabled = false;
                self.rarefied_enabled = false;
                self.fsi_enabled = false;
                self.opt_enabled = false;
            }
            TaskProfile::Custom => {}
        }
    }

    /// Applies a comma-separated WebGPU/CLI module override string (e.g. `"internal,transport,thermal,analytics,multiphase,rotors,rarefied,fsi,opt"` or `"none"`).
    pub fn apply_modules_csv(&mut self, csv: &str) {
        self.profile = TaskProfile::Custom;
        let t = csv.trim();
        if t.eq_ignore_ascii_case("none") || t.is_empty() {
            self.internal_enabled = false;
            self.transport_enabled = false;
            self.thermal_enabled = false;
            self.analytics_enabled = false;
            self.multiphase_enabled = false;
            self.rotors_enabled = false;
            self.rarefied_enabled = false;
            self.fsi_enabled = false;
            self.opt_enabled = false;
            return;
        }
        let mut internal = false;
        let mut transport = false;
        let mut thermal = false;
        let mut analytics = false;
        let mut multiphase = false;
        let mut rotors = false;
        let mut rarefied = false;
        let mut fsi = false;
        let mut opt = false;
        for part in t.split(',') {
            match part.trim().to_ascii_lowercase().as_str() {
                "all" => {
                    internal = cfg!(feature = "internal");
                    transport = cfg!(feature = "transport");
                    thermal = cfg!(feature = "thermal");
                    analytics = cfg!(feature = "analytics");
                    multiphase = cfg!(feature = "multiphase");
                    rotors = cfg!(feature = "rotors");
                    rarefied = cfg!(feature = "rarefied");
                    fsi = cfg!(feature = "fsi");
                    opt = cfg!(feature = "opt");
                }
                "internal" => internal = cfg!(feature = "internal"),
                "transport" => transport = cfg!(feature = "transport"),
                "thermal" => thermal = cfg!(feature = "thermal"),
                "analytics" => analytics = cfg!(feature = "analytics"),
                "multiphase" => multiphase = cfg!(feature = "multiphase"),
                "rotors" => rotors = cfg!(feature = "rotors"),
                "rarefied" => rarefied = cfg!(feature = "rarefied"),
                "fsi" => fsi = cfg!(feature = "fsi"),
                "opt" => opt = cfg!(feature = "opt"),
                _ => {}
            }
        }
        self.internal_enabled = internal;
        self.transport_enabled = transport;
        self.thermal_enabled = thermal;
        self.analytics_enabled = analytics;
        self.multiphase_enabled = multiphase;
        self.rotors_enabled = rotors;
        self.rarefied_enabled = rarefied;
        self.fsi_enabled = fsi;
        self.opt_enabled = opt;
    }

    /// Returns the list of currently active module IDs for `.galecfd.json` compatibility checks.
    #[must_use]
    pub fn active_module_ids(&self) -> Vec<&'static str> {
        let mut ids = Vec::new();
        if cfg!(feature = "internal") && self.internal_enabled {
            ids.push("internal");
        }
        if cfg!(feature = "transport") && self.transport_enabled {
            ids.push("transport");
        }
        if cfg!(feature = "thermal") && self.thermal_enabled {
            ids.push("thermal");
        }
        if cfg!(feature = "analytics") && self.analytics_enabled {
            ids.push("analytics");
        }
        if cfg!(feature = "multiphase") && self.multiphase_enabled {
            ids.push("multiphase");
        }
        if cfg!(feature = "rotors") && self.rotors_enabled {
            ids.push("rotors");
        }
        if cfg!(feature = "rarefied") && self.rarefied_enabled {
            ids.push("rarefied");
        }
        if cfg!(feature = "fsi") && self.fsi_enabled {
            ids.push("fsi");
        }
        if cfg!(feature = "opt") && self.opt_enabled {
            ids.push("opt");
        }
        ids
    }

    /// Evaluates per-module VRAM estimates and pre-flight fits for the current grid & GPU.
    #[must_use]
    pub fn inspect_modules(
        &self,
        gpu: &GpuContext,
        grid: GridPreset,
        core_vram_bytes: u64,
        scalar_live: bool,
    ) -> Vec<ModuleRuntimeInfo> {
        let (nx, ny, nz) = grid.dims();
        let cells = u64::from(nx) * u64::from(ny) * u64::from(nz);
        let max_binding = u64::from(gpu.limits.max_storage_buffer_binding_size);
        let max_buf = gpu.limits.max_buffer_size;

        // `internal` uniform buffers (~4 KiB)
        let internal_est = 4_096_u64;
        let internal_pre = preflight_check_with_limits(
            grid,
            core_vram_bytes,
            internal_est,
            internal_est,
            max_binding,
            max_buf,
        );

        // `transport` ping-pong f32 scalar fields (`2 * cells * 4` bytes)
        let transport_single = cells * 4;
        let transport_est = cells * 8;
        let transport_pre = preflight_check_with_limits(
            grid,
            core_vram_bytes,
            transport_est,
            transport_single,
            max_binding,
            max_buf,
        );

        // `thermal` D3Q7 populations + temp/flux/force/bc buffers (~96 B/cell, max binding 28 B/cell)
        let thermal_single = cells * 28;
        let thermal_est = cells * 96;
        let thermal_pre = preflight_check_with_limits(
            grid,
            core_vram_bytes,
            thermal_est,
            thermal_single,
            max_binding,
            max_buf,
        );

        vec![
            ModuleRuntimeInfo {
                id: "internal",
                display_name: "Internal Fans & Porous",
                compiled: cfg!(feature = "internal"),
                enabled: cfg!(feature = "internal") && self.internal_enabled,
                estimated_vram_bytes: internal_est,
                live_vram_bytes: if cfg!(feature = "internal") && self.internal_enabled {
                    internal_est
                } else {
                    0
                },
                preflight: internal_pre,
            },
            ModuleRuntimeInfo {
                id: "transport",
                display_name: "Passive Scalar & Probes",
                compiled: cfg!(feature = "transport"),
                enabled: cfg!(feature = "transport") && self.transport_enabled,
                estimated_vram_bytes: transport_est,
                live_vram_bytes: if cfg!(feature = "transport") && scalar_live {
                    transport_est
                } else {
                    0
                },
                preflight: transport_pre,
            },
            ModuleRuntimeInfo {
                id: "thermal",
                display_name: "Thermal, Buoyancy & CHT",
                compiled: cfg!(feature = "thermal"),
                enabled: cfg!(feature = "thermal") && self.thermal_enabled,
                estimated_vram_bytes: thermal_est,
                live_vram_bytes: if cfg!(feature = "thermal") && self.thermal_enabled {
                    thermal_est
                } else {
                    0
                },
                preflight: thermal_pre,
            },
            ModuleRuntimeInfo {
                id: "analytics",
                display_name: "R&D Analytics, GCI & Reports",
                compiled: cfg!(feature = "analytics"),
                enabled: cfg!(feature = "analytics") && self.analytics_enabled,
                estimated_vram_bytes: 0,
                live_vram_bytes: 0,
                preflight: preflight_check_with_limits(
                    grid,
                    core_vram_bytes,
                    0,
                    0,
                    max_binding,
                    max_buf,
                ),
            },
            ModuleRuntimeInfo {
                id: "multiphase",
                display_name: "Multiphase Droplets & Icing",
                compiled: cfg!(feature = "multiphase"),
                enabled: cfg!(feature = "multiphase") && self.multiphase_enabled,
                estimated_vram_bytes: 65_536 * 80 + 4_096,
                live_vram_bytes: if cfg!(feature = "multiphase") && self.multiphase_enabled {
                    65_536 * 80 + 4_096
                } else {
                    0
                },
                preflight: preflight_check_with_limits(
                    grid,
                    core_vram_bytes,
                    65_536 * 80 + 4_096,
                    65_536 * 80,
                    max_binding,
                    max_buf,
                ),
            },
            ModuleRuntimeInfo {
                id: "rotors",
                display_name: "Rotors, Sliding Mesh & Moving IBM",
                compiled: cfg!(feature = "rotors"),
                enabled: cfg!(feature = "rotors") && self.rotors_enabled,
                estimated_vram_bytes: cells * 16 + 16_384,
                live_vram_bytes: if cfg!(feature = "rotors") && self.rotors_enabled {
                    cells * 16 + 16_384
                } else {
                    0
                },
                preflight: preflight_check_with_limits(
                    grid,
                    core_vram_bytes,
                    cells * 16 + 16_384,
                    cells * 16,
                    max_binding,
                    max_buf,
                ),
            },
            ModuleRuntimeInfo {
                id: "rarefied",
                display_name: "Subsonic (Ma<=0.65), Acoustics & Space (DSMC/FMF)",
                compiled: cfg!(feature = "rarefied"),
                enabled: cfg!(feature = "rarefied") && self.rarefied_enabled,
                estimated_vram_bytes: 24 * 1024 * 1024,
                live_vram_bytes: if cfg!(feature = "rarefied") && self.rarefied_enabled {
                    24 * 1024 * 1024
                } else {
                    0
                },
                preflight: preflight_check_with_limits(
                    grid,
                    core_vram_bytes,
                    24 * 1024 * 1024,
                    8 * 1024 * 1024,
                    max_binding,
                    max_buf,
                ),
            },
            ModuleRuntimeInfo {
                id: "fsi",
                display_name: "Sparse/AMR, 1-Way FSI, 6-DoF & Urban/HVAC",
                compiled: cfg!(feature = "fsi"),
                enabled: cfg!(feature = "fsi") && self.fsi_enabled,
                estimated_vram_bytes: 32 * 1024 * 1024,
                live_vram_bytes: if cfg!(feature = "fsi") && self.fsi_enabled {
                    32 * 1024 * 1024
                } else {
                    0
                },
                preflight: preflight_check_with_limits(
                    grid,
                    core_vram_bytes,
                    32 * 1024 * 1024,
                    16 * 1024 * 1024,
                    max_binding,
                    max_buf,
                ),
            },
            ModuleRuntimeInfo {
                id: "opt",
                display_name: "Auto-Optimization (CST/FFD/NSGA-II), ML/ROM & Repair",
                compiled: cfg!(feature = "opt"),
                enabled: cfg!(feature = "opt") && self.opt_enabled,
                estimated_vram_bytes: 8 * 1024 * 1024,
                live_vram_bytes: if cfg!(feature = "opt") && self.opt_enabled {
                    8 * 1024 * 1024
                } else {
                    0
                },
                preflight: preflight_check_with_limits(
                    grid,
                    core_vram_bytes,
                    8 * 1024 * 1024,
                    4 * 1024 * 1024,
                    max_binding,
                    max_buf,
                ),
            },
        ]
    }
}

/// Actions emitted by the Module Manager / Task Profile UI controls.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ModuleManagerAction {
    ApplyProfile(TaskProfile),
    ToggleModule {
        id: &'static str,
        enable: bool,
    },
    LowerGridAndEnable {
        id: &'static str,
        new_grid: GridPreset,
    },
}

/// Renders the compact 1-row Task Profile strip (`External Aero`, `Internal Cooling`, `2D Lab`, `Custom`).
pub fn draw_task_profile_strip(
    ui: &mut egui::Ui,
    state: &ModuleManagerState,
) -> Option<ModuleManagerAction> {
    let mut action = None;
    ui.horizontal_wrapped(|ui| {
        for prof in [
            TaskProfile::ExternalAero,
            TaskProfile::InternalCooling,
            TaskProfile::Lab2d,
            TaskProfile::Custom,
        ] {
            let enabled = prof != TaskProfile::InternalCooling || cfg!(feature = "internal");
            let selected = state.profile == prof;
            let resp = ui.add_enabled(enabled, egui::Button::selectable(selected, prof.label()));
            if resp.clicked() && !selected {
                action = Some(ModuleManagerAction::ApplyProfile(prof));
            }
        }
    });
    action
}

/// Renders the live Module Manager collapsible section showing compiled modules, VRAM cost,
/// preflight safety checks, and the one-click `"Lower grid & enable"` fallback button.
pub fn draw_module_manager_section(
    ui: &mut egui::Ui,
    state: &ModuleManagerState,
    modules: &[ModuleRuntimeInfo],
) -> Option<ModuleManagerAction> {
    let mut action = None;
    egui::CollapsingHeader::new("Module Manager")
        .default_open(false)
        .show(ui, |ui| {
            for m in modules {
                ui.horizontal(|ui| {
                    let mut checked = m.enabled;
                    let est_mib = m.estimated_vram_bytes as f64 / (1024.0 * 1024.0);
                    let live_mib = m.live_vram_bytes as f64 / (1024.0 * 1024.0);
                    let label = if m.compiled {
                        format!("{} ({live_mib:.1}/{est_mib:.1} MiB)", m.display_name)
                    } else {
                        format!("{} [Lite — not compiled]", m.display_name)
                    };
                    let can_toggle = m.compiled && (m.enabled || m.preflight.fits);
                    let cb = ui.add_enabled(can_toggle, egui::Checkbox::new(&mut checked, label));
                    if cb.changed() {
                        action = Some(ModuleManagerAction::ToggleModule {
                            id: m.id,
                            enable: checked,
                        });
                    }
                });
                if m.compiled && !m.enabled && !m.preflight.fits {
                    if let Some(reason) = &m.preflight.reason {
                        ui.colored_label(egui::Color32::from_rgb(245, 175, 75), reason);
                    }
                    if let Some(lower_grid) = m.preflight.suggested_grid {
                        if ui
                            .button(format!("Lower grid ({lower_grid:?}) & enable"))
                            .clicked()
                        {
                            action = Some(ModuleManagerAction::LowerGridAndEnable {
                                id: m.id,
                                new_grid: lower_grid,
                            });
                        }
                    }
                }
            }
            if let Some(warn) = &state.last_warning {
                ui.colored_label(egui::Color32::from_rgb(245, 145, 85), warn);
            }
        });
    action
}
