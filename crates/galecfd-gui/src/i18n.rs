//! Internationalization (i18n) support for GaleCFD across 25 languages with compact OFL subset fallback fonts.

use galecfd_geo::GeometryPreset;
use galecfd_lbm::{
    AreaMode, FanCategory, FlowRegime, FluidPreset, GridPreset, GroundMode, PorousPreset,
    SimulationMode, SolarActivity, TurbulenceModel,
};
use std::sync::{Arc, OnceLock};

#[cfg(not(target_arch = "wasm32"))]
use std::path::PathBuf;

static I18N_FALLBACK_FONT: &[u8] =
    include_bytes!("../../../assets/fonts/galecfd_i18n_fallback.ttf");

/// Supported UI languages (ordered consistently with documentation and selectors).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(usize)]
pub enum Lang {
    En = 0,
    ZhCn = 1,
    ZhTw = 2,
    Es = 3,
    Ru = 4,
    Fr = 5,
    De = 6,
    Pt = 7,
    Ja = 8,
    Ko = 9,
    It = 10,
    Tr = 11,
    Pl = 12,
    Nl = 13,
    Id = 14,
    Vi = 15,
    Uk = 16,
    Cs = 17,
    Sv = 18,
    Ro = 19,
    El = 20,
    Hu = 21,
    Fi = 22,
    Nb = 23,
    Da = 24,
}

impl Lang {
    /// All 25 supported languages in canonical selector order.
    pub const ALL: &'static [Self] = &[
        Self::En,
        Self::ZhCn,
        Self::ZhTw,
        Self::Es,
        Self::Ru,
        Self::Fr,
        Self::De,
        Self::Pt,
        Self::Ja,
        Self::Ko,
        Self::It,
        Self::Tr,
        Self::Pl,
        Self::Nl,
        Self::Id,
        Self::Vi,
        Self::Uk,
        Self::Cs,
        Self::Sv,
        Self::Ro,
        Self::El,
        Self::Hu,
        Self::Fi,
        Self::Nb,
        Self::Da,
    ];

    /// Canonical BCP-47 / file code matching `crates/aero-app/locales/<code>.txt`.
    #[must_use]
    pub const fn code(self) -> &'static str {
        match self {
            Self::En => "en",
            Self::ZhCn => "zh-CN",
            Self::ZhTw => "zh-TW",
            Self::Es => "es",
            Self::Ru => "ru",
            Self::Fr => "fr",
            Self::De => "de",
            Self::Pt => "pt",
            Self::Ja => "ja",
            Self::Ko => "ko",
            Self::It => "it",
            Self::Tr => "tr",
            Self::Pl => "pl",
            Self::Nl => "nl",
            Self::Id => "id",
            Self::Vi => "vi",
            Self::Uk => "uk",
            Self::Cs => "cs",
            Self::Sv => "sv",
            Self::Ro => "ro",
            Self::El => "el",
            Self::Hu => "hu",
            Self::Fi => "fi",
            Self::Nb => "nb",
            Self::Da => "da",
        }
    }

    /// Native language name (autonym) displayed in UI language pickers.
    #[must_use]
    pub const fn autonym(self) -> &'static str {
        match self {
            Self::En => "English",
            Self::ZhCn => "简体中文",
            Self::ZhTw => "繁體中文",
            Self::Es => "Español",
            Self::Ru => "Русский",
            Self::Fr => "Français",
            Self::De => "Deutsch",
            Self::Pt => "Português",
            Self::Ja => "日本語",
            Self::Ko => "한국어",
            Self::It => "Italiano",
            Self::Tr => "Türkçe",
            Self::Pl => "Polski",
            Self::Nl => "Nederlands",
            Self::Id => "Bahasa Indonesia",
            Self::Vi => "Tiếng Việt",
            Self::Uk => "Українська",
            Self::Cs => "Čeština",
            Self::Sv => "Svenska",
            Self::Ro => "Română",
            Self::El => "Ελληνικά",
            Self::Hu => "Magyar",
            Self::Fi => "Suomi",
            Self::Nb => "Norsk",
            Self::Da => "Dansk",
        }
    }

    /// Parses BCP-47 tags (`zh-Hans-CN`, `pt-BR`), POSIX locales (`ru_RU.UTF-8`), or short codes.
    #[must_use]
    pub fn from_locale_str(raw: &str) -> Option<Self> {
        let trimmed = raw.trim();
        if trimmed.is_empty() {
            return None;
        }
        let no_enc = trimmed.split('.').next().unwrap_or("");
        let no_mod = no_enc.split('@').next().unwrap_or("");
        let norm = no_mod.trim().replace('_', "-").to_ascii_lowercase();
        if norm.is_empty() || norm == "c" || norm == "posix" {
            return None;
        }
        if norm == "zh" || norm.starts_with("zh-") {
            if norm.contains("-tw")
                || norm.contains("-hk")
                || norm.contains("-mo")
                || norm.contains("-hant")
            {
                return Some(Self::ZhTw);
            }
            return Some(Self::ZhCn);
        }
        let primary = norm.split('-').next().unwrap_or("");
        match primary {
            "en" => Some(Self::En),
            "es" => Some(Self::Es),
            "ru" => Some(Self::Ru),
            "fr" => Some(Self::Fr),
            "de" => Some(Self::De),
            "pt" => Some(Self::Pt),
            "ja" => Some(Self::Ja),
            "ko" => Some(Self::Ko),
            "it" => Some(Self::It),
            "tr" => Some(Self::Tr),
            "pl" => Some(Self::Pl),
            "nl" => Some(Self::Nl),
            "id" | "in" => Some(Self::Id),
            "vi" => Some(Self::Vi),
            "uk" => Some(Self::Uk),
            "cs" => Some(Self::Cs),
            "sv" => Some(Self::Sv),
            "ro" => Some(Self::Ro),
            "el" => Some(Self::El),
            "hu" => Some(Self::Hu),
            "fi" => Some(Self::Fi),
            "nb" | "no" | "nn" => Some(Self::Nb),
            "da" => Some(Self::Da),
            _ => None,
        }
    }

    /// Parses a locale string, falling back to `Lang::En` if unrecognized.
    #[must_use]
    pub fn parse_or_default(raw: &str) -> Self {
        Self::from_locale_str(raw).unwrap_or(Self::En)
    }

    /// Looks up the localized string for `key`, falling back cleanly to `Lang::En`.
    #[must_use]
    pub fn tr(self, key: TextKey) -> &'static str {
        let table = locale_table(self);
        if let Some(val) = table.get(key as usize).filter(|s| !s.is_empty()) {
            return val.as_str();
        }
        let en = locale_table(Self::En);
        en.get(key as usize).map_or("", String::as_str)
    }

    /// Localized display name for a built-in geometry preset (preserving CLI `.label()` intact).
    #[must_use]
    pub fn geometry_preset(self, preset: GeometryPreset) -> &'static str {
        let key = match preset {
            GeometryPreset::Naca0012 => TextKey::PresetNaca0012,
            GeometryPreset::Naca2412 => TextKey::PresetNaca2412,
            GeometryPreset::Naca4412 => TextKey::PresetNaca4412,
            GeometryPreset::SlottedFlap => TextKey::PresetSlottedFlap,
            GeometryPreset::SupercriticalSc20714 => TextKey::PresetSc20714,
            GeometryPreset::EpplerE387 => TextKey::PresetEpplerE387,
            GeometryPreset::Sphere => TextKey::PresetSphere,
            GeometryPreset::Cylinder => TextKey::PresetCylinder,
            GeometryPreset::CoolingDuct => TextKey::PresetCoolingDuct,
            GeometryPreset::PrinterDuct5015 => TextKey::PresetPrinterDuct5015,
            GeometryPreset::ServerChassis2U => TextKey::PresetServerChassis2u,
            GeometryPreset::FpvWing => TextKey::PresetFpvWing,
            GeometryPreset::Ahmed25 => TextKey::PresetAhmed25,
            GeometryPreset::Ahmed25Stilts => TextKey::PresetAhmed25Stilts,
            GeometryPreset::Ahmed35Stilts => TextKey::PresetAhmed35Stilts,
            GeometryPreset::Cube => TextKey::PresetCube,
            GeometryPreset::FlatPlate90 => TextKey::PresetFlatPlate90,
        };
        self.tr(key)
    }

    /// Localized display name for a lattice grid resolution preset.
    #[must_use]
    pub fn grid_preset(self, grid: GridPreset) -> &'static str {
        let key = match grid {
            GridPreset::Fast => TextKey::GridFast,
            GridPreset::Default => TextKey::GridDefault,
            GridPreset::High => TextKey::GridHigh,
            GridPreset::Ultra => TextKey::GridUltra,
            GridPreset::UltraPlus => TextKey::GridUltraPlus,
            GridPreset::Custom(..) => TextKey::GridCustom,
        };
        self.tr(key)
    }

    /// Localized display name for a cooling-fan catalog category.
    #[must_use]
    pub fn fan_category(self, cat: FanCategory) -> &'static str {
        let key = match cat {
            FanCategory::Printers3d => TextKey::FanCatPrinters3d,
            FanCategory::PcCasesRadiators => TextKey::FanCatPcCases,
            FanCategory::NasHomeServers => TextKey::FanCatNas,
            FanCategory::ServersDataCenters => TextKey::FanCatServers,
            FanCategory::Custom => TextKey::FanCatCustom,
        };
        self.tr(key)
    }

    /// Localized display name for a ground boundary condition.
    #[must_use]
    pub fn ground_mode(self, mode: GroundMode) -> &'static str {
        let key = match mode {
            GroundMode::FreeSlip => TextKey::GroundFreeSlip,
            GroundMode::StationaryWall => TextKey::GroundStationary,
            GroundMode::MovingBelt => TextKey::GroundMovingBelt,
        };
        self.tr(key)
    }

    /// Localized display name for a turbulence / wall model.
    #[must_use]
    pub fn turbulence_model(self, model: TurbulenceModel) -> &'static str {
        let key = match model {
            TurbulenceModel::Auto => TextKey::TurbAuto,
            TurbulenceModel::None => TextKey::TurbLaminar,
            TurbulenceModel::Wale => TextKey::TurbWale,
            TurbulenceModel::WaleWallModeled => TextKey::TurbWmles,
            TurbulenceModel::Smagorinsky => TextKey::TurbSmagorinsky,
        };
        self.tr(key)
    }

    /// Localized display name for a simulation mode.
    #[must_use]
    pub fn sim_mode(self, mode: SimulationMode) -> &'static str {
        match mode {
            SimulationMode::ExternalTunnel => self.tr(TextKey::SimExternalTunnel),
            SimulationMode::InternalFlow => self.tr(TextKey::SimInternalFan),
        }
    }

    /// Localized display name for a force-normalization reference area mode.
    #[must_use]
    pub fn area_mode(self, mode: AreaMode) -> &'static str {
        match mode {
            AreaMode::Frontal => self.tr(TextKey::AreaFrontal),
            AreaMode::Planform => self.tr(TextKey::AreaPlanform),
        }
    }

    /// Localized display name for a working fluid preset.
    #[must_use]
    pub fn fluid_preset(self, preset: FluidPreset) -> &'static str {
        let key = match preset {
            FluidPreset::AirAtmosphere => TextKey::FluidAir,
            FluidPreset::Water => TextKey::FluidWater,
            FluidPreset::WaterGlycol50 => TextKey::FluidWaterGlycol,
            FluidPreset::DielectricOil => TextKey::FluidDielectricOil,
            FluidPreset::Helium => TextKey::FluidHelium,
            FluidPreset::Argon => TextKey::FluidArgon,
            FluidPreset::MarsCo2 => TextKey::FluidMarsCo2,
            FluidPreset::Methane => TextKey::FluidMethane,
            FluidPreset::Custom => TextKey::FluidCustom,
        };
        self.tr(key)
    }

    /// Localized display name for upper-atmosphere solar activity level.
    #[must_use]
    pub fn solar_activity(self, solar: SolarActivity) -> &'static str {
        match solar {
            SolarActivity::Low => self.tr(TextKey::SolarLow),
            SolarActivity::Nominal => self.tr(TextKey::SolarNominal),
            SolarActivity::High => self.tr(TextKey::SolarHigh),
        }
    }

    /// Localized display name for Knudsen gasdynamics flow regime.
    #[must_use]
    pub fn flow_regime(self, regime: FlowRegime) -> &'static str {
        match regime {
            FlowRegime::Continuum => self.tr(TextKey::RegimeContinuum),
            FlowRegime::SlipFlow => self.tr(TextKey::RegimeSlip),
            FlowRegime::Transitional => self.tr(TextKey::RegimeTransitional),
            FlowRegime::FreeMolecular => self.tr(TextKey::RegimeFreeMolecular),
        }
    }

    /// Localized display name for a porous medium preset.
    #[must_use]
    pub fn porous_preset(self, preset: PorousPreset) -> &'static str {
        let key = match preset {
            PorousPreset::DustFilter => TextKey::PorousPresetDustFilter,
            PorousPreset::PerforatedPanel => TextKey::PorousPresetPerforated,
            PorousPreset::Radiator240 => TextKey::PorousPresetRadiator240,
            PorousPreset::Radiator360 => TextKey::PorousPresetRadiator360,
            PorousPreset::Honeycomb => TextKey::PorousPresetHoneycomb,
            PorousPreset::Custom => TextKey::PorousPresetCustom,
        };
        self.tr(key)
    }
}

macro_rules! define_text_keys {
    ($($variant:ident => $name:literal),+ $(,)?) => {
        /// Strongly-typed UI translation keys matching `crates/aero-app/locales/*.txt`.
        #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
        #[repr(usize)]
        pub enum TextKey {
            $($variant,)+
        }

        impl TextKey {
            pub const ALL: &'static [Self] = &[
                $(Self::$variant,)+
            ];

            pub const COUNT: usize = Self::ALL.len();

            #[must_use]
            pub const fn as_str(self) -> &'static str {
                match self {
                    $(Self::$variant => $name,)+
                }
            }

            #[must_use]
            pub fn from_key(raw: &str) -> Option<Self> {
                match raw {
                    $($name => Some(Self::$variant),)+
                    _ => None,
                }
            }
        }
    };
}

define_text_keys! {
    WindowTitle => "window_title",
    LangTooltip => "lang_tooltip",
    Tab3d => "tab_3d",
    Tab2d => "tab_2d",
    Dismiss => "dismiss",
    Play => "play",
    Pause => "pause",
    ResetFlow => "reset_flow",
    ResetCam => "reset_cam",
    Reset => "reset",
    ControlsHint3d => "controls_hint_3d",
    StepsPerFrame => "steps_per_frame",
    ModelGeometryHeader => "model_geometry_header",
    OpenEllipsis => "open_ellipsis",
    ExtrudeDepthM => "extrude_depth_m",
    ReExtrude => "re_extrude",
    To2d => "to_2d",
    BlockageWarningFmt => "blockage_warning_fmt",
    MeshInfoFmt => "mesh_info_fmt",
    PresetNaca0012 => "preset_naca0012",
    PresetNaca2412 => "preset_naca2412",
    PresetNaca4412 => "preset_naca4412",
    PresetSlottedFlap => "preset_slotted_flap",
    PresetSc20714 => "preset_sc20714",
    PresetEpplerE387 => "preset_eppler_e387",
    PresetSphere => "preset_sphere",
    PresetCylinder => "preset_cylinder",
    PresetCoolingDuct => "preset_cooling_duct",
    PresetPrinterDuct5015 => "preset_printer_duct_5015",
    PresetServerChassis2u => "preset_server_chassis_2u",
    PresetFpvWing => "preset_fpv_wing",
    PresetAhmed25 => "preset_ahmed25",
    PresetAhmed25Stilts => "preset_ahmed25_stilts",
    PresetAhmed35Stilts => "preset_ahmed35_stilts",
    PresetCube => "preset_cube",
    PresetFlatPlate90 => "preset_flat_plate90",
    SimModeHeader => "sim_mode_header",
    SimExternalTunnel => "sim_external_tunnel",
    SimInternalFan => "sim_internal_fan",
    FanPqHeader => "fan_pq_header",
    FanCategoryLabel => "fan_category_label",
    FanCatPrinters3d => "fan_cat_printers3d",
    FanCatPcCases => "fan_cat_pc_cases",
    FanCatNas => "fan_cat_nas",
    FanCatServers => "fan_cat_servers",
    FanCatCustom => "fan_cat_custom",
    FanAxial => "fan_axial",
    FanBlower => "fan_blower",
    FanWhMm => "fan_wh_mm",
    FanDiaMm => "fan_dia_mm",
    ApplyCustomFan => "apply_custom_fan",
    FanModelLabel => "fan_model_label",
    FanPwmSlider => "fan_pwm_slider",
    FanPortAxisLabel => "fan_port_axis_label",
    FanPosLabel => "fan_pos_label",
    Apply => "apply",
    TunnelParamsHeader => "tunnel_params_header",
    AoaDegSlider => "aoa_deg_slider",
    SpeedMsSlider => "speed_ms_slider",
    GridLabel => "grid_label",
    GridFast => "grid_fast",
    GridDefault => "grid_default",
    GridHigh => "grid_high",
    GridUltra => "grid_ultra",
    GridUltraPlus => "grid_ultra_plus",
    GridCustom => "grid_custom",
    NestedRefinement => "nested_refinement",
    ViewLabel => "view_label",
    ViewFine => "view_fine",
    ViewCoarse => "view_coarse",
    GroundModeLabel => "ground_mode_label",
    GroundFreeSlip => "ground_free_slip",
    GroundStationary => "ground_stationary",
    GroundMovingBelt => "ground_moving_belt",
    TurbulenceLabel => "turbulence_label",
    TurbAuto => "turb_auto",
    TurbLaminar => "turb_laminar",
    TurbWale => "turb_wale",
    TurbWmles => "turb_wmles",
    TurbSmagorinsky => "turb_smagorinsky",
    PrecisionLabel => "precision_label",
    PrecisionF16 => "precision_f16",
    RefAreaLabel => "ref_area_label",
    AreaFrontal => "area_frontal",
    AreaPlanform => "area_planform",
    VisualizationHeader => "visualization_header",
    VisMesh => "vis_mesh",
    VisTunnel => "vis_tunnel",
    VisCutZ => "vis_cut_z",
    VisCutY => "vis_cut_y",
    VisCutYHeight => "vis_cut_y_height",
    SurfaceCp => "surface_cp",
    SurfaceMetallic => "surface_metallic",
    StreamlinesGpu => "streamlines_gpu",
    EmitterFocus => "emitter_focus",
    EmitterRake => "emitter_rake",
    EmitterGrid => "emitter_grid",
    EmitterFanPorts => "emitter_fan_ports",
    ColorVelocity => "color_velocity",
    ColorCp => "color_cp",
    TrailSlider => "trail_slider",
    QCriterionVortices => "q_criterion_vortices",
    SwirlOmegaX => "swirl_omega_x",
    SpeedMagU => "speed_mag_u",
    QThresholdSlider => "q_threshold_slider",
    VortexOpacitySlider => "vortex_opacity_slider",
    CuttingPlanesHeader => "cutting_planes_header",
    InternalTelemetryHeader => "internal_telemetry_header",
    InternalStatsLine1Fmt => "internal_stats_line1_fmt",
    InternalStatsLine2Fmt => "internal_stats_line2_fmt",
    InternalStatsLine3Fmt => "internal_stats_line3_fmt",
    InternalStatsNodata => "internal_stats_nodata",
    PlotFlowQ => "plot_flow_q",
    PlotSystemRq2 => "plot_system_rq2",
    PlotOperatingPoint => "plot_operating_point",
    AeroTelemetryHeader => "aero_telemetry_header",
    AeroForcesFmt => "aero_forces_fmt",
    ExportCsv => "export_csv",
    SnapshotPng => "snapshot_png",
    RecordGif => "record_gif",
    StopGifFmt => "stop_gif_fmt",
    SaveLog => "save_log",
    ReportBug => "report_bug",
    Stats3dFmt => "stats_3d_fmt",
    OpenDxfSvg => "open_dxf_svg",
    DefaultCylinder => "default_cylinder",
    ExtrudeTo3d => "extrude_to_3d",
    Profile2dFmt => "profile_2d_fmt",
    Aoa2dSlider => "aoa_2d_slider",
    Vis2dVorticity => "vis2d_vorticity",
    Vis2dVelocity => "vis2d_velocity",
    BrushRadiusSlider => "brush_radius_slider",
    BrushHint2d => "brush_hint_2d",
    Stats2dFmt => "stats_2d_fmt",
    FilterCadModels => "filter_cad_models",
    FilterLogText => "filter_log_text",
    FilterAnimatedGif => "filter_animated_gif",
    ErrInternalAlloc => "err_internal_alloc",
    ErrNestedFailed => "err_nested_failed",
    ErrGridAlloc => "err_grid_alloc",
    ErrSolverReset => "err_solver_reset",
    ErrRasterize2d => "err_rasterize_2d",
    ErrExtrudeFailed => "err_extrude_failed",
    ErrLoadFile => "err_load_file",
    ErrSnapshotFailed => "err_snapshot_failed",
    ErrGifStartFailed => "err_gif_start_failed",
    ErrGifSaveFailed => "err_gif_save_failed",
    ErrGifFrameFailed => "err_gif_frame_failed",
    ErrCsvExportFailed => "err_csv_export_failed",
    ErrLogExportFailed => "err_log_export_failed",
    ErrInstability => "err_instability",
    StatusLoaded2dProfile => "status_loaded_2d_profile",
    StatusExtruded => "status_extruded",
    StatusLoadedFile => "status_loaded_file",
    StatusLoadedPreset => "status_loaded_preset",
    StatusSavedFile => "status_saved_file",
    StatusRecordingGif => "status_recording_gif",
    StatusSavedGif => "status_saved_gif",
    StatusExportedFile => "status_exported_file",
    StatusSavedLog => "status_saved_log",
    StatusLiveLog => "status_live_log",
    StatusWasmSnapshotHint => "status_wasm_snapshot_hint",
    WebPresetsLabel => "web_presets_label",
    WebLoadCadLabel => "web_load_cad_label",
    ProjectHeader => "project_header",
    SaveProjectBtn => "save_project_btn",
    LoadProjectBtn => "load_project_btn",
    FilterProjectFiles => "filter_project_files",
    StatusSavedProject => "status_saved_project",
    StatusLoadedProject => "status_loaded_project",
    ErrProjectSave => "err_project_save",
    ErrProjectLoad => "err_project_load",
    SceneTreeHeader => "scene_tree_header",
    AddBodyBtn => "add_body_btn",
    RemoveBodyBtn => "remove_body_btn",
    BodyRoleLabel => "body_role_label",
    RoleSolid => "role_solid",
    RoleFan => "role_fan",
    RolePorous => "role_porous",
    RoleInletPatch => "role_inlet_patch",
    RoleOutletPatch => "role_outlet_patch",
    TranslateLabel => "translate_label",
    RotateDegLabel => "rotate_deg_label",
    ScaleLabel => "scale_label",
    MirrorLabel => "mirror_label",
    ApplyAssemblyBtn => "apply_assembly_btn",
    PartsCountFmt => "parts_count_fmt",
    FluidMediumHeader => "fluid_medium_header",
    FluidPresetLabel => "fluid_preset_label",
    FluidAir => "fluid_air",
    FluidWater => "fluid_water",
    FluidWaterGlycol => "fluid_water_glycol",
    FluidDielectricOil => "fluid_dielectric_oil",
    FluidHelium => "fluid_helium",
    FluidArgon => "fluid_argon",
    FluidMarsCo2 => "fluid_mars_co2",
    FluidMethane => "fluid_methane",
    FluidCustom => "fluid_custom",
    AltitudeKmSlider => "altitude_km_slider",
    SolarActivityLabel => "solar_activity_label",
    SolarLow => "solar_low",
    SolarNominal => "solar_nominal",
    SolarHigh => "solar_high",
    FluidTempSlider => "fluid_temp_slider",
    FluidDensityInput => "fluid_density_input",
    FluidViscosityInput => "fluid_viscosity_input",
    FluidSoundSpeedInput => "fluid_sound_speed_input",
    FluidStatsFmt => "fluid_stats_fmt",
    KnudsenRegimeFmt => "knudsen_regime_fmt",
    RegimeContinuum => "regime_continuum",
    RegimeSlip => "regime_slip",
    RegimeTransitional => "regime_transitional",
    RegimeFreeMolecular => "regime_free_molecular",
    KnSlipWarning => "kn_slip_warning",
    KnRarefiedWarning => "kn_rarefied_warning",
    MultiFanHeader => "multi_fan_header",
    AddFanBtn => "add_fan_btn",
    RemoveFanBtn => "remove_fan_btn",
    FanRoleLabel => "fan_role_label",
    FanRoleIntake => "fan_role_intake",
    FanRoleExhaust => "fan_role_exhaust",
    PqEditorHeader => "pq_editor_header",
    AddPqPointBtn => "add_pq_point_btn",
    ClearPqPointsBtn => "clear_pq_points_btn",
    MassFlowFmt => "mass_flow_fmt",
    DuctBcHeader => "duct_bc_header",
    DuctInletModeLabel => "duct_inlet_mode_label",
    DuctOutletModeLabel => "duct_outlet_mode_label",
    DuctModeDefault => "duct_mode_default",
    DuctModeMassFlow => "duct_mode_mass_flow",
    DuctModePressure => "duct_mode_pressure",
    MassFlowKgSLabel => "mass_flow_kg_s_label",
    GaugePressurePaLabel => "gauge_pressure_pa_label",
    PorousMediaHeader => "porous_media_header",
    AddPorousBtn => "add_porous_btn",
    RemovePorousBtn => "remove_porous_btn",
    PorousPresetLabel => "porous_preset_label",
    PorousPresetDustFilter => "porous_preset_dust_filter",
    PorousPresetPerforated => "porous_preset_perforated",
    PorousPresetRadiator240 => "porous_preset_radiator240",
    PorousPresetRadiator360 => "porous_preset_radiator360",
    PorousPresetHoneycomb => "porous_preset_honeycomb",
    PorousPresetCustom => "porous_preset_custom",
    PorousShapeBox => "porous_shape_box",
    PorousShapeCylinder => "porous_shape_cylinder",
    PorousAnisotropic => "porous_anisotropic",
    PassiveScalarHeader => "passive_scalar_header",
    EnablePassiveScalar => "enable_passive_scalar",
    SchmidtSlider => "schmidt_slider",
    ScalarSourceLabel => "scalar_source_label",
    ScalarSourceInlet => "scalar_source_inlet",
    ScalarSourceTopHalf => "scalar_source_top_half",
    ScalarSourceFanPorts => "scalar_source_fan_ports",
    ScalarSourceBox => "scalar_source_box",
    AmbientRhSlider => "ambient_rh_slider",
    SourceRhSlider => "source_rh_slider",
    HumidityReadoutFmt => "humidity_readout_fmt",
    ResetScalarBtn => "reset_scalar_btn",
    VisScalarSmoke => "vis_scalar_smoke",
    ProbesHeader => "probes_header",
    PointProbeEnable => "point_probe_enable",
    LineRakeEnable => "line_rake_enable",
    ExportRakeCsvBtn => "export_rake_csv_btn",
    FluxPlanesHeader => "flux_planes_header",
    AddFluxPlaneBtn => "add_flux_plane_btn",
    RemoveFluxPlaneBtn => "remove_flux_plane_btn",
    ProbeReadoutFmt => "probe_readout_fmt",
    FluxReadoutFmt => "flux_readout_fmt",
    ProbeInSolid => "probe_in_solid",
    ClipBoxHeader => "clip_box_header",
    EnableClipBox => "enable_clip_box",
    ResetClipBoxBtn => "reset_clip_box_btn",
    RefLengthLabel => "ref_length_label",
    ScaleWarningFmt => "scale_warning_fmt",
    UseMeshScaleBtn => "use_mesh_scale_btn",
    FluidIsLiquidCheckbox => "fluid_is_liquid_checkbox",
    MarsNominalNote => "mars_nominal_note",
    MachWarningFmt => "mach_warning_fmt",
    F16LowDragWarningFmt => "f16_low_drag_warning_fmt",
    LiquidCompressWarningFmt => "liquid_compress_warning_fmt",
    ScalarNestedNote => "scalar_nested_note",
}

const LOCALE_SOURCES: [&str; 25] = [
    include_str!("../locales/en.txt"),
    include_str!("../locales/zh-CN.txt"),
    include_str!("../locales/zh-TW.txt"),
    include_str!("../locales/es.txt"),
    include_str!("../locales/ru.txt"),
    include_str!("../locales/fr.txt"),
    include_str!("../locales/de.txt"),
    include_str!("../locales/pt.txt"),
    include_str!("../locales/ja.txt"),
    include_str!("../locales/ko.txt"),
    include_str!("../locales/it.txt"),
    include_str!("../locales/tr.txt"),
    include_str!("../locales/pl.txt"),
    include_str!("../locales/nl.txt"),
    include_str!("../locales/id.txt"),
    include_str!("../locales/vi.txt"),
    include_str!("../locales/uk.txt"),
    include_str!("../locales/cs.txt"),
    include_str!("../locales/sv.txt"),
    include_str!("../locales/ro.txt"),
    include_str!("../locales/el.txt"),
    include_str!("../locales/hu.txt"),
    include_str!("../locales/fi.txt"),
    include_str!("../locales/nb.txt"),
    include_str!("../locales/da.txt"),
];

static LOCALE_TABLES: [OnceLock<Vec<String>>; 25] = [const { OnceLock::new() }; 25];

fn build_locale_table(raw: &str) -> Vec<String> {
    let mut table = vec![String::new(); TextKey::COUNT];
    for line in raw.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        if let Some((k, v)) = trimmed.split_once('=') {
            if let Some(key) = TextKey::from_key(k.trim()) {
                let val = v.trim();
                if let Some(slot) = table.get_mut(key as usize) {
                    *slot = val.to_string();
                }
            }
        }
    }
    table
}

fn locale_table(lang: Lang) -> &'static [String] {
    LOCALE_TABLES[lang as usize].get_or_init(|| build_locale_table(LOCALE_SOURCES[lang as usize]))
}

/// Formats positional `{0}`, `{1}`, ... placeholders in a single pass.
#[must_use]
pub fn fmt_args(template: &str, args: &[&str]) -> String {
    let mut out = String::with_capacity(template.len() + 16);
    let bytes = template.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        if i + 2 < bytes.len()
            && bytes[i] == b'{'
            && bytes[i + 1].is_ascii_digit()
            && bytes[i + 2] == b'}'
        {
            let idx = (bytes[i + 1] - b'0') as usize;
            if let Some(arg) = args.get(idx) {
                out.push_str(arg);
                i += 3;
                continue;
            }
        }
        let ch_len = template[i..].chars().next().map_or(1, char::len_utf8);
        out.push_str(&template[i..i + ch_len]);
        i += ch_len;
    }
    out
}

/// Formats a single-argument localized template (`{0}`).
#[must_use]
pub fn fmt1(template: &str, a0: &str) -> String {
    fmt_args(template, &[a0])
}

/// Formats a two-argument localized template (`{0}`, `{1}`).
#[must_use]
pub fn fmt2(template: &str, a0: &str, a1: &str) -> String {
    fmt_args(template, &[a0, a1])
}

/// Formats a three-argument localized template (`{0}`, `{1}`, `{2}`).
#[must_use]
pub fn fmt3(template: &str, a0: &str, a1: &str, a2: &str) -> String {
    fmt_args(template, &[a0, a1, a2])
}

/// Formats a five-argument localized template (`{0}`..`{4}`).
#[must_use]
pub fn fmt5(template: &str, a0: &str, a1: &str, a2: &str, a3: &str, a4: &str) -> String {
    fmt_args(template, &[a0, a1, a2, a3, a4])
}

/// Installs the compact OFL CJK/Vietnamese fallback font after `egui`'s default `Ubuntu-Light` / `Hack`.
pub fn install_i18n_fonts(ctx: &egui::Context) {
    let mut fonts = egui::FontDefinitions::default();
    fonts.font_data.insert(
        "galecfd_i18n_fallback".to_owned(),
        Arc::new(egui::FontData::from_static(I18N_FALLBACK_FONT)),
    );
    if let Some(prop) = fonts.families.get_mut(&egui::FontFamily::Proportional) {
        let insert_idx = prop
            .iter()
            .position(|name| name == "Ubuntu-Light")
            .map_or(prop.len(), |idx| idx + 1);
        prop.insert(insert_idx, "galecfd_i18n_fallback".to_owned());
    }
    if let Some(mono) = fonts.families.get_mut(&egui::FontFamily::Monospace) {
        let insert_idx = mono
            .iter()
            .position(|name| name == "Hack")
            .map_or(mono.len(), |idx| idx + 1);
        mono.insert(insert_idx, "galecfd_i18n_fallback".to_owned());
    }
    ctx.set_fonts(fonts);
}

#[cfg(not(target_arch = "wasm32"))]
fn resolve_config_dir() -> Option<PathBuf> {
    #[cfg(target_os = "windows")]
    {
        let base = std::env::var_os("APPDATA")
            .filter(|v| !v.is_empty())
            .map(PathBuf::from)
            .or_else(|| {
                std::env::var_os("LOCALAPPDATA")
                    .filter(|v| !v.is_empty())
                    .map(PathBuf::from)
            })?;
        return Some(base.join("GaleCFD"));
    }
    #[cfg(target_os = "macos")]
    {
        let home = std::env::var_os("HOME")
            .filter(|v| !v.is_empty())
            .map(PathBuf::from)?;
        return Some(
            home.join("Library")
                .join("Application Support")
                .join("GaleCFD"),
        );
    }
    #[cfg(all(not(target_os = "windows"), not(target_os = "macos")))]
    {
        if let Some(xdg) = std::env::var_os("XDG_CONFIG_HOME").filter(|v| !v.is_empty()) {
            return Some(PathBuf::from(xdg).join("galecfd"));
        }
        let home = std::env::var_os("HOME")
            .filter(|v| !v.is_empty())
            .map(PathBuf::from)?;
        Some(home.join(".config").join("galecfd"))
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn lang_config_path() -> Option<PathBuf> {
    resolve_config_dir().map(|dir| dir.join("lang.txt"))
}

#[cfg(all(not(target_arch = "wasm32"), target_os = "windows"))]
fn windows_user_locale() -> Option<String> {
    #[link(name = "kernel32")]
    extern "system" {
        fn GetUserDefaultLocaleName(lp_locale_name: *mut u16, cch_locale_name: i32) -> i32;
    }
    let mut buf = [0u16; 85];
    // SAFETY: `buf` is a writable stack buffer of 85 UTF-16 code units (LOCALE_NAME_MAX_LENGTH).
    let len = unsafe { GetUserDefaultLocaleName(buf.as_mut_ptr(), buf.len() as i32) };
    if len > 1 {
        String::from_utf16(&buf[..(len as usize - 1)]).ok()
    } else {
        None
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn detect_native_env_lang() -> Option<Lang> {
    for var in ["LC_ALL", "LC_MESSAGES", "LANG"] {
        if let Ok(val) = std::env::var(var) {
            let trimmed = val.trim();
            if !trimmed.is_empty() {
                if var == "LC_ALL"
                    && (trimmed.eq_ignore_ascii_case("C") || trimmed.eq_ignore_ascii_case("POSIX"))
                {
                    return Some(Lang::En);
                }
                if let Some(lang) = Lang::from_locale_str(trimmed) {
                    return Some(lang);
                }
            }
        }
    }
    if let Ok(list) = std::env::var("LANGUAGE") {
        for item in list.split(':') {
            if let Some(lang) = Lang::from_locale_str(item) {
                return Some(lang);
            }
        }
    }
    #[cfg(target_os = "windows")]
    if let Some(win_loc) = windows_user_locale() {
        if let Some(lang) = Lang::from_locale_str(&win_loc) {
            return Some(lang);
        }
    }
    None
}

#[cfg(target_arch = "wasm32")]
fn web_local_storage() -> Option<web_sys::Storage> {
    web_sys::window()?.local_storage().ok().flatten()
}

/// Detects initial UI language: user-saved preference -> OS/browser locale -> English.
#[must_use]
pub fn detect_initial_lang() -> Lang {
    #[cfg(not(target_arch = "wasm32"))]
    {
        if let Some(path) = lang_config_path() {
            if let Ok(saved) = std::fs::read_to_string(path) {
                if let Some(lang) = Lang::from_locale_str(&saved) {
                    return lang;
                }
            }
        }
        detect_native_env_lang().unwrap_or(Lang::En)
    }

    #[cfg(target_arch = "wasm32")]
    {
        if let Some(storage) = web_local_storage() {
            if let Ok(Some(saved)) = storage.get_item("galecfd_lang") {
                if let Some(lang) = Lang::from_locale_str(&saved) {
                    return lang;
                }
            }
        }
        if let Some(win) = web_sys::window() {
            let nav = win.navigator();
            let langs = nav.languages();
            for i in 0..langs.length() {
                if let Some(tag) = langs.get(i).as_string() {
                    if let Some(lang) = Lang::from_locale_str(&tag) {
                        return lang;
                    }
                }
            }
            if let Some(tag) = nav.language() {
                if let Some(lang) = Lang::from_locale_str(&tag) {
                    return lang;
                }
            }
        }
        Lang::En
    }
}

/// Persists user language choice to native config dir or browser `localStorage`.
pub fn save_preferred_lang(lang: Lang) {
    #[cfg(not(target_arch = "wasm32"))]
    {
        if let Some(path) = lang_config_path() {
            if let Some(parent) = path.parent() {
                let _ = std::fs::create_dir_all(parent);
            }
            let _ = std::fs::write(path, format!("{}\n", lang.code()));
        }
    }

    #[cfg(target_arch = "wasm32")]
    {
        if let Some(storage) = web_local_storage() {
            let _ = storage.set_item("galecfd_lang", lang.code());
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::{BTreeSet, HashMap};

    fn parse_raw_entries(lang: Lang) -> HashMap<String, String> {
        let mut map = HashMap::new();
        for (idx, line) in LOCALE_SOURCES[lang as usize].lines().enumerate() {
            let trimmed = line.trim();
            if trimmed.is_empty() || trimmed.starts_with('#') {
                continue;
            }
            let (k, v) = trimmed
                .split_once('=')
                .unwrap_or_else(|| panic!("{}:{} missing '='", lang.code(), idx + 1));
            let key = k.trim().to_string();
            let val = v.trim().to_string();
            assert!(
                TextKey::from_key(&key).is_some(),
                "{}: unknown key `{key}`",
                lang.code()
            );
            assert!(!val.is_empty(), "{}: empty value for `{key}`", lang.code());
            let prev = map.insert(key.clone(), val);
            assert!(prev.is_none(), "{}: duplicate key `{key}`", lang.code());
        }
        map
    }

    fn collect_placeholders(s: &str) -> BTreeSet<u8> {
        let bytes = s.as_bytes();
        let mut set = BTreeSet::new();
        let mut i = 0;
        while i + 2 < bytes.len() {
            if bytes[i] == b'{' && bytes[i + 1].is_ascii_digit() && bytes[i + 2] == b'}' {
                set.insert(bytes[i + 1]);
                i += 3;
            } else {
                i += 1;
            }
        }
        set
    }

    #[test]
    fn all_25_locales_complete_non_empty_and_matching_placeholders() {
        assert_eq!(Lang::ALL.len(), 25);
        let en = parse_raw_entries(Lang::En);
        assert_eq!(en.len(), TextKey::COUNT);

        for &lang in Lang::ALL {
            let entries = parse_raw_entries(lang);
            for &key in TextKey::ALL {
                let k = key.as_str();
                let val = entries
                    .get(k)
                    .unwrap_or_else(|| panic!("{}: missing key `{k}`", lang.code()));
                let en_val = &en[k];
                assert_eq!(
                    collect_placeholders(val),
                    collect_placeholders(en_val),
                    "{}: placeholder mismatch on `{k}` (`{val}` vs `{en_val}`)",
                    lang.code()
                );
            }
        }
    }

    #[test]
    fn locale_parsing_handles_bcp47_posix_and_fallbacks() {
        assert_eq!(Lang::from_locale_str("en"), Some(Lang::En));
        assert_eq!(Lang::from_locale_str("en-US"), Some(Lang::En));
        assert_eq!(Lang::from_locale_str("ru-RU"), Some(Lang::Ru));
        assert_eq!(Lang::from_locale_str("ru_RU.UTF-8"), Some(Lang::Ru));
        assert_eq!(Lang::from_locale_str("zh-Hans-CN"), Some(Lang::ZhCn));
        assert_eq!(Lang::from_locale_str("zh_CN.UTF-8"), Some(Lang::ZhCn));
        assert_eq!(Lang::from_locale_str("zh-Hant-TW"), Some(Lang::ZhTw));
        assert_eq!(Lang::from_locale_str("zh-HK"), Some(Lang::ZhTw));
        assert_eq!(Lang::from_locale_str("pt-BR"), Some(Lang::Pt));
        assert_eq!(Lang::from_locale_str("nb-NO"), Some(Lang::Nb));
        assert_eq!(Lang::from_locale_str("no"), Some(Lang::Nb));
        assert_eq!(Lang::from_locale_str("id-ID"), Some(Lang::Id));
        assert_eq!(Lang::from_locale_str("vi-VN"), Some(Lang::Vi));
        assert_eq!(Lang::from_locale_str("uk_UA"), Some(Lang::Uk));
        assert_eq!(Lang::from_locale_str("el-GR"), Some(Lang::El));
        assert_eq!(Lang::from_locale_str("da_DK.utf8"), Some(Lang::Da));
        assert_eq!(Lang::from_locale_str("C"), None);
        assert_eq!(Lang::from_locale_str("POSIX"), None);
        assert_eq!(Lang::from_locale_str(""), None);
        assert_eq!(Lang::from_locale_str("xx-YY"), None);
        assert_eq!(Lang::parse_or_default("unknown-TAG"), Lang::En);
    }

    #[test]
    fn all_25_locales_have_100_percent_glyph_coverage_in_egui() {
        let ctx = egui::Context::default();
        install_i18n_fonts(&ctx);
        let _ = ctx.run(egui::RawInput::default(), |_| {});

        let mut chars: BTreeSet<char> = BTreeSet::new();
        chars.insert('🌐');
        for &lang in Lang::ALL {
            for ch in lang.autonym().chars() {
                if !ch.is_whitespace() {
                    chars.insert(ch);
                }
            }
            for &key in TextKey::ALL {
                for ch in lang.tr(key).chars() {
                    if !ch.is_whitespace() {
                        chars.insert(ch);
                    }
                }
            }
        }

        ctx.fonts_mut(|fonts| {
            let prop_id = egui::FontId::proportional(14.0);
            let mono_id = egui::FontId::monospace(14.0);
            let mut missing_prop = Vec::new();
            let mut missing_mono = Vec::new();
            for &ch in &chars {
                if !fonts.has_glyph(&prop_id, ch) {
                    missing_prop.push(format!("{ch} (U+{:04X})", ch as u32));
                }
                if !fonts.has_glyph(&mono_id, ch) {
                    missing_mono.push(format!("{ch} (U+{:04X})", ch as u32));
                }
            }
            assert!(
                missing_prop.is_empty(),
                "Missing Proportional glyphs in egui: {:?}",
                missing_prop
            );
            assert!(
                missing_mono.is_empty(),
                "Missing Monospace glyphs in egui: {:?}",
                missing_mono
            );
        });
    }

    #[test]
    fn enum_labels_and_formatting_preserve_cli_english_stability() {
        for &lang in Lang::ALL {
            for &p in GeometryPreset::ALL {
                assert!(!lang.geometry_preset(p).is_empty());
            }
            for g in [
                GridPreset::Fast,
                GridPreset::Default,
                GridPreset::High,
                GridPreset::Ultra,
                GridPreset::UltraPlus,
                GridPreset::Custom(64, 32, 32),
            ] {
                assert!(!lang.grid_preset(g).is_empty());
            }
            for &c in FanCategory::ALL {
                assert!(!lang.fan_category(c).is_empty());
            }
            for gm in [
                GroundMode::FreeSlip,
                GroundMode::StationaryWall,
                GroundMode::MovingBelt,
            ] {
                assert!(!lang.ground_mode(gm).is_empty());
            }
            for tm in [
                TurbulenceModel::Auto,
                TurbulenceModel::None,
                TurbulenceModel::Wale,
                TurbulenceModel::WaleWallModeled,
                TurbulenceModel::Smagorinsky,
            ] {
                assert!(!lang.turbulence_model(tm).is_empty());
            }
            assert!(!lang.sim_mode(SimulationMode::ExternalTunnel).is_empty());
            assert!(!lang.sim_mode(SimulationMode::InternalFlow).is_empty());
            assert!(!lang.area_mode(AreaMode::Frontal).is_empty());
            assert!(!lang.area_mode(AreaMode::Planform).is_empty());
            for &fp in FluidPreset::ALL {
                assert!(!lang.fluid_preset(fp).is_empty());
            }
            for &sa in SolarActivity::ALL {
                assert!(!lang.solar_activity(sa).is_empty());
            }
            for fr in [
                FlowRegime::Continuum,
                FlowRegime::SlipFlow,
                FlowRegime::Transitional,
                FlowRegime::FreeMolecular,
            ] {
                assert!(!lang.flow_regime(fr).is_empty());
            }
            for &pp in PorousPreset::ALL {
                assert!(!lang.porous_preset(pp).is_empty());
            }
        }

        // Verify aero-core / aero-geo CLI `.label()` remain English.
        assert_eq!(
            GeometryPreset::SlottedFlap.label(),
            "Slotted Flap (High-Lift)"
        );
        assert_eq!(GridPreset::Default.label(), "Default (256×128×128)");

        // Single-pass formatter avoids cascading substitution when an arg contains `{1}`.
        assert_eq!(
            fmt2("File {0} error: {1}", "bad_{1}.stl", "parse"),
            "File bad_{1}.stl error: parse"
        );
    }
}
