//! Interactive desktop & WebGPU wind-tunnel UI (`winit` + `wgpu` + `egui` + `egui-wgpu`).

use crate::i18n::{
    detect_initial_lang, fmt1, fmt2, fmt3, fmt5, install_i18n_fonts, save_preferred_lang, Lang,
    TextKey,
};
use crate::panels::{
    build_auto_nested_for_gui, draw_module_manager_section, draw_task_profile_strip,
    ModuleManagerAction, ModuleManagerState, ModuleRuntimeInfo, TaskProfile,
};
use anyhow::Result;
use egui_plot::{Legend, Line, LineStyle, MarkerShape, Plot, PlotPoints, Points};
#[cfg(not(target_arch = "wasm32"))]
use galecfd_cli::cli::{write_telemetry_csv, AreaCli, CliArgs, Vis3dScalarCli};
use galecfd_geo::{
    load_3mf_bytes, load_mesh_bytes, load_vector2d_bytes, voxelize_mesh, GeometryPreset, Mesh,
    TransformConfig, Vector2D, VoxelGrid,
};
use galecfd_gpu::GpuError;
use galecfd_lbm::{
    fan_presets_in_category, find_fan_preset, AreaMode, DuctBoundaryConfig, DuctInletMode,
    DuctOutletMode, FanCategory, FanPort, FanPortRole, FanShape, FanSpec, FlowAxis, FlowRegime,
    FluidPreset, FluidSpec, FluxPlaneSpec, ForceSample, GpuContext, GridPreset, GroundMode,
    InternalFlowTelemetry, Lbm2dConfig, Lbm2dSolver, Lbm3dConfig, Lbm3dSolver, LineRakeSpec,
    NestedGridSolver, PassiveScalarConfig, PointProbeSpec, PorousPreset, PorousShape, PorousZone,
    ProbeEvalRequest, ProbeEvalResults, ProbeEvaluator, ScalarSourceMode, SimulationMode,
    SolarActivity, StoragePrecision, TurbulenceModel, MAX_FAN_PORTS, MAX_POROUS_ZONES,
};
#[cfg(not(target_arch = "wasm32"))]
use galecfd_lbm::{AutoOctreeConfig, SparseOctreeSolver};
use galecfd_project::{
    preset_to_code, BodyRole, JsonVal, ObjectTransform, ProjectFile, ProjectRuntimeSnapshot,
    SceneTree, SceneZoneBounds,
};
use galecfd_render::{
    ClipBox, Colormap, EmitterMode, MeshSurfaceMode, OrbitCamera, ParticleColorMode,
    QCriterionColorMode, RenderFieldView, RenderTarget, SceneOptions, SceneRenderer,
    SliceScalarMode, Vis2dMode, Vis2dRenderer,
};
#[cfg(not(target_arch = "wasm32"))]
use galecfd_render::{GifRecorder, OffscreenTarget};
use glam::Vec3;
use std::collections::VecDeque;
#[cfg(not(target_arch = "wasm32"))]
use std::path::PathBuf;
use std::sync::Arc;
#[cfg(not(target_arch = "wasm32"))]
use web_time::Duration;
use web_time::Instant;
#[cfg(not(target_arch = "wasm32"))]
use winit::application::ApplicationHandler;
#[cfg(not(target_arch = "wasm32"))]
use winit::dpi::LogicalSize;
use winit::event::WindowEvent;
#[cfg(not(target_arch = "wasm32"))]
use winit::event_loop::{ActiveEventLoop, EventLoop};
#[cfg(target_arch = "wasm32")]
use winit::window::Window;
#[cfg(not(target_arch = "wasm32"))]
use winit::window::{Window, WindowId};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum AppMode {
    Tunnel3D,
    Karman2D,
}

enum TunnelBackend {
    Single(Box<Lbm3dSolver>),
    Nested {
        solver: Box<NestedGridSolver>,
        fine_voxel: Box<VoxelGrid>,
    },
    #[cfg(not(target_arch = "wasm32"))]
    SparseOctree {
        solver: Box<SparseOctreeSolver>,
        pending_sample: Option<Box<ForceSample>>,
        last_amr_step: u64,
    },
}

impl TunnelBackend {
    fn active_lbm(&self, view_fine: bool) -> Option<&Lbm3dSolver> {
        match self {
            Self::Single(s) => Some(s),
            Self::Nested { solver, .. } => Some(if view_fine {
                solver.force_level()
            } else {
                solver.coarsest()
            }),
            #[cfg(not(target_arch = "wasm32"))]
            Self::SparseOctree { .. } => None,
        }
    }

    fn telemetry_lbm(&self) -> Option<&Lbm3dSolver> {
        match self {
            Self::Single(s) => Some(s),
            Self::Nested { solver, .. } => Some(solver.force_level()),
            #[cfg(not(target_arch = "wasm32"))]
            Self::SparseOctree { .. } => None,
        }
    }

    fn render_view(&self, view_fine: bool) -> RenderFieldView<'_> {
        match self {
            Self::Single(s) => RenderFieldView::from_lbm(s),
            Self::Nested { solver, .. } => RenderFieldView::from_lbm(if view_fine {
                solver.force_level()
            } else {
                solver.coarsest()
            }),
            #[cfg(not(target_arch = "wasm32"))]
            Self::SparseOctree { solver, .. } => RenderFieldView::from_octree(solver),
        }
    }

    fn active_mesh<'a>(&'a self, coarse_voxel: &'a VoxelGrid, view_fine: bool) -> &'a Mesh {
        match self {
            Self::Single(_) => &coarse_voxel.transformed_mesh,
            Self::Nested { fine_voxel, .. } => {
                if view_fine {
                    &fine_voxel.transformed_mesh
                } else {
                    &coarse_voxel.transformed_mesh
                }
            }
            #[cfg(not(target_arch = "wasm32"))]
            Self::SparseOctree { .. } => &coarse_voxel.transformed_mesh,
        }
    }

    fn telemetry_config(&self) -> &Lbm3dConfig {
        match self {
            Self::Single(s) => s.config(),
            Self::Nested { solver, .. } => solver.force_level().config(),
            #[cfg(not(target_arch = "wasm32"))]
            Self::SparseOctree { solver, .. } => solver.force_level_config(),
        }
    }

    fn step_count(&self) -> u64 {
        match self {
            Self::Single(s) => s.step_count(),
            Self::Nested { solver, .. } => solver.force_level().step_count(),
            #[cfg(not(target_arch = "wasm32"))]
            Self::SparseOctree { solver, .. } => solver.coarse_step_count(),
        }
    }

    fn passive_scalar_enabled(&self, view_fine: bool) -> bool {
        match self {
            Self::Single(s) => s.passive_scalar_enabled(),
            Self::Nested { solver, .. } => {
                if view_fine {
                    solver.force_level().passive_scalar_enabled()
                } else {
                    solver.coarsest().passive_scalar_enabled()
                }
            }
            #[cfg(not(target_arch = "wasm32"))]
            Self::SparseOctree { .. } => true, // Exposes live Octree Level heatmap via Scalar slice mode
        }
    }

    fn vram_bytes(&self) -> u64 {
        match self {
            Self::Single(s) => s.vram_bytes(),
            Self::Nested { solver, .. } => solver.total_vram_bytes(),
            #[cfg(not(target_arch = "wasm32"))]
            Self::SparseOctree { solver, .. } => solver.total_vram_bytes(),
        }
    }

    fn step_in_encoder(
        &mut self,
        encoder: &mut wgpu::CommandEncoder,
        steps: u32,
        reduce_forces: bool,
    ) -> f64 {
        match self {
            Self::Single(s) => {
                s.step_in_encoder(encoder, steps, reduce_forces);
                let c = s.config();
                f64::from(c.nx) * f64::from(c.ny) * f64::from(c.nz) * f64::from(steps)
            }
            Self::Nested { solver, .. } => {
                let coarse_steps = (steps / 2).clamp(1, 6);
                solver.step_in_encoder(encoder, coarse_steps, reduce_forces);
                let c0 = solver.coarsest().config();
                let c1 = solver.finest().config();
                (f64::from(c0.nx) * f64::from(c0.ny) * f64::from(c0.nz)
                    + 2.0 * f64::from(c1.nx) * f64::from(c1.ny) * f64::from(c1.nz))
                    * f64::from(coarse_steps)
            }
            #[cfg(not(target_arch = "wasm32"))]
            Self::SparseOctree { solver, .. } => {
                let coarse_steps = (steps / 2).clamp(1, 4);
                solver.step_in_encoder_gui(encoder, coarse_steps, reduce_forces)
            }
        }
    }

    fn schedule_force_readback(&mut self) {
        match self {
            Self::Single(s) => s.schedule_force_readback(),
            Self::Nested { solver, .. } => solver.schedule_force_readback(),
            #[cfg(not(target_arch = "wasm32"))]
            Self::SparseOctree {
                solver,
                pending_sample,
                ..
            } => {
                if let Ok(sample) = solver.read_last_force_sample_blocking() {
                    *pending_sample = Some(Box::new(sample));
                }
            }
        }
    }

    fn poll_force_sample(&mut self) -> Option<ForceSample> {
        match self {
            Self::Single(s) => s.poll_force_sample(),
            Self::Nested { solver, .. } => solver.poll_force_sample(),
            #[cfg(not(target_arch = "wasm32"))]
            Self::SparseOctree { pending_sample, .. } => pending_sample.take().map(|b| *b),
        }
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn maybe_adapt_octree_wake(&mut self) -> Option<String> {
        let Self::SparseOctree {
            solver,
            last_amr_step,
            ..
        } = self
        else {
            return None;
        };
        if !solver.dynamic_amr_enabled() {
            return None;
        }
        let step = solver.coarse_step_count();
        if step < last_amr_step.saturating_add(160) {
            return None;
        }
        *last_amr_step = step;
        let rep = solver.adapt_dynamic_amr().ok()?;
        if rep.refined_bricks == 0 && rep.coarsened_bricks == 0 {
            return None;
        }
        let sum = solver.summary();
        Some(format!(
            "Auto-Octree: {}L ({}x BL, y+~{:.1}, {:.1}x VRAM save, {} bricks, AMR +{}/-{})",
            sum.num_levels,
            sum.max_refinement_factor,
            sum.estimated_y_plus,
            rep.vram_savings_ratio,
            rep.total_active_bricks,
            rep.refined_bricks,
            rep.coarsened_bricks,
        ))
    }

    fn set_u_phys(&mut self, u_phys: f32) {
        match self {
            Self::Single(s) => s.set_u_phys(u_phys),
            Self::Nested { solver, .. } => solver.set_u_phys(u_phys),
            #[cfg(not(target_arch = "wasm32"))]
            Self::SparseOctree { solver, .. } => solver.set_u_phys(u_phys),
        }
    }

    fn set_l_phys(&mut self, l_phys: f32) {
        match self {
            Self::Single(s) => s.set_l_phys(l_phys),
            Self::Nested { solver, .. } => solver.set_l_phys(l_phys),
            #[cfg(not(target_arch = "wasm32"))]
            Self::SparseOctree { solver, .. } => solver.set_l_phys(l_phys),
        }
    }

    fn set_area_mode(&mut self, mode: AreaMode) {
        match self {
            Self::Single(s) => s.config_mut().area_mode = mode,
            Self::Nested { solver, .. } => solver.set_area_mode(mode),
            #[cfg(not(target_arch = "wasm32"))]
            Self::SparseOctree { solver, .. } => solver.set_area_mode(mode),
        }
    }

    fn set_internal_fan_pwm(&mut self, pwm: f32) {
        if let Self::Single(s) = self {
            s.set_internal_fan_pwm(pwm);
        }
    }

    fn last_internal_telemetry(&self) -> Option<InternalFlowTelemetry> {
        match self {
            Self::Single(s) => s.last_internal_telemetry(),
            Self::Nested { .. } => None,
            #[cfg(not(target_arch = "wasm32"))]
            Self::SparseOctree { .. } => None,
        }
    }

    fn set_fluid(&mut self, fluid: FluidSpec) {
        match self {
            Self::Single(s) => s.set_fluid(fluid),
            Self::Nested { solver, .. } => solver.set_fluid(fluid),
            #[cfg(not(target_arch = "wasm32"))]
            Self::SparseOctree { solver, .. } => solver.set_fluid(fluid),
        }
    }

    fn supports_zones_and_duct_bc(&self) -> bool {
        match self {
            Self::Single(s) => s.supports_zones_and_duct_bc(),
            Self::Nested { .. } => true,
            #[cfg(not(target_arch = "wasm32"))]
            Self::SparseOctree { .. } => false,
        }
    }

    fn set_porous_zones(&mut self, zones: Vec<PorousZone>) {
        match self {
            Self::Single(s) => s.set_porous_zones(zones),
            Self::Nested { solver, .. } => solver.set_porous_zones(zones),
            #[cfg(not(target_arch = "wasm32"))]
            Self::SparseOctree { .. } => {}
        }
    }

    fn set_duct_bc(&mut self, bc: DuctBoundaryConfig, sdf: Option<&[f32]>) {
        match self {
            Self::Single(s) => s.set_duct_bc(bc, sdf),
            Self::Nested { solver, .. } => solver.set_duct_bc(bc, sdf),
            #[cfg(not(target_arch = "wasm32"))]
            Self::SparseOctree { .. } => {}
        }
    }

    fn set_passive_scalar_config(
        &mut self,
        cfg: PassiveScalarConfig,
    ) -> std::result::Result<(), GpuError> {
        if let Self::Single(s) = self {
            s.set_passive_scalar_config(cfg)?;
        }
        Ok(())
    }

    fn reset_passive_scalar(&mut self) {
        if let Self::Single(s) = self {
            s.reset_passive_scalar();
        }
    }
}

#[cfg(not(target_arch = "wasm32"))]
struct GifCaptureSession {
    recorder: GifRecorder,
    texture: wgpu::Texture,
    view: wgpu::TextureView,
    readback: wgpu::Buffer,
    width: u32,
    height: u32,
    padded_row: u32,
    last_capture: Option<Instant>,
}

#[cfg(not(target_arch = "wasm32"))]
fn unpack_surface_rgba(
    padded: &[u8],
    width: u32,
    height: u32,
    padded_row: u32,
    format: wgpu::TextureFormat,
) -> Vec<u8> {
    let mut rgba = Vec::with_capacity((width * height * 4) as usize);
    let is_bgra = matches!(
        format,
        wgpu::TextureFormat::Bgra8Unorm | wgpu::TextureFormat::Bgra8UnormSrgb
    );
    let row_bytes = (width * 4) as usize;
    let stride = padded_row as usize;
    for y in 0..height as usize {
        let row = &padded[y * stride..y * stride + row_bytes];
        if is_bgra {
            for px in row.as_chunks::<4>().0 {
                rgba.extend_from_slice(&[px[2], px[1], px[0], px[3]]);
            }
        } else {
            rgba.extend_from_slice(row);
        }
    }
    rgba
}

pub(crate) struct RenderState {
    // Drop `egui_winit` (smithay-clipboard) and render/solver resources before `surface`, `gpu`, and `window`.
    egui_winit: egui_winit::State,
    egui_ctx: egui::Context,
    egui_renderer: egui_wgpu::Renderer,

    app_mode: AppMode,

    // 2D LBM & vector profile mode state
    solver2d: Lbm2dSolver,
    vis2d: Vis2dRenderer,
    vis2d_mode: Vis2dMode,
    reynolds_2d: f32,
    u_lb_2d: f32,
    brush_radius: f32,
    loaded_vector2d: Option<Vector2D>,
    extrude_depth_m: f32,
    aoa_2d_deg: f32,

    // 3D wind-tunnel mode state
    preset: GeometryPreset,
    is_custom_mesh: bool,
    sim_mode: SimulationMode,
    raw_mesh: Mesh,
    voxel: VoxelGrid,
    grid_preset: GridPreset,
    backend: TunnelBackend,
    nested_enabled: bool,
    nested_view_fine: bool,
    ground_mode: GroundMode,
    turbulence_mode: TurbulenceModel,
    scene: SceneRenderer,
    camera: OrbitCamera,
    scene_opts: SceneOptions,
    cutaway_y_enabled: bool,
    cutaway_y_frac: f32,
    aoa_deg: f32,
    u_phys: f32,
    l_phys: f32,
    l_phys_overridden: bool,
    u_lb_override: Option<f32>,
    re_override: Option<f32>,
    imported_extent_x_m: Option<f32>,
    area_mode: AreaMode,

    // Internal flow / fan P–Q controls
    fan_category: FanCategory,
    selected_fan_id: String,
    fan_pwm_pct: f32,
    fan_axis: FlowAxis,
    fan_center_norm: [f32; 3],
    fan_center_overridden: bool,
    custom_is_blower: bool,
    custom_dim_a_mm: f32,
    custom_dim_b_mm: f32,
    custom_q_cfm: f32,
    custom_p_pa: f32,
    custom_swirl: f32,

    // Stage 1: Multi-body assembly, real fluids, multi-fans, porous media, scalar, probes
    scene_tree: SceneTree,
    selected_object_id: Option<u16>,
    append_next_mesh: bool,
    fluid_preset: FluidPreset,
    altitude_km: f64,
    solar_activity: SolarActivity,
    fluid_temp_c: f64,
    fluid: FluidSpec,
    fan_ports: Vec<FanPort>,
    use_custom_fan_array: bool,
    selected_fan_idx: usize,
    duct_bc: DuctBoundaryConfig,
    duct_mass_flow_val: f64,
    duct_inlet_p_val: f64,
    duct_outlet_p_val: f64,
    porous_zones: Vec<PorousZone>,
    selected_porous_idx: usize,
    passive_scalar: PassiveScalarConfig,
    probe_eval: ProbeEvaluator,
    point_probe_enabled: bool,
    point_probe: PointProbeSpec,
    line_rake_enabled: bool,
    line_rake: LineRakeSpec,
    flux_planes: Vec<FluxPlaneSpec>,
    probe_results: ProbeEvalResults,
    unknown_modules: std::collections::BTreeMap<String, JsonVal>,
    module_mgr: ModuleManagerState,
    #[cfg(feature = "thermal")]
    thermal_ui: crate::panels::thermal_panel::ThermalUiState,
    #[cfg(feature = "multiphase")]
    multiphase_ui: crate::panels::multiphase_panel::MultiphaseUiState,
    #[cfg(feature = "rotors")]
    rotors_ui: crate::panels::rotors_panel::RotorsUiState,
    #[cfg(feature = "rarefied")]
    rarefied_ui: crate::panels::rarefied_panel::RarefiedUiState,
    #[cfg(feature = "fsi")]
    fsi_ui: crate::panels::fsi_panel::FsiUiState,
    #[cfg(feature = "opt")]
    opt_ui: crate::panels::opt_panel::OptUiState,

    error_banner: Option<String>,
    status_banner: Option<String>,
    lang: Lang,

    // Live telemetry & recording
    telemetry_history: VecDeque<ForceSample>,
    all_telemetry: Vec<ForceSample>,
    internal_history: VecDeque<InternalFlowTelemetry>,
    all_internal_telemetry: Vec<InternalFlowTelemetry>,
    #[cfg(not(target_arch = "wasm32"))]
    gif_capture: Option<GifCaptureSession>,
    frame_counter: u64,

    paused: bool,
    steps_per_frame_3d: u32,
    steps_per_frame_2d: u32,
    last_frame: Instant,
    fps_ema: f64,
    mlups_ema: f64,

    surface: wgpu::Surface<'static>,
    config: wgpu::SurfaceConfiguration,
    gpu: GpuContext,
    window: Arc<Window>,
}

#[derive(Default)]
struct SidebarActions {
    reset_2d: bool,
    reset_2d_cylinder: bool,
    reapply_2d_vector: bool,
    reextrude_3d_vector: bool,
    rebuild_3d: Option<bool>,
    rebind_nested_view: bool,
    selected_preset: Option<GeometryPreset>,
    selected_grid: Option<GridPreset>,
    open_file_clicked: bool,
    add_body_clicked: bool,
    save_project_clicked: bool,
    load_project_clicked: bool,
    export_csv_clicked: bool,
    export_rake_csv_clicked: bool,
    save_png_clicked: bool,
    toggle_gif_clicked: bool,
    save_log_clicked: bool,
    new_lang: Option<Lang>,
    paint_2d: Option<(f32, f32, bool)>,
    fluid_changed: bool,
    l_phys_changed: bool,
    fan_ports_changed: bool,
    duct_bc_changed: bool,
    porous_changed: bool,
    scalar_changed: bool,
    scalar_reset_clicked: bool,
    remove_object_id: Option<u16>,
    module_action: Option<ModuleManagerAction>,
    thermal_changed: bool,
}

struct SidebarModel<'a> {
    lang: Lang,
    module_mgr: &'a ModuleManagerState,
    module_infos: &'a [ModuleRuntimeInfo],
    #[cfg(feature = "thermal")]
    thermal_ui: &'a mut crate::panels::thermal_panel::ThermalUiState,
    #[cfg(feature = "multiphase")]
    multiphase_ui: &'a mut crate::panels::multiphase_panel::MultiphaseUiState,
    #[cfg(feature = "rotors")]
    rotors_ui: &'a mut crate::panels::rotors_panel::RotorsUiState,
    #[cfg(feature = "rarefied")]
    rarefied_ui: &'a mut crate::panels::rarefied_panel::RarefiedUiState,
    #[cfg(feature = "fsi")]
    fsi_ui: &'a mut crate::panels::fsi_panel::FsiUiState,
    #[cfg(feature = "opt")]
    opt_ui: &'a mut crate::panels::opt_panel::OptUiState,
    app_mode: &'a mut AppMode,
    error_banner: &'a mut Option<String>,
    status_banner: &'a Option<String>,
    paused: &'a mut bool,
    steps_per_frame_3d: &'a mut u32,
    steps_per_frame_2d: &'a mut u32,
    preset: &'a mut GeometryPreset,
    mesh_name: &'a str,
    blockage_ratio: f64,
    blockage_warning: bool,
    vector2d_summary: Option<(&'a str, usize)>,
    extrude_depth_m: &'a mut f32,
    aoa_2d_deg: &'a mut f32,
    sim_mode: &'a mut SimulationMode,
    fan_category: &'a mut FanCategory,
    selected_fan_id: &'a mut String,
    current_fan: &'a FanSpec,
    custom_is_blower: &'a mut bool,
    custom_dim_a_mm: &'a mut f32,
    custom_dim_b_mm: &'a mut f32,
    custom_q_cfm: &'a mut f32,
    custom_p_pa: &'a mut f32,
    fan_pwm_pct: &'a mut f32,
    fan_axis: &'a mut FlowAxis,
    fan_center_norm: &'a mut [f32; 3],
    fan_center_overridden: &'a mut bool,
    aoa_deg: &'a mut f32,
    u_phys: &'a mut f32,
    grid_preset: &'a mut GridPreset,
    nested_enabled: &'a mut bool,
    has_nested_backend: bool,
    nested_view_fine: &'a mut bool,
    ground_mode: &'a mut GroundMode,
    turbulence_mode: &'a mut TurbulenceModel,
    area_mode: &'a mut AreaMode,
    scene_opts: &'a mut SceneOptions,
    camera: &'a mut OrbitCamera,
    cutaway_y_enabled: &'a mut bool,
    cutaway_y_frac: &'a mut f32,
    internal_history: &'a VecDeque<InternalFlowTelemetry>,
    telemetry_history: &'a VecDeque<ForceSample>,
    active_fan_ports: usize,
    #[cfg_attr(target_arch = "wasm32", allow(dead_code))]
    gif_frames: Option<u32>,
    step_count_3d: u64,
    effective_re_3d: f64,
    step_count_2d: u64,
    fps_ema: f64,
    mlups_ema: f64,
    vram_mib: f64,
    reynolds_2d: &'a mut f32,
    u_lb_2d: &'a mut f32,
    vis2d_mode: &'a mut Vis2dMode,
    brush_radius: &'a mut f32,
    // Stage 1 fields
    scene_tree: &'a mut SceneTree,
    selected_object_id: &'a mut Option<u16>,
    fluid_preset: &'a mut FluidPreset,
    altitude_km: &'a mut f64,
    solar_activity: &'a mut SolarActivity,
    fluid_temp_c: &'a mut f64,
    fluid: &'a mut FluidSpec,
    l_phys: &'a mut f32,
    l_phys_overridden: &'a mut bool,
    imported_extent_x_m: Option<f32>,
    tau_0_3d: f32,
    mass_drift_pct_3d: Option<f64>,
    fan_ports: &'a mut Vec<FanPort>,
    use_custom_fan_array: &'a mut bool,
    selected_fan_idx: &'a mut usize,
    duct_bc: &'a mut DuctBoundaryConfig,
    duct_mass_flow_val: &'a mut f64,
    duct_inlet_p_val: &'a mut f64,
    duct_outlet_p_val: &'a mut f64,
    porous_zones: &'a mut Vec<PorousZone>,
    selected_porous_idx: &'a mut usize,
    passive_scalar: &'a mut PassiveScalarConfig,
    point_probe_enabled: &'a mut bool,
    point_probe: &'a mut PointProbeSpec,
    line_rake_enabled: &'a mut bool,
    line_rake: &'a mut LineRakeSpec,
    flux_planes: &'a mut Vec<FluxPlaneSpec>,
    probe_results: &'a ProbeEvalResults,
}

fn labeled_combo(
    ui: &mut egui::Ui,
    id: &str,
    label: &str,
    selected_text: &str,
    add_contents: impl FnOnce(&mut egui::Ui),
) {
    ui.horizontal_wrapped(|ui| {
        ui.label(label);
        egui::ComboBox::from_id_salt(id)
            .width(175.0)
            .truncate()
            .selected_text(selected_text)
            .show_ui(ui, add_contents);
    });
}

fn format_role_label(lang: Lang, role: BodyRole) -> String {
    match role {
        BodyRole::Solid => lang.tr(TextKey::RoleSolid).to_string(),
        BodyRole::FanZone(i) => format!("{} #{i}", lang.tr(TextKey::RoleFan)),
        BodyRole::PorousZone(i) => format!("{} #{i}", lang.tr(TextKey::RolePorous)),
        BodyRole::InletPatch => lang.tr(TextKey::RoleInletPatch).to_string(),
        BodyRole::OutletPatch => lang.tr(TextKey::RoleOutletPatch).to_string(),
    }
}

fn draw_project_and_scene_tree_section(
    ui: &mut egui::Ui,
    m: &mut SidebarModel<'_>,
    act: &mut SidebarActions,
) {
    let lang = m.lang;
    ui.collapsing(lang.tr(TextKey::ProjectHeader), |ui| {
        ui.horizontal_wrapped(|ui| {
            if ui.button(lang.tr(TextKey::SaveProjectBtn)).clicked() {
                act.save_project_clicked = true;
            }
            if ui.button(lang.tr(TextKey::LoadProjectBtn)).clicked() {
                act.load_project_clicked = true;
            }
        });
    });

    ui.collapsing(lang.tr(TextKey::SceneTreeHeader), |ui| {
        ui.horizontal_wrapped(|ui| {
            ui.label(fmt1(
                lang.tr(TextKey::PartsCountFmt),
                &m.scene_tree.objects.len().to_string(),
            ));
            if ui.button(lang.tr(TextKey::AddBodyBtn)).clicked() {
                act.add_body_clicked = true;
            }
            if ui.button(lang.tr(TextKey::ApplyAssemblyBtn)).clicked() {
                act.rebuild_3d = Some(true);
            }
        });

        let mut remove_cand: Option<u16> = None;
        let can_remove = m.scene_tree.objects.len() > 1;
        for obj in &mut m.scene_tree.objects {
            let is_sel = *m.selected_object_id == Some(obj.id);
            ui.horizontal(|ui| {
                ui.checkbox(&mut obj.visible, "");
                if ui
                    .selectable_label(is_sel, format!("#{} {}", obj.id, obj.name))
                    .clicked()
                {
                    *m.selected_object_id = Some(obj.id);
                }
                if can_remove && ui.small_button("×").clicked() {
                    remove_cand = Some(obj.id);
                }
            });
        }
        if let Some(id) = remove_cand {
            act.remove_object_id = Some(id);
        }

        if let Some(sel_id) = *m.selected_object_id {
            if let Some(obj) = m.scene_tree.objects.iter_mut().find(|o| o.id == sel_id) {
                ui.separator();
                labeled_combo(
                    ui,
                    "body-role-combo",
                    lang.tr(TextKey::BodyRoleLabel),
                    &format_role_label(lang, obj.role),
                    |ui| {
                        let candidates = [
                            BodyRole::Solid,
                            BodyRole::FanZone(0),
                            BodyRole::PorousZone(0),
                            BodyRole::PorousZone(1),
                            BodyRole::InletPatch,
                            BodyRole::OutletPatch,
                        ];
                        for cand in candidates {
                            ui.selectable_value(&mut obj.role, cand, format_role_label(lang, cand));
                        }
                    },
                );
                ui.horizontal_wrapped(|ui| {
                    ui.label(lang.tr(TextKey::TranslateLabel));
                    ui.add(
                        egui::DragValue::new(&mut obj.transform.translate[0])
                            .speed(0.05)
                            .prefix("x "),
                    );
                    ui.add(
                        egui::DragValue::new(&mut obj.transform.translate[1])
                            .speed(0.05)
                            .prefix("y "),
                    );
                    ui.add(
                        egui::DragValue::new(&mut obj.transform.translate[2])
                            .speed(0.05)
                            .prefix("z "),
                    );
                });
                ui.horizontal_wrapped(|ui| {
                    ui.label(lang.tr(TextKey::RotateDegLabel));
                    ui.add(
                        egui::DragValue::new(&mut obj.transform.rotate_deg[0])
                            .range(-360.0..=360.0)
                            .speed(1.0)
                            .prefix("rx "),
                    );
                    ui.add(
                        egui::DragValue::new(&mut obj.transform.rotate_deg[1])
                            .range(-360.0..=360.0)
                            .speed(1.0)
                            .prefix("ry "),
                    );
                    ui.add(
                        egui::DragValue::new(&mut obj.transform.rotate_deg[2])
                            .range(-360.0..=360.0)
                            .speed(1.0)
                            .prefix("rz "),
                    );
                });
                ui.horizontal_wrapped(|ui| {
                    ui.label(lang.tr(TextKey::ScaleLabel));
                    ui.add(
                        egui::DragValue::new(&mut obj.transform.scale[0])
                            .range(0.01..=100.0)
                            .speed(0.02)
                            .prefix("x "),
                    );
                    ui.add(
                        egui::DragValue::new(&mut obj.transform.scale[1])
                            .range(0.01..=100.0)
                            .speed(0.02)
                            .prefix("y "),
                    );
                    ui.add(
                        egui::DragValue::new(&mut obj.transform.scale[2])
                            .range(0.01..=100.0)
                            .speed(0.02)
                            .prefix("z "),
                    );
                });
                ui.horizontal_wrapped(|ui| {
                    ui.label(lang.tr(TextKey::MirrorLabel));
                    ui.checkbox(&mut obj.transform.mirror[0], "X");
                    ui.checkbox(&mut obj.transform.mirror[1], "Y");
                    ui.checkbox(&mut obj.transform.mirror[2], "Z");
                });
            }
        }
    });
}

/// Returns `Some(ext_x)` when imported external geometry X-extent differs by >20% from `l_phys`.
fn mesh_scale_differs_from_l_phys(
    extent_x_m: Option<f32>,
    l_phys: f32,
    sim_mode: SimulationMode,
    l_phys_overridden: bool,
) -> Option<f32> {
    if sim_mode != SimulationMode::ExternalTunnel || l_phys_overridden {
        return None;
    }
    let ext_x = extent_x_m?;
    if ext_x.is_finite() && ext_x > 1.0e-5 && ((ext_x - l_phys).abs() / l_phys.max(1.0e-5)) > 0.20 {
        Some(ext_x)
    } else {
        None
    }
}

/// Synchronizes edited custom gas/liquid parameters with consistent thermophysics and `is_liquid`.
fn apply_custom_fluid_edits(fluid: &mut FluidSpec, was_liquid: bool) {
    if fluid.is_liquid && !was_liquid && fluid.density_kg_m3 < 50.0 {
        *fluid = FluidSpec::custom_liquid(998.2, 1.002e-3, 293.15, 1482.0);
        return;
    }
    if fluid.is_liquid {
        *fluid = FluidSpec::custom_liquid(
            fluid.density_kg_m3,
            fluid.dynamic_viscosity_pa_s,
            fluid.temperature_k,
            fluid.speed_of_sound_ms,
        );
        return;
    }
    if was_liquid && (fluid.density_kg_m3 - 998.2).abs() < 1.0 {
        *fluid = FluidSpec::custom(1.225, 1.8375e-5, 288.15, 101_325.0, 1.4);
        return;
    }
    let rho = fluid.density_kg_m3.clamp(1.0e-15, 25_000.0);
    let a = fluid.speed_of_sound_ms.clamp(50.0, 5_000.0);
    let g = fluid.gamma.clamp(1.001, 2.0);
    let p_pa = (rho * a * a / g).clamp(1.0e-12, 1.0e9);
    *fluid = FluidSpec::custom(
        rho,
        fluid.dynamic_viscosity_pa_s,
        fluid.temperature_k,
        p_pa,
        g,
    );
}

fn draw_ref_length_control(ui: &mut egui::Ui, m: &mut SidebarModel<'_>, act: &mut SidebarActions) {
    let lang = m.lang;
    ui.horizontal_wrapped(|ui| {
        ui.label(lang.tr(TextKey::RefLengthLabel));
        if ui
            .add(
                egui::DragValue::new(m.l_phys)
                    .range(1.0e-4..=500.0)
                    .speed(0.01)
                    .suffix(" m"),
            )
            .changed()
        {
            *m.l_phys_overridden = true;
            act.l_phys_changed = true;
        }
    });
}

fn draw_fluid_atmosphere_section(
    ui: &mut egui::Ui,
    m: &mut SidebarModel<'_>,
    act: &mut SidebarActions,
) {
    let lang = m.lang;
    ui.collapsing(lang.tr(TextKey::FluidMediumHeader), |ui| {
        let mut recompute = false;
        labeled_combo(
            ui,
            "fluid-preset-box",
            lang.tr(TextKey::FluidPresetLabel),
            lang.fluid_preset(*m.fluid_preset),
            |ui| {
                for &fp in FluidPreset::ALL {
                    if ui
                        .selectable_value(m.fluid_preset, fp, lang.fluid_preset(fp))
                        .changed()
                    {
                        recompute = true;
                    }
                }
            },
        );

        match *m.fluid_preset {
            FluidPreset::AirAtmosphere => {
                if ui
                    .add(
                        egui::Slider::new(m.altitude_km, 0.0..=1500.0)
                            .step_by(0.5)
                            .text(lang.tr(TextKey::AltitudeKmSlider)),
                    )
                    .changed()
                {
                    recompute = true;
                }
                if *m.altitude_km > 85.0 {
                    labeled_combo(
                        ui,
                        "solar-activity-box",
                        lang.tr(TextKey::SolarActivityLabel),
                        lang.solar_activity(*m.solar_activity),
                        |ui| {
                            for &sa in SolarActivity::ALL {
                                if ui
                                    .selectable_value(m.solar_activity, sa, lang.solar_activity(sa))
                                    .changed()
                                {
                                    recompute = true;
                                }
                            }
                        },
                    );
                }
            }
            FluidPreset::MarsCo2 => {
                ui.small(lang.tr(TextKey::MarsNominalNote));
            }
            FluidPreset::Custom => {
                let was_liquid = m.fluid.is_liquid;
                let mut custom_changed = ui
                    .checkbox(
                        &mut m.fluid.is_liquid,
                        lang.tr(TextKey::FluidIsLiquidCheckbox),
                    )
                    .changed();
                custom_changed |= ui
                    .horizontal_wrapped(|ui| {
                        ui.label(lang.tr(TextKey::FluidDensityInput));
                        ui.add(
                            egui::DragValue::new(&mut m.fluid.density_kg_m3)
                                .range(1.0e-15..=25_000.0)
                                .speed(0.1),
                        )
                        .changed()
                    })
                    .inner;
                custom_changed |= ui
                    .horizontal_wrapped(|ui| {
                        ui.label(lang.tr(TextKey::FluidViscosityInput));
                        ui.add(
                            egui::DragValue::new(&mut m.fluid.dynamic_viscosity_pa_s)
                                .range(1.0e-8..=100.0)
                                .speed(1.0e-6),
                        )
                        .changed()
                    })
                    .inner;
                custom_changed |= ui
                    .horizontal_wrapped(|ui| {
                        ui.label(lang.tr(TextKey::FluidSoundSpeedInput));
                        ui.add(
                            egui::DragValue::new(&mut m.fluid.speed_of_sound_ms)
                                .range(50.0..=5000.0)
                                .speed(5.0),
                        )
                        .changed()
                    })
                    .inner;
                if custom_changed {
                    apply_custom_fluid_edits(m.fluid, was_liquid);
                    act.fluid_changed = true;
                }
            }
            _ => {
                let (t_min, t_max) = match *m.fluid_preset {
                    FluidPreset::Water => (0.0, 100.0),
                    FluidPreset::WaterGlycol50 => (-35.0, 110.0),
                    _ => (-100.0, 300.0),
                };
                *m.fluid_temp_c = m.fluid_temp_c.clamp(t_min, t_max);
                if ui
                    .add(
                        egui::Slider::new(m.fluid_temp_c, t_min..=t_max)
                            .text(lang.tr(TextKey::FluidTempSlider)),
                    )
                    .changed()
                {
                    recompute = true;
                }
            }
        }

        if recompute && *m.fluid_preset != FluidPreset::Custom {
            *m.fluid = FluidSpec::from_preset(
                *m.fluid_preset,
                *m.altitude_km,
                *m.solar_activity,
                *m.fluid_temp_c,
            );
            act.fluid_changed = true;
        }

        ui.small(fmt3(
            lang.tr(TextKey::FluidStatsFmt),
            &FluidSpec::format_density_kg_m3(m.fluid.density_kg_m3),
            &format!("{:.3e}", m.fluid.dynamic_viscosity_pa_s),
            &format!("{:.1}", m.fluid.speed_of_sound_ms),
        ));

        let l_ref = f64::from((*m.l_phys).max(1.0e-5));
        let kn = m.fluid.knudsen_number(l_ref);
        let regime = m.fluid.flow_regime(l_ref);
        let ma = f64::from(*m.u_phys) / m.fluid.speed_of_sound_ms.max(1.0e-6);
        ui.small(fmt3(
            lang.tr(TextKey::KnudsenRegimeFmt),
            &format!("{kn:.3e}"),
            &format!("{ma:.3}"),
            lang.flow_regime(regime),
        ));
        if matches!(regime, FlowRegime::Transitional | FlowRegime::FreeMolecular)
            || m.tau_0_3d >= 4.99
        {
            ui.colored_label(
                egui::Color32::from_rgb(255, 95, 80),
                lang.tr(TextKey::KnRarefiedWarning),
            );
        } else if matches!(regime, FlowRegime::SlipFlow) {
            ui.colored_label(
                egui::Color32::from_rgb(245, 190, 65),
                lang.tr(TextKey::KnSlipWarning),
            );
        }
        if ma.is_finite() && ma > 0.30 {
            ui.colored_label(
                egui::Color32::from_rgb(245, 190, 65),
                fmt1(lang.tr(TextKey::MachWarningFmt), &format!("{ma:.3}")),
            );
        }
        if m.fluid.is_liquid {
            if let Some(drift) = m.mass_drift_pct_3d {
                if drift.is_finite() && drift > 5.0 {
                    ui.colored_label(
                        egui::Color32::from_rgb(255, 95, 80),
                        fmt1(
                            lang.tr(TextKey::LiquidCompressWarningFmt),
                            &format!("{drift:.2}"),
                        ),
                    );
                }
            }
        }
    });
}

fn draw_multifan_and_duct_section(
    ui: &mut egui::Ui,
    m: &mut SidebarModel<'_>,
    act: &mut SidebarActions,
) {
    let lang = m.lang;
    if *m.sim_mode == SimulationMode::InternalFlow {
        ui.collapsing(lang.tr(TextKey::MultiFanHeader), |ui| {
            ui.horizontal_wrapped(|ui| {
                if m.fan_ports.len() < MAX_FAN_PORTS
                    && ui.button(lang.tr(TextKey::AddFanBtn)).clicked()
                {
                    let mut fp = m
                        .fan_ports
                        .get(*m.selected_fan_idx)
                        .cloned()
                        .unwrap_or_else(|| {
                            FanPort::new(
                                m.current_fan.clone(),
                                *m.fan_center_norm,
                                *m.fan_axis,
                                *m.fan_pwm_pct,
                            )
                        });
                    fp.name = format!("Fan {}", m.fan_ports.len() + 1);
                    m.fan_ports.push(fp);
                    *m.selected_fan_idx = m.fan_ports.len().saturating_sub(1);
                    *m.use_custom_fan_array = true;
                    act.fan_ports_changed = true;
                }
                if !m.fan_ports.is_empty() && ui.button(lang.tr(TextKey::RemoveFanBtn)).clicked() {
                    let idx = (*m.selected_fan_idx).min(m.fan_ports.len() - 1);
                    m.fan_ports.remove(idx);
                    *m.selected_fan_idx = idx.min(m.fan_ports.len().saturating_sub(1));
                    *m.use_custom_fan_array = true;
                    act.fan_ports_changed = true;
                }
            });

            if !m.fan_ports.is_empty() {
                *m.selected_fan_idx = (*m.selected_fan_idx).min(m.fan_ports.len() - 1);
                ui.horizontal_wrapped(|ui| {
                    for (idx, p) in m.fan_ports.iter().enumerate() {
                        let role_tag = match p.role {
                            FanPortRole::Intake => "In",
                            FanPortRole::Exhaust => "Ex",
                        };
                        if ui
                            .selectable_label(
                                *m.selected_fan_idx == idx,
                                format!("#{idx} {} ({role_tag})", p.name),
                            )
                            .clicked()
                        {
                            *m.selected_fan_idx = idx;
                        }
                    }
                });

                if let Some(port) = m.fan_ports.get_mut(*m.selected_fan_idx) {
                    let mut touched = false;
                    ui.horizontal_wrapped(|ui| {
                        if ui.checkbox(&mut port.enabled, "On").changed() {
                            touched = true;
                        }
                        ui.label(lang.tr(TextKey::FanRoleLabel));
                        if ui
                            .radio_value(
                                &mut port.role,
                                FanPortRole::Intake,
                                lang.tr(TextKey::FanRoleIntake),
                            )
                            .changed()
                        {
                            touched = true;
                        }
                        if ui
                            .radio_value(
                                &mut port.role,
                                FanPortRole::Exhaust,
                                lang.tr(TextKey::FanRoleExhaust),
                            )
                            .changed()
                        {
                            touched = true;
                        }
                    });
                    if ui
                        .add(egui::Slider::new(&mut port.pwm_pct, 20.0..=100.0).text("PWM [%]"))
                        .changed()
                    {
                        touched = true;
                    }
                    labeled_combo(
                        ui,
                        "multifan-axis",
                        lang.tr(TextKey::FanPortAxisLabel),
                        port.axis.label(),
                        |ui| {
                            for &ax in FlowAxis::ALL {
                                if ui
                                    .selectable_value(&mut port.axis, ax, ax.label())
                                    .changed()
                                {
                                    touched = true;
                                }
                            }
                        },
                    );
                    ui.horizontal_wrapped(|ui| {
                        ui.label(lang.tr(TextKey::FanPosLabel));
                        touched |= ui
                            .add(
                                egui::DragValue::new(&mut port.center_norm[0])
                                    .range(0.0..=1.0)
                                    .speed(0.01)
                                    .prefix("x "),
                            )
                            .changed();
                        touched |= ui
                            .add(
                                egui::DragValue::new(&mut port.center_norm[1])
                                    .range(0.0..=1.0)
                                    .speed(0.01)
                                    .prefix("y "),
                            )
                            .changed();
                        touched |= ui
                            .add(
                                egui::DragValue::new(&mut port.center_norm[2])
                                    .range(0.0..=1.0)
                                    .speed(0.01)
                                    .prefix("z "),
                            )
                            .changed();
                    });

                    ui.label(lang.tr(TextKey::PqEditorHeader));
                    ui.horizontal_wrapped(|ui| {
                        if ui.small_button(lang.tr(TextKey::AddPqPointBtn)).clicked() {
                            if port.fan.custom_pq_points.is_empty() {
                                port.fan.set_custom_pq_points(vec![
                                    [0.0, f64::from(port.fan.p_max_pa)],
                                    [
                                        f64::from(port.fan.q_max_cfm) * 0.5,
                                        f64::from(port.fan.p_max_pa) * 0.6,
                                    ],
                                    [f64::from(port.fan.q_max_cfm), 0.0],
                                ]);
                            } else {
                                let last_q =
                                    port.fan.custom_pq_points.last().map_or(10.0, |p| p[0]);
                                let mut pts = port.fan.custom_pq_points.clone();
                                pts.push([last_q + 5.0, 0.0]);
                                port.fan.set_custom_pq_points(pts);
                            }
                            touched = true;
                        }
                        if !port.fan.custom_pq_points.is_empty()
                            && ui
                                .small_button(lang.tr(TextKey::ClearPqPointsBtn))
                                .clicked()
                        {
                            port.fan.custom_pq_points.clear();
                            touched = true;
                        }
                    });
                    if !port.fan.custom_pq_points.is_empty() {
                        let mut pts = port.fan.custom_pq_points.clone();
                        let mut pts_changed = false;
                        let mut remove_idx: Option<usize> = None;
                        for (pi, pt) in pts.iter_mut().enumerate() {
                            ui.horizontal(|ui| {
                                ui.label(format!("#{pi}"));
                                pts_changed |= ui
                                    .add(
                                        egui::DragValue::new(&mut pt[0])
                                            .range(0.0..=50_000.0)
                                            .speed(0.5)
                                            .prefix("Q "),
                                    )
                                    .changed();
                                pts_changed |= ui
                                    .add(
                                        egui::DragValue::new(&mut pt[1])
                                            .range(0.0..=50_000.0)
                                            .speed(1.0)
                                            .prefix("P "),
                                    )
                                    .changed();
                                if ui.small_button("×").clicked() {
                                    remove_idx = Some(pi);
                                }
                            });
                        }
                        if let Some(rm) = remove_idx {
                            pts.remove(rm);
                            pts_changed = true;
                        }
                        if pts_changed {
                            port.fan.set_custom_pq_points(pts);
                            touched = true;
                        }
                    }

                    if touched {
                        *m.use_custom_fan_array = true;
                    }
                    if *m.use_custom_fan_array && ui.button(lang.tr(TextKey::Apply)).clicked() {
                        act.fan_ports_changed = true;
                    }
                }
            }
        });
    }

    ui.collapsing(lang.tr(TextKey::DuctBcHeader), |ui| {
        let in_tag = match m.duct_bc.inlet {
            DuctInletMode::DefaultVelocity => lang.tr(TextKey::DuctModeDefault),
            DuctInletMode::MassFlow { .. } => lang.tr(TextKey::DuctModeMassFlow),
            DuctInletMode::Pressure { .. } => lang.tr(TextKey::DuctModePressure),
        };
        let mut in_kind = match m.duct_bc.inlet {
            DuctInletMode::DefaultVelocity => 0_u8,
            DuctInletMode::MassFlow { .. } => 1,
            DuctInletMode::Pressure { .. } => 2,
        };
        labeled_combo(
            ui,
            "duct-inlet-box",
            lang.tr(TextKey::DuctInletModeLabel),
            in_tag,
            |ui| {
                if ui
                    .selectable_value(&mut in_kind, 0, lang.tr(TextKey::DuctModeDefault))
                    .changed()
                {
                    m.duct_bc.inlet = DuctInletMode::DefaultVelocity;
                    act.duct_bc_changed = true;
                }
                if ui
                    .selectable_value(&mut in_kind, 1, lang.tr(TextKey::DuctModeMassFlow))
                    .changed()
                {
                    m.duct_bc.inlet = DuctInletMode::MassFlow {
                        mass_flow_kg_s: *m.duct_mass_flow_val,
                    };
                    act.duct_bc_changed = true;
                }
                if ui
                    .selectable_value(&mut in_kind, 2, lang.tr(TextKey::DuctModePressure))
                    .changed()
                {
                    m.duct_bc.inlet = DuctInletMode::Pressure {
                        gauge_pressure_pa: *m.duct_inlet_p_val,
                    };
                    act.duct_bc_changed = true;
                }
            },
        );
        match &mut m.duct_bc.inlet {
            DuctInletMode::DefaultVelocity => {}
            DuctInletMode::MassFlow { mass_flow_kg_s } => {
                ui.horizontal(|ui| {
                    ui.label(lang.tr(TextKey::MassFlowKgSLabel));
                    if ui
                        .add(
                            egui::DragValue::new(mass_flow_kg_s)
                                .range(1.0e-5..=10_000.0)
                                .speed(0.005),
                        )
                        .changed()
                    {
                        *m.duct_mass_flow_val = *mass_flow_kg_s;
                        act.duct_bc_changed = true;
                    }
                });
            }
            DuctInletMode::Pressure { gauge_pressure_pa } => {
                ui.horizontal(|ui| {
                    ui.label(lang.tr(TextKey::GaugePressurePaLabel));
                    if ui
                        .add(
                            egui::DragValue::new(gauge_pressure_pa)
                                .range(-50_000.0..=50_000.0)
                                .speed(1.0),
                        )
                        .changed()
                    {
                        *m.duct_inlet_p_val = *gauge_pressure_pa;
                        act.duct_bc_changed = true;
                    }
                });
            }
        }

        let out_tag = match m.duct_bc.outlet {
            DuctOutletMode::DefaultAmbient => lang.tr(TextKey::DuctModeDefault),
            DuctOutletMode::Pressure { .. } => lang.tr(TextKey::DuctModePressure),
        };
        let mut out_kind = match m.duct_bc.outlet {
            DuctOutletMode::DefaultAmbient => 0_u8,
            DuctOutletMode::Pressure { .. } => 1,
        };
        labeled_combo(
            ui,
            "duct-outlet-box",
            lang.tr(TextKey::DuctOutletModeLabel),
            out_tag,
            |ui| {
                if ui
                    .selectable_value(&mut out_kind, 0, lang.tr(TextKey::DuctModeDefault))
                    .changed()
                {
                    m.duct_bc.outlet = DuctOutletMode::DefaultAmbient;
                    act.duct_bc_changed = true;
                }
                if ui
                    .selectable_value(&mut out_kind, 1, lang.tr(TextKey::DuctModePressure))
                    .changed()
                {
                    m.duct_bc.outlet = DuctOutletMode::Pressure {
                        gauge_pressure_pa: *m.duct_outlet_p_val,
                    };
                    act.duct_bc_changed = true;
                }
            },
        );
        if let DuctOutletMode::Pressure { gauge_pressure_pa } = &mut m.duct_bc.outlet {
            ui.horizontal(|ui| {
                ui.label(lang.tr(TextKey::GaugePressurePaLabel));
                if ui
                    .add(
                        egui::DragValue::new(gauge_pressure_pa)
                            .range(-50_000.0..=50_000.0)
                            .speed(1.0),
                    )
                    .changed()
                {
                    *m.duct_outlet_p_val = *gauge_pressure_pa;
                    act.duct_bc_changed = true;
                }
            });
        }
    });
}

fn draw_porous_section(ui: &mut egui::Ui, m: &mut SidebarModel<'_>, act: &mut SidebarActions) {
    let lang = m.lang;
    ui.collapsing(lang.tr(TextKey::PorousMediaHeader), |ui| {
        ui.horizontal_wrapped(|ui| {
            if m.porous_zones.len() < MAX_POROUS_ZONES
                && ui.button(lang.tr(TextKey::AddPorousBtn)).clicked()
            {
                let pz = PorousZone::from_preset(PorousPreset::DustFilter);
                m.porous_zones.push(pz);
                *m.selected_porous_idx = m.porous_zones.len().saturating_sub(1);
                act.porous_changed = true;
            }
            if !m.porous_zones.is_empty() && ui.button(lang.tr(TextKey::RemovePorousBtn)).clicked()
            {
                let idx = (*m.selected_porous_idx).min(m.porous_zones.len() - 1);
                m.porous_zones.remove(idx);
                *m.selected_porous_idx = idx.min(m.porous_zones.len().saturating_sub(1));
                act.porous_changed = true;
            }
        });

        if !m.porous_zones.is_empty() {
            *m.selected_porous_idx = (*m.selected_porous_idx).min(m.porous_zones.len() - 1);
            ui.horizontal_wrapped(|ui| {
                for (i, pz) in m.porous_zones.iter().enumerate() {
                    if ui
                        .selectable_label(*m.selected_porous_idx == i, format!("#{i} {}", pz.name))
                        .clicked()
                    {
                        *m.selected_porous_idx = i;
                    }
                }
            });

            if let Some(pz) = m.porous_zones.get_mut(*m.selected_porous_idx) {
                let mut ch = false;
                ui.horizontal_wrapped(|ui| {
                    ch |= ui.checkbox(&mut pz.enabled, "On").changed();
                    ch |= ui
                        .radio_value(
                            &mut pz.shape,
                            PorousShape::Box,
                            lang.tr(TextKey::PorousShapeBox),
                        )
                        .changed();
                    ch |= ui
                        .radio_value(
                            &mut pz.shape,
                            PorousShape::Cylinder,
                            lang.tr(TextKey::PorousShapeCylinder),
                        )
                        .changed();
                });

                labeled_combo(
                    ui,
                    "porous-preset-box",
                    lang.tr(TextKey::PorousPresetLabel),
                    lang.porous_preset(pz.preset),
                    |ui| {
                        for &pp in PorousPreset::ALL {
                            if ui
                                .selectable_value(&mut pz.preset, pp, lang.porous_preset(pp))
                                .changed()
                            {
                                let (d, f) = pp.default_coeffs();
                                pz.viscous_d = d;
                                pz.inertial_f = f;
                                pz.name = pp.label().to_string();
                                ch = true;
                            }
                        }
                    },
                );

                ui.horizontal_wrapped(|ui| {
                    ui.label("Center:");
                    ch |= ui
                        .add(
                            egui::DragValue::new(&mut pz.center_norm[0])
                                .range(0.05..=0.95)
                                .speed(0.01)
                                .prefix("x "),
                        )
                        .changed();
                    ch |= ui
                        .add(
                            egui::DragValue::new(&mut pz.center_norm[1])
                                .range(0.05..=0.95)
                                .speed(0.01)
                                .prefix("y "),
                        )
                        .changed();
                    ch |= ui
                        .add(
                            egui::DragValue::new(&mut pz.center_norm[2])
                                .range(0.05..=0.95)
                                .speed(0.01)
                                .prefix("z "),
                        )
                        .changed();
                });
                ui.horizontal_wrapped(|ui| {
                    ui.label("Half-Size:");
                    ch |= ui
                        .add(
                            egui::DragValue::new(&mut pz.half_extents_norm[0])
                                .range(0.01..=0.45)
                                .speed(0.01)
                                .prefix("hx "),
                        )
                        .changed();
                    ch |= ui
                        .add(
                            egui::DragValue::new(&mut pz.half_extents_norm[1])
                                .range(0.01..=0.45)
                                .speed(0.01)
                                .prefix("hy "),
                        )
                        .changed();
                    ch |= ui
                        .add(
                            egui::DragValue::new(&mut pz.half_extents_norm[2])
                                .range(0.01..=0.45)
                                .speed(0.01)
                                .prefix("hz "),
                        )
                        .changed();
                });
                ui.horizontal_wrapped(|ui| {
                    ui.label(lang.tr(TextKey::RotateDegLabel));
                    ch |= ui
                        .add(
                            egui::DragValue::new(&mut pz.rotation_deg[0])
                                .range(-180.0..=180.0)
                                .speed(1.0)
                                .prefix("rx "),
                        )
                        .changed();
                    ch |= ui
                        .add(
                            egui::DragValue::new(&mut pz.rotation_deg[1])
                                .range(-180.0..=180.0)
                                .speed(1.0)
                                .prefix("ry "),
                        )
                        .changed();
                    ch |= ui
                        .add(
                            egui::DragValue::new(&mut pz.rotation_deg[2])
                                .range(-180.0..=180.0)
                                .speed(1.0)
                                .prefix("rz "),
                        )
                        .changed();
                });
                ui.small(lang.tr(TextKey::PorousAnisotropic));
                ui.horizontal_wrapped(|ui| {
                    ui.label("D [1/m²]:");
                    ch |= ui
                        .add(
                            egui::DragValue::new(&mut pz.viscous_d[0])
                                .range(0.0..=1.0e10)
                                .speed(1.0e5),
                        )
                        .changed();
                    ch |= ui
                        .add(
                            egui::DragValue::new(&mut pz.viscous_d[1])
                                .range(0.0..=1.0e10)
                                .speed(1.0e5),
                        )
                        .changed();
                    ch |= ui
                        .add(
                            egui::DragValue::new(&mut pz.viscous_d[2])
                                .range(0.0..=1.0e10)
                                .speed(1.0e5),
                        )
                        .changed();
                });
                ui.horizontal_wrapped(|ui| {
                    ui.label("F [1/m]:");
                    ch |= ui
                        .add(
                            egui::DragValue::new(&mut pz.inertial_f[0])
                                .range(0.0..=1.0e6)
                                .speed(5.0),
                        )
                        .changed();
                    ch |= ui
                        .add(
                            egui::DragValue::new(&mut pz.inertial_f[1])
                                .range(0.0..=1.0e6)
                                .speed(5.0),
                        )
                        .changed();
                    ch |= ui
                        .add(
                            egui::DragValue::new(&mut pz.inertial_f[2])
                                .range(0.0..=1.0e6)
                                .speed(5.0),
                        )
                        .changed();
                });

                if ch {
                    act.porous_changed = true;
                }
            }
        }
    });
}

fn draw_scalar_humidity_section(
    ui: &mut egui::Ui,
    m: &mut SidebarModel<'_>,
    act: &mut SidebarActions,
) {
    let lang = m.lang;
    ui.collapsing(lang.tr(TextKey::PassiveScalarHeader), |ui| {
        let mut ch = ui
            .add_enabled(
                !*m.nested_enabled,
                egui::Checkbox::new(
                    &mut m.passive_scalar.enabled,
                    lang.tr(TextKey::EnablePassiveScalar),
                ),
            )
            .changed();
        if *m.nested_enabled {
            ui.small(lang.tr(TextKey::ScalarNestedNote));
        }
        if m.passive_scalar.enabled {
            ch |= ui
                .add(
                    egui::Slider::new(&mut m.passive_scalar.schmidt_number, 0.1..=5.0)
                        .text(lang.tr(TextKey::SchmidtSlider)),
                )
                .changed();
            let src_name = match m.passive_scalar.source_mode {
                ScalarSourceMode::InletFace => lang.tr(TextKey::ScalarSourceInlet),
                ScalarSourceMode::InletTopHalf => lang.tr(TextKey::ScalarSourceTopHalf),
                ScalarSourceMode::FanPorts => lang.tr(TextKey::ScalarSourceFanPorts),
                ScalarSourceMode::BoxRegion { .. } => lang.tr(TextKey::ScalarSourceBox),
            };
            let mut src_tag = match m.passive_scalar.source_mode {
                ScalarSourceMode::InletFace => 0_u8,
                ScalarSourceMode::InletTopHalf => 1,
                ScalarSourceMode::FanPorts => 2,
                ScalarSourceMode::BoxRegion { .. } => 3,
            };
            labeled_combo(
                ui,
                "scalar-source-box",
                lang.tr(TextKey::ScalarSourceLabel),
                src_name,
                |ui| {
                    if ui
                        .selectable_value(&mut src_tag, 0, lang.tr(TextKey::ScalarSourceInlet))
                        .changed()
                    {
                        m.passive_scalar.source_mode = ScalarSourceMode::InletFace;
                        ch = true;
                    }
                    if ui
                        .selectable_value(&mut src_tag, 1, lang.tr(TextKey::ScalarSourceTopHalf))
                        .changed()
                    {
                        m.passive_scalar.source_mode = ScalarSourceMode::InletTopHalf;
                        ch = true;
                    }
                    if ui
                        .selectable_value(&mut src_tag, 2, lang.tr(TextKey::ScalarSourceFanPorts))
                        .changed()
                    {
                        m.passive_scalar.source_mode = ScalarSourceMode::FanPorts;
                        ch = true;
                    }
                    if ui
                        .selectable_value(&mut src_tag, 3, lang.tr(TextKey::ScalarSourceBox))
                        .changed()
                    {
                        m.passive_scalar.source_mode = ScalarSourceMode::BoxRegion {
                            min_norm: [0.15, 0.35, 0.35],
                            max_norm: [0.25, 0.65, 0.65],
                        };
                        ch = true;
                    }
                },
            );
            ch |= ui
                .add(
                    egui::Slider::new(&mut m.passive_scalar.ambient_rh_pct, 0.0..=100.0)
                        .text(lang.tr(TextKey::AmbientRhSlider)),
                )
                .changed();
            ch |= ui
                .add(
                    egui::Slider::new(&mut m.passive_scalar.source_rh_pct, 0.0..=100.0)
                        .text(lang.tr(TextKey::SourceRhSlider)),
                )
                .changed();
            if ui.button(lang.tr(TextKey::ResetScalarBtn)).clicked() {
                act.scalar_reset_clicked = true;
            }
        }
        if ch {
            act.scalar_changed = true;
        }
    });
}

fn draw_probes_and_clipbox_section(
    ui: &mut egui::Ui,
    m: &mut SidebarModel<'_>,
    act: &mut SidebarActions,
) {
    let lang = m.lang;
    ui.collapsing(lang.tr(TextKey::ProbesHeader), |ui| {
        ui.checkbox(m.point_probe_enabled, lang.tr(TextKey::PointProbeEnable));
        if *m.point_probe_enabled {
            ui.horizontal_wrapped(|ui| {
                ui.add(
                    egui::DragValue::new(&mut m.point_probe.pos_norm[0])
                        .range(0.01..=0.99)
                        .speed(0.01)
                        .prefix("x "),
                );
                ui.add(
                    egui::DragValue::new(&mut m.point_probe.pos_norm[1])
                        .range(0.01..=0.99)
                        .speed(0.01)
                        .prefix("y "),
                );
                ui.add(
                    egui::DragValue::new(&mut m.point_probe.pos_norm[2])
                        .range(0.01..=0.99)
                        .speed(0.01)
                        .prefix("z "),
                );
            });
            if let Some(pt) = m.probe_results.point {
                if pt.in_fluid {
                    ui.small(crate::i18n::fmt_args(
                        lang.tr(TextKey::ProbeReadoutFmt),
                        &[
                            &format!("{:.2}", pt.speed_ms),
                            &format!("{:.1}", pt.gauge_pressure_pa),
                            &format!("{:.3}", pt.cp),
                            &format!("{:.3}", pt.mach),
                        ],
                    ));
                    if m.passive_scalar.enabled {
                        let rh = FluidSpec::mixed_rh_pct(
                            pt.scalar_c,
                            f64::from(m.passive_scalar.ambient_rh_pct),
                            f64::from(m.passive_scalar.source_rh_pct),
                        );
                        let dew = m.fluid.dew_point_c(rh);
                        ui.small(fmt3(
                            lang.tr(TextKey::HumidityReadoutFmt),
                            &format!("{:.3}", pt.scalar_c),
                            &format!("{rh:.1}"),
                            &format!("{dew:.1}"),
                        ));
                    }
                } else {
                    ui.colored_label(
                        egui::Color32::from_rgb(245, 190, 65),
                        lang.tr(TextKey::ProbeInSolid),
                    );
                }
            }
        }

        ui.separator();
        ui.horizontal_wrapped(|ui| {
            ui.checkbox(m.line_rake_enabled, lang.tr(TextKey::LineRakeEnable));
            if m.probe_results.rake.is_some()
                && ui.button(lang.tr(TextKey::ExportRakeCsvBtn)).clicked()
            {
                act.export_rake_csv_clicked = true;
            }
        });
        if *m.line_rake_enabled {
            ui.horizontal_wrapped(|ui| {
                ui.label("A:");
                ui.add(
                    egui::DragValue::new(&mut m.line_rake.start_norm[0])
                        .range(0.01..=0.99)
                        .speed(0.01)
                        .prefix("x "),
                );
                ui.add(
                    egui::DragValue::new(&mut m.line_rake.start_norm[1])
                        .range(0.01..=0.99)
                        .speed(0.01)
                        .prefix("y "),
                );
                ui.add(
                    egui::DragValue::new(&mut m.line_rake.start_norm[2])
                        .range(0.01..=0.99)
                        .speed(0.01)
                        .prefix("z "),
                );
            });
            ui.horizontal_wrapped(|ui| {
                ui.label("B:");
                ui.add(
                    egui::DragValue::new(&mut m.line_rake.end_norm[0])
                        .range(0.01..=0.99)
                        .speed(0.01)
                        .prefix("x "),
                );
                ui.add(
                    egui::DragValue::new(&mut m.line_rake.end_norm[1])
                        .range(0.01..=0.99)
                        .speed(0.01)
                        .prefix("y "),
                );
                ui.add(
                    egui::DragValue::new(&mut m.line_rake.end_norm[2])
                        .range(0.01..=0.99)
                        .speed(0.01)
                        .prefix("z "),
                );
            });
            if let Some(rake) = &m.probe_results.rake {
                let pts: PlotPoints<'_> = rake.points.iter().map(|p| [p.t, p.speed_ms]).collect();
                Plot::new("line_rake_plot")
                    .height(95.0)
                    .show(ui, |plot_ui| {
                        plot_ui.line(
                            Line::new("|u|", pts).color(egui::Color32::from_rgb(85, 220, 175)),
                        );
                    });
            }
        }

        ui.separator();
        ui.horizontal_wrapped(|ui| {
            ui.label(lang.tr(TextKey::FluxPlanesHeader));
            if m.flux_planes.len() < 4
                && ui.small_button(lang.tr(TextKey::AddFluxPlaneBtn)).clicked()
            {
                let idx = m.flux_planes.len() + 1;
                m.flux_planes.push(FluxPlaneSpec {
                    name: format!("Plane {idx}"),
                    center_norm: [(0.25 * idx as f32).clamp(0.1, 0.9), 0.5, 0.5],
                    ..Default::default()
                });
            }
            if !m.flux_planes.is_empty()
                && ui
                    .small_button(lang.tr(TextKey::RemoveFluxPlaneBtn))
                    .clicked()
            {
                m.flux_planes.pop();
            }
        });
        for (i, fp) in m.flux_planes.iter_mut().enumerate() {
            ui.horizontal_wrapped(|ui| {
                ui.label(format!("#{i}"));
                ui.add(
                    egui::DragValue::new(&mut fp.center_norm[0])
                        .range(0.02..=0.98)
                        .speed(0.01)
                        .prefix("x "),
                );
                ui.add(
                    egui::DragValue::new(&mut fp.span_u)
                        .range(0.05..=1.0)
                        .speed(0.02)
                        .prefix("u "),
                );
                ui.add(
                    egui::DragValue::new(&mut fp.span_v)
                        .range(0.05..=1.0)
                        .speed(0.02)
                        .prefix("v "),
                );
            });
            if let Some(read) = m.probe_results.flux_planes.get(i) {
                ui.small(fmt3(
                    lang.tr(TextKey::FluxReadoutFmt),
                    &format!("{:.2}", read.volumetric_flow_cfm),
                    &format!("{:.4}", read.mass_flow_kg_s),
                    &format!("{:.1}", read.total_pressure_pa),
                ));
            }
        }
    });

    ui.collapsing(lang.tr(TextKey::ClipBoxHeader), |ui| {
        ui.horizontal_wrapped(|ui| {
            ui.checkbox(
                &mut m.scene_opts.clip_box.enabled,
                lang.tr(TextKey::EnableClipBox),
            );
            if ui.small_button(lang.tr(TextKey::ResetClipBoxBtn)).clicked() {
                m.scene_opts.clip_box = ClipBox::default();
            }
        });
        if m.scene_opts.clip_box.enabled {
            let cb = &mut m.scene_opts.clip_box;
            ui.horizontal(|ui| {
                ui.label("X:");
                ui.add(egui::Slider::new(&mut cb.min_frac[0], 0.0..=0.95));
                ui.add(egui::Slider::new(&mut cb.max_frac[0], 0.05..=1.0));
            });
            ui.horizontal(|ui| {
                ui.label("Y:");
                ui.add(egui::Slider::new(&mut cb.min_frac[1], 0.0..=0.95));
                ui.add(egui::Slider::new(&mut cb.max_frac[1], 0.05..=1.0));
            });
            ui.horizontal(|ui| {
                ui.label("Z:");
                ui.add(egui::Slider::new(&mut cb.min_frac[2], 0.0..=0.95));
                ui.add(egui::Slider::new(&mut cb.max_frac[2], 0.05..=1.0));
            });
            for a in 0..3 {
                if cb.min_frac[a] > cb.max_frac[a] - 0.02 {
                    cb.max_frac[a] = (cb.min_frac[a] + 0.02).min(1.0);
                }
            }
        }
    });
}

fn draw_controls_and_viewport(
    ctx: &egui::Context,
    m: &mut SidebarModel<'_>,
) -> (egui::Rect, SidebarActions) {
    let mut act = SidebarActions::default();
    let mut viewport_rect = egui::Rect::NOTHING;
    let lang = m.lang;

    egui::SidePanel::left("controls")
        .default_width(340.0)
        .min_width(305.0)
        .show(ctx, |ui| {
            egui::ScrollArea::vertical().show(ui, |ui| {
                ui.horizontal(|ui| {
                    ui.heading("GaleCFD");
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        let mut cur_lang = lang;
                        let resp = egui::ComboBox::from_id_salt("lang-select-box")
                            .width(142.0)
                            .selected_text(format!("🌐 {}", lang.autonym()))
                            .show_ui(ui, |ui| {
                                for &cand in Lang::ALL {
                                    if ui
                                        .selectable_value(&mut cur_lang, cand, cand.autonym())
                                        .changed()
                                    {
                                        act.new_lang = Some(cand);
                                    }
                                }
                            });
                        resp.response.on_hover_text(lang.tr(TextKey::LangTooltip));
                    });
                });

                ui.horizontal_wrapped(|ui| {
                    ui.selectable_value(m.app_mode, AppMode::Tunnel3D, lang.tr(TextKey::Tab3d));
                    ui.selectable_value(m.app_mode, AppMode::Karman2D, lang.tr(TextKey::Tab2d));
                });
                if let Some(ma) = draw_task_profile_strip(ui, m.module_mgr) {
                    act.module_action = Some(ma);
                }
                if let Some(ma) = draw_module_manager_section(ui, m.module_mgr, m.module_infos) {
                    act.module_action = Some(ma);
                }
                #[cfg(feature = "thermal")]
                if m.module_mgr.thermal_enabled
                    && crate::panels::thermal_panel::draw_thermal_section(ui, m.thermal_ui)
                {
                    act.thermal_changed = true;
                }
                #[cfg(feature = "analytics")]
                if m.module_mgr.analytics_enabled {
                    crate::panels::analytics_panel::draw_analytics_section(
                        ui,
                        m.telemetry_history,
                        f64::from(*m.l_phys),
                        f64::from(*m.u_phys),
                    );
                }
                #[cfg(feature = "multiphase")]
                if m.module_mgr.multiphase_enabled {
                    crate::panels::multiphase_panel::draw_multiphase_section(
                        ui,
                        m.multiphase_ui,
                        f64::from(*m.u_phys),
                        m.fluid.pressure_pa,
                    );
                }
                #[cfg(feature = "rotors")]
                if m.module_mgr.rotors_enabled {
                    crate::panels::rotors_panel::draw_rotors_section(
                        ui,
                        m.rotors_ui,
                        f64::from(*m.u_phys),
                        m.fluid.density_kg_m3,
                    );
                }
                #[cfg(feature = "rarefied")]
                if m.module_mgr.rarefied_enabled {
                    crate::panels::rarefied_panel::draw_rarefied_section(ui, m.rarefied_ui);
                }
                #[cfg(feature = "fsi")]
                if m.module_mgr.fsi_enabled {
                    crate::panels::fsi_panel::draw_fsi_section(ui, m.fsi_ui);
                }
                #[cfg(feature = "opt")]
                if m.module_mgr.opt_enabled {
                    crate::panels::opt_panel::draw_opt_section(ui, m.opt_ui);
                }
                ui.separator();

                if let Some(err) = m.error_banner {
                    ui.colored_label(egui::Color32::from_rgb(255, 110, 90), err.as_str());
                    if ui.small_button(lang.tr(TextKey::Dismiss)).clicked() {
                        *m.error_banner = None;
                    }
                    ui.separator();
                }
                if let Some(msg) = m.status_banner {
                    ui.colored_label(egui::Color32::from_rgb(110, 230, 150), msg.as_str());
                }

                match *m.app_mode {
                    AppMode::Tunnel3D => {
                        ui.horizontal_wrapped(|ui| {
                            let play_lbl = if *m.paused {
                                lang.tr(TextKey::Play)
                            } else {
                                lang.tr(TextKey::Pause)
                            };
                            if ui.button(play_lbl).clicked() {
                                *m.paused = !*m.paused;
                            }
                            if ui.button(lang.tr(TextKey::ResetFlow)).clicked() {
                                act.rebuild_3d = Some(false);
                            }
                            if ui.button(lang.tr(TextKey::ResetCam)).clicked() {
                                m.camera.reset();
                            }
                        });
                        ui.small(lang.tr(TextKey::ControlsHint3d));

                        ui.add(
                            egui::Slider::new(m.steps_per_frame_3d, 1..=24)
                                .text(lang.tr(TextKey::StepsPerFrame)),
                        );

                        ui.separator();
                        ui.label(lang.tr(TextKey::ModelGeometryHeader));
                        ui.horizontal_wrapped(|ui| {
                            egui::ComboBox::from_id_salt("preset-box")
                                .width(205.0)
                                .truncate()
                                .selected_text(lang.geometry_preset(*m.preset))
                                .show_ui(ui, |ui| {
                                    for &p in GeometryPreset::ALL {
                                        if ui
                                            .selectable_value(m.preset, p, lang.geometry_preset(p))
                                            .changed()
                                        {
                                            act.selected_preset = Some(p);
                                        }
                                    }
                                });
                            if ui.button(lang.tr(TextKey::OpenEllipsis)).clicked() {
                                act.open_file_clicked = true;
                            }
                        });

                        if m.vector2d_summary.is_some() {
                            ui.horizontal_wrapped(|ui| {
                                ui.add(
                                    egui::Slider::new(m.extrude_depth_m, 0.005..=2.0)
                                        .logarithmic(true)
                                        .text(lang.tr(TextKey::ExtrudeDepthM)),
                                );
                                if ui.button(lang.tr(TextKey::ReExtrude)).clicked() {
                                    act.reextrude_3d_vector = true;
                                }
                                if ui.button(lang.tr(TextKey::To2d)).clicked() {
                                    act.reapply_2d_vector = true;
                                }
                            });
                        }

                        if m.blockage_warning {
                            ui.colored_label(
                                egui::Color32::from_rgb(255, 185, 70),
                                fmt1(
                                    lang.tr(TextKey::BlockageWarningFmt),
                                    &format!("{:.1}", m.blockage_ratio * 100.0),
                                ),
                            );
                        } else {
                            ui.label(fmt2(
                                lang.tr(TextKey::MeshInfoFmt),
                                m.mesh_name,
                                &format!("{:.1}", m.blockage_ratio * 100.0),
                            ));
                        }
                        if let Some(ext_x) = mesh_scale_differs_from_l_phys(
                            m.imported_extent_x_m,
                            *m.l_phys,
                            *m.sim_mode,
                            *m.l_phys_overridden,
                        ) {
                            ui.horizontal_wrapped(|ui| {
                                ui.colored_label(
                                    egui::Color32::from_rgb(245, 190, 65),
                                    fmt2(
                                        lang.tr(TextKey::ScaleWarningFmt),
                                        &format!("{ext_x:.4}"),
                                        &format!("{:.4}", *m.l_phys),
                                    ),
                                );
                                if ui
                                    .small_button(fmt1(
                                        lang.tr(TextKey::UseMeshScaleBtn),
                                        &format!("{ext_x:.4}"),
                                    ))
                                    .clicked()
                                {
                                    *m.l_phys = ext_x.clamp(1.0e-4, 500.0);
                                    *m.l_phys_overridden = true;
                                    act.l_phys_changed = true;
                                }
                            });
                        }

                        draw_project_and_scene_tree_section(ui, m, &mut act);
                        ui.separator();
                        ui.label(lang.tr(TextKey::SimModeHeader));
                        ui.horizontal_wrapped(|ui| {
                            if ui
                                .radio_value(
                                    m.sim_mode,
                                    SimulationMode::ExternalTunnel,
                                    lang.tr(TextKey::SimExternalTunnel),
                                )
                                .changed()
                            {
                                m.scene_opts.particles.emitter = EmitterMode::FocusBox;
                                act.rebuild_3d = Some(true);
                            }
                            if ui
                                .radio_value(
                                    m.sim_mode,
                                    SimulationMode::InternalFlow,
                                    lang.tr(TextKey::SimInternalFan),
                                )
                                .changed()
                            {
                                *m.nested_enabled = false;
                                m.scene_opts.particles.emitter = EmitterMode::FanPorts;
                                act.rebuild_3d = Some(true);
                            }
                        });

                        ui.separator();
                        if *m.sim_mode == SimulationMode::InternalFlow {
                            ui.label(lang.tr(TextKey::FanPqHeader));
                            labeled_combo(
                                ui,
                                "fan-category-box",
                                lang.tr(TextKey::FanCategoryLabel),
                                lang.fan_category(*m.fan_category),
                                |ui| {
                                    for &cat in FanCategory::ALL {
                                        if ui
                                            .selectable_value(
                                                m.fan_category,
                                                cat,
                                                lang.fan_category(cat),
                                            )
                                            .changed()
                                        {
                                            if cat == FanCategory::Custom {
                                                *m.selected_fan_id = "custom".to_string();
                                            } else if let Some(first) =
                                                fan_presets_in_category(cat).into_iter().next()
                                            {
                                                *m.selected_fan_id = first.id;
                                            }
                                            act.rebuild_3d = Some(true);
                                        }
                                    }
                                },
                            );

                            if *m.fan_category == FanCategory::Custom {
                                ui.horizontal_wrapped(|ui| {
                                    ui.radio_value(
                                        m.custom_is_blower,
                                        false,
                                        lang.tr(TextKey::FanAxial),
                                    );
                                    ui.radio_value(
                                        m.custom_is_blower,
                                        true,
                                        lang.tr(TextKey::FanBlower),
                                    );
                                });
                                ui.horizontal_wrapped(|ui| {
                                    ui.label(if *m.custom_is_blower {
                                        lang.tr(TextKey::FanWhMm)
                                    } else {
                                        lang.tr(TextKey::FanDiaMm)
                                    });
                                    ui.add(
                                        egui::DragValue::new(m.custom_dim_a_mm)
                                            .range(5.0..=500.0)
                                            .speed(1.0),
                                    );
                                    if *m.custom_is_blower {
                                        ui.add(
                                            egui::DragValue::new(m.custom_dim_b_mm)
                                                .range(3.0..=500.0)
                                                .speed(1.0),
                                        );
                                    }
                                });
                                ui.horizontal_wrapped(|ui| {
                                    ui.label("Q_max [CFM]:");
                                    ui.add(
                                        egui::DragValue::new(m.custom_q_cfm)
                                            .range(0.5..=2000.0)
                                            .speed(0.5),
                                    );
                                    ui.label(format!(
                                        "({:.1} m³/h)",
                                        galecfd_lbm::cfm_to_m3h(f64::from(*m.custom_q_cfm))
                                    ));
                                });
                                ui.horizontal_wrapped(|ui| {
                                    ui.label("P_max [Pa]:");
                                    ui.add(
                                        egui::DragValue::new(m.custom_p_pa)
                                            .range(5.0..=10000.0)
                                            .speed(2.0),
                                    );
                                    ui.label(format!(
                                        "({:.1} mmH₂O)",
                                        galecfd_lbm::pa_to_mmh2o(f64::from(*m.custom_p_pa))
                                    ));
                                });
                                if ui.button(lang.tr(TextKey::ApplyCustomFan)).clicked() {
                                    act.rebuild_3d = Some(true);
                                }
                            } else {
                                let cur_spec = m.current_fan;
                                let cat_fans = fan_presets_in_category(*m.fan_category);
                                let selected_txt = format!(
                                    "{} ({:.1} CFM / {:.0} Pa)",
                                    cur_spec.id, cur_spec.q_max_cfm, cur_spec.p_max_pa
                                );
                                labeled_combo(
                                    ui,
                                    "fan-model-box",
                                    lang.tr(TextKey::FanModelLabel),
                                    &selected_txt,
                                    |ui| {
                                        for f in cat_fans {
                                            if ui
                                                .selectable_value(
                                                    m.selected_fan_id,
                                                    f.id.clone(),
                                                    format!(
                                                        "{} ({:.1} CFM, {:.0} Pa)",
                                                        f.name, f.q_max_cfm, f.p_max_pa
                                                    ),
                                                )
                                                .changed()
                                            {
                                                act.rebuild_3d = Some(true);
                                            }
                                        }
                                    },
                                );
                            }

                            ui.add(
                                egui::Slider::new(m.fan_pwm_pct, 20.0..=100.0)
                                    .text(lang.tr(TextKey::FanPwmSlider)),
                            );

                            labeled_combo(
                                ui,
                                "fan-axis-box",
                                lang.tr(TextKey::FanPortAxisLabel),
                                m.fan_axis.label(),
                                |ui| {
                                    for &ax in FlowAxis::ALL {
                                        if ui.selectable_value(m.fan_axis, ax, ax.label()).changed()
                                        {
                                            act.rebuild_3d = Some(true);
                                        }
                                    }
                                },
                            );
                            ui.horizontal_wrapped(|ui| {
                                ui.label(lang.tr(TextKey::FanPosLabel));
                                let ch_x = ui
                                    .add(
                                        egui::DragValue::new(&mut m.fan_center_norm[0])
                                            .range(0.0..=1.0)
                                            .speed(0.01)
                                            .prefix("x "),
                                    )
                                    .changed();
                                let ch_y = ui
                                    .add(
                                        egui::DragValue::new(&mut m.fan_center_norm[1])
                                            .range(0.0..=1.0)
                                            .speed(0.01)
                                            .prefix("y "),
                                    )
                                    .changed();
                                let ch_z = ui
                                    .add(
                                        egui::DragValue::new(&mut m.fan_center_norm[2])
                                            .range(0.0..=1.0)
                                            .speed(0.01)
                                            .prefix("z "),
                                    )
                                    .changed();
                                if ch_x || ch_y || ch_z {
                                    *m.fan_center_overridden = true;
                                }
                                if ui.small_button(lang.tr(TextKey::Apply)).clicked() {
                                    *m.fan_center_overridden = true;
                                    act.rebuild_3d = Some(true);
                                }
                            });
                            draw_ref_length_control(ui, m, &mut act);
                        } else {
                            ui.label(lang.tr(TextKey::TunnelParamsHeader));
                            if ui
                                .add(
                                    egui::Slider::new(m.aoa_deg, -20.0..=25.0)
                                        .text(lang.tr(TextKey::AoaDegSlider)),
                                )
                                .changed()
                            {
                                act.rebuild_3d = Some(false);
                            }
                            ui.add(
                                egui::Slider::new(m.u_phys, 1.0..=60.0)
                                    .text(lang.tr(TextKey::SpeedMsSlider)),
                            );
                            draw_ref_length_control(ui, m, &mut act);
                        }

                        labeled_combo(
                            ui,
                            "grid-preset-box",
                            lang.tr(TextKey::GridLabel),
                            lang.grid_preset(*m.grid_preset),
                            |ui| {
                                for g in [
                                    GridPreset::Fast,
                                    GridPreset::Default,
                                    GridPreset::High,
                                    GridPreset::Ultra,
                                ] {
                                    let resp = ui.add(egui::Button::selectable(
                                        *m.grid_preset == g,
                                        lang.grid_preset(g),
                                    ));
                                    if resp.clicked() {
                                        act.selected_grid = Some(g);
                                    }
                                }
                            },
                        );

                        ui.horizontal_wrapped(|ui| {
                            if ui
                                .checkbox(m.nested_enabled, lang.tr(TextKey::NestedRefinement))
                                .changed()
                            {
                                act.rebuild_3d = Some(true);
                            }
                        });
                        if *m.nested_enabled && m.has_nested_backend {
                            ui.horizontal_wrapped(|ui| {
                                ui.label(lang.tr(TextKey::ViewLabel));
                                if ui
                                    .radio_value(
                                        m.nested_view_fine,
                                        true,
                                        lang.tr(TextKey::ViewFine),
                                    )
                                    .changed()
                                    || ui
                                        .radio_value(
                                            m.nested_view_fine,
                                            false,
                                            lang.tr(TextKey::ViewCoarse),
                                        )
                                        .changed()
                                {
                                    act.rebind_nested_view = true;
                                }
                            });
                        }

                        labeled_combo(
                            ui,
                            "ground-mode-box",
                            lang.tr(TextKey::GroundModeLabel),
                            lang.ground_mode(*m.ground_mode),
                            |ui| {
                                for gm in [
                                    GroundMode::FreeSlip,
                                    GroundMode::StationaryWall,
                                    GroundMode::MovingBelt,
                                ] {
                                    if ui
                                        .selectable_value(m.ground_mode, gm, lang.ground_mode(gm))
                                        .changed()
                                    {
                                        act.rebuild_3d = Some(true);
                                    }
                                }
                            },
                        );

                        labeled_combo(
                            ui,
                            "turbulence-box",
                            lang.tr(TextKey::TurbulenceLabel),
                            lang.turbulence_model(*m.turbulence_mode),
                            |ui| {
                                for tm in [
                                    TurbulenceModel::Auto,
                                    TurbulenceModel::None,
                                    TurbulenceModel::Wale,
                                    TurbulenceModel::WaleWallModeled,
                                ] {
                                    if ui
                                        .selectable_value(
                                            m.turbulence_mode,
                                            tm,
                                            lang.turbulence_model(tm),
                                        )
                                        .changed()
                                    {
                                        act.rebuild_3d = Some(true);
                                    }
                                }
                            },
                        );

                        ui.horizontal_wrapped(|ui| {
                            ui.label(lang.tr(TextKey::RefAreaLabel));
                            ui.radio_value(
                                m.area_mode,
                                AreaMode::Frontal,
                                lang.tr(TextKey::AreaFrontal),
                            );
                            ui.radio_value(
                                m.area_mode,
                                AreaMode::Planform,
                                lang.tr(TextKey::AreaPlanform),
                            );
                        });

                        draw_fluid_atmosphere_section(ui, m, &mut act);
                        draw_multifan_and_duct_section(ui, m, &mut act);
                        draw_porous_section(ui, m, &mut act);
                        draw_scalar_humidity_section(ui, m, &mut act);

                        ui.separator();
                        ui.label(lang.tr(TextKey::VisualizationHeader));
                        ui.horizontal_wrapped(|ui| {
                            ui.checkbox(&mut m.scene_opts.show_mesh, lang.tr(TextKey::VisMesh));
                            ui.checkbox(
                                &mut m.scene_opts.show_wireframe,
                                lang.tr(TextKey::VisTunnel),
                            );
                            ui.checkbox(
                                &mut m.scene_opts.cutaway_at_z_slice,
                                lang.tr(TextKey::VisCutZ),
                            );
                            ui.checkbox(m.cutaway_y_enabled, lang.tr(TextKey::VisCutY));
                        });
                        if *m.cutaway_y_enabled {
                            ui.add(
                                egui::Slider::new(m.cutaway_y_frac, 0.10..=0.95)
                                    .text(lang.tr(TextKey::VisCutYHeight)),
                            );
                            m.scene_opts.cutaway_y_frac = Some(*m.cutaway_y_frac);
                        } else {
                            m.scene_opts.cutaway_y_frac = None;
                        }
                        ui.horizontal_wrapped(|ui| {
                            ui.radio_value(
                                &mut m.scene_opts.surface_mode,
                                MeshSurfaceMode::SurfaceCp,
                                lang.tr(TextKey::SurfaceCp),
                            );
                            ui.radio_value(
                                &mut m.scene_opts.surface_mode,
                                MeshSurfaceMode::Shaded,
                                lang.tr(TextKey::SurfaceMetallic),
                            );
                        });

                        ui.checkbox(
                            &mut m.scene_opts.particles.enabled,
                            lang.tr(TextKey::StreamlinesGpu),
                        );
                        if m.scene_opts.particles.enabled {
                            ui.horizontal_wrapped(|ui| {
                                ui.radio_value(
                                    &mut m.scene_opts.particles.emitter,
                                    EmitterMode::FocusBox,
                                    lang.tr(TextKey::EmitterFocus),
                                );
                                ui.radio_value(
                                    &mut m.scene_opts.particles.emitter,
                                    EmitterMode::VerticalRake,
                                    lang.tr(TextKey::EmitterRake),
                                );
                                ui.radio_value(
                                    &mut m.scene_opts.particles.emitter,
                                    EmitterMode::GridArray,
                                    lang.tr(TextKey::EmitterGrid),
                                );
                                ui.radio_value(
                                    &mut m.scene_opts.particles.emitter,
                                    EmitterMode::FanPorts,
                                    lang.tr(TextKey::EmitterFanPorts),
                                );
                            });
                            ui.horizontal_wrapped(|ui| {
                                ui.radio_value(
                                    &mut m.scene_opts.particles.color_mode,
                                    ParticleColorMode::Velocity,
                                    lang.tr(TextKey::ColorVelocity),
                                );
                                ui.radio_value(
                                    &mut m.scene_opts.particles.color_mode,
                                    ParticleColorMode::PressureCp,
                                    lang.tr(TextKey::ColorCp),
                                );
                            });
                            ui.add(
                                egui::Slider::new(
                                    &mut m.scene_opts.particles.trail_scale,
                                    0.5..=5.0,
                                )
                                .text(lang.tr(TextKey::TrailSlider)),
                            );
                        }

                        ui.checkbox(
                            &mut m.scene_opts.q_criterion.enabled,
                            lang.tr(TextKey::QCriterionVortices),
                        );
                        if m.scene_opts.q_criterion.enabled {
                            ui.horizontal_wrapped(|ui| {
                                ui.radio_value(
                                    &mut m.scene_opts.q_criterion.color_mode,
                                    QCriterionColorMode::StreamwiseVorticity,
                                    lang.tr(TextKey::SwirlOmegaX),
                                );
                                ui.radio_value(
                                    &mut m.scene_opts.q_criterion.color_mode,
                                    QCriterionColorMode::VelocityMagnitude,
                                    lang.tr(TextKey::SpeedMagU),
                                );
                            });
                            ui.add(
                                egui::Slider::new(
                                    &mut m.scene_opts.q_criterion.threshold,
                                    0.2..=12.0,
                                )
                                .text(lang.tr(TextKey::QThresholdSlider)),
                            );
                            ui.add(
                                egui::Slider::new(&mut m.scene_opts.q_criterion.opacity, 0.1..=1.0)
                                    .text(lang.tr(TextKey::VortexOpacitySlider)),
                            );
                        }

                        ui.collapsing(lang.tr(TextKey::CuttingPlanesHeader), |ui| {
                            ui.horizontal(|ui| {
                                ui.checkbox(&mut m.scene_opts.slices.x_enabled, "X");
                                ui.add_enabled(
                                    m.scene_opts.slices.x_enabled,
                                    egui::Slider::new(&mut m.scene_opts.slices.x_frac, 0.05..=0.95),
                                );
                            });
                            ui.horizontal(|ui| {
                                ui.checkbox(&mut m.scene_opts.slices.y_enabled, "Y");
                                ui.add_enabled(
                                    m.scene_opts.slices.y_enabled,
                                    egui::Slider::new(&mut m.scene_opts.slices.y_frac, 0.05..=0.95),
                                );
                            });
                            ui.horizontal(|ui| {
                                ui.checkbox(&mut m.scene_opts.slices.z_enabled, "Z");
                                ui.add_enabled(
                                    m.scene_opts.slices.z_enabled,
                                    egui::Slider::new(&mut m.scene_opts.slices.z_frac, 0.05..=0.95),
                                );
                            });
                            ui.horizontal_wrapped(|ui| {
                                ui.radio_value(
                                    &mut m.scene_opts.slices.scalar_mode,
                                    SliceScalarMode::Velocity,
                                    "|u|",
                                );
                                ui.radio_value(
                                    &mut m.scene_opts.slices.scalar_mode,
                                    SliceScalarMode::PressureCp,
                                    "Cp",
                                );
                                ui.radio_value(
                                    &mut m.scene_opts.slices.scalar_mode,
                                    SliceScalarMode::Vorticity,
                                    "|ω|",
                                );
                                if ui
                                    .add_enabled(
                                        !*m.nested_enabled,
                                        egui::RadioButton::new(
                                            m.scene_opts.slices.scalar_mode
                                                == SliceScalarMode::PassiveScalar,
                                            lang.tr(TextKey::VisScalarSmoke),
                                        ),
                                    )
                                    .clicked()
                                {
                                    m.scene_opts.slices.scalar_mode =
                                        SliceScalarMode::PassiveScalar;
                                    if !m.passive_scalar.enabled {
                                        m.passive_scalar.enabled = true;
                                        act.scalar_changed = true;
                                    }
                                }
                            });
                            ui.horizontal_wrapped(|ui| {
                                ui.radio_value(
                                    &mut m.scene_opts.slices.colormap,
                                    Colormap::Turbo,
                                    "Turbo",
                                );
                                ui.radio_value(
                                    &mut m.scene_opts.slices.colormap,
                                    Colormap::Viridis,
                                    "Viridis",
                                );
                                ui.radio_value(
                                    &mut m.scene_opts.slices.colormap,
                                    Colormap::Coolwarm,
                                    "Coolwarm",
                                );
                            });
                        });

                        draw_probes_and_clipbox_section(ui, m, &mut act);

                        ui.separator();
                        if *m.sim_mode == SimulationMode::InternalFlow {
                            ui.label(lang.tr(TextKey::InternalTelemetryHeader));
                            let active_ports = m.active_fan_ports.max(1) as f64;
                            if let Some(t) = m.internal_history.back() {
                                ui.label(crate::i18n::fmt_args(
                                    lang.tr(TextKey::InternalStatsLine1Fmt),
                                    &[
                                        &format!("{:.2}", t.flow_cfm),
                                        &format!("{:.1}", t.flow_pct_qmax),
                                        &format!("{:.1}", t.flow_m3h),
                                        &format!("{:.1}", t.flow_lpm),
                                    ],
                                ));
                                ui.label(fmt3(
                                    lang.tr(TextKey::InternalStatsLine2Fmt),
                                    &format!("{:.1}", t.delta_p_pa),
                                    &format!("{:.2}", t.delta_p_mmh2o),
                                    &format!("{:.2}", t.mean_exit_vel_ms),
                                ));
                                ui.label(fmt2(
                                    lang.tr(TextKey::InternalStatsLine3Fmt),
                                    &format!("{:.2}", t.peak_exit_vel_ms),
                                    &format!("{:.0}", t.channel_re),
                                ));
                                ui.label(fmt1(
                                    lang.tr(TextKey::MassFlowFmt),
                                    &format!("{:.5}", t.mass_flow_kg_s),
                                ));
                            } else {
                                ui.label(lang.tr(TextKey::InternalStatsNodata));
                            }

                            let fan = m.fan_ports.first().map_or(m.current_fan, |p| &p.fan);
                            let rho = m.fluid.density_kg_m3;
                            let q100 = fan.q_max_cfm_at_pwm(100.0);
                            let curve_100: PlotPoints<'_> = (0..=48)
                                .map(|i| {
                                    let q = q100 * (i as f64) / 48.0;
                                    let dp = fan.pressure_at_flow_pa_density(q, 100.0, rho);
                                    [q * active_ports, dp]
                                })
                                .collect();
                            let qpwm = fan.q_max_cfm_at_pwm(*m.fan_pwm_pct);
                            let curve_pwm: PlotPoints<'_> = (0..=48)
                                .map(|i| {
                                    let q = qpwm * (i as f64) / 48.0;
                                    let dp =
                                        fan.pressure_at_flow_pa_density(q, *m.fan_pwm_pct, rho);
                                    [q * active_ports, dp]
                                })
                                .collect();

                            Plot::new("fan_pq_plot")
                                .height(150.0)
                                .x_axis_label(lang.tr(TextKey::PlotFlowQ))
                                .y_axis_label("ΔP [Pa]")
                                .legend(Legend::default())
                                .show(ui, |plot_ui| {
                                    plot_ui.line(
                                        Line::new("100% PWM", curve_100)
                                            .color(egui::Color32::from_gray(150))
                                            .style(LineStyle::dashed_dense()),
                                    );
                                    plot_ui.line(
                                        Line::new(format!("{:.0}% PWM", *m.fan_pwm_pct), curve_pwm)
                                            .color(egui::Color32::from_rgb(70, 205, 255))
                                            .width(2.0_f32),
                                    );
                                    if let Some(t) = m.internal_history.back() {
                                        if t.flow_cfm > 1.0e-3 && t.delta_p_pa >= 0.0 {
                                            let k_sys = t.delta_p_pa / (t.flow_cfm * t.flow_cfm);
                                            let q_hi =
                                                (fan.q_max_cfm_at_pwm(100.0) * active_ports * 1.05)
                                                    .max(t.flow_cfm * 1.2);
                                            let sys_pts: PlotPoints<'_> = (0..36)
                                                .map(|i| {
                                                    let q = q_hi * (i as f64) / 35.0;
                                                    [
                                                        q,
                                                        (k_sys * q * q).min(
                                                            fan.p_max_pa_at_pwm_density(100.0, rho)
                                                                * 1.25,
                                                        ),
                                                    ]
                                                })
                                                .collect();
                                            plot_ui.line(
                                                Line::new(lang.tr(TextKey::PlotSystemRq2), sys_pts)
                                                    .color(egui::Color32::from_rgb(245, 175, 65)),
                                            );
                                        }
                                        plot_ui.points(
                                            Points::new(
                                                lang.tr(TextKey::PlotOperatingPoint),
                                                vec![[t.flow_cfm, t.delta_p_pa]],
                                            )
                                            .color(egui::Color32::from_rgb(255, 50, 50))
                                            .radius(6.0_f32)
                                            .shape(MarkerShape::Circle)
                                            .filled(true),
                                        );
                                    }
                                });
                        } else {
                            ui.label(lang.tr(TextKey::AeroTelemetryHeader));
                            if let Some(s) = m.telemetry_history.back() {
                                ui.label(format!(
                                    "Cd: {:.3}  |  Cl: {:.3}  |  L/D: {:.2}",
                                    s.cd, s.cl, s.l_over_d
                                ));
                                ui.label(fmt3(
                                    lang.tr(TextKey::AeroForcesFmt),
                                    &format!("{:.2}", s.drag_n),
                                    &format!("{:.2}", s.lift_n),
                                    &format!("{:.2}", s.side_n),
                                ));
                            } else {
                                ui.label("Cd: --  |  Cl: --  |  L/D: --");
                            }

                            let cd_pts: PlotPoints<'_> = m
                                .telemetry_history
                                .iter()
                                .map(|s| [s.step as f64, s.cd])
                                .collect();
                            let cl_pts: PlotPoints<'_> = m
                                .telemetry_history
                                .iter()
                                .map(|s| [s.step as f64, s.cl])
                                .collect();

                            Plot::new("aero_forces_plot")
                                .height(130.0)
                                .legend(Legend::default())
                                .show(ui, |plot_ui| {
                                    plot_ui.line(
                                        Line::new("Cd", cd_pts)
                                            .color(egui::Color32::from_rgb(245, 130, 65)),
                                    );
                                    plot_ui.line(
                                        Line::new("Cl", cl_pts)
                                            .color(egui::Color32::from_rgb(70, 175, 255)),
                                    );
                                });
                        }

                        ui.horizontal_wrapped(|ui| {
                            if ui.button(lang.tr(TextKey::ExportCsv)).clicked() {
                                act.export_csv_clicked = true;
                            }
                            if ui.button(lang.tr(TextKey::SnapshotPng)).clicked() {
                                act.save_png_clicked = true;
                            }
                            #[cfg(not(target_arch = "wasm32"))]
                            {
                                let rec_lbl = if let Some(frames) = m.gif_frames {
                                    fmt1(lang.tr(TextKey::StopGifFmt), &frames.to_string())
                                } else {
                                    lang.tr(TextKey::RecordGif).to_string()
                                };
                                if ui.button(rec_lbl).clicked() {
                                    act.toggle_gif_clicked = true;
                                }
                            }
                        });
                        ui.horizontal_wrapped(|ui| {
                            if ui.button(lang.tr(TextKey::SaveLog)).clicked() {
                                act.save_log_clicked = true;
                            }
                            ui.hyperlink_to(
                                lang.tr(TextKey::ReportBug),
                                crate::diagnostics::BUG_REPORT_URL,
                            );
                        });

                        ui.separator();
                        ui.label(fmt5(
                            lang.tr(TextKey::Stats3dFmt),
                            &m.step_count_3d.to_string(),
                            &format!("{:.0}", m.effective_re_3d),
                            &format!("{:.1}", m.fps_ema),
                            &format!("{:.1}", m.mlups_ema),
                            &format!("{:.0}", m.vram_mib),
                        ));
                    }
                    AppMode::Karman2D => {
                        ui.horizontal_wrapped(|ui| {
                            let play_lbl = if *m.paused {
                                lang.tr(TextKey::Play)
                            } else {
                                lang.tr(TextKey::Pause)
                            };
                            if ui.button(play_lbl).clicked() {
                                *m.paused = !*m.paused;
                            }
                            if ui.button(lang.tr(TextKey::Reset)).clicked() {
                                act.reset_2d = true;
                            }
                            if ui.button(lang.tr(TextKey::OpenDxfSvg)).clicked() {
                                act.open_file_clicked = true;
                            }
                        });
                        ui.horizontal_wrapped(|ui| {
                            if ui.button(lang.tr(TextKey::DefaultCylinder)).clicked() {
                                act.reset_2d_cylinder = true;
                            }
                            if m.vector2d_summary.is_some()
                                && ui.button(lang.tr(TextKey::ExtrudeTo3d)).clicked()
                            {
                                act.reextrude_3d_vector = true;
                            }
                        });
                        if let Some((v_name, v_loops)) = m.vector2d_summary {
                            ui.label(fmt2(
                                lang.tr(TextKey::Profile2dFmt),
                                v_name,
                                &v_loops.to_string(),
                            ));
                            if ui
                                .add(
                                    egui::Slider::new(m.aoa_2d_deg, -45.0..=45.0)
                                        .text(lang.tr(TextKey::Aoa2dSlider)),
                                )
                                .changed()
                            {
                                act.reapply_2d_vector = true;
                            }
                            ui.add(
                                egui::Slider::new(m.extrude_depth_m, 0.005..=2.0)
                                    .logarithmic(true)
                                    .text(lang.tr(TextKey::ExtrudeDepthM)),
                            );
                        }
                        ui.add(
                            egui::Slider::new(m.steps_per_frame_2d, 1..=64)
                                .text(lang.tr(TextKey::StepsPerFrame)),
                        );
                        ui.add(
                            egui::Slider::new(m.reynolds_2d, 20.0..=1000.0)
                                .logarithmic(true)
                                .text("Re"),
                        );
                        ui.add(egui::Slider::new(m.u_lb_2d, 0.02..=0.14).text("u_lb"));
                        ui.radio_value(
                            m.vis2d_mode,
                            Vis2dMode::Vorticity,
                            lang.tr(TextKey::Vis2dVorticity),
                        );
                        ui.radio_value(
                            m.vis2d_mode,
                            Vis2dMode::Velocity,
                            lang.tr(TextKey::Vis2dVelocity),
                        );
                        ui.add(
                            egui::Slider::new(m.brush_radius, 2.0..=24.0)
                                .text(lang.tr(TextKey::BrushRadiusSlider)),
                        );
                        ui.label(lang.tr(TextKey::BrushHint2d));
                        ui.separator();
                        ui.label(fmt3(
                            lang.tr(TextKey::Stats2dFmt),
                            &m.step_count_2d.to_string(),
                            &format!("{:.1}", m.fps_ema),
                            &format!("{:.1}", m.mlups_ema),
                        ));
                        ui.horizontal_wrapped(|ui| {
                            if ui.button(lang.tr(TextKey::SaveLog)).clicked() {
                                act.save_log_clicked = true;
                            }
                            ui.hyperlink_to(
                                lang.tr(TextKey::ReportBug),
                                crate::diagnostics::BUG_REPORT_URL,
                            );
                        });
                    }
                }
            });
        });

    egui::CentralPanel::default()
        .frame(egui::Frame::NONE)
        .show(ctx, |ui| {
            viewport_rect = ui.available_rect_before_wrap();
            let response = ui.allocate_rect(viewport_rect, egui::Sense::drag());
            match *m.app_mode {
                AppMode::Tunnel3D => {
                    if response.dragged_by(egui::PointerButton::Primary) {
                        let d = response.drag_delta();
                        m.camera.orbit(-d.x * 0.008, d.y * 0.008);
                    } else if response.dragged_by(egui::PointerButton::Secondary)
                        || response.dragged_by(egui::PointerButton::Middle)
                    {
                        let d = response.drag_delta();
                        m.camera.pan(d.x * 0.002, d.y * 0.002);
                    }
                    if response.hovered() {
                        let (scroll_y, pinch) =
                            ui.input(|i| (i.smooth_scroll_delta.y, i.zoom_delta()));
                        if scroll_y.abs() > 0.01 {
                            m.camera.zoom((-scroll_y * 0.0028).exp().clamp(0.65, 1.55));
                        }
                        if (pinch - 1.0).abs() > 1.0e-4 {
                            m.camera.zoom((1.0 / pinch).clamp(0.65, 1.55));
                        }
                    }
                    if response.double_clicked() {
                        m.camera.reset();
                    }
                }
                AppMode::Karman2D => {
                    if response.dragged_by(egui::PointerButton::Primary)
                        || response.dragged_by(egui::PointerButton::Secondary)
                    {
                        if let Some(pos) = response.interact_pointer_pos() {
                            let u = ((pos.x - viewport_rect.left()) / viewport_rect.width())
                                .clamp(0.0, 1.0);
                            let v = 1.0
                                - ((pos.y - viewport_rect.top()) / viewport_rect.height())
                                    .clamp(0.0, 1.0);
                            let make_solid = response.dragged_by(egui::PointerButton::Primary);
                            act.paint_2d = Some((u, v, make_solid));
                        }
                    }
                }
            }
        });

    (viewport_rect, act)
}

#[derive(Clone, Copy, Debug)]
struct ProjectRuntimeSync {
    l_phys: f32,
    l_phys_overridden: bool,
    u_lb_override: Option<f32>,
    re_override: Option<f32>,
    altitude_km: f64,
    solar_activity: SolarActivity,
    fluid_temp_c: f64,
    use_custom_fan_array: bool,
}

impl ProjectRuntimeSync {
    fn from_project(proj: &ProjectFile) -> Self {
        Self {
            l_phys: proj.l_phys,
            l_phys_overridden: true,
            u_lb_override: (proj.u_lb.is_finite() && proj.u_lb > 0.0).then_some(proj.u_lb),
            re_override: proj.re_override,
            altitude_km: proj.fluid.altitude_km,
            solar_activity: proj.fluid.solar_activity,
            fluid_temp_c: proj.fluid.temperature_k - 273.15,
            use_custom_fan_array: proj.sim_mode == SimulationMode::InternalFlow,
        }
    }
}

impl RenderState {
    #[cfg(not(target_arch = "wasm32"))]
    fn new(window: Arc<Window>) -> Result<Self> {
        let instance = GpuContext::create_instance();
        let surface = instance.create_surface(window.clone())?;
        let gpu = pollster::block_on(GpuContext::from_instance_and_surface(
            instance,
            Some(&surface),
        ))?;
        let size = window.inner_size();
        Self::from_surface_and_gpu(window, surface, gpu, size.width, size.height)
    }

    pub(crate) fn from_surface_and_gpu(
        window: Arc<Window>,
        surface: wgpu::Surface<'static>,
        gpu: GpuContext,
        width: u32,
        height: u32,
    ) -> Result<Self> {
        let caps = surface.get_capabilities(&gpu.adapter);
        let format = caps
            .formats
            .iter()
            .copied()
            .find(|f| !f.is_srgb())
            .unwrap_or(caps.formats[0]);

        let config = wgpu::SurfaceConfiguration {
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            format,
            width: width.max(1),
            height: height.max(1),
            present_mode: wgpu::PresentMode::AutoVsync,
            alpha_mode: caps.alpha_modes[0],
            view_formats: vec![],
            desired_maximum_frame_latency: 2,
        };
        surface.configure(&gpu.device, &config);

        let egui_ctx = egui::Context::default();
        install_i18n_fonts(&egui_ctx);
        let lang = detect_initial_lang();
        window.set_title(lang.tr(TextKey::WindowTitle));
        #[cfg(target_arch = "wasm32")]
        crate::wasm::sync_web_dom_language(lang);
        let egui_winit = egui_winit::State::new(
            egui_ctx.clone(),
            egui::ViewportId::ROOT,
            &window,
            Some(window.scale_factor() as f32),
            None,
            None,
        );
        let egui_renderer =
            egui_wgpu::Renderer::new(&gpu.device, format, egui_wgpu::RendererOptions::default());

        let sim2d_cfg = Lbm2dConfig::default();
        let reynolds_2d = sim2d_cfg.reynolds;
        let u_lb_2d = sim2d_cfg.u_lb;
        let solver2d = Lbm2dSolver::new(gpu.clone(), sim2d_cfg)?;
        let mut vis2d = Vis2dRenderer::new(&gpu.device, format);
        vis2d.bind_solver(&gpu.device, &solver2d);

        #[cfg(target_arch = "wasm32")]
        let grid_preset = GridPreset::Fast;
        #[cfg(not(target_arch = "wasm32"))]
        let grid_preset =
            if u64::from(gpu.limits.max_storage_buffer_binding_size) >= 340 * 1024 * 1024 {
                GridPreset::Default
            } else {
                GridPreset::Fast
            };
        let preset = GeometryPreset::Naca0012;
        let raw_mesh = preset.build_mesh();
        let aoa_deg = 8.0_f32;
        let u_phys = 15.0_f32;
        let area_mode = AreaMode::Planform;
        let (nx, ny, nz) = grid_preset.dims();
        let voxel = voxelize_mesh(
            &raw_mesh,
            nx,
            ny,
            nz,
            &TransformConfig {
                pitch_aoa_deg: aoa_deg,
                ..Default::default()
            },
        );
        let sim3d_cfg = Lbm3dConfig {
            nx,
            ny,
            nz,
            u_phys,
            char_length_lb: voxel.char_length_lb as f32,
            frontal_area_lb: voxel.frontal_area_lb,
            planform_area_lb: voxel.planform_area_lb,
            area_mode,
            ..Default::default()
        };
        let solver3d = Lbm3dSolver::new_from_voxel(gpu.clone(), sim3d_cfg, &voxel)?;
        let particle_count = if (nx * ny * nz) <= 600_000 {
            64_000
        } else {
            200_000
        };
        let mut scene = SceneRenderer::new(
            &gpu.device,
            format,
            config.width,
            config.height,
            particle_count,
        );
        scene.bind_scene(&gpu.device, &gpu.queue, &solver3d, &voxel.transformed_mesh);

        let mut scene_opts = SceneOptions::default();
        scene_opts.slices.z_enabled = false;
        let mut scene_tree = SceneTree::default();
        let init_obj_id = scene_tree.add_object(
            &raw_mesh.name,
            Some(preset_to_code(preset).to_string()),
            raw_mesh.clone(),
            BodyRole::Solid,
            ObjectTransform::default(),
        );
        let probe_eval = ProbeEvaluator::new(&gpu);

        Ok(Self {
            egui_winit,
            egui_ctx,
            egui_renderer,
            app_mode: AppMode::Tunnel3D,
            solver2d,
            vis2d,
            vis2d_mode: Vis2dMode::Vorticity,
            reynolds_2d,
            u_lb_2d,
            brush_radius: 8.0,
            loaded_vector2d: None,
            extrude_depth_m: 0.10,
            aoa_2d_deg: 0.0,
            preset,
            is_custom_mesh: false,
            sim_mode: SimulationMode::ExternalTunnel,
            raw_mesh,
            voxel,
            grid_preset,
            backend: TunnelBackend::Single(Box::new(solver3d)),
            nested_enabled: false,
            nested_view_fine: true,
            ground_mode: GroundMode::FreeSlip,
            turbulence_mode: TurbulenceModel::Auto,
            scene,
            camera: OrbitCamera::default(),
            scene_opts,
            cutaway_y_enabled: false,
            cutaway_y_frac: 0.62,
            aoa_deg,
            u_phys,
            l_phys: Lbm3dConfig::default().l_phys,
            l_phys_overridden: false,
            u_lb_override: None,
            re_override: None,
            imported_extent_x_m: None,
            area_mode,
            fan_category: FanCategory::Printers3d,
            selected_fan_id: "5015".to_string(),
            fan_pwm_pct: 100.0,
            fan_axis: FlowAxis::PosX,
            fan_center_norm: [0.12, 0.5, 0.5],
            fan_center_overridden: false,
            custom_is_blower: false,
            custom_dim_a_mm: 80.0,
            custom_dim_b_mm: 25.0,
            custom_q_cfm: 45.0,
            custom_p_pa: 140.0,
            custom_swirl: 0.12,
            scene_tree,
            selected_object_id: Some(init_obj_id),
            append_next_mesh: false,
            fluid_preset: FluidPreset::AirAtmosphere,
            altitude_km: 0.0,
            solar_activity: SolarActivity::Nominal,
            fluid_temp_c: 20.0,
            fluid: FluidSpec::default(),
            fan_ports: Vec::new(),
            use_custom_fan_array: false,
            selected_fan_idx: 0,
            duct_bc: DuctBoundaryConfig::default(),
            duct_mass_flow_val: 0.05,
            duct_inlet_p_val: 50.0,
            duct_outlet_p_val: 0.0,
            porous_zones: Vec::new(),
            selected_porous_idx: 0,
            passive_scalar: PassiveScalarConfig::default(),
            probe_eval,
            point_probe_enabled: false,
            point_probe: PointProbeSpec::default(),
            line_rake_enabled: false,
            line_rake: LineRakeSpec::default(),
            flux_planes: Vec::new(),
            probe_results: ProbeEvalResults::default(),
            unknown_modules: std::collections::BTreeMap::new(),
            module_mgr: ModuleManagerState::default(),
            #[cfg(feature = "thermal")]
            thermal_ui: crate::panels::thermal_panel::ThermalUiState::default(),
            #[cfg(feature = "multiphase")]
            multiphase_ui: crate::panels::multiphase_panel::MultiphaseUiState::default(),
            #[cfg(feature = "rotors")]
            rotors_ui: crate::panels::rotors_panel::RotorsUiState::default(),
            #[cfg(feature = "rarefied")]
            rarefied_ui: crate::panels::rarefied_panel::RarefiedUiState::default(),
            #[cfg(feature = "fsi")]
            fsi_ui: crate::panels::fsi_panel::FsiUiState::default(),
            #[cfg(feature = "opt")]
            opt_ui: crate::panels::opt_panel::OptUiState::default(),
            error_banner: None,
            status_banner: None,
            lang,
            telemetry_history: VecDeque::with_capacity(400),
            all_telemetry: Vec::new(),
            internal_history: VecDeque::with_capacity(400),
            all_internal_telemetry: Vec::new(),
            #[cfg(not(target_arch = "wasm32"))]
            gif_capture: None,
            frame_counter: 0,
            paused: false,
            steps_per_frame_3d: 4,
            steps_per_frame_2d: 12,
            last_frame: Instant::now(),
            fps_ema: 60.0,
            mlups_ema: 0.0,
            surface,
            config,
            gpu,
            window,
        })
    }

    pub(crate) fn set_lang(&mut self, lang: Lang, persist: bool) {
        self.lang = lang;
        self.window.set_title(lang.tr(TextKey::WindowTitle));
        if persist {
            save_preferred_lang(lang);
        }
        #[cfg(target_arch = "wasm32")]
        crate::wasm::sync_web_dom_language(lang);
    }

    fn current_fan_spec(&self) -> FanSpec {
        if self.fan_category == FanCategory::Custom {
            let shape = if self.custom_is_blower {
                FanShape::RadialBlower {
                    width_mm: self.custom_dim_a_mm,
                    height_mm: self.custom_dim_b_mm,
                }
            } else {
                FanShape::AxialCircle {
                    diameter_mm: self.custom_dim_a_mm,
                    hub_ratio: 0.35,
                }
            };
            return FanSpec::custom(
                "Custom Fan",
                shape,
                self.custom_q_cfm,
                self.custom_p_pa,
                self.custom_swirl,
            );
        }
        find_fan_preset(&self.selected_fan_id).unwrap_or_else(|| {
            fan_presets_in_category(self.fan_category)
                .into_iter()
                .next()
                .unwrap_or_else(|| galecfd_lbm::FanPort::default_blower_5015().fan)
        })
    }

    fn rebuild_3d_geometry(&mut self, reallocate_grid: bool) {
        if self.sim_mode == SimulationMode::InternalFlow {
            self.nested_enabled = false;
        }
        let (nx, ny, nz) = self.grid_preset.dims();
        #[cfg_attr(not(feature = "internal"), allow(unused_variables))]
        let preset_opt = (!self.is_custom_mesh).then_some(self.preset);
        let is_ground_vehicle = self.sim_mode == SimulationMode::ExternalTunnel
            && !self.is_custom_mesh
            && matches!(
                self.preset,
                GeometryPreset::Ahmed25Stilts | GeometryPreset::Ahmed35Stilts
            );
        let transform_cfg = if self.sim_mode == SimulationMode::InternalFlow {
            #[cfg(feature = "internal")]
            {
                galecfd_internal::build_internal_transform(preset_opt, nx, ny, nz, self.aoa_deg)
            }
            #[cfg(not(feature = "internal"))]
            {
                TransformConfig {
                    pitch_aoa_deg: self.aoa_deg,
                    ..Default::default()
                }
            }
        } else if is_ground_vehicle {
            let l_lb = (nx as f32 * 0.36).min(ny as f32 * 0.78);
            let scale = l_lb / self.raw_mesh.extent().x.max(1.0e-6);
            let cy = -0.5 + 0.5 * self.raw_mesh.extent().y * scale;
            TransformConfig {
                pitch_aoa_deg: self.aoa_deg,
                target_length_lb: Some(l_lb),
                center_lb: Some([nx as f32 * 0.32, cy, (nz as f32 - 1.0) * 0.5]),
                ..Default::default()
            }
        } else {
            TransformConfig {
                pitch_aoa_deg: self.aoa_deg,
                ..Default::default()
            }
        };
        let use_scene_tree = self.scene_tree.objects.len() > 1
            || self.scene_tree.objects.first().is_some_and(|o| {
                o.transform != ObjectTransform::default() || o.role != BodyRole::Solid
            });
        let mut scene_zone_bounds: Option<SceneZoneBounds> = None;
        let voxel = if use_scene_tree && !self.scene_tree.objects.is_empty() {
            let build = self
                .scene_tree
                .build_voxel_grid(nx, ny, nz, Some(&transform_cfg));
            let zb = build.zone_bounds();
            zb.apply_to_zones(
                nx,
                ny,
                nz,
                &mut self.duct_bc,
                &mut self.porous_zones,
                &mut self.fan_ports,
            );
            scene_zone_bounds = Some(zb);
            build.grid
        } else {
            SceneZoneBounds::default().apply_to_zones(
                nx,
                ny,
                nz,
                &mut self.duct_bc,
                &mut self.porous_zones,
                &mut self.fan_ports,
            );
            voxelize_mesh(&self.raw_mesh, nx, ny, nz, &transform_cfg)
        };

        self.telemetry_history.clear();
        self.all_telemetry.clear();
        self.internal_history.clear();
        self.all_internal_telemetry.clear();
        if reallocate_grid {
            self.probe_results = ProbeEvalResults::default();
        }

        if self.sim_mode == SimulationMode::InternalFlow {
            #[cfg(not(feature = "internal"))]
            {
                let _ = scene_zone_bounds;
                self.error_banner = Some(
                    "Internal Cooling module is not compiled in this Lite build (rebuild with `--features internal`).".to_string(),
                );
                self.sim_mode = SimulationMode::ExternalTunnel;
            }
            #[cfg(feature = "internal")]
            {
                let mut setup = galecfd_internal::build_internal_flow_setup(
                    preset_opt,
                    &voxel,
                    Some(self.current_fan_spec()),
                    self.fan_pwm_pct,
                    Some(self.fan_axis),
                    self.fan_center_overridden.then_some(self.fan_center_norm),
                );
                if self.use_custom_fan_array {
                    setup.internal_flow.ports = self.fan_ports.clone();
                } else {
                    self.fan_ports = setup.internal_flow.ports.clone();
                }
                if !self.l_phys_overridden {
                    self.l_phys = setup.l_phys;
                }
                if let Some(ref zb) = scene_zone_bounds {
                    zb.apply_to_ports(nx, ny, nz, &mut setup.internal_flow.ports);
                    if !zb.fan_bounds_lb.is_empty() {
                        self.fan_ports = setup.internal_flow.ports.clone();
                    }
                } else {
                    for fp in &mut setup.internal_flow.ports {
                        fp.size_lb_override = None;
                    }
                }
                if !self.fan_center_overridden {
                    if let Some(p0) = setup.internal_flow.ports.first() {
                        self.fan_center_norm = p0.center_norm;
                    }
                }
                let turb = if matches!(self.turbulence_mode, TurbulenceModel::Auto) {
                    TurbulenceModel::Wale
                } else {
                    self.turbulence_mode
                };
                let cfg = Lbm3dConfig {
                    nx,
                    ny,
                    nz,
                    u_phys: setup.u_phys,
                    l_phys: self.l_phys,
                    u_lb: self.u_lb_override.unwrap_or(setup.u_lb),
                    re_override: self.re_override,
                    char_length_lb: voxel.char_length_lb as f32,
                    frontal_area_lb: voxel.frontal_area_lb,
                    planform_area_lb: voxel.planform_area_lb,
                    turbulence: turb,
                    precision: StoragePrecision::F32,
                    simulation_mode: SimulationMode::InternalFlow,
                    internal_flow: setup.internal_flow,
                    fluid: self.fluid.clone(),
                    porous_zones: self.porous_zones.clone(),
                    duct_bc: self.duct_bc.clone(),
                    passive_scalar: self.passive_scalar,
                    ..Default::default()
                };
                match Lbm3dSolver::new_from_voxel(self.gpu.clone(), cfg, &voxel) {
                    Ok(new_solver) => {
                        self.backend = TunnelBackend::Single(Box::new(new_solver));
                        self.voxel = voxel;
                        if let Some(active) = self.backend.active_lbm(false) {
                            self.scene.bind_scene(
                                &self.gpu.device,
                                &self.gpu.queue,
                                active,
                                &self.voxel.transformed_mesh,
                            );
                            if self.passive_scalar.enabled {
                                self.scene.rebind_scalar(&self.gpu.device, active);
                            }
                        }
                        self.refresh_declarative_overlays();
                        self.error_banner = None;
                    }
                    Err(e) => {
                        self.error_banner = Some(fmt1(
                            self.lang.tr(TextKey::ErrInternalAlloc),
                            &e.to_string(),
                        ));
                    }
                }
                return;
            }
        }

        if self.nested_enabled {
            let vram_budget = if cfg!(target_arch = "wasm32") {
                256 * 1024 * 1024
            } else {
                self.gpu
                    .limits
                    .max_buffer_size
                    .clamp(512 * 1024 * 1024, 2_000_000_000)
            };
            let nu = self.fluid.kinematic_viscosity_m2_s();
            let est_re = self.re_override.map_or_else(
                || (f64::from(self.u_phys) * f64::from(self.l_phys) / nu).max(1.0),
                f64::from,
            );
            let zones_or_duct_or_scalar = self.porous_zones.iter().any(|z| z.enabled)
                || self.duct_bc.inlet != DuctInletMode::DefaultVelocity
                || self.duct_bc.outlet != DuctOutletMode::DefaultAmbient
                || self.passive_scalar.enabled;

            #[cfg(not(target_arch = "wasm32"))]
            if !zones_or_duct_or_scalar && self.gpu.limits.max_storage_buffers_per_shader_stage >= 9
            {
                let default_cfg = Lbm3dConfig::default();
                let oct_sim_cfg = Lbm3dConfig {
                    nx,
                    ny,
                    nz,
                    u_phys: self.u_phys,
                    l_phys: self.l_phys,
                    u_lb: self.u_lb_override.unwrap_or(default_cfg.u_lb),
                    re_override: self.re_override,
                    char_length_lb: voxel.char_length_lb as f32,
                    frontal_area_lb: voxel.frontal_area_lb,
                    planform_area_lb: voxel.planform_area_lb,
                    ground_mode: self.ground_mode,
                    turbulence: self.turbulence_mode,
                    precision: StoragePrecision::F32,
                    area_mode: self.area_mode,
                    fluid: self.fluid.clone(),
                    ..default_cfg
                };
                let oct_cfg = AutoOctreeConfig {
                    reynolds: est_re,
                    vram_budget_bytes: vram_budget,
                    max_levels: None,
                    auto_wake_corridor: true,
                    dynamic_amr_enabled: true,
                    ..Default::default()
                };
                if let Ok(octree) = SparseOctreeSolver::new_auto(
                    self.gpu.clone(),
                    oct_sim_cfg,
                    &voxel.transformed_mesh,
                    oct_cfg,
                ) {
                    let sum = octree.summary();
                    let baffles = sum
                        .per_level_stats
                        .last()
                        .map_or(0, |s| s.thin_baffle_links);
                    self.status_banner = Some(format!(
                        "Auto-Octree: {}L ({}x BL, y+~{:.1}, {:.1}x VRAM save, {} bricks, baffles={})",
                        sum.num_levels,
                        sum.max_refinement_factor,
                        sum.estimated_y_plus,
                        sum.vram_savings_ratio,
                        sum.total_active_bricks,
                        baffles,
                    ));
                    self.voxel = voxel;
                    self.scene.bind_octree_scene(
                        &self.gpu.device,
                        &self.gpu.queue,
                        &octree,
                        &self.voxel.transformed_mesh,
                    );
                    self.backend = TunnelBackend::SparseOctree {
                        solver: Box::new(octree),
                        pending_sample: None,
                        last_amr_step: 0,
                    };
                    self.error_banner = None;
                    return;
                }
            }
            let _ = zones_or_duct_or_scalar;

            let hierarchy =
                build_auto_nested_for_gui(&voxel, self.ground_mode, false, est_re, vram_budget);
            let f_idx = hierarchy.force_level_idx.max(1);
            let area_scale = 4.0_f64.powi(f_idx as i32);
            let force_voxel = hierarchy.voxels[f_idx - 1].clone();
            let default_cfg = Lbm3dConfig::default();
            let cfg = Lbm3dConfig {
                nx,
                ny,
                nz,
                u_phys: self.u_phys,
                l_phys: self.l_phys,
                u_lb: self.u_lb_override.unwrap_or(default_cfg.u_lb),
                re_override: self.re_override,
                char_length_lb: voxel.char_length_lb as f32,
                frontal_area_lb: force_voxel.frontal_area_lb / area_scale,
                planform_area_lb: force_voxel.planform_area_lb / area_scale,
                ground_mode: self.ground_mode,
                turbulence: self.turbulence_mode,
                precision: StoragePrecision::F32,
                area_mode: self.area_mode,
                fluid: self.fluid.clone(),
                porous_zones: self.porous_zones.clone(),
                duct_bc: self.duct_bc.clone(),
                passive_scalar: self.passive_scalar,
                ..default_cfg
            };
            match NestedGridSolver::new_from_auto_hierarchy(
                self.gpu.clone(),
                cfg,
                &voxel,
                &hierarchy,
            ) {
                Ok(nested) => {
                    let n_lvls = nested.levels().len();
                    let baffles = nested.force_level().thin_baffle_link_count();
                    self.status_banner = Some(format!(
                        "Auto-Mesh: {} levels ({}x BL, est y+~{:.1}, baffles={})",
                        n_lvls,
                        hierarchy.effective_refinement_factor,
                        hierarchy.estimated_finest_y_plus,
                        baffles,
                    ));
                    self.voxel = voxel;
                    self.backend = TunnelBackend::Nested {
                        solver: Box::new(nested),
                        fine_voxel: Box::new(force_voxel),
                    };
                    if let Some(active) = self.backend.active_lbm(self.nested_view_fine) {
                        self.scene.bind_scene(
                            &self.gpu.device,
                            &self.gpu.queue,
                            active,
                            self.backend.active_mesh(&self.voxel, self.nested_view_fine),
                        );
                        if self.passive_scalar.enabled {
                            self.scene.rebind_scalar(&self.gpu.device, active);
                        }
                    }
                    self.error_banner = None;
                    return;
                }
                Err(e) => {
                    self.nested_enabled = false;
                    self.error_banner =
                        Some(fmt1(self.lang.tr(TextKey::ErrNestedFailed), &e.to_string()));
                }
            }
        }

        let zones_or_duct_active = self.porous_zones.iter().any(|z| z.enabled)
            || self.duct_bc.inlet != DuctInletMode::DefaultVelocity
            || self.duct_bc.outlet != DuctOutletMode::DefaultAmbient;
        let need_alloc = reallocate_grid
            || !matches!(self.backend, TunnelBackend::Single(_))
            || (zones_or_duct_active && !self.backend.supports_zones_and_duct_bc());
        if need_alloc {
            let default_cfg = Lbm3dConfig::default();
            let cfg = Lbm3dConfig {
                nx,
                ny,
                nz,
                u_phys: self.u_phys,
                l_phys: self.l_phys,
                u_lb: self.u_lb_override.unwrap_or(default_cfg.u_lb),
                re_override: self.re_override,
                char_length_lb: voxel.char_length_lb as f32,
                frontal_area_lb: voxel.frontal_area_lb,
                planform_area_lb: voxel.planform_area_lb,
                ground_mode: self.ground_mode,
                turbulence: self.turbulence_mode,
                precision: StoragePrecision::F32,
                area_mode: self.area_mode,
                fluid: self.fluid.clone(),
                porous_zones: self.porous_zones.clone(),
                duct_bc: self.duct_bc.clone(),
                passive_scalar: self.passive_scalar,
                ..default_cfg
            };
            match Lbm3dSolver::new_from_voxel(self.gpu.clone(), cfg, &voxel) {
                Ok(new_solver) => {
                    self.backend = TunnelBackend::Single(Box::new(new_solver));
                    self.voxel = voxel;
                    if let Some(active) = self.backend.active_lbm(self.nested_view_fine) {
                        self.scene.bind_scene(
                            &self.gpu.device,
                            &self.gpu.queue,
                            active,
                            &self.voxel.transformed_mesh,
                        );
                        if self.passive_scalar.enabled {
                            self.scene.rebind_scalar(&self.gpu.device, active);
                        }
                    }
                    self.error_banner = None;
                }
                Err(e) => {
                    self.error_banner =
                        Some(fmt1(self.lang.tr(TextKey::ErrGridAlloc), &e.to_string()));
                }
            }
        } else if let TunnelBackend::Single(solver) = &mut self.backend {
            if let Err(e) = solver.reset_with_voxel(&voxel) {
                self.error_banner =
                    Some(fmt1(self.lang.tr(TextKey::ErrSolverReset), &e.to_string()));
                return;
            }
            solver.config_mut().re_override = self.re_override;
            solver.set_u_phys(self.u_phys);
            solver.set_l_phys(self.l_phys);
            solver.set_fluid(self.fluid.clone());
            solver.set_porous_zones(self.porous_zones.clone());
            solver.set_duct_bc(self.duct_bc.clone(), Some(&voxel.sdf));
            let _ = solver.set_passive_scalar_config(self.passive_scalar);
            self.voxel = voxel;
            self.scene.bind_scene(
                &self.gpu.device,
                &self.gpu.queue,
                solver,
                &self.voxel.transformed_mesh,
            );
            if self.passive_scalar.enabled {
                self.scene.rebind_scalar(&self.gpu.device, solver);
            }
            self.error_banner = None;
        }
    }

    fn is_vector2d_input(name: &str, bytes: &[u8]) -> bool {
        let lower = name.to_ascii_lowercase();
        if lower.ends_with(".dxf") || lower.ends_with(".svg") || lower.ends_with(".svgz") {
            return true;
        }
        if lower.ends_with(".stl") || lower.ends_with(".obj") {
            return false;
        }
        let head = std::str::from_utf8(&bytes[..bytes.len().min(512)]).unwrap_or("");
        let trim = head.trim_start_matches('\u{feff}').trim_start();
        trim.starts_with('<') && (trim.contains("<svg") || trim.starts_with("<?xml"))
    }

    fn apply_vector2d_to_2d(&mut self) {
        let Some(vec2d) = &self.loaded_vector2d else {
            return;
        };
        let cfg = self.solver2d.config();
        let (mask, char_len) = vec2d.rasterize_2d(cfg.nx, cfg.ny, self.aoa_2d_deg, 0.36, 0.28);
        let name = vec2d.name.clone();
        let count = vec2d.contours.len();
        match self.solver2d.set_obstacle_mask(&mask, Some(char_len)) {
            Ok(()) => {
                self.app_mode = AppMode::Karman2D;
                self.error_banner = None;
                self.status_banner = Some(fmt3(
                    self.lang.tr(TextKey::StatusLoaded2dProfile),
                    &name,
                    &count.to_string(),
                    &format!("{:.1}", self.aoa_2d_deg),
                ));
            }
            Err(e) => {
                self.error_banner = Some(fmt2(
                    self.lang.tr(TextKey::ErrRasterize2d),
                    &name,
                    &e.to_string(),
                ));
            }
        }
    }

    fn apply_vector2d_to_3d(&mut self) {
        let Some(vec2d) = &self.loaded_vector2d else {
            return;
        };
        let name = vec2d.name.clone();
        match vec2d.extrude_to_mesh(self.extrude_depth_m) {
            Ok(mesh) => {
                self.app_mode = AppMode::Tunnel3D;
                self.is_custom_mesh = true;
                self.imported_extent_x_m = Some(mesh.extent().x);
                self.l_phys = Lbm3dConfig::default().l_phys;
                self.l_phys_overridden = false;
                self.u_lb_override = None;
                self.re_override = None;
                self.raw_mesh = mesh;
                self.area_mode = AreaMode::Frontal;
                self.ground_mode = GroundMode::FreeSlip;
                self.backend.set_area_mode(AreaMode::Frontal);
                self.error_banner = None;
                self.status_banner = Some(fmt2(
                    self.lang.tr(TextKey::StatusExtruded),
                    &name,
                    &format!("{:.3}", self.extrude_depth_m),
                ));
                self.rebuild_3d_geometry(true);
            }
            Err(e) => {
                self.error_banner = Some(fmt2(
                    self.lang.tr(TextKey::ErrExtrudeFailed),
                    &name,
                    &e.to_string(),
                ));
            }
        }
    }

    pub(crate) fn apply_project(&mut self, proj: ProjectFile, source_name: &str) {
        self.loaded_vector2d = None;
        self.app_mode = AppMode::Tunnel3D;
        self.is_custom_mesh = true;
        self.scene_tree = proj.into_scene_tree();
        self.selected_object_id = self.scene_tree.objects.first().map(|o| o.id);
        if let Some(first) = self.scene_tree.objects.first() {
            self.raw_mesh = first.source_mesh.clone();
        }
        let sync = ProjectRuntimeSync::from_project(&proj);
        self.sim_mode = proj.sim_mode;
        self.grid_preset = proj.grid_preset;
        self.u_phys = proj.u_phys;
        self.aoa_deg = proj.aoa_deg;
        self.l_phys = sync.l_phys;
        self.l_phys_overridden = sync.l_phys_overridden;
        self.u_lb_override = sync.u_lb_override;
        self.re_override = sync.re_override;
        self.imported_extent_x_m = None;
        self.ground_mode = proj.ground_mode;
        self.turbulence_mode = proj.turbulence;
        self.fluid = proj.fluid;
        self.fluid_preset = self.fluid.preset;
        self.altitude_km = sync.altitude_km;
        self.solar_activity = sync.solar_activity;
        self.fluid_temp_c = sync.fluid_temp_c;
        self.fan_ports = proj.ports;
        self.use_custom_fan_array = sync.use_custom_fan_array;
        self.selected_fan_idx = 0;
        self.duct_bc = proj.duct_bc;
        self.porous_zones = proj.porous_zones;
        self.selected_porous_idx = 0;
        self.passive_scalar = proj.passive_scalar;
        if let Some(pp) = proj.point_probe {
            self.point_probe_enabled = true;
            self.point_probe = pp;
        } else {
            self.point_probe_enabled = false;
        }
        if let Some(lr) = proj.line_rake {
            self.line_rake_enabled = true;
            self.line_rake = lr;
        } else {
            self.line_rake_enabled = false;
        }
        self.flux_planes = proj.flux_planes;
        self.scene_opts.clip_box = proj.clip_box;
        self.camera = proj.camera;
        self.unknown_modules = proj.unknown_modules;
        self.nested_enabled = false;
        self.error_banner = None;
        self.status_banner = Some(fmt1(
            self.lang.tr(TextKey::StatusLoadedProject),
            source_name,
        ));
        self.rebuild_3d_geometry(true);
    }

    pub(crate) fn load_mesh_from_bytes(&mut self, name: &str, bytes: &[u8]) {
        let lower = name.to_ascii_lowercase();
        let append = std::mem::take(&mut self.append_next_mesh);

        if lower.ends_with(".galecfd") {
            match std::str::from_utf8(bytes)
                .map_err(|e| e.to_string())
                .and_then(ProjectFile::from_json)
            {
                Ok(proj) => self.apply_project(proj, name),
                Err(e) => {
                    self.error_banner = Some(fmt2(self.lang.tr(TextKey::ErrProjectLoad), name, &e));
                }
            }
            return;
        }

        if lower.ends_with(".3mf") {
            match load_3mf_bytes(bytes, name) {
                Ok(parts) => {
                    self.loaded_vector2d = None;
                    self.app_mode = AppMode::Tunnel3D;
                    self.is_custom_mesh = true;
                    let (mut min_x, mut max_x) = (f32::INFINITY, f32::NEG_INFINITY);
                    for part in &parts {
                        min_x = min_x.min(part.mesh.bounds_min[0]);
                        max_x = max_x.max(part.mesh.bounds_max[0]);
                    }
                    if !append {
                        self.scene_tree.clear();
                        self.l_phys = Lbm3dConfig::default().l_phys;
                        self.l_phys_overridden = false;
                        self.u_lb_override = None;
                        self.re_override = None;
                        self.imported_extent_x_m =
                            (min_x.is_finite() && max_x.is_finite() && max_x > min_x)
                                .then_some(max_x - min_x);
                    }
                    self.scene_tree.add_3mf_parts(parts);
                    self.selected_object_id = self.scene_tree.objects.last().map(|o| o.id);
                    if let Some(first) = self.scene_tree.objects.first() {
                        self.raw_mesh = first.source_mesh.clone();
                    }
                    self.error_banner = None;
                    self.status_banner = Some(fmt1(self.lang.tr(TextKey::StatusLoadedFile), name));
                    self.rebuild_3d_geometry(true);
                }
                Err(e) => {
                    self.error_banner = Some(fmt2(
                        self.lang.tr(TextKey::ErrLoadFile),
                        name,
                        &e.to_string(),
                    ));
                }
            }
            return;
        }

        if Self::is_vector2d_input(name, bytes) {
            match load_vector2d_bytes(bytes, name) {
                Ok(vec2d) => {
                    self.loaded_vector2d = Some(vec2d);
                    if self.app_mode == AppMode::Karman2D {
                        self.apply_vector2d_to_2d();
                    } else {
                        self.apply_vector2d_to_3d();
                    }
                }
                Err(e) => {
                    self.error_banner = Some(fmt2(
                        self.lang.tr(TextKey::ErrLoadFile),
                        name,
                        &e.to_string(),
                    ));
                }
            }
            return;
        }
        match load_mesh_bytes(bytes, name) {
            Ok(mesh) => {
                self.loaded_vector2d = None;
                self.app_mode = AppMode::Tunnel3D;
                self.is_custom_mesh = true;
                if !append {
                    self.scene_tree.clear();
                    self.imported_extent_x_m = Some(mesh.extent().x);
                    self.l_phys = Lbm3dConfig::default().l_phys;
                    self.l_phys_overridden = false;
                    self.u_lb_override = None;
                    self.re_override = None;
                    self.raw_mesh = mesh.clone();
                    self.area_mode = AreaMode::Frontal;
                    self.ground_mode = GroundMode::FreeSlip;
                    self.backend.set_area_mode(AreaMode::Frontal);
                }
                let obj_name = mesh.name.clone();
                let id = self.scene_tree.add_object(
                    &obj_name,
                    None,
                    mesh,
                    BodyRole::Solid,
                    ObjectTransform::default(),
                );
                self.selected_object_id = Some(id);
                self.error_banner = None;
                self.status_banner = Some(fmt1(self.lang.tr(TextKey::StatusLoadedFile), name));
                self.rebuild_3d_geometry(true);
            }
            Err(e) => {
                self.error_banner = Some(fmt2(
                    self.lang.tr(TextKey::ErrLoadFile),
                    name,
                    &e.to_string(),
                ));
            }
        }
    }

    pub(crate) fn select_preset(&mut self, p: GeometryPreset) {
        self.loaded_vector2d = None;
        self.app_mode = AppMode::Tunnel3D;
        self.is_custom_mesh = false;
        self.imported_extent_x_m = None;
        self.l_phys = Lbm3dConfig::default().l_phys;
        self.l_phys_overridden = false;
        self.u_lb_override = None;
        self.re_override = None;
        self.fan_center_overridden = false;
        self.use_custom_fan_array = false;
        self.preset = p;
        self.raw_mesh = p.build_mesh();
        self.scene_tree.clear();
        let obj_id = self.scene_tree.add_object(
            &self.raw_mesh.name,
            Some(preset_to_code(p).to_string()),
            self.raw_mesh.clone(),
            BodyRole::Solid,
            ObjectTransform::default(),
        );
        self.selected_object_id = Some(obj_id);
        self.area_mode = if p.is_wing_planform() {
            AreaMode::Planform
        } else {
            AreaMode::Frontal
        };
        self.ground_mode = if matches!(
            p,
            GeometryPreset::Ahmed25Stilts | GeometryPreset::Ahmed35Stilts
        ) {
            GroundMode::MovingBelt
        } else {
            GroundMode::FreeSlip
        };
        if p.is_internal_preset() {
            self.sim_mode = SimulationMode::InternalFlow;
            self.nested_enabled = false;
            self.aoa_deg = 0.0;
            self.fan_pwm_pct = 100.0;
            self.fan_axis = FlowAxis::PosX;
            self.scene_opts.particles.enabled = true;
            self.scene_opts.particles.emitter = EmitterMode::FanPorts;
            match p {
                GeometryPreset::PrinterDuct5015 => {
                    self.fan_category = FanCategory::Printers3d;
                    self.selected_fan_id = "5015".to_string();
                    self.scene_opts.slices.z_enabled = true;
                    self.scene_opts.slices.z_frac = 0.50;
                    self.scene_opts.slices.y_enabled = false;
                    self.scene_opts.cutaway_at_z_slice = true;
                    self.cutaway_y_enabled = false;
                    self.scene_opts.cutaway_y_frac = None;
                    self.scene_opts.surface_mode = MeshSurfaceMode::SurfaceCp;
                    self.camera = OrbitCamera {
                        target: Vec3::new(-0.12, 0.01, 0.0),
                        yaw: 0.34,
                        pitch: 0.24,
                        distance: 1.32,
                        ..Default::default()
                    };
                }
                GeometryPreset::ServerChassis2U => {
                    self.fan_category = FanCategory::ServersDataCenters;
                    self.selected_fan_id = "8038".to_string();
                    self.scene_opts.slices.z_enabled = false;
                    self.scene_opts.slices.y_enabled = true;
                    self.scene_opts.slices.y_frac = 0.50;
                    self.scene_opts.cutaway_at_z_slice = false;
                    self.cutaway_y_enabled = true;
                    self.cutaway_y_frac = 0.62;
                    self.scene_opts.cutaway_y_frac = Some(0.62);
                    self.scene_opts.surface_mode = MeshSurfaceMode::Shaded;
                    self.camera = OrbitCamera {
                        target: Vec3::new(0.0, -0.02, 0.0),
                        yaw: 0.54,
                        pitch: 0.62,
                        distance: 1.92,
                        ..Default::default()
                    };
                }
                _ => {}
            }
        } else {
            self.sim_mode = SimulationMode::ExternalTunnel;
            self.cutaway_y_enabled = false;
            self.scene_opts.cutaway_y_frac = None;
            self.scene_opts.cutaway_at_z_slice = false;
            self.scene_opts.slices.y_enabled = false;
            self.scene_opts.particles.emitter = EmitterMode::FocusBox;
            self.camera = OrbitCamera::default();
        }
        self.backend.set_area_mode(self.area_mode);
        self.error_banner = None;
        self.status_banner = Some(fmt1(
            self.lang.tr(TextKey::StatusLoadedPreset),
            self.lang.geometry_preset(p),
        ));
        self.rebuild_3d_geometry(true);
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn load_mesh_from_path(&mut self, path: &std::path::Path) {
        match std::fs::read(path) {
            Ok(bytes) => {
                let name = path
                    .file_name()
                    .and_then(|s| s.to_str())
                    .unwrap_or("mesh.stl");
                self.load_mesh_from_bytes(name, &bytes);
            }
            Err(e) => {
                self.error_banner = Some(fmt2(
                    self.lang.tr(TextKey::ErrLoadFile),
                    &path.display().to_string(),
                    &e.to_string(),
                ));
            }
        }
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn save_clean_snapshot(&mut self, path: &std::path::Path) {
        let target = OffscreenTarget::new(&self.gpu.device, 1600, 900);
        self.scene
            .ensure_size(&self.gpu.device, target.width, target.height);
        let mut encoder = self
            .gpu
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("clean-snapshot"),
            });
        if self.config.format == target.color_format {
            self.scene.render_view(
                &self.gpu.queue,
                &mut encoder,
                RenderTarget {
                    view: &target.color_view,
                    viewport: None,
                },
                self.backend.render_view(self.nested_view_fine),
                &self.camera,
                &self.scene_opts,
            );
            self.gpu.queue.submit(Some(encoder.finish()));
            match target.save_png_blocking(&self.gpu, path) {
                Ok(()) => {
                    self.status_banner = Some(fmt1(
                        self.lang.tr(TextKey::StatusSavedFile),
                        &path.display().to_string(),
                    ));
                }
                Err(e) => {
                    self.error_banner = Some(fmt1(
                        self.lang.tr(TextKey::ErrSnapshotFailed),
                        &e.to_string(),
                    ));
                }
            }
        } else {
            let off_tex = self.gpu.device.create_texture(&wgpu::TextureDescriptor {
                label: Some("snap-tex"),
                size: wgpu::Extent3d {
                    width: target.width,
                    height: target.height,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: self.config.format,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
                view_formats: &[],
            });
            let off_view = off_tex.create_view(&wgpu::TextureViewDescriptor::default());
            self.scene.render_view(
                &self.gpu.queue,
                &mut encoder,
                RenderTarget {
                    view: &off_view,
                    viewport: None,
                },
                self.backend.render_view(self.nested_view_fine),
                &self.camera,
                &self.scene_opts,
            );
            let align = wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
            let padded_row = (target.width * 4).div_ceil(align) * align;
            let readback = self.gpu.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("snap-readback"),
                size: u64::from(padded_row) * u64::from(target.height),
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            encoder.copy_texture_to_buffer(
                wgpu::TexelCopyTextureInfo {
                    texture: &off_tex,
                    mip_level: 0,
                    origin: wgpu::Origin3d::ZERO,
                    aspect: wgpu::TextureAspect::All,
                },
                wgpu::TexelCopyBufferInfo {
                    buffer: &readback,
                    layout: wgpu::TexelCopyBufferLayout {
                        offset: 0,
                        bytes_per_row: Some(padded_row),
                        rows_per_image: Some(target.height),
                    },
                },
                wgpu::Extent3d {
                    width: target.width,
                    height: target.height,
                    depth_or_array_layers: 1,
                },
            );
            self.gpu.queue.submit(Some(encoder.finish()));
            if let Ok(padded) = self
                .gpu
                .read_buffer_blocking::<u8>(&readback, (padded_row * target.height) as usize)
            {
                let rgba = unpack_surface_rgba(
                    &padded,
                    target.width,
                    target.height,
                    padded_row,
                    self.config.format,
                );
                match galecfd_render::save_rgba_png(path, target.width, target.height, &rgba) {
                    Ok(()) => {
                        self.status_banner = Some(fmt1(
                            self.lang.tr(TextKey::StatusSavedFile),
                            &path.display().to_string(),
                        ));
                    }
                    Err(e) => {
                        self.error_banner = Some(fmt1(
                            self.lang.tr(TextKey::ErrSnapshotFailed),
                            &e.to_string(),
                        ));
                    }
                }
            }
        }
        self.scene
            .ensure_size(&self.gpu.device, self.config.width, self.config.height);
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn start_gif_capture(&mut self, mut path: PathBuf) {
        if path.extension().is_none() {
            path.set_extension("gif");
        }
        let width = 800u32;
        let height = 450u32;
        let recorder = match GifRecorder::create(&path, width, height, 15) {
            Ok(rec) => rec,
            Err(e) => {
                self.error_banner = Some(fmt1(
                    self.lang.tr(TextKey::ErrGifStartFailed),
                    &e.to_string(),
                ));
                return;
            }
        };
        let texture = self.gpu.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("gif-capture-tex"),
            size: wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: self.config.format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
        let align = wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
        let padded_row = (width * 4).div_ceil(align) * align;
        let readback = self.gpu.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("gif-capture-readback"),
            size: u64::from(padded_row) * u64::from(height),
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        self.status_banner = Some(fmt1(
            self.lang.tr(TextKey::StatusRecordingGif),
            &path.display().to_string(),
        ));
        self.gif_capture = Some(GifCaptureSession {
            recorder,
            texture,
            view,
            readback,
            width,
            height,
            padded_row,
            last_capture: None,
        });
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn stop_gif_capture(&mut self) {
        if let Some(cap) = self.gif_capture.take() {
            match cap.recorder.finish() {
                Ok((path, frames)) => {
                    self.status_banner = Some(fmt2(
                        self.lang.tr(TextKey::StatusSavedGif),
                        &frames.to_string(),
                        &path.display().to_string(),
                    ));
                }
                Err(e) => {
                    self.error_banner = Some(fmt1(
                        self.lang.tr(TextKey::ErrGifSaveFailed),
                        &e.to_string(),
                    ));
                }
            }
        }
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn capture_gif_frame_if_due(&mut self) {
        let Some(cap) = &self.gif_capture else {
            return;
        };
        if cap
            .last_capture
            .is_some_and(|t| t.elapsed() < Duration::from_millis(66))
        {
            return;
        }
        let Some(mut cap) = self.gif_capture.take() else {
            return;
        };

        self.scene
            .ensure_size(&self.gpu.device, cap.width, cap.height);
        let mut encoder = self
            .gpu
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("gif-capture"),
            });
        self.scene.render_view(
            &self.gpu.queue,
            &mut encoder,
            RenderTarget {
                view: &cap.view,
                viewport: None,
            },
            self.backend.render_view(self.nested_view_fine),
            &self.camera,
            &self.scene_opts,
        );
        encoder.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                texture: &cap.texture,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyBufferInfo {
                buffer: &cap.readback,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(cap.padded_row),
                    rows_per_image: Some(cap.height),
                },
            },
            wgpu::Extent3d {
                width: cap.width,
                height: cap.height,
                depth_or_array_layers: 1,
            },
        );
        self.gpu.queue.submit(Some(encoder.finish()));

        let readback_res = self
            .gpu
            .read_buffer_blocking::<u8>(&cap.readback, (cap.padded_row * cap.height) as usize);
        self.scene
            .ensure_size(&self.gpu.device, self.config.width, self.config.height);

        let capture_res = match readback_res {
            Ok(padded) => {
                let mut rgba = unpack_surface_rgba(
                    &padded,
                    cap.width,
                    cap.height,
                    cap.padded_row,
                    self.config.format,
                );
                cap.recorder.push_rgba_frame(&mut rgba)
            }
            Err(e) => Err(galecfd_render::RenderError::Gpu(e)),
        };

        match capture_res {
            Ok(()) => {
                cap.last_capture = Some(Instant::now());
                self.gif_capture = Some(cap);
            }
            Err(e) => {
                let _ = cap.recorder.finish();
                self.error_banner = Some(fmt1(
                    self.lang.tr(TextKey::ErrGifFrameFailed),
                    &e.to_string(),
                ));
            }
        }
    }

    pub(crate) fn resize_pub(&mut self, width: u32, height: u32) {
        if width == 0 || height == 0 {
            return;
        }
        self.config.width = width;
        self.config.height = height;
        self.surface.configure(&self.gpu.device, &self.config);
        self.scene.ensure_size(&self.gpu.device, width, height);
    }

    fn refresh_declarative_overlays(&mut self) {
        #[allow(unused_mut)]
        let mut overlays = Vec::new();
        #[cfg(feature = "internal")]
        if self.module_mgr.internal_enabled {
            overlays.extend(crate::panels::internal_panel::collect_internal_overlays(
                &self.fan_ports,
                &self.porous_zones,
                &self.duct_bc,
            ));
        }
        #[cfg(feature = "transport")]
        if self.module_mgr.transport_enabled {
            overlays.extend(crate::panels::transport_panel::collect_transport_overlays(
                self.passive_scalar,
                self.point_probe_enabled.then(|| self.point_probe.clone()),
                self.line_rake_enabled.then(|| self.line_rake.clone()),
                &self.flux_planes,
            ));
        }
        #[cfg(feature = "thermal")]
        if self.module_mgr.thermal_enabled {
            overlays.extend(crate::panels::thermal_panel::collect_thermal_overlays(
                &self.thermal_ui,
            ));
        }
        let dims = self.backend.render_view(self.nested_view_fine).dims;
        self.scene.set_overlays(&self.gpu.device, &overlays, dims);
    }

    fn apply_module_manager_action(&mut self, action: ModuleManagerAction) {
        match action {
            ModuleManagerAction::ApplyProfile(prof) => {
                self.module_mgr.apply_profile(prof);
                match prof {
                    TaskProfile::ExternalAero => {
                        self.app_mode = AppMode::Tunnel3D;
                        if self.sim_mode != SimulationMode::ExternalTunnel {
                            self.sim_mode = SimulationMode::ExternalTunnel;
                            self.rebuild_3d_geometry(true);
                        }
                    }
                    TaskProfile::InternalCooling => {
                        self.app_mode = AppMode::Tunnel3D;
                        if cfg!(feature = "internal")
                            && self.sim_mode != SimulationMode::InternalFlow
                        {
                            self.sim_mode = SimulationMode::InternalFlow;
                            self.rebuild_3d_geometry(true);
                        }
                    }
                    TaskProfile::Lab2d => {
                        self.app_mode = AppMode::Karman2D;
                        if self.passive_scalar.enabled {
                            self.passive_scalar.enabled = false;
                            let _ = self.backend.set_passive_scalar_config(self.passive_scalar);
                        }
                    }
                    TaskProfile::Custom => {}
                }
                self.refresh_declarative_overlays();
            }
            ModuleManagerAction::ToggleModule { id, enable } => {
                self.module_mgr.profile = TaskProfile::Custom;
                match id {
                    "internal" => {
                        self.module_mgr.internal_enabled = enable && cfg!(feature = "internal");
                        if !self.module_mgr.internal_enabled
                            && self.sim_mode == SimulationMode::InternalFlow
                        {
                            self.sim_mode = SimulationMode::ExternalTunnel;
                            self.rebuild_3d_geometry(true);
                        }
                    }
                    "transport" => {
                        self.module_mgr.transport_enabled = enable && cfg!(feature = "transport");
                        if !self.module_mgr.transport_enabled && self.passive_scalar.enabled {
                            self.passive_scalar.enabled = false;
                            let _ = self.backend.set_passive_scalar_config(self.passive_scalar);
                        }
                    }
                    "thermal" => {
                        self.module_mgr.thermal_enabled = enable && cfg!(feature = "thermal");
                    }
                    "analytics" => {
                        self.module_mgr.analytics_enabled = enable && cfg!(feature = "analytics");
                    }
                    "multiphase" => {
                        self.module_mgr.multiphase_enabled = enable && cfg!(feature = "multiphase");
                    }
                    "rotors" => {
                        self.module_mgr.rotors_enabled = enable && cfg!(feature = "rotors");
                    }
                    "rarefied" => {
                        self.module_mgr.rarefied_enabled = enable && cfg!(feature = "rarefied");
                    }
                    "fsi" => {
                        self.module_mgr.fsi_enabled = enable && cfg!(feature = "fsi");
                    }
                    "opt" => {
                        self.module_mgr.opt_enabled = enable && cfg!(feature = "opt");
                    }
                    _ => {}
                }
                self.refresh_declarative_overlays();
            }
            ModuleManagerAction::LowerGridAndEnable { id, new_grid } => {
                self.grid_preset = new_grid;
                self.rebuild_3d_geometry(true);
                self.apply_module_manager_action(ModuleManagerAction::ToggleModule {
                    id,
                    enable: true,
                });
            }
        }
    }

    #[cfg(target_arch = "wasm32")]
    fn format_csv(&self) -> String {
        #[cfg(feature = "internal")]
        if self.sim_mode == SimulationMode::InternalFlow {
            return galecfd_internal::format_internal_telemetry_csv(&self.all_internal_telemetry);
        }
        use std::fmt::Write as _;
        let mut out = String::from(
            "step,time_s,cd,cl,cs_side,l_over_d,drag_n,lift_n,side_n,mass_drift_pct\n",
        );
        for s in &self.all_telemetry {
            let _ = writeln!(
                out,
                "{},{:.6},{:.6},{:.6},{:.6},{:.6},{:.6},{:.6},{:.6},{:.6}",
                s.step,
                s.time_s,
                s.cd,
                s.cl,
                s.cs_side,
                s.l_over_d,
                s.drag_n,
                s.lift_n,
                s.side_n,
                s.mass_drift_pct
            );
        }
        out
    }

    pub(crate) fn render(&mut self) {
        #[cfg(target_arch = "wasm32")]
        {
            for ev in crate::wasm::take_pending_events() {
                match ev {
                    crate::wasm::WebCommand::LoadMesh { name, bytes } => {
                        self.load_mesh_from_bytes(&name, &bytes);
                    }
                    crate::wasm::WebCommand::SelectPreset(p) => {
                        self.select_preset(p);
                    }
                    crate::wasm::WebCommand::SetLang(l) => {
                        self.set_lang(l, false);
                    }
                    crate::wasm::WebCommand::SetProfile(p) => {
                        self.apply_module_manager_action(ModuleManagerAction::ApplyProfile(p));
                    }
                    crate::wasm::WebCommand::SetModulesCsv(csv) => {
                        self.module_mgr.apply_modules_csv(&csv);
                        self.refresh_declarative_overlays();
                    }
                }
            }
        }
        self.frame_counter += 1;
        let now = Instant::now();
        let dt = now.duration_since(self.last_frame).as_secs_f64().max(1e-5);
        self.last_frame = now;
        self.fps_ema = self.fps_ema * 0.9 + (1.0 / dt) * 0.1;

        if let Some(res) = self.probe_eval.poll_eval(&self.gpu) {
            self.probe_results = res;
        }
        if let Some(sample) = self.backend.poll_force_sample() {
            if sample.bad_cells > 0 {
                self.error_banner = Some(fmt1(
                    self.lang.tr(TextKey::ErrInstability),
                    &sample.bad_cells.to_string(),
                ));
                self.paused = true;
            } else {
                if self.telemetry_history.len() >= 300 {
                    self.telemetry_history.pop_front();
                }
                self.telemetry_history.push_back(sample);
                self.all_telemetry.push(sample);
                if self.sim_mode == SimulationMode::InternalFlow {
                    if let Some(t) = self.backend.last_internal_telemetry() {
                        if self.internal_history.len() >= 300 {
                            self.internal_history.pop_front();
                        }
                        self.internal_history.push_back(t);
                        self.all_internal_telemetry.push(t);
                    }
                }
            }
        }

        let prev_u_phys = self.u_phys;
        let prev_area_mode = self.area_mode;
        let prev_fan_pwm = self.fan_pwm_pct;
        let prev_re_2d = self.reynolds_2d;
        let prev_u_lb_2d = self.u_lb_2d;
        let has_nested_backend = matches!(self.backend, TunnelBackend::Nested { .. });
        let cur_fan = self.current_fan_spec();
        let telem_cfg = self.backend.telemetry_config();
        let tau_0_3d = telem_cfg.tau_0();
        let active_fan_ports = telem_cfg.internal_flow.ports.len();
        let step_count_3d = self.backend.step_count();
        let effective_re_3d = telem_cfg.effective_reynolds();
        let mass_drift_pct_3d = self.telemetry_history.back().map(|s| s.mass_drift_pct);
        let step_count_2d = self.solver2d.step_count();
        let vram_mib = self.backend.vram_bytes() as f64 / (1024.0 * 1024.0);
        #[cfg(not(target_arch = "wasm32"))]
        let gif_frames = self.gif_capture.as_ref().map(|c| c.recorder.frame_count());
        #[cfg(target_arch = "wasm32")]
        let gif_frames = None;
        let vector2d_summary = self
            .loaded_vector2d
            .as_ref()
            .map(|v| (v.name.as_str(), v.contours.len()));
        let raw_mesh_name = self.raw_mesh.name.clone();
        let blockage_ratio = self.voxel.blockage_ratio;
        let blockage_warning = self.voxel.blockage_warning;

        let module_infos = self.module_mgr.inspect_modules(
            &self.gpu,
            self.grid_preset,
            self.backend.vram_bytes(),
            self.backend.passive_scalar_enabled(self.nested_view_fine),
        );
        let raw_input = self.egui_winit.take_egui_input(&self.window);
        let mut viewport_rect = egui::Rect::NOTHING;
        let mut act = SidebarActions::default();

        let egui_ctx = self.egui_ctx.clone();
        let full_output = egui_ctx.run(raw_input, |ctx| {
            let mut model = SidebarModel {
                lang: self.lang,
                module_mgr: &self.module_mgr,
                module_infos: &module_infos,
                #[cfg(feature = "thermal")]
                thermal_ui: &mut self.thermal_ui,
                #[cfg(feature = "multiphase")]
                multiphase_ui: &mut self.multiphase_ui,
                #[cfg(feature = "rotors")]
                rotors_ui: &mut self.rotors_ui,
                #[cfg(feature = "rarefied")]
                rarefied_ui: &mut self.rarefied_ui,
                #[cfg(feature = "fsi")]
                fsi_ui: &mut self.fsi_ui,
                #[cfg(feature = "opt")]
                opt_ui: &mut self.opt_ui,
                app_mode: &mut self.app_mode,
                error_banner: &mut self.error_banner,
                status_banner: &self.status_banner,
                paused: &mut self.paused,
                steps_per_frame_3d: &mut self.steps_per_frame_3d,
                steps_per_frame_2d: &mut self.steps_per_frame_2d,
                preset: &mut self.preset,
                mesh_name: &raw_mesh_name,
                blockage_ratio,
                blockage_warning,
                vector2d_summary,
                extrude_depth_m: &mut self.extrude_depth_m,
                aoa_2d_deg: &mut self.aoa_2d_deg,
                sim_mode: &mut self.sim_mode,
                fan_category: &mut self.fan_category,
                selected_fan_id: &mut self.selected_fan_id,
                current_fan: &cur_fan,
                custom_is_blower: &mut self.custom_is_blower,
                custom_dim_a_mm: &mut self.custom_dim_a_mm,
                custom_dim_b_mm: &mut self.custom_dim_b_mm,
                custom_q_cfm: &mut self.custom_q_cfm,
                custom_p_pa: &mut self.custom_p_pa,
                fan_pwm_pct: &mut self.fan_pwm_pct,
                fan_axis: &mut self.fan_axis,
                fan_center_norm: &mut self.fan_center_norm,
                fan_center_overridden: &mut self.fan_center_overridden,
                aoa_deg: &mut self.aoa_deg,
                u_phys: &mut self.u_phys,
                grid_preset: &mut self.grid_preset,
                nested_enabled: &mut self.nested_enabled,
                has_nested_backend,
                nested_view_fine: &mut self.nested_view_fine,
                ground_mode: &mut self.ground_mode,
                turbulence_mode: &mut self.turbulence_mode,
                area_mode: &mut self.area_mode,
                scene_opts: &mut self.scene_opts,
                camera: &mut self.camera,
                cutaway_y_enabled: &mut self.cutaway_y_enabled,
                cutaway_y_frac: &mut self.cutaway_y_frac,
                internal_history: &self.internal_history,
                telemetry_history: &self.telemetry_history,
                active_fan_ports,
                gif_frames,
                step_count_3d,
                effective_re_3d,
                step_count_2d,
                fps_ema: self.fps_ema,
                mlups_ema: self.mlups_ema,
                vram_mib,
                reynolds_2d: &mut self.reynolds_2d,
                u_lb_2d: &mut self.u_lb_2d,
                vis2d_mode: &mut self.vis2d_mode,
                brush_radius: &mut self.brush_radius,
                scene_tree: &mut self.scene_tree,
                selected_object_id: &mut self.selected_object_id,
                fluid_preset: &mut self.fluid_preset,
                altitude_km: &mut self.altitude_km,
                solar_activity: &mut self.solar_activity,
                fluid_temp_c: &mut self.fluid_temp_c,
                fluid: &mut self.fluid,
                l_phys: &mut self.l_phys,
                l_phys_overridden: &mut self.l_phys_overridden,
                imported_extent_x_m: self.imported_extent_x_m,
                tau_0_3d,
                mass_drift_pct_3d,
                fan_ports: &mut self.fan_ports,
                use_custom_fan_array: &mut self.use_custom_fan_array,
                selected_fan_idx: &mut self.selected_fan_idx,
                duct_bc: &mut self.duct_bc,
                duct_mass_flow_val: &mut self.duct_mass_flow_val,
                duct_inlet_p_val: &mut self.duct_inlet_p_val,
                duct_outlet_p_val: &mut self.duct_outlet_p_val,
                porous_zones: &mut self.porous_zones,
                selected_porous_idx: &mut self.selected_porous_idx,
                passive_scalar: &mut self.passive_scalar,
                point_probe_enabled: &mut self.point_probe_enabled,
                point_probe: &mut self.point_probe,
                line_rake_enabled: &mut self.line_rake_enabled,
                line_rake: &mut self.line_rake,
                flux_planes: &mut self.flux_planes,
                probe_results: &self.probe_results,
            };
            (viewport_rect, act) = draw_controls_and_viewport(ctx, &mut model);
        });

        if let Some(ma) = act.module_action {
            self.apply_module_manager_action(ma);
        }
        if act.fan_ports_changed
            || act.porous_changed
            || act.duct_bc_changed
            || act.scalar_changed
            || act.thermal_changed
        {
            self.refresh_declarative_overlays();
        }
        if act.fluid_changed {
            self.backend.set_fluid(self.fluid.clone());
        }
        if act.l_phys_changed {
            self.backend.set_l_phys(self.l_phys);
        }
        let zones_or_duct_active = self.porous_zones.iter().any(|z| z.enabled)
            || self.duct_bc.inlet != DuctInletMode::DefaultVelocity
            || self.duct_bc.outlet != DuctOutletMode::DefaultAmbient;
        if (act.duct_bc_changed || act.porous_changed)
            && zones_or_duct_active
            && !self.backend.supports_zones_and_duct_bc()
        {
            act.rebuild_3d = Some(true);
        } else {
            if act.duct_bc_changed {
                self.backend
                    .set_duct_bc(self.duct_bc.clone(), Some(&self.voxel.sdf));
            }
            if act.porous_changed {
                self.backend.set_porous_zones(self.porous_zones.clone());
            }
        }
        if act.scalar_changed {
            match self.backend.set_passive_scalar_config(self.passive_scalar) {
                Ok(()) => {
                    if self.passive_scalar.enabled {
                        if let Some(active) = self.backend.active_lbm(self.nested_view_fine) {
                            self.scene.rebind_scalar(&self.gpu.device, active);
                        }
                    }
                }
                Err(e) => {
                    self.passive_scalar.enabled = false;
                    self.error_banner = Some(e.to_string());
                }
            }
        }
        if act.scalar_reset_clicked {
            self.backend.reset_passive_scalar();
        }
        if act.fan_ports_changed {
            act.rebuild_3d = Some(true);
        }
        if let Some(rm_id) = act.remove_object_id {
            self.scene_tree.remove(rm_id);
            if self.selected_object_id == Some(rm_id) {
                self.selected_object_id = self.scene_tree.objects.first().map(|o| o.id);
            }
            act.rebuild_3d = Some(true);
        }

        if (self.u_phys - prev_u_phys).abs() > f32::EPSILON {
            self.backend.set_u_phys(self.u_phys);
        }
        if self.area_mode != prev_area_mode {
            self.backend.set_area_mode(self.area_mode);
        }
        if (self.fan_pwm_pct - prev_fan_pwm).abs() > f32::EPSILON {
            self.backend.set_internal_fan_pwm(self.fan_pwm_pct);
        }
        if (self.reynolds_2d - prev_re_2d).abs() > f32::EPSILON {
            self.solver2d.set_reynolds(self.reynolds_2d);
        }
        if (self.u_lb_2d - prev_u_lb_2d).abs() > f32::EPSILON {
            self.solver2d.set_u_lb(self.u_lb_2d);
        }
        if let Some((u, v, make_solid)) = act.paint_2d {
            let cfg = self.solver2d.config();
            self.solver2d.paint_solid_disk(
                u * cfg.nx as f32,
                v * cfg.ny as f32,
                self.brush_radius,
                make_solid,
            );
        }
        if let Some(next_lang) = act.new_lang {
            self.set_lang(next_lang, true);
        }

        let reset_2d = act.reset_2d;
        let reset_2d_cylinder = act.reset_2d_cylinder;
        let reapply_2d_vector = act.reapply_2d_vector;
        let reextrude_3d_vector = act.reextrude_3d_vector;
        let mut rebuild_3d = act.rebuild_3d;
        let rebind_nested_view = act.rebind_nested_view;
        let selected_preset = act.selected_preset;
        let selected_grid = act.selected_grid;
        let open_file_clicked = act.open_file_clicked;
        let add_body_clicked = act.add_body_clicked;
        let save_project_clicked = act.save_project_clicked;
        let load_project_clicked = act.load_project_clicked;
        let export_csv_clicked = act.export_csv_clicked;
        let export_rake_csv_clicked = act.export_rake_csv_clicked;
        let save_png_clicked = act.save_png_clicked;
        #[cfg_attr(target_arch = "wasm32", allow(unused_variables))]
        let toggle_gif_clicked = act.toggle_gif_clicked;
        let save_log_clicked = act.save_log_clicked;

        let diag_report = if save_log_clicked {
            let gpu_summary = format!(
                "{} ({:?}), f16={}",
                self.gpu.adapter_info.name, self.gpu.adapter_info.backend, self.gpu.has_shader_f16
            );
            let sim_summary = format!(
                "{} | {} | {:?}",
                self.raw_mesh.name,
                self.grid_preset.label(),
                self.sim_mode
            );
            Some(crate::diagnostics::build_diagnostics_report(
                &gpu_summary,
                &sim_summary,
            ))
        } else {
            None
        };

        #[cfg(not(target_arch = "wasm32"))]
        {
            if open_file_clicked || add_body_clicked {
                self.append_next_mesh = add_body_clicked;
                if let Some(path) = rfd::FileDialog::new()
                    .add_filter(
                        self.lang.tr(TextKey::FilterCadModels),
                        &[
                            "stl", "obj", "3mf", "dxf", "svg", "STL", "OBJ", "3MF", "DXF", "SVG",
                        ],
                    )
                    .pick_file()
                {
                    self.load_mesh_from_path(&path);
                } else {
                    self.append_next_mesh = false;
                }
            }
            if save_project_clicked {
                let c = self.backend.telemetry_config();
                let proj = ProjectFile::from_snapshot(
                    &ProjectRuntimeSnapshot {
                        simulation_mode: c.simulation_mode,
                        nx: c.nx,
                        ny: c.ny,
                        nz: c.nz,
                        u_phys: c.u_phys,
                        u_lb: c.u_lb,
                        l_phys: c.l_phys,
                        re_override: c.re_override,
                        turbulence: c.turbulence,
                        ground_mode: c.ground_mode,
                        precision: c.precision,
                        fluid: &c.fluid,
                        ports: &c.internal_flow.ports,
                        duct_bc: &c.duct_bc,
                        porous_zones: &c.porous_zones,
                        passive_scalar: c.passive_scalar,
                    },
                    self.grid_preset,
                    self.aoa_deg,
                    &self.scene_tree,
                    self.point_probe_enabled.then(|| self.point_probe.clone()),
                    self.line_rake_enabled.then(|| self.line_rake.clone()),
                    self.flux_planes.clone(),
                    self.scene_opts.clip_box,
                    &self.camera,
                    self.unknown_modules.clone(),
                );
                if let Some(path) = rfd::FileDialog::new()
                    .set_file_name("project.galecfd")
                    .add_filter(self.lang.tr(TextKey::FilterProjectFiles), &["galecfd"])
                    .save_file()
                {
                    match proj.save_file(&path) {
                        Ok(()) => {
                            self.status_banner = Some(fmt1(
                                self.lang.tr(TextKey::StatusSavedProject),
                                &path.display().to_string(),
                            ));
                        }
                        Err(e) => {
                            self.error_banner =
                                Some(fmt1(self.lang.tr(TextKey::ErrProjectSave), &e));
                        }
                    }
                }
            }
            if load_project_clicked {
                if let Some(path) = rfd::FileDialog::new()
                    .add_filter(self.lang.tr(TextKey::FilterProjectFiles), &["galecfd"])
                    .pick_file()
                {
                    self.load_mesh_from_path(&path);
                }
            }
            if export_rake_csv_clicked {
                if let Some(rake) = &self.probe_results.rake {
                    if let Some(path) = rfd::FileDialog::new()
                        .set_file_name("galecfd_line_rake.csv")
                        .add_filter("CSV", &["csv"])
                        .save_file()
                    {
                        match std::fs::write(&path, rake.to_csv()) {
                            Ok(()) => {
                                self.status_banner = Some(fmt1(
                                    self.lang.tr(TextKey::StatusExportedFile),
                                    &path.display().to_string(),
                                ));
                            }
                            Err(e) => {
                                self.error_banner = Some(fmt1(
                                    self.lang.tr(TextKey::ErrCsvExportFailed),
                                    &e.to_string(),
                                ));
                            }
                        }
                    }
                }
            }
            if export_csv_clicked {
                if let Some(path) = rfd::FileDialog::new()
                    .set_file_name("galecfd_telemetry.csv")
                    .add_filter("CSV", &["csv"])
                    .save_file()
                {
                    let res = {
                        #[cfg(feature = "internal")]
                        {
                            if self.sim_mode == SimulationMode::InternalFlow {
                                galecfd_internal::write_internal_telemetry_csv(
                                    &path,
                                    &self.all_internal_telemetry,
                                )
                                .map_err(anyhow::Error::from)
                            } else {
                                write_telemetry_csv(&path, &self.all_telemetry)
                            }
                        }
                        #[cfg(not(feature = "internal"))]
                        {
                            write_telemetry_csv(&path, &self.all_telemetry)
                        }
                    };
                    match res {
                        Ok(()) => {
                            self.status_banner = Some(fmt1(
                                self.lang.tr(TextKey::StatusExportedFile),
                                &path.display().to_string(),
                            ));
                        }
                        Err(e) => {
                            self.error_banner = Some(fmt1(
                                self.lang.tr(TextKey::ErrCsvExportFailed),
                                &e.to_string(),
                            ));
                        }
                    }
                }
            }
            if save_png_clicked {
                if let Some(path) = rfd::FileDialog::new()
                    .set_file_name("galecfd_snapshot.png")
                    .add_filter("PNG", &["png"])
                    .save_file()
                {
                    self.save_clean_snapshot(&path);
                }
            }
            if let Some(report) = diag_report.as_deref() {
                if let Some(path) = rfd::FileDialog::new()
                    .set_file_name("galecfd-diagnostics.txt")
                    .add_filter(self.lang.tr(TextKey::FilterLogText), &["txt", "log", "md"])
                    .save_file()
                {
                    match std::fs::write(&path, report) {
                        Ok(()) => {
                            self.status_banner = Some(fmt1(
                                self.lang.tr(TextKey::StatusSavedLog),
                                &path.display().to_string(),
                            ));
                        }
                        Err(e) => {
                            self.error_banner = Some(fmt1(
                                self.lang.tr(TextKey::ErrLogExportFailed),
                                &e.to_string(),
                            ));
                        }
                    }
                } else if let Some(auto_path) = crate::diagnostics::log_file_path() {
                    self.status_banner = Some(fmt1(
                        self.lang.tr(TextKey::StatusLiveLog),
                        &auto_path.display().to_string(),
                    ));
                }
            }
            if toggle_gif_clicked {
                if self.gif_capture.is_some() {
                    self.stop_gif_capture();
                } else if let Some(path) = rfd::FileDialog::new()
                    .set_file_name("galecfd_flow.gif")
                    .add_filter(self.lang.tr(TextKey::FilterAnimatedGif), &["gif"])
                    .save_file()
                {
                    self.start_gif_capture(path);
                }
            }
            if self.gif_capture.is_some() {
                if self.app_mode == AppMode::Tunnel3D {
                    self.capture_gif_frame_if_due();
                } else {
                    self.stop_gif_capture();
                }
            }
        }
        #[cfg(target_arch = "wasm32")]
        {
            if open_file_clicked || load_project_clicked {
                self.append_next_mesh = false;
                crate::wasm::trigger_file_input();
            }
            if add_body_clicked {
                self.append_next_mesh = true;
                crate::wasm::trigger_file_input();
            }
            if save_project_clicked {
                let c = self.backend.telemetry_config();
                let proj = ProjectFile::from_snapshot(
                    &ProjectRuntimeSnapshot {
                        simulation_mode: c.simulation_mode,
                        nx: c.nx,
                        ny: c.ny,
                        nz: c.nz,
                        u_phys: c.u_phys,
                        u_lb: c.u_lb,
                        l_phys: c.l_phys,
                        re_override: c.re_override,
                        turbulence: c.turbulence,
                        ground_mode: c.ground_mode,
                        precision: c.precision,
                        fluid: &c.fluid,
                        ports: &c.internal_flow.ports,
                        duct_bc: &c.duct_bc,
                        porous_zones: &c.porous_zones,
                        passive_scalar: c.passive_scalar,
                    },
                    self.grid_preset,
                    self.aoa_deg,
                    &self.scene_tree,
                    self.point_probe_enabled.then(|| self.point_probe.clone()),
                    self.line_rake_enabled.then(|| self.line_rake.clone()),
                    self.flux_planes.clone(),
                    self.scene_opts.clip_box,
                    &self.camera,
                    self.unknown_modules.clone(),
                );
                crate::wasm::download_project_json("project.galecfd", &proj.to_json());
            }
            if export_rake_csv_clicked {
                if let Some(rake) = &self.probe_results.rake {
                    crate::wasm::download_rake_csv(&rake.to_csv());
                }
            }
            if export_csv_clicked {
                crate::wasm::download_csv(&self.format_csv());
            }
            if save_png_clicked {
                self.status_banner =
                    Some(self.lang.tr(TextKey::StatusWasmSnapshotHint).to_string());
            }
            if let Some(report) = diag_report.as_deref() {
                crate::wasm::download_text_file(
                    "galecfd-diagnostics.txt",
                    "text/plain;charset=utf-8;",
                    report,
                );
            }
        }

        if let Some(p) = selected_preset {
            self.select_preset(p);
        }
        if let Some(g) = selected_grid {
            self.grid_preset = g;
            rebuild_3d = Some(true);
        }
        if let Some(realloc) = rebuild_3d {
            self.rebuild_3d_geometry(realloc);
            self.mlups_ema = 0.0;
        } else if rebind_nested_view {
            if let Some(active) = self.backend.active_lbm(self.nested_view_fine) {
                self.scene.bind_scene(
                    &self.gpu.device,
                    &self.gpu.queue,
                    active,
                    self.backend.active_mesh(&self.voxel, self.nested_view_fine),
                );
            }
        }
        if reextrude_3d_vector {
            self.apply_vector2d_to_3d();
            self.mlups_ema = 0.0;
        }
        if reapply_2d_vector {
            self.apply_vector2d_to_2d();
        }
        if reset_2d_cylinder {
            self.loaded_vector2d = None;
            self.solver2d.reset_to_cylinder();
        }
        if reset_2d {
            self.solver2d.reset();
        }

        self.egui_winit
            .handle_platform_output(&self.window, full_output.platform_output);

        let frame = match self.surface.get_current_texture() {
            Ok(f) => f,
            Err(wgpu::SurfaceError::Lost | wgpu::SurfaceError::Outdated) => {
                self.surface.configure(&self.gpu.device, &self.config);
                self.window.request_redraw();
                return;
            }
            Err(e) => {
                log::warn!("Surface acquire error: {e}");
                self.window.request_redraw();
                return;
            }
        };

        let view = frame
            .texture
            .create_view(&wgpu::TextureViewDescriptor::default());
        let mut encoder = self
            .gpu
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("frame-encoder"),
            });

        let sample_this_frame = self.frame_counter.is_multiple_of(4);
        if !self.paused {
            let cells_per_step = match self.app_mode {
                AppMode::Tunnel3D => {
                    let updated = self.backend.step_in_encoder(
                        &mut encoder,
                        self.steps_per_frame_3d,
                        sample_this_frame,
                    );
                    self.scene.advect_particles_view(
                        &self.gpu.queue,
                        &mut encoder,
                        self.backend.render_view(self.nested_view_fine),
                        &self.scene_opts,
                        1,
                    );
                    updated
                }
                AppMode::Karman2D => {
                    self.solver2d
                        .step_in_encoder(&mut encoder, self.steps_per_frame_2d);
                    let cfg = self.solver2d.config();
                    (cfg.nx as f64) * (cfg.ny as f64) * (self.steps_per_frame_2d as f64)
                }
            };
            let mlups_inst = cells_per_step / (dt * 1e6);
            self.mlups_ema = if self.mlups_ema == 0.0 {
                mlups_inst
            } else {
                self.mlups_ema * 0.9 + mlups_inst * 0.1
            };
        }

        let ppp = self.window.scale_factor() as f32;
        let vp = [
            (viewport_rect.left() * ppp).max(0.0),
            (viewport_rect.top() * ppp).max(0.0),
            (viewport_rect.width() * ppp).max(1.0),
            (viewport_rect.height() * ppp).max(1.0),
        ];

        match self.app_mode {
            AppMode::Tunnel3D => {
                self.scene.render_view(
                    &self.gpu.queue,
                    &mut encoder,
                    RenderTarget {
                        view: &view,
                        viewport: Some(vp),
                    },
                    self.backend.render_view(self.nested_view_fine),
                    &self.camera,
                    &self.scene_opts,
                );
            }
            AppMode::Karman2D => {
                self.vis2d.render(
                    &self.gpu.queue,
                    &mut encoder,
                    &view,
                    &self.solver2d,
                    self.vis2d_mode,
                    Some(vp),
                );
            }
        }

        let screen_descriptor = egui_wgpu::ScreenDescriptor {
            size_in_pixels: [self.config.width, self.config.height],
            pixels_per_point: ppp,
        };
        let tris = self
            .egui_ctx
            .tessellate(full_output.shapes, full_output.pixels_per_point);
        for (id, delta) in &full_output.textures_delta.set {
            self.egui_renderer
                .update_texture(&self.gpu.device, &self.gpu.queue, *id, delta);
        }
        let mut cmd_buffers = self.egui_renderer.update_buffers(
            &self.gpu.device,
            &self.gpu.queue,
            &mut encoder,
            &tris,
            &screen_descriptor,
        );
        {
            let mut rpass = encoder
                .begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("egui-render"),
                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                        view: &view,
                        depth_slice: None,
                        resolve_target: None,
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Load,
                            store: wgpu::StoreOp::Store,
                        },
                    })],
                    depth_stencil_attachment: None,
                    timestamp_writes: None,
                    occlusion_query_set: None,
                })
                .forget_lifetime();
            self.egui_renderer
                .render(&mut rpass, &tris, &screen_descriptor);
        }
        for id in &full_output.textures_delta.free {
            self.egui_renderer.free_texture(id);
        }

        cmd_buffers.push(encoder.finish());
        self.gpu.queue.submit(cmd_buffers);
        if !self.paused && self.app_mode == AppMode::Tunnel3D && sample_this_frame {
            self.backend.schedule_force_readback();
        }
        #[cfg(not(target_arch = "wasm32"))]
        if !self.paused && self.app_mode == AppMode::Tunnel3D {
            if let Some(msg) = self.backend.maybe_adapt_octree_wake() {
                self.status_banner = Some(msg);
            }
        }
        if !self.paused
            && self.app_mode == AppMode::Tunnel3D
            && self.frame_counter.is_multiple_of(8)
            && (self.point_probe_enabled || self.line_rake_enabled || !self.flux_planes.is_empty())
        {
            if let Some(telem) = self.backend.telemetry_lbm() {
                let req = ProbeEvalRequest {
                    point: self.point_probe_enabled.then(|| self.point_probe.clone()),
                    rake: self.line_rake_enabled.then(|| self.line_rake.clone()),
                    flux_planes: self.flux_planes.clone(),
                };
                self.probe_eval.schedule_eval(telem, &req);
            }
        }
        frame.present();
        self.window.request_redraw();
    }
    pub(crate) fn handle_window_event(&mut self, event: &WindowEvent) -> bool {
        let resp = self.egui_winit.on_window_event(&self.window, event);
        if resp.repaint {
            self.window.request_redraw();
        }
        match event {
            WindowEvent::Resized(size) => {
                self.resize_pub(size.width, size.height);
                false
            }
            #[cfg(not(target_arch = "wasm32"))]
            WindowEvent::DroppedFile(path) => {
                self.load_mesh_from_path(path);
                false
            }
            WindowEvent::RedrawRequested => {
                self.render();
                false
            }
            WindowEvent::CloseRequested => true,
            _ => false,
        }
    }
}

#[cfg(not(target_arch = "wasm32"))]
impl RenderState {
    fn apply_cli_fan_overrides(&mut self, args: &CliArgs, preset_opt: Option<GeometryPreset>) {
        if let Some(ax) = args.fan_axis {
            self.fan_axis = FlowAxis::from(ax);
        }
        let has_fan_override = args.fan.is_some()
            || args.fan_cfm.is_some()
            || args.fan_pa.is_some()
            || args.fan_diameter_mm.is_some();
        if !has_fan_override {
            return;
        }
        if let Some(raw_fan) = args.fan.as_deref() {
            let clean = raw_fan.trim();
            if clean.eq_ignore_ascii_case("custom") {
                self.fan_category = FanCategory::Custom;
                self.selected_fan_id = "custom".to_string();
                match preset_opt {
                    Some(GeometryPreset::PrinterDuct5015) => {
                        self.custom_is_blower = true;
                        self.custom_dim_a_mm = 20.0;
                        self.custom_dim_b_mm = 15.0;
                    }
                    Some(GeometryPreset::ServerChassis2U) => {
                        self.custom_is_blower = false;
                        self.custom_dim_a_mm = 80.0;
                    }
                    _ => {
                        self.custom_is_blower = false;
                        self.custom_dim_a_mm = 80.0;
                    }
                }
            } else if let Some(spec) = find_fan_preset(clean) {
                self.fan_category = spec.category;
                self.selected_fan_id = spec.id;
                self.custom_q_cfm = spec.q_max_cfm;
                self.custom_p_pa = spec.p_max_pa;
                match spec.shape {
                    FanShape::AxialCircle { diameter_mm, .. } => {
                        self.custom_is_blower = false;
                        self.custom_dim_a_mm = diameter_mm;
                    }
                    FanShape::RadialBlower {
                        width_mm,
                        height_mm,
                    } => {
                        self.custom_is_blower = true;
                        self.custom_dim_a_mm = width_mm;
                        self.custom_dim_b_mm = height_mm;
                    }
                }
            }
        }
        if args.fan_cfm.is_some() || args.fan_pa.is_some() || args.fan_diameter_mm.is_some() {
            let base = self.current_fan_spec();
            self.fan_category = FanCategory::Custom;
            self.selected_fan_id = "custom".to_string();
            self.custom_q_cfm = args.fan_cfm.unwrap_or(base.q_max_cfm);
            self.custom_p_pa = args.fan_pa.unwrap_or(base.p_max_pa);
            if let Some(d_mm) = args.fan_diameter_mm {
                self.custom_is_blower = false;
                self.custom_dim_a_mm = d_mm.clamp(5.0, 1000.0);
            }
        }
        self.use_custom_fan_array = false;
    }

    fn apply_cli_startup_args(&mut self, args: &CliArgs) {
        if let Some(raw_lang) = &args.lang {
            if let Some(l) = Lang::from_locale_str(raw_lang) {
                self.set_lang(l, false);
            }
        }
        if !(args.gui || args.has_custom_geometry() || args.mode_2d || args.demo_2d) {
            return;
        }
        self.extrude_depth_m = args.extrude.clamp(0.005, 10.0);
        self.aoa_2d_deg = args.aoa.clamp(-45.0, 45.0);

        if args.mode_2d || args.demo_2d {
            if let Some(re) = args.re {
                self.reynolds_2d = re.clamp(1.0, 1.0e6);
                self.solver2d.set_reynolds(self.reynolds_2d);
            }
            self.app_mode = AppMode::Karman2D;
            if let Some(vec_path) = args.dxf.as_ref().or(args.svg.as_ref()) {
                self.load_mesh_from_path(vec_path);
            }
            return;
        }

        let is_project = args.project.is_some();
        let preset_opt = (!args.has_custom_geometry()).then_some(GeometryPreset::from(args.preset));
        if let Some(path) = args
            .project
            .as_ref()
            .or(args.threemf.as_ref())
            .or(args.stl.as_ref())
            .or(args.obj.as_ref())
            .or(args.dxf.as_ref())
            .or(args.svg.as_ref())
        {
            self.load_mesh_from_path(path);
        } else {
            self.select_preset(GeometryPreset::from(args.preset));
        }

        if !is_project {
            self.aoa_deg = args.aoa.clamp(-45.0, 45.0);
            self.u_phys = args.speed.clamp(0.5, 300.0);
            self.grid_preset = GridPreset::from(args.grid);
            self.turbulence_mode = TurbulenceModel::from(args.turbulence);
            self.fan_pwm_pct = args.fan_pwm.clamp(20.0, 100.0);
            self.scene_opts.slices.z_enabled = args.z_slice;
            self.nested_enabled = args.nested || args.octree;
        }

        if let Some(m) = args.mode {
            self.sim_mode = SimulationMode::from(m);
            if self.sim_mode == SimulationMode::InternalFlow {
                self.nested_enabled = false;
                self.scene_opts.particles.emitter = EmitterMode::FanPorts;
            }
        }
        if let Some(g) = args.ground {
            self.ground_mode = GroundMode::from(g);
        }
        if let Some(am) = args.area_mode {
            self.area_mode = match am {
                AreaCli::Frontal => AreaMode::Frontal,
                AreaCli::Planform => AreaMode::Planform,
            };
            self.backend.set_area_mode(self.area_mode);
        }
        if (args.nested || args.octree) && self.sim_mode != SimulationMode::InternalFlow {
            self.nested_enabled = true;
        }
        if let Some(lp) = args.l_phys {
            self.l_phys = lp.clamp(1.0e-4, 500.0);
            self.l_phys_overridden = true;
        }
        if let Some(re) = args.re {
            self.re_override = Some(re);
        }
        self.apply_cli_fan_overrides(args, preset_opt);

        if let Some(ys) = args.y_slice {
            self.scene_opts.slices.y_enabled = true;
            self.scene_opts.slices.y_frac = ys;
        }
        if let Some(cy) = args.cut_y {
            self.cutaway_y_enabled = true;
            self.cutaway_y_frac = cy;
            self.scene_opts.cutaway_y_frac = Some(cy);
        }
        if args.cutaway {
            self.scene_opts.cutaway_at_z_slice = true;
        }
        if !is_project || args.fluid.is_some() || args.altitude_km.is_some() {
            if let Some(alt) = args.altitude_km {
                self.altitude_km = alt;
            }
            if !is_project || args.fluid.is_some() {
                self.solar_activity = SolarActivity::from(args.solar_activity);
            }
            if let Some(raw_fluid) = &args.fluid {
                if let Some(fp) = FluidPreset::from_code(raw_fluid) {
                    self.fluid_preset = fp;
                }
            }
            self.fluid = FluidSpec::from_preset(
                self.fluid_preset,
                self.altitude_km,
                self.solar_activity,
                self.fluid_temp_c,
            );
            self.fluid_temp_c = self.fluid.temperature_k - 273.15;
        }
        if let Some(rho) = args.density {
            self.fluid.density_kg_m3 = rho;
        }
        if let Some(mdot) = args.mass_flow {
            self.duct_mass_flow_val = mdot;
            self.duct_bc.inlet = DuctInletMode::MassFlow {
                mass_flow_kg_s: mdot,
            };
        }
        if !args.flux_plane.is_empty() {
            self.flux_planes = args
                .flux_plane
                .iter()
                .map(|&xp| FluxPlaneSpec {
                    name: format!("Plane x={xp:.2}"),
                    center_norm: [xp, 0.5, 0.5],
                    ..Default::default()
                })
                .collect();
        }
        if !is_project || matches!(args.vis_mode, Vis3dScalarCli::Scalar) {
            match args.vis_mode {
                Vis3dScalarCli::Velocity => {
                    self.scene_opts.slices.scalar_mode = SliceScalarMode::Velocity
                }
                Vis3dScalarCli::Cp => {
                    self.scene_opts.slices.scalar_mode = SliceScalarMode::PressureCp
                }
                Vis3dScalarCli::Vorticity => {
                    self.scene_opts.slices.scalar_mode = SliceScalarMode::Vorticity
                }
                Vis3dScalarCli::Scalar => {
                    self.scene_opts.slices.scalar_mode = SliceScalarMode::PassiveScalar;
                    self.passive_scalar.enabled = true;
                }
            }
        }

        let has_fan_override = args.fan.is_some()
            || args.fan_cfm.is_some()
            || args.fan_pa.is_some()
            || args.fan_diameter_mm.is_some()
            || args.fan_axis.is_some();
        let needs_rebuild = !is_project
            || args.mode.is_some()
            || args.ground.is_some()
            || args.area_mode.is_some()
            || args.l_phys.is_some()
            || args.re.is_some()
            || args.fluid.is_some()
            || args.altitude_km.is_some()
            || args.density.is_some()
            || args.mass_flow.is_some()
            || args.nested
            || has_fan_override
            || matches!(args.vis_mode, Vis3dScalarCli::Scalar);
        if needs_rebuild {
            self.rebuild_3d_geometry(true);
        }
    }
}

#[cfg(not(target_arch = "wasm32"))]
struct App {
    startup_args: CliArgs,
    state: Option<RenderState>,
}

#[cfg(not(target_arch = "wasm32"))]
impl ApplicationHandler for App {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        if self.state.is_some() {
            return;
        }
        let initial_lang = self
            .startup_args
            .lang
            .as_deref()
            .and_then(Lang::from_locale_str)
            .unwrap_or_else(detect_initial_lang);
        let attrs = Window::default_attributes()
            .with_title(initial_lang.tr(TextKey::WindowTitle))
            .with_inner_size(LogicalSize::new(1440, 860));
        match event_loop.create_window(attrs) {
            Ok(window) => {
                let window = Arc::new(window);
                match RenderState::new(window.clone()) {
                    Ok(mut state) => {
                        state.apply_cli_startup_args(&self.startup_args);
                        self.state = Some(state);
                        window.request_redraw();
                    }
                    Err(e) => {
                        log::error!("Failed to initialize GPU renderer: {e}");
                        event_loop.exit();
                    }
                }
            }
            Err(e) => {
                log::error!("Failed to create window: {e}");
                event_loop.exit();
            }
        }
    }

    fn window_event(&mut self, event_loop: &ActiveEventLoop, _id: WindowId, event: WindowEvent) {
        let should_exit = match &mut self.state {
            Some(state) => state.handle_window_event(&event),
            None => return,
        };
        if should_exit {
            self.state = None;
            event_loop.exit();
        }
    }

    fn exiting(&mut self, _event_loop: &ActiveEventLoop) {
        self.state = None;
    }
}

#[cfg(not(target_arch = "wasm32"))]
pub fn run_desktop_with_args(startup_args: CliArgs) -> Result<()> {
    let event_loop = EventLoop::new()?;
    let mut app = App {
        startup_args,
        state: None,
    };
    event_loop.run_app(&mut app)?;
    Ok(())
}

#[cfg(not(target_arch = "wasm32"))]
pub fn run_desktop() -> Result<()> {
    use clap::Parser;
    run_desktop_with_args(CliArgs::parse_from(["galecfd"]))
}

#[cfg(all(test, not(target_arch = "wasm32")))]
mod tests {
    use super::*;

    #[test]
    fn headless_ui_renders_i18n_sidebars_without_panic() {
        let gpu = GpuContext::new_headless_blocking().expect("headless GPU context");
        let width = 520_u32;
        let height = 1120_u32;
        let target = OffscreenTarget::new(&gpu.device, width, height);
        let mut renderer = egui_wgpu::Renderer::new(
            &gpu.device,
            target.color_format,
            egui_wgpu::RendererOptions::default(),
        );
        let preview_dir = std::env::var_os("GALECFD_I18N_PREVIEW_DIR").map(PathBuf::from);
        if let Some(dir) = &preview_dir {
            std::fs::create_dir_all(dir).expect("create preview dir");
        }

        let ctx = egui::Context::default();
        install_i18n_fonts(&ctx);

        let cur_fan = galecfd_lbm::find_fan_preset("5015")
            .unwrap_or_else(|| galecfd_lbm::FanPort::default_blower_5015().fan);
        let mut history = VecDeque::new();
        for step in [100_u64, 200, 300] {
            history.push_back(ForceSample {
                step,
                time_s: step as f64 * 1e-4,
                cd: 0.22,
                cl: 0.91,
                l_over_d: 4.14,
                drag_n: 4.5,
                lift_n: 18.6,
                mass_drift_pct: 0.002,
                ..Default::default()
            });
        }
        let internal_history = VecDeque::new();

        for lang in [Lang::Ru, Lang::ZhCn, Lang::De, Lang::Vi] {
            let mut app_mode = AppMode::Tunnel3D;
            let mut error_banner = None;
            let status_banner = Some(fmt1(
                lang.tr(TextKey::StatusLoadedPreset),
                lang.geometry_preset(GeometryPreset::SlottedFlap),
            ));
            let mut paused = false;
            let mut steps_3d = 4_u32;
            let mut steps_2d = 12_u32;
            let mut preset = GeometryPreset::SlottedFlap;
            let mut extrude_depth = 0.1_f32;
            let mut aoa_2d = 0.0_f32;
            let mut sim_mode = SimulationMode::ExternalTunnel;
            let mut fan_cat = FanCategory::Printers3d;
            let mut fan_id = "5015".to_string();
            let mut custom_blower = false;
            let mut dim_a = 80.0_f32;
            let mut dim_b = 25.0_f32;
            let mut q_cfm = 45.0_f32;
            let mut p_pa = 140.0_f32;
            let mut pwm = 100.0_f32;
            let mut axis = FlowAxis::PosX;
            let mut center = [0.12_f32, 0.5, 0.5];
            let mut center_ov = false;
            let mut aoa = 8.0_f32;
            let mut u_phys = 15.0_f32;
            let mut grid_preset = GridPreset::High;
            let mut nested_enabled = true;
            let mut nested_view_fine = true;
            let mut ground_mode = GroundMode::MovingBelt;
            let mut turb_mode = TurbulenceModel::WaleWallModeled;
            let mut area_mode = AreaMode::Planform;
            let mut scene_opts = SceneOptions::default();
            let mut camera = OrbitCamera::default();
            let mut cut_y_en = false;
            let mut cut_y_frac = 0.62_f32;
            let mut re_2d = 100.0_f32;
            let mut u_lb_2d = 0.08_f32;
            let mut vis2d = Vis2dMode::Vorticity;
            let mut brush = 8.0_f32;
            let mut scene_tree = SceneTree::default();
            scene_tree.add_object(
                "slotted_flap",
                Some("slotted-flap".to_string()),
                GeometryPreset::SlottedFlap.build_mesh(),
                BodyRole::Solid,
                ObjectTransform::default(),
            );
            let mut selected_obj_id = scene_tree.objects.first().map(|o| o.id);
            let mut fluid_preset = FluidPreset::AirAtmosphere;
            let mut altitude_km = 0.0_f64;
            let mut solar_activity = SolarActivity::Nominal;
            let mut fluid_temp_c = 20.0_f64;
            let mut fluid = FluidSpec::default();
            let mut l_phys_val = 0.25_f32;
            let mut l_phys_overridden = false;
            let mut fan_ports = vec![galecfd_lbm::FanPort::default_blower_5015()];
            let mut use_custom_fan_array = false;
            let mut selected_fan_idx = 0_usize;
            let mut duct_bc = DuctBoundaryConfig::default();
            let mut duct_mass_flow_val = 0.05_f64;
            let mut duct_inlet_p_val = 50.0_f64;
            let mut duct_outlet_p_val = 0.0_f64;
            let mut porous_zones = vec![PorousZone::default()];
            let mut selected_porous_idx = 0_usize;
            let mut passive_scalar = PassiveScalarConfig::default();
            let mut point_probe_enabled = false;
            let mut point_probe = PointProbeSpec::default();
            let mut line_rake_enabled = false;
            let mut line_rake = LineRakeSpec::default();
            let mut flux_planes = Vec::new();
            let probe_results = ProbeEvalResults::default();

            let raw_input = egui::RawInput {
                screen_rect: Some(egui::Rect::from_min_size(
                    egui::Pos2::ZERO,
                    egui::vec2(width as f32, height as f32),
                )),
                ..Default::default()
            };

            let module_mgr = ModuleManagerState::default();
            #[cfg(feature = "thermal")]
            let mut thermal_ui = crate::panels::thermal_panel::ThermalUiState::default();
            #[cfg(feature = "multiphase")]
            let mut multiphase_ui = crate::panels::multiphase_panel::MultiphaseUiState::default();
            #[cfg(feature = "rotors")]
            let mut rotors_ui = crate::panels::rotors_panel::RotorsUiState::default();
            #[cfg(feature = "rarefied")]
            let mut rarefied_ui = crate::panels::rarefied_panel::RarefiedUiState::default();
            #[cfg(feature = "fsi")]
            let mut fsi_ui = crate::panels::fsi_panel::FsiUiState::default();
            #[cfg(feature = "opt")]
            let mut opt_ui = crate::panels::opt_panel::OptUiState::default();
            let module_infos = module_mgr.inspect_modules(&gpu, grid_preset, 1_000_000_000, false);
            let full_output = ctx.run(raw_input, |ctx| {
                let mut model = SidebarModel {
                    lang,
                    module_mgr: &module_mgr,
                    module_infos: &module_infos,
                    #[cfg(feature = "thermal")]
                    thermal_ui: &mut thermal_ui,
                    #[cfg(feature = "multiphase")]
                    multiphase_ui: &mut multiphase_ui,
                    #[cfg(feature = "rotors")]
                    rotors_ui: &mut rotors_ui,
                    #[cfg(feature = "rarefied")]
                    rarefied_ui: &mut rarefied_ui,
                    #[cfg(feature = "fsi")]
                    fsi_ui: &mut fsi_ui,
                    #[cfg(feature = "opt")]
                    opt_ui: &mut opt_ui,
                    app_mode: &mut app_mode,
                    error_banner: &mut error_banner,
                    status_banner: &status_banner,
                    paused: &mut paused,
                    steps_per_frame_3d: &mut steps_3d,
                    steps_per_frame_2d: &mut steps_2d,
                    preset: &mut preset,
                    mesh_name: "slotted_flap",
                    blockage_ratio: 0.054,
                    blockage_warning: false,
                    vector2d_summary: None,
                    extrude_depth_m: &mut extrude_depth,
                    aoa_2d_deg: &mut aoa_2d,
                    sim_mode: &mut sim_mode,
                    fan_category: &mut fan_cat,
                    selected_fan_id: &mut fan_id,
                    current_fan: &cur_fan,
                    custom_is_blower: &mut custom_blower,
                    custom_dim_a_mm: &mut dim_a,
                    custom_dim_b_mm: &mut dim_b,
                    custom_q_cfm: &mut q_cfm,
                    custom_p_pa: &mut p_pa,
                    fan_pwm_pct: &mut pwm,
                    fan_axis: &mut axis,
                    fan_center_norm: &mut center,
                    fan_center_overridden: &mut center_ov,
                    aoa_deg: &mut aoa,
                    u_phys: &mut u_phys,
                    grid_preset: &mut grid_preset,
                    nested_enabled: &mut nested_enabled,
                    has_nested_backend: true,
                    nested_view_fine: &mut nested_view_fine,
                    ground_mode: &mut ground_mode,
                    turbulence_mode: &mut turb_mode,
                    area_mode: &mut area_mode,
                    scene_opts: &mut scene_opts,
                    camera: &mut camera,
                    cutaway_y_enabled: &mut cut_y_en,
                    cutaway_y_frac: &mut cut_y_frac,
                    internal_history: &internal_history,
                    telemetry_history: &history,
                    active_fan_ports: 1,
                    gif_frames: Some(42),
                    step_count_3d: 3600,
                    effective_re_3d: 100_000.0,
                    step_count_2d: 0,
                    fps_ema: 60.0,
                    mlups_ema: 4512.0,
                    vram_mib: 1062.0,
                    reynolds_2d: &mut re_2d,
                    u_lb_2d: &mut u_lb_2d,
                    vis2d_mode: &mut vis2d,
                    brush_radius: &mut brush,
                    scene_tree: &mut scene_tree,
                    selected_object_id: &mut selected_obj_id,
                    fluid_preset: &mut fluid_preset,
                    altitude_km: &mut altitude_km,
                    solar_activity: &mut solar_activity,
                    fluid_temp_c: &mut fluid_temp_c,
                    fluid: &mut fluid,
                    l_phys: &mut l_phys_val,
                    l_phys_overridden: &mut l_phys_overridden,
                    imported_extent_x_m: None,
                    tau_0_3d: 0.56,
                    mass_drift_pct_3d: Some(0.01),
                    fan_ports: &mut fan_ports,
                    use_custom_fan_array: &mut use_custom_fan_array,
                    selected_fan_idx: &mut selected_fan_idx,
                    duct_bc: &mut duct_bc,
                    duct_mass_flow_val: &mut duct_mass_flow_val,
                    duct_inlet_p_val: &mut duct_inlet_p_val,
                    duct_outlet_p_val: &mut duct_outlet_p_val,
                    porous_zones: &mut porous_zones,
                    selected_porous_idx: &mut selected_porous_idx,
                    passive_scalar: &mut passive_scalar,
                    point_probe_enabled: &mut point_probe_enabled,
                    point_probe: &mut point_probe,
                    line_rake_enabled: &mut line_rake_enabled,
                    line_rake: &mut line_rake,
                    flux_planes: &mut flux_planes,
                    probe_results: &probe_results,
                };
                let (_vp, _act) = draw_controls_and_viewport(ctx, &mut model);
            });

            let tris = ctx.tessellate(full_output.shapes, full_output.pixels_per_point);
            assert!(
                !tris.is_empty(),
                "{}: egui produced no triangles",
                lang.code()
            );

            let screen_descriptor = egui_wgpu::ScreenDescriptor {
                size_in_pixels: [width, height],
                pixels_per_point: 1.0,
            };
            let mut encoder = gpu
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("i18n-ui-preview"),
                });
            for (id, delta) in &full_output.textures_delta.set {
                renderer.update_texture(&gpu.device, &gpu.queue, *id, delta);
            }
            let mut cmd_buffers = renderer.update_buffers(
                &gpu.device,
                &gpu.queue,
                &mut encoder,
                &tris,
                &screen_descriptor,
            );
            {
                let mut rpass = encoder
                    .begin_render_pass(&wgpu::RenderPassDescriptor {
                        label: Some("i18n-ui-preview-pass"),
                        color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                            view: &target.color_view,
                            depth_slice: None,
                            resolve_target: None,
                            ops: wgpu::Operations {
                                load: wgpu::LoadOp::Clear(wgpu::Color {
                                    r: 0.06,
                                    g: 0.08,
                                    b: 0.12,
                                    a: 1.0,
                                }),
                                store: wgpu::StoreOp::Store,
                            },
                        })],
                        depth_stencil_attachment: None,
                        timestamp_writes: None,
                        occlusion_query_set: None,
                    })
                    .forget_lifetime();
                renderer.render(&mut rpass, &tris, &screen_descriptor);
            }
            for id in &full_output.textures_delta.free {
                renderer.free_texture(id);
            }
            cmd_buffers.push(encoder.finish());
            gpu.queue.submit(cmd_buffers);

            if let Some(dir) = &preview_dir {
                let path = dir.join(format!("{}.png", lang.code()));
                target
                    .save_png_blocking(&gpu, &path)
                    .expect("save i18n UI preview PNG");
            }
        }
    }

    #[test]
    fn scale_warning_custom_fluid_and_project_sync_parity() {
        assert_eq!(
            mesh_scale_differs_from_l_phys(Some(1.5), 0.25, SimulationMode::ExternalTunnel, false),
            Some(1.5)
        );
        assert_eq!(
            mesh_scale_differs_from_l_phys(Some(1.5), 0.25, SimulationMode::ExternalTunnel, true),
            None
        );
        assert_eq!(
            mesh_scale_differs_from_l_phys(Some(1.5), 0.25, SimulationMode::InternalFlow, false),
            None
        );
        assert_eq!(
            mesh_scale_differs_from_l_phys(Some(0.28), 0.25, SimulationMode::ExternalTunnel, false),
            None
        );

        let mut custom = FluidSpec {
            preset: FluidPreset::Custom,
            is_liquid: true,
            ..Default::default()
        };
        apply_custom_fluid_edits(&mut custom, false);
        assert!(custom.is_liquid);
        assert!(custom.density_kg_m3 > 900.0);
        assert!(custom.mean_free_path_m < 1.0e-9);

        let proj = ProjectFile {
            sim_mode: SimulationMode::InternalFlow,
            l_phys: 0.085,
            u_lb: 0.045,
            re_override: Some(4200.0),
            ports: Vec::new(),
            fluid: FluidSpec::from_preset(
                FluidPreset::AirAtmosphere,
                110.0,
                SolarActivity::High,
                20.0,
            ),
            ..Default::default()
        };
        let sync = ProjectRuntimeSync::from_project(&proj);
        assert!(sync.use_custom_fan_array);
        assert!(sync.l_phys_overridden);
        assert!((sync.l_phys - 0.085).abs() < 1e-6);
        assert_eq!(sync.u_lb_override, Some(0.045));
        assert_eq!(sync.re_override, Some(4200.0));
        assert!((sync.altitude_km - 110.0).abs() < 1e-6);
        assert_eq!(sync.solar_activity, SolarActivity::High);

        assert!((FluidSpec::mixed_rh_pct(0.0, 35.0, 90.0) - 35.0).abs() < 1e-9);
        assert!((FluidSpec::mixed_rh_pct(1.0, 35.0, 90.0) - 90.0).abs() < 1e-9);
    }
}
