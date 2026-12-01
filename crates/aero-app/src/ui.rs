//! Interactive desktop & WebGPU wind-tunnel UI (`winit` + `wgpu` + `egui` + `egui-wgpu`).

#[cfg(not(target_arch = "wasm32"))]
use crate::cli::{write_telemetry_csv, CliArgs, PrecisionCli};
use aero_core::{
    fan_presets_in_category, find_fan_preset, AreaMode, FanCategory, FanShape, FanSpec, FlowAxis,
    ForceSample, GpuContext, GridPreset, GroundMode, InternalFlowTelemetry, Lbm2dConfig,
    Lbm2dSolver, Lbm3dConfig, Lbm3dSolver, NestedGridSolver, NestedLevelSpec, SimulationMode,
    StoragePrecision, TurbulenceModel,
};
use aero_geo::{
    load_mesh_bytes, load_vector2d_bytes, map_mesh_to_nested_level, voxelize_mesh,
    voxelize_transformed_mesh, GeometryPreset, Mesh, TransformConfig, Vector2D, VoxelGrid,
};
use aero_render::{
    Colormap, EmitterMode, MeshSurfaceMode, OrbitCamera, ParticleColorMode, QCriterionColorMode,
    RenderTarget, SceneOptions, SceneRenderer, SliceScalarMode, Vis2dMode, Vis2dRenderer,
};
#[cfg(not(target_arch = "wasm32"))]
use aero_render::{GifRecorder, OffscreenTarget};
use anyhow::Result;
use egui_plot::{Legend, Line, LineStyle, MarkerShape, Plot, PlotPoints, Points};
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
}

impl TunnelBackend {
    fn active_solver(&self, view_fine: bool) -> &Lbm3dSolver {
        match self {
            Self::Single(s) => s,
            Self::Nested { solver, .. } => {
                if view_fine {
                    solver.finest()
                } else {
                    solver.coarsest()
                }
            }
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
        }
    }

    fn telemetry_solver(&self) -> &Lbm3dSolver {
        match self {
            Self::Single(s) => s,
            Self::Nested { solver, .. } => solver.finest(),
        }
    }

    fn vram_bytes(&self) -> u64 {
        match self {
            Self::Single(s) => s.vram_bytes(),
            Self::Nested { solver, .. } => solver.total_vram_bytes(),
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
        }
    }

    fn schedule_force_readback(&mut self) {
        match self {
            Self::Single(s) => s.schedule_force_readback(),
            Self::Nested { solver, .. } => solver.schedule_force_readback(),
        }
    }

    fn poll_force_sample(&mut self) -> Option<ForceSample> {
        match self {
            Self::Single(s) => s.poll_force_sample(),
            Self::Nested { solver, .. } => solver.poll_force_sample(),
        }
    }

    fn set_u_phys(&mut self, u_phys: f32) {
        match self {
            Self::Single(s) => s.set_u_phys(u_phys),
            Self::Nested { solver, .. } => solver.set_u_phys(u_phys),
        }
    }

    fn set_area_mode(&mut self, mode: AreaMode) {
        match self {
            Self::Single(s) => s.config_mut().area_mode = mode,
            Self::Nested { solver, .. } => solver.set_area_mode(mode),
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
        }
    }
}

/// Constructs a 2:1 nested refinement patch around the transformed mesh inside `coarse_voxel`.
pub(crate) fn build_auto_nested_patch(
    coarse_voxel: &VoxelGrid,
    ground_mode: GroundMode,
    z_periodic: bool,
    max_fine_cells: usize,
) -> (NestedLevelSpec, VoxelGrid) {
    let nx = coarse_voxel.nx.max(16);
    let ny = coarse_voxel.ny.max(16);
    let nz = coarse_voxel.nz.max(4);
    let max_cells = max_fine_cells.max(16 * 16 * 8);

    let bmin_raw = coarse_voxel.transformed_mesh.bounds_min;
    let bmax_raw = coarse_voxel.transformed_mesh.bounds_max;
    let bmin = [
        if bmin_raw[0].is_finite() {
            bmin_raw[0]
        } else {
            nx as f32 * 0.25
        },
        if bmin_raw[1].is_finite() {
            bmin_raw[1]
        } else {
            ny as f32 * 0.25
        },
        if bmin_raw[2].is_finite() {
            bmin_raw[2]
        } else {
            nz as f32 * 0.25
        },
    ];
    let bmax = [
        if bmax_raw[0].is_finite() {
            bmax_raw[0].max(bmin[0] + 2.0)
        } else {
            nx as f32 * 0.50
        },
        if bmax_raw[1].is_finite() {
            bmax_raw[1].max(bmin[1] + 2.0)
        } else {
            ny as f32 * 0.75
        },
        if bmax_raw[2].is_finite() {
            bmax_raw[2].max(bmin[2] + 2.0)
        } else {
            nz as f32 * 0.75
        },
    ];

    let lx = (bmax[0] - bmin[0]).max(4.0);
    let ly = (bmax[1] - bmin[1]).max(4.0);
    let lz = (bmax[2] - bmin[2]).max(4.0);
    let pad_up = 0.35 * lx;
    let pad_wake = 0.85 * lx;
    let pad_t = 0.45 * ly.max(lz);

    let mut chosen = (
        [0_u32; 3],
        [16_u32, 16_u32, if z_periodic { 2 * nz } else { 8 }],
    );
    let mut found = false;

    for &k in &[1.0_f32, 0.75, 0.5, 0.3, 0.15, 0.05, 0.0] {
        let snap_y0 = !matches!(ground_mode, GroundMode::FreeSlip) && bmin[1] < (k * pad_t + 4.0);
        let mut x0 = (bmin[0] - k * pad_up).floor().max(2.0) as u32;
        let mut x1 = (bmax[0] + k * pad_wake).ceil().min((nx - 2) as f32) as u32;
        if x1 < x0 + 8 {
            x1 = (x0 + 8).min(nx);
            x0 = x1.saturating_sub(8);
        }

        let mut y0 = if snap_y0 {
            0
        } else {
            (bmin[1] - k * pad_t).floor().max(2.0) as u32
        };
        let mut y1 = (bmax[1] + k * pad_t).ceil().min((ny - 2) as f32) as u32;
        if y1 < y0 + 8 {
            y1 = (y0 + 8).min(ny);
            y0 = if snap_y0 { 0 } else { y1.saturating_sub(8) };
        }

        let (z0, z1) = if z_periodic {
            (0, nz)
        } else {
            let mut za = (bmin[2] - k * pad_t).floor().max(2.0) as u32;
            let mut zb = (bmax[2] + k * pad_t).ceil().min((nz - 2) as f32) as u32;
            if zb < za + 4 {
                zb = (za + 4).min(nz);
                za = zb.saturating_sub(4);
            }
            (za, zb)
        };

        let nx_f = (x1 - x0) * 2;
        let ny_f = (y1 - y0) * 2;
        let nz_f = (z1 - z0) * 2;
        chosen = ([x0, y0, z0], [nx_f, ny_f, nz_f]);
        if (nx_f as usize) * (ny_f as usize) * (nz_f as usize) <= max_cells {
            found = true;
            break;
        }
    }

    if !found {
        let ([mut x0, mut y0, mut z0], [mut nx_f, mut ny_f, mut nz_f]) = chosen;
        while (nx_f as usize) * (ny_f as usize) * (nz_f as usize) > max_cells {
            if nx_f > 24 {
                nx_f = (nx_f * 3 / 4).max(16) & !1;
                x0 = (x0 + (chosen.1[0] - nx_f) / 4).min(nx - nx_f / 2);
            } else if ny_f > 24 {
                ny_f = (ny_f * 3 / 4).max(16) & !1;
                if y0 != 0 {
                    y0 = y0.min(ny - ny_f / 2);
                }
            } else if !z_periodic && nz_f > 12 {
                nz_f = (nz_f * 3 / 4).max(8) & !1;
                z0 = z0.min(nz - nz_f / 2);
            } else {
                break;
            }
        }
        chosen = ([x0, y0, z0], [nx_f, ny_f, nz_f]);
    }

    let (origin, dims) = chosen;
    let fine_mesh = map_mesh_to_nested_level(&coarse_voxel.transformed_mesh, origin);
    let fine_voxel = voxelize_transformed_mesh(fine_mesh, dims[0], dims[1], dims[2]);
    let spec = NestedLevelSpec {
        origin_in_parent: origin,
        dims,
        sdf: fine_voxel.sdf.clone(),
    };
    (spec, fine_voxel)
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
    area_mode: AreaMode,
    precision: StoragePrecision,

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

    error_banner: Option<String>,
    status_banner: Option<String>,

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
        let solver3d = Lbm3dSolver::new(gpu.clone(), sim3d_cfg, &voxel.sdf)?;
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
            area_mode,
            precision: StoragePrecision::F32,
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
            error_banner: None,
            status_banner: None,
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
                .unwrap_or_else(|| aero_core::FanPort::default_blower_5015().fan)
        })
    }

    fn rebuild_3d_geometry(&mut self, reallocate_grid: bool) {
        if matches!(self.grid_preset, GridPreset::UltraPlus) {
            self.precision = StoragePrecision::F16;
            self.nested_enabled = false;
        }
        if self.sim_mode == SimulationMode::InternalFlow {
            self.nested_enabled = false;
        }
        let (nx, ny, nz) = self.grid_preset.dims();
        let preset_opt = (!self.is_custom_mesh).then_some(self.preset);
        let is_ground_vehicle = self.sim_mode == SimulationMode::ExternalTunnel
            && !self.is_custom_mesh
            && matches!(
                self.preset,
                GeometryPreset::Ahmed25Stilts | GeometryPreset::Ahmed35Stilts
            );
        let transform_cfg = if self.sim_mode == SimulationMode::InternalFlow {
            crate::internal::build_internal_transform(preset_opt, nx, ny, nz, self.aoa_deg)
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
        let voxel = voxelize_mesh(&self.raw_mesh, nx, ny, nz, &transform_cfg);

        self.telemetry_history.clear();
        self.all_telemetry.clear();
        self.internal_history.clear();
        self.all_internal_telemetry.clear();

        if self.sim_mode == SimulationMode::InternalFlow {
            let setup = crate::internal::build_internal_flow_setup(
                preset_opt,
                &voxel,
                Some(self.current_fan_spec()),
                self.fan_pwm_pct,
                Some(self.fan_axis),
                self.fan_center_overridden.then_some(self.fan_center_norm),
            );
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
                l_phys: setup.l_phys,
                u_lb: setup.u_lb,
                char_length_lb: voxel.char_length_lb as f32,
                frontal_area_lb: voxel.frontal_area_lb,
                planform_area_lb: voxel.planform_area_lb,
                turbulence: turb,
                precision: self.precision,
                simulation_mode: SimulationMode::InternalFlow,
                internal_flow: setup.internal_flow,
                ..Default::default()
            };
            match Lbm3dSolver::new(self.gpu.clone(), cfg, &voxel.sdf) {
                Ok(new_solver) => {
                    self.backend = TunnelBackend::Single(Box::new(new_solver));
                    self.voxel = voxel;
                    self.scene.bind_scene(
                        &self.gpu.device,
                        &self.gpu.queue,
                        self.backend.active_solver(false),
                        &self.voxel.transformed_mesh,
                    );
                    self.error_banner = None;
                }
                Err(e) => {
                    self.error_banner = Some(format!("Internal solver allocation failed: {e}"));
                }
            }
            return;
        }

        if self.nested_enabled {
            let max_fine = if cfg!(target_arch = "wasm32") {
                1_500_000
            } else {
                10_000_000
            };
            let (spec, fine_voxel) =
                build_auto_nested_patch(&voxel, self.ground_mode, false, max_fine);
            let cfg = Lbm3dConfig {
                nx,
                ny,
                nz,
                u_phys: self.u_phys,
                char_length_lb: voxel.char_length_lb as f32,
                frontal_area_lb: fine_voxel.frontal_area_lb / 4.0,
                planform_area_lb: fine_voxel.planform_area_lb / 4.0,
                ground_mode: self.ground_mode,
                turbulence: self.turbulence_mode,
                precision: self.precision,
                area_mode: self.area_mode,
                ..Default::default()
            };
            match NestedGridSolver::new(self.gpu.clone(), cfg, &voxel.sdf, &[spec]) {
                Ok(nested) => {
                    self.voxel = voxel;
                    self.backend = TunnelBackend::Nested {
                        solver: Box::new(nested),
                        fine_voxel: Box::new(fine_voxel),
                    };
                    self.scene.bind_scene(
                        &self.gpu.device,
                        &self.gpu.queue,
                        self.backend.active_solver(self.nested_view_fine),
                        self.backend.active_mesh(&self.voxel, self.nested_view_fine),
                    );
                    self.error_banner = None;
                    return;
                }
                Err(e) => {
                    self.nested_enabled = false;
                    self.error_banner = Some(format!("Nested grid failed (falling back): {e}"));
                }
            }
        }

        let need_alloc = reallocate_grid || !matches!(self.backend, TunnelBackend::Single(_));
        if need_alloc {
            let cfg = Lbm3dConfig {
                nx,
                ny,
                nz,
                u_phys: self.u_phys,
                char_length_lb: voxel.char_length_lb as f32,
                frontal_area_lb: voxel.frontal_area_lb,
                planform_area_lb: voxel.planform_area_lb,
                ground_mode: self.ground_mode,
                turbulence: self.turbulence_mode,
                precision: self.precision,
                area_mode: self.area_mode,
                ..Default::default()
            };
            match Lbm3dSolver::new(self.gpu.clone(), cfg, &voxel.sdf) {
                Ok(new_solver) => {
                    self.backend = TunnelBackend::Single(Box::new(new_solver));
                    self.voxel = voxel;
                    self.scene.bind_scene(
                        &self.gpu.device,
                        &self.gpu.queue,
                        self.backend.active_solver(self.nested_view_fine),
                        &self.voxel.transformed_mesh,
                    );
                    self.error_banner = None;
                }
                Err(e) => {
                    self.error_banner = Some(format!("Grid allocation failed: {e}"));
                }
            }
        } else if let TunnelBackend::Single(solver) = &mut self.backend {
            if let Err(e) = solver.reset_with_sdf(
                &voxel.sdf,
                voxel.char_length_lb as f32,
                voxel.frontal_area_lb,
                voxel.planform_area_lb,
            ) {
                self.error_banner = Some(format!("Solver reset failed: {e}"));
                return;
            }
            self.voxel = voxel;
            self.scene.bind_scene(
                &self.gpu.device,
                &self.gpu.queue,
                solver,
                &self.voxel.transformed_mesh,
            );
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
                self.status_banner = Some(format!(
                    "Loaded 2D profile {name} ({count} contour(s), AoA {:.1}°)",
                    self.aoa_2d_deg
                ));
            }
            Err(e) => {
                self.error_banner = Some(format!("Failed to rasterize {name}: {e}"));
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
                self.raw_mesh = mesh;
                self.area_mode = AreaMode::Frontal;
                self.ground_mode = GroundMode::FreeSlip;
                self.backend.set_area_mode(AreaMode::Frontal);
                self.error_banner = None;
                self.status_banner = Some(format!(
                    "Extruded {name} ({:.3} m depth)",
                    self.extrude_depth_m
                ));
                self.rebuild_3d_geometry(true);
            }
            Err(e) => {
                self.error_banner = Some(format!("Extrusion failed for {name}: {e}"));
            }
        }
    }

    pub(crate) fn load_mesh_from_bytes(&mut self, name: &str, bytes: &[u8]) {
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
                    self.error_banner = Some(format!("Failed to load {name}: {e}"));
                }
            }
            return;
        }
        match load_mesh_bytes(bytes, name) {
            Ok(mesh) => {
                self.loaded_vector2d = None;
                self.app_mode = AppMode::Tunnel3D;
                self.is_custom_mesh = true;
                self.raw_mesh = mesh;
                self.area_mode = AreaMode::Frontal;
                self.ground_mode = GroundMode::FreeSlip;
                self.backend.set_area_mode(AreaMode::Frontal);
                self.error_banner = None;
                self.status_banner = Some(format!("Loaded {name}"));
                self.rebuild_3d_geometry(true);
            }
            Err(e) => {
                self.error_banner = Some(format!("Failed to load {name}: {e}"));
            }
        }
    }

    pub(crate) fn select_preset(&mut self, p: GeometryPreset) {
        self.loaded_vector2d = None;
        self.app_mode = AppMode::Tunnel3D;
        self.is_custom_mesh = false;
        self.fan_center_overridden = false;
        self.preset = p;
        self.raw_mesh = p.build_mesh();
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
        self.status_banner = Some(format!("Loaded preset {}", p.label()));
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
                self.error_banner = Some(format!("Failed to load {}: {e}", path.display()));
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
            self.scene.render(
                &self.gpu.queue,
                &mut encoder,
                RenderTarget {
                    view: &target.color_view,
                    viewport: None,
                },
                self.backend.active_solver(self.nested_view_fine),
                &self.camera,
                &self.scene_opts,
            );
            self.gpu.queue.submit(Some(encoder.finish()));
            match target.save_png_blocking(&self.gpu, path) {
                Ok(()) => self.status_banner = Some(format!("Saved {}", path.display())),
                Err(e) => self.error_banner = Some(format!("Snapshot failed: {e}")),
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
            self.scene.render(
                &self.gpu.queue,
                &mut encoder,
                RenderTarget {
                    view: &off_view,
                    viewport: None,
                },
                self.backend.active_solver(self.nested_view_fine),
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
                match aero_render::save_rgba_png(path, target.width, target.height, &rgba) {
                    Ok(()) => self.status_banner = Some(format!("Saved {}", path.display())),
                    Err(e) => self.error_banner = Some(format!("Snapshot failed: {e}")),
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
                self.error_banner = Some(format!("GIF start failed: {e}"));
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
        self.status_banner = Some(format!("Recording GIF -> {}", path.display()));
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
                    self.status_banner =
                        Some(format!("Saved GIF ({frames} frames): {}", path.display()));
                }
                Err(e) => {
                    self.error_banner = Some(format!("GIF save failed: {e}"));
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
        self.scene.render(
            &self.gpu.queue,
            &mut encoder,
            RenderTarget {
                view: &cap.view,
                viewport: None,
            },
            self.backend.active_solver(self.nested_view_fine),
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
            Err(e) => Err(aero_render::RenderError::Gpu(e)),
        };

        match capture_res {
            Ok(()) => {
                cap.last_capture = Some(Instant::now());
                self.gif_capture = Some(cap);
            }
            Err(e) => {
                let _ = cap.recorder.finish();
                self.error_banner = Some(format!("GIF frame capture failed: {e}"));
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

    #[cfg(target_arch = "wasm32")]
    fn format_csv(&self) -> String {
        if self.sim_mode == SimulationMode::InternalFlow {
            return crate::internal::format_internal_telemetry_csv(&self.all_internal_telemetry);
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
                }
            }
        }
        self.frame_counter += 1;
        let now = Instant::now();
        let dt = now.duration_since(self.last_frame).as_secs_f64().max(1e-5);
        self.last_frame = now;
        self.fps_ema = self.fps_ema * 0.9 + (1.0 / dt) * 0.1;

        if let Some(sample) = self.backend.poll_force_sample() {
            if sample.bad_cells > 0 {
                self.error_banner = Some(format!(
                    "Numerical instability detected ({} bad cells)",
                    sample.bad_cells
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

        let raw_input = self.egui_winit.take_egui_input(&self.window);
        let mut reset_2d = false;
        let mut reset_2d_cylinder = false;
        let mut reapply_2d_vector = false;
        let mut reextrude_3d_vector = false;
        let mut rebuild_3d: Option<bool> = None;
        let mut rebind_nested_view = false;
        let mut selected_preset: Option<GeometryPreset> = None;
        let mut selected_grid: Option<GridPreset> = None;
        let mut open_file_clicked = false;
        let mut export_csv_clicked = false;
        let mut save_png_clicked = false;
        #[cfg_attr(target_arch = "wasm32", allow(unused_mut, unused_variables))]
        let mut toggle_gif_clicked = false;
        let mut save_log_clicked = false;
        let mut viewport_rect = egui::Rect::NOTHING;

        let egui_ctx = self.egui_ctx.clone();
        let full_output = egui_ctx.run(raw_input, |ctx| {
            egui::SidePanel::left("controls")
                .default_width(315.0)
                .show(ctx, |ui| {
                    egui::ScrollArea::vertical().show(ui, |ui| {
                        ui.heading("GaleCFD");
                        ui.horizontal(|ui| {
                            ui.selectable_value(
                                &mut self.app_mode,
                                AppMode::Tunnel3D,
                                "3D Wind Tunnel",
                            );
                            ui.selectable_value(
                                &mut self.app_mode,
                                AppMode::Karman2D,
                                "2D Kármán Lab",
                            );
                        });
                        ui.separator();

                        if let Some(err) = &self.error_banner {
                            ui.colored_label(egui::Color32::from_rgb(255, 110, 90), err);
                            if ui.small_button("Dismiss").clicked() {
                                self.error_banner = None;
                            }
                            ui.separator();
                        }
                        if let Some(msg) = &self.status_banner {
                            ui.colored_label(egui::Color32::from_rgb(110, 230, 150), msg);
                        }

                        match self.app_mode {
                            AppMode::Tunnel3D => {
                                ui.horizontal(|ui| {
                                    if ui
                                        .button(if self.paused { "Play" } else { "Pause" })
                                        .clicked()
                                    {
                                        self.paused = !self.paused;
                                    }
                                    if ui.button("Reset Flow").clicked() {
                                        rebuild_3d = Some(false);
                                    }
                                    if ui.button("Reset Cam").clicked() {
                                        self.camera.reset();
                                    }
                                });
                                ui.small(
                                    "Drag: orbit | Right/Mid-drag: pan | Wheel: zoom | Double-click: reset",
                                );

                                ui.add(
                                    egui::Slider::new(&mut self.steps_per_frame_3d, 1..=24)
                                        .text("Steps / frame"),
                                );

                                ui.separator();
                                ui.label("Model Geometry (drag & drop .stl/.obj/.dxf/.svg)");
                                ui.horizontal(|ui| {
                                    egui::ComboBox::from_id_salt("preset-box")
                                        .selected_text(self.preset.label())
                                        .show_ui(ui, |ui| {
                                            for &p in GeometryPreset::ALL {
                                                if ui
                                                    .selectable_value(
                                                        &mut self.preset,
                                                        p,
                                                        p.label(),
                                                    )
                                                    .changed()
                                                {
                                                    selected_preset = Some(p);
                                                }
                                            }
                                        });
                                    if ui.button("Open...").clicked() {
                                        open_file_clicked = true;
                                    }
                                });

                                if self.loaded_vector2d.is_some() {
                                    ui.horizontal(|ui| {
                                        ui.add(
                                            egui::Slider::new(
                                                &mut self.extrude_depth_m,
                                                0.005..=2.0,
                                            )
                                            .logarithmic(true)
                                            .text("Extrude [m]"),
                                        );
                                        if ui.button("Re-Extrude").clicked() {
                                            reextrude_3d_vector = true;
                                        }
                                        if ui.button("→ 2D").clicked() {
                                            reapply_2d_vector = true;
                                        }
                                    });
                                }

                                if self.voxel.blockage_warning {
                                    ui.colored_label(
                                        egui::Color32::from_rgb(255, 185, 70),
                                        format!(
                                            "Blockage: {:.1}% (> 8% wall interference)",
                                            self.voxel.blockage_ratio * 100.0
                                        ),
                                    );
                                } else {
                                    ui.label(format!(
                                        "Mesh: {} | Blockage: {:.1}%",
                                        self.raw_mesh.name,
                                        self.voxel.blockage_ratio * 100.0
                                    ));
                                }

                                ui.separator();
                                ui.label("Simulation Mode");
                                ui.horizontal(|ui| {
                                    if ui
                                        .radio_value(
                                            &mut self.sim_mode,
                                            SimulationMode::ExternalTunnel,
                                            "External Tunnel",
                                        )
                                        .changed()
                                    {
                                        self.scene_opts.particles.emitter = EmitterMode::FocusBox;
                                        rebuild_3d = Some(true);
                                    }
                                    if ui
                                        .radio_value(
                                            &mut self.sim_mode,
                                            SimulationMode::InternalFlow,
                                            "Internal / Fan",
                                        )
                                        .changed()
                                    {
                                        self.nested_enabled = false;
                                        self.scene_opts.particles.emitter = EmitterMode::FanPorts;
                                        rebuild_3d = Some(true);
                                    }
                                });

                                ui.separator();
                                if self.sim_mode == SimulationMode::InternalFlow {
                                    ui.label("Fan / Blower (P–Q Curve)");
                                    egui::ComboBox::from_label("Category")
                                        .selected_text(self.fan_category.label())
                                        .show_ui(ui, |ui| {
                                            for &cat in FanCategory::ALL {
                                                if ui
                                                    .selectable_value(
                                                        &mut self.fan_category,
                                                        cat,
                                                        cat.label(),
                                                    )
                                                    .changed()
                                                {
                                                    if cat == FanCategory::Custom {
                                                        self.selected_fan_id = "custom".to_string();
                                                    } else if let Some(first) =
                                                        fan_presets_in_category(cat)
                                                            .into_iter()
                                                            .next()
                                                    {
                                                        self.selected_fan_id = first.id;
                                                    }
                                                    rebuild_3d = Some(true);
                                                }
                                            }
                                        });

                                    if self.fan_category == FanCategory::Custom {
                                        ui.horizontal(|ui| {
                                            ui.radio_value(
                                                &mut self.custom_is_blower,
                                                false,
                                                "Axial",
                                            );
                                            ui.radio_value(
                                                &mut self.custom_is_blower,
                                                true,
                                                "Blower",
                                            );
                                        });
                                        ui.horizontal(|ui| {
                                            ui.label(if self.custom_is_blower {
                                                "W×H [mm]:"
                                            } else {
                                                "Dia [mm]:"
                                            });
                                            ui.add(
                                                egui::DragValue::new(&mut self.custom_dim_a_mm)
                                                    .range(5.0..=500.0)
                                                    .speed(1.0),
                                            );
                                            if self.custom_is_blower {
                                                ui.add(
                                                    egui::DragValue::new(&mut self.custom_dim_b_mm)
                                                        .range(3.0..=500.0)
                                                        .speed(1.0),
                                                );
                                            }
                                        });
                                        ui.horizontal(|ui| {
                                            ui.label("Q_max [CFM]:");
                                            ui.add(
                                                egui::DragValue::new(&mut self.custom_q_cfm)
                                                    .range(0.5..=2000.0)
                                                    .speed(0.5),
                                            );
                                            ui.label(format!(
                                                "({:.1} m³/h)",
                                                aero_core::cfm_to_m3h(f64::from(self.custom_q_cfm))
                                            ));
                                        });
                                        ui.horizontal(|ui| {
                                            ui.label("P_max [Pa]:");
                                            ui.add(
                                                egui::DragValue::new(&mut self.custom_p_pa)
                                                    .range(5.0..=10000.0)
                                                    .speed(2.0),
                                            );
                                            ui.label(format!(
                                                "({:.1} mmH₂O)",
                                                aero_core::pa_to_mmh2o(f64::from(self.custom_p_pa))
                                            ));
                                        });
                                        if ui.button("Apply Custom Fan").clicked() {
                                            rebuild_3d = Some(true);
                                        }
                                    } else {
                                        let cur_spec = self.current_fan_spec();
                                        let cat_fans = fan_presets_in_category(self.fan_category);
                                        egui::ComboBox::from_label("Fan Model")
                                            .selected_text(format!(
                                                "{} ({:.1} CFM / {:.0} Pa)",
                                                cur_spec.id, cur_spec.q_max_cfm, cur_spec.p_max_pa
                                            ))
                                            .show_ui(ui, |ui| {
                                                for f in cat_fans {
                                                    if ui
                                                        .selectable_value(
                                                            &mut self.selected_fan_id,
                                                            f.id.clone(),
                                                            format!(
                                                                "{} ({:.1} CFM, {:.0} Pa)",
                                                                f.name, f.q_max_cfm, f.p_max_pa
                                                            ),
                                                        )
                                                        .changed()
                                                    {
                                                        rebuild_3d = Some(true);
                                                    }
                                                }
                                            });
                                    }

                                    if ui
                                        .add(
                                            egui::Slider::new(&mut self.fan_pwm_pct, 20.0..=100.0)
                                                .text("PWM [%]"),
                                        )
                                        .changed()
                                    {
                                        self.backend.set_internal_fan_pwm(self.fan_pwm_pct);
                                    }

                                    let axis_lbl = match self.fan_axis {
                                        FlowAxis::PosX => "+X",
                                        FlowAxis::NegX => "-X",
                                        FlowAxis::PosY => "+Y",
                                        FlowAxis::NegY => "-Y",
                                        FlowAxis::PosZ => "+Z",
                                        FlowAxis::NegZ => "-Z",
                                    };
                                    egui::ComboBox::from_label("Port Axis")
                                        .selected_text(axis_lbl)
                                        .show_ui(ui, |ui| {
                                            for (ax, lbl) in [
                                                (FlowAxis::PosX, "+X"),
                                                (FlowAxis::NegX, "-X"),
                                                (FlowAxis::PosY, "+Y"),
                                                (FlowAxis::NegY, "-Y"),
                                                (FlowAxis::PosZ, "+Z"),
                                                (FlowAxis::NegZ, "-Z"),
                                            ] {
                                                if ui
                                                    .selectable_value(&mut self.fan_axis, ax, lbl)
                                                    .changed()
                                                {
                                                    rebuild_3d = Some(true);
                                                }
                                            }
                                        });
                                    ui.horizontal(|ui| {
                                        ui.label("Pos:");
                                        let ch_x = ui
                                            .add(
                                                egui::DragValue::new(&mut self.fan_center_norm[0])
                                                    .range(0.0..=1.0)
                                                    .speed(0.01)
                                                    .prefix("x "),
                                            )
                                            .changed();
                                        let ch_y = ui
                                            .add(
                                                egui::DragValue::new(&mut self.fan_center_norm[1])
                                                    .range(0.0..=1.0)
                                                    .speed(0.01)
                                                    .prefix("y "),
                                            )
                                            .changed();
                                        let ch_z = ui
                                            .add(
                                                egui::DragValue::new(&mut self.fan_center_norm[2])
                                                    .range(0.0..=1.0)
                                                    .speed(0.01)
                                                    .prefix("z "),
                                            )
                                            .changed();
                                        if ch_x || ch_y || ch_z {
                                            self.fan_center_overridden = true;
                                        }
                                        if ui.small_button("Apply").clicked() {
                                            self.fan_center_overridden = true;
                                            rebuild_3d = Some(true);
                                        }
                                    });
                                } else {
                                    ui.label("Tunnel Parameters");
                                    if ui
                                        .add(
                                            egui::Slider::new(&mut self.aoa_deg, -20.0..=25.0)
                                                .text("AoA [deg]"),
                                        )
                                        .changed()
                                    {
                                        rebuild_3d = Some(false);
                                    }
                                    if ui
                                        .add(
                                            egui::Slider::new(&mut self.u_phys, 1.0..=60.0)
                                                .text("Speed [m/s]"),
                                        )
                                        .changed()
                                    {
                                        self.backend.set_u_phys(self.u_phys);
                                    }
                                }

                                let supports_ultra_plus = self.gpu.supports_ultra_plus();
                                egui::ComboBox::from_label("Grid")
                                    .selected_text(self.grid_preset.label())
                                    .show_ui(ui, |ui| {
                                        for g in [
                                            GridPreset::Fast,
                                            GridPreset::Default,
                                            GridPreset::High,
                                            GridPreset::Ultra,
                                            GridPreset::UltraPlus,
                                        ] {
                                            let enabled =
                                                g != GridPreset::UltraPlus || supports_ultra_plus;
                                            let resp = ui.add_enabled(
                                                enabled,
                                                egui::Button::selectable(
                                                    self.grid_preset == g,
                                                    g.label(),
                                                ),
                                            );
                                            if resp.clicked() {
                                                selected_grid = Some(g);
                                            }
                                        }
                                    });

                                ui.horizontal(|ui| {
                                    let is_up = matches!(self.grid_preset, GridPreset::UltraPlus);
                                    if ui
                                        .add_enabled(
                                            !is_up,
                                            egui::Checkbox::new(
                                                &mut self.nested_enabled,
                                                "Nested 2:1 Refinement",
                                            ),
                                        )
                                        .changed()
                                    {
                                        rebuild_3d = Some(true);
                                    }
                                });
                                if self.nested_enabled
                                    && matches!(self.backend, TunnelBackend::Nested { .. })
                                {
                                    ui.horizontal(|ui| {
                                        ui.label("View:");
                                        if ui
                                            .radio_value(
                                                &mut self.nested_view_fine,
                                                true,
                                                "Fine (2×)",
                                            )
                                            .changed()
                                            || ui
                                                .radio_value(
                                                    &mut self.nested_view_fine,
                                                    false,
                                                    "Coarse",
                                                )
                                                .changed()
                                        {
                                            rebind_nested_view = true;
                                        }
                                    });
                                }

                                let ground_lbl = match self.ground_mode {
                                    GroundMode::FreeSlip => "Free-Slip (Air)",
                                    GroundMode::StationaryWall => "No-Slip (Floor)",
                                    GroundMode::MovingBelt => "Moving Belt (Road / Car)",
                                };
                                egui::ComboBox::from_label("Ground Mode")
                                    .selected_text(ground_lbl)
                                    .show_ui(ui, |ui| {
                                        for (gm, lbl) in [
                                            (GroundMode::FreeSlip, "Free-Slip (Air)"),
                                            (GroundMode::StationaryWall, "No-Slip (Floor)"),
                                            (GroundMode::MovingBelt, "Moving Belt (Road / Car)"),
                                        ] {
                                            if ui
                                                .selectable_value(&mut self.ground_mode, gm, lbl)
                                                .changed()
                                            {
                                                rebuild_3d = Some(true);
                                            }
                                        }
                                    });

                                let turb_lbl = match self.turbulence_mode {
                                    TurbulenceModel::Auto => "Auto",
                                    TurbulenceModel::None => "Laminar (None)",
                                    TurbulenceModel::Wale => "WALE LES",
                                    TurbulenceModel::WaleWallModeled => "WALE + Slip WMLES",
                                    TurbulenceModel::Smagorinsky => "Smagorinsky LES",
                                };
                                egui::ComboBox::from_label("Turbulence")
                                    .selected_text(turb_lbl)
                                    .show_ui(ui, |ui| {
                                        for (tm, lbl) in [
                                            (TurbulenceModel::Auto, "Auto"),
                                            (TurbulenceModel::None, "Laminar (None)"),
                                            (TurbulenceModel::Wale, "WALE LES"),
                                            (TurbulenceModel::WaleWallModeled, "WALE + Slip WMLES"),
                                        ] {
                                            if ui
                                                .selectable_value(
                                                    &mut self.turbulence_mode,
                                                    tm,
                                                    lbl,
                                                )
                                                .changed()
                                            {
                                                rebuild_3d = Some(true);
                                            }
                                        }
                                    });

                                ui.horizontal(|ui| {
                                    ui.label("Precision:");
                                    let is_up = matches!(self.grid_preset, GridPreset::UltraPlus);
                                    if ui
                                        .add_enabled(
                                            !is_up,
                                            egui::RadioButton::new(
                                                self.precision == StoragePrecision::F32,
                                                "f32",
                                            ),
                                        )
                                        .clicked()
                                        && self.precision != StoragePrecision::F32
                                    {
                                        self.precision = StoragePrecision::F32;
                                        rebuild_3d = Some(true);
                                    }
                                    if ui
                                        .radio_value(
                                            &mut self.precision,
                                            StoragePrecision::F16,
                                            "f16 (2× RAM)",
                                        )
                                        .changed()
                                    {
                                        rebuild_3d = Some(true);
                                    }
                                });

                                ui.horizontal(|ui| {
                                    ui.label("Ref Area:");
                                    if ui
                                        .radio_value(
                                            &mut self.area_mode,
                                            AreaMode::Frontal,
                                            "Frontal",
                                        )
                                        .changed()
                                    {
                                        self.backend.set_area_mode(AreaMode::Frontal);
                                    }
                                    if ui
                                        .radio_value(
                                            &mut self.area_mode,
                                            AreaMode::Planform,
                                            "Planform",
                                        )
                                        .changed()
                                    {
                                        self.backend.set_area_mode(AreaMode::Planform);
                                    }
                                });

                                ui.separator();
                                ui.label("Visualization");
                                ui.horizontal(|ui| {
                                    ui.checkbox(&mut self.scene_opts.show_mesh, "Mesh");
                                    ui.checkbox(&mut self.scene_opts.show_wireframe, "Tunnel");
                                    ui.checkbox(&mut self.scene_opts.cutaway_at_z_slice, "Cut Z");
                                    ui.checkbox(&mut self.cutaway_y_enabled, "Cut Y");
                                });
                                if self.cutaway_y_enabled {
                                    ui.add(
                                        egui::Slider::new(&mut self.cutaway_y_frac, 0.10..=0.95)
                                            .text("Cut Y height"),
                                    );
                                    self.scene_opts.cutaway_y_frac = Some(self.cutaway_y_frac);
                                } else {
                                    self.scene_opts.cutaway_y_frac = None;
                                }
                                ui.horizontal(|ui| {
                                    ui.radio_value(
                                        &mut self.scene_opts.surface_mode,
                                        MeshSurfaceMode::SurfaceCp,
                                        "Surface Cp",
                                    );
                                    ui.radio_value(
                                        &mut self.scene_opts.surface_mode,
                                        MeshSurfaceMode::Shaded,
                                        "Metallic",
                                    );
                                });

                                ui.checkbox(
                                    &mut self.scene_opts.particles.enabled,
                                    "Streamlines (GPU)",
                                );
                                if self.scene_opts.particles.enabled {
                                    ui.horizontal(|ui| {
                                        ui.radio_value(
                                            &mut self.scene_opts.particles.emitter,
                                            EmitterMode::FocusBox,
                                            "Focus",
                                        );
                                        ui.radio_value(
                                            &mut self.scene_opts.particles.emitter,
                                            EmitterMode::VerticalRake,
                                            "Rake",
                                        );
                                        ui.radio_value(
                                            &mut self.scene_opts.particles.emitter,
                                            EmitterMode::GridArray,
                                            "Grid",
                                        );
                                        ui.radio_value(
                                            &mut self.scene_opts.particles.emitter,
                                            EmitterMode::FanPorts,
                                            "Fan Ports",
                                        );
                                    });
                                    ui.horizontal(|ui| {
                                        ui.radio_value(
                                            &mut self.scene_opts.particles.color_mode,
                                            ParticleColorMode::Velocity,
                                            "Color |u|",
                                        );
                                        ui.radio_value(
                                            &mut self.scene_opts.particles.color_mode,
                                            ParticleColorMode::PressureCp,
                                            "Color Cp",
                                        );
                                    });
                                    ui.add(
                                        egui::Slider::new(
                                            &mut self.scene_opts.particles.trail_scale,
                                            0.5..=5.0,
                                        )
                                        .text("Trail"),
                                    );
                                }

                                ui.checkbox(
                                    &mut self.scene_opts.q_criterion.enabled,
                                    "Q-Criterion Vortices",
                                );
                                if self.scene_opts.q_criterion.enabled {
                                    ui.horizontal(|ui| {
                                        ui.radio_value(
                                            &mut self.scene_opts.q_criterion.color_mode,
                                            QCriterionColorMode::StreamwiseVorticity,
                                            "Swirl ωx",
                                        );
                                        ui.radio_value(
                                            &mut self.scene_opts.q_criterion.color_mode,
                                            QCriterionColorMode::VelocityMagnitude,
                                            "Speed |u|",
                                        );
                                    });
                                    ui.add(
                                        egui::Slider::new(
                                            &mut self.scene_opts.q_criterion.threshold,
                                            0.2..=12.0,
                                        )
                                        .text("Q threshold"),
                                    );
                                    ui.add(
                                        egui::Slider::new(
                                            &mut self.scene_opts.q_criterion.opacity,
                                            0.1..=1.0,
                                        )
                                        .text("Vortex Opacity"),
                                    );
                                }

                                ui.collapsing("Cutting Planes (X / Y / Z)", |ui| {
                                    ui.horizontal(|ui| {
                                        ui.checkbox(&mut self.scene_opts.slices.x_enabled, "X");
                                        ui.add_enabled(
                                            self.scene_opts.slices.x_enabled,
                                            egui::Slider::new(
                                                &mut self.scene_opts.slices.x_frac,
                                                0.05..=0.95,
                                            ),
                                        );
                                    });
                                    ui.horizontal(|ui| {
                                        ui.checkbox(&mut self.scene_opts.slices.y_enabled, "Y");
                                        ui.add_enabled(
                                            self.scene_opts.slices.y_enabled,
                                            egui::Slider::new(
                                                &mut self.scene_opts.slices.y_frac,
                                                0.05..=0.95,
                                            ),
                                        );
                                    });
                                    ui.horizontal(|ui| {
                                        ui.checkbox(&mut self.scene_opts.slices.z_enabled, "Z");
                                        ui.add_enabled(
                                            self.scene_opts.slices.z_enabled,
                                            egui::Slider::new(
                                                &mut self.scene_opts.slices.z_frac,
                                                0.05..=0.95,
                                            ),
                                        );
                                    });
                                    ui.horizontal(|ui| {
                                        ui.radio_value(
                                            &mut self.scene_opts.slices.scalar_mode,
                                            SliceScalarMode::Velocity,
                                            "|u|",
                                        );
                                        ui.radio_value(
                                            &mut self.scene_opts.slices.scalar_mode,
                                            SliceScalarMode::PressureCp,
                                            "Cp",
                                        );
                                        ui.radio_value(
                                            &mut self.scene_opts.slices.scalar_mode,
                                            SliceScalarMode::Vorticity,
                                            "|ω|",
                                        );
                                    });
                                    ui.horizontal(|ui| {
                                        ui.radio_value(
                                            &mut self.scene_opts.slices.colormap,
                                            Colormap::Turbo,
                                            "Turbo",
                                        );
                                        ui.radio_value(
                                            &mut self.scene_opts.slices.colormap,
                                            Colormap::Viridis,
                                            "Viridis",
                                        );
                                        ui.radio_value(
                                            &mut self.scene_opts.slices.colormap,
                                            Colormap::Coolwarm,
                                            "Coolwarm",
                                        );
                                    });
                                });

                                ui.separator();
                                if self.sim_mode == SimulationMode::InternalFlow {
                                    ui.label("Internal Flow & Fan P–Q Telemetry");
                                    let active_ports =
                                        self.backend
                                            .telemetry_solver()
                                            .config()
                                            .internal_flow
                                            .ports
                                            .len()
                                            .max(1) as f64;
                                    if let Some(t) = self.internal_history.back() {
                                        ui.label(format!(
                                            "Q: {:.2} CFM ({:.1}%) | {:.1} m³/h | {:.1} L/min",
                                            t.flow_cfm, t.flow_pct_qmax, t.flow_m3h, t.flow_lpm
                                        ));
                                        ui.label(format!(
                                            "ΔP: {:.1} Pa ({:.2} mmH₂O) | v_exit: {:.2} m/s",
                                            t.delta_p_pa, t.delta_p_mmh2o, t.mean_exit_vel_ms
                                        ));
                                        ui.label(format!(
                                            "v_peak: {:.2} m/s | Re_ch: {:.0}",
                                            t.peak_exit_vel_ms, t.channel_re
                                        ));
                                    } else {
                                        ui.label("Q: -- CFM | ΔP: -- Pa | v_exit: -- m/s");
                                    }

                                    let fan = self.current_fan_spec();
                                    let curve_100: PlotPoints<'_> = fan
                                        .pq_curve_points(100.0, 48)
                                        .into_iter()
                                        .map(|[q, p]| [q * active_ports, p])
                                        .collect();
                                    let curve_pwm: PlotPoints<'_> = fan
                                        .pq_curve_points(self.fan_pwm_pct, 48)
                                        .into_iter()
                                        .map(|[q, p]| [q * active_ports, p])
                                        .collect();

                                    Plot::new("fan_pq_plot")
                                        .height(150.0)
                                        .x_axis_label("Flow Q [CFM]")
                                        .y_axis_label("ΔP [Pa]")
                                        .legend(Legend::default())
                                        .show(ui, |plot_ui| {
                                            plot_ui.line(
                                                Line::new("100% PWM", curve_100)
                                                    .color(egui::Color32::from_gray(150))
                                                    .style(LineStyle::dashed_dense()),
                                            );
                                            plot_ui.line(
                                                Line::new(
                                                    format!("{:.0}% PWM", self.fan_pwm_pct),
                                                    curve_pwm,
                                                )
                                                .color(egui::Color32::from_rgb(70, 205, 255))
                                                .width(2.0_f32),
                                            );
                                            if let Some(t) = self.internal_history.back() {
                                                if t.flow_cfm > 1.0e-3 && t.delta_p_pa >= 0.0 {
                                                    let k_sys =
                                                        t.delta_p_pa / (t.flow_cfm * t.flow_cfm);
                                                    let q_hi = (fan.q_max_cfm_at_pwm(100.0)
                                                        * active_ports
                                                        * 1.05)
                                                        .max(t.flow_cfm * 1.2);
                                                    let sys_pts: PlotPoints<'_> = (0..36)
                                                        .map(|i| {
                                                            let q = q_hi * (i as f64) / 35.0;
                                                            [
                                                                q,
                                                                (k_sys * q * q).min(
                                                                    fan.p_max_pa_at_pwm(100.0)
                                                                        * 1.25,
                                                                ),
                                                            ]
                                                        })
                                                        .collect();
                                                    plot_ui.line(
                                                        Line::new("System R(Q²)", sys_pts).color(
                                                            egui::Color32::from_rgb(245, 175, 65),
                                                        ),
                                                    );
                                                }
                                                plot_ui.points(
                                                    Points::new(
                                                        "Operating Point",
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
                                    ui.label("Aerodynamic Telemetry");
                                    if let Some(s) = self.telemetry_history.back() {
                                        ui.label(format!(
                                            "Cd: {:.3}  |  Cl: {:.3}  |  L/D: {:.2}",
                                            s.cd, s.cl, s.l_over_d
                                        ));
                                        ui.label(format!(
                                            "Drag: {:.2} N  |  Lift: {:.2} N  |  Side: {:.2} N",
                                            s.drag_n, s.lift_n, s.side_n
                                        ));
                                    } else {
                                        ui.label("Cd: --  |  Cl: --  |  L/D: --");
                                    }

                                    let cd_pts: PlotPoints<'_> = self
                                        .telemetry_history
                                        .iter()
                                        .map(|s| [s.step as f64, s.cd])
                                        .collect();
                                    let cl_pts: PlotPoints<'_> = self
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

                                ui.horizontal(|ui| {
                                    if ui.button("Export CSV").clicked() {
                                        export_csv_clicked = true;
                                    }
                                    if ui.button("Snapshot PNG").clicked() {
                                        save_png_clicked = true;
                                    }
                                    #[cfg(not(target_arch = "wasm32"))]
                                    {
                                        let rec_lbl = if let Some(cap) = &self.gif_capture {
                                            format!("Stop GIF ({})", cap.recorder.frame_count())
                                        } else {
                                            "Record GIF".to_string()
                                        };
                                        if ui.button(rec_lbl).clicked() {
                                            toggle_gif_clicked = true;
                                        }
                                    }
                                });
                                ui.horizontal(|ui| {
                                    if ui.button("Save Log").clicked() {
                                        save_log_clicked = true;
                                    }
                                    ui.hyperlink_to(
                                        "Report Bug",
                                        crate::diagnostics::BUG_REPORT_URL,
                                    );
                                });

                                ui.separator();
                                let telem = self.backend.telemetry_solver();
                                let cfg = telem.config();
                                ui.label(format!(
                                    "Step {} | Re {:.0} | {:.1} FPS | {:.1} MLUPS/s | {:.0} MiB",
                                    telem.step_count(),
                                    cfg.effective_reynolds(),
                                    self.fps_ema,
                                    self.mlups_ema,
                                    self.backend.vram_bytes() as f64 / (1024.0 * 1024.0)
                                ));
                            }
                            AppMode::Karman2D => {
                                ui.horizontal(|ui| {
                                    if ui
                                        .button(if self.paused { "Play" } else { "Pause" })
                                        .clicked()
                                    {
                                        self.paused = !self.paused;
                                    }
                                    if ui.button("Reset").clicked() {
                                        reset_2d = true;
                                    }
                                    if ui.button("Open DXF/SVG...").clicked() {
                                        open_file_clicked = true;
                                    }
                                });
                                ui.horizontal(|ui| {
                                    if ui.button("Default Cylinder").clicked() {
                                        reset_2d_cylinder = true;
                                    }
                                    if self.loaded_vector2d.is_some()
                                        && ui.button("Extrude → 3D").clicked()
                                    {
                                        reextrude_3d_vector = true;
                                    }
                                });
                                if let Some(v) = &self.loaded_vector2d {
                                    ui.label(format!(
                                        "2D Profile: {} ({} loops)",
                                        v.name,
                                        v.contours.len()
                                    ));
                                    if ui
                                        .add(
                                            egui::Slider::new(&mut self.aoa_2d_deg, -45.0..=45.0)
                                                .text("2D AoA [deg]"),
                                        )
                                        .changed()
                                    {
                                        reapply_2d_vector = true;
                                    }
                                    ui.add(
                                        egui::Slider::new(&mut self.extrude_depth_m, 0.005..=2.0)
                                            .logarithmic(true)
                                            .text("Extrude [m]"),
                                    );
                                }
                                ui.add(
                                    egui::Slider::new(&mut self.steps_per_frame_2d, 1..=64)
                                        .text("Steps / frame"),
                                );
                                if ui
                                    .add(
                                        egui::Slider::new(&mut self.reynolds_2d, 20.0..=1000.0)
                                            .logarithmic(true)
                                            .text("Re"),
                                    )
                                    .changed()
                                {
                                    self.solver2d.set_reynolds(self.reynolds_2d);
                                }
                                if ui
                                    .add(
                                        egui::Slider::new(&mut self.u_lb_2d, 0.02..=0.14)
                                            .text("u_lb"),
                                    )
                                    .changed()
                                {
                                    self.solver2d.set_u_lb(self.u_lb_2d);
                                }
                                ui.radio_value(
                                    &mut self.vis2d_mode,
                                    Vis2dMode::Vorticity,
                                    "Vorticity (Coolwarm)",
                                );
                                ui.radio_value(
                                    &mut self.vis2d_mode,
                                    Vis2dMode::Velocity,
                                    "Velocity |u| (Turbo)",
                                );
                                ui.add(
                                    egui::Slider::new(&mut self.brush_radius, 2.0..=24.0)
                                        .text("Brush Radius"),
                                );
                                ui.label("Left-drag: paint solid | Right-drag: erase");
                                ui.separator();
                                ui.label(format!(
                                    "Step {} | {:.1} FPS | {:.1} MLUPS/s",
                                    self.solver2d.step_count(),
                                    self.fps_ema,
                                    self.mlups_ema
                                ));
                                ui.horizontal(|ui| {
                                    if ui.button("Save Log").clicked() {
                                        save_log_clicked = true;
                                    }
                                    ui.hyperlink_to(
                                        "Report Bug",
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
                    match self.app_mode {
                        AppMode::Tunnel3D => {
                            if response.dragged_by(egui::PointerButton::Primary) {
                                let d = response.drag_delta();
                                self.camera.orbit(-d.x * 0.008, d.y * 0.008);
                            } else if response.dragged_by(egui::PointerButton::Secondary)
                                || response.dragged_by(egui::PointerButton::Middle)
                            {
                                let d = response.drag_delta();
                                self.camera.pan(d.x * 0.002, d.y * 0.002);
                            }
                            if response.hovered() {
                                let (scroll_y, pinch) =
                                    ui.input(|i| (i.smooth_scroll_delta.y, i.zoom_delta()));
                                if scroll_y.abs() > 0.01 {
                                    self.camera
                                        .zoom((-scroll_y * 0.0028).exp().clamp(0.65, 1.55));
                                }
                                if (pinch - 1.0).abs() > 1.0e-4 {
                                    self.camera.zoom((1.0 / pinch).clamp(0.65, 1.55));
                                }
                            }
                            if response.double_clicked() {
                                self.camera.reset();
                            }
                        }
                        AppMode::Karman2D => {
                            if response.dragged_by(egui::PointerButton::Primary)
                                || response.dragged_by(egui::PointerButton::Secondary)
                            {
                                if let Some(pos) = response.interact_pointer_pos() {
                                    let cfg = self.solver2d.config();
                                    let u = ((pos.x - viewport_rect.left())
                                        / viewport_rect.width())
                                    .clamp(0.0, 1.0);
                                    let v = 1.0
                                        - ((pos.y - viewport_rect.top()) / viewport_rect.height())
                                            .clamp(0.0, 1.0);
                                    let make_solid =
                                        response.dragged_by(egui::PointerButton::Primary);
                                    self.solver2d.paint_solid_disk(
                                        u * cfg.nx as f32,
                                        v * cfg.ny as f32,
                                        self.brush_radius,
                                        make_solid,
                                    );
                                }
                            }
                        }
                    }
                });
        });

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
            if open_file_clicked {
                if let Some(path) = rfd::FileDialog::new()
                    .add_filter(
                        "CAD Models (STL/OBJ/DXF/SVG)",
                        &["stl", "obj", "dxf", "svg", "STL", "OBJ", "DXF", "SVG"],
                    )
                    .pick_file()
                {
                    self.load_mesh_from_path(&path);
                }
            }
            if export_csv_clicked {
                if let Some(path) = rfd::FileDialog::new()
                    .set_file_name("galecfd_telemetry.csv")
                    .add_filter("CSV", &["csv"])
                    .save_file()
                {
                    let res = if self.sim_mode == SimulationMode::InternalFlow {
                        crate::internal::write_internal_telemetry_csv(
                            &path,
                            &self.all_internal_telemetry,
                        )
                    } else {
                        write_telemetry_csv(&path, &self.all_telemetry)
                    };
                    match res {
                        Ok(()) => self.status_banner = Some(format!("Exported {}", path.display())),
                        Err(e) => self.error_banner = Some(format!("CSV export failed: {e}")),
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
                    .add_filter("Log / Text", &["txt", "log", "md"])
                    .save_file()
                {
                    match std::fs::write(&path, report) {
                        Ok(()) => {
                            self.status_banner = Some(format!("Saved log: {}", path.display()));
                        }
                        Err(e) => {
                            self.error_banner = Some(format!("Log export failed: {e}"));
                        }
                    }
                } else if let Some(auto_path) = crate::diagnostics::log_file_path() {
                    self.status_banner = Some(format!("Live log: {}", auto_path.display()));
                }
            }
            if toggle_gif_clicked {
                if self.gif_capture.is_some() {
                    self.stop_gif_capture();
                } else if let Some(path) = rfd::FileDialog::new()
                    .set_file_name("galecfd_flow.gif")
                    .add_filter("Animated GIF", &["gif"])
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
            if open_file_clicked {
                crate::wasm::trigger_file_input();
            }
            if export_csv_clicked {
                crate::wasm::download_csv(&self.format_csv());
            }
            if save_png_clicked {
                self.status_banner =
                    Some("Right-click canvas -> Save Image for browser PNG snapshot".to_string());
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
            if matches!(g, GridPreset::UltraPlus) {
                self.precision = StoragePrecision::F16;
                self.nested_enabled = false;
            }
            rebuild_3d = Some(true);
        }
        if let Some(realloc) = rebuild_3d {
            self.rebuild_3d_geometry(realloc);
            self.mlups_ema = 0.0;
        } else if rebind_nested_view {
            self.scene.bind_scene(
                &self.gpu.device,
                &self.gpu.queue,
                self.backend.active_solver(self.nested_view_fine),
                self.backend.active_mesh(&self.voxel, self.nested_view_fine),
            );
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
                    self.scene.advect_particles(
                        &self.gpu.queue,
                        &mut encoder,
                        self.backend.active_solver(self.nested_view_fine),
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
                self.scene.render(
                    &self.gpu.queue,
                    &mut encoder,
                    RenderTarget {
                        view: &view,
                        viewport: Some(vp),
                    },
                    self.backend.active_solver(self.nested_view_fine),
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
    fn apply_cli_startup_args(&mut self, args: &CliArgs) {
        if !(args.gui || args.has_custom_geometry() || args.mode_2d || args.demo_2d) {
            return;
        }
        self.extrude_depth_m = args.extrude.clamp(0.005, 10.0);
        self.aoa_2d_deg = args.aoa.clamp(-45.0, 45.0);
        self.aoa_deg = args.aoa.clamp(-45.0, 45.0);
        self.u_phys = args.speed.clamp(0.5, 300.0);
        self.grid_preset = GridPreset::from(args.grid);
        self.precision = if matches!(self.grid_preset, GridPreset::UltraPlus) {
            StoragePrecision::F16
        } else {
            match args.precision {
                PrecisionCli::F32 => StoragePrecision::F32,
                PrecisionCli::F16 => StoragePrecision::F16,
            }
        };
        self.turbulence_mode = TurbulenceModel::from(args.turbulence);
        self.nested_enabled = args.nested && !matches!(self.grid_preset, GridPreset::UltraPlus);
        self.fan_pwm_pct = args.fan_pwm.clamp(20.0, 100.0);
        if let Some(ax) = args.fan_axis {
            self.fan_axis = FlowAxis::from(ax);
        }
        if let Some(raw_fan) = args.fan.as_deref() {
            let clean = raw_fan.trim();
            if clean.eq_ignore_ascii_case("custom") {
                self.fan_category = FanCategory::Custom;
                self.selected_fan_id = "custom".to_string();
            } else if let Some(spec) = find_fan_preset(clean) {
                self.fan_category = spec.category;
                self.selected_fan_id = spec.id;
                self.custom_q_cfm = spec.q_max_cfm;
                self.custom_p_pa = spec.p_max_pa;
            }
        }
        if args.fan_cfm.is_some() || args.fan_pa.is_some() {
            let base = self.current_fan_spec();
            self.fan_category = FanCategory::Custom;
            self.selected_fan_id = "custom".to_string();
            self.custom_q_cfm = args.fan_cfm.unwrap_or(base.q_max_cfm);
            self.custom_p_pa = args.fan_pa.unwrap_or(base.p_max_pa);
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
        self.scene_opts.slices.z_enabled = args.z_slice;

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

        if let Some(path) = args
            .stl
            .as_ref()
            .or(args.obj.as_ref())
            .or(args.dxf.as_ref())
            .or(args.svg.as_ref())
        {
            self.load_mesh_from_path(path);
            if let Some(g) = args.ground {
                let target_g = GroundMode::from(g);
                if self.ground_mode != target_g {
                    self.ground_mode = target_g;
                    self.rebuild_3d_geometry(false);
                }
            }
        } else {
            self.select_preset(GeometryPreset::from(args.preset));
            if let Some(m) = args.mode {
                self.sim_mode = SimulationMode::from(m);
            }
            if let Some(g) = args.ground {
                self.ground_mode = GroundMode::from(g);
            }
            self.aoa_deg = args.aoa.clamp(-45.0, 45.0);
            self.u_phys = args.speed.clamp(0.5, 300.0);
            self.grid_preset = GridPreset::from(args.grid);
            self.nested_enabled = args.nested
                && !matches!(self.grid_preset, GridPreset::UltraPlus)
                && self.sim_mode != SimulationMode::InternalFlow;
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
        let attrs = Window::default_attributes()
            .with_title("GaleCFD — 3D GPU Virtual Wind Tunnel")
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
