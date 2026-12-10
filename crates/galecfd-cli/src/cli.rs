//! Headless CLI execution for 2D/3D simulations, screenshots, CSV telemetry, and asset generation.

use crate::profiles::{
    is_supported_locale, resolve_active_modules, RuntimeProfile, SUPPORTED_LOCALE_CODES,
};
use anyhow::{bail, Result};
use clap::{Parser, ValueEnum};
use galecfd_geo::{
    load_3mf_file, load_mesh_file, load_vector2d_file, voxelize_mesh, GeometryPreset, Mesh,
    TransformConfig,
};
#[cfg(feature = "internal")]
use galecfd_lbm::InternalFlowTelemetry;
use galecfd_lbm::{
    build_auto_nested_hierarchy, find_fan_preset, AreaMode, AutoMeshConfig, AutoOctreeConfig,
    DuctBoundaryConfig, DuctInletMode, FanShape, FanSpec, FlowAxis, FlowRegime, FluidPreset,
    FluidSpec, FluxPlaneSpec, ForceSample, GpuContext, GridPreset, GroundMode, Lbm2dConfig,
    Lbm2dSolver, Lbm3dConfig, Lbm3dSolver, NestedGridSolver, PassiveScalarConfig, PorousZone,
    ProbeEvalRequest, ProbeEvaluator, SimulationMode, SolarActivity, SparseOctreeSolver,
    StoragePrecision, TurbulenceModel,
};
use galecfd_project::{ProjectFile, SceneTree, SceneZoneBounds};
use galecfd_render::{
    save_rgba_png, ClipBox, Colormap, EmitterMode, GifRecorder, MeshSurfaceMode, OffscreenTarget,
    OrbitCamera, ParticleColorMode, ParticleSettings, QCriterionColorMode, QCriterionSettings,
    RenderFieldView, RenderTarget, SceneOptions, SceneRenderer, SliceScalarMode, SliceSettings,
    Vis2dMode, Vis2dRenderer,
};
use glam::Vec3;
use std::io::Write;
use std::path::{Path, PathBuf};
use web_time::Instant;

#[derive(Clone, Copy, Debug, ValueEnum)]
pub enum Vis2dCliMode {
    Vorticity,
    Velocity,
}

#[derive(Clone, Copy, Debug, ValueEnum)]
pub enum PresetCli {
    Naca0012,
    Naca2412,
    Naca4412,
    SlottedFlap,
    SupercriticalSc20714,
    EpplerE387,
    Sphere,
    Cylinder,
    CoolingDuct,
    #[value(name = "printer-duct-5015", alias = "printer-duct5015")]
    PrinterDuct5015,
    #[value(name = "server-chassis-2u", alias = "server-chassis2-u")]
    ServerChassis2U,
    FpvWing,
    Ahmed25,
    Ahmed25Stilts,
    Ahmed35Stilts,
    Cube,
    FlatPlate90,
}

impl From<PresetCli> for GeometryPreset {
    fn from(value: PresetCli) -> Self {
        match value {
            PresetCli::Naca0012 => Self::Naca0012,
            PresetCli::Naca2412 => Self::Naca2412,
            PresetCli::Naca4412 => Self::Naca4412,
            PresetCli::SlottedFlap => Self::SlottedFlap,
            PresetCli::SupercriticalSc20714 => Self::SupercriticalSc20714,
            PresetCli::EpplerE387 => Self::EpplerE387,
            PresetCli::Sphere => Self::Sphere,
            PresetCli::Cylinder => Self::Cylinder,
            PresetCli::CoolingDuct => Self::CoolingDuct,
            PresetCli::PrinterDuct5015 => Self::PrinterDuct5015,
            PresetCli::ServerChassis2U => Self::ServerChassis2U,
            PresetCli::FpvWing => Self::FpvWing,
            PresetCli::Ahmed25 => Self::Ahmed25,
            PresetCli::Ahmed25Stilts => Self::Ahmed25Stilts,
            PresetCli::Ahmed35Stilts => Self::Ahmed35Stilts,
            PresetCli::Cube => Self::Cube,
            PresetCli::FlatPlate90 => Self::FlatPlate90,
        }
    }
}

#[derive(Clone, Copy, Debug, ValueEnum)]
pub enum SimModeCli {
    External,
    Internal,
}

impl From<SimModeCli> for SimulationMode {
    fn from(value: SimModeCli) -> Self {
        match value {
            SimModeCli::External => Self::ExternalTunnel,
            SimModeCli::Internal => Self::InternalFlow,
        }
    }
}

#[derive(Clone, Copy, Debug, ValueEnum)]
pub enum FanAxisCli {
    PosX,
    NegX,
    PosY,
    NegY,
    PosZ,
    NegZ,
}

impl From<FanAxisCli> for FlowAxis {
    fn from(value: FanAxisCli) -> Self {
        match value {
            FanAxisCli::PosX => Self::PosX,
            FanAxisCli::NegX => Self::NegX,
            FanAxisCli::PosY => Self::PosY,
            FanAxisCli::NegY => Self::NegY,
            FanAxisCli::PosZ => Self::PosZ,
            FanAxisCli::NegZ => Self::NegZ,
        }
    }
}

#[derive(Clone, Copy, Debug, ValueEnum)]
pub enum GridCli {
    Fast,
    Default,
    High,
    Ultra,
}

impl From<GridCli> for GridPreset {
    fn from(value: GridCli) -> Self {
        match value {
            GridCli::Fast => Self::Fast,
            GridCli::Default => Self::Default,
            GridCli::High => Self::High,
            GridCli::Ultra => Self::Ultra,
        }
    }
}

#[derive(Clone, Copy, Debug, ValueEnum)]
pub enum GroundCli {
    FreeSlip,
    NoSlip,
    MovingBelt,
}

impl From<GroundCli> for GroundMode {
    fn from(value: GroundCli) -> Self {
        match value {
            GroundCli::FreeSlip => Self::FreeSlip,
            GroundCli::NoSlip => Self::StationaryWall,
            GroundCli::MovingBelt => Self::MovingBelt,
        }
    }
}

#[derive(Clone, Copy, Debug, ValueEnum)]
pub enum TurbulenceCli {
    Auto,
    None,
    Wale,
    Wmles,
}

impl From<TurbulenceCli> for TurbulenceModel {
    fn from(value: TurbulenceCli) -> Self {
        match value {
            TurbulenceCli::Auto => Self::Auto,
            TurbulenceCli::None => Self::None,
            TurbulenceCli::Wale => Self::Wale,
            TurbulenceCli::Wmles => Self::WaleWallModeled,
        }
    }
}

#[derive(Clone, Copy, Debug, ValueEnum)]
pub enum Vis3dScalarCli {
    Velocity,
    Cp,
    Vorticity,
    Scalar,
}

#[derive(Clone, Copy, Debug, Default, ValueEnum)]
pub enum SolarActivityCli {
    Low,
    #[default]
    Nominal,
    High,
}

impl From<SolarActivityCli> for SolarActivity {
    fn from(value: SolarActivityCli) -> Self {
        match value {
            SolarActivityCli::Low => Self::Low,
            SolarActivityCli::Nominal => Self::Nominal,
            SolarActivityCli::High => Self::High,
        }
    }
}

#[derive(Clone, Copy, Debug, ValueEnum)]
pub enum ColormapCli {
    Turbo,
    Viridis,
    Coolwarm,
}

#[derive(Clone, Copy, Debug, ValueEnum)]
pub enum CameraCli {
    Iso,
    Side,
    Cutaway,
    Wing3d,
}

#[derive(Clone, Copy, Debug, ValueEnum)]
pub enum SurfaceCli {
    Cp,
    Shaded,
}

#[derive(Clone, Copy, Debug, ValueEnum)]
pub enum EmitterCli {
    Focus,
    Rake,
    Grid,
    FanPorts,
}

#[derive(Clone, Copy, Debug, ValueEnum)]
pub enum AreaCli {
    Frontal,
    Planform,
}

#[derive(Parser, Debug)]
#[command(
    name = "galecfd",
    version,
    about = "GaleCFD — 3D GPU Virtual Wind Tunnel (Rust + wgpu)"
)]
pub struct CliArgs {
    /// Run the automated 4-benchmark scientific validation suite and write docs/VALIDATION.md
    #[arg(long)]
    pub validate: bool,

    /// Run extended 9-suite real-physics audit & numerical torture tests (writes docs/PHYSICS_AUDIT.md)
    #[arg(long)]
    pub physics_audit: bool,

    /// Benchmark FP32 throughput (MLUPS/s & VRAM) across grid resolutions
    #[arg(long)]
    pub bench: bool,

    /// Run the 2D D2Q9 Kármán vortex street benchmark/screenshot
    #[arg(long)]
    pub demo_2d: bool,

    /// Export built-in sample STL meshes into assets/
    #[arg(long)]
    pub export_assets: bool,

    /// Built-in 3D geometry preset
    #[arg(long, value_enum, default_value_t = PresetCli::Naca0012)]
    pub preset: PresetCli,

    /// Load custom .stl file for 3D simulation
    #[arg(long)]
    pub stl: Option<PathBuf>,

    /// Load custom .obj file for 3D simulation
    #[arg(long)]
    pub obj: Option<PathBuf>,

    /// Load multi-part .3mf assembly for 3D simulation
    #[arg(long = "3mf")]
    pub threemf: Option<PathBuf>,

    /// Load .galecfd JSON engineering project file
    #[arg(long)]
    pub project: Option<PathBuf>,

    /// Earth atmosphere altitude in km `[0..1500]`
    #[arg(long, allow_hyphen_values = true)]
    pub altitude_km: Option<f64>,

    /// Upper-atmosphere solar activity level (`low`, `nominal`, `high`)
    #[arg(long, value_enum, default_value_t = SolarActivityCli::Nominal)]
    pub solar_activity: SolarActivityCli,

    /// Working fluid preset code (`air`, `water`, `water-glycol`, `dielectric-oil`, `helium`, `argon`, `mars-co2`, `methane`, `custom`)
    #[arg(long)]
    pub fluid: Option<String>,

    /// Override fluid density `[kg/m^3]`
    #[arg(long)]
    pub density: Option<f64>,

    /// Duct inlet prescribed mass flow rate `[kg/s]`
    #[arg(long)]
    pub mass_flow: Option<f64>,

    /// X-normal flux plane probe at normalized position `(0..1)` (repeatable)
    #[arg(long = "flux-plane")]
    pub flux_plane: Vec<f32>,

    /// Load 2D .dxf CAD profile (use --2d for 2D wind tunnel, or --extrude for 3D)
    #[arg(long)]
    pub dxf: Option<PathBuf>,

    /// Load 2D .svg vector drawing (use --2d for 2D wind tunnel, or --extrude for 3D)
    #[arg(long)]
    pub svg: Option<PathBuf>,

    /// 3D extrusion depth in meters when loading --dxf or --svg into the 3D tunnel
    #[arg(long, default_value_t = 0.1)]
    pub extrude: f32,

    /// Run 2D real-time D2Q9 tunnel mode (supports --dxf / --svg or default cylinder)
    #[arg(long = "2d")]
    pub mode_2d: bool,

    /// Force launching interactive desktop GUI initialized with the given flags
    #[arg(long)]
    pub gui: bool,

    /// Force headless execution even without --screenshot / --csv / --validate
    #[arg(long)]
    pub headless: bool,

    /// 3D grid resolution preset
    #[arg(long, value_enum, default_value_t = GridCli::Default)]
    pub grid: GridCli,

    /// Reference physical length scale `L_phys` in meters `(1e-4..=500.0]`
    #[arg(long)]
    pub l_phys: Option<f32>,

    /// Angle of attack in degrees (+AoA pitches nose up)
    #[arg(long, default_value_t = 0.0, allow_hyphen_values = true)]
    pub aoa: f32,

    /// Freestream air speed in m/s
    #[arg(long, default_value_t = 15.0)]
    pub speed: f32,

    /// Number of LBM steps to run
    #[arg(long, default_value_t = 2000)]
    pub steps: u32,

    /// Output PNG path for headless screenshot
    #[arg(long)]
    pub screenshot: Option<PathBuf>,

    /// Output CSV path for aerodynamic telemetry time series
    #[arg(long)]
    pub csv: Option<PathBuf>,

    /// 2D demo visualization mode
    #[arg(long, value_enum, default_value_t = Vis2dCliMode::Vorticity)]
    pub vis: Vis2dCliMode,

    /// 3D slice scalar field mode
    #[arg(long, value_enum, default_value_t = Vis3dScalarCli::Velocity)]
    pub vis_mode: Vis3dScalarCli,

    /// 3D slice colormap
    #[arg(long, value_enum, default_value_t = ColormapCli::Turbo)]
    pub colormap: ColormapCli,

    /// Camera preset for 3D headless screenshots
    #[arg(long, value_enum, default_value_t = CameraCli::Iso)]
    pub camera: CameraCli,

    /// Surface coloring mode on the 3D STL model
    #[arg(long, value_enum, default_value_t = SurfaceCli::Cp)]
    pub surface: SurfaceCli,

    /// Enable/disable 3D GPU streamlines
    #[arg(long, default_value_t = true, action = clap::ArgAction::Set)]
    pub streamlines: bool,

    /// Enable/disable Z midplane slice on headless 3D screenshots
    #[arg(long, default_value_t = true, action = clap::ArgAction::Set)]
    pub z_slice: bool,

    /// Enable volumetric 3D Q-criterion vortex core rendering
    #[arg(long)]
    pub q_criterion: bool,

    /// Dimensionless Q-criterion isosurface threshold
    #[arg(long, default_value_t = 2.8)]
    pub q_threshold: f32,

    /// Volumetric Q-criterion vortex opacity
    #[arg(long, default_value_t = 0.78)]
    pub q_opacity: f32,

    /// Enable cutaway clipping of the 3D mesh along the Z slice
    #[arg(long)]
    pub cutaway: bool,

    /// Streamline emitter layout
    #[arg(long, value_enum)]
    pub emitter: Option<EmitterCli>,

    /// Simulation flow mode (`external` wind tunnel or `internal` fan/blower duct)
    #[arg(long, value_enum)]
    pub mode: Option<SimModeCli>,

    /// Cooling fan preset ID/alias for internal mode (e.g. `5015`, `8038`, `ws7040`, `custom`)
    #[arg(long)]
    pub fan: Option<String>,

    /// Fan PWM duty cycle setpoint `[20..100]`%
    #[arg(long, default_value_t = 100.0)]
    pub fan_pwm: f32,

    /// Custom/override fan free-delivery flow rate in CFM
    #[arg(long)]
    pub fan_cfm: Option<f32>,

    /// Custom/override fan max static pressure in Pa
    #[arg(long)]
    pub fan_pa: Option<f32>,

    /// Custom/override fan aperture diameter in mm `[5..=1000]`
    #[arg(long)]
    pub fan_diameter_mm: Option<f32>,

    /// Override fan discharge axis (`pos-x`, `neg-x`, `pos-y`, `neg-y`, `pos-z`, `neg-z`)
    #[arg(long, value_enum)]
    pub fan_axis: Option<FanAxisCli>,

    /// Enable Y-normal horizontal slice plane at normalized height `[0..1]`
    #[arg(long)]
    pub y_slice: Option<f32>,

    /// Clip mesh geometry above normalized height `[0..1]` for cutaway visualization
    #[arg(long)]
    pub cut_y: Option<f32>,

    /// Reference area mode for Cd/Cl
    #[arg(long, value_enum)]
    pub area_mode: Option<AreaCli>,

    /// Reynolds number (2D demo or 3D override)
    #[arg(long)]
    pub re: Option<f32>,

    /// Enable automatic 2:1 multi-level nested refinement around the geometry
    #[arg(long)]
    pub nested: bool,

    /// Optional cap on total auto-planned nested levels (`2`, `3`, or `4`; default = automatic)
    #[arg(long)]
    pub nested_levels: Option<u8>,

    /// Enable automatic Surface-Conforming 3D `2:1` Sparse Brick Octree AMR (`8³` bricks + Dynamic Wake AMR)
    #[arg(long)]
    pub octree: bool,

    /// Optional explicit cap on total Octree levels (`2`, `3`, or `4`; default = automatic)
    #[arg(long)]
    pub octree_levels: Option<u8>,

    /// Disable live vorticity/Q-criterion Dynamic Wake AMR when running `--octree`
    #[arg(long)]
    pub no_dynamic_amr: bool,

    /// Tunnel floor boundary condition (`free-slip`, `no-slip`, `moving-belt`)
    #[arg(long, value_enum)]
    pub ground: Option<GroundCli>,

    /// Turbulence model override
    #[arg(long, value_enum, default_value_t = TurbulenceCli::Auto)]
    pub turbulence: TurbulenceCli,

    /// GUI interface language override (e.g. en, ru, zh-CN, de, ja)
    #[arg(long)]
    pub lang: Option<String>,

    /// Directory to record an image sequence (`frame_XXXX.png`) during 3D simulation
    #[arg(long)]
    pub record_dir: Option<PathBuf>,

    /// Output animated GIF path recorded during 3D simulation
    #[arg(long)]
    pub record_gif: Option<PathBuf>,

    /// Simulation steps between recorded frames (with `--record-dir` / `--record-gif`)
    #[arg(long, default_value_t = 36)]
    pub frame_every: u32,

    /// Playback FPS for `--record-gif` (`1..=50`)
    #[arg(long, default_value_t = 15)]
    pub frame_fps: u32,

    /// Recorded frame width in pixels (with `--record-dir` / `--record-gif`)
    #[arg(long, default_value_t = 960)]
    pub frame_width: u32,

    /// Recorded frame height in pixels (with `--record-dir` / `--record-gif`)
    #[arg(long, default_value_t = 540)]
    pub frame_height: u32,

    /// Task profile controlling default active Layer-2 physics modules (`full`, `lite`, `aero`, `cooling`, `2d`)
    #[arg(long, value_enum, default_value_t = RuntimeProfile::default())]
    pub profile: RuntimeProfile,

    /// Comma-separated list of active Layer-2 physics modules (e.g. `internal,transport` or `none`)
    #[arg(long)]
    pub modules: Option<String>,

    /// Fail if a loaded `.galecfd.json` project requires modules not enabled in the current runtime
    #[arg(long)]
    pub strict_modules: bool,

    /// Enable coupled GPU D3Q7 thermal physics (`173..1273 K`, buoyancy, CHT, Low-Mach)
    #[arg(long)]
    pub thermal: bool,

    /// Reference fluid temperature in Kelvin `[173..1273]` for thermal physics
    #[arg(long, default_value_t = 300.0)]
    pub t_ref: f64,

    /// Prescribed isothermal obstacle wall temperature in Kelvin `[173..1273]`
    #[arg(long)]
    pub t_wall: Option<f64>,

    /// Prescribed constant obstacle wall heat flux `[W/m²]`
    #[arg(long, allow_hyphen_values = true)]
    pub q_wall: Option<f64>,

    /// Arbitrary 3D gravity vector `gx,gy,gz` in `m/s²` (e.g. `0,-9.81,0`, `0,9.81,0`, or `0,0,0`)
    #[arg(long, allow_hyphen_values = true)]
    pub gravity: Option<String>,

    /// Enable Low-Mach Variable-Density thermal mode (`rho = p_0/(R T)`, up to 1273 K)
    #[arg(long)]
    pub low_mach: bool,

    /// Execute a headless GPU batch sweep JSON manifest (`{"cases":[...]}`) and export `.results.csv`
    #[arg(long)]
    pub batch: Option<PathBuf>,

    /// Start headless HTTP JSON-RPC 2.0 compute worker on `host:port` (e.g. `127.0.0.1:8088`)
    #[arg(long)]
    pub serve_rpc: Option<String>,
}

impl CliArgs {
    #[must_use]
    pub fn has_custom_geometry(&self) -> bool {
        self.stl.is_some()
            || self.obj.is_some()
            || self.threemf.is_some()
            || self.dxf.is_some()
            || self.svg.is_some()
            || self.project.is_some()
    }

    #[must_use]
    pub fn is_headless(&self) -> bool {
        if self.gui {
            return false;
        }
        self.headless
            || self.validate
            || self.physics_audit
            || self.bench
            || self.demo_2d
            || self.export_assets
            || self.screenshot.is_some()
            || self.record_dir.is_some()
            || self.record_gif.is_some()
            || self.csv.is_some()
            || !self.flux_plane.is_empty()
            || self.has_custom_geometry()
            || self.mode_2d
            || self.batch.is_some()
            || self.serve_rpc.is_some()
    }
}

pub fn export_sample_assets(dir: &Path) -> Result<()> {
    std::fs::create_dir_all(dir)?;
    let items = [
        ("sphere.stl", GeometryPreset::Sphere.build_mesh()),
        ("naca0012.stl", GeometryPreset::Naca0012.build_mesh()),
        ("cooling_duct.stl", GeometryPreset::CoolingDuct.build_mesh()),
        ("fpv_wing.stl", GeometryPreset::FpvWing.build_mesh()),
    ];
    for (name, mesh) in items {
        std::fs::write(dir.join(name), mesh.to_binary_stl_bytes())?;
    }
    Ok(())
}

pub fn write_telemetry_csv(path: &Path, samples: &[ForceSample]) -> Result<()> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)?;
        }
    }
    let mut f = std::io::BufWriter::new(std::fs::File::create(path)?);
    writeln!(
        f,
        "step,time_s,cd,cl,cs_side,l_over_d,drag_n,lift_n,side_n,mass_drift_pct"
    )?;
    for s in samples {
        writeln!(
            f,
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
        )?;
    }
    Ok(())
}

/// Validates CLI numeric ranges and flag combinations before touching GPU resources.
pub fn validate_cli_args(args: &CliArgs) -> Result<()> {
    if !args.aoa.is_finite() || !(-90.0..=90.0).contains(&args.aoa) {
        bail!(
            "--aoa must be finite and within [-90, 90], got {}",
            args.aoa
        );
    }
    if !args.speed.is_finite() || args.speed <= 0.0 || args.speed > 300.0 {
        bail!("--speed must be within (0, 300] m/s, got {}", args.speed);
    }
    if let Some(re) = args.re {
        if !re.is_finite() || re < 1.0 || re > 1.0e8 {
            bail!("--re must be within [1, 1e8], got {re}");
        }
    }
    if !args.q_threshold.is_finite() || args.q_threshold < 0.0 {
        bail!(
            "--q-threshold must be finite and non-negative, got {}",
            args.q_threshold
        );
    }
    if !args.q_opacity.is_finite() || !(0.0..=1.0).contains(&args.q_opacity) {
        bail!("--q-opacity must be within [0, 1], got {}", args.q_opacity);
    }
    if !args.fan_pwm.is_finite() || !(20.0..=100.0).contains(&args.fan_pwm) {
        bail!(
            "--fan-pwm must be finite and within [20, 100], got {}",
            args.fan_pwm
        );
    }
    if let Some(l_phys) = args.l_phys {
        if !l_phys.is_finite() || l_phys <= 1.0e-4 || l_phys > 500.0 {
            bail!("--l-phys must be finite and within (1e-4, 500] m, got {l_phys}");
        }
    }
    if let Some(cfm) = args.fan_cfm {
        if !cfm.is_finite() || cfm <= 0.0 || cfm > 50_000.0 {
            bail!("--fan-cfm must be within (0, 50000], got {cfm}");
        }
    }
    if let Some(pa) = args.fan_pa {
        if !pa.is_finite() || pa <= 0.0 || pa > 50_000.0 {
            bail!("--fan-pa must be within (0, 50000], got {pa}");
        }
    }
    if let Some(diam_mm) = args.fan_diameter_mm {
        if !diam_mm.is_finite() || !(5.0..=1000.0).contains(&diam_mm) {
            bail!("--fan-diameter-mm must be finite and within [5, 1000] mm, got {diam_mm}");
        }
    }
    if let Some(ys) = args.y_slice {
        if !ys.is_finite() || !(0.0..=1.0).contains(&ys) {
            bail!("--y-slice must be within [0, 1], got {ys}");
        }
    }
    if let Some(cy) = args.cut_y {
        if !cy.is_finite() || !(0.0..=1.0).contains(&cy) {
            bail!("--cut-y must be within [0, 1], got {cy}");
        }
    }
    if !args.extrude.is_finite() || args.extrude <= 0.0 || args.extrude > 100.0 {
        bail!("--extrude must be within (0, 100] m, got {}", args.extrude);
    }
    if let Some(alt) = args.altitude_km {
        if !alt.is_finite() || !(0.0..=1500.0).contains(&alt) {
            bail!("--altitude-km must be finite and within [0, 1500] km, got {alt}");
        }
    }
    if let Some(fluid_code) = &args.fluid {
        if FluidPreset::from_code(fluid_code).is_none() {
            bail!(
                "Unknown --fluid `{fluid_code}` (supported: air, water, water-glycol, dielectric-oil, helium, argon, mars-co2, methane, custom)"
            );
        }
    }
    if let Some(rho) = args.density {
        if !rho.is_finite() || rho <= 0.0 || rho > 50_000.0 {
            bail!("--density must be finite and within (0, 50000] kg/m^3, got {rho}");
        }
    }
    if let Some(mdot) = args.mass_flow {
        if !mdot.is_finite() || mdot <= 0.0 || mdot > 10_000.0 {
            bail!("--mass-flow must be finite and within (0, 10000] kg/s, got {mdot}");
        }
    }
    for &xp in &args.flux_plane {
        if !xp.is_finite() || xp <= 0.0 || xp >= 1.0 {
            bail!("--flux-plane must be finite and strictly within (0, 1), got {xp}");
        }
    }
    let custom_sources = [
        args.stl.is_some(),
        args.obj.is_some(),
        args.threemf.is_some(),
        args.dxf.is_some(),
        args.svg.is_some(),
        args.project.is_some(),
    ]
    .into_iter()
    .filter(|&b| b)
    .count();
    if custom_sources > 1 {
        bail!("Specify only one of --stl, --obj, --3mf, --dxf, --svg, or --project");
    }
    if args.mode_2d
        && (args.stl.is_some()
            || args.obj.is_some()
            || args.threemf.is_some()
            || args.project.is_some())
    {
        bail!(
            "--2d mode supports the default cylinder or --dxf / --svg, not --stl / --obj / --3mf / --project"
        );
    }
    if args.frame_every == 0 {
        bail!("--frame-every must be >= 1, got {}", args.frame_every);
    }
    if !(1..=50).contains(&args.frame_fps) {
        bail!("--frame-fps must be within [1, 50], got {}", args.frame_fps);
    }
    if !(160..=3840).contains(&args.frame_width) {
        bail!(
            "--frame-width must be within [160, 3840], got {}",
            args.frame_width
        );
    }
    if !(90..=2160).contains(&args.frame_height) {
        bail!(
            "--frame-height must be within [90, 2160], got {}",
            args.frame_height
        );
    }
    if let Some(raw_lang) = &args.lang {
        if !is_supported_locale(raw_lang) {
            bail!(
                "Unsupported --lang `{raw_lang}`. Supported: {}",
                SUPPORTED_LOCALE_CODES.join(", ")
            );
        }
    }
    if !args.t_ref.is_finite() || !(173.0..=1273.0).contains(&args.t_ref) {
        bail!(
            "--t-ref must be finite and within [173, 1273] K, got {}",
            args.t_ref
        );
    }
    if let Some(tw) = args.t_wall {
        if !tw.is_finite() || !(173.0..=1273.0).contains(&tw) {
            bail!("--t-wall must be finite and within [173, 1273] K, got {tw}");
        }
    }
    if let Some(qw) = args.q_wall {
        if !qw.is_finite() || qw.abs() > 1.0e8 {
            bail!("--q-wall must be finite and within [-1e8, 1e8] W/m², got {qw}");
        }
    }
    if let Some(raw_g) = &args.gravity {
        let comps: Vec<&str> = raw_g.split(',').map(str::trim).collect();
        if comps.len() != 3 {
            bail!("--gravity expects 3 comma-separated floats `gx,gy,gz`, got `{raw_g}`");
        }
        for c in comps {
            let v: f64 = c
                .parse()
                .map_err(|_| anyhow::anyhow!("Invalid float `{c}` in --gravity `{raw_g}`"))?;
            if !v.is_finite() || v.abs() > 1000.0 {
                bail!("--gravity component `{v}` out of finite range [-1000, 1000] m/s²");
            }
        }
    }
    let _ = resolve_active_modules(args.profile, args.modules.as_deref())?;
    Ok(())
}

pub fn run_cli(args: CliArgs) -> Result<()> {
    validate_cli_args(&args)?;

    if args.validate {
        let passed = crate::validation::run_validation_suite()?;
        if !passed {
            bail!("One or more scientific validation benchmarks failed (see docs/VALIDATION.md)");
        }
        return Ok(());
    }

    if args.physics_audit {
        return crate::physics_audit::run_physics_audit();
    }

    if args.bench {
        return crate::validation::run_gpu_benchmark();
    }

    if let Some(ref batch_path) = args.batch {
        let _ = crate::rpc_batch::run_batch_file(batch_path)?;
        return Ok(());
    }

    if let Some(ref bind_addr) = args.serve_rpc {
        return crate::rpc_batch::serve_rpc_worker(bind_addr, None);
    }

    if args.export_assets {
        let dir = PathBuf::from("assets");
        export_sample_assets(&dir)?;
        println!("Exported sample STL assets to {}", dir.display());
        if !args.demo_2d
            && args.screenshot.is_none()
            && args.record_dir.is_none()
            && args.record_gif.is_none()
            && args.csv.is_none()
        {
            return Ok(());
        }
    }

    if args.demo_2d || args.mode_2d {
        return run_2d_demo(&args);
    }

    run_3d_headless(&args)
}

fn run_2d_demo(args: &CliArgs) -> Result<()> {
    let gpu = GpuContext::new_headless_blocking()?;
    let cfg = Lbm2dConfig {
        reynolds: args.re.unwrap_or(160.0),
        ..Default::default()
    };
    let mut solver = Lbm2dSolver::new(gpu.clone(), cfg.clone())?;
    if let Some(vec_path) = args.dxf.as_ref().or(args.svg.as_ref()) {
        let vec2d = load_vector2d_file(vec_path)?;
        let (mask, char_len) = vec2d.rasterize_2d(cfg.nx, cfg.ny, args.aoa, 0.36, 0.28);
        solver.set_obstacle_mask(&mask, Some(char_len))?;
    }
    solver.step_batch(args.steps, true)?;
    let stats = solver.read_stats()?;

    println!(
        "2D_DEMO steps={} mlups={:.2} mass={:.2} drift_pct={:.4} bad_cells={} vram_mib={:.2}",
        stats.step,
        stats.mlups,
        stats.total_mass,
        stats.mass_drift_pct,
        stats.bad_cells,
        stats.vram_bytes as f64 / (1024.0 * 1024.0)
    );

    if stats.bad_cells > 0 {
        bail!(
            "2D simulation produced {} NaN/Inf/invalid cells",
            stats.bad_cells
        );
    }

    if let Some(path) = &args.screenshot {
        let target = OffscreenTarget::new(&gpu.device, cfg.nx * 3, cfg.ny * 3);
        let mut vis = Vis2dRenderer::new(&gpu.device, target.color_format);
        vis.bind_solver(&gpu.device, &solver);
        let mode = match args.vis {
            Vis2dCliMode::Vorticity => Vis2dMode::Vorticity,
            Vis2dCliMode::Velocity => Vis2dMode::Velocity,
        };
        let mut encoder = gpu
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("demo-2d-screenshot"),
            });
        vis.render(
            &gpu.queue,
            &mut encoder,
            &target.color_view,
            &solver,
            mode,
            None,
        );
        gpu.queue.submit(Some(encoder.finish()));
        target.save_png_blocking(&gpu, path)?;
        println!("Saved screenshot to {}", path.display());
    }
    Ok(())
}

fn load_cli_mesh(args: &CliArgs) -> Result<Mesh> {
    if let Some(path) = &args.stl {
        return Ok(load_mesh_file(path)?);
    }
    if let Some(path) = &args.obj {
        return Ok(load_mesh_file(path)?);
    }
    if let Some(path) = args.dxf.as_ref().or(args.svg.as_ref()) {
        let vec2d = load_vector2d_file(path)?;
        return Ok(vec2d.extrude_to_mesh(args.extrude)?);
    }
    Ok(GeometryPreset::from(args.preset).build_mesh())
}

fn default_custom_fan_shape(args: &CliArgs, preset_opt: Option<GeometryPreset>) -> FanShape {
    if let Some(d_mm) = args.fan_diameter_mm {
        return FanShape::AxialCircle {
            diameter_mm: d_mm.clamp(5.0, 1000.0),
            hub_ratio: 0.35,
        };
    }
    match preset_opt {
        Some(GeometryPreset::PrinterDuct5015) => find_fan_preset("5015")
            .map(|s| s.shape)
            .unwrap_or(FanShape::RadialBlower {
                width_mm: 20.0,
                height_mm: 15.0,
            }),
        Some(GeometryPreset::ServerChassis2U) => find_fan_preset("8038")
            .map(|s| s.shape)
            .unwrap_or(FanShape::AxialCircle {
                diameter_mm: 80.0,
                hub_ratio: 0.42,
            }),
        _ => FanShape::AxialCircle {
            diameter_mm: 80.0,
            hub_ratio: 0.35,
        },
    }
}

fn resolve_cli_fan(args: &CliArgs, preset_opt: Option<GeometryPreset>) -> Result<Option<FanSpec>> {
    let custom_shape = default_custom_fan_shape(args, preset_opt);
    let mut base = match args.fan.as_deref() {
        Some(raw) => {
            let clean = raw.trim();
            if clean.eq_ignore_ascii_case("custom") {
                Some(FanSpec::custom(
                    "Custom Fan",
                    custom_shape,
                    args.fan_cfm.unwrap_or(45.0),
                    args.fan_pa.unwrap_or(140.0),
                    0.12,
                ))
            } else {
                let spec = find_fan_preset(clean).ok_or_else(|| {
                    anyhow::anyhow!(
                        "Unknown fan preset `{clean}` (try e.g. 5015, 8038, ws7040, 12025-sp, 4028, custom)"
                    )
                })?;
                Some(spec)
            }
        }
        None => {
            if args.fan_cfm.is_some() || args.fan_pa.is_some() || args.fan_diameter_mm.is_some() {
                Some(FanSpec::custom(
                    "Custom Fan",
                    custom_shape,
                    args.fan_cfm.unwrap_or(45.0),
                    args.fan_pa.unwrap_or(140.0),
                    0.12,
                ))
            } else {
                None
            }
        }
    };
    if let Some(ref mut spec) = base {
        if let Some(cfm) = args.fan_cfm {
            spec.q_max_cfm = cfm.clamp(0.05, 50_000.0);
        }
        if let Some(pa) = args.fan_pa {
            spec.p_max_pa = pa.clamp(1.0, 50_000.0);
        }
        if let Some(d_mm) = args.fan_diameter_mm {
            let clean_d = d_mm.clamp(5.0, 1000.0);
            let hub_ratio = match spec.shape {
                FanShape::AxialCircle { hub_ratio, .. } => hub_ratio,
                FanShape::RadialBlower { .. } => 0.35,
            };
            spec.shape = FanShape::AxialCircle {
                diameter_mm: clean_d,
                hub_ratio,
            };
            spec.dims_mm = [clean_d, clean_d, spec.dims_mm[2]];
        }
    }
    Ok(base)
}

#[cfg(feature = "internal")]
fn apply_internal_project_overrides(
    setup: &mut galecfd_internal::InternalPresetSetup,
    proj: &ProjectFile,
) {
    setup.internal_flow.ports = proj.ports.clone();
    if proj.u_phys.is_finite() && proj.u_phys > 0.0 {
        setup.u_phys = proj.u_phys;
    }
    if proj.u_lb.is_finite() && proj.u_lb > 0.0 {
        setup.u_lb = proj.u_lb;
    }
}

#[derive(Clone, Copy, Debug, Default)]
struct ScreenshotInternalHints {
    preset: Option<GeometryPreset>,
    default_cutaway_z: bool,
    default_cutaway_y: Option<f32>,
    default_y_slice: Option<f32>,
    clip_box: ClipBox,
}

fn resolve_cli_fluid(args: &CliArgs) -> Result<FluidSpec> {
    let preset = match args.fluid.as_deref() {
        Some(raw) => FluidPreset::from_code(raw).ok_or_else(|| {
            anyhow::anyhow!(
                "Unknown --fluid `{raw}` (supported: air, water, water-glycol, dielectric-oil, helium, argon, mars-co2, methane, custom)"
            )
        })?,
        None => FluidPreset::AirAtmosphere,
    };
    let alt_km = args.altitude_km.unwrap_or(0.0);
    let mut fluid = FluidSpec::from_preset(
        preset,
        alt_km,
        SolarActivity::from(args.solar_activity),
        20.0,
    );
    if let Some(rho) = args.density {
        fluid.density_kg_m3 = rho;
    }
    Ok(fluid)
}

fn format_rho_value(rho: f64) -> String {
    FluidSpec::format_density_kg_m3(rho)
}

fn collect_physics_warnings(
    cfg: &Lbm3dConfig,
    ma_eff: f64,
    external_blockage_pct: Option<f64>,
    liquid_rho_extrema: Option<(f32, f32)>,
    mass_drift_pct: f64,
) -> Vec<String> {
    let mut warnings = Vec::new();
    let l_ref = f64::from(cfg.l_phys.max(1.0e-5));
    let kn = cfg.fluid.knudsen_number(l_ref);
    let regime = cfg.fluid.flow_regime(l_ref);
    let tau_0 = cfg.tau_0();

    if ma_eff > 0.30 {
        warnings.push(format!(
            "High Mach number Ma={ma_eff:.4} > 0.30 exceeds the isothermal weakly-compressible LBM regime (a={:.2} m/s); compressibility and shock/thermal effects are not modeled.",
            cfg.fluid.speed_of_sound_ms
        ));
    }
    if !matches!(regime, FlowRegime::Continuum) || tau_0 >= 4.99 {
        warnings.push(format!(
            "Continuum Navier-Stokes/LBM validity limit exceeded: regime=\"{}\" (Kn={kn:.3e}), tau_0={tau_0:.3}; rarefied DSMC/free-molecular physics is not modeled.",
            regime.label()
        ));
    }
    if let Some(bp) = external_blockage_pct {
        if bp > 7.5 {
            warnings.push(format!(
                "Tunnel blockage {bp:.2}% > 7.5% exceeds unconfined freestream limits; domain walls accelerate bypass flow and bias Cd/Cl."
            ));
        }
    }
    if cfg.fluid.is_liquid {
        let field_dev_pct = liquid_rho_extrema
            .map(|(lo, hi)| (f64::from(lo) - 1.0).abs().max((f64::from(hi) - 1.0).abs()) * 100.0);
        let max_dev_pct = field_dev_pct.map_or(mass_drift_pct, |d| d.max(mass_drift_pct));
        if max_dev_pct > 5.0 {
            let field_detail = liquid_rho_extrema.map_or_else(String::new, |(lo, hi)| {
                format!("rho_lb in [{lo:.4}, {hi:.4}], ")
            });
            warnings.push(format!(
                "Liquid fluid \"{}\" exceeds +/-5% weakly-compressible LBM density bound ({field_detail}mass_drift={mass_drift_pct:.2}%, max_dev={max_dev_pct:.2}%); reduce u_lb/dP — cavitation and liquid compressibility are not modeled.",
                cfg.fluid.name
            ));
        }
    }
    warnings
}

fn merge_rho_extrema(a: Option<(f32, f32)>, b: Option<(f32, f32)>) -> Option<(f32, f32)> {
    match (a, b) {
        (Some((la, ha)), Some((lb, hb))) => Some((la.min(lb), ha.max(hb))),
        (Some(x), None) | (None, Some(x)) => Some(x),
        (None, None) => None,
    }
}

fn emit_physics_warnings(
    cfg: &Lbm3dConfig,
    last_sample: &ForceSample,
    external_blockage_pct: Option<f64>,
    liquid_rho_extrema: Option<(f32, f32)>,
) {
    let ma = f64::from(cfg.u_phys) / cfg.fluid.speed_of_sound_ms.max(1.0e-6);
    let ma_eff = ma.max(last_sample.mach);
    for w in collect_physics_warnings(
        cfg,
        ma_eff,
        external_blockage_pct,
        liquid_rho_extrema,
        last_sample.mass_drift_pct,
    ) {
        eprintln!("PHYSICS_WARNING: {w}");
    }
}

fn report_cli_fluid_and_probes(
    gpu: &GpuContext,
    solver: &Lbm3dSolver,
    last_sample: &ForceSample,
    flux_planes: &[FluxPlaneSpec],
) -> Result<()> {
    let cfg = solver.config();
    let l_ref = f64::from(cfg.l_phys.max(1.0e-5));
    let kn = cfg.fluid.knudsen_number(l_ref);
    let regime = cfg.fluid.flow_regime(l_ref);
    let ma = f64::from(cfg.u_phys) / cfg.fluid.speed_of_sound_ms.max(1.0e-6);
    println!(
        "FLUID name=\"{}\" rho={} mu={:.3e} a={:.2} Kn={:.3e} regime=\"{}\" Ma={:.4} L_phys={:.4} Re={:.0}",
        cfg.fluid.name,
        format_rho_value(cfg.fluid.density_kg_m3),
        cfg.fluid.dynamic_viscosity_pa_s,
        cfg.fluid.speed_of_sound_ms,
        kn,
        regime.label(),
        ma.max(last_sample.mach),
        cfg.l_phys,
        cfg.effective_reynolds(),
    );
    if !flux_planes.is_empty() {
        let mut eval = ProbeEvaluator::new(gpu);
        let req = ProbeEvalRequest {
            point: None,
            rake: None,
            flux_planes: flux_planes.to_vec(),
        };
        let res = eval.eval_batch_blocking(solver, &req)?;
        for (spec, read) in flux_planes.iter().zip(res.flux_planes.iter()) {
            println!(
                "FLUX_PLANE name=\"{}\" x_norm={:.3} Q_cfm={:.3} m_dot_kg_s={:.6} v_n_ms={:.3} P0_pa={:.2} area_m2={:.6}",
                spec.name,
                spec.center_norm[0],
                read.volumetric_flow_cfm,
                read.mass_flow_kg_s,
                read.mean_normal_vel_ms,
                read.total_pressure_pa,
                read.open_area_m2,
            );
        }
    }
    Ok(())
}

fn build_headless_scene_setup(
    args: &CliArgs,
    cfg: &Lbm3dConfig,
    is_ground_vehicle: bool,
    hints: ScreenshotInternalHints,
) -> (OrbitCamera, SceneOptions) {
    let camera = match args.camera {
        CameraCli::Iso if matches!(hints.preset, Some(GeometryPreset::PrinterDuct5015)) => {
            OrbitCamera {
                target: Vec3::new(-0.12, 0.01, 0.0),
                yaw: 0.34,
                pitch: 0.24,
                distance: 1.32,
                ..Default::default()
            }
        }
        CameraCli::Iso if matches!(hints.preset, Some(GeometryPreset::ServerChassis2U)) => {
            OrbitCamera {
                target: Vec3::new(0.0, -0.02, 0.0),
                yaw: 0.54,
                pitch: 0.62,
                distance: 1.92,
                ..Default::default()
            }
        }
        CameraCli::Iso if is_ground_vehicle => OrbitCamera {
            target: Vec3::new(-0.14, -0.16, 0.0),
            distance: 1.42,
            ..Default::default()
        },
        CameraCli::Iso => OrbitCamera::default(),
        CameraCli::Side => OrbitCamera {
            target: Vec3::new(-0.18, 0.0, 0.0),
            yaw: 0.0,
            pitch: 0.0,
            distance: 1.48,
            ..Default::default()
        },
        CameraCli::Cutaway => OrbitCamera {
            target: Vec3::new(-0.22, 0.0, 0.0),
            yaw: 0.34,
            pitch: 0.20,
            distance: 1.38,
            ..Default::default()
        },
        CameraCli::Wing3d => OrbitCamera {
            target: Vec3::new(-0.12, -0.01, 0.0),
            yaw: 0.68,
            pitch: 0.38,
            distance: 1.38,
            ..Default::default()
        },
    };

    let scalar_mode = match args.vis_mode {
        Vis3dScalarCli::Velocity => SliceScalarMode::Velocity,
        Vis3dScalarCli::Cp => SliceScalarMode::PressureCp,
        Vis3dScalarCli::Vorticity => SliceScalarMode::Vorticity,
        Vis3dScalarCli::Scalar => SliceScalarMode::PassiveScalar,
    };
    let colormap = match args.colormap {
        ColormapCli::Turbo => Colormap::Turbo,
        ColormapCli::Viridis => Colormap::Viridis,
        ColormapCli::Coolwarm => Colormap::Coolwarm,
    };
    let surface_mode = match args.surface {
        SurfaceCli::Cp => MeshSurfaceMode::SurfaceCp,
        SurfaceCli::Shaded => MeshSurfaceMode::Shaded,
    };
    let default_emitter = if cfg.simulation_mode == SimulationMode::InternalFlow {
        EmitterMode::FanPorts
    } else {
        EmitterMode::FocusBox
    };
    let emitter = match args.emitter {
        Some(EmitterCli::Focus) => EmitterMode::FocusBox,
        Some(EmitterCli::Rake) => EmitterMode::VerticalRake,
        Some(EmitterCli::Grid) => EmitterMode::GridArray,
        Some(EmitterCli::FanPorts) => EmitterMode::FanPorts,
        None => default_emitter,
    };
    let y_frac_opt = args.y_slice.or(hints.default_y_slice);
    let cutaway_y_frac = args.cut_y.or(hints.default_cutaway_y);
    let cutaway_z = args.cutaway
        || matches!(args.camera, CameraCli::Side | CameraCli::Cutaway)
        || hints.default_cutaway_z;

    let options = SceneOptions {
        show_mesh: true,
        show_wireframe: true,
        cutaway_at_z_slice: cutaway_z,
        cutaway_y_frac,
        surface_mode,
        slices: SliceSettings {
            z_enabled: args.z_slice,
            z_frac: 0.5,
            y_enabled: y_frac_opt.is_some(),
            y_frac: y_frac_opt.unwrap_or(0.5),
            scalar_mode,
            colormap,
            opacity: 0.90,
            ..Default::default()
        },
        particles: ParticleSettings {
            enabled: args.streamlines,
            emitter,
            color_mode: ParticleColorMode::Velocity,
            trail_scale: 2.8,
            opacity: 0.45,
            dt_adv: 1.35,
        },
        q_criterion: QCriterionSettings {
            enabled: args.q_criterion,
            threshold: args.q_threshold,
            opacity: args.q_opacity,
            color_mode: QCriterionColorMode::StreamwiseVorticity,
        },
        clip_box: hints.clip_box,
    };
    (camera, options)
}

struct HeadlessRecorder {
    dir: Option<PathBuf>,
    gif: Option<GifRecorder>,
    target: OffscreenTarget,
    scene: SceneRenderer,
    camera: OrbitCamera,
    options: SceneOptions,
    frame_idx: u32,
}

impl HeadlessRecorder {
    #[allow(clippy::too_many_arguments)]
    fn new(
        args: &CliArgs,
        gpu: &GpuContext,
        solver: &Lbm3dSolver,
        mesh: &Mesh,
        is_ground_vehicle: bool,
        hints: ScreenshotInternalHints,
        width: u32,
        height: u32,
        dir: Option<&Path>,
        gif_path: Option<&Path>,
        gif_fps: u32,
    ) -> Result<Self> {
        if let Some(d) = dir {
            std::fs::create_dir_all(d)?;
        }
        let gif = match gif_path {
            Some(path) => Some(GifRecorder::create(path, width, height, gif_fps)?),
            None => None,
        };
        let cfg = solver.config();
        let target = OffscreenTarget::new(&gpu.device, width, height);
        let particle_count = if (cfg.nx * cfg.ny * cfg.nz) <= 600_000 {
            64_000
        } else {
            200_000
        };
        let mut scene = SceneRenderer::new(
            &gpu.device,
            target.color_format,
            width,
            height,
            particle_count,
        );
        scene.bind_scene(&gpu.device, &gpu.queue, solver, mesh);
        if solver.passive_scalar_enabled() {
            scene.rebind_scalar(&gpu.device, solver);
        }
        let (camera, options) =
            build_headless_scene_setup(args, solver.config(), is_ground_vehicle, hints);
        Ok(Self {
            dir: dir.map(Path::to_path_buf),
            gif,
            target,
            scene,
            camera,
            options,
            frame_idx: 0,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn new_octree(
        args: &CliArgs,
        gpu: &GpuContext,
        octree: &SparseOctreeSolver,
        base_mesh: &Mesh,
        is_ground_vehicle: bool,
        hints: ScreenshotInternalHints,
        width: u32,
        height: u32,
        dir: Option<&Path>,
        gif_path: Option<&Path>,
        gif_fps: u32,
    ) -> Result<Self> {
        if let Some(d) = dir {
            std::fs::create_dir_all(d)?;
        }
        let gif = match gif_path {
            Some(path) => Some(GifRecorder::create(path, width, height, gif_fps)?),
            None => None,
        };
        let vis = octree.vis_dims();
        let target = OffscreenTarget::new(&gpu.device, width, height);
        let particle_count = if (vis[0] * vis[1] * vis[2]) <= 600_000 {
            64_000
        } else {
            200_000
        };
        let mut scene = SceneRenderer::new(
            &gpu.device,
            target.color_format,
            width,
            height,
            particle_count,
        );
        scene.bind_octree_scene(&gpu.device, &gpu.queue, octree, base_mesh);
        let (camera, options) =
            build_headless_scene_setup(args, octree.level(0).config(), is_ground_vehicle, hints);
        Ok(Self {
            dir: dir.map(Path::to_path_buf),
            gif,
            target,
            scene,
            camera,
            options,
            frame_idx: 0,
        })
    }

    fn render_rgba_view(
        &mut self,
        gpu: &GpuContext,
        view: RenderFieldView<'_>,
        particle_substeps: u32,
    ) -> Result<Vec<u8>> {
        if self.options.particles.enabled && particle_substeps > 0 {
            let mut adv_enc = gpu
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("advect-streamlines"),
                });
            self.scene.advect_particles_view(
                &gpu.queue,
                &mut adv_enc,
                view,
                &self.options,
                particle_substeps,
            );
            gpu.queue.submit(Some(adv_enc.finish()));
        }

        let mut encoder = gpu
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("screenshot-3d"),
            });
        self.scene.render_view(
            &gpu.queue,
            &mut encoder,
            RenderTarget {
                view: &self.target.color_view,
                viewport: None,
            },
            view,
            &self.camera,
            &self.options,
        );
        gpu.queue.submit(Some(encoder.finish()));
        Ok(self.target.read_rgba_blocking(gpu)?)
    }

    fn render_rgba(
        &mut self,
        gpu: &GpuContext,
        solver: &Lbm3dSolver,
        particle_substeps: u32,
    ) -> Result<Vec<u8>> {
        self.render_rgba_view(gpu, RenderFieldView::from_lbm(solver), particle_substeps)
    }

    fn render_octree_to_path(
        &mut self,
        gpu: &GpuContext,
        octree: &SparseOctreeSolver,
        particle_substeps: u32,
        path: &Path,
    ) -> Result<()> {
        let rgba =
            self.render_rgba_view(gpu, RenderFieldView::from_octree(octree), particle_substeps)?;
        save_rgba_png(path, self.target.width, self.target.height, &rgba)?;
        Ok(())
    }

    fn capture_octree_frame(
        &mut self,
        gpu: &GpuContext,
        octree: &SparseOctreeSolver,
        particle_substeps: u32,
    ) -> Result<()> {
        let mut rgba =
            self.render_rgba_view(gpu, RenderFieldView::from_octree(octree), particle_substeps)?;
        if let Some(dir) = &self.dir {
            let path = dir.join(format!("frame_{:04}.png", self.frame_idx));
            save_rgba_png(&path, self.target.width, self.target.height, &rgba)?;
            self.frame_idx += 1;
        }
        if let Some(gif) = self.gif.as_mut() {
            gif.push_rgba_frame(&mut rgba)?;
        }
        Ok(())
    }

    fn render_to_path(
        &mut self,
        gpu: &GpuContext,
        solver: &Lbm3dSolver,
        particle_substeps: u32,
        path: &Path,
    ) -> Result<()> {
        let rgba = self.render_rgba(gpu, solver, particle_substeps)?;
        save_rgba_png(path, self.target.width, self.target.height, &rgba)?;
        Ok(())
    }

    fn capture_frame(
        &mut self,
        gpu: &GpuContext,
        solver: &Lbm3dSolver,
        particle_substeps: u32,
    ) -> Result<()> {
        let mut rgba = self.render_rgba(gpu, solver, particle_substeps)?;
        if let Some(dir) = &self.dir {
            let path = dir.join(format!("frame_{:04}.png", self.frame_idx));
            save_rgba_png(&path, self.target.width, self.target.height, &rgba)?;
            self.frame_idx += 1;
        }
        if let Some(gif) = self.gif.as_mut() {
            gif.push_rgba_frame(&mut rgba)?;
        }
        Ok(())
    }

    fn finish(self) -> Result<()> {
        if let Some(dir) = &self.dir {
            println!("Recorded {} frames to {}", self.frame_idx, dir.display());
        }
        if let Some(gif) = self.gif {
            let (path, frames) = gif.finish()?;
            println!("Recorded GIF ({frames} frames) to {}", path.display());
        }
        Ok(())
    }
}

fn render_headless_screenshot(
    args: &CliArgs,
    gpu: &GpuContext,
    solver: &Lbm3dSolver,
    mesh: &Mesh,
    is_ground_vehicle: bool,
    hints: ScreenshotInternalHints,
    path: &Path,
) -> Result<()> {
    let mut session = HeadlessRecorder::new(
        args,
        gpu,
        solver,
        mesh,
        is_ground_vehicle,
        hints,
        1600,
        900,
        None,
        None,
        15,
    )?;
    session.render_to_path(gpu, solver, 200, path)?;
    println!("Saved 3D screenshot to {}", path.display());
    Ok(())
}

fn maybe_init_recorder(
    args: &CliArgs,
    gpu: &GpuContext,
    solver: &Lbm3dSolver,
    mesh: &Mesh,
    is_ground_vehicle: bool,
    hints: ScreenshotInternalHints,
) -> Result<Option<HeadlessRecorder>> {
    if args.record_dir.is_none() && args.record_gif.is_none() {
        return Ok(None);
    }
    let mut rec = HeadlessRecorder::new(
        args,
        gpu,
        solver,
        mesh,
        is_ground_vehicle,
        hints,
        args.frame_width,
        args.frame_height,
        args.record_dir.as_deref(),
        args.record_gif.as_deref(),
        args.frame_fps,
    )?;
    rec.capture_frame(gpu, solver, 40)?;
    Ok(Some(rec))
}

fn run_3d_headless(args: &CliArgs) -> Result<()> {
    let active_modules = resolve_active_modules(args.profile, args.modules.as_deref())?;
    let gpu = GpuContext::new_headless_blocking()?;
    let project_opt = if let Some(path) = &args.project {
        let proj = ProjectFile::load_file(path).map_err(|e| anyhow::anyhow!("{e}"))?;
        let active_refs: Vec<&str> = active_modules.iter().map(String::as_str).collect();
        if args.strict_modules {
            proj.check_strict_modules(&active_refs).map_err(|missing| {
                anyhow::anyhow!(
                    "Project requires module(s) not enabled in current runtime: {}",
                    missing.join(", ")
                )
            })?;
        } else if let Err(missing) = proj.check_strict_modules(&active_refs) {
            log::warn!(
                "Project references inactive module(s) [{}] (continuing in non-strict mode; unknown module data preserved)",
                missing.join(", ")
            );
        }
        Some(proj)
    } else {
        None
    };

    let grid_preset = project_opt
        .as_ref()
        .map_or_else(|| GridPreset::from(args.grid), |p| p.grid_preset);

    let (nx, ny, nz) = grid_preset.dims();
    let geo_preset = GeometryPreset::from(args.preset);
    let preset_opt = if !args.has_custom_geometry() {
        Some(geo_preset)
    } else {
        None
    };
    let aoa_deg = project_opt.as_ref().map_or(args.aoa, |p| p.aoa_deg);
    let u_phys = project_opt.as_ref().map_or(args.speed, |p| p.u_phys);
    let l_phys_opt = args
        .l_phys
        .or_else(|| project_opt.as_ref().map(|p| p.l_phys));

    let sim_mode = args
        .mode
        .map(SimulationMode::from)
        .or_else(|| project_opt.as_ref().map(|p| p.sim_mode))
        .unwrap_or_else(|| {
            if preset_opt.is_some_and(|p| p.is_internal_preset()) {
                SimulationMode::InternalFlow
            } else {
                SimulationMode::ExternalTunnel
            }
        });
    let fan_override = resolve_cli_fan(args, preset_opt)?;

    let mut fluid = if let Some(ref p) = project_opt {
        if args.fluid.is_some() || args.altitude_km.is_some() {
            resolve_cli_fluid(args)?
        } else {
            let mut f = p.fluid.clone();
            if let Some(rho) = args.density {
                f.density_kg_m3 = rho;
            }
            f
        }
    } else {
        resolve_cli_fluid(args)?
    };
    let _ = &mut fluid;

    let mut porous_zones: Vec<PorousZone> = project_opt
        .as_ref()
        .map(|p| p.porous_zones.clone())
        .unwrap_or_default();
    let mut duct_bc: DuctBoundaryConfig = project_opt
        .as_ref()
        .map(|p| p.duct_bc.clone())
        .unwrap_or_default();
    if let Some(mdot) = args.mass_flow {
        duct_bc.inlet = DuctInletMode::MassFlow {
            mass_flow_kg_s: mdot,
        };
    }

    let mut passive_scalar: PassiveScalarConfig = project_opt
        .as_ref()
        .map(|p| p.passive_scalar)
        .unwrap_or_default();
    if matches!(args.vis_mode, Vis3dScalarCli::Scalar) {
        passive_scalar.enabled = true;
    }

    let flux_planes: Vec<FluxPlaneSpec> = if !args.flux_plane.is_empty() {
        args.flux_plane
            .iter()
            .map(|&x_norm| FluxPlaneSpec {
                name: format!("Plane x={x_norm:.2}"),
                center_norm: [x_norm, 0.5, 0.5],
                normal: [1.0, 0.0, 0.0],
                span_u: 1.0,
                span_v: 1.0,
            })
            .collect()
    } else {
        project_opt
            .as_ref()
            .map(|p| p.flux_planes.clone())
            .unwrap_or_default()
    };
    let clip_box = project_opt
        .as_ref()
        .map(|p| p.clip_box)
        .unwrap_or_else(ClipBox::default);

    let is_ground_vehicle = sim_mode == SimulationMode::ExternalTunnel
        && preset_opt.is_some_and(|p| {
            matches!(
                p,
                GeometryPreset::Ahmed25Stilts | GeometryPreset::Ahmed35Stilts
            )
        });
    let ground_mode = args
        .ground
        .map(GroundMode::from)
        .or_else(|| project_opt.as_ref().map(|p| p.ground_mode))
        .unwrap_or(if is_ground_vehicle {
            GroundMode::MovingBelt
        } else {
            GroundMode::FreeSlip
        });

    let vox_t0 = Instant::now();
    let mut scene_zone_bounds: Option<SceneZoneBounds> = None;
    let mut imported_extent_x_m: Option<f32> = None;
    let voxel = if let Some(ref proj) = project_opt {
        let tree = proj.into_scene_tree();
        let transform_cfg = if sim_mode == SimulationMode::InternalFlow {
            #[cfg(feature = "internal")]
            {
                galecfd_internal::build_internal_transform(None, nx, ny, nz, aoa_deg)
            }
            #[cfg(not(feature = "internal"))]
            {
                bail!("InternalFlow simulation requires the `internal` module feature (rebuild with `--features internal`)")
            }
        } else {
            TransformConfig {
                pitch_aoa_deg: aoa_deg,
                ..Default::default()
            }
        };
        let build = tree.build_voxel_grid(nx, ny, nz, Some(&transform_cfg));
        let zb = build.zone_bounds();
        zb.apply_to_zones(nx, ny, nz, &mut duct_bc, &mut porous_zones, &mut []);
        scene_zone_bounds = Some(zb);
        build.grid
    } else if let Some(path) = &args.threemf {
        let parts = load_3mf_file(path)?;
        let (mut min_x, mut max_x) = (f32::INFINITY, f32::NEG_INFINITY);
        for part in &parts {
            min_x = min_x.min(part.mesh.bounds_min[0]);
            max_x = max_x.max(part.mesh.bounds_max[0]);
        }
        if min_x.is_finite() && max_x.is_finite() && max_x > min_x {
            imported_extent_x_m = Some(max_x - min_x);
        }
        let mut tree = SceneTree::default();
        tree.add_3mf_parts(parts);
        let transform_cfg = if sim_mode == SimulationMode::InternalFlow {
            #[cfg(feature = "internal")]
            {
                galecfd_internal::build_internal_transform(None, nx, ny, nz, aoa_deg)
            }
            #[cfg(not(feature = "internal"))]
            {
                bail!("InternalFlow simulation requires the `internal` module feature (rebuild with `--features internal`)")
            }
        } else {
            TransformConfig {
                pitch_aoa_deg: aoa_deg,
                ..Default::default()
            }
        };
        let build = tree.build_voxel_grid(nx, ny, nz, Some(&transform_cfg));
        let zb = build.zone_bounds();
        zb.apply_to_zones(nx, ny, nz, &mut duct_bc, &mut porous_zones, &mut []);
        scene_zone_bounds = Some(zb);
        build.grid
    } else {
        let mesh = load_cli_mesh(args)?;
        if args.stl.is_some() || args.obj.is_some() {
            imported_extent_x_m = Some(mesh.extent().x);
        }
        let transform_cfg = if sim_mode == SimulationMode::InternalFlow {
            #[cfg(feature = "internal")]
            {
                galecfd_internal::build_internal_transform(preset_opt, nx, ny, nz, aoa_deg)
            }
            #[cfg(not(feature = "internal"))]
            {
                bail!("InternalFlow simulation requires the `internal` module feature (rebuild with `--features internal`)")
            }
        } else if is_ground_vehicle {
            let l_lb = (nx as f32 * 0.36).min(ny as f32 * 0.78);
            let scale = l_lb / mesh.extent().x.max(1.0e-6);
            let y_off = if matches!(ground_mode, GroundMode::FreeSlip) {
                1.0
            } else {
                -0.5
            };
            let cy = y_off + 0.5 * mesh.extent().y * scale;
            TransformConfig {
                pitch_aoa_deg: aoa_deg,
                target_length_lb: Some(l_lb),
                center_lb: Some([nx as f32 * 0.32, cy, (nz as f32 - 1.0) * 0.5]),
                ..Default::default()
            }
        } else {
            TransformConfig {
                pitch_aoa_deg: aoa_deg,
                ..Default::default()
            }
        };
        voxelize_mesh(&mesh, nx, ny, nz, &transform_cfg)
    };
    let vox_ms = vox_t0.elapsed().as_secs_f64() * 1000.0;

    let area_mode = match args.area_mode {
        Some(AreaCli::Frontal) => AreaMode::Frontal,
        Some(AreaCli::Planform) => AreaMode::Planform,
        None => {
            if !args.has_custom_geometry() && geo_preset.is_wing_planform() {
                AreaMode::Planform
            } else {
                AreaMode::Frontal
            }
        }
    };

    for w in &voxel.warnings {
        eprintln!("GEO_WARNING: {w}");
    }
    if sim_mode == SimulationMode::ExternalTunnel && args.l_phys.is_none() && project_opt.is_none()
    {
        if let Some(ext_x) = imported_extent_x_m {
            let default_l = Lbm3dConfig::default().l_phys;
            if ext_x.is_finite() && ext_x > 1.0e-5 && ((ext_x - default_l).abs() / default_l) > 0.20
            {
                eprintln!(
                    "SCALE_WARNING: Imported geometry X-extent is {ext_x:.4} m (>20% from default l_phys={default_l:.4} m); aerodynamic forces and Re use l_phys={default_l:.4} m. Pass --l-phys {ext_x:.4} to match geometry scale."
                );
            }
        }
    }

    let precision = StoragePrecision::F32;
    let turbulence = project_opt
        .as_ref()
        .map_or_else(|| TurbulenceModel::from(args.turbulence), |p| p.turbulence);
    let use_octree = args.octree && sim_mode != SimulationMode::InternalFlow;
    let use_nested = !use_octree && args.nested && sim_mode != SimulationMode::InternalFlow;

    if sim_mode == SimulationMode::InternalFlow {
        #[cfg(not(feature = "internal"))]
        {
            let _ = (&fan_override, &scene_zone_bounds, vox_ms);
            bail!("InternalFlow simulation requires the `internal` module feature (rebuild with `--features internal`)");
        }
        #[cfg(feature = "internal")]
        {
            let mut setup = galecfd_internal::build_internal_flow_setup(
                preset_opt,
                &voxel,
                fan_override,
                args.fan_pwm,
                args.fan_axis.map(FlowAxis::from),
                None,
            );
            if let Some(ref proj) = project_opt {
                apply_internal_project_overrides(&mut setup, proj);
            }
            if let Some(ref zb) = scene_zone_bounds {
                zb.apply_to_ports(nx, ny, nz, &mut setup.internal_flow.ports);
            }
            let turb = if matches!(turbulence, TurbulenceModel::Auto) {
                TurbulenceModel::Wale
            } else {
                turbulence
            };
            let sim_cfg = Lbm3dConfig {
                nx,
                ny,
                nz,
                u_phys: setup.u_phys,
                l_phys: l_phys_opt.unwrap_or(setup.l_phys),
                u_lb: setup.u_lb,
                re_override: args.re,
                char_length_lb: voxel.char_length_lb as f32,
                frontal_area_lb: voxel.frontal_area_lb,
                planform_area_lb: voxel.planform_area_lb,
                turbulence: turb,
                precision,
                simulation_mode: SimulationMode::InternalFlow,
                internal_flow: setup.internal_flow,
                fluid,
                porous_zones,
                duct_bc,
                passive_scalar,
                ..Default::default()
            };
            let mut solver = Lbm3dSolver::new_from_voxel(gpu.clone(), sim_cfg, &voxel)?;
            let hints = ScreenshotInternalHints {
                preset: preset_opt,
                default_cutaway_z: setup.default_cutaway_z,
                default_cutaway_y: setup.default_cutaway_y,
                default_y_slice: setup.default_y_slice,
                clip_box,
            };
            let mut recorder =
                maybe_init_recorder(args, &gpu, &solver, &voxel.transformed_mesh, false, hints)?;
            let mut internal_samples: Vec<InternalFlowTelemetry> = Vec::new();
            let mut last_sample = ForceSample::default();
            let t0 = Instant::now();
            let chunk_size = if recorder.is_some() {
                args.frame_every.max(1)
            } else {
                15
            };
            let mut remaining = args.steps;
            while remaining > 0 {
                let chunk = remaining.min(chunk_size);
                let (s, telem) = solver.step_and_update_internal_flow(chunk)?;
                if s.bad_cells > 0 {
                    bail!(
                        "Internal 3D simulation produced {} NaN/Inf/invalid cells at step {}",
                        s.bad_cells,
                        s.step
                    );
                }
                last_sample = s;
                internal_samples.push(telem);
                if let Some(rec) = recorder.as_mut() {
                    rec.capture_frame(&gpu, &solver, 10)?;
                }
                remaining -= chunk;
            }
            if let Some(rec) = recorder {
                rec.finish()?;
            }
            let elapsed = t0.elapsed().as_secs_f64();
            let mlups = if args.steps > 0 && elapsed > 1.0e-9 {
                (nx as f64) * (ny as f64) * (nz as f64) * (args.steps as f64) / (elapsed * 1e6)
            } else {
                0.0
            };
            let last_t = internal_samples.last().copied().unwrap_or_default();
            println!(
            "INTERNAL_FLOW grid={}x{}x{} voxel_ms={:.1} steps={} mlups={:.2} Q_cfm={:.2} Q_m3h={:.2} Q_lpm={:.1} Q_pct={:.1} dP_pa={:.1} dP_mmh2o={:.2} v_exit={:.2} v_peak={:.2} Re_ch={:.0} drift_pct={:.4} bad_cells={} vram_mib={:.2}",
            nx,
            ny,
            nz,
            vox_ms,
            last_t.step,
            mlups,
            last_t.flow_cfm,
            last_t.flow_m3h,
            last_t.flow_lpm,
            last_t.flow_pct_qmax,
            last_t.delta_p_pa,
            last_t.delta_p_mmh2o,
            last_t.mean_exit_vel_ms,
            last_t.peak_exit_vel_ms,
            last_t.channel_re,
            last_sample.mass_drift_pct,
            last_sample.bad_cells,
            solver.vram_bytes() as f64 / (1024.0 * 1024.0)
        );
            if let Some(csv_path) = &args.csv {
                galecfd_internal::write_internal_telemetry_csv(csv_path, &internal_samples)?;
                println!("Saved internal telemetry CSV to {}", csv_path.display());
            }
            report_cli_fluid_and_probes(&gpu, &solver, &last_sample, &flux_planes)?;
            let liquid_extrema = if solver.config().fluid.is_liquid {
                solver.read_fluid_density_extrema(&voxel.sdf).ok().flatten()
            } else {
                None
            };
            emit_physics_warnings(solver.config(), &last_sample, None, liquid_extrema);
            if let Some(path) = &args.screenshot {
                render_headless_screenshot(
                    args,
                    &gpu,
                    &solver,
                    &voxel.transformed_mesh,
                    false,
                    ScreenshotInternalHints {
                        preset: preset_opt,
                        default_cutaway_z: setup.default_cutaway_z,
                        default_cutaway_y: setup.default_cutaway_y,
                        default_y_slice: setup.default_y_slice,
                        clip_box,
                    },
                    path,
                )?;
            }
            return Ok(());
        }
    }

    let ext_hints = ScreenshotInternalHints {
        clip_box,
        ..Default::default()
    };
    let mut samples = Vec::new();
    let t0 = Instant::now();
    let (vram_bytes, mlups, render_data, final_sample, final_cfg, liquid_extrema) = if use_octree {
        let l_phys_val = l_phys_opt.unwrap_or(Lbm3dConfig::default().l_phys);
        let est_re = args.re.map_or_else(
            || {
                (f64::from(u_phys) * f64::from(l_phys_val) / fluid.kinematic_viscosity_m2_s())
                    .max(1.0)
            },
            f64::from,
        );
        let vram_budget = gpu
            .limits
            .max_buffer_size
            .clamp(512 * 1024 * 1024, 2_500_000_000);
        let sim_cfg = Lbm3dConfig {
            nx,
            ny,
            nz,
            u_phys,
            l_phys: l_phys_val,
            re_override: args.re,
            char_length_lb: voxel.char_length_lb as f32,
            frontal_area_lb: voxel.frontal_area_lb,
            planform_area_lb: voxel.planform_area_lb,
            ground_mode,
            turbulence,
            precision: StoragePrecision::F32,
            area_mode,
            fluid,
            porous_zones,
            duct_bc,
            passive_scalar,
            ..Default::default()
        };
        let oct_cfg = AutoOctreeConfig {
            reynolds: est_re,
            vram_budget_bytes: vram_budget,
            max_levels: args.octree_levels,
            auto_wake_corridor: true,
            dynamic_amr_enabled: !args.no_dynamic_amr,
            ..Default::default()
        };
        let mut octree =
            SparseOctreeSolver::new_auto(gpu.clone(), sim_cfg, &voxel.transformed_mesh, oct_cfg)?;
        let sum = octree.summary();
        let finest_st = sum.per_level_stats.last().copied().unwrap_or_default();
        println!(
            "Auto-Octree: {} levels ({}x BL, virtual={}x{}x{}, bricks={}, vram={:.1} MiB vs dense={:.1} MiB [{:.1}x save], est y+~{:.1}, exact_n={}, baffles={}, dynamic_amr={})",
            sum.num_levels,
            sum.max_refinement_factor,
            sum.virtual_finest_dims[0],
            sum.virtual_finest_dims[1],
            sum.virtual_finest_dims[2],
            sum.total_active_bricks,
            sum.total_vram_bytes as f64 / (1024.0 * 1024.0),
            sum.dense_equiv_vram_bytes as f64 / (1024.0 * 1024.0),
            sum.vram_savings_ratio,
            sum.estimated_y_plus,
            finest_st.exact_normal_links,
            finest_st.thin_baffle_links,
            octree.dynamic_amr_enabled(),
        );
        let mut recorder = if args.record_dir.is_some() || args.record_gif.is_some() {
            let mut rec = HeadlessRecorder::new_octree(
                args,
                &gpu,
                &octree,
                &voxel.transformed_mesh,
                is_ground_vehicle,
                ext_hints,
                args.frame_width,
                args.frame_height,
                args.record_dir.as_deref(),
                args.record_gif.as_deref(),
                args.frame_fps,
            )?;
            if args.streamlines {
                let _ = rec.render_rgba_view(&gpu, RenderFieldView::from_octree(&octree), 24)?;
            }
            Some(rec)
        } else {
            None
        };
        let sub_ratio = 1_u32 << (octree.num_levels().saturating_sub(1) as u32);
        let coarse_total = if args.steps == 0 {
            0
        } else {
            args.steps.div_ceil(sub_ratio)
        };
        let chunk_size = if recorder.is_some() {
            args.frame_every.div_ceil(sub_ratio).max(1)
        } else {
            25
        };
        let mut remaining = coarse_total;
        let mut since_amr = 0_u32;
        let mut total_amr_refined = 0_u32;
        while remaining > 0 {
            let chunk = remaining.min(chunk_size);
            let sample = octree.step_and_sample_force(chunk)?;
            if sample.bad_cells > 0 {
                bail!(
                    "Sparse Octree simulation produced {} NaN/Inf/invalid cells at coarse step {}",
                    sample.bad_cells,
                    sample.step
                );
            }
            samples.push(sample);
            since_amr += chunk;
            if octree.dynamic_amr_enabled() && since_amr >= 150 && remaining > chunk {
                let rep = octree.adapt_dynamic_amr()?;
                total_amr_refined += rep.refined_bricks;
                if rep.refined_bricks > 0 || rep.coarsened_bricks > 0 {
                    println!(
                        "Dynamic Wake AMR @ coarse step {}: +{} refined, -{} coarsened (active_bricks={}, {:.1}x VRAM save)",
                        sample.step,
                        rep.refined_bricks,
                        rep.coarsened_bricks,
                        rep.total_active_bricks,
                        rep.vram_savings_ratio
                    );
                }
                since_amr = 0;
            }
            if let Some(rec) = recorder.as_mut() {
                rec.capture_octree_frame(&gpu, &octree, 10)?;
            }
            remaining -= chunk;
        }
        if let Some(rec) = recorder {
            rec.finish()?;
        }
        let elapsed = t0.elapsed().as_secs_f64();
        let updates_per_coarse: f64 = (0..octree.num_levels())
            .map(|li| {
                let sub = f64::from(1_u32 << (li as u32));
                sub * f64::from(octree.level(li).pool_cells())
            })
            .sum();
        let eff_mlups = if coarse_total > 0 && elapsed > 1.0e-9 {
            updates_per_coarse * f64::from(coarse_total) / (elapsed * 1e6)
        } else {
            0.0
        };
        if total_amr_refined > 0 {
            println!("Dynamic Wake AMR total refined bricks: +{total_amr_refined}");
        }
        let last_oct = samples.last().copied().unwrap_or_default();
        let render_res = if let Some(path) = &args.screenshot {
            let mut rec = HeadlessRecorder::new_octree(
                args,
                &gpu,
                &octree,
                &voxel.transformed_mesh,
                is_ground_vehicle,
                ext_hints,
                1600,
                900,
                None,
                None,
                15,
            )?;
            rec.render_octree_to_path(&gpu, &octree, 200, path)?;
            println!("Saved 3D Octree screenshot to {}", path.display());
            Ok(())
        } else {
            Ok(())
        };
        (
            octree.total_vram_bytes(),
            eff_mlups,
            render_res,
            last_oct,
            octree.force_level_config().clone(),
            None,
        )
    } else if use_nested {
        let l_phys_val = l_phys_opt.unwrap_or(Lbm3dConfig::default().l_phys);
        let est_re = args.re.map_or_else(
            || {
                (f64::from(u_phys) * f64::from(l_phys_val) / fluid.kinematic_viscosity_m2_s())
                    .max(1.0)
            },
            f64::from,
        );
        let vram_budget = gpu
            .limits
            .max_buffer_size
            .clamp(512 * 1024 * 1024, 2_500_000_000);
        let auto_cfg = AutoMeshConfig {
            max_levels: args.nested_levels,
            vram_budget_bytes: vram_budget,
            ground_mode,
            z_periodic: false,
            reynolds: est_re,
            allow_feature_focus_level: true,
        };
        let hierarchy = build_auto_nested_hierarchy(&voxel, &auto_cfg);
        let f_idx = hierarchy.force_level_idx.max(1);
        let area_scale = 4.0_f64.powi(f_idx as i32);
        let fine_voxel = &hierarchy.voxels[f_idx - 1];
        let sim_cfg = Lbm3dConfig {
            nx,
            ny,
            nz,
            u_phys,
            l_phys: l_phys_val,
            re_override: args.re,
            char_length_lb: voxel.char_length_lb as f32,
            frontal_area_lb: fine_voxel.frontal_area_lb / area_scale,
            planform_area_lb: fine_voxel.planform_area_lb / area_scale,
            ground_mode,
            turbulence,
            precision,
            area_mode,
            fluid,
            porous_zones,
            duct_bc,
            passive_scalar,
            ..Default::default()
        };
        let mut nested =
            NestedGridSolver::new_from_auto_hierarchy(gpu.clone(), sim_cfg, &voxel, &hierarchy)?;
        println!(
            "Auto-Mesh: {} levels ({}x BL refinement, force_level=L{}, est y+~{:.1}, exact_normals={}, thin_baffles={})",
            nested.levels().len(),
            hierarchy.effective_refinement_factor,
            nested.force_level_idx(),
            hierarchy.estimated_finest_y_plus,
            nested.force_level().exact_normal_link_count(),
            nested.force_level().thin_baffle_link_count(),
        );
        let mut recorder = maybe_init_recorder(
            args,
            &gpu,
            nested.force_level(),
            &fine_voxel.transformed_mesh,
            is_ground_vehicle,
            ext_hints,
        )?;
        let sub_ratio = 1_u32 << (nested.levels().len().saturating_sub(1) as u32);
        let coarse_total = if args.steps == 0 {
            0
        } else {
            args.steps.div_ceil(sub_ratio)
        };
        let chunk_size = if recorder.is_some() {
            args.frame_every.div_ceil(sub_ratio).max(1)
        } else {
            25
        };
        let mut remaining = coarse_total;
        while remaining > 0 {
            let chunk = remaining.min(chunk_size);
            let sample = nested.step_and_sample_force(chunk)?;
            if sample.bad_cells > 0 {
                bail!(
                    "Nested 3D simulation produced {} NaN/Inf/invalid cells at fine step {}",
                    sample.bad_cells,
                    sample.step
                );
            }
            samples.push(sample);
            if let Some(rec) = recorder.as_mut() {
                rec.capture_frame(&gpu, nested.force_level(), 10)?;
            }
            remaining -= chunk;
        }
        if let Some(rec) = recorder {
            rec.finish()?;
        }
        let elapsed = t0.elapsed().as_secs_f64();
        let updates_per_coarse: f64 = nested
            .levels()
            .iter()
            .enumerate()
            .map(|(li, lvl)| {
                let c = lvl.config();
                f64::from(1_u32 << (li as u32))
                    * f64::from(c.nx)
                    * f64::from(c.ny)
                    * f64::from(c.nz)
            })
            .sum();
        let eff_mlups = if coarse_total > 0 && elapsed > 1.0e-9 {
            updates_per_coarse * f64::from(coarse_total) / (elapsed * 1e6)
        } else {
            0.0
        };
        let last_nested = samples.last().copied().unwrap_or_default();
        let liquid_extrema = if nested.force_level().config().fluid.is_liquid {
            let coarse_extrema = nested
                .coarsest()
                .read_fluid_density_extrema(&voxel.sdf)
                .ok()
                .flatten();
            let fine_extrema = nested
                .force_level()
                .read_fluid_density_extrema(&fine_voxel.sdf)
                .ok()
                .flatten();
            merge_rho_extrema(coarse_extrema, fine_extrema)
        } else {
            None
        };
        report_cli_fluid_and_probes(&gpu, nested.force_level(), &last_nested, &flux_planes)?;
        let render_res = if let Some(path) = &args.screenshot {
            render_headless_screenshot(
                args,
                &gpu,
                nested.force_level(),
                &fine_voxel.transformed_mesh,
                is_ground_vehicle,
                ext_hints,
                path,
            )
        } else {
            Ok(())
        };
        (
            nested.total_vram_bytes(),
            eff_mlups,
            render_res,
            last_nested,
            nested.force_level().config().clone(),
            liquid_extrema,
        )
    } else {
        let sim_cfg = Lbm3dConfig {
            nx,
            ny,
            nz,
            u_phys,
            l_phys: l_phys_opt.unwrap_or(Lbm3dConfig::default().l_phys),
            re_override: args.re,
            char_length_lb: voxel.char_length_lb as f32,
            frontal_area_lb: voxel.frontal_area_lb,
            planform_area_lb: voxel.planform_area_lb,
            ground_mode,
            turbulence,
            precision,
            area_mode,
            fluid,
            porous_zones,
            duct_bc,
            passive_scalar,
            ..Default::default()
        };
        let mut solver = Lbm3dSolver::new_from_voxel(gpu.clone(), sim_cfg, &voxel)?;
        #[cfg(not(feature = "thermal"))]
        if args.thermal {
            bail!("--thermal requires the `thermal` module feature (rebuild with `--features thermal`)");
        }
        #[cfg(feature = "thermal")]
        let mut thermal_solver = if args.thermal {
            let gravity = if let Some(raw_g) = &args.gravity {
                let c: Vec<f64> = raw_g
                    .split(',')
                    .map(|s| s.trim().parse::<f64>().unwrap_or(0.0))
                    .collect();
                [c[0], c[1], c[2]]
            } else {
                [0.0, -9.81, 0.0]
            };
            let n_cells = (nx * ny * nz) as usize;
            let mut init_t = vec![args.t_ref as f32; n_cells];
            let mut bc = vec![galecfd_thermal::ThermalBcCell::fluid(); n_cells];
            let wall_t = args.t_wall.unwrap_or(args.t_ref + 40.0) as f32;
            for z in 0..nz {
                for y in 0..ny {
                    for x in 0..nx {
                        let i = (x + nx * (y + ny * z)) as usize;
                        if voxel.sdf[i] <= 0.0 {
                            if let Some(qw) = args.q_wall {
                                bc[i] = galecfd_thermal::ThermalBcCell::neumann_flux(qw as f32);
                            } else {
                                bc[i] = galecfd_thermal::ThermalBcCell::dirichlet(wall_t);
                                init_t[i] = wall_t;
                            }
                        } else if x == 0 {
                            bc[i] = galecfd_thermal::ThermalBcCell::dirichlet(args.t_ref as f32);
                        } else if x + 1 == nx {
                            bc[i] = galecfd_thermal::ThermalBcCell::outflow();
                        }
                    }
                }
            }
            let cfg_ref = solver.config();
            let dx_m = f64::from(cfg_ref.l_phys) / f64::from(cfg_ref.char_length_lb.max(1.0));
            let dt_s = dx_m * f64::from(cfg_ref.u_lb) / f64::from(cfg_ref.u_phys.max(1.0e-4));
            let density_mode = if args.low_mach {
                galecfd_thermal::ThermalDensityMode::LowMachVariableDensity
            } else {
                galecfd_thermal::ThermalDensityMode::Boussinesq
            };
            let th_cfg = galecfd_thermal::ThermalConfig {
                nx,
                ny,
                nz,
                fluid_preset: cfg_ref.fluid.preset,
                pressure_pa: cfg_ref.fluid.pressure_pa,
                t_ref_k: args.t_ref,
                t_env_k: args.t_ref,
                gravity_m_s2: gravity,
                dx_phys_m: dx_m,
                dt_phys_s: dt_s,
                density_mode,
                enable_variable_properties: true,
                precision,
                ..Default::default()
            };
            Some(galecfd_thermal::ThermalD3Q7Solver::new(
                &mut solver,
                th_cfg,
                &init_t,
                &bc,
            )?)
        } else {
            None
        };
        let mut recorder = maybe_init_recorder(
            args,
            &gpu,
            &solver,
            &voxel.transformed_mesh,
            is_ground_vehicle,
            ext_hints,
        )?;
        let sample_interval = if recorder.is_some() {
            args.frame_every.max(1)
        } else {
            50u32
        };
        let mut remaining = args.steps;
        while remaining > 0 {
            let chunk = remaining.min(sample_interval);
            #[cfg(feature = "thermal")]
            let sample = if let Some(th) = thermal_solver.as_mut() {
                if chunk > 1 {
                    th.step_coupled(&mut solver, chunk - 1, false)?;
                }
                solver.step_and_sample_force(1)?
            } else {
                solver.step_and_sample_force(chunk)?
            };
            #[cfg(not(feature = "thermal"))]
            let sample = solver.step_and_sample_force(chunk)?;
            if sample.bad_cells > 0 {
                bail!(
                    "3D simulation produced {} NaN/Inf/invalid cells at step {}",
                    sample.bad_cells,
                    sample.step
                );
            }
            samples.push(sample);
            if let Some(rec) = recorder.as_mut() {
                rec.capture_frame(&gpu, &solver, 10)?;
            }
            remaining -= chunk;
        }
        #[cfg(feature = "thermal")]
        if let Some(th) = thermal_solver.as_ref() {
            let tf = th.read_temperature_field()?;
            let qf = th.read_heat_flux_field()?;
            let cfg_ref = solver.config();
            let thermo = galecfd_thermal::evaluate_thermo(
                cfg_ref.fluid.preset,
                args.t_ref,
                cfg_ref.fluid.pressure_pa,
            );
            let t_wall_ref = args.t_wall.unwrap_or(args.t_ref + 40.0);
            let m = galecfd_thermal::compute_thermal_metrics(
                &tf,
                &qf,
                &voxel.sdf,
                args.t_ref,
                t_wall_ref,
                thermo.k_w_m_k,
                f64::from(cfg_ref.l_phys),
                None,
            );
            println!(
                "THERMAL_SIM mode={} T_fluid=[{:.2},{:.2}]K T_avg={:.2}K q_wall={:.2}W/m2 h_avg={:.2}W/m2K Nu={:.3}",
                if args.low_mach { "low-mach" } else { "boussinesq" },
                m.t_fluid_min_k,
                m.t_fluid_max_k,
                m.t_fluid_avg_k,
                m.mean_wall_flux_w_m2,
                m.mean_h_w_m2_k,
                m.nusselt_avg,
            );
        }
        if let Some(rec) = recorder {
            rec.finish()?;
        }
        let elapsed = t0.elapsed().as_secs_f64();
        let mlups = if args.steps > 0 && elapsed > 1.0e-9 {
            (nx as f64) * (ny as f64) * (nz as f64) * (args.steps as f64) / (elapsed * 1e6)
        } else {
            0.0
        };
        let last_single = samples.last().copied().unwrap_or_default();
        let liquid_extrema = if solver.config().fluid.is_liquid {
            solver.read_fluid_density_extrema(&voxel.sdf).ok().flatten()
        } else {
            None
        };
        report_cli_fluid_and_probes(&gpu, &solver, &last_single, &flux_planes)?;
        let render_res = if let Some(path) = &args.screenshot {
            render_headless_screenshot(
                args,
                &gpu,
                &solver,
                &voxel.transformed_mesh,
                is_ground_vehicle,
                ext_hints,
                path,
            )
        } else {
            Ok(())
        };
        (
            solver.vram_bytes(),
            mlups,
            render_res,
            last_single,
            solver.config().clone(),
            liquid_extrema,
        )
    };

    let half = samples.len() / 2;
    let tail = &samples[half..];
    let avg_cd = if tail.is_empty() {
        0.0
    } else {
        tail.iter().map(|s| s.cd).sum::<f64>() / tail.len() as f64
    };
    let avg_cl = if tail.is_empty() {
        0.0
    } else {
        tail.iter().map(|s| s.cl).sum::<f64>() / tail.len() as f64
    };
    let avg_drag_n = if tail.is_empty() {
        0.0
    } else {
        tail.iter().map(|s| s.drag_n).sum::<f64>() / tail.len() as f64
    };
    let avg_lift_n = if tail.is_empty() {
        0.0
    } else {
        tail.iter().map(|s| s.lift_n).sum::<f64>() / tail.len() as f64
    };
    let last = samples.last().copied().unwrap_or_default();

    println!(
        "3D_SIM grid={}x{}x{} voxel_ms={:.1} blockage_pct={:.2} steps={} mlups={:.2} Cd={:.4} Cl={:.4} Drag_N={:.4} Lift_N={:.4} drift_pct={:.4} bad_cells={} vram_mib={:.2}",
        nx,
        ny,
        nz,
        vox_ms,
        voxel.blockage_ratio * 100.0,
        last.step,
        mlups,
        avg_cd,
        avg_cl,
        avg_drag_n,
        avg_lift_n,
        last.mass_drift_pct,
        last.bad_cells,
        vram_bytes as f64 / (1024.0 * 1024.0)
    );
    emit_physics_warnings(
        &final_cfg,
        &final_sample,
        Some(voxel.blockage_ratio * 100.0),
        liquid_extrema,
    );

    if let Some(csv_path) = &args.csv {
        write_telemetry_csv(csv_path, &samples)?;
        println!("Saved telemetry CSV to {}", csv_path.display());
    }
    render_data?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn headless_2d_karman_smoke_test() {
        let gpu = GpuContext::new_headless_blocking().expect("GPU adapter required for smoke test");
        let cfg = Lbm2dConfig::default();
        let mut solver = Lbm2dSolver::new(gpu.clone(), cfg.clone()).expect("create Lbm2dSolver");
        solver.step_batch(1500, true).expect("step 2D LBM");
        let stats = solver.read_stats().expect("read 2D stats");
        assert_eq!(stats.bad_cells, 0, "No NaN/Inf cells allowed");
        assert!(
            stats.mass_drift_pct < 2.0,
            "Mass drift too large: {:.3}%",
            stats.mass_drift_pct
        );

        let out_path = std::env::temp_dir().join("galecfd_smoke_2d.png");
        let target = OffscreenTarget::new(&gpu.device, cfg.nx * 2, cfg.ny * 2);
        let mut vis = Vis2dRenderer::new(&gpu.device, target.color_format);
        vis.bind_solver(&gpu.device, &solver);
        let mut encoder = gpu
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("smoke-2d-vis"),
            });
        vis.render(
            &gpu.queue,
            &mut encoder,
            &target.color_view,
            &solver,
            Vis2dMode::Vorticity,
            None,
        );
        gpu.queue.submit(Some(encoder.finish()));
        target
            .save_png_blocking(&gpu, &out_path)
            .expect("save smoke PNG");
        let meta = std::fs::metadata(&out_path).expect("PNG exists");
        assert!(meta.len() > 1000, "PNG should be non-empty");
        let _ = std::fs::remove_file(&out_path);
    }

    #[test]
    fn sphere_256x128x128_stability_2000_steps() {
        let gpu = GpuContext::new_headless_blocking().expect("GPU adapter required");
        let sphere = GeometryPreset::Sphere.build_mesh();
        let (nx, ny, nz) = GridPreset::Default.dims();

        let t0 = Instant::now();
        let voxel = voxelize_mesh(
            &sphere,
            nx,
            ny,
            nz,
            &TransformConfig {
                target_length_lb: Some(28.0),
                ..Default::default()
            },
        );
        let vox_ms = t0.elapsed().as_secs_f64() * 1000.0;
        assert!(
            vox_ms < 300.0,
            "256x128x128 voxelization took {vox_ms:.1} ms (> 300 ms limit)"
        );

        let cfg = Lbm3dConfig {
            nx,
            ny,
            nz,
            char_length_lb: voxel.char_length_lb as f32,
            frontal_area_lb: voxel.frontal_area_lb,
            planform_area_lb: voxel.planform_area_lb,
            ..Default::default()
        };
        let mut solver = Lbm3dSolver::new(gpu, cfg, &voxel.sdf).expect("create 3D solver");
        solver.step_batch(2000, true).expect("step 3D solver");
        let stats = solver.read_stats(&voxel.sdf).expect("read 3D stats");

        println!(
            "SPHERE_256_STABILITY voxel_ms={:.1} mlups={:.2} vram_mib={:.2} drift_pct={:.4} bad_cells={}",
            vox_ms,
            stats.mlups,
            stats.vram_bytes as f64 / (1024.0 * 1024.0),
            stats.mass_drift_pct,
            stats.bad_cells
        );
        assert_eq!(stats.bad_cells, 0, "Zero NaN/Inf cells allowed");
        assert!(
            stats.mass_drift_pct < 1.0,
            "Mass drift exceeded 1.0%: {:.4}%",
            stats.mass_drift_pct
        );
    }

    #[test]
    fn sphere_drag_and_symmetry() {
        let gpu = GpuContext::new_headless_blocking().expect("GPU adapter required");
        let sphere = GeometryPreset::Sphere.build_mesh();
        let (nx, ny, nz) = GridPreset::Fast.dims();
        let voxel = voxelize_mesh(
            &sphere,
            nx,
            ny,
            nz,
            &TransformConfig {
                target_length_lb: Some(18.0),
                center_lb: Some([36.0, (ny as f32 - 1.0) * 0.5, (nz as f32 - 1.0) * 0.5]),
                ..Default::default()
            },
        );
        let cfg = Lbm3dConfig {
            nx,
            ny,
            nz,
            re_override: Some(100.0),
            char_length_lb: 18.0,
            frontal_area_lb: voxel.frontal_area_lb,
            planform_area_lb: voxel.planform_area_lb,
            area_mode: AreaMode::Frontal,
            ..Default::default()
        };
        let mut solver = Lbm3dSolver::new(gpu, cfg, &voxel.sdf).expect("3D solver");
        solver.step_batch(1500, false).expect("warmup");
        let mut cd_sum = 0.0;
        let mut cl_sum = 0.0;
        let samples = 10;
        for _ in 0..samples {
            let s = solver.step_and_sample_force(50).expect("sample");
            assert_eq!(s.bad_cells, 0);
            cd_sum += s.cd;
            cl_sum += s.cl;
        }
        let cd = cd_sum / samples as f64;
        let cl = cl_sum / samples as f64;
        println!("SPHERE_128 Cd={cd:.4} Cl={cl:.4}");
        assert!(cd > 0.5, "Expected Sphere Cd > 0.5, got {cd:.4}");
        assert!(cl.abs() < 0.05, "Expected |Cl| < 0.05, got {cl:.4}");
    }

    #[test]
    fn naca0012_lift_and_drag() {
        let gpu = GpuContext::new_headless_blocking().expect("GPU adapter required");
        let wing = galecfd_geo::generate_naca_4digit("0012", 1.0, 2.0, 96, 4, true).expect("NACA");
        let (nx, ny, nz) = (256, 128, 4);
        let chord = 64.0_f64;
        let voxel = voxelize_mesh(
            &wing,
            nx,
            ny,
            nz,
            &TransformConfig {
                pitch_aoa_deg: 8.0,
                target_length_lb: Some(chord as f32),
                full_span_z: true,
                center_lb: Some([76.0, (ny as f32 - 1.0) * 0.5, (nz as f32 - 1.0) * 0.5]),
                ..Default::default()
            },
        );
        let cfg = Lbm3dConfig {
            nx,
            ny,
            nz,
            re_override: Some(1500.0),
            char_length_lb: chord as f32,
            frontal_area_lb: voxel.frontal_area_lb,
            planform_area_lb: chord * nz as f64,
            area_mode: AreaMode::Planform,
            z_periodic: true,
            ..Default::default()
        };
        let mut solver = Lbm3dSolver::new(gpu, cfg, &voxel.sdf).expect("3D solver");
        solver.step_batch(3500, false).expect("warmup");
        let mut cd_sum = 0.0;
        let mut cl_sum = 0.0;
        let samples = 12;
        for _ in 0..samples {
            let s = solver.step_and_sample_force(50).expect("sample");
            assert_eq!(s.bad_cells, 0);
            cd_sum += s.cd;
            cl_sum += s.cl;
        }
        let cd = cd_sum / samples as f64;
        let cl = cl_sum / samples as f64;
        println!("NACA0012_8DEG Cd={cd:.4} Cl={cl:.4}");
        assert!(cl > 0.3, "Expected NACA 0012 +8° Cl > 0.3, got {cl:.4}");
        assert!(cd > 0.02, "Expected positive Cd > 0.02, got {cd:.4}");
    }

    #[test]
    fn cli_flag_validation_and_zero_one_step_execution() {
        let valid_zero = CliArgs::parse_from(["galecfd", "--grid", "fast", "--steps", "0"]);
        run_cli(valid_zero).expect("0 steps must complete cleanly without div-by-zero");

        let valid_one = CliArgs::parse_from(["galecfd", "--grid", "fast", "--steps", "1"]);
        run_cli(valid_one).expect("1 step must complete cleanly");

        let valid_nested = CliArgs::parse_from([
            "galecfd",
            "--preset",
            "ahmed25-stilts",
            "--grid",
            "fast",
            "--nested",
            "--ground",
            "moving-belt",
            "--turbulence",
            "wmles",
            "--steps",
            "2",
        ]);
        run_cli(valid_nested).expect("nested CLI execution must complete cleanly");

        let valid_octree = CliArgs::parse_from([
            "galecfd",
            "--preset",
            "fpv-wing",
            "--grid",
            "fast",
            "--octree",
            "--octree-levels",
            "3",
            "--turbulence",
            "wmles",
            "--steps",
            "8",
        ]);
        run_cli(valid_octree).expect("octree CLI execution must complete cleanly");

        let bad_aoa = CliArgs::parse_from(["galecfd", "--aoa=120"]);
        assert!(run_cli(bad_aoa).is_err());

        let bad_speed = CliArgs::parse_from(["galecfd", "--speed", "0"]);
        assert!(run_cli(bad_speed).is_err());

        let bad_re = CliArgs::parse_from(["galecfd", "--re=-10"]);
        assert!(run_cli(bad_re).is_err());

        let missing_stl = CliArgs::parse_from(["galecfd", "--stl", "/nonexistent/path/mesh.stl"]);
        assert!(run_cli(missing_stl).is_err());

        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
        let dxf_path = root.join("assets/airfoil_profile.dxf");
        let svg_path = root.join("assets/duct_section.svg");

        let dxf_2d = CliArgs::parse_from([
            "galecfd",
            "--dxf",
            dxf_path.to_str().unwrap_or("assets/airfoil_profile.dxf"),
            "--2d",
            "--aoa",
            "6",
            "--re",
            "200",
            "--steps",
            "5",
        ]);
        run_cli(dxf_2d).expect("2D DXF CLI execution must succeed");

        let svg_3d = CliArgs::parse_from([
            "galecfd",
            "--svg",
            svg_path.to_str().unwrap_or("assets/duct_section.svg"),
            "--extrude",
            "0.08",
            "--grid",
            "fast",
            "--steps",
            "2",
        ]);
        run_cli(svg_3d).expect("3D extruded SVG CLI execution must succeed");

        let bad_extrude = CliArgs::parse_from([
            "galecfd",
            "--svg",
            svg_path.to_str().unwrap_or("assets/duct_section.svg"),
            "--extrude=-0.5",
        ]);
        assert!(validate_cli_args(&bad_extrude).is_err());

        let conflict_src = CliArgs::parse_from(["galecfd", "--stl", "a.stl", "--dxf", "b.dxf"]);
        assert!(validate_cli_args(&conflict_src).is_err());

        let conflict_2d_stl = CliArgs::parse_from(["galecfd", "--stl", "a.stl", "--2d"]);
        assert!(validate_cli_args(&conflict_2d_stl).is_err());

        let gui_override = CliArgs::parse_from(["galecfd", "--gui", "--dxf", "a.dxf", "--2d"]);
        assert!(!gui_override.is_headless());
    }

    #[test]
    fn test_cli_parsing_and_validation() {
        let bad_frame_every = CliArgs::parse_from(["galecfd", "--frame-every", "0"]);
        assert!(validate_cli_args(&bad_frame_every).is_err());

        let bad_frame_fps_zero = CliArgs::parse_from(["galecfd", "--frame-fps", "0"]);
        assert!(validate_cli_args(&bad_frame_fps_zero).is_err());

        let bad_frame_fps_hi = CliArgs::parse_from(["galecfd", "--frame-fps", "60"]);
        assert!(validate_cli_args(&bad_frame_fps_hi).is_err());

        let bad_frame_width = CliArgs::parse_from(["galecfd", "--frame-width", "10"]);
        assert!(validate_cli_args(&bad_frame_width).is_err());

        let bad_frame_height = CliArgs::parse_from(["galecfd", "--frame-height", "50"]);
        assert!(validate_cli_args(&bad_frame_height).is_err());

        let rec_gif_only = CliArgs::parse_from(["galecfd", "--record-gif", "out.gif"]);
        assert!(rec_gif_only.is_headless());

        let rec_dir_only = CliArgs::parse_from(["galecfd", "--record-dir", "frames"]);
        assert!(rec_dir_only.is_headless());

        for valid_lang in ["ru", "zh-CN", "zh-Hant-TW", "de", "nb-NO", "vi"] {
            let args = CliArgs::parse_from(["galecfd", "--lang", valid_lang]);
            assert!(
                !args.is_headless(),
                "--lang {valid_lang} must keep GUI mode"
            );
            assert!(
                validate_cli_args(&args).is_ok(),
                "--lang {valid_lang} must validate"
            );
        }
        let bad_lang = CliArgs::parse_from(["galecfd", "--lang", "xx-INVALID"]);
        assert!(validate_cli_args(&bad_lang).is_err());

        // Stage 1 flags parsing & validation
        let stage1_ok = CliArgs::try_parse_from([
            "galecfd",
            "--fluid",
            "water",
            "--altitude-km",
            "120",
            "--solar-activity",
            "high",
            "--density",
            "998.2",
            "--mass-flow",
            "0.25",
            "--flux-plane",
            "0.25",
            "--flux-plane",
            "0.75",
            "--vis-mode",
            "scalar",
        ])
        .expect("stage1 valid args parse");
        assert!(validate_cli_args(&stage1_ok).is_ok());
        assert!(stage1_ok.is_headless());

        let bad_alt =
            CliArgs::try_parse_from(["galecfd", "--altitude-km", "1600"]).expect("bad alt parse");
        assert!(validate_cli_args(&bad_alt).is_err());

        let bad_fluid = CliArgs::try_parse_from(["galecfd", "--fluid", "unobtainium"])
            .expect("bad fluid parse");
        assert!(validate_cli_args(&bad_fluid).is_err());

        let bad_rho =
            CliArgs::try_parse_from(["galecfd", "--density=-1.0"]).expect("bad rho parse");
        assert!(validate_cli_args(&bad_rho).is_err());

        let bad_mdot =
            CliArgs::try_parse_from(["galecfd", "--mass-flow", "0"]).expect("bad mdot parse");
        assert!(validate_cli_args(&bad_mdot).is_err());

        let bad_fp =
            CliArgs::try_parse_from(["galecfd", "--flux-plane", "1.0"]).expect("bad fp parse");
        assert!(validate_cli_args(&bad_fp).is_err());

        let conflict_3mf = CliArgs::try_parse_from(["galecfd", "--3mf", "a.3mf", "--2d"])
            .expect("conflict 3mf parse");
        assert!(validate_cli_args(&conflict_3mf).is_err());

        let conflict_proj =
            CliArgs::try_parse_from(["galecfd", "--project", "p.galecfd", "--stl", "a.stl"])
                .expect("conflict proj parse");
        assert!(validate_cli_args(&conflict_proj).is_err());

        // CSV headers must stay invariant and English regardless of UI locale.
        let pid = std::process::id();
        let csv_path = std::env::temp_dir().join(format!("galecfd_csv_i18n_{pid}.csv"));
        write_telemetry_csv(&csv_path, &[ForceSample::default()]).expect("write csv");
        let csv_text = std::fs::read_to_string(&csv_path).expect("read csv");
        let _ = std::fs::remove_file(&csv_path);
        assert!(csv_text.starts_with(
            "step,time_s,cd,cl,cs_side,l_over_d,drag_n,lift_n,side_n,mass_drift_pct\n"
        ));
        #[cfg(feature = "internal")]
        assert!(galecfd_internal::format_internal_telemetry_csv(&[])
            .starts_with("step,flow_cfm,flow_m3h,flow_lpm,flow_pct_qmax,delta_p_pa,delta_p_mmh2o"));
    }

    #[test]
    fn format_rho_value_uses_scientific_for_low_density() {
        assert_eq!(format_rho_value(1.225), "1.22500");
        assert_eq!(format_rho_value(0.020), "0.02000");
        assert_eq!(format_rho_value(2.541e-10), "2.5410e-10");
        assert_eq!(format_rho_value(6.958e-6), "6.9580e-6");
    }

    #[test]
    fn cli_physics_warnings_trigger_for_mach_kn_blockage_and_liquid() {
        let base = Lbm3dConfig::default();
        assert!(collect_physics_warnings(&base, 0.044, Some(2.0), None, 0.0).is_empty());

        let high_ma = collect_physics_warnings(&base, 0.35, Some(2.0), None, 0.0);
        assert!(high_ma.iter().any(|w| w.contains("Mach")));

        let rarefied = Lbm3dConfig {
            fluid: FluidSpec::from_atmosphere(200.0, SolarActivity::Nominal),
            ..Default::default()
        };
        let rare_w = collect_physics_warnings(&rarefied, 0.05, Some(2.0), None, 0.0);
        assert!(rare_w
            .iter()
            .any(|w| w.contains("Continuum") && w.contains("Kn=")));

        let blocked = collect_physics_warnings(&base, 0.044, Some(11.5), None, 0.0);
        assert!(blocked.iter().any(|w| w.contains("blockage")));

        let gas_high_drift = collect_physics_warnings(&base, 0.044, Some(2.0), None, 10.0);
        assert!(
            !gas_high_drift.iter().any(|w| w.contains("Liquid fluid")),
            "air should not emit liquid compressibility warnings: {gas_high_drift:?}"
        );

        let water_cfg = Lbm3dConfig {
            fluid: FluidSpec::from_preset(FluidPreset::Water, 0.0, SolarActivity::Nominal, 20.0),
            ..Default::default()
        };
        let water_ok =
            collect_physics_warnings(&water_cfg, 0.0013, Some(2.0), Some((0.99, 1.01)), 0.02);
        assert!(water_ok.is_empty(), "expected no warnings: {water_ok:?}");

        let water_massflow_dev =
            collect_physics_warnings(&water_cfg, 0.0013, Some(2.0), Some((0.995, 1.292)), 14.69);
        assert!(
            water_massflow_dev
                .iter()
                .any(|w| w.contains("Liquid fluid") && w.contains("14.69%")),
            "expected liquid excursion warning: {water_massflow_dev:?}"
        );

        let water_sym_field =
            collect_physics_warnings(&water_cfg, 0.0013, Some(2.0), Some((0.92, 1.08)), 0.0);
        assert!(
            water_sym_field
                .iter()
                .any(|w| w.contains("Liquid fluid") && w.contains("rho_lb in")),
            "symmetric liquid excursion should still warn even with 0% net drift: {water_sym_field:?}"
        );
    }

    #[test]
    fn cli_l_phys_fan_diameter_and_empty_ports_project_overrides() {
        let args_lphys = CliArgs::try_parse_from([
            "galecfd", "--stl", "wing.stl", "--l-phys", "1.45", "--speed", "21",
        ])
        .expect("parse --l-phys");
        assert!(validate_cli_args(&args_lphys).is_ok());
        assert!((args_lphys.l_phys.unwrap_or(0.0) - 1.45).abs() < 1e-6);

        let bad_lphys =
            CliArgs::try_parse_from(["galecfd", "--l-phys", "0"]).expect("bad l-phys parse");
        assert!(validate_cli_args(&bad_lphys).is_err());

        // Custom fan inherits 5015 radial blower on PrinterDuct5015 unless --fan-diameter-mm overrides it
        let duct_custom = CliArgs::try_parse_from([
            "galecfd",
            "--preset",
            "printer-duct-5015",
            "--fan",
            "custom",
            "--fan-cfm",
            "5.8",
            "--fan-pa",
            "150",
        ])
        .expect("parse custom 5015");
        let spec_duct = resolve_cli_fan(&duct_custom, Some(GeometryPreset::PrinterDuct5015))
            .expect("resolve duct fan")
            .expect("fan present");
        assert!(matches!(spec_duct.shape, FanShape::RadialBlower { .. }));

        let custom_diam = CliArgs::try_parse_from([
            "galecfd",
            "--preset",
            "printer-duct-5015",
            "--fan",
            "custom",
            "--fan-diameter-mm",
            "60",
        ])
        .expect("parse --fan-diameter-mm");
        assert!(validate_cli_args(&custom_diam).is_ok());
        let spec_diam = resolve_cli_fan(&custom_diam, Some(GeometryPreset::PrinterDuct5015))
            .expect("resolve diam fan")
            .expect("fan present");
        assert!(matches!(
            spec_diam.shape,
            FanShape::AxialCircle {
                diameter_mm,
                ..
            } if (diameter_mm - 60.0).abs() < 1e-5
        ));

        // Project with simulation_mode=internal and ports: [] must clear preset's default 5015 fan
        #[cfg(feature = "internal")]
        {
            let cube = galecfd_geo::generate_cube(1.0);
            let vox = voxelize_mesh(&cube, 32, 24, 24, &TransformConfig::default());
            let mut setup = galecfd_internal::build_internal_flow_setup(
                Some(GeometryPreset::PrinterDuct5015),
                &vox,
                None,
                100.0,
                None,
                None,
            );
            assert!(!setup.internal_flow.ports.is_empty());
            let proj_empty_ports = ProjectFile {
                sim_mode: SimulationMode::InternalFlow,
                u_phys: 3.7,
                u_lb: 0.042,
                ports: Vec::new(),
                ..Default::default()
            };
            apply_internal_project_overrides(&mut setup, &proj_empty_ports);
            assert!(
                setup.internal_flow.ports.is_empty(),
                "Empty project ports must clear preset default fans"
            );
            assert!((setup.u_phys - 3.7).abs() < 1e-6);
            assert!((setup.u_lb - 0.042).abs() < 1e-6);
        }
    }

    #[test]
    fn cli_profile_modules_and_strict_modules_flags() {
        let lite = CliArgs::try_parse_from(["galecfd-cli", "--profile", "lite", "--steps", "0"])
            .expect("parse lite");
        validate_cli_args(&lite).expect("validate lite");
        assert!(
            resolve_active_modules(lite.profile, lite.modules.as_deref())
                .expect("resolve lite")
                .is_empty()
        );

        let none = CliArgs::try_parse_from(["galecfd-cli", "--modules", "none", "--steps", "0"])
            .expect("parse none");
        validate_cli_args(&none).expect("validate none");
        assert!(
            resolve_active_modules(none.profile, none.modules.as_deref())
                .expect("resolve none")
                .is_empty()
        );

        let bad = CliArgs::try_parse_from(["galecfd-cli", "--modules", "quantum_warp"])
            .expect("parse unknown module");
        assert!(validate_cli_args(&bad).is_err());

        let strict = CliArgs::try_parse_from([
            "galecfd-cli",
            "--profile",
            "lite",
            "--strict-modules",
            "--steps",
            "0",
        ])
        .expect("parse strict");
        assert!(strict.strict_modules);
    }

    #[test]
    fn gpu_cli_record_dir_and_gif() {
        let pid = std::process::id();
        let rec_dir = std::env::temp_dir().join(format!("galecfd_cli_rec_test_{pid}"));
        let gif_path = std::env::temp_dir().join(format!("galecfd_cli_rec_test_{pid}.gif"));
        let _ = std::fs::remove_dir_all(&rec_dir);
        let _ = std::fs::remove_file(&gif_path);

        let rec_run = CliArgs::parse_from([
            "galecfd",
            "--preset",
            "slotted-flap",
            "--grid",
            "fast",
            "--steps",
            "2",
            "--frame-every",
            "2",
            "--frame-fps",
            "15",
            "--frame-width",
            "320",
            "--frame-height",
            "180",
            "--record-dir",
            rec_dir.to_str().unwrap_or("/tmp/galecfd_cli_rec_test"),
            "--record-gif",
            gif_path.to_str().unwrap_or("/tmp/galecfd_cli_rec_test.gif"),
        ]);
        assert!(rec_run.is_headless());
        run_cli(rec_run).expect("headless frame & GIF recording test must succeed");
        assert!(rec_dir.join("frame_0000.png").is_file());
        assert!(rec_dir.join("frame_0001.png").is_file());

        let gif_bytes = std::fs::read(&gif_path).expect("read CLI recorded GIF");
        assert!(gif_bytes.len() > 64, "recorded GIF unexpectedly small");
        assert!(gif_bytes.starts_with(b"GIF89a"), "missing GIF89a header");

        let _ = std::fs::remove_dir_all(&rec_dir);
        let _ = std::fs::remove_file(&gif_path);
    }

    #[test]
    fn cli_negative_signed_flags_and_coupled_thermal_execution() {
        let neg = CliArgs::try_parse_from([
            "galecfd-cli",
            "--aoa",
            "-4.5",
            "--q-wall",
            "-250",
            "--gravity",
            "0,-9.81,0",
            "--altitude-km",
            "0",
            "--steps",
            "0",
            "--headless",
        ])
        .expect("signed negative values must parse without '='");
        validate_cli_args(&neg).expect("valid signed args");
        assert!((neg.aoa + 4.5).abs() < 1e-6);
        assert_eq!(neg.q_wall, Some(-250.0));

        let bad_aoa = CliArgs::try_parse_from(["galecfd-cli", "--aoa", "-95", "--headless"])
            .expect("out-of-range negative aoa parses to reach validator");
        assert!(validate_cli_args(&bad_aoa).is_err());

        let bad_alt = CliArgs::try_parse_from(["galecfd-cli", "--altitude-km", "-5", "--headless"])
            .expect("out-of-range negative altitude parses to reach validator");
        assert!(validate_cli_args(&bad_alt).is_err());

        #[cfg(feature = "thermal")]
        {
            let th_run = CliArgs::try_parse_from([
                "galecfd-cli",
                "--preset",
                "sphere",
                "--grid",
                "fast",
                "--thermal",
                "--t-ref",
                "173",
                "--t-wall",
                "220",
                "--gravity",
                "0,-9.81,0",
                "--steps",
                "40",
                "--headless",
            ])
            .expect("parse thermal run");
            run_cli(th_run).expect("coupled CLI --thermal execution must succeed");
        }
    }
}
