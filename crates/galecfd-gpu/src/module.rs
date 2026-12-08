//! Pluggable `PhysicsModule` trait, `ModuleCapabilities`, and self-contained validation contract.

use crate::context::{GpuContext, GpuError};
use crate::world::{OverlayPrimitive, SimulationWorld, VisualFieldDesc};

/// Deterministic 6-phase execution pipeline executed on every LBM timestep.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum ExecutionPhase {
    /// Moving solids, ice morphing, dynamic AMR/geometry SDF updates.
    PreGeometry = 0,
    /// Volumetric body forces (buoyancy, rotors/BEMT, MRF, porous pre-compute).
    PreCollide = 1,
    /// Core D3Q19/D2Q9 collision + streaming + boundary conditions.
    CoreLbm = 2,
    /// Post-stream interface coupling (nested 2:1, sliding mesh, halo exchange).
    PostStream = 3,
    /// Coupled scalar/thermal/CHT/droplet/transition transport equations.
    PostTransport = 4,
    /// Force reduction, probes, flux planes, acoustics, 6-DoF RK4 integration.
    PostStep = 5,
}

impl ExecutionPhase {
    pub const ALL: &'static [Self] = &[
        Self::PreGeometry,
        Self::PreCollide,
        Self::CoreLbm,
        Self::PostStream,
        Self::PostTransport,
        Self::PostStep,
    ];
}

/// Static capability flags declared by every [`PhysicsModule`] for UI/CLI compatibility enforcement.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ModuleCapabilities {
    pub supports_nested: bool,
    pub supports_packed_f16: bool,
    pub supports_webgpu: bool,
    pub supports_2d: bool,
}

impl Default for ModuleCapabilities {
    fn default() -> Self {
        Self {
            supports_nested: false,
            supports_packed_f16: false,
            supports_webgpu: true,
            supports_2d: false,
        }
    }
}

/// Outcome of one automated scientific validation benchmark owned by a [`PhysicsModule`].
#[derive(Clone, Debug)]
pub struct ModuleBenchmarkResult {
    pub module_id: String,
    pub name: String,
    pub measured: String,
    pub reference: String,
    pub rel_error_pct: f64,
    pub passed: bool,
}

/// Unified contract for every Layer-2 pluggable physics crate (`galecfd-internal`, `galecfd-transport`,
/// `galecfd-thermal`, `galecfd-multiphase`, `galecfd-rotors`, `galecfd-rarefied`, `galecfd-fsi`).
pub trait PhysicsModule: Send {
    /// Unique lowercase identifier (e.g. `"internal"`, `"transport"`, `"thermal"`).
    fn id(&self) -> &'static str;

    /// Human-readable English module title.
    fn display_name(&self) -> &'static str;

    /// IDs of upstream modules that must execute before this module within any shared phase.
    fn depends_on(&self) -> &'static [&'static str] {
        &[]
    }

    /// Execution phases in which this module participates.
    fn phases(&self) -> &'static [ExecutionPhase];

    /// Hardware & solver capability matrix for pre-flight checks and UI guards.
    fn capabilities(&self) -> ModuleCapabilities {
        ModuleCapabilities::default()
    }

    /// Exact estimated GPU VRAM consumption in bytes for domain `(nx, ny, nz)`.
    fn vram_estimate_bytes(&self, dims: [u32; 3]) -> u64;

    /// Largest single GPU storage buffer in bytes (checked against `max_storage_buffer_binding_size`).
    fn max_buffer_estimate_bytes(&self, dims: [u32; 3]) -> u64 {
        self.vram_estimate_bytes(dims)
    }

    /// Whether GPU resources for this module are currently allocated and active.
    fn is_active(&self) -> bool;

    /// Current live GPU VRAM consumption (`0` whenever `!self.is_active()`).
    fn live_vram_bytes(&self) -> u64;

    /// Lazily allocates GPU buffers/pipelines inside `world` upon runtime activation.
    fn init_buffers(
        &mut self,
        gpu: &GpuContext,
        world: &mut SimulationWorld,
    ) -> Result<(), GpuError>;

    /// Immediately drops all GPU buffers/resources and releases associated `world` fields (`0` VRAM).
    fn release_buffers(&mut self, world: &mut SimulationWorld);

    /// Records GPU commands for `phase` into `encoder`.
    fn execute_phase(
        &mut self,
        phase: ExecutionPhase,
        gpu: &GpuContext,
        world: &mut SimulationWorld,
        encoder: &mut wgpu::CommandEncoder,
    ) -> Result<(), GpuError>;

    /// Declarative scalar/vector fields exposed to `galecfd-render` (zero coupling to renderer).
    fn visual_fields(&self) -> Vec<VisualFieldDesc> {
        Vec::new()
    }

    /// Declarative 3D engineering overlays (boxes, fan disks, flux planes, probes).
    fn overlays(&self) -> Vec<OverlayPrimitive> {
        Vec::new()
    }

    /// Runs module-owned scientific validation benchmarks (executed by `galecfd-cli --validate`).
    fn validation_benchmarks(
        &self,
        _gpu: &GpuContext,
    ) -> Result<Vec<ModuleBenchmarkResult>, GpuError> {
        Ok(Vec::new())
    }
}
