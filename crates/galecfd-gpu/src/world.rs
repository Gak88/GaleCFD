//! Typed GPU field registry (`SimulationWorld`), lazy `ForceField`, and declarative render bridges.

use crate::context::{GpuContext, GpuError};
use std::collections::BTreeMap;
use std::sync::Arc;
use wgpu::util::DeviceExt;

/// Strongly-typed keys identifying GPU buffers exchanged between `PhysicsModule`s without tight coupling.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum FieldKey {
    /// Macroscopic `(ux, uy, uz, rho)` `vec4<f32>` buffer `[nx*ny*nz]`.
    Macro,
    /// Signed-distance field `f32` buffer `[nx*ny*nz]` (`< 0` solid, `>= 0` fluid).
    Sdf,
    /// Per-cell packed `body_id` (`u32`) buffer `[nx*ny*nz]`.
    BodyIds,
    /// Lazy volumetric body-force field `vec4<f32>` buffer (`(fx, fy, fz, div_u_src)`).
    Force,
    /// Passive scalar tracer `f32` buffer `[nx*ny*nz]` (`c in [0, 1]`).
    Scalar,
    /// Fluid temperature `f32` buffer `[nx*ny*nz]` (`[K]`).
    Temperature,
    /// Solid temperature `f32` buffer `[nx*ny*nz]` (`[K]` for CHT).
    SolidTemp,
    /// Wall surface heat flux `f32` buffer `[nx*ny*nz]` (`[W/m^2]`).
    SurfaceHeatFlux,
    /// Surface accreted ice thickness `f32` buffer `[nx*ny*nz]` (`[m]`).
    IceThickness,
    /// Laminar-turbulent transition intermittency `f32` buffer `[nx*ny*nz]`.
    Intermittency,
    /// Local mean age of air `f32` buffer `[nx*ny*nz]` (`[s]`).
    AgeOfAir,
    /// Extensible named buffer slot for plugins or future stages.
    Custom(String),
}

/// Metadata + shared handle to a registered GPU buffer inside [`SimulationWorld`].
#[derive(Clone, Debug)]
pub struct FieldEntry {
    pub buffer: Arc<wgpu::Buffer>,
    pub byte_len: u64,
    pub elements: usize,
    pub label: String,
}

/// Suggested colormap for declarative [`VisualFieldDesc`] rendering in `galecfd-render`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum FieldColormapHint {
    #[default]
    Turbo,
    Viridis,
    Coolwarm,
    Inferno,
}

/// Declarative description of a scalar/vector GPU field exported by a [`crate::PhysicsModule`] to `galecfd-render`.
#[derive(Clone, Debug)]
pub struct VisualFieldDesc {
    pub id: String,
    pub label: String,
    pub units: String,
    pub field_key: FieldKey,
    pub min_value: f32,
    pub max_value: f32,
    pub colormap: FieldColormapHint,
}

/// Declarative 3D debug/engineering overlay primitive exported by physics modules to `galecfd-render`.
#[derive(Clone, Debug, PartialEq)]
pub enum OverlayPrimitive {
    WireBox {
        min_norm: [f32; 3],
        max_norm: [f32; 3],
        color_rgba: [f32; 4],
    },
    DiskArrow {
        center_norm: [f32; 3],
        normal: [f32; 3],
        radius_norm: f32,
        color_rgba: [f32; 4],
    },
    PlaneQuad {
        center_norm: [f32; 3],
        normal: [f32; 3],
        span_u: f32,
        span_v: f32,
        color_rgba: [f32; 4],
    },
    LineSegment {
        start_norm: [f32; 3],
        end_norm: [f32; 3],
        color_rgba: [f32; 4],
    },
    PointMarker {
        pos_norm: [f32; 3],
        radius_norm: f32,
        color_rgba: [f32; 4],
    },
}

/// Shared GPU field registry mediating all inter-module data exchange (strict acyclic dataflow).
pub struct SimulationWorld {
    pub dims: [u32; 3],
    pub step: u64,
    pub dx_phys_m: f64,
    pub dt_phys_s: f64,
    fields: BTreeMap<FieldKey, FieldEntry>,
}

impl SimulationWorld {
    #[must_use]
    pub fn new(nx: u32, ny: u32, nz: u32, dx_phys_m: f64, dt_phys_s: f64) -> Self {
        Self {
            dims: [nx, ny, nz],
            step: 0,
            dx_phys_m,
            dt_phys_s,
            fields: BTreeMap::new(),
        }
    }

    #[inline]
    #[must_use]
    pub fn n_cells(&self) -> usize {
        (self.dims[0] as usize) * (self.dims[1] as usize) * (self.dims[2] as usize)
    }

    /// Registers (or replaces) a GPU buffer under `key`.
    pub fn register_field(
        &mut self,
        key: FieldKey,
        buffer: Arc<wgpu::Buffer>,
        byte_len: u64,
        elements: usize,
        label: impl Into<String>,
    ) {
        self.fields.insert(
            key,
            FieldEntry {
                buffer,
                byte_len,
                elements,
                label: label.into(),
            },
        );
    }

    /// Removes and drops a field buffer, immediately releasing its VRAM if no other handle exists.
    pub fn release_field(&mut self, key: &FieldKey) -> Option<FieldEntry> {
        self.fields.remove(key)
    }

    #[must_use]
    pub fn get(&self, key: &FieldKey) -> Option<&FieldEntry> {
        self.fields.get(key)
    }

    #[must_use]
    pub fn contains(&self, key: &FieldKey) -> bool {
        self.fields.contains_key(key)
    }

    /// Lazily allocates the shared `FieldKey::Force` (`vec4<f32>` per cell: `(fx, fy, fz, div_u)`)
    /// only when an active module (buoyancy, rotors, porous force coupling) requires it.
    pub fn ensure_force_field(&mut self, gpu: &GpuContext) -> Result<&FieldEntry, GpuError> {
        if !self.fields.contains_key(&FieldKey::Force) {
            let n = self.n_cells();
            let byte_len = (n * std::mem::size_of::<[f32; 4]>()) as u64;
            gpu.ensure_storage_binding_fits(byte_len)?;
            let zeros = vec![[0.0_f32; 4]; n];
            let buf = gpu
                .device
                .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("world-force-field"),
                    contents: bytemuck::cast_slice(&zeros),
                    usage: wgpu::BufferUsages::STORAGE
                        | wgpu::BufferUsages::COPY_SRC
                        | wgpu::BufferUsages::COPY_DST,
                });
            self.register_field(FieldKey::Force, Arc::new(buf), byte_len, n, "ForceField");
        }
        Ok(self.fields.get(&FieldKey::Force).expect("just inserted"))
    }

    /// Releases the lazy `FieldKey::Force` buffer when no active module requires volumetric forces.
    pub fn release_force_field(&mut self) -> bool {
        self.fields.remove(&FieldKey::Force).is_some()
    }

    /// Total GPU memory in bytes currently held by registered world fields.
    #[must_use]
    pub fn total_vram_bytes(&self) -> u64 {
        self.fields.values().map(|e| e.byte_len).sum()
    }

    /// Lists all active [`FieldKey`] entries.
    #[must_use]
    pub fn keys(&self) -> Vec<FieldKey> {
        self.fields.keys().cloned().collect()
    }
}
