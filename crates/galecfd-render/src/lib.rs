//! GPU visualization pipelines for 2D slices, 3D surface Cp, streamlines, Q-criterion,
//! declarative `SimulationWorld` scalar fields, 3D overlays, and offscreen PNG/GIF export.
//!
//! By architectural invariant, `galecfd-render` has **zero** direct dependencies on Layer-2
//! physics crates (`galecfd-internal`, `galecfd-transport`, `galecfd-thermal`, etc.).

pub mod camera;
pub mod cinema;
pub mod declarative;
pub mod mesh_vis;
pub mod offscreen;
pub mod particles;
pub mod q_criterion;
pub mod scene;
pub mod slice;
pub mod vis2d;
pub mod wireframe;

pub use camera::OrbitCamera;
pub use cinema::{
    lic_directional_coherence_x, CameraEasing, CameraKeyframe, DirectorCameraPath, GpuSurfaceLic,
};
pub use declarative::{colormap_from_hint, tessellate_overlays, OverlayRenderer, OverlayVertex};
pub use mesh_vis::{MeshDrawConfig, MeshRenderer, MeshSurfaceMode};
#[cfg(not(target_arch = "wasm32"))]
pub use offscreen::GifRecorder;
pub use offscreen::{save_rgba_png, OffscreenTarget, RenderError};
pub use particles::{EmitterMode, ParticleColorMode, ParticleRenderer, ParticleSettings};
pub use q_criterion::{QCriterionColorMode, QCriterionRenderer, QCriterionSettings};
pub use scene::{ClipBox, RenderFieldView, RenderTarget, SceneOptions, SceneRenderer};
pub use slice::{Colormap, SliceRenderer, SliceScalarMode, SliceSettings};
pub use vis2d::{Vis2dMode, Vis2dRenderer};
pub use wireframe::WireframeRenderer;
