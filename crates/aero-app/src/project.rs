//! Re-export of pure-CPU `.galecfd` project serialization from `galecfd-project` (Layer 0),
//! plus a thin bridge from `aero_core::Lbm3dConfig`.

pub use galecfd_project::project::*;

use crate::scene_tree::SceneTree;
use aero_core::{FluxPlaneSpec, GridPreset, Lbm3dConfig, LineRakeSpec, PointProbeSpec};
use aero_render::{ClipBox, OrbitCamera};
use std::collections::BTreeMap;

/// Constructs a [`ProjectFile`] from a live `Lbm3dConfig` while preserving any unknown module blocks.
#[must_use]
#[allow(clippy::too_many_arguments)]
pub fn project_from_runtime(
    cfg: &Lbm3dConfig,
    grid_preset: GridPreset,
    aoa_deg: f32,
    tree: &SceneTree,
    point_probe: Option<PointProbeSpec>,
    line_rake: Option<LineRakeSpec>,
    flux_planes: Vec<FluxPlaneSpec>,
    clip_box: ClipBox,
    camera: &OrbitCamera,
    unknown_modules: BTreeMap<String, JsonVal>,
) -> ProjectFile {
    let snap = ProjectRuntimeSnapshot {
        simulation_mode: cfg.simulation_mode,
        nx: cfg.nx,
        ny: cfg.ny,
        nz: cfg.nz,
        u_phys: cfg.u_phys,
        u_lb: cfg.u_lb,
        l_phys: cfg.l_phys,
        re_override: cfg.re_override,
        turbulence: cfg.turbulence,
        ground_mode: cfg.ground_mode,
        precision: cfg.precision,
        fluid: &cfg.fluid,
        ports: &cfg.internal_flow.ports,
        duct_bc: &cfg.duct_bc,
        porous_zones: &cfg.porous_zones,
        passive_scalar: cfg.passive_scalar,
    };
    ProjectFile::from_snapshot(
        &snap,
        grid_preset,
        aoa_deg,
        tree,
        point_probe,
        line_rake,
        flux_planes,
        clip_box,
        camera,
        unknown_modules,
    )
}
