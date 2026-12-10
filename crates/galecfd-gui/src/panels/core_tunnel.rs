//! Core External Wind Tunnel & 2D Lab helpers shared across desktop and WebGPU builds.

use galecfd_geo::VoxelGrid;
use galecfd_lbm::{build_auto_nested_hierarchy, AutoMeshConfig, AutoNestedHierarchy, GroundMode};

/// Automatically plans and builds an optimal 2–4 level 2:1 nested refinement hierarchy around
/// `coarse_voxel` respecting GPU VRAM budget, Reynolds number, and detected curvature features.
#[must_use]
pub fn build_auto_nested_for_gui(
    coarse_voxel: &VoxelGrid,
    ground_mode: GroundMode,
    z_periodic: bool,
    reynolds: f64,
    vram_budget_bytes: u64,
) -> AutoNestedHierarchy {
    let cfg = AutoMeshConfig {
        max_levels: None,
        vram_budget_bytes,
        ground_mode,
        z_periodic,
        reynolds,
        allow_feature_focus_level: !cfg!(target_arch = "wasm32"),
    };
    build_auto_nested_hierarchy(coarse_voxel, &cfg)
}
