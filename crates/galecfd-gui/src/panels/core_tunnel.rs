//! Core External Wind Tunnel & 2D Lab helpers shared across desktop and WebGPU builds.

use galecfd_geo::{map_mesh_to_nested_level, voxelize_transformed_mesh, VoxelGrid};
use galecfd_lbm::{compute_auto_nested_bounds, GroundMode, NestedLevelSpec};

/// Builds an automatically sized 2:1 refined nested patch around `coarse_voxel`.
#[must_use]
pub fn build_auto_nested_patch(
    coarse_voxel: &VoxelGrid,
    ground_mode: GroundMode,
    z_periodic: bool,
    max_fine_cells: usize,
) -> (NestedLevelSpec, VoxelGrid) {
    let (origin, dims) = compute_auto_nested_bounds(
        [coarse_voxel.nx, coarse_voxel.ny, coarse_voxel.nz],
        coarse_voxel.transformed_mesh.bounds_min,
        coarse_voxel.transformed_mesh.bounds_max,
        ground_mode,
        z_periodic,
        max_fine_cells,
    );
    let fine_mesh = map_mesh_to_nested_level(&coarse_voxel.transformed_mesh, origin);
    let fine_voxel = voxelize_transformed_mesh(fine_mesh, dims[0], dims[1], dims[2]);
    let spec = NestedLevelSpec {
        origin_in_parent: origin,
        dims,
        sdf: fine_voxel.sdf.clone(),
    };
    (spec, fine_voxel)
}
