use galecfd_geo::{voxelize_mesh, GeometryPreset, TransformConfig};

fn main() {
    let mesh = GeometryPreset::Naca0012.build_mesh();
    let voxel = voxelize_mesh(&mesh, 128, 64, 64, &TransformConfig::default());
    println!(
        "{}: {} tris -> {}x{}x{}, blockage={:.2}%, frontal_area_lb={:.1}",
        mesh.name,
        mesh.indices.len(),
        voxel.nx,
        voxel.ny,
        voxel.nz,
        voxel.blockage_ratio * 100.0,
        voxel.frontal_area_lb
    );
}
