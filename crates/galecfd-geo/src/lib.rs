//! Mesh loading (STL/OBJ), procedural aerodynamics test geometries, flat BVH, and parallel SDF voxelization.

pub mod bvh;
pub mod fsi_export;
pub mod ice_morph;
pub mod io;
pub mod mesh;
pub mod procedural;
pub mod repair;
pub mod rotors_geo;
pub mod step_import;
pub mod threemf;
pub mod vector2d;
pub mod voxelize;
pub mod vtk_export;

pub use bvh::{Bvh, ClosestSurfaceHit};
pub use fsi_export::{
    export_calculix_inp, export_freecad_fem_json, export_fsi_csv, export_fsi_vtp,
    project_analytical_loads_to_mesh, project_voxel_loads_to_mesh, ConservationMode,
    FsiProjectionConfig, FsiSurfaceLoad, FsiTriangleLoad,
};
pub use ice_morph::{
    compute_vertex_normals, morph_mesh_by_ice_thickness, morph_wing_from_profile_ice,
    IceMorphConfig, IceMorphResult,
};
#[cfg(not(target_arch = "wasm32"))]
pub use io::load_mesh_file;
pub use io::{load_mesh_bytes, load_obj_bytes, load_stl_bytes};
pub use mesh::Mesh;
pub use procedural::{
    generate_ahmed_body, generate_ahmed_body_ercoftac, generate_circular_pipe,
    generate_cooling_duct, generate_cube, generate_cylinder, generate_eppler_e387,
    generate_flat_plate, generate_fpv_wing, generate_naca_4digit, generate_printer_duct_5015,
    generate_server_chassis_2u, generate_slotted_flap_wing, generate_sphere,
    generate_supercritical_sc2_0714, GeometryPreset,
};
pub use repair::{
    analyze_mesh_topology, generate_baffle_box, merge_meshes, repair_mesh, MeshRepairStats,
    MeshTopologyReport,
};
pub use rotors_geo::{
    generate_axial_impeller_mesh, generate_centrifugal_impeller_mesh, generate_propeller_mesh,
    AxialImpellerSpec, PropellerGeoSpec,
};
pub use step_import::{load_iges_bytes, load_step_bytes, CadTessellationConfig};
#[cfg(not(target_arch = "wasm32"))]
pub use step_import::{load_iges_file, load_step_file};
#[cfg(not(target_arch = "wasm32"))]
pub use threemf::load_3mf_file;
pub use threemf::{load_3mf_bytes, merge_threemf_parts, write_stored_3mf_bytes, ThreeMfPart};
#[cfg(not(target_arch = "wasm32"))]
pub use vector2d::load_vector2d_file;
pub use vector2d::{load_vector2d_bytes, parse_dxf_bytes, parse_svg_bytes, Contour2D, Vector2D};
pub use voxelize::{
    map_mesh_to_nested_level, transform_mesh_to_lattice, voxelize_composite_meshes, voxelize_mesh,
    voxelize_transformed_mesh, CompositeBodyInput, FeatureFocusBox, SurfaceBoundaryHints,
    ThinBaffleLink, TransformConfig, VoxelGrid,
};
pub use vtk_export::{
    base64_decode, base64_encode, extract_vtk_f32_array, write_vti_string, write_vtp_string,
    VtkDataArray, VtkEncoding,
};
#[cfg(not(target_arch = "wasm32"))]
pub use vtk_export::{write_vti_file, write_vtp_file};

use thiserror::Error;

#[derive(Debug, Error)]
pub enum GeoError {
    #[error("I/O error while reading geometry: {0}")]
    Io(String),
    #[error("Invalid or unsupported mesh data: {0}")]
    InvalidFormat(String),
    #[error("Mesh contains no valid non-degenerate triangles")]
    EmptyMesh,
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f64::consts::PI;

    #[test]
    fn stl_and_obj_parsing_and_malformed_inputs() {
        let sphere = generate_sphere(0.5, 16, 32);
        let bin = sphere.to_binary_stl_bytes();
        let parsed_bin = load_stl_bytes(&bin, "sphere.stl").expect("valid binary STL");
        assert_eq!(parsed_bin.indices.len(), sphere.indices.len());

        let ascii = "\
solid tri
  facet normal 0 0 1
    outer loop
      vertex 0 0 0
      vertex 1 0 0
      vertex 0 1 0
    endloop
  endfacet
endsolid tri
";
        let parsed_ascii = load_stl_bytes(ascii.as_bytes(), "tri.stl").expect("valid ASCII STL");
        assert_eq!(parsed_ascii.indices.len(), 1);

        let obj = "\
mtllib missing.mtl
v 0 0 0
v 1 0 0
v 0 1 0
v 0 0 1
f 1 2 3
f 1 2 4
";
        let parsed_obj = load_obj_bytes(obj.as_bytes(), "tetra.obj").expect("valid OBJ");
        assert_eq!(parsed_obj.indices.len(), 2);

        // Malformed / truncated / forged-header / non-UTF8 / NaN inputs must return Err, never panic
        assert!(load_stl_bytes(b"", "empty.stl").is_err());
        assert!(load_stl_bytes(&bin[..90], "trunc.stl").is_err());
        assert!(load_stl_bytes(b"not an stl file at all", "bad.stl").is_err());
        assert!(load_stl_bytes(
            b"solid x\nfacet normal 0 0 1\nouter loop\nvertex NaN 0 0\nvertex 1 0 0\nvertex 0 1 0\nendloop\nendfacet\nendsolid x\n",
            "nan.stl"
        )
        .is_err());
        assert!(load_stl_bytes(
            b"solid x\nfacet normal 0 0 1\nouter loop\nvertex Inf 0 0\nvertex 1 0 0\nvertex 0 1 0\nendloop\nendfacet\nendsolid x\n",
            "inf.stl"
        )
        .is_err());
        assert!(load_obj_bytes(b"", "empty.obj").is_err());
        assert!(load_obj_bytes(b"v 0 0\nf 1 2 3\n", "bad.obj").is_err());
        assert!(
            load_obj_bytes(&[0xff, 0xfe, 0x80, 0x00, b'v', b' ', b'0'], "bad_utf8.obj").is_err()
        );

        // Forged huge tri_count header (`u32::MAX`) must never OOM or panic
        let mut forged = vec![0_u8; 134];
        forged[80..84].copy_from_slice(&u32::MAX.to_le_bytes());
        assert!(load_stl_bytes(&forged, "forged.stl").is_err());
    }

    #[test]
    fn fuzz_corrupt_stl_and_obj_buffers_zero_panics() {
        let mut state: u64 = 0x9e37_79b9_7f4a_7c15;
        let mut next_u8 = || -> u8 {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state & 0xff) as u8
        };

        for case_idx in 0..400 {
            let len = (case_idx * 17) % 512;
            let mut buf = vec![0_u8; len];
            for b in &mut buf {
                *b = next_u8();
            }
            if case_idx % 5 == 0 && len >= 96 {
                buf[80..84].copy_from_slice(&u32::MAX.to_le_bytes());
            }
            let _ = load_stl_bytes(&buf, "fuzz.stl");
            let _ = load_obj_bytes(&buf, "fuzz.obj");
            let _ = load_mesh_bytes(&buf, "fuzz.unknown");
        }
    }

    #[test]
    fn sphere_voxelization_volume_and_frontal_area_within_2_percent() {
        let sphere = generate_sphere(0.5, 32, 64);
        let r = 16.0_f64;
        let cfg = TransformConfig {
            target_length_lb: Some((2.0 * r) as f32),
            center_lb: Some([64.0, 31.5, 31.5]),
            ..Default::default()
        };
        let grid = voxelize_mesh(&sphere, 128, 64, 64, &cfg);

        let expected_vol = (4.0 / 3.0) * PI * r.powi(3);
        let expected_area = PI * r * r;
        let vol_err = ((grid.solid_count as f64) - expected_vol).abs() / expected_vol;
        let area_err = (grid.frontal_area_lb - expected_area).abs() / expected_area;

        assert!(
            vol_err < 0.02,
            "Sphere volume error too high: {:.2}% (got {}, expected {:.1})",
            vol_err * 100.0,
            grid.solid_count,
            expected_vol
        );
        assert!(
            area_err < 0.02,
            "Sphere frontal area error too high: {:.2}% (got {}, expected {:.1})",
            area_err * 100.0,
            grid.frontal_area_lb,
            expected_area
        );
    }

    #[test]
    fn naca0012_dimensions_and_cooling_duct_hollow_bore() {
        let naca = generate_naca_4digit("0012", 1.0, 2.0, 64, 4, true).expect("NACA 0012");
        let ext = naca.extent();
        assert!((ext.x - 1.0).abs() < 0.01, "chord {}", ext.x);
        assert!(
            (ext.y - 0.12).abs() < 0.005,
            "thickness {} (expected 0.12)",
            ext.y
        );

        let duct = generate_cooling_duct();
        let grid = voxelize_mesh(
            &duct,
            128,
            64,
            64,
            &TransformConfig {
                target_length_lb: Some(48.0),
                center_lb: Some([44.0, 31.5, 31.5]),
                ..Default::default()
            },
        );
        assert!(
            !grid.is_solid(24, 31, 31),
            "CoolingDuct inlet centerline must be fluid"
        );
        assert!(
            grid.solid_count > 500,
            "CoolingDuct walls must voxelize solidly"
        );
    }

    #[test]
    fn aerodynamic_geometries_and_extreme_stl_torture_tests() {
        let n4412 = generate_naca_4digit("4412", 1.0, 2.0, 72, 4, true).expect("NACA 4412");
        assert!((n4412.extent().x - 1.0).abs() < 0.01);

        let sc2 = generate_supercritical_sc2_0714(1.0, 2.0, 64, 4, true);
        assert!((sc2.extent().x - 1.0).abs() < 0.01);
        assert!(
            (sc2.extent().y - 0.14).abs() < 0.02,
            "SC2 thickness {}",
            sc2.extent().y
        );
        assert!(sc2.signed_volume() > 0.0);

        let e387 = generate_eppler_e387(1.0, 2.0, 64, 4, true);
        assert!((e387.extent().x - 1.0).abs() < 0.01);
        assert!(
            (e387.extent().y - 0.091).abs() < 0.02,
            "E387 thickness {}",
            e387.extent().y
        );
        assert!(e387.signed_volume() > 0.0);

        let slotted = generate_slotted_flap_wing(25.0, 0.045, 0.030, 2.0).expect("Slotted Flap");
        let slot_vox = voxelize_mesh(
            &slotted,
            192,
            96,
            8,
            &TransformConfig {
                target_length_lb: Some(120.0),
                full_span_z: true,
                center_lb: Some([72.0, 47.5, 3.5]),
                ..Default::default()
            },
        );
        assert!(slot_vox.solid_count > 1000);

        let cube = generate_cube(1.0);
        let cube_vox = voxelize_mesh(&cube, 96, 64, 64, &TransformConfig::default());
        assert!(cube_vox.solid_count > 200);

        // Sub-voxel thin plate at both 0° and +90° (horizontal) must not vanish
        for aoa in [0.0_f32, 90.0_f32, -90.0_f32, f32::NAN] {
            let ultra_thin = generate_flat_plate(1.0e-4, 1.0, 1.0);
            let thin_vox = voxelize_mesh(
                &ultra_thin,
                96,
                64,
                64,
                &TransformConfig {
                    pitch_aoa_deg: aoa,
                    ..Default::default()
                },
            );
            assert!(
                thin_vox.solid_count > 20,
                "Thin plate at AoA {aoa} vanished cleanly check failed: {}",
                thin_vox.solid_count
            );
            assert!(thin_vox
                .sdf
                .iter()
                .all(|v| v.is_finite() && v.abs() >= 1e-4));
        }

        // ERCOFTAC Ahmed bodies with 4 stilts + without stilts
        for slant in [25.0_f32, 35.0_f32] {
            let ahmed = generate_ahmed_body(slant);
            let ext = ahmed.extent();
            assert!((ext.x - 1.044).abs() < 0.02);
            assert!((ext.y - 0.288).abs() < 0.02);
            assert!((ext.z - 0.389).abs() < 0.02);
            let signed_vol = ahmed.signed_volume();
            assert!(
                signed_vol > 0.08 && signed_vol < 0.13,
                "Ahmed {slant} signed volume out of range: {signed_vol:.5}"
            );

            let ercoftac = generate_ahmed_body_ercoftac(slant);
            assert!((ercoftac.extent().y - 0.338).abs() < 0.01);
            assert!(ercoftac.signed_volume() > 0.08);
            let er_vox = voxelize_mesh(&ercoftac, 160, 80, 80, &TransformConfig::default());
            assert!(er_vox.solid_count > 1000);
        }

        let pipe = generate_circular_pipe(0.5, 0.8, 2.0, 48);
        let pipe_vox = voxelize_mesh(&pipe, 96, 48, 48, &TransformConfig::default());
        assert!(!pipe_vox.is_solid(48, 23, 23), "Pipe bore must stay open");
        assert!(pipe_vox.solid_count > 200);

        // Extreme tiny (1e-7) & huge (1e7) & offset CAD scales must preserve valid normals and SDF
        for scale in [1.0e-7_f32, 1.0e7_f32] {
            let scaled = generate_cube(scale);
            assert!(scaled.signed_volume() > 0.0);
            let parsed = load_stl_bytes(&scaled.to_binary_stl_bytes(), "scaled.stl")
                .expect("extreme scale STL");
            let vox = voxelize_mesh(&parsed, 64, 48, 48, &TransformConfig::default());
            assert!(
                vox.solid_count > 50,
                "scale {scale} solid {}",
                vox.solid_count
            );
            assert!(vox.sdf.iter().all(|v| v.is_finite()));
        }

        // Inverted winding closed mesh must auto-repair to outward normals (positive signed volume)
        let cube_tris: Vec<[[f32; 3]; 3]> = cube
            .indices
            .iter()
            .map(|&[a, b, c]| {
                [
                    cube.vertices[a as usize],
                    cube.vertices[c as usize], // deliberately swapped winding
                    cube.vertices[b as usize],
                ]
            })
            .collect();
        let repaired = Mesh::from_triangles("inverted_cube", &cube_tris).expect("repaired cube");
        assert!(
            repaired.signed_volume() > 0.9,
            "Inverted cube signed volume was not repaired: {}",
            repaired.signed_volume()
        );

        // Out-of-domain clipping & blockage > 30% warning must never panic
        let huge_block = voxelize_mesh(
            &cube,
            64,
            48,
            48,
            &TransformConfig {
                target_length_lb: Some(40.0),
                center_lb: Some([2.0, 2.0, 23.5]),
                pitch_aoa_deg: 45.0,
                yaw_deg: 25.0,
                roll_deg: -15.0,
                ..Default::default()
            },
        );
        assert!(huge_block.blockage_ratio > 0.30);
        assert!(!huge_block.warnings.is_empty());
        assert!(huge_block.sdf.iter().all(|v| v.is_finite()));

        // All NaN triangles cleanly fail with EmptyMesh
        assert!(Mesh::from_triangles(
            "all_nan",
            &[[[f32::NAN, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]]
        )
        .is_err());
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn bvh_500k_triangles_voxelization_benchmark() {
        let hi_sphere = generate_sphere(0.5, 512, 512);
        let tri_count = hi_sphere.indices.len();
        assert!(tri_count >= 500_000, "Expected 500k+ tris, got {tri_count}");

        let t0 = std::time::Instant::now();
        let vox = voxelize_mesh(
            &hi_sphere,
            256,
            128,
            128,
            &TransformConfig {
                target_length_lb: Some(36.0),
                ..Default::default()
            },
        );
        let ms = t0.elapsed().as_secs_f64() * 1000.0;
        println!(
            "BVH_VOXEL_500K tris={tri_count} grid=256x128x128 ms={ms:.1} solid={}",
            vox.solid_count
        );
        assert!(vox.solid_count > 20_000);
        assert!(vox.sdf.iter().all(|v| v.is_finite()));
        assert!(ms < 4000.0, "500k BVH voxelization too slow: {ms:.1} ms");
    }

    #[test]
    fn internal_presets_are_watertight_and_open_when_voxelized() {
        let duct = generate_printer_duct_5015();
        assert!(duct.signed_volume() > 0.0, "5015 duct negative volume");
        let v_duct = voxelize_mesh(
            &duct,
            192,
            96,
            96,
            &TransformConfig {
                target_length_lb: Some(110.0),
                center_lb: Some([84.0, 48.0, 47.5]),
                ..Default::default()
            },
        );
        assert!(v_duct.sdf.iter().all(|v| v.is_finite()));
        assert!(v_duct.solid_count > 5_000 && v_duct.solid_count < 300_000);
        // Check open bore right inside the duct inlet throat
        let throat_idx = (34 + 192 * (63 + 96 * 47)) as usize;
        assert!(
            v_duct.sdf[throat_idx] > 0.0,
            "5015 duct inlet throat blocked: sdf={}",
            v_duct.sdf[throat_idx]
        );

        let srv = generate_server_chassis_2u();
        assert!(srv.signed_volume() > 0.0, "2U chassis negative volume");
        let v_srv = voxelize_mesh(
            &srv,
            256,
            128,
            128,
            &TransformConfig {
                target_length_lb: Some(220.0),
                center_lb: Some([128.0, 63.5, 63.5]),
                ..Default::default()
            },
        );
        assert!(v_srv.sdf.iter().all(|v| v.is_finite()));
        assert!(v_srv.solid_count > 40_000);
        // Center fan bay and heatsink channel must be fluid; chassis floor/ceiling must be solid
        let floor_idx = (128 + 256 * (46 + 128 * 64)) as usize;
        let bay_idx = (85 + 256 * (64 + 128 * 64)) as usize;
        assert!(
            v_srv.sdf[floor_idx] < 0.0,
            "2U chassis floor leaked: sdf={}",
            v_srv.sdf[floor_idx]
        );
        assert!(
            v_srv.sdf[bay_idx] > 0.0,
            "2U center fan bay blocked: sdf={}",
            v_srv.sdf[bay_idx]
        );
    }

    #[test]
    fn surface_hints_exact_normals_thin_baffles_and_feature_focus() {
        // 1. Sphere exact BVH outward normals must match analytical radial direction (> 0.99)
        let sphere = generate_sphere(0.5, 24, 48);
        let center = glam::Vec3::new(32.0, 24.0, 24.0);
        let vs = voxelize_mesh(
            &sphere,
            64,
            48,
            48,
            &TransformConfig {
                target_length_lb: Some(16.0),
                center_lb: Some(center.to_array()),
                ..Default::default()
            },
        );
        assert!(
            !vs.surface_hints.cell_normals.is_empty(),
            "sphere must populate exact narrow-band BVH normals"
        );
        let mut dot_sum = 0.0_f64;
        let mut cnt = 0usize;
        for &(idx, n_arr) in &vs.surface_hints.cell_normals {
            let x = (idx % vs.nx) as f32;
            let tmp = idx / vs.nx;
            let y = (tmp % vs.ny) as f32;
            let z = (tmp / vs.ny) as f32;
            let expected = (glam::Vec3::new(x, y, z) - center).normalize();
            let got = glam::Vec3::from_array(n_arr);
            dot_sum += f64::from(got.dot(expected));
            cnt += 1;
        }
        let mean_dot = dot_sum / cnt.max(1) as f64;
        assert!(
            mean_dot > 0.99,
            "BVH outward normals on sphere must match analytical radial direction (got mean dot {mean_dot:.4})"
        );

        // 2. Razor-thin trailing edge on NACA 0012 at coarse resolution must emit double-sided thin baffles
        let wing = generate_naca_4digit("0012", 1.0, 0.5, 48, 8, true).expect("naca0012");
        let vw = voxelize_mesh(
            &wing,
            96,
            48,
            16,
            &TransformConfig {
                target_length_lb: Some(36.0),
                center_lb: Some([36.0, 24.0, 7.5]),
                full_span_z: true,
                ..Default::default()
            },
        );
        assert!(
            !vw.surface_hints.thin_baffles.is_empty(),
            "thin NACA trailing edge must produce double-sided sub-voxel baffle links"
        );
        for b in &vw.surface_hints.thin_baffles {
            assert!(
                (0.02..=0.98).contains(&b.qw),
                "baffle qw out of bounds: {}",
                b.qw
            );
            assert!(
                glam::Vec3::from_array(b.normal).length() > 0.9,
                "baffle normal must be unit length"
            );
            assert!(vw.sdf[b.fluid_idx as usize] >= 0.0);
            assert!(vw.sdf[b.other_idx as usize] >= 0.0);
        }
        assert!(
            vw.surface_hints.feature_focus.is_some(),
            "airfoil must auto-detect high-curvature leading/trailing-edge feature focus box"
        );
    }
}
