use galecfd_geo::GeometryPreset;
use galecfd_project::{BodyRole, ObjectTransform, ProjectFile, SceneTree};

fn main() {
    let mut tree = SceneTree::default();
    tree.add_object(
        "naca0012",
        Some("naca0012".to_string()),
        GeometryPreset::Naca0012.build_mesh(),
        BodyRole::Solid,
        ObjectTransform::default(),
    );
    let proj = ProjectFile {
        objects: ProjectFile::objects_from_scene_tree(&tree),
        ..Default::default()
    };
    let json = proj.to_json();
    let parsed = ProjectFile::from_json(&json).expect("round-trip .galecfd");
    println!(
        "Round-tripped .galecfd ({} bytes): {} objects, required_modules={:?}",
        json.len(),
        parsed.objects.len(),
        parsed.required_modules()
    );
}
