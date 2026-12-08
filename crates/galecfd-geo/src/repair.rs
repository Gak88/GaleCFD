//! Built-in Geometry Auto-Repair & In-Tunnel CAD Editor (pure CPU, zero `wgpu` dependencies):
//! - Topology analysis (open boundary edges, non-manifold edges, degenerate faces, signed volume)
//! - Automated hole capping (ear/centroid fan triangulation along every boundary loop)
//! - Global outward winding repair + smooth vertex normal recomputation
//! - Direct in-tunnel baffle / deflector / guide-vane generation & multi-mesh boolean merge

use crate::mesh::Mesh;
use crate::GeoError;
use glam::{DVec3, Vec3};
use std::collections::HashMap;

/// Topological health report for a triangle `Mesh`.
#[derive(Clone, Copy, Debug, Default)]
pub struct MeshTopologyReport {
    pub num_vertices: usize,
    pub num_triangles: usize,
    pub degenerate_triangles: usize,
    /// Number of directed edges lacking an opposite twin (open hole boundary edges).
    pub open_boundary_edges: usize,
    /// Number of undirected edges shared by `> 2` triangles.
    pub non_manifold_edges: usize,
    /// Number of distinct closed boundary loops (holes).
    pub open_loops: usize,
    /// Signed enclosed volume `[m^3]` (negative indicates inverted inside-out winding).
    pub signed_volume: f64,
    pub is_watertight: bool,
}

/// Summary of repair actions performed by [`repair_mesh`].
#[derive(Clone, Copy, Debug, Default)]
pub struct MeshRepairStats {
    pub removed_degenerate: usize,
    pub capped_holes: usize,
    pub added_cap_triangles: usize,
    pub flipped_winding: bool,
    pub before: MeshTopologyReport,
    pub after: MeshTopologyReport,
}

/// Analyzes boundary loops, manifoldness, degeneracies, and signed volume of a `Mesh`.
#[must_use]
pub fn analyze_mesh_topology(mesh: &Mesh) -> MeshTopologyReport {
    let mut dir_edges: HashMap<(u32, u32), usize> = HashMap::new();
    let mut undir_edges: HashMap<(u32, u32), usize> = HashMap::new();
    let mut degen = 0usize;
    let mut vol6 = 0.0_f64;

    for &[i0, i1, i2] in &mesh.indices {
        let (Some(&a), Some(&b), Some(&c)) = (
            mesh.vertices.get(i0 as usize),
            mesh.vertices.get(i1 as usize),
            mesh.vertices.get(i2 as usize),
        ) else {
            degen += 1;
            continue;
        };
        let p0 = DVec3::new(f64::from(a[0]), f64::from(a[1]), f64::from(a[2]));
        let p1 = DVec3::new(f64::from(b[0]), f64::from(b[1]), f64::from(b[2]));
        let p2 = DVec3::new(f64::from(c[0]), f64::from(c[1]), f64::from(c[2]));
        let area2 = (p1 - p0).cross(p2 - p0).length();
        if i0 == i1 || i1 == i2 || i2 == i0 || !area2.is_finite() || area2 <= 1.0e-18 {
            degen += 1;
            continue;
        }
        vol6 += p0.dot(p1.cross(p2));
        for &(u, v) in &[(i0, i1), (i1, i2), (i2, i0)] {
            *dir_edges.entry((u, v)).or_insert(0) += 1;
            let key = if u < v { (u, v) } else { (v, u) };
            *undir_edges.entry(key).or_insert(0) += 1;
        }
    }

    let mut open_edges = 0usize;
    let mut next_map: HashMap<u32, Vec<u32>> = HashMap::new();
    for (&(u, v), &cnt) in &dir_edges {
        let opp = dir_edges.get(&(v, u)).copied().unwrap_or(0);
        if cnt > opp {
            open_edges += cnt - opp;
            // To close the hole with consistent winding, the cap edge runs v -> u
            next_map.entry(v).or_default().push(u);
        }
    }
    let non_manifold = undir_edges.values().filter(|&&c| c > 2).count();
    let loops = trace_boundary_loops(&next_map).len();

    MeshTopologyReport {
        num_vertices: mesh.vertices.len(),
        num_triangles: mesh.indices.len(),
        degenerate_triangles: degen,
        open_boundary_edges: open_edges,
        non_manifold_edges: non_manifold,
        open_loops: loops,
        signed_volume: vol6 / 6.0,
        is_watertight: !mesh.indices.is_empty()
            && open_edges == 0
            && non_manifold == 0
            && degen == 0,
    }
}

fn trace_boundary_loops(next_map: &HashMap<u32, Vec<u32>>) -> Vec<Vec<u32>> {
    let mut adj: HashMap<u32, Vec<u32>> = next_map.clone();
    let mut loops = Vec::new();
    let mut start_keys: Vec<u32> = adj.keys().copied().collect();
    start_keys.sort_unstable();

    for start in start_keys {
        while let Some(first_next) = adj.get_mut(&start).and_then(Vec::pop) {
            let mut chain = vec![start, first_next];
            let mut cur = first_next;
            let mut guard = 0usize;
            while cur != start && guard < 100_000 {
                guard += 1;
                if let Some(nx) = adj.get_mut(&cur).and_then(Vec::pop) {
                    if nx == start {
                        break;
                    }
                    chain.push(nx);
                    cur = nx;
                } else {
                    break;
                }
            }
            if chain.len() >= 3 {
                loops.push(chain);
            }
        }
    }
    loops
}

/// Automatically repairs a triangle `Mesh`:
/// 1. Discards NaN / degenerate zero-area triangles,
/// 2. Detects every open boundary loop and seals it with a watertight centroid fan cap,
/// 3. Fixes inverted inside-out winding when the sealed volume is negative,
/// 4. Recomputes smooth outward area-weighted vertex normals and tight AABB bounds.
pub fn repair_mesh(mesh: &Mesh) -> Result<(Mesh, MeshRepairStats), GeoError> {
    let before = analyze_mesh_topology(mesh);
    let mut verts = mesh.vertices.clone();
    let mut tris: Vec<[u32; 3]> = Vec::with_capacity(mesh.indices.len());
    let mut removed_degenerate = 0usize;

    for &[i0, i1, i2] in &mesh.indices {
        let (Some(&a), Some(&b), Some(&c)) = (
            verts.get(i0 as usize),
            verts.get(i1 as usize),
            verts.get(i2 as usize),
        ) else {
            removed_degenerate += 1;
            continue;
        };
        if !a
            .iter()
            .chain(b.iter())
            .chain(c.iter())
            .all(|v| v.is_finite())
        {
            removed_degenerate += 1;
            continue;
        }
        let p0 = DVec3::new(f64::from(a[0]), f64::from(a[1]), f64::from(a[2]));
        let p1 = DVec3::new(f64::from(b[0]), f64::from(b[1]), f64::from(b[2]));
        let p2 = DVec3::new(f64::from(c[0]), f64::from(c[1]), f64::from(c[2]));
        if i0 == i1 || i1 == i2 || i2 == i0 || (p1 - p0).cross(p2 - p0).length() <= 1.0e-18 {
            removed_degenerate += 1;
            continue;
        }
        tris.push([i0, i1, i2]);
    }
    if tris.is_empty() {
        return Err(GeoError::EmptyMesh);
    }

    // Detect open boundary loops and seal each hole via centroid fan triangulation
    let mut dir_edges: HashMap<(u32, u32), usize> = HashMap::new();
    for &[i0, i1, i2] in &tris {
        for &(u, v) in &[(i0, i1), (i1, i2), (i2, i0)] {
            *dir_edges.entry((u, v)).or_insert(0) += 1;
        }
    }
    let mut next_map: HashMap<u32, Vec<u32>> = HashMap::new();
    for (&(u, v), &cnt) in &dir_edges {
        let opp = dir_edges.get(&(v, u)).copied().unwrap_or(0);
        for _ in opp..cnt {
            next_map.entry(v).or_default().push(u);
        }
    }
    let loops = trace_boundary_loops(&next_map);
    let mut capped_holes = 0usize;
    let mut added_cap_triangles = 0usize;

    for lp in &loops {
        if lp.len() < 3 {
            continue;
        }
        let mut cx = 0.0_f64;
        let mut cy = 0.0_f64;
        let mut cz = 0.0_f64;
        for &vi in lp {
            let p = verts[vi as usize];
            cx += f64::from(p[0]);
            cy += f64::from(p[1]);
            cz += f64::from(p[2]);
        }
        let inv = 1.0 / (lp.len() as f64);
        let c_idx = verts.len() as u32;
        verts.push([(cx * inv) as f32, (cy * inv) as f32, (cz * inv) as f32]);
        for k in 0..lp.len() {
            let v0 = lp[k];
            let v1 = lp[(k + 1) % lp.len()];
            if v0 != v1 {
                tris.push([v0, v1, c_idx]);
                added_cap_triangles += 1;
            }
        }
        capped_holes += 1;
    }

    // Check signed enclosed volume; flip global winding if inside-out
    let mut vol6 = 0.0_f64;
    for &[i0, i1, i2] in &tris {
        let a = verts[i0 as usize];
        let b = verts[i1 as usize];
        let c = verts[i2 as usize];
        let p0 = DVec3::new(f64::from(a[0]), f64::from(a[1]), f64::from(a[2]));
        let p1 = DVec3::new(f64::from(b[0]), f64::from(b[1]), f64::from(b[2]));
        let p2 = DVec3::new(f64::from(c[0]), f64::from(c[1]), f64::from(c[2]));
        vol6 += p0.dot(p1.cross(p2));
    }
    let flipped_winding = vol6 < -1.0e-18;
    if flipped_winding {
        for tri in &mut tris {
            tri.swap(1, 2);
        }
    }

    let repaired = build_mesh_with_normals(mesh.name.clone(), verts, tris)?;
    let after = analyze_mesh_topology(&repaired);
    Ok((
        repaired,
        MeshRepairStats {
            removed_degenerate,
            capped_holes,
            added_cap_triangles,
            flipped_winding,
            before,
            after,
        },
    ))
}

/// Generates a watertight thin rectangular baffle / flow deflector / guide vane box oriented
/// by `center`, outward `normal`, `width`, `height`, and `thickness` for in-tunnel geometry editing.
pub fn generate_baffle_box(
    name: impl Into<String>,
    center: [f32; 3],
    normal: [f32; 3],
    width: f32,
    height: f32,
    thickness: f32,
) -> Result<Mesh, GeoError> {
    let n = Vec3::from_array(normal).normalize_or_zero();
    let n = if n.length_squared() < 1.0e-6 {
        Vec3::X
    } else {
        n
    };
    let up_ref = if n.y.abs() < 0.9 { Vec3::Y } else { Vec3::Z };
    let t1 = up_ref.cross(n).normalize();
    let t2 = n.cross(t1).normalize();
    let c = Vec3::from_array(center);
    let hw = 0.5 * width.abs().max(1.0e-4);
    let hh = 0.5 * height.abs().max(1.0e-4);
    let ht = 0.5 * thickness.abs().max(1.0e-4);

    let corners = [
        c - t1 * hw - t2 * hh - n * ht,
        c + t1 * hw - t2 * hh - n * ht,
        c + t1 * hw + t2 * hh - n * ht,
        c - t1 * hw + t2 * hh - n * ht,
        c - t1 * hw - t2 * hh + n * ht,
        c + t1 * hw - t2 * hh + n * ht,
        c + t1 * hw + t2 * hh + n * ht,
        c - t1 * hw + t2 * hh + n * ht,
    ];
    let verts: Vec<[f32; 3]> = corners.iter().map(Vec3::to_array).collect();
    // Consistently outward-wound faces in right-handed (t1, t2, n) frame
    let tris = vec![
        [0, 3, 2],
        [0, 2, 1], // -n
        [4, 5, 6],
        [4, 6, 7], // +n
        [0, 1, 5],
        [0, 5, 4], // -t2
        [3, 7, 6],
        [3, 6, 2], // +t2
        [0, 4, 7],
        [0, 7, 3], // -t1
        [1, 2, 6],
        [1, 6, 5], // +t1
    ];
    build_mesh_with_normals(name.into(), verts, tris)
}

/// Merges multiple meshes into a single combined `Mesh` (useful for adding baffles, deflectors,
/// duct caps, or guide vanes directly to a CAD body inside GaleCFD).
pub fn merge_meshes(name: impl Into<String>, parts: &[&Mesh]) -> Result<Mesh, GeoError> {
    let mut verts = Vec::new();
    let mut tris = Vec::new();
    for m in parts {
        let base = verts.len() as u32;
        verts.extend_from_slice(&m.vertices);
        for &[i0, i1, i2] in &m.indices {
            tris.push([base + i0, base + i1, base + i2]);
        }
    }
    if tris.is_empty() {
        return Err(GeoError::EmptyMesh);
    }
    build_mesh_with_normals(name.into(), verts, tris)
}

fn build_mesh_with_normals(
    name: String,
    vertices: Vec<[f32; 3]>,
    indices: Vec<[u32; 3]>,
) -> Result<Mesh, GeoError> {
    if vertices.is_empty() || indices.is_empty() {
        return Err(GeoError::EmptyMesh);
    }
    let mut accum = vec![Vec3::ZERO; vertices.len()];
    let mut bmin = Vec3::splat(f32::INFINITY);
    let mut bmax = Vec3::splat(f32::NEG_INFINITY);
    for &p in &vertices {
        let v = Vec3::from_array(p);
        bmin = bmin.min(v);
        bmax = bmax.max(v);
    }
    for &[i0, i1, i2] in &indices {
        let p0 = Vec3::from_array(vertices[i0 as usize]);
        let p1 = Vec3::from_array(vertices[i1 as usize]);
        let p2 = Vec3::from_array(vertices[i2 as usize]);
        let fn_vec = (p1 - p0).cross(p2 - p0);
        accum[i0 as usize] += fn_vec;
        accum[i1 as usize] += fn_vec;
        accum[i2 as usize] += fn_vec;
    }
    let normals: Vec<[f32; 3]> = accum
        .into_iter()
        .map(|n| {
            let l = n.length();
            if l > 1.0e-12 {
                (n / l).to_array()
            } else {
                [0.0, 1.0, 0.0]
            }
        })
        .collect();
    Ok(Mesh {
        name,
        vertices,
        normals,
        indices,
        bounds_min: bmin.to_array(),
        bounds_max: bmax.to_array(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::procedural::generate_cube;

    #[test]
    fn repair_seals_open_cube_fixes_inverted_winding_and_merges_baffle() {
        let cube = generate_cube(1.0);
        let topo_ok = analyze_mesh_topology(&cube);
        assert!(topo_ok.is_watertight);
        assert!((topo_ok.signed_volume - 1.0).abs() < 1.0e-4);

        // Remove 2 triangles (one entire face of the cube) AND invert all remaining faces!
        let mut damaged = cube.clone();
        damaged.indices.truncate(damaged.indices.len() - 2);
        for tri in &mut damaged.indices {
            tri.swap(1, 2);
        }
        let before = analyze_mesh_topology(&damaged);
        assert!(!before.is_watertight);
        assert!(before.open_boundary_edges >= 4);

        let (fixed, stats) = repair_mesh(&damaged).expect("repair damaged cube");
        assert!(stats.after.is_watertight, "after={:?}", stats.after);
        assert_eq!(stats.capped_holes, 1);
        assert!(stats.flipped_winding);
        assert!((stats.after.signed_volume - 1.0).abs() < 1.0e-3);

        // Insert a deflector baffle & merge
        let baffle = generate_baffle_box("vane", [0.8, 0.0, 0.0], [1.0, 0.5, 0.0], 0.5, 0.6, 0.05)
            .expect("baffle");
        assert!(analyze_mesh_topology(&baffle).is_watertight);
        let merged = merge_meshes("cube_with_baffle", &[&fixed, &baffle]).expect("merge");
        let m_topo = analyze_mesh_topology(&merged);
        assert!(m_topo.is_watertight);
        assert!(m_topo.signed_volume > 1.01);
    }

    #[test]
    fn repair_rejects_empty_mesh_cleanly_without_panicking() {
        let empty = Mesh {
            name: "empty".into(),
            vertices: vec![],
            normals: vec![],
            indices: vec![],
            bounds_min: [0.0; 3],
            bounds_max: [0.0; 3],
        };
        assert!(!analyze_mesh_topology(&empty).is_watertight);
        assert!(repair_mesh(&empty).is_err());
    }
}
