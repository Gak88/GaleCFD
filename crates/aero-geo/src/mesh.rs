//! Triangle mesh representation, f64 center-shifted welding, winding repair, and STL binary writer.

use crate::GeoError;
use glam::{DVec3, Vec3};
use std::collections::{HashMap, HashSet};

/// Indexed triangle mesh in right-handed Y-up coordinates (`+X` streamwise, `+Y` lift, `+Z` span).
#[derive(Clone, Debug)]
pub struct Mesh {
    pub name: String,
    pub vertices: Vec<[f32; 3]>,
    pub normals: Vec<[f32; 3]>,
    pub indices: Vec<[u32; 3]>,
    pub bounds_min: [f32; 3],
    pub bounds_max: [f32; 3],
}

impl Mesh {
    /// Builds a welded, outward-normal-smoothed indexed mesh from raw triangles using `f64`
    /// center-shifted precision, discarding non-finite and degenerate faces with zero panics.
    pub fn from_triangles(
        name: impl Into<String>,
        raw_tris: &[[[f32; 3]; 3]],
    ) -> Result<Self, GeoError> {
        if raw_tris.is_empty() {
            return Err(GeoError::EmptyMesh);
        }

        // Compute bounds in f64 so extreme scales (1e-7 .. 1e7) and large CAD offsets stay accurate.
        let mut min_p = DVec3::splat(f64::INFINITY);
        let mut max_p = DVec3::splat(f64::NEG_INFINITY);
        let mut any_finite_tri = false;

        for tri in raw_tris {
            if !tri.iter().flatten().all(|c| c.is_finite()) {
                continue;
            }
            any_finite_tri = true;
            for &v in tri {
                let p = DVec3::new(f64::from(v[0]), f64::from(v[1]), f64::from(v[2]));
                min_p = min_p.min(p);
                max_p = max_p.max(p);
            }
        }
        if !any_finite_tri || !min_p.is_finite() || !max_p.is_finite() {
            return Err(GeoError::EmptyMesh);
        }

        let center = 0.5 * (min_p + max_p);
        let diag = (max_p - min_p).length().max(1.0e-18);
        if !diag.is_finite() {
            return Err(GeoError::EmptyMesh);
        }
        let quant_scale = 1.0e5_f64 / diag;
        let area_eps = 1.0e-12_f64 * diag * diag;

        let mut vertices: Vec<[f32; 3]> = Vec::new();
        let mut accum_normals: Vec<DVec3> = Vec::new();
        let mut indices: Vec<[u32; 3]> = Vec::with_capacity(raw_tris.len().min(2_000_000));
        let mut vert_map: HashMap<[i64; 3], u32> = HashMap::new();

        for tri in raw_tris {
            if !tri.iter().flatten().all(|c| c.is_finite()) {
                continue;
            }
            let p0 = DVec3::new(
                f64::from(tri[0][0]),
                f64::from(tri[0][1]),
                f64::from(tri[0][2]),
            );
            let p1 = DVec3::new(
                f64::from(tri[1][0]),
                f64::from(tri[1][1]),
                f64::from(tri[1][2]),
            );
            let p2 = DVec3::new(
                f64::from(tri[2][0]),
                f64::from(tri[2][1]),
                f64::from(tri[2][2]),
            );

            // Evaluate edges relative to p0 (eliminates catastrophic cancellation on large CAD offsets)
            let cross = (p1 - p0).cross(p2 - p0);
            let area2 = cross.length();
            if !area2.is_finite() || area2 <= area_eps {
                continue;
            }

            let mut tri_idx = [0_u32; 3];
            let mut overflowed = false;
            for (k, &pos) in [p0, p1, p2].iter().enumerate() {
                let rel = (pos - center) * quant_scale;
                let key = [
                    rel.x.round().clamp(-9.0e15, 9.0e15) as i64,
                    rel.y.round().clamp(-9.0e15, 9.0e15) as i64,
                    rel.z.round().clamp(-9.0e15, 9.0e15) as i64,
                ];
                let vid = match vert_map.get(&key) {
                    Some(&id) => id,
                    None => {
                        let Ok(id) = u32::try_from(vertices.len()) else {
                            overflowed = true;
                            break;
                        };
                        vertices.push([pos.x as f32, pos.y as f32, pos.z as f32]);
                        accum_normals.push(DVec3::ZERO);
                        vert_map.insert(key, id);
                        id
                    }
                };
                accum_normals[vid as usize] += cross;
                tri_idx[k] = vid;
            }
            if overflowed {
                break;
            }

            if tri_idx[0] != tri_idx[1] && tri_idx[1] != tri_idx[2] && tri_idx[2] != tri_idx[0] {
                indices.push(tri_idx);
            }
        }

        if indices.is_empty() {
            return Err(GeoError::EmptyMesh);
        }

        let normals: Vec<[f32; 3]> = accum_normals
            .into_iter()
            .map(|n| {
                let len2 = n.length_squared();
                if len2 > 0.0 && len2.is_finite() {
                    let u = n / len2.sqrt();
                    [u.x as f32, u.y as f32, u.z as f32]
                } else {
                    [0.0, 1.0, 0.0]
                }
            })
            .collect();

        let mut mesh = Self {
            name: name.into(),
            vertices,
            normals,
            indices,
            bounds_min: [min_p.x as f32, min_p.y as f32, min_p.z as f32],
            bounds_max: [max_p.x as f32, max_p.y as f32, max_p.z as f32],
        };
        mesh.recompute_bounds();
        mesh.detect_and_fix_winding();
        Ok(mesh)
    }

    #[must_use]
    pub fn extent(&self) -> Vec3 {
        Vec3::from_array(self.bounds_max) - Vec3::from_array(self.bounds_min)
    }

    #[must_use]
    pub fn center(&self) -> Vec3 {
        0.5 * (Vec3::from_array(self.bounds_min) + Vec3::from_array(self.bounds_max))
    }

    /// Recomputes `bounds_min` and `bounds_max` from valid finite vertices referenced by `indices`.
    pub fn recompute_bounds(&mut self) {
        let mut min_p = Vec3::splat(f32::INFINITY);
        let mut max_p = Vec3::splat(f32::NEG_INFINITY);
        for &[i0, i1, i2] in &self.indices {
            for idx in [i0 as usize, i1 as usize, i2 as usize] {
                if let Some(&v) = self.vertices.get(idx) {
                    let p = Vec3::from_array(v);
                    if p.is_finite() {
                        min_p = min_p.min(p);
                        max_p = max_p.max(p);
                    }
                }
            }
        }
        if min_p.is_finite() && max_p.is_finite() {
            self.bounds_min = min_p.to_array();
            self.bounds_max = max_p.to_array();
        }
    }

    /// Computes center-shifted signed volume in `f64` (`> 0` indicates outward-facing CCW winding).
    #[must_use]
    pub fn signed_volume(&self) -> f64 {
        let c = self.center().as_dvec3();
        let mut vol = 0.0_f64;
        for &[i0, i1, i2] in &self.indices {
            let (Some(&a), Some(&b), Some(&d)) = (
                self.vertices.get(i0 as usize),
                self.vertices.get(i1 as usize),
                self.vertices.get(i2 as usize),
            ) else {
                continue;
            };
            let va = DVec3::new(f64::from(a[0]), f64::from(a[1]), f64::from(a[2])) - c;
            let vb = DVec3::new(f64::from(b[0]), f64::from(b[1]), f64::from(b[2])) - c;
            let vc = DVec3::new(f64::from(d[0]), f64::from(d[1]), f64::from(d[2])) - c;
            vol += va.dot(vb.cross(vc)) / 6.0;
        }
        vol
    }

    /// Heuristic watertight check: returns `true` if `>= 90%` of directed edges have an opposite twin.
    #[must_use]
    pub fn is_likely_closed(&self) -> bool {
        if self.indices.len() < 4 {
            return false;
        }
        let mut edges: HashSet<(u32, u32)> = HashSet::with_capacity(self.indices.len() * 3);
        for &[a, b, c] in &self.indices {
            edges.insert((a, b));
            edges.insert((b, c));
            edges.insert((c, a));
        }
        let total = edges.len();
        if total == 0 {
            return false;
        }
        let matched = edges
            .iter()
            .filter(|&&(u, v)| edges.contains(&(v, u)))
            .count();
        matched * 10 >= total * 9
    }

    /// Detects inverted (inside-out) closed meshes via negative signed volume and flips triangle
    /// winding + smoothed normals so outward normals face away from the solid interior.
    pub fn detect_and_fix_winding(&mut self) -> bool {
        let diag = f64::from(self.extent().length().max(1.0e-18));
        let vol = self.signed_volume();
        if vol >= -1.0e-9 * diag * diag * diag {
            return false;
        }
        if !self.is_likely_closed() {
            return false;
        }
        for tri in &mut self.indices {
            tri.swap(1, 2);
        }
        for n in &mut self.normals {
            n[0] = -n[0];
            n[1] = -n[1];
            n[2] = -n[2];
        }
        true
    }

    /// Serializes the mesh to standard little-endian binary STL bytes.
    #[must_use]
    pub fn to_binary_stl_bytes(&self) -> Vec<u8> {
        let tri_count = self.indices.len() as u32;
        let mut out = Vec::with_capacity(84 + self.indices.len() * 50);
        let mut header = [0_u8; 80];
        let tag = b"GaleCFD binary STL";
        header[..tag.len()].copy_from_slice(tag);
        out.extend_from_slice(&header);
        out.extend_from_slice(&tri_count.to_le_bytes());

        for &[i0, i1, i2] in &self.indices {
            let v0 = Vec3::from_array(self.vertices[i0 as usize]);
            let v1 = Vec3::from_array(self.vertices[i1 as usize]);
            let v2 = Vec3::from_array(self.vertices[i2 as usize]);
            let n = (v1 - v0).cross(v2 - v0).normalize_or_zero();
            for c in n.to_array() {
                out.extend_from_slice(&c.to_le_bytes());
            }
            for v in [v0, v1, v2] {
                for c in v.to_array() {
                    out.extend_from_slice(&c.to_le_bytes());
                }
            }
            out.extend_from_slice(&0_u16.to_le_bytes());
        }
        out
    }
}
