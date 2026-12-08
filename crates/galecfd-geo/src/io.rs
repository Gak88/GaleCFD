//! Zero-panic binary/ASCII STL and Wavefront OBJ loaders with strict bounds & UTF-8 checks.

use crate::{GeoError, Mesh};
use std::io::Cursor;
#[cfg(not(target_arch = "wasm32"))]
use std::path::Path;

/// Parses binary or ASCII `.stl` bytes without panicking or OOMing on corrupt/forged input.
pub fn load_stl_bytes(bytes: &[u8], name: &str) -> Result<Mesh, GeoError> {
    if bytes.is_empty() {
        return Err(GeoError::EmptyMesh);
    }

    // 1. Exact-length binary STL match (checked arithmetic prevents forged-header OOM/overflow).
    if bytes.len() >= 84 {
        let tri_count = u32::from_le_bytes([bytes[80], bytes[81], bytes[82], bytes[83]]) as usize;
        if let Some(expected_len) = tri_count.checked_mul(50).and_then(|b| b.checked_add(84)) {
            if expected_len == bytes.len() {
                return parse_binary_stl(bytes, tri_count, name);
            }
        }
    }

    // 2. Valid UTF-8 ASCII STL.
    if let Ok(text) = std::str::from_utf8(bytes) {
        if text.contains("facet") && text.contains("vertex") {
            return parse_ascii_stl(text, name);
        }
    } else if bytes.len() > 16
        && bytes.windows(5).any(|w| w.eq_ignore_ascii_case(b"facet"))
        && bytes.windows(6).any(|w| w.eq_ignore_ascii_case(b"vertex"))
    {
        // Safely handle mostly-ASCII STL with stray Latin-1 comment bytes without panicking.
        let ascii_count = bytes
            .iter()
            .filter(|b| b.is_ascii_graphic() || b.is_ascii_whitespace())
            .count();
        if ascii_count * 10 >= bytes.len() * 8 {
            let lossy = String::from_utf8_lossy(bytes);
            return parse_ascii_stl(&lossy, name);
        }
    }

    // 3. Padded/trailing-bytes binary STL fallback.
    if bytes.len() >= 84 {
        let tri_count = u32::from_le_bytes([bytes[80], bytes[81], bytes[82], bytes[83]]) as usize;
        if let Some(min_len) = tri_count.checked_mul(50).and_then(|b| b.checked_add(84)) {
            if tri_count > 0 && bytes.len() >= min_len {
                return parse_binary_stl(bytes, tri_count, name);
            }
        }
    }

    Err(GeoError::InvalidFormat(
        "Buffer is neither valid binary STL nor valid ASCII STL".to_string(),
    ))
}

fn parse_binary_stl(bytes: &[u8], tri_count: usize, name: &str) -> Result<Mesh, GeoError> {
    if tri_count == 0 {
        return Err(GeoError::EmptyMesh);
    }
    let max_fit = (bytes.len().saturating_sub(84)) / 50;
    if tri_count > max_fit {
        return Err(GeoError::InvalidFormat(
            "Truncated binary STL triangle data".to_string(),
        ));
    }

    let mut tris = Vec::with_capacity(tri_count);
    let mut offset = 84;
    for _ in 0..tri_count {
        if offset + 50 > bytes.len() {
            return Err(GeoError::InvalidFormat(
                "Truncated binary STL triangle data".to_string(),
            ));
        }
        // Skip 12-byte stored facet normal and reconstruct cleanly from vertices
        let v_off = offset + 12;
        let mut tri = [[0.0_f32; 3]; 3];
        for (vi, dst) in tri.iter_mut().enumerate() {
            for (ci, comp) in dst.iter_mut().enumerate() {
                let p = v_off + (vi * 3 + ci) * 4;
                *comp = f32::from_le_bytes([bytes[p], bytes[p + 1], bytes[p + 2], bytes[p + 3]]);
            }
        }
        tris.push(tri);
        offset += 50;
    }
    Mesh::from_triangles(name, &tris)
}

fn parse_ascii_stl(text: &str, name: &str) -> Result<Mesh, GeoError> {
    let mut tris = Vec::new();
    let mut current = [[0.0_f32; 3]; 3];
    let mut vert_in_face = 0usize;

    for raw_line in text.lines() {
        let line = raw_line.trim();
        let mut parts = line.split_whitespace();
        let Some(head) = parts.next() else {
            continue;
        };
        if head.eq_ignore_ascii_case("vertex") {
            let x = parts
                .next()
                .and_then(|s| s.parse::<f32>().ok())
                .filter(|v| v.is_finite())
                .ok_or_else(|| GeoError::InvalidFormat(format!("Bad STL vertex: {line}")))?;
            let y = parts
                .next()
                .and_then(|s| s.parse::<f32>().ok())
                .filter(|v| v.is_finite())
                .ok_or_else(|| GeoError::InvalidFormat(format!("Bad STL vertex: {line}")))?;
            let z = parts
                .next()
                .and_then(|s| s.parse::<f32>().ok())
                .filter(|v| v.is_finite())
                .ok_or_else(|| GeoError::InvalidFormat(format!("Bad STL vertex: {line}")))?;
            if vert_in_face < 3 {
                current[vert_in_face] = [x, y, z];
                vert_in_face += 1;
                if vert_in_face == 3 {
                    tris.push(current);
                }
            }
        } else if head.eq_ignore_ascii_case("facet")
            || head.eq_ignore_ascii_case("outer")
            || head.eq_ignore_ascii_case("endloop")
            || head.eq_ignore_ascii_case("endfacet")
        {
            vert_in_face = 0;
        }
    }

    if tris.is_empty() {
        return Err(GeoError::EmptyMesh);
    }
    Mesh::from_triangles(name, &tris)
}

/// Parses Wavefront `.obj` bytes cleanly (ignoring missing `.mtl` files, rejecting non-UTF8/corrupt data).
pub fn load_obj_bytes(bytes: &[u8], name: &str) -> Result<Mesh, GeoError> {
    if bytes.is_empty() {
        return Err(GeoError::EmptyMesh);
    }
    let text = std::str::from_utf8(bytes)
        .map_err(|_| GeoError::InvalidFormat("OBJ input is not valid UTF-8".to_string()))?;

    let mut cursor = Cursor::new(text.as_bytes());
    let load_opts = tobj::LoadOptions {
        triangulate: true,
        single_index: true,
        ..Default::default()
    };
    let (models, _mats) = tobj::load_obj_buf(&mut cursor, &load_opts, |_| {
        Err(tobj::LoadError::OpenFileFailed)
    })
    .map_err(|e| GeoError::InvalidFormat(format!("OBJ parse failure: {e}")))?;

    let mut tris = Vec::new();
    for model in models {
        let pos = &model.mesh.positions;
        let idx = &model.mesh.indices;
        for tri in idx.as_chunks::<3>().0 {
            let Some(i0) = (tri[0] as usize).checked_mul(3) else {
                continue;
            };
            let Some(i1) = (tri[1] as usize).checked_mul(3) else {
                continue;
            };
            let Some(i2) = (tri[2] as usize).checked_mul(3) else {
                continue;
            };
            if i0 + 2 >= pos.len() || i1 + 2 >= pos.len() || i2 + 2 >= pos.len() {
                continue;
            }
            tris.push([
                [pos[i0], pos[i0 + 1], pos[i0 + 2]],
                [pos[i1], pos[i1 + 1], pos[i1 + 2]],
                [pos[i2], pos[i2 + 1], pos[i2 + 2]],
            ]);
        }
    }
    Mesh::from_triangles(name, &tris)
}

/// Loads an `.stl`, `.obj`, `.3mf`, `.step`/`.stp`, or `.iges`/`.igs` mesh from bytes.
pub fn load_mesh_bytes(bytes: &[u8], filename: &str) -> Result<Mesh, GeoError> {
    let lower = filename.to_ascii_lowercase();
    if lower.ends_with(".3mf") || bytes.starts_with(b"PK\x03\x04") {
        let parts = crate::threemf::load_3mf_bytes(bytes, filename)?;
        return crate::threemf::merge_threemf_parts(&parts, filename);
    }
    if lower.ends_with(".step")
        || lower.ends_with(".stp")
        || bytes
            .get(..64)
            .and_then(|s| std::str::from_utf8(s).ok())
            .is_some_and(|h| h.to_ascii_uppercase().contains("ISO-10303-21"))
    {
        return crate::step_import::load_step_bytes(
            bytes,
            filename,
            crate::step_import::CadTessellationConfig::default(),
        );
    }
    if lower.ends_with(".iges") || lower.ends_with(".igs") {
        return crate::step_import::load_iges_bytes(
            bytes,
            filename,
            crate::step_import::CadTessellationConfig::default(),
        );
    }
    if lower.ends_with(".obj") {
        load_obj_bytes(bytes, filename)
    } else if lower.ends_with(".stl") {
        load_stl_bytes(bytes, filename)
    } else {
        load_stl_bytes(bytes, filename).or_else(|_| load_obj_bytes(bytes, filename))
    }
}

/// Loads a `.stl`, `.obj`, or `.3mf` file from disk on native platforms.
#[cfg(not(target_arch = "wasm32"))]
pub fn load_mesh_file(path: &Path) -> Result<Mesh, GeoError> {
    let bytes = std::fs::read(path).map_err(|e| GeoError::Io(e.to_string()))?;
    let name = path
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("mesh.stl");
    load_mesh_bytes(&bytes, name)
}
