//! Pure-Rust zero-panic `.3mf` (3D Manufacturing Format) multi-part ZIP + XML importer.
//!
//! Parses `3D/3dmodel.model` (or first `.model` entry) with unit conversion to meters,
//! recursive `<components>` assemblies, affine 12-float transforms, negative-determinant
//! winding correction, and `miniz_oxide` DEFLATE decompression (no C dependencies, `wasm32`-safe).

use crate::{GeoError, Mesh};
use glam::{Mat3, Mat4, Vec3};
use miniz_oxide::inflate::decompress_to_vec_with_limit;
use std::collections::HashMap;
#[cfg(not(target_arch = "wasm32"))]
use std::path::Path;

const MAX_ZIP_ENTRIES: usize = 4_096;
const MAX_DECOMPRESSED_BYTES: usize = 64 * 1024 * 1024;
const MAX_COMPONENT_DEPTH: usize = 16;

/// One extracted part instance from a `.3mf` archive, ready for `SceneTree` placement.
#[derive(Clone, Debug)]
pub struct ThreeMfPart {
    pub name: String,
    pub mesh: Mesh,
    /// Column-major 4x4 homogeneous transform matrix relative to original model units (already applied to `mesh`).
    pub transform_cols: [f32; 16],
}

#[inline]
fn read_u16_le(bytes: &[u8], off: usize) -> Option<u16> {
    let b = bytes.get(off..off + 2)?;
    Some(u16::from_le_bytes([b[0], b[1]]))
}

#[inline]
fn read_u32_le(bytes: &[u8], off: usize) -> Option<u32> {
    let b = bytes.get(off..off + 4)?;
    Some(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
}

fn find_eocd(bytes: &[u8]) -> Option<usize> {
    if bytes.len() < 22 {
        return None;
    }
    let min_pos = bytes.len().saturating_sub(22 + 65_535);
    let max_pos = bytes.len() - 22;
    for pos in (min_pos..=max_pos).rev() {
        if bytes[pos..pos + 4] == [0x50, 0x4b, 0x05, 0x06] {
            let comment_len = read_u16_le(bytes, pos + 20)? as usize;
            if pos + 22 + comment_len <= bytes.len() {
                return Some(pos);
            }
        }
    }
    None
}

fn normalize_zip_model_path(raw: &str) -> Option<String> {
    let s = raw.trim().replace('\\', "/");
    let mut parts = Vec::new();
    for seg in s.trim_start_matches('/').split('/') {
        if seg.is_empty() || seg == "." {
            continue;
        }
        if seg == ".." {
            return None;
        }
        parts.push(seg.to_ascii_lowercase());
    }
    if parts.is_empty() {
        None
    } else {
        Some(parts.join("/"))
    }
}

fn extract_zip_entry(
    bytes: &[u8],
    remaining_budget: &mut usize,
    predicate: impl Fn(&str) -> bool,
) -> Result<Vec<u8>, GeoError> {
    let eocd = find_eocd(bytes)
        .ok_or_else(|| GeoError::InvalidFormat("Not a valid ZIP / .3mf archive".to_string()))?;
    let total_entries = (read_u16_le(bytes, eocd + 10).unwrap_or(0) as usize).min(MAX_ZIP_ENTRIES);
    let cd_size = read_u32_le(bytes, eocd + 12).unwrap_or(0) as usize;
    let cd_offset = read_u32_le(bytes, eocd + 16).unwrap_or(0) as usize;
    let cd_end = cd_offset
        .checked_add(cd_size)
        .filter(|&e| e <= bytes.len())
        .ok_or_else(|| GeoError::InvalidFormat("Corrupt .3mf ZIP central directory".to_string()))?;

    let mut cur = cd_offset;
    for _ in 0..total_entries {
        if cur + 46 > cd_end || bytes.get(cur..cur + 4) != Some(&[0x50, 0x4b, 0x01, 0x02]) {
            break;
        }
        let method = read_u16_le(bytes, cur + 10).unwrap_or(u16::MAX);
        let comp_size = read_u32_le(bytes, cur + 20).unwrap_or(0) as usize;
        let uncomp_size = read_u32_le(bytes, cur + 24).unwrap_or(0) as usize;
        let name_len = read_u16_le(bytes, cur + 28).unwrap_or(0) as usize;
        let extra_len = read_u16_le(bytes, cur + 30).unwrap_or(0) as usize;
        let comment_len = read_u16_le(bytes, cur + 32).unwrap_or(0) as usize;
        let local_off = read_u32_le(bytes, cur + 42).unwrap_or(0) as usize;

        let name_end = cur + 46 + name_len;
        if name_end > cd_end {
            break;
        }
        let entry_name = String::from_utf8_lossy(&bytes[cur + 46..name_end]).into_owned();
        cur = name_end
            .saturating_add(extra_len)
            .saturating_add(comment_len)
            .min(cd_end);

        if !predicate(&entry_name) {
            continue;
        }
        let budget = *remaining_budget;
        if uncomp_size > MAX_DECOMPRESSED_BYTES || uncomp_size > budget || comp_size > bytes.len() {
            return Err(GeoError::InvalidFormat(
                ".3mf archive exceeds 64 MiB decompressed safety budget".to_string(),
            ));
        }
        if local_off + 30 > bytes.len()
            || bytes.get(local_off..local_off + 4) != Some(&[0x50, 0x4b, 0x03, 0x04])
        {
            return Err(GeoError::InvalidFormat(
                "Corrupt .3mf ZIP local file header".to_string(),
            ));
        }
        let l_name_len = read_u16_le(bytes, local_off + 26).unwrap_or(0) as usize;
        let l_extra_len = read_u16_le(bytes, local_off + 28).unwrap_or(0) as usize;
        let data_start = local_off
            .saturating_add(30)
            .saturating_add(l_name_len)
            .saturating_add(l_extra_len);
        let data_end = data_start
            .checked_add(comp_size)
            .filter(|&e| e <= bytes.len())
            .ok_or_else(|| {
                GeoError::InvalidFormat("Truncated .3mf compressed payload".to_string())
            })?;
        let payload = &bytes[data_start..data_end];

        let data = match method {
            0 => payload.to_vec(),
            8 => decompress_to_vec_with_limit(payload, budget)
                .map_err(|e| GeoError::InvalidFormat(format!(".3mf DEFLATE error: {e:?}")))?,
            other => {
                return Err(GeoError::InvalidFormat(format!(
                    "Unsupported .3mf ZIP compression method {other}"
                )));
            }
        };
        if data.len() > budget {
            return Err(GeoError::InvalidFormat(
                ".3mf archive exceeds 64 MiB decompressed safety budget".to_string(),
            ));
        }
        *remaining_budget = budget - data.len();
        return Ok(data);
    }

    Err(GeoError::InvalidFormat(
        "Requested .model entry not found inside .3mf archive".to_string(),
    ))
}

#[derive(Clone, Debug)]
struct ComponentRef {
    object_id: String,
    transform: Mat4,
    path: Option<String>,
}

#[derive(Clone, Debug)]
struct ModelObject {
    id: String,
    name: String,
    vertices: Vec<[f32; 3]>,
    triangles: Vec<[u32; 3]>,
    components: Vec<ComponentRef>,
}

#[derive(Clone, Debug)]
struct BuildItem {
    object_id: String,
    transform: Mat4,
    path: Option<String>,
}

fn unit_scale_to_meters(unit: &str) -> f32 {
    match unit.trim().to_ascii_lowercase().as_str() {
        "meter" | "meters" | "m" => 1.0,
        "centimeter" | "centimeters" | "cm" => 0.01,
        "millimeter" | "millimeters" | "mm" | "" => 0.001,
        "inch" | "inches" | "in" => 0.0254,
        "foot" | "feet" | "ft" => 0.3048,
        "micron" | "microns" => 1.0e-6,
        _ => 0.001,
    }
}

fn parse_3mf_transform(raw: Option<&str>) -> Mat4 {
    let Some(s) = raw else {
        return Mat4::IDENTITY;
    };
    let vals: Vec<f32> = s
        .split_whitespace()
        .filter_map(|t| t.parse::<f32>().ok().filter(|v| v.is_finite()))
        .collect();
    if vals.len() != 12 {
        return Mat4::IDENTITY;
    }
    // 3MF row-major affine 4x3 [m00 m01 m02  m10 m11 m12  m20 m21 m22  m30 m31 m32]
    // maps to glam column vectors [c0, c1, c2, translation].
    Mat4::from_cols_array(&[
        vals[0], vals[1], vals[2], 0.0, vals[3], vals[4], vals[5], 0.0, vals[6], vals[7], vals[8],
        0.0, vals[9], vals[10], vals[11], 1.0,
    ])
}

fn parse_xml_attributes(tag_body: &str) -> Vec<(String, String)> {
    let mut attrs = Vec::new();
    let bytes = tag_body.as_bytes();
    let mut i = 0usize;
    // Skip tag name
    while i < bytes.len() && !bytes[i].is_ascii_whitespace() && bytes[i] != b'/' && bytes[i] != b'>'
    {
        i += 1;
    }
    while i < bytes.len() {
        while i < bytes.len() && (bytes[i].is_ascii_whitespace() || bytes[i] == b'/') {
            i += 1;
        }
        if i >= bytes.len() || bytes[i] == b'>' {
            break;
        }
        let k_start = i;
        while i < bytes.len()
            && !bytes[i].is_ascii_whitespace()
            && bytes[i] != b'='
            && bytes[i] != b'>'
        {
            i += 1;
        }
        let raw_key = &tag_body[k_start..i];
        let key = raw_key
            .rsplit(':')
            .next()
            .unwrap_or(raw_key)
            .to_ascii_lowercase();
        while i < bytes.len() && bytes[i].is_ascii_whitespace() {
            i += 1;
        }
        if i >= bytes.len() || bytes[i] != b'=' {
            continue;
        }
        i += 1;
        while i < bytes.len() && bytes[i].is_ascii_whitespace() {
            i += 1;
        }
        if i >= bytes.len() {
            break;
        }
        let quote = bytes[i];
        if quote == b'"' || quote == b'\'' {
            i += 1;
            let v_start = i;
            while i < bytes.len() && bytes[i] != quote {
                i += 1;
            }
            attrs.push((key, tag_body[v_start..i].to_string()));
            if i < bytes.len() {
                i += 1;
            }
        } else {
            let v_start = i;
            while i < bytes.len() && !bytes[i].is_ascii_whitespace() && bytes[i] != b'>' {
                i += 1;
            }
            attrs.push((key, tag_body[v_start..i].to_string()));
        }
    }
    attrs
}

fn attr_get<'a>(attrs: &'a [(String, String)], key: &str) -> Option<&'a str> {
    attrs
        .iter()
        .find(|(k, _)| k == key)
        .map(|(_, v)| v.as_str())
}

type ParsedModelXml = (f32, HashMap<String, ModelObject>, Vec<BuildItem>);

fn parse_model_xml(xml: &str) -> Result<ParsedModelXml, GeoError> {
    let mut unit_scale = 0.001_f32;
    let mut objects: HashMap<String, ModelObject> = HashMap::new();
    let mut build_items: Vec<BuildItem> = Vec::new();
    let mut current_obj: Option<ModelObject> = None;
    let mut in_build = false;

    let bytes = xml.as_bytes();
    let mut pos = 0usize;
    while let Some(lt_rel) = bytes[pos..].iter().position(|&b| b == b'<') {
        let tag_start = pos + lt_rel + 1;
        if tag_start >= bytes.len() {
            break;
        }
        // Skip comments `<!-- ... -->` and processing instructions `<?...?>`
        if bytes[tag_start..].starts_with(b"!--") {
            if let Some(end_rel) = xml[tag_start..].find("-->") {
                pos = tag_start + end_rel + 3;
                continue;
            } else {
                break;
            }
        }
        if bytes[tag_start] == b'?' {
            if let Some(end_rel) = bytes[tag_start..].iter().position(|&b| b == b'>') {
                pos = tag_start + end_rel + 1;
                continue;
            } else {
                break;
            }
        }
        let Some(gt_rel) = bytes[tag_start..].iter().position(|&b| b == b'>') else {
            break;
        };
        let tag_raw = &xml[tag_start..tag_start + gt_rel];
        pos = tag_start + gt_rel + 1;

        let trimmed = tag_raw.trim();
        if trimmed.is_empty() {
            continue;
        }
        let is_closing = trimmed.starts_with('/');
        let is_self_closing = trimmed.ends_with('/');
        let name_tok = trimmed
            .trim_start_matches('/')
            .trim_end_matches('/')
            .split_whitespace()
            .next()
            .unwrap_or("");
        let tag_name = name_tok
            .rsplit(':')
            .next()
            .unwrap_or(name_tok)
            .to_ascii_lowercase();

        if is_closing {
            match tag_name.as_str() {
                "object" => {
                    if let Some(obj) = current_obj.take() {
                        objects.insert(obj.id.clone(), obj);
                    }
                }
                "build" => in_build = false,
                _ => {}
            }
            continue;
        }

        let attrs = parse_xml_attributes(trimmed);
        match tag_name.as_str() {
            "model" => {
                if let Some(u) = attr_get(&attrs, "unit") {
                    unit_scale = unit_scale_to_meters(u);
                }
            }
            "object" => {
                let id = attr_get(&attrs, "id").unwrap_or("0").to_string();
                let name = attr_get(&attrs, "name")
                    .filter(|s| !s.trim().is_empty())
                    .map(ToString::to_string)
                    .unwrap_or_else(|| format!("Part_{id}"));
                let obj = ModelObject {
                    id,
                    name,
                    vertices: Vec::new(),
                    triangles: Vec::new(),
                    components: Vec::new(),
                };
                if is_self_closing {
                    objects.insert(obj.id.clone(), obj);
                } else {
                    current_obj = Some(obj);
                }
            }
            "vertex" => {
                if let Some(obj) = &mut current_obj {
                    let x = attr_get(&attrs, "x").and_then(|s| s.parse::<f32>().ok());
                    let y = attr_get(&attrs, "y").and_then(|s| s.parse::<f32>().ok());
                    let z = attr_get(&attrs, "z").and_then(|s| s.parse::<f32>().ok());
                    if let (Some(x), Some(y), Some(z)) = (x, y, z) {
                        if x.is_finite() && y.is_finite() && z.is_finite() {
                            obj.vertices.push([x, y, z]);
                        }
                    }
                }
            }
            "triangle" => {
                if let Some(obj) = &mut current_obj {
                    let v1 = attr_get(&attrs, "v1").and_then(|s| s.parse::<u32>().ok());
                    let v2 = attr_get(&attrs, "v2").and_then(|s| s.parse::<u32>().ok());
                    let v3 = attr_get(&attrs, "v3").and_then(|s| s.parse::<u32>().ok());
                    if let (Some(v1), Some(v2), Some(v3)) = (v1, v2, v3) {
                        obj.triangles.push([v1, v2, v3]);
                    }
                }
            }
            "component" => {
                if let Some(obj) = &mut current_obj {
                    if let Some(oid) = attr_get(&attrs, "objectid") {
                        obj.components.push(ComponentRef {
                            object_id: oid.to_string(),
                            transform: parse_3mf_transform(attr_get(&attrs, "transform")),
                            path: attr_get(&attrs, "path").and_then(normalize_zip_model_path),
                        });
                    }
                }
            }
            "build" => {
                in_build = !is_self_closing;
            }
            "item" if in_build => {
                if let Some(oid) = attr_get(&attrs, "objectid") {
                    build_items.push(BuildItem {
                        object_id: oid.to_string(),
                        transform: parse_3mf_transform(attr_get(&attrs, "transform")),
                        path: attr_get(&attrs, "path").and_then(normalize_zip_model_path),
                    });
                }
            }
            _ => {}
        }
    }

    if let Some(obj) = current_obj.take() {
        objects.insert(obj.id.clone(), obj);
    }
    if objects.is_empty() && build_items.is_empty() {
        return Err(GeoError::EmptyMesh);
    }
    Ok((unit_scale, objects, build_items))
}

fn load_or_get_cached_model<'a>(
    bytes: &[u8],
    model_path: &str,
    remaining_budget: &mut usize,
    models: &'a mut HashMap<String, ParsedModelXml>,
) -> Option<&'a ParsedModelXml> {
    if !models.contains_key(model_path) {
        let raw = extract_zip_entry(bytes, remaining_budget, |name| {
            normalize_zip_model_path(name).as_deref() == Some(model_path)
        })
        .ok()?;
        let xml = std::str::from_utf8(&raw).ok()?;
        let parsed = parse_model_xml(xml).ok()?;
        models.insert(model_path.to_string(), parsed);
    }
    models.get(model_path)
}

#[allow(clippy::too_many_arguments)]
fn collect_object_parts(
    archive_bytes: &[u8],
    model_path: &str,
    object_id: &str,
    world_mat: Mat4,
    unit_scale: f32,
    label_hint: Option<&str>,
    remaining_budget: &mut usize,
    models: &mut HashMap<String, ParsedModelXml>,
    depth: usize,
    out: &mut Vec<ThreeMfPart>,
) {
    if depth >= MAX_COMPONENT_DEPTH {
        return;
    }
    let Some((local_unit_scale, obj)) = models
        .get(model_path)
        .and_then(|(us, objs, _)| objs.get(object_id).cloned().map(|o| (*us, o)))
    else {
        return;
    };

    if !obj.triangles.is_empty() && !obj.vertices.is_empty() {
        let lin = Mat3::from_mat4(world_mat);
        let flip_winding = lin.determinant() < 0.0;
        let mut raw_tris = Vec::with_capacity(obj.triangles.len());
        for &[i0, i1, i2] in &obj.triangles {
            let Some(&p0) = obj.vertices.get(i0 as usize) else {
                continue;
            };
            let Some(&p1) = obj.vertices.get(i1 as usize) else {
                continue;
            };
            let Some(&p2) = obj.vertices.get(i2 as usize) else {
                continue;
            };
            let v0 = (world_mat.transform_point3(Vec3::from_array(p0)) * unit_scale).to_array();
            let v1 = (world_mat.transform_point3(Vec3::from_array(p1)) * unit_scale).to_array();
            let v2 = (world_mat.transform_point3(Vec3::from_array(p2)) * unit_scale).to_array();
            if flip_winding {
                raw_tris.push([v0, v2, v1]);
            } else {
                raw_tris.push([v0, v1, v2]);
            }
        }
        let part_name = label_hint
            .filter(|_| obj.name.starts_with("Part_"))
            .unwrap_or(&obj.name);
        if let Ok(mesh) = Mesh::from_triangles(part_name, &raw_tris) {
            out.push(ThreeMfPart {
                name: mesh.name.clone(),
                mesh,
                transform_cols: world_mat.to_cols_array(),
            });
        }
    }

    for comp in &obj.components {
        let (target_model, child_world, child_scale) = if let Some(ext_path) = &comp.path {
            if let Some((ext_unit, _, _)) =
                load_or_get_cached_model(archive_bytes, ext_path, remaining_budget, models)
            {
                let ext_u = *ext_unit;
                let ratio = if local_unit_scale > 0.0 {
                    ext_u / local_unit_scale
                } else {
                    1.0
                };
                (
                    ext_path.as_str(),
                    world_mat * comp.transform * Mat4::from_scale(Vec3::splat(ratio)),
                    unit_scale,
                )
            } else {
                continue;
            }
        } else {
            (model_path, world_mat * comp.transform, unit_scale)
        };
        collect_object_parts(
            archive_bytes,
            target_model,
            &comp.object_id,
            child_world,
            child_scale,
            Some(&obj.name),
            remaining_budget,
            models,
            depth + 1,
            out,
        );
    }
}

/// Loads all 3D parts and transforms from `.3mf` archive bytes without panicking,
/// including Production Extension external `.model` references (`p:path`).
pub fn load_3mf_bytes(bytes: &[u8], fallback_name: &str) -> Result<Vec<ThreeMfPart>, GeoError> {
    let mut remaining_budget = MAX_DECOMPRESSED_BYTES;
    let model_bytes = extract_zip_entry(bytes, &mut remaining_budget, |name| {
        normalize_zip_model_path(name).as_deref() == Some("3d/3dmodel.model")
    })
    .or_else(|_| {
        remaining_budget = MAX_DECOMPRESSED_BYTES;
        extract_zip_entry(bytes, &mut remaining_budget, |name| {
            name.to_ascii_lowercase().ends_with(".model")
        })
    })?;

    let xml = std::str::from_utf8(&model_bytes)
        .map_err(|_| GeoError::InvalidFormat("3dmodel.model is not valid UTF-8".to_string()))?;
    let (root_unit_scale, root_objects, build_items) = parse_model_xml(xml)?;
    let root_key = "3d/3dmodel.model".to_string();
    let mut models: HashMap<String, ParsedModelXml> = HashMap::new();
    let root_obj_keys: Vec<String> = if build_items.is_empty() {
        let mut keys: Vec<String> = root_objects.keys().cloned().collect();
        keys.sort();
        keys
    } else {
        Vec::new()
    };
    models.insert(
        root_key.clone(),
        (root_unit_scale, root_objects, build_items.clone()),
    );

    let mut parts = Vec::new();
    if build_items.is_empty() {
        for key in &root_obj_keys {
            collect_object_parts(
                bytes,
                &root_key,
                key,
                Mat4::IDENTITY,
                root_unit_scale,
                Some(fallback_name),
                &mut remaining_budget,
                &mut models,
                0,
                &mut parts,
            );
        }
    } else {
        for (idx, item) in build_items.iter().enumerate() {
            let hint = if build_items.len() == 1 {
                Some(fallback_name)
            } else {
                None
            };
            let before = parts.len();
            let (target_model, item_world) = if let Some(ext_path) = &item.path {
                if let Some((ext_unit, _, _)) =
                    load_or_get_cached_model(bytes, ext_path, &mut remaining_budget, &mut models)
                {
                    let ratio = if root_unit_scale > 0.0 {
                        *ext_unit / root_unit_scale
                    } else {
                        1.0
                    };
                    (
                        ext_path.as_str(),
                        item.transform * Mat4::from_scale(Vec3::splat(ratio)),
                    )
                } else {
                    continue;
                }
            } else {
                (root_key.as_str(), item.transform)
            };
            collect_object_parts(
                bytes,
                target_model,
                &item.object_id,
                item_world,
                root_unit_scale,
                hint,
                &mut remaining_budget,
                &mut models,
                0,
                &mut parts,
            );
            if build_items.len() > 1 {
                for (sub_i, p) in parts[before..].iter_mut().enumerate() {
                    if p.name.starts_with("Part_") && sub_i == 0 {
                        p.name = format!("Part_{}", idx + 1);
                    }
                }
            }
        }
    }

    if parts.is_empty() {
        return Err(GeoError::EmptyMesh);
    }
    Ok(parts)
}

/// Loads `.3mf` assembly from disk on native platforms.
#[cfg(not(target_arch = "wasm32"))]
pub fn load_3mf_file(path: &Path) -> Result<Vec<ThreeMfPart>, GeoError> {
    let bytes = std::fs::read(path).map_err(|e| GeoError::Io(e.to_string()))?;
    let name = path
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("assembly.3mf");
    load_3mf_bytes(&bytes, name)
}

/// Merges multiple `ThreeMfPart`s into one welded single-mesh representation (used by single-mesh loaders).
pub fn merge_threemf_parts(parts: &[ThreeMfPart], name: &str) -> Result<Mesh, GeoError> {
    let mut raw_tris = Vec::new();
    for part in parts {
        for &[i0, i1, i2] in &part.mesh.indices {
            if let (Some(&v0), Some(&v1), Some(&v2)) = (
                part.mesh.vertices.get(i0 as usize),
                part.mesh.vertices.get(i1 as usize),
                part.mesh.vertices.get(i2 as usize),
            ) {
                raw_tris.push([v0, v1, v2]);
            }
        }
    }
    Mesh::from_triangles(name, &raw_tris)
}

/// Writes an uncompressed valid `.3mf` archive (meter units) from `(name, mesh, row_major_4x3_transform)` tuples.
/// Useful for deterministic testing and `.3mf` export.
#[must_use]
pub fn write_stored_3mf_bytes(parts: &[(&str, &Mesh, [f32; 12])]) -> Vec<u8> {
    use std::fmt::Write as _;
    let mut xml = String::from(
        "<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n\
         <model unit=\"meter\" xmlns=\"http://schemas.microsoft.com/3dmanufacturing/core/2015/02\">\n\
         <resources>\n",
    );
    let mut items = String::new();
    for (idx, (name, mesh, tf)) in parts.iter().enumerate() {
        let oid = idx + 1;
        let _ = writeln!(
            xml,
            "  <object id=\"{oid}\" name=\"{name}\" type=\"model\">\n    <mesh>\n      <vertices>"
        );
        for v in &mesh.vertices {
            let _ = writeln!(
                xml,
                "        <vertex x=\"{}\" y=\"{}\" z=\"{}\"/>",
                v[0], v[1], v[2]
            );
        }
        xml.push_str("      </vertices>\n      <triangles>\n");
        for t in &mesh.indices {
            let _ = writeln!(
                xml,
                "        <triangle v1=\"{}\" v2=\"{}\" v3=\"{}\"/>",
                t[0], t[1], t[2]
            );
        }
        xml.push_str("      </triangles>\n    </mesh>\n  </object>\n");
        let tf_str = tf.map(|v| format!("{v}")).join(" ");
        let _ = writeln!(
            items,
            "    <item objectid=\"{oid}\" transform=\"{tf_str}\"/>"
        );
    }
    xml.push_str("</resources>\n<build>\n");
    xml.push_str(&items);
    xml.push_str("</build>\n</model>\n");

    let entry_name = b"3D/3dmodel.model";
    let payload = xml.as_bytes();
    let crc = crc32_ieee(payload);
    let mut zip = Vec::with_capacity(payload.len() + 256);

    // Local file header
    let local_offset = zip.len() as u32;
    zip.extend_from_slice(&0x0403_4b50_u32.to_le_bytes());
    zip.extend_from_slice(&20_u16.to_le_bytes()); // version needed
    zip.extend_from_slice(&0_u16.to_le_bytes()); // flags
    zip.extend_from_slice(&0_u16.to_le_bytes()); // method = 0 (stored)
    zip.extend_from_slice(&0_u16.to_le_bytes()); // time
    zip.extend_from_slice(&0_u16.to_le_bytes()); // date
    zip.extend_from_slice(&crc.to_le_bytes());
    zip.extend_from_slice(&(payload.len() as u32).to_le_bytes());
    zip.extend_from_slice(&(payload.len() as u32).to_le_bytes());
    zip.extend_from_slice(&(entry_name.len() as u16).to_le_bytes());
    zip.extend_from_slice(&0_u16.to_le_bytes());
    zip.extend_from_slice(entry_name);
    zip.extend_from_slice(payload);

    // Central directory header
    let cd_offset = zip.len() as u32;
    zip.extend_from_slice(&0x0201_4b50_u32.to_le_bytes());
    zip.extend_from_slice(&20_u16.to_le_bytes());
    zip.extend_from_slice(&20_u16.to_le_bytes());
    zip.extend_from_slice(&0_u16.to_le_bytes());
    zip.extend_from_slice(&0_u16.to_le_bytes());
    zip.extend_from_slice(&0_u16.to_le_bytes());
    zip.extend_from_slice(&0_u16.to_le_bytes());
    zip.extend_from_slice(&crc.to_le_bytes());
    zip.extend_from_slice(&(payload.len() as u32).to_le_bytes());
    zip.extend_from_slice(&(payload.len() as u32).to_le_bytes());
    zip.extend_from_slice(&(entry_name.len() as u16).to_le_bytes());
    zip.extend_from_slice(&0_u16.to_le_bytes());
    zip.extend_from_slice(&0_u16.to_le_bytes());
    zip.extend_from_slice(&0_u16.to_le_bytes());
    zip.extend_from_slice(&0_u16.to_le_bytes());
    zip.extend_from_slice(&0_u32.to_le_bytes());
    zip.extend_from_slice(&local_offset.to_le_bytes());
    zip.extend_from_slice(entry_name);

    let cd_size = (zip.len() as u32) - cd_offset;
    // EOCD
    zip.extend_from_slice(&0x0605_4b50_u32.to_le_bytes());
    zip.extend_from_slice(&0_u16.to_le_bytes());
    zip.extend_from_slice(&0_u16.to_le_bytes());
    zip.extend_from_slice(&1_u16.to_le_bytes());
    zip.extend_from_slice(&1_u16.to_le_bytes());
    zip.extend_from_slice(&cd_size.to_le_bytes());
    zip.extend_from_slice(&cd_offset.to_le_bytes());
    zip.extend_from_slice(&0_u16.to_le_bytes());
    zip
}

fn crc32_ieee(data: &[u8]) -> u32 {
    let mut crc = 0xffff_ffff_u32;
    for &b in data {
        crc ^= u32::from(b);
        for _ in 0..8 {
            let mask = (crc & 1).wrapping_neg();
            crc = (crc >> 1) ^ (0xedb8_8320 & mask);
        }
    }
    !crc
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::generate_cube;

    #[test]
    fn threemf_multipart_transforms_and_zero_panic_fuzz() {
        let cube = generate_cube(1.0);
        let sphere_like = crate::generate_sphere(0.4, 10, 20);
        let tf_a = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 2.5, 0.0, 0.0];
        let tf_b = [0.0, 1.0, 0.0, -1.0, 0.0, 0.0, 0.0, 0.0, 1.5, 0.0, -1.0, 3.0];
        let bytes =
            write_stored_3mf_bytes(&[("BoxPart", &cube, tf_a), ("WingPart", &sphere_like, tf_b)]);

        let parts = load_3mf_bytes(&bytes, "test_asm.3mf").expect("valid multi-part 3mf");
        assert_eq!(parts.len(), 2);
        assert_eq!(parts[0].name, "BoxPart");
        assert_eq!(parts[1].name, "WingPart");
        // Verify translation on BoxPart center: +2.5 along X
        assert!((parts[0].mesh.center().x - 2.5).abs() < 1e-4);
        assert!((parts[1].mesh.center().y + 1.0).abs() < 1e-4);
        assert!((parts[1].mesh.center().z - 3.0).abs() < 1e-4);

        // Corrupt / truncated / forged buffers must return Err, never panic
        assert!(load_3mf_bytes(b"", "empty.3mf").is_err());
        assert!(load_3mf_bytes(&bytes[..32], "trunc.3mf").is_err());
        let mut state = 0x1234_5678_9abc_def0_u64;
        for i in 0..200 {
            let len = (i * 29) % 400;
            let mut buf = vec![0_u8; len];
            for slot in &mut buf {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                *slot = (state & 0xff) as u8;
            }
            let _ = load_3mf_bytes(&buf, "fuzz.3mf");
        }
    }

    fn build_multi_entry_zip(entries: &[(&str, &[u8])]) -> Vec<u8> {
        let mut zip = Vec::new();
        let mut central = Vec::new();
        for &(name, payload) in entries {
            let crc = crc32_ieee(payload);
            let local_off = zip.len() as u32;
            let name_b = name.as_bytes();
            zip.extend_from_slice(&0x0403_4b50_u32.to_le_bytes());
            zip.extend_from_slice(&20_u16.to_le_bytes());
            zip.extend_from_slice(&0_u16.to_le_bytes());
            zip.extend_from_slice(&0_u16.to_le_bytes());
            zip.extend_from_slice(&0_u16.to_le_bytes());
            zip.extend_from_slice(&0_u16.to_le_bytes());
            zip.extend_from_slice(&crc.to_le_bytes());
            zip.extend_from_slice(&(payload.len() as u32).to_le_bytes());
            zip.extend_from_slice(&(payload.len() as u32).to_le_bytes());
            zip.extend_from_slice(&(name_b.len() as u16).to_le_bytes());
            zip.extend_from_slice(&0_u16.to_le_bytes());
            zip.extend_from_slice(name_b);
            zip.extend_from_slice(payload);

            central.extend_from_slice(&0x0201_4b50_u32.to_le_bytes());
            central.extend_from_slice(&20_u16.to_le_bytes());
            central.extend_from_slice(&20_u16.to_le_bytes());
            central.extend_from_slice(&0_u16.to_le_bytes());
            central.extend_from_slice(&0_u16.to_le_bytes());
            central.extend_from_slice(&0_u16.to_le_bytes());
            central.extend_from_slice(&0_u16.to_le_bytes());
            central.extend_from_slice(&crc.to_le_bytes());
            central.extend_from_slice(&(payload.len() as u32).to_le_bytes());
            central.extend_from_slice(&(payload.len() as u32).to_le_bytes());
            central.extend_from_slice(&(name_b.len() as u16).to_le_bytes());
            central.extend_from_slice(&0_u16.to_le_bytes());
            central.extend_from_slice(&0_u16.to_le_bytes());
            central.extend_from_slice(&0_u16.to_le_bytes());
            central.extend_from_slice(&0_u16.to_le_bytes());
            central.extend_from_slice(&0_u32.to_le_bytes());
            central.extend_from_slice(&local_off.to_le_bytes());
            central.extend_from_slice(name_b);
        }
        let cd_off = zip.len() as u32;
        let cd_len = central.len() as u32;
        zip.extend_from_slice(&central);
        let n = entries.len() as u16;
        zip.extend_from_slice(&0x0605_4b50_u32.to_le_bytes());
        zip.extend_from_slice(&0_u16.to_le_bytes());
        zip.extend_from_slice(&0_u16.to_le_bytes());
        zip.extend_from_slice(&n.to_le_bytes());
        zip.extend_from_slice(&n.to_le_bytes());
        zip.extend_from_slice(&cd_len.to_le_bytes());
        zip.extend_from_slice(&cd_off.to_le_bytes());
        zip.extend_from_slice(&0_u16.to_le_bytes());
        zip
    }

    #[test]
    fn threemf_production_extension_external_model_components() {
        let part_a_xml = r#"<?xml version="1.0" encoding="UTF-8"?>
<model unit="millimeter" xmlns="http://schemas.microsoft.com/3dmanufacturing/core/2015/02">
  <resources>
    <object id="1" name="ExternalWing" type="model">
      <mesh>
        <vertices>
          <vertex x="-1" y="-1" z="-1"/>
          <vertex x="1" y="-1" z="-1"/>
          <vertex x="1" y="1" z="-1"/>
          <vertex x="-1" y="1" z="-1"/>
          <vertex x="-1" y="-1" z="1"/>
          <vertex x="1" y="-1" z="1"/>
          <vertex x="1" y="1" z="1"/>
          <vertex x="-1" y="1" z="1"/>
        </vertices>
        <triangles>
          <triangle v1="0" v2="2" v3="1"/><triangle v1="0" v2="3" v3="2"/>
          <triangle v1="4" v2="5" v3="6"/><triangle v1="4" v2="6" v3="7"/>
          <triangle v1="0" v2="1" v3="5"/><triangle v1="0" v2="5" v3="4"/>
          <triangle v1="2" v2="3" v3="7"/><triangle v1="2" v2="7" v3="6"/>
          <triangle v1="0" v2="4" v3="7"/><triangle v1="0" v2="7" v3="3"/>
          <triangle v1="1" v2="2" v3="6"/><triangle v1="1" v2="6" v3="5"/>
        </triangles>
      </mesh>
    </object>
  </resources>
</model>"#;
        let part_b_xml = r#"<?xml version="1.0" encoding="UTF-8"?>
<model unit="meter" xmlns="http://schemas.microsoft.com/3dmanufacturing/core/2015/02">
  <resources>
    <object id="2" name="MeterPod" type="model">
      <mesh>
        <vertices>
          <vertex x="-0.5" y="-0.5" z="-0.5"/>
          <vertex x="0.5" y="-0.5" z="-0.5"/>
          <vertex x="0.5" y="0.5" z="-0.5"/>
          <vertex x="-0.5" y="0.5" z="-0.5"/>
          <vertex x="-0.5" y="-0.5" z="0.5"/>
          <vertex x="0.5" y="-0.5" z="0.5"/>
          <vertex x="0.5" y="0.5" z="0.5"/>
          <vertex x="-0.5" y="0.5" z="0.5"/>
        </vertices>
        <triangles>
          <triangle v1="0" v2="2" v3="1"/><triangle v1="0" v2="3" v3="2"/>
          <triangle v1="4" v2="5" v3="6"/><triangle v1="4" v2="6" v3="7"/>
          <triangle v1="0" v2="1" v3="5"/><triangle v1="0" v2="5" v3="4"/>
          <triangle v1="2" v2="3" v3="7"/><triangle v1="2" v2="7" v3="6"/>
          <triangle v1="0" v2="4" v3="7"/><triangle v1="0" v2="7" v3="3"/>
          <triangle v1="1" v2="2" v3="6"/><triangle v1="1" v2="6" v3="5"/>
        </triangles>
      </mesh>
    </object>
  </resources>
</model>"#;
        let root_xml = r#"<?xml version="1.0" encoding="UTF-8"?>
<model unit="meter" xmlns="http://schemas.microsoft.com/3dmanufacturing/core/2015/02" xmlns:p="http://schemas.microsoft.com/3dmanufacturing/production/2015/06">
  <resources>
    <object id="10" name="ParentAssembly" type="model">
      <components>
        <component objectid="1" p:path="/3D/Objects/part_a.model" transform="1 0 0 0 1 0 0 0 1 4.0 0.0 0.0"/>
        <component objectid="99" p:path="/../evil.model"/>
      </components>
    </object>
  </resources>
  <build>
    <item objectid="10" transform="1 0 0 0 1 0 0 0 1 0.0 1.0 0.0"/>
    <item objectid="2" p:path="/3D/Objects/part_b.model" transform="1 0 0 0 1 0 0 0 1 0.0 -2.0 3.0"/>
  </build>
</model>"#;
        let bytes = build_multi_entry_zip(&[
            ("3D/Objects/part_a.model", part_a_xml.as_bytes()),
            ("3D/Objects/part_b.model", part_b_xml.as_bytes()),
            ("3D/3dmodel.model", root_xml.as_bytes()),
        ]);

        let parts = load_3mf_bytes(&bytes, "prod.3mf").expect("Production 3mf load");
        assert_eq!(parts.len(), 2);
        assert_eq!(parts[0].name, "ExternalWing");
        assert!((parts[0].mesh.center().x - 4.0).abs() < 1e-4);
        assert!((parts[0].mesh.center().y - 1.0).abs() < 1e-4);
        assert!((parts[0].mesh.extent().x - 0.002).abs() < 1e-5);
        assert_eq!(parts[1].name, "MeterPod");
        assert!((parts[1].mesh.center().y + 2.0).abs() < 1e-4);
        assert!((parts[1].mesh.center().z - 3.0).abs() < 1e-4);
        assert!((parts[1].mesh.extent().x - 1.0).abs() < 1e-4);
    }
}
