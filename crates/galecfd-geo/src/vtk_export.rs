//! ParaView / VTK XML exporters (`.vti` ImageData for 3D structured volumes and `.vtp` PolyData
//! for triangulated surfaces with point/cell engineering fields) plus pure-Rust validation readers.

use crate::{GeoError, Mesh};
use std::fmt::Write as _;

/// A named scalar (`components = 1`) or 3D vector (`components = 3`) data array for VTK XML output.
#[derive(Clone, Debug)]
pub struct VtkDataArray<'a> {
    pub name: &'a str,
    pub components: usize,
    pub values: &'a [f32],
}

impl<'a> VtkDataArray<'a> {
    #[must_use]
    pub const fn scalar(name: &'a str, values: &'a [f32]) -> Self {
        Self {
            name,
            components: 1,
            values,
        }
    }

    #[must_use]
    pub const fn vector3(name: &'a str, values: &'a [f32]) -> Self {
        Self {
            name,
            components: 3,
            values,
        }
    }
}

/// Encoding format for VTK XML `<DataArray>` payloads.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum VtkEncoding {
    /// Human-readable space-separated ASCII floats/integers.
    Ascii,
    /// Compact little-endian IEEE-754 binary encoded as standard VTK inline Base64 (`header_type="UInt32"`).
    #[default]
    BinaryBase64,
}

fn xml_escape(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    for ch in raw.chars() {
        match ch {
            '&' => out.push_str("&amp;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            '"' => out.push_str("&quot;"),
            '\'' => out.push_str("&apos;"),
            c => out.push(c),
        }
    }
    out
}

const B64_TABLE: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";

/// Pure-Rust standard Base64 encoder (used for compact VTK XML inline binary payloads).
#[must_use]
pub fn base64_encode(input: &[u8]) -> String {
    let mut out = String::with_capacity(input.len().div_ceil(3) * 4);
    let mut i = 0;
    while i + 3 <= input.len() {
        let n = ((input[i] as u32) << 16) | ((input[i + 1] as u32) << 8) | (input[i + 2] as u32);
        out.push(B64_TABLE[((n >> 18) & 63) as usize] as char);
        out.push(B64_TABLE[((n >> 12) & 63) as usize] as char);
        out.push(B64_TABLE[((n >> 6) & 63) as usize] as char);
        out.push(B64_TABLE[(n & 63) as usize] as char);
        i += 3;
    }
    let rem = input.len() - i;
    if rem == 1 {
        let n = (input[i] as u32) << 16;
        out.push(B64_TABLE[((n >> 18) & 63) as usize] as char);
        out.push(B64_TABLE[((n >> 12) & 63) as usize] as char);
        out.push('=');
        out.push('=');
    } else if rem == 2 {
        let n = ((input[i] as u32) << 16) | ((input[i + 1] as u32) << 8);
        out.push(B64_TABLE[((n >> 18) & 63) as usize] as char);
        out.push(B64_TABLE[((n >> 12) & 63) as usize] as char);
        out.push(B64_TABLE[((n >> 6) & 63) as usize] as char);
        out.push('=');
    }
    out
}

/// Pure-Rust standard Base64 decoder (for verifying round-trip VTK binary payloads).
pub fn base64_decode(input: &str) -> Result<Vec<u8>, GeoError> {
    let mut vals = Vec::with_capacity(input.len());
    for b in input.bytes() {
        if b.is_ascii_whitespace() {
            continue;
        }
        if b == b'=' {
            vals.push(255u8);
            continue;
        }
        let v = match b {
            b'A'..=b'Z' => b - b'A',
            b'a'..=b'z' => b - b'a' + 26,
            b'0'..=b'9' => b - b'0' + 52,
            b'+' => 62,
            b'/' => 63,
            _ => {
                return Err(GeoError::InvalidFormat(format!(
                    "Invalid Base64 byte 0x{b:02x}"
                )));
            }
        };
        vals.push(v);
    }
    if !vals.len().is_multiple_of(4) {
        return Err(GeoError::InvalidFormat(
            "Base64 length is not a multiple of 4".to_string(),
        ));
    }
    let mut out = Vec::with_capacity((vals.len() / 4) * 3);
    for &[a, b, c, d] in vals.as_chunks::<4>().0 {
        if a == 255 || b == 255 {
            return Err(GeoError::InvalidFormat(
                "Invalid Base64 padding".to_string(),
            ));
        }
        out.push((a << 2) | (b >> 4));
        if c != 255 {
            out.push((b << 4) | (c >> 2));
            if d != 255 {
                out.push((c << 6) | d);
            }
        }
    }
    Ok(out)
}

fn write_f32_data_array(
    xml: &mut String,
    indent: &str,
    name: &str,
    components: usize,
    values: &[f32],
    encoding: VtkEncoding,
) {
    let safe_name = xml_escape(name);
    let fmt = match encoding {
        VtkEncoding::Ascii => "ascii",
        VtkEncoding::BinaryBase64 => "binary",
    };
    let _ = writeln!(
        xml,
        "{indent}<DataArray type=\"Float32\" Name=\"{safe_name}\" NumberOfComponents=\"{components}\" format=\"{fmt}\">"
    );
    match encoding {
        VtkEncoding::Ascii => {
            xml.push_str(indent);
            xml.push_str("  ");
            for (i, &v) in values.iter().enumerate() {
                let clean = if v.is_finite() { v } else { 0.0 };
                if i > 0 {
                    xml.push(' ');
                }
                let _ = write!(xml, "{clean:.7}");
            }
            xml.push('\n');
        }
        VtkEncoding::BinaryBase64 => {
            let payload_bytes = (values.len() * 4) as u32;
            let mut raw = Vec::with_capacity(4 + payload_bytes as usize);
            raw.extend_from_slice(&payload_bytes.to_le_bytes());
            for &v in values {
                let clean = if v.is_finite() { v } else { 0.0 };
                raw.extend_from_slice(&clean.to_le_bytes());
            }
            xml.push_str(indent);
            xml.push_str("  ");
            xml.push_str(&base64_encode(&raw));
            xml.push('\n');
        }
    }
    let _ = writeln!(xml, "{indent}</DataArray>");
}

fn write_u32_data_array(
    xml: &mut String,
    indent: &str,
    name: &str,
    values: &[u32],
    encoding: VtkEncoding,
) {
    let safe_name = xml_escape(name);
    let fmt = match encoding {
        VtkEncoding::Ascii => "ascii",
        VtkEncoding::BinaryBase64 => "binary",
    };
    let _ = writeln!(
        xml,
        "{indent}<DataArray type=\"UInt32\" Name=\"{safe_name}\" format=\"{fmt}\">"
    );
    match encoding {
        VtkEncoding::Ascii => {
            xml.push_str(indent);
            xml.push_str("  ");
            for (i, &v) in values.iter().enumerate() {
                if i > 0 {
                    xml.push(' ');
                }
                let _ = write!(xml, "{v}");
            }
            xml.push('\n');
        }
        VtkEncoding::BinaryBase64 => {
            let payload_bytes = (values.len() * 4) as u32;
            let mut raw = Vec::with_capacity(4 + payload_bytes as usize);
            raw.extend_from_slice(&payload_bytes.to_le_bytes());
            for &v in values {
                raw.extend_from_slice(&v.to_le_bytes());
            }
            xml.push_str(indent);
            xml.push_str("  ");
            xml.push_str(&base64_encode(&raw));
            xml.push('\n');
        }
    }
    let _ = writeln!(xml, "{indent}</DataArray>");
}

/// Exports a 3D uniform structured lattice (`nx × ny × nz`) with arbitrary named scalar/vector fields
/// to ParaView **VTK XML ImageData (`.vti`)**.
///
/// Array indexing follows standard VTK & GaleCFD order `x + nx * (y + ny * z)` (X fastest).
pub fn write_vti_string(
    dims: [u32; 3],
    origin_m: [f64; 3],
    spacing_m: [f64; 3],
    point_arrays: &[VtkDataArray<'_>],
    encoding: VtkEncoding,
) -> Result<String, GeoError> {
    let [nx, ny, nz] = dims;
    if nx == 0 || ny == 0 || nz == 0 {
        return Err(GeoError::InvalidFormat(
            "VTI grid dimensions must all be >= 1".to_string(),
        ));
    }
    let n_points = (nx as usize)
        .checked_mul(ny as usize)
        .and_then(|v| v.checked_mul(nz as usize))
        .ok_or_else(|| GeoError::InvalidFormat("VTI grid point count overflow".to_string()))?;

    for arr in point_arrays {
        if arr.components == 0 || arr.components > 9 {
            return Err(GeoError::InvalidFormat(format!(
                "VTI array `{}` has invalid component count {}",
                arr.name, arr.components
            )));
        }
        let expected = n_points * arr.components;
        if arr.values.len() != expected {
            return Err(GeoError::InvalidFormat(format!(
                "VTI array `{}` length {} != expected {expected} ({nx}x{ny}x{nz} * {})",
                arr.name,
                arr.values.len(),
                arr.components
            )));
        }
    }

    let mut xml = String::with_capacity(1024 + n_points * 8);
    writeln!(xml, "<?xml version=\"1.0\"?>").unwrap();
    writeln!(
        xml,
        "<VTKFile type=\"ImageData\" version=\"1.0\" byte_order=\"LittleEndian\" header_type=\"UInt32\">"
    )
    .unwrap();
    let ex = nx - 1;
    let ey = ny - 1;
    let ez = nz - 1;
    writeln!(
        xml,
        "  <ImageData WholeExtent=\"0 {ex} 0 {ey} 0 {ez}\" Origin=\"{:.9} {:.9} {:.9}\" Spacing=\"{:.9} {:.9} {:.9}\">",
        origin_m[0], origin_m[1], origin_m[2], spacing_m[0], spacing_m[1], spacing_m[2]
    )
    .unwrap();
    writeln!(xml, "    <Piece Extent=\"0 {ex} 0 {ey} 0 {ez}\">").unwrap();
    writeln!(xml, "      <PointData>").unwrap();
    for arr in point_arrays {
        write_f32_data_array(
            &mut xml,
            "        ",
            arr.name,
            arr.components,
            arr.values,
            encoding,
        );
    }
    writeln!(xml, "      </PointData>").unwrap();
    writeln!(xml, "      <CellData/>").unwrap();
    writeln!(xml, "    </Piece>").unwrap();
    writeln!(xml, "  </ImageData>").unwrap();
    writeln!(xml, "</VTKFile>").unwrap();
    Ok(xml)
}

/// Exports a triangulated surface [`Mesh`] with per-vertex (`point_arrays`) and per-triangle
/// (`cell_arrays`) engineering fields (`p`, `Cp`, `tau_w`, `T_w`, `h`, `y_plus`, etc.) to
/// ParaView **VTK XML PolyData (`.vtp`)**.
pub fn write_vtp_string(
    mesh: &Mesh,
    point_arrays: &[VtkDataArray<'_>],
    cell_arrays: &[VtkDataArray<'_>],
    encoding: VtkEncoding,
) -> Result<String, GeoError> {
    let n_pts = mesh.vertices.len();
    let n_polys = mesh.indices.len();
    if n_pts == 0 || n_polys == 0 {
        return Err(GeoError::EmptyMesh);
    }
    for arr in point_arrays {
        if arr.components == 0 || arr.values.len() != n_pts * arr.components {
            return Err(GeoError::InvalidFormat(format!(
                "VTP PointData `{}` length {} != {n_pts} * {}",
                arr.name,
                arr.values.len(),
                arr.components
            )));
        }
    }
    for arr in cell_arrays {
        if arr.components == 0 || arr.values.len() != n_polys * arr.components {
            return Err(GeoError::InvalidFormat(format!(
                "VTP CellData `{}` length {} != {n_polys} * {}",
                arr.name,
                arr.values.len(),
                arr.components
            )));
        }
    }

    let mut coords = Vec::with_capacity(n_pts * 3);
    for v in &mesh.vertices {
        coords.extend_from_slice(v);
    }
    let mut normals = Vec::with_capacity(n_pts * 3);
    for n in &mesh.normals {
        normals.extend_from_slice(n);
    }
    let mut conn = Vec::with_capacity(n_polys * 3);
    let mut offsets = Vec::with_capacity(n_polys);
    for (ti, tri) in mesh.indices.iter().enumerate() {
        conn.push(tri[0]);
        conn.push(tri[1]);
        conn.push(tri[2]);
        offsets.push(((ti + 1) * 3) as u32);
    }

    let mut xml = String::with_capacity(1024 + n_pts * 24 + n_polys * 24);
    writeln!(xml, "<?xml version=\"1.0\"?>").unwrap();
    writeln!(
        xml,
        "<VTKFile type=\"PolyData\" version=\"1.0\" byte_order=\"LittleEndian\" header_type=\"UInt32\">"
    )
    .unwrap();
    writeln!(xml, "  <PolyData>").unwrap();
    writeln!(
        xml,
        "    <Piece NumberOfPoints=\"{n_pts}\" NumberOfVerts=\"0\" NumberOfLines=\"0\" NumberOfStrips=\"0\" NumberOfPolys=\"{n_polys}\">"
    )
    .unwrap();

    writeln!(xml, "      <PointData Normals=\"Normals\">").unwrap();
    if normals.len() == n_pts * 3 {
        write_f32_data_array(&mut xml, "        ", "Normals", 3, &normals, encoding);
    }
    for arr in point_arrays {
        write_f32_data_array(
            &mut xml,
            "        ",
            arr.name,
            arr.components,
            arr.values,
            encoding,
        );
    }
    writeln!(xml, "      </PointData>").unwrap();

    writeln!(xml, "      <CellData>").unwrap();
    for arr in cell_arrays {
        write_f32_data_array(
            &mut xml,
            "        ",
            arr.name,
            arr.components,
            arr.values,
            encoding,
        );
    }
    writeln!(xml, "      </CellData>").unwrap();

    writeln!(xml, "      <Points>").unwrap();
    write_f32_data_array(&mut xml, "        ", "Points", 3, &coords, encoding);
    writeln!(xml, "      </Points>").unwrap();

    writeln!(xml, "      <Polys>").unwrap();
    write_u32_data_array(&mut xml, "        ", "connectivity", &conn, encoding);
    write_u32_data_array(&mut xml, "        ", "offsets", &offsets, encoding);
    writeln!(xml, "      </Polys>").unwrap();

    writeln!(xml, "    </Piece>").unwrap();
    writeln!(xml, "  </PolyData>").unwrap();
    writeln!(xml, "</VTKFile>").unwrap();
    Ok(xml)
}

/// Decodes an inline `<DataArray type="Float32" Name="...">` block from a VTK XML document
/// (supports both `ascii` and `binary` Base64 encodings) for round-trip verification.
pub fn extract_vtk_f32_array(xml: &str, array_name: &str) -> Result<Vec<f32>, GeoError> {
    let needle = format!("Name=\"{}\"", xml_escape(array_name));
    let pos = xml
        .find(&needle)
        .ok_or_else(|| GeoError::InvalidFormat(format!("VTK array `{array_name}` not found")))?;
    let tag_start = xml[..pos]
        .rfind('<')
        .ok_or_else(|| GeoError::InvalidFormat("Malformed VTK XML tag".to_string()))?;
    let tag_end = xml[pos..]
        .find('>')
        .map(|d| pos + d)
        .ok_or_else(|| GeoError::InvalidFormat("Unterminated VTK DataArray tag".to_string()))?;
    let header = &xml[tag_start..=tag_end];
    let body_start = tag_end + 1;
    let body_end = xml[body_start..]
        .find("</DataArray>")
        .map(|d| body_start + d)
        .ok_or_else(|| GeoError::InvalidFormat("Missing </DataArray>".to_string()))?;
    let body = xml[body_start..body_end].trim();

    if header.contains("format=\"ascii\"") {
        let mut out = Vec::new();
        for tok in body.split_whitespace() {
            let v: f32 = tok.parse().map_err(|_| {
                GeoError::InvalidFormat(format!("Invalid float `{tok}` in VTK ASCII array"))
            })?;
            out.push(v);
        }
        Ok(out)
    } else if header.contains("format=\"binary\"") {
        let raw = base64_decode(body)?;
        if raw.len() < 4 {
            return Err(GeoError::InvalidFormat(
                "Truncated VTK binary header".to_string(),
            ));
        }
        let byte_len = u32::from_le_bytes([raw[0], raw[1], raw[2], raw[3]]) as usize;
        if raw.len() < 4 + byte_len || !byte_len.is_multiple_of(4) {
            return Err(GeoError::InvalidFormat(format!(
                "VTK binary payload mismatch: header={byte_len} bytes, decoded={}",
                raw.len().saturating_sub(4)
            )));
        }
        let mut out = Vec::with_capacity(byte_len / 4);
        for &chunk in raw[4..4 + byte_len].as_chunks::<4>().0 {
            out.push(f32::from_le_bytes(chunk));
        }
        Ok(out)
    } else {
        Err(GeoError::InvalidFormat(
            "Unsupported VTK DataArray format".to_string(),
        ))
    }
}

/// Writes a `.vti` file to disk on native targets.
#[cfg(not(target_arch = "wasm32"))]
pub fn write_vti_file(
    path: &std::path::Path,
    dims: [u32; 3],
    origin_m: [f64; 3],
    spacing_m: [f64; 3],
    point_arrays: &[VtkDataArray<'_>],
    encoding: VtkEncoding,
) -> Result<(), GeoError> {
    let xml = write_vti_string(dims, origin_m, spacing_m, point_arrays, encoding)?;
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent).map_err(|e| GeoError::Io(e.to_string()))?;
        }
    }
    std::fs::write(path, xml).map_err(|e| GeoError::Io(e.to_string()))
}

/// Writes a `.vtp` file to disk on native targets.
#[cfg(not(target_arch = "wasm32"))]
pub fn write_vtp_file(
    path: &std::path::Path,
    mesh: &Mesh,
    point_arrays: &[VtkDataArray<'_>],
    cell_arrays: &[VtkDataArray<'_>],
    encoding: VtkEncoding,
) -> Result<(), GeoError> {
    let xml = write_vtp_string(mesh, point_arrays, cell_arrays, encoding)?;
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent).map_err(|e| GeoError::Io(e.to_string()))?;
        }
    }
    std::fs::write(path, xml).map_err(|e| GeoError::Io(e.to_string()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::generate_cube;

    #[test]
    fn vti_and_vtp_roundtrip_both_ascii_and_base64_binary() {
        let dims = [4_u32, 3, 2];
        let n = 24usize;
        let vel: Vec<f32> = (0..n * 3).map(|i| (i as f32) * 0.25 - 2.0).collect();
        let temp: Vec<f32> = (0..n).map(|i| 300.0 + (i as f32) * 5.0).collect();
        let mut temp_with_nan = temp.clone();
        temp_with_nan[5] = f32::NAN;

        for enc in [VtkEncoding::Ascii, VtkEncoding::BinaryBase64] {
            let vti = write_vti_string(
                dims,
                [0.0, 0.0, 0.0],
                [0.002, 0.002, 0.002],
                &[
                    VtkDataArray::vector3("Velocity", &vel),
                    VtkDataArray::scalar("Temperature_K", &temp_with_nan),
                ],
                enc,
            )
            .expect("write vti");
            assert!(vti.contains("WholeExtent=\"0 3 0 2 0 1\""));
            let dec_vel = extract_vtk_f32_array(&vti, "Velocity").expect("decode vel");
            let dec_t = extract_vtk_f32_array(&vti, "Temperature_K").expect("decode temp");
            assert_eq!(dec_vel.len(), vel.len());
            for (a, b) in dec_vel.iter().zip(vel.iter()) {
                assert!((a - b).abs() < 1e-5);
            }
            assert_eq!(dec_t[5], 0.0, "NaN must be sanitized to finite 0.0");
            assert!((dec_t[10] - 350.0).abs() < 1e-4);
        }

        let cube = generate_cube(1.0);
        let cp: Vec<f32> = (0..cube.vertices.len())
            .map(|i| -0.5 + (i as f32) * 0.1)
            .collect();
        let tau_w: Vec<f32> = vec![0.42; cube.indices.len()];
        for enc in [VtkEncoding::Ascii, VtkEncoding::BinaryBase64] {
            let vtp = write_vtp_string(
                &cube,
                &[VtkDataArray::scalar("Cp", &cp)],
                &[VtkDataArray::scalar("tau_w_Pa", &tau_w)],
                enc,
            )
            .expect("write vtp");
            assert!(vtp.contains("type=\"PolyData\""));
            let dec_cp = extract_vtk_f32_array(&vtp, "Cp").expect("decode Cp");
            let dec_tau = extract_vtk_f32_array(&vtp, "tau_w_Pa").expect("decode tau_w");
            assert_eq!(dec_cp.len(), cp.len());
            assert_eq!(dec_tau.len(), tau_w.len());
            assert!((dec_tau[0] - 0.42).abs() < 1e-5);
        }

        // Validation errors on mismatched sizes / zero dims
        assert!(write_vti_string([0, 2, 2], [0.0; 3], [1.0; 3], &[], VtkEncoding::Ascii).is_err());
        assert!(write_vti_string(
            dims,
            [0.0; 3],
            [1.0; 3],
            &[VtkDataArray::scalar("bad", &[1.0, 2.0])],
            VtkEncoding::Ascii
        )
        .is_err());
    }
}
