//! Headless Batch JSON Runner (`--batch <spec.json>`) & Remote JSON-RPC 2.0 HTTP Worker (`--serve-rpc <addr>`).
//!
//! Zero external HTTP/JSON crate dependencies — uses pure Rust `std::net::TcpListener` and
//! `galecfd_project::JsonVal` so Lite & Full CLI builds stay fast and tiny.

use anyhow::{bail, Context, Result};
use galecfd_atmosphere::{earth_atmosphere, SolarActivity};
use galecfd_fluids::{FluidPreset, FluidSpec};
use galecfd_geo::{
    generate_cube, generate_cylinder, generate_sphere, voxelize_mesh, TransformConfig,
};
use galecfd_lbm::{
    AreaMode, CollisionModel, GpuContext, Lbm3dConfig, Lbm3dSolver, StoragePrecision,
    TurbulenceModel,
};
use std::io::{BufRead, BufReader, Read, Write};
use std::net::TcpListener;
use std::path::Path;

/// One case specification parsed from a batch JSON array or JSON-RPC `galecfd.run_case` request.
#[derive(Clone, Debug)]
pub struct BatchCaseSpec {
    pub name: String,
    pub preset: String,
    pub nx: u32,
    pub ny: u32,
    pub nz: u32,
    pub u_phys: f64,
    pub l_phys: f64,
    pub re_override: f64,
    pub steps: u32,
}

impl Default for BatchCaseSpec {
    fn default() -> Self {
        Self {
            name: "case".to_string(),
            preset: "sphere".to_string(),
            nx: 64,
            ny: 48,
            nz: 48,
            u_phys: 10.0,
            l_phys: 0.2,
            re_override: 100.0,
            steps: 260,
        }
    }
}

/// Summary output for one executed batch / RPC case.
#[derive(Clone, Debug)]
pub struct BatchCaseResult {
    pub name: String,
    pub cd: f64,
    pub cl: f64,
    pub drag_n: f64,
    pub lift_n: f64,
    pub reynolds: f64,
    pub bad_cells: u32,
}

/// Executes one GPU 3D LBM case specification cleanly.
pub fn execute_case(gpu: &GpuContext, spec: &BatchCaseSpec) -> Result<BatchCaseResult> {
    let nx = spec.nx.clamp(16, 512);
    let ny = spec.ny.clamp(16, 256);
    let nz = spec.nz.clamp(4, 256);
    let char_lb = (ny.min(nz) as f32 * 0.25).clamp(6.0, 48.0);
    let (mesh, full_z) = match spec.preset.to_ascii_lowercase().as_str() {
        "cylinder" => (generate_cylinder(0.5, 2.0, 64, false), true),
        "cube" => (generate_cube(1.0), false),
        _ => (generate_sphere(0.5, 24, 48), false),
    };
    let voxel = voxelize_mesh(
        &mesh,
        nx,
        ny,
        nz,
        &TransformConfig {
            target_length_lb: Some(char_lb),
            center_lb: Some([0.33 * (nx as f32), 0.5 * (ny as f32), 0.5 * (nz as f32)]),
            full_span_z: full_z,
            ..Default::default()
        },
    );
    let cfg = Lbm3dConfig {
        nx,
        ny,
        nz,
        u_phys: spec.u_phys.max(0.01) as f32,
        l_phys: spec.l_phys.max(0.001) as f32,
        u_lb: 0.06,
        re_override: (spec.re_override > 0.0).then_some(spec.re_override as f32),
        char_length_lb: char_lb,
        frontal_area_lb: voxel.frontal_area_lb.max(1.0),
        planform_area_lb: voxel.planform_area_lb.max(1.0),
        z_periodic: full_z,
        turbulence: if spec.re_override > 500.0 || spec.re_override <= 0.0 {
            TurbulenceModel::Wale
        } else {
            TurbulenceModel::None
        },
        collision: CollisionModel::Cumulant,
        precision: StoragePrecision::F32,
        area_mode: AreaMode::Frontal,
        ..Default::default()
    };
    let mut sol = Lbm3dSolver::new(gpu.clone(), cfg, &voxel.sdf)?;
    sol.step_batch(spec.steps.clamp(1, 20_000), false)?;
    let fs = sol.step_and_sample_force(1)?;
    Ok(BatchCaseResult {
        name: spec.name.clone(),
        cd: fs.cd,
        cl: fs.cl,
        drag_n: fs.drag_n,
        lift_n: fs.lift_n,
        reynolds: fs.reynolds,
        bad_cells: fs.bad_cells,
    })
}

fn extract_json_str(src: &str, key: &str) -> Option<String> {
    let needle = format!("\"{key}\"");
    let pos = src.find(&needle)?;
    let rest = &src[pos + needle.len()..];
    let colon = rest.find(':')?;
    let after = rest[colon + 1..].trim_start();
    let stripped = after.strip_prefix('"')?;
    let end = stripped.find('"')?;
    Some(stripped[..end].to_string())
}

fn extract_json_f64(src: &str, key: &str) -> Option<f64> {
    let needle = format!("\"{key}\"");
    let pos = src.find(&needle)?;
    let rest = &src[pos + needle.len()..];
    let colon = rest.find(':')?;
    let after = rest[colon + 1..].trim_start();
    let end = after
        .find(|c: char| !matches!(c, '0'..='9' | '-' | '+' | '.' | 'e' | 'E'))
        .unwrap_or(after.len());
    after[..end].parse::<f64>().ok()
}

/// Parses a JSON batch manifest containing one or more case objects `{...}` inside `"cases": [ ... ]`.
pub fn parse_batch_cases(json_text: &str) -> Vec<BatchCaseSpec> {
    let mut out = Vec::new();
    let body = json_text
        .find("\"cases\"")
        .and_then(|i| json_text[i..].find('[').map(|j| &json_text[i + j + 1..]))
        .unwrap_or(json_text);
    let mut depth = 0usize;
    let mut start = None;
    for (idx, ch) in body.char_indices() {
        match ch {
            '{' => {
                if depth == 0 {
                    start = Some(idx);
                }
                depth += 1;
            }
            '}' => {
                if depth > 0 {
                    depth -= 1;
                    if depth == 0 {
                        if let Some(s) = start {
                            let obj = &body[s..=idx];
                            let def = BatchCaseSpec::default();
                            out.push(BatchCaseSpec {
                                name: extract_json_str(obj, "name")
                                    .unwrap_or_else(|| format!("case_{}", out.len() + 1)),
                                preset: extract_json_str(obj, "preset").unwrap_or(def.preset),
                                nx: extract_json_f64(obj, "nx").map_or(def.nx, |v| v as u32),
                                ny: extract_json_f64(obj, "ny").map_or(def.ny, |v| v as u32),
                                nz: extract_json_f64(obj, "nz").map_or(def.nz, |v| v as u32),
                                u_phys: extract_json_f64(obj, "u_phys").unwrap_or(def.u_phys),
                                l_phys: extract_json_f64(obj, "l_phys").unwrap_or(def.l_phys),
                                re_override: extract_json_f64(obj, "re").unwrap_or(def.re_override),
                                steps: extract_json_f64(obj, "steps")
                                    .map_or(def.steps, |v| v as u32),
                            });
                            start = None;
                        }
                    }
                }
            }
            ']' if depth == 0 => break,
            _ => {}
        }
    }
    out
}

/// Runs a headless batch JSON sweep file on GPU and writes `<spec>.results.csv`.
pub fn run_batch_file(path: &Path) -> Result<Vec<BatchCaseResult>> {
    let text = std::fs::read_to_string(path)
        .with_context(|| format!("failed to read batch file {}", path.display()))?;
    let cases = parse_batch_cases(&text);
    if cases.is_empty() {
        bail!("batch file {} contains zero valid cases", path.display());
    }
    let gpu = GpuContext::new_headless_blocking()?;
    let mut results = Vec::with_capacity(cases.len());
    for spec in &cases {
        let res = execute_case(&gpu, spec)?;
        println!(
            "[batch] {} ({}): Cd={:.4}, Cl={:.4}, Re={:.0}, bad={}",
            res.name, spec.preset, res.cd, res.cl, res.reynolds, res.bad_cells
        );
        results.push(res);
    }
    let csv_path = path.with_extension("results.csv");
    let mut csv = String::from("name,cd,cl,drag_n,lift_n,reynolds,bad_cells\n");
    for r in &results {
        csv.push_str(&format!(
            "{},{:.6},{:.6},{:.6},{:.6},{:.2},{}\n",
            r.name, r.cd, r.cl, r.drag_n, r.lift_n, r.reynolds, r.bad_cells
        ));
    }
    std::fs::write(&csv_path, csv)?;
    println!("Wrote batch summary to {}", csv_path.display());
    Ok(results)
}

/// Processes a single JSON-RPC 2.0 payload string and returns a JSON-RPC 2.0 response string.
pub fn handle_jsonrpc_request(body: &str, gpu: Option<&GpuContext>) -> String {
    let id =
        extract_json_f64(body, "id").map_or_else(|| "1".to_string(), |v| format!("{}", v as i64));
    let method = extract_json_str(body, "method").unwrap_or_default();
    match method.as_str() {
        "galecfd.version" => format!(
            "{{\"jsonrpc\":\"2.0\",\"id\":{id},\"result\":{{\"major\":1,\"minor\":2,\"patch\":0,\"engine\":\"GaleCFD\"}}}}"
        ),
        "galecfd.atmosphere" => {
            let alt = extract_json_f64(body, "altitude_km").unwrap_or(0.0);
            let sol = match extract_json_f64(body, "solar_level").unwrap_or(1.0) as i32 {
                0 => SolarActivity::Low,
                2 => SolarActivity::High,
                _ => SolarActivity::Nominal,
            };
            let a = earth_atmosphere(alt.clamp(0.0, 1500.0), sol);
            format!(
                "{{\"jsonrpc\":\"2.0\",\"id\":{id},\"result\":{{\"altitude_km\":{:.3},\"temperature_k\":{:.4},\"pressure_pa\":{:.6e},\"density_kg_m3\":{:.6e},\"speed_of_sound_ms\":{:.3},\"mean_free_path_m\":{:.6e}}}}}",
                a.altitude_km, a.temperature_k, a.pressure_pa, a.density_kg_m3, a.speed_of_sound_ms, a.mean_free_path_m
            )
        }
        "galecfd.fluid" => {
            let pid = extract_json_f64(body, "preset_id").unwrap_or(0.0) as i32;
            let tc = extract_json_f64(body, "temp_c").unwrap_or(20.0);
            let preset = match pid {
                1 => FluidPreset::Water,
                2 => FluidPreset::WaterGlycol50,
                3 => FluidPreset::DielectricOil,
                4 => FluidPreset::MarsCo2,
                5 => FluidPreset::Helium,
                _ => FluidPreset::AirAtmosphere,
            };
            let f = FluidSpec::from_preset(preset, 0.0, SolarActivity::Nominal, tc);
            format!(
                "{{\"jsonrpc\":\"2.0\",\"id\":{id},\"result\":{{\"density_kg_m3\":{:.6},\"dynamic_viscosity_pa_s\":{:.6e},\"speed_of_sound_ms\":{:.3}}}}}",
                f.density_kg_m3, f.dynamic_viscosity_pa_s, f.speed_of_sound_ms
            )
        }
        "galecfd.run_case" => {
            let def = BatchCaseSpec::default();
            let spec = BatchCaseSpec {
                name: extract_json_str(body, "name").unwrap_or(def.name),
                preset: extract_json_str(body, "preset").unwrap_or(def.preset),
                nx: extract_json_f64(body, "nx").map_or(def.nx, |v| v as u32),
                ny: extract_json_f64(body, "ny").map_or(def.ny, |v| v as u32),
                nz: extract_json_f64(body, "nz").map_or(def.nz, |v| v as u32),
                u_phys: extract_json_f64(body, "u_phys").unwrap_or(def.u_phys),
                l_phys: extract_json_f64(body, "l_phys").unwrap_or(def.l_phys),
                re_override: extract_json_f64(body, "re").unwrap_or(def.re_override),
                steps: extract_json_f64(body, "steps").map_or(def.steps, |v| v as u32),
            };
            let res = match gpu {
                Some(g) => execute_case(g, &spec),
                None => GpuContext::new_headless_blocking()
                    .map_err(anyhow::Error::from)
                    .and_then(|g| execute_case(&g, &spec)),
            };
            match res {
                Ok(r) => format!(
                    "{{\"jsonrpc\":\"2.0\",\"id\":{id},\"result\":{{\"name\":\"{}\",\"cd\":{:.6},\"cl\":{:.6},\"drag_n\":{:.6},\"reynolds\":{:.2},\"bad_cells\":{}}}}}",
                    r.name, r.cd, r.cl, r.drag_n, r.reynolds, r.bad_cells
                ),
                Err(e) => format!(
                    "{{\"jsonrpc\":\"2.0\",\"id\":{id},\"error\":{{\"code\":-32000,\"message\":\"{}\"}}}}",
                    e.to_string().replace('"', "'")
                ),
            }
        }
        _ => format!(
            "{{\"jsonrpc\":\"2.0\",\"id\":{id},\"error\":{{\"code\":-32601,\"message\":\"Method not found: {method}\"}}}}"
        ),
    }
}

/// Starts a headless HTTP JSON-RPC 2.0 worker listening on `bind_addr` (e.g. `"127.0.0.1:8088"`).
/// When `max_requests` is `Some(n)`, shuts down cleanly after serving `n` requests (used in tests).
pub fn serve_rpc_worker(bind_addr: &str, max_requests: Option<usize>) -> Result<()> {
    let listener = TcpListener::bind(bind_addr)
        .with_context(|| format!("failed to bind JSON-RPC worker on {bind_addr}"))?;
    let actual_addr = listener.local_addr()?;
    println!("GaleCFD JSON-RPC 2.0 worker listening on http://{actual_addr}");
    let gpu = GpuContext::new_headless_blocking().ok();

    let mut served = 0usize;
    for stream in listener.incoming() {
        let mut stream = match stream {
            Ok(s) => s,
            Err(_) => continue,
        };
        let mut reader = BufReader::new(stream.try_clone()?);
        let mut request_line = String::new();
        if reader.read_line(&mut request_line).is_err() || request_line.is_empty() {
            continue;
        }
        let mut content_len = 0usize;
        loop {
            let mut hdr = String::new();
            if reader.read_line(&mut hdr).is_err() || hdr.trim().is_empty() {
                break;
            }
            if let Some(rest) = hdr.to_ascii_lowercase().strip_prefix("content-length:") {
                content_len = rest.trim().parse::<usize>().unwrap_or(0).min(1_048_576);
            }
        }
        let resp_body = if request_line.starts_with("GET /health") {
            concat!(
                "{\"status\":\"ok\",\"engine\":\"GaleCFD\",\"version\":\"",
                env!("CARGO_PKG_VERSION"),
                "\"}"
            )
            .to_string()
        } else {
            let mut body_buf = vec![0u8; content_len];
            let _ = reader.read_exact(&mut body_buf);
            let body_str = String::from_utf8_lossy(&body_buf);
            handle_jsonrpc_request(&body_str, gpu.as_ref())
        };
        let http = format!(
            "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
            resp_body.len(),
            resp_body
        );
        let _ = stream.write_all(http.as_bytes());
        let _ = stream.flush();
        served += 1;
        if let Some(limit) = max_requests {
            if served >= limit {
                break;
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::net::TcpStream;
    use std::thread;

    #[test]
    fn jsonrpc_worker_and_batch_parser_work_over_real_tcp() {
        let cases = parse_batch_cases(
            r#"{"cases":[{"name":"sph","preset":"sphere","nx":64,"ny":48,"nz":48,"re":100,"steps":100}]}"#,
        );
        assert_eq!(cases.len(), 1);
        assert_eq!(cases[0].name, "sph");
        assert_eq!(cases[0].nx, 64);

        // Bind ephemeral port on localhost and exercise real HTTP POST JSON-RPC 2.0 roundtrip
        let listener = TcpListener::bind("127.0.0.1:0").expect("ephemeral port");
        let addr = listener.local_addr().unwrap();
        drop(listener);
        let addr_s = addr.to_string();
        let addr_srv = addr_s.clone();

        let srv = thread::spawn(move || serve_rpc_worker(&addr_srv, Some(2)));
        // Wait briefly for listener bind
        let mut resp1 = String::new();
        for _ in 0..30 {
            if let Ok(mut conn) = TcpStream::connect(&addr_s) {
                let payload = r#"{"jsonrpc":"2.0","id":7,"method":"galecfd.atmosphere","params":{"altitude_km":0.0,"solar_level":1}}"#;
                let req = format!(
                    "POST /rpc HTTP/1.1\r\nHost: localhost\r\nContent-Length: {}\r\n\r\n{}",
                    payload.len(),
                    payload
                );
                conn.write_all(req.as_bytes()).unwrap();
                conn.read_to_string(&mut resp1).unwrap();
                break;
            }
            thread::sleep(std::time::Duration::from_millis(25));
        }
        assert!(
            resp1.contains("1.013250e5") || resp1.contains("101325"),
            "resp1={resp1}"
        );

        // Second request: /health check
        let mut resp2 = String::new();
        let mut conn2 = TcpStream::connect(&addr_s).expect("connect health");
        conn2
            .write_all(b"GET /health HTTP/1.1\r\nHost: localhost\r\n\r\n")
            .unwrap();
        conn2.read_to_string(&mut resp2).unwrap();
        assert!(resp2.contains("\"status\":\"ok\""), "resp2={resp2}");

        srv.join().unwrap().unwrap();
    }
}
