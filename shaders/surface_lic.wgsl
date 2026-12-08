// GPU Surface Line Integral Convolution (Cabral & Leedom 1993) — Digital Oil-Flow Visualization
// Advects deterministic high-frequency white noise forward & backward along the local normalized
// tangent velocity field with Hann kernel weighting, producing crisp aerodynamic surface streaklines.
// Strictly 3 storage buffers (<= 8 WebGPU guaranteed minimum).

struct LicUniforms {
    nx: u32,
    ny: u32,
    half_len: u32,
    flags: u32,
    // x = step_size (0.5..1.0), y = contrast, z = speed_scale, w = 0.0
    params: vec4<f32>,
};

@group(0) @binding(0) var<uniform> u: LicUniforms;
@group(0) @binding(1) var<storage, read> vel_2d: array<vec4<f32>>;  // (ux, uy, speed, mask>=0 fluid)
@group(0) @binding(2) var<storage, read_write> lic_out: array<f32>; // normalized oil-flow intensity [0, 1]

fn hash_noise(ix: i32, iy: i32) -> f32 {
    let ux = u32(clamp(ix, 0, i32(u.nx) - 1));
    let uy = u32(clamp(iy, 0, i32(u.ny) - 1));
    var h = ux * 374761393u + uy * 668265263u + 1442695041u;
    h = (h ^ (h >> 13u)) * 1274126177u;
    h = h ^ (h >> 16u);
    return f32(h & 65535u) / 65535.0;
}

fn sample_noise_bilinear(px: f32, py: f32) -> f32 {
    let x = clamp(px, 0.0, f32(u.nx - 1u));
    let y = clamp(py, 0.0, f32(u.ny - 1u));
    let x0 = i32(floor(x));
    let y0 = i32(floor(y));
    let tx = x - f32(x0);
    let ty = y - f32(y0);
    let n00 = hash_noise(x0, y0);
    let n10 = hash_noise(x0 + 1, y0);
    let n01 = hash_noise(x0, y0 + 1);
    let n11 = hash_noise(x0 + 1, y0 + 1);
    return mix(mix(n00, n10, tx), mix(n01, n11, tx), ty);
}

fn sample_vel(px: f32, py: f32) -> vec2<f32> {
    let ix = u32(clamp(round(px), 0.0, f32(u.nx - 1u)));
    let iy = u32(clamp(round(py), 0.0, f32(u.ny - 1u)));
    let v = vel_2d[ix + u.nx * iy];
    return vec2<f32>(v.x, v.y);
}

@compute @workgroup_size(64, 1, 1)
fn main(
    @builtin(local_invocation_index) lid: u32,
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(num_workgroups) nwg: vec3<u32>,
) {
    let n = u.nx * u.ny;
    let idx = (wid.x + wid.y * nwg.x) * 64u + lid;
    if idx >= n {
        return;
    }
    let x = idx % u.nx;
    let y = idx / u.nx;
    let v0 = vel_2d[idx];
    if v0.w < 0.0 {
        lic_out[idx] = 0.0;
        return;
    }

    let half_l = clamp(u.half_len, 2u, 40u);
    let ds = clamp(u.params.x, 0.25, 1.5);
    let inv_hl = 1.0 / f32(half_l + 1u);

    var acc = sample_noise_bilinear(f32(x), f32(y));
    var w_sum = 1.0;

    // Forward & backward streamline advection with symmetric Hann kernel
    for (var dir = 0; dir < 2; dir = dir + 1) {
        let sgn = select(-1.0, 1.0, dir == 0);
        var px = f32(x);
        var py = f32(y);
        for (var k = 1u; k <= half_l; k = k + 1u) {
            let v = sample_vel(px, py);
            let mag = sqrt(v.x * v.x + v.y * v.y);
            if mag < 1.0e-6 {
                break;
            }
            px = clamp(px + sgn * ds * (v.x / mag), 0.0, f32(u.nx - 1u));
            py = clamp(py + sgn * ds * (v.y / mag), 0.0, f32(u.ny - 1u));
            let w = 0.5 * (1.0 + cos(3.14159265 * f32(k) * inv_hl));
            acc += w * sample_noise_bilinear(px, py);
            w_sum += w;
        }
    }
    let raw = acc / max(w_sum, 1.0e-6);
    let contrast = clamp(u.params.y, 1.0, 4.0);
    lic_out[idx] = clamp(0.5 + contrast * (raw - 0.5), 0.0, 1.0);
}
