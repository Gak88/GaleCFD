struct MeshUniforms {
    view_proj: mat4x4<f32>,
    eye_pos: vec4<f32>,
    nx: u32,
    ny: u32,
    nz: u32,
    surface_mode: u32, // 0 = Metallic shaded, 1 = Live Cp map
    u_ref: f32,
    clip_z_max: f32,
    clip_y_max: f32,
    _pad2: f32,
    clip_min_lat: vec4<f32>,
    clip_max_lat: vec4<f32>,
};

@group(0) @binding(0) var<uniform> m: MeshUniforms;
@group(0) @binding(1) var<storage, read> macro_field: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> sdf: array<f32>;

struct VsIn {
    @location(0) pos_lat: vec3<f32>,
    @location(1) normal: vec3<f32>,
};

struct VsOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) world_pos: vec3<f32>,
    @location(1) lat_pos: vec3<f32>,
    @location(2) normal: vec3<f32>,
};

@vertex
fn vs_main(in: VsIn) -> VsOut {
    let world = (in.pos_lat - vec3<f32>(0.5 * f32(m.nx), 0.5 * f32(m.ny), 0.5 * f32(m.nz))) / f32(m.ny);
    var out: VsOut;
    out.clip_pos = m.view_proj * vec4<f32>(world, 1.0);
    out.world_pos = world;
    out.lat_pos = in.pos_lat;
    out.normal = normalize(in.normal);
    return out;
}

fn idx3(x: i32, y: i32, z: i32) -> u32 {
    let cx = u32(clamp(x, 0, i32(m.nx) - 1));
    let cy = u32(clamp(y, 0, i32(m.ny) - 1));
    let cz = u32(clamp(z, 0, i32(m.nz) - 1));
    return cx + m.nx * (cy + m.ny * cz);
}

fn sample_fluid_rho(p: vec3<f32>) -> f32 {
    let x0 = i32(floor(p.x));
    let y0 = i32(floor(p.y));
    let z0 = i32(floor(p.z));
    let tx = clamp(p.x - f32(x0), 0.0, 1.0);
    let ty = clamp(p.y - f32(y0), 0.0, 1.0);
    let tz = clamp(p.z - f32(z0), 0.0, 1.0);

    var sum_rho = 0.0;
    var sum_w = 0.0;
    for (var dz = 0; dz <= 1; dz = dz + 1) {
        let wz = select(1.0 - tz, tz, dz == 1);
        for (var dy = 0; dy <= 1; dy = dy + 1) {
            let wy = select(1.0 - ty, ty, dy == 1);
            for (var dx = 0; dx <= 1; dx = dx + 1) {
                let wx = select(1.0 - tx, tx, dx == 1);
                let id = idx3(x0 + dx, y0 + dy, z0 + dz);
                if sdf[id] >= 0.0 {
                    let w = wx * wy * wz;
                    sum_rho = sum_rho + w * macro_field[id].w;
                    sum_w = sum_w + w;
                }
            }
        }
    }
    if sum_w > 1e-4 {
        return sum_rho / sum_w;
    }
    return 1.0;
}

fn cp_coolwarm(cp: f32) -> vec3<f32> {
    // Suction (negative Cp) = crisp cobalt-cyan blue, zero = pearl white, stagnation (+0.9) = warm scarlet
    let t = clamp((cp + 0.9) / 1.8, 0.0, 1.0);
    let lo = vec3<f32>(0.08, 0.34, 0.92);
    let mid = vec3<f32>(0.93, 0.94, 0.96);
    let hi = vec3<f32>(0.92, 0.16, 0.12);
    if t < 0.5 {
        return mix(lo, mid, t * 2.0);
    }
    return mix(mid, hi, (t - 0.5) * 2.0);
}

@fragment
fn fs_main(in: VsOut, @builtin(front_facing) is_front: bool) -> @location(0) vec4<f32> {
    if in.world_pos.z > m.clip_z_max || in.world_pos.y > m.clip_y_max {
        discard;
    }
    if m.clip_min_lat.w > 0.5 {
        if in.lat_pos.x < m.clip_min_lat.x || in.lat_pos.x > m.clip_max_lat.x
            || in.lat_pos.y < m.clip_min_lat.y || in.lat_pos.y > m.clip_max_lat.y
            || in.lat_pos.z < m.clip_min_lat.z || in.lat_pos.z > m.clip_max_lat.z
        {
            discard;
        }
    }
    let n_raw = normalize(in.normal);
    let n = select(-n_raw, n_raw, is_front);
    let v = normalize(m.eye_pos.xyz - in.world_pos);
    let key_dir = normalize(vec3<f32>(-0.5, 0.8, 0.55));
    let fill_dir = normalize(vec3<f32>(0.6, -0.3, -0.6));

    let diff_key = max(dot(n, key_dir), 0.0);
    let diff_fill = max(dot(n, fill_dir), 0.0);
    let half_vec = normalize(key_dir + v);
    let spec = pow(max(dot(n, half_vec), 0.0), 42.0);
    let rim = pow(1.0 - max(dot(n, v), 0.0), 3.0);

    var base = vec3<f32>(0.74, 0.78, 0.84);
    if m.surface_mode == 1u {
        let probe = in.lat_pos + n * 1.25;
        let rho = sample_fluid_rho(probe);
        let q_dyn = max(0.5 * m.u_ref * m.u_ref, 1e-6);
        let cp = ((rho - 1.0) / 3.0) / q_dyn;
        base = cp_coolwarm(cp);
    }

    let lit = base * (0.34 + 0.68 * diff_key + 0.22 * diff_fill)
        + vec3<f32>(0.24, 0.26, 0.28) * spec
        + vec3<f32>(0.10, 0.14, 0.20) * rim;
    return vec4<f32>(clamp(lit, vec3<f32>(0.0), vec3<f32>(1.0)), 1.0);
}
