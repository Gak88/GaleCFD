struct ParticleUniforms {
    view_proj: mat4x4<f32>,
    eye_pos: vec4<f32>,
    box_min: vec4<f32>, // Focus box emitter min in lattice coords
    box_max: vec4<f32>, // Focus box emitter max in lattice coords
    nx: u32,
    ny: u32,
    nz: u32,
    particle_count: u32,
    emitter_mode: u32,  // 0 = FocusBox, 1 = VerticalRake, 2 = GridArray
    color_mode: u32,    // 0 = Velocity (Turbo), 1 = Cp (Coolwarm)
    step_seed: u32,
    _pad0: u32,
    u_ref: f32,
    dt_adv: f32,
    trail_scale: f32,
    opacity: f32,
    clip_min_lat: vec4<f32>,
    clip_max_lat: vec4<f32>,
};

struct Particle {
    pos: vec4<f32>,      // xyz lattice pos, w = age
    prev_pos: vec4<f32>, // xyz prev lattice pos, w = max_age
};

@group(0) @binding(0) var<uniform> p: ParticleUniforms;
@group(0) @binding(1) var<storage, read> macro_field: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> sdf: array<f32>;

// Separate bind groups prevent read/write aliasing and avoid requiring VERTEX_WRITABLE_STORAGE on WebGPU.
@group(1) @binding(0) var<storage, read_write> particles_rw: array<Particle>;
@group(2) @binding(0) var<storage, read> particles_ro: array<Particle>;

fn wang_hash(seed_in: u32) -> u32 {
    var s = (seed_in ^ 61u) ^ (seed_in >> 16u);
    s = s * 9u;
    s = s ^ (s >> 4u);
    s = s * 0x27d4eb2du;
    s = s ^ (s >> 15u);
    return s;
}

fn rand01(state: ptr<function, u32>) -> f32 {
    *state = wang_hash(*state);
    return f32(*state & 0x00ffffffu) / 16777216.0;
}

fn idx3(x: i32, y: i32, z: i32) -> u32 {
    let cx = u32(clamp(x, 0, i32(p.nx) - 1));
    let cy = u32(clamp(y, 0, i32(p.ny) - 1));
    let cz = u32(clamp(z, 0, i32(p.nz) - 1));
    return cx + p.nx * (cy + p.ny * cz);
}

fn sample_macro(pos: vec3<f32>) -> vec4<f32> {
    let x0 = i32(floor(pos.x));
    let y0 = i32(floor(pos.y));
    let z0 = i32(floor(pos.z));
    let tx = clamp(pos.x - f32(x0), 0.0, 1.0);
    let ty = clamp(pos.y - f32(y0), 0.0, 1.0);
    let tz = clamp(pos.z - f32(z0), 0.0, 1.0);

    let c00 = mix(macro_field[idx3(x0, y0, z0)], macro_field[idx3(x0 + 1, y0, z0)], tx);
    let c10 = mix(macro_field[idx3(x0, y0 + 1, z0)], macro_field[idx3(x0 + 1, y0 + 1, z0)], tx);
    let c01 = mix(macro_field[idx3(x0, y0, z0 + 1)], macro_field[idx3(x0 + 1, y0, z0 + 1)], tx);
    let c11 = mix(macro_field[idx3(x0, y0 + 1, z0 + 1)], macro_field[idx3(x0 + 1, y0 + 1, z0 + 1)], tx);
    return mix(mix(c00, c10, ty), mix(c01, c11, ty), tz);
}

fn sample_sdf(pos: vec3<f32>) -> f32 {
    let x0 = i32(floor(pos.x));
    let y0 = i32(floor(pos.y));
    let z0 = i32(floor(pos.z));
    let tx = clamp(pos.x - f32(x0), 0.0, 1.0);
    let ty = clamp(pos.y - f32(y0), 0.0, 1.0);
    let tz = clamp(pos.z - f32(z0), 0.0, 1.0);

    let c00 = mix(sdf[idx3(x0, y0, z0)], sdf[idx3(x0 + 1, y0, z0)], tx);
    let c10 = mix(sdf[idx3(x0, y0 + 1, z0)], sdf[idx3(x0 + 1, y0 + 1, z0)], tx);
    let c01 = mix(sdf[idx3(x0, y0, z0 + 1)], sdf[idx3(x0 + 1, y0, z0 + 1)], tx);
    let c11 = mix(sdf[idx3(x0, y0 + 1, z0 + 1)], sdf[idx3(x0 + 1, y0 + 1, z0 + 1)], tx);
    return mix(mix(c00, c10, ty), mix(c01, c11, ty), tz);
}

fn spawn_particle(pid: u32, rng: ptr<function, u32>) -> vec3<f32> {
    let r1 = rand01(rng);
    let r2 = rand01(rng);
    let r3 = rand01(rng);

    let x_spawn = max(3.0, p.box_min.x - 26.0) + r1 * 1.5;
    if p.emitter_mode == 0u {
        // FocusBox: 7x11 structured smoke filaments targeting wing leading edge & wingtips
        let row = pid % 7u;
        let col = (pid / 7u) % 11u;
        let fy = (f32(row) + 0.5) / 7.0;
        let fz = (f32(col) + 0.5) / 11.0;
        let y = mix(p.box_min.y + 4.0, p.box_max.y - 4.0, fy) + (r2 - 0.5) * 0.25;
        let z = mix(p.box_min.z + 2.0, p.box_max.z - 2.0, fz) + (r3 - 0.5) * 0.25;
        return vec3<f32>(x_spawn, y, z);
    } else if p.emitter_mode == 1u {
        // VerticalRake: crisp midspan & wingtip vertical smoke rakes
        let rake_z = pid % 3u;
        let row = (pid / 3u) % 24u;
        let fy = (f32(row) + 0.5) / 24.0;
        let z_mid = 0.5 * (p.box_min.z + p.box_max.z);
        let z_off = (f32(rake_z) - 1.0) * 0.35 * (p.box_max.z - p.box_min.z);
        let y = mix(6.0, f32(p.ny) - 7.0, fy) + (r2 - 0.5) * 0.2;
        return vec3<f32>(4.0 + r1 * 3.0, y, clamp(z_mid + z_off, 2.0, f32(p.nz) - 3.0));
    } else if p.emitter_mode == 3u {
        // FanPorts: uniform seed right inside open fluid immediately downstream of active fan apertures
        for (var attempt = 0u; attempt < 6u; attempt = attempt + 1u) {
            let fx = rand01(rng);
            let fy = rand01(rng);
            let fz = rand01(rng);
            let pt = vec3<f32>(
                mix(p.box_min.x, p.box_max.x, fx),
                mix(p.box_min.y, p.box_max.y, fy),
                mix(p.box_min.z, p.box_max.z, fz),
            );
            if sample_sdf(pt) >= 0.25 {
                return pt;
            }
        }
        return 0.5 * (p.box_min.xyz + p.box_max.xyz);
    }
    // GridArray: 10x10 clean tunnel inlet filaments
    let gy = f32(pid % 10u) / 9.0;
    let gz = f32((pid / 10u) % 10u) / 9.0;
    let y = mix(8.0, f32(p.ny) - 9.0, gy) + (r2 - 0.5) * 0.25;
    let z = mix(8.0, f32(p.nz) - 9.0, gz) + (r3 - 0.5) * 0.25;
    return vec3<f32>(4.0 + r1 * 4.0, y, z);
}

@compute @workgroup_size(128, 1, 1)
fn advect_main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let pid = gid.x;
    if pid >= p.particle_count {
        return;
    }

    var pt = particles_rw[pid];
    var pos = pt.pos.xyz;
    var age = pt.pos.w;
    var max_age = pt.prev_pos.w;
    var rng = pid * 747796405u + p.step_seed * 2891336453u + 1u;

    let out_of_bounds = pos.x < 1.0 || pos.x >= f32(p.nx) - 3.0
        || pos.y < 1.0 || pos.y >= f32(p.ny) - 2.0
        || pos.z < 0.5 || pos.z >= f32(p.nz) - 1.5;

    if out_of_bounds || age >= max_age || max_age <= 1.0 || sample_sdf(pos) < 0.15 {
        let initial_spawn = max_age <= 1.0;
        let s = spawn_particle(pid, &rng);
        let new_life = 180.0 + rand01(&rng) * 160.0;
        let start_age = select(0.0, rand01(&rng) * new_life * 0.85, initial_spawn);
        particles_rw[pid] = Particle(vec4<f32>(s, start_age), vec4<f32>(s, new_life));
        return;
    }

    // RK2 midpoint integration in trilinear velocity field
    let v1 = sample_macro(pos).xyz;
    let dt = p.dt_adv / max(p.u_ref, 1e-4);
    let mid = pos + 0.5 * dt * v1;
    let v2 = sample_macro(mid).xyz;
    let next_pos = pos + dt * v2;

    if length(v2) < 1e-5 || sample_sdf(next_pos) < 0.15 || next_pos.x >= f32(p.nx) - 2.0 {
        let s = spawn_particle(pid, &rng);
        let new_life = 180.0 + rand01(&rng) * 160.0;
        particles_rw[pid] = Particle(vec4<f32>(s, 0.0), vec4<f32>(s, new_life));
        return;
    }

    particles_rw[pid] = Particle(vec4<f32>(next_pos, age + 1.0), vec4<f32>(pos, max_age));
}

fn colormap_turbo(t_in: f32) -> vec3<f32> {
    let t = clamp(t_in, 0.0, 1.0);
    let c0 = vec3<f32>(0.22, 0.25, 0.65);
    let c1 = vec3<f32>(0.14, 0.62, 0.98);
    let c2 = vec3<f32>(0.20, 0.94, 0.64);
    let c3 = vec3<f32>(0.99, 0.80, 0.18);
    let c4 = vec3<f32>(0.95, 0.22, 0.14);
    if t < 0.25 {
        return mix(c0, c1, t * 4.0);
    } else if t < 0.5 {
        return mix(c1, c2, (t - 0.25) * 4.0);
    } else if t < 0.75 {
        return mix(c2, c3, (t - 0.5) * 4.0);
    }
    return mix(c3, c4, (t - 0.75) * 4.0);
}

fn colormap_coolwarm(t_in: f32) -> vec3<f32> {
    let t = clamp(t_in, 0.0, 1.0);
    let lo = vec3<f32>(0.16, 0.45, 0.98);
    let mid = vec3<f32>(0.92, 0.94, 0.98);
    let hi = vec3<f32>(0.96, 0.24, 0.18);
    if t < 0.5 {
        return mix(lo, mid, t * 2.0);
    }
    return mix(mid, hi, (t - 0.5) * 2.0);
}

struct VsOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) color: vec4<f32>,
    @location(1) v_across: f32,
};

@vertex
fn vs_main(@builtin(vertex_index) vid: u32) -> VsOut {
    let pid = vid / 6u;
    let corner = vid % 6u;

    var out: VsOut;
    if pid >= p.particle_count {
        out.clip_pos = vec4<f32>(0.0, 0.0, -2.0, 1.0);
        out.color = vec4<f32>(0.0);
        out.v_across = 0.0;
        return out;
    }

    let pt = particles_ro[pid];
    let head_lat = pt.pos.xyz;
    if p.clip_min_lat.w > 0.5 {
        if head_lat.x < p.clip_min_lat.x || head_lat.x > p.clip_max_lat.x
            || head_lat.y < p.clip_min_lat.y || head_lat.y > p.clip_max_lat.y
            || head_lat.z < p.clip_min_lat.z || head_lat.z > p.clip_max_lat.z
        {
            out.clip_pos = vec4<f32>(0.0, 0.0, -2.0, 1.0);
            out.color = vec4<f32>(0.0);
            out.v_across = 0.0;
            return out;
        }
    }
    let age = pt.pos.w;
    let max_age = max(pt.prev_pos.w, 1.0);

    let m = sample_macro(head_lat);
    let vel = m.xyz;
    let speed = length(vel);
    let dir_lat = select(vec3<f32>(1.0, 0.0, 0.0), vel / speed, speed > 1e-5);
    let speed_norm = speed / max(p.u_ref, 1e-4);
    let ribbon_len = clamp(speed_norm * p.trail_scale, 0.4, 5.5);
    let tail_lat = head_lat - dir_lat * ribbon_len;

    let origin = vec3<f32>(0.5 * f32(p.nx), 0.5 * f32(p.ny), 0.5 * f32(p.nz));
    let inv_ny = 1.0 / f32(p.ny);
    let head_w = (head_lat - origin) * inv_ny;
    let tail_w = (tail_lat - origin) * inv_ny;
    let mid_w = 0.5 * (head_w + tail_w);

    let seg = head_w - tail_w;
    let to_eye = normalize(p.eye_pos.xyz - mid_w);
    let raw_side = cross(to_eye, seg);
    let side = select(
        vec3<f32>(0.0, 1.0, 0.0),
        normalize(raw_side),
        dot(raw_side, raw_side) > 1e-10
    ) * (0.00072 * (0.75 + 0.35 * clamp(speed_norm, 0.0, 1.5)));

    // Quad vertices: 0:(tail,-side), 1:(head,-side), 2:(head,+side), 3:(tail,-side), 4:(head,+side), 5:(tail,+side)
    var world = head_w;
    var end_fade = 1.0;
    var across = 0.0;
    if corner == 0u || corner == 3u {
        world = tail_w - side;
        end_fade = 0.15;
        across = -1.0;
    } else if corner == 1u {
        world = head_w - side;
        end_fade = 1.0;
        across = -1.0;
    } else if corner == 2u || corner == 4u {
        world = head_w + side;
        end_fade = 1.0;
        across = 1.0;
    } else {
        world = tail_w + side;
        end_fade = 0.15;
        across = 1.0;
    }

    var rgb = vec3<f32>(1.0);
    if p.color_mode == 0u {
        rgb = colormap_turbo((speed_norm - 0.35) / 1.05);
    } else {
        let q_dyn = max(0.5 * p.u_ref * p.u_ref, 1e-6);
        let cp = ((m.w - 1.0) / 3.0) / q_dyn;
        rgb = colormap_coolwarm((cp + 0.9) / 1.8);
    }

    let fade_in = clamp(age / 3.0, 0.0, 1.0);
    let fade_out = clamp((max_age - age) / 24.0, 0.0, 1.0);
    let alpha = p.opacity * end_fade * fade_in * fade_out;

    out.clip_pos = p.view_proj * vec4<f32>(world, 1.0);
    out.color = vec4<f32>(rgb, alpha);
    out.v_across = across;
    return out;
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    let soft = clamp(1.0 - in.v_across * in.v_across, 0.0, 1.0);
    let a = in.color.a * soft;
    if a <= 0.005 {
        discard;
    }
    return vec4<f32>(in.color.rgb, a);
}
