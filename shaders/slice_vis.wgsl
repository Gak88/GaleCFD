struct SliceUniforms {
    view_proj: mat4x4<f32>,
    nx: u32,
    ny: u32,
    nz: u32,
    axis: u32,       // 0 = X plane, 1 = Y plane, 2 = Z plane
    scalar_mode: u32, // 0 = |u|, 1 = Cp, 2 = |omega|, 3 = PassiveScalar, 4 = DeclarativeField
    colormap: u32,    // 0 = Turbo, 1 = Viridis, 2 = Coolwarm, 3 = Inferno
    has_scalar: u32,
    _pad1: u32,
    slice_frac: f32,
    u_ref: f32,
    opacity: f32,
    _pad2: f32,
    clip_min_lat: vec4<f32>,
    clip_max_lat: vec4<f32>,
    field_range: vec4<f32>, // (min_val, max_val, 0, 0) for scalar_mode == 4
};

@group(0) @binding(0) var<uniform> s: SliceUniforms;
@group(0) @binding(1) var<storage, read> macro_field: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> sdf: array<f32>;
@group(0) @binding(3) var<storage, read> scalar_field: array<f32>;

struct VsOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) lat_pos: vec3<f32>,
};

@vertex
fn vs_main(@builtin(vertex_index) vid: u32) -> VsOut {
    // 2 triangles forming a quad in UV [0,1]x[0,1]
    var uv_arr = array<vec2<f32>, 6>(
        vec2<f32>(0.0, 0.0),
        vec2<f32>(1.0, 0.0),
        vec2<f32>(1.0, 1.0),
        vec2<f32>(0.0, 0.0),
        vec2<f32>(1.0, 1.0),
        vec2<f32>(0.0, 1.0)
    );
    let uv = uv_arr[vid];
    let fx = f32(s.nx - 1u);
    let fy = f32(s.ny - 1u);
    let fz = f32(s.nz - 1u);

    var lat = vec3<f32>(0.0);
    if s.axis == 0u {
        lat = vec3<f32>(clamp(s.slice_frac, 0.0, 1.0) * fx, uv.x * fy, uv.y * fz);
    } else if s.axis == 1u {
        lat = vec3<f32>(uv.x * fx, clamp(s.slice_frac, 0.0, 1.0) * fy, uv.y * fz);
    } else {
        lat = vec3<f32>(uv.x * fx, uv.y * fy, clamp(s.slice_frac, 0.0, 1.0) * fz);
    }

    let world = (lat - vec3<f32>(0.5 * f32(s.nx), 0.5 * f32(s.ny), 0.5 * f32(s.nz))) / f32(s.ny);
    var out: VsOut;
    out.clip_pos = s.view_proj * vec4<f32>(world, 1.0);
    out.lat_pos = lat;
    return out;
}

fn idx3(x: i32, y: i32, z: i32) -> u32 {
    let cx = u32(clamp(x, 0, i32(s.nx) - 1));
    let cy = u32(clamp(y, 0, i32(s.ny) - 1));
    let cz = u32(clamp(z, 0, i32(s.nz) - 1));
    return cx + s.nx * (cy + s.ny * cz);
}

fn sample_macro(p: vec3<f32>) -> vec4<f32> {
    let x0 = i32(floor(p.x));
    let y0 = i32(floor(p.y));
    let z0 = i32(floor(p.z));
    let tx = clamp(p.x - f32(x0), 0.0, 1.0);
    let ty = clamp(p.y - f32(y0), 0.0, 1.0);
    let tz = clamp(p.z - f32(z0), 0.0, 1.0);

    let c000 = macro_field[idx3(x0, y0, z0)];
    let c100 = macro_field[idx3(x0 + 1, y0, z0)];
    let c010 = macro_field[idx3(x0, y0 + 1, z0)];
    let c110 = macro_field[idx3(x0 + 1, y0 + 1, z0)];
    let c001 = macro_field[idx3(x0, y0, z0 + 1)];
    let c101 = macro_field[idx3(x0 + 1, y0, z0 + 1)];
    let c011 = macro_field[idx3(x0, y0 + 1, z0 + 1)];
    let c111 = macro_field[idx3(x0 + 1, y0 + 1, z0 + 1)];

    let c00 = mix(c000, c100, tx);
    let c10 = mix(c010, c110, tx);
    let c01 = mix(c001, c101, tx);
    let c11 = mix(c011, c111, tx);
    let c0 = mix(c00, c10, ty);
    let c1 = mix(c01, c11, ty);
    return mix(c0, c1, tz);
}

fn sample_sdf(p: vec3<f32>) -> f32 {
    let x0 = i32(floor(p.x));
    let y0 = i32(floor(p.y));
    let z0 = i32(floor(p.z));
    let tx = clamp(p.x - f32(x0), 0.0, 1.0);
    let ty = clamp(p.y - f32(y0), 0.0, 1.0);
    let tz = clamp(p.z - f32(z0), 0.0, 1.0);

    let c00 = mix(sdf[idx3(x0, y0, z0)], sdf[idx3(x0 + 1, y0, z0)], tx);
    let c10 = mix(sdf[idx3(x0, y0 + 1, z0)], sdf[idx3(x0 + 1, y0 + 1, z0)], tx);
    let c01 = mix(sdf[idx3(x0, y0, z0 + 1)], sdf[idx3(x0 + 1, y0, z0 + 1)], tx);
    let c11 = mix(sdf[idx3(x0, y0 + 1, z0 + 1)], sdf[idx3(x0 + 1, y0 + 1, z0 + 1)], tx);
    return mix(mix(c00, c10, ty), mix(c01, c11, ty), tz);
}

fn colormap_turbo(t_in: f32) -> vec3<f32> {
    let t = clamp(t_in, 0.0, 1.0);
    let c0 = vec3<f32>(0.18995, 0.07176, 0.23217);
    let c1 = vec3<f32>(0.1457, 0.4832, 0.9355);
    let c2 = vec3<f32>(0.1806, 0.8962, 0.5797);
    let c3 = vec3<f32>(0.9612, 0.7793, 0.1656);
    let c4 = vec3<f32>(0.4796, 0.0158, 0.0106);
    if t < 0.25 {
        return mix(c0, c1, t * 4.0);
    } else if t < 0.5 {
        return mix(c1, c2, (t - 0.25) * 4.0);
    } else if t < 0.75 {
        return mix(c2, c3, (t - 0.5) * 4.0);
    }
    return mix(c3, c4, (t - 0.75) * 4.0);
}

fn colormap_viridis(t_in: f32) -> vec3<f32> {
    let t = clamp(t_in, 0.0, 1.0);
    let c0 = vec3<f32>(0.267, 0.005, 0.329);
    let c1 = vec3<f32>(0.230, 0.322, 0.545);
    let c2 = vec3<f32>(0.128, 0.567, 0.551);
    let c3 = vec3<f32>(0.369, 0.789, 0.383);
    let c4 = vec3<f32>(0.993, 0.906, 0.144);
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
    let lo = vec3<f32>(0.16, 0.38, 0.85);
    let mid = vec3<f32>(0.92, 0.93, 0.95);
    let hi = vec3<f32>(0.85, 0.21, 0.17);
    if t < 0.5 {
        return mix(lo, mid, t * 2.0);
    }
    return mix(mid, hi, (t - 0.5) * 2.0);
}

fn colormap_inferno(t_in: f32) -> vec3<f32> {
    let t = clamp(t_in, 0.0, 1.0);
    let c0 = vec3<f32>(0.001, 0.000, 0.014);
    let c1 = vec3<f32>(0.258, 0.039, 0.406);
    let c2 = vec3<f32>(0.578, 0.148, 0.404);
    let c3 = vec3<f32>(0.865, 0.317, 0.226);
    let c4 = vec3<f32>(0.988, 0.998, 0.645);
    if t < 0.25 {
        return mix(c0, c1, t * 4.0);
    } else if t < 0.5 {
        return mix(c1, c2, (t - 0.25) * 4.0);
    } else if t < 0.75 {
        return mix(c2, c3, (t - 0.5) * 4.0);
    }
    return mix(c3, c4, (t - 0.75) * 4.0);
}

fn eval_colormap(t: f32) -> vec3<f32> {
    if s.colormap == 0u {
        return colormap_turbo(t);
    } else if s.colormap == 1u {
        return colormap_viridis(t);
    } else if s.colormap == 2u {
        return colormap_coolwarm(t);
    }
    return colormap_inferno(t);
}

fn sample_scalar(p: vec3<f32>) -> f32 {
    if s.has_scalar == 0u {
        return 0.0;
    }
    let x0 = i32(floor(p.x));
    let y0 = i32(floor(p.y));
    let z0 = i32(floor(p.z));
    let tx = clamp(p.x - f32(x0), 0.0, 1.0);
    let ty = clamp(p.y - f32(y0), 0.0, 1.0);
    let tz = clamp(p.z - f32(z0), 0.0, 1.0);

    let c00 = mix(scalar_field[idx3(x0, y0, z0)], scalar_field[idx3(x0 + 1, y0, z0)], tx);
    let c10 = mix(scalar_field[idx3(x0, y0 + 1, z0)], scalar_field[idx3(x0 + 1, y0 + 1, z0)], tx);
    let c01 = mix(scalar_field[idx3(x0, y0, z0 + 1)], scalar_field[idx3(x0 + 1, y0, z0 + 1)], tx);
    let c11 = mix(scalar_field[idx3(x0, y0 + 1, z0 + 1)], scalar_field[idx3(x0 + 1, y0 + 1, z0 + 1)], tx);
    return mix(mix(c00, c10, ty), mix(c01, c11, ty), tz);
}

fn colormap_smoke(c_in: f32) -> vec3<f32> {
    let c = clamp(c_in, 0.0, 1.0);
    let bg = vec3<f32>(0.07, 0.11, 0.18);
    let cyan = vec3<f32>(0.14, 0.72, 0.94);
    let plume = vec3<f32>(0.94, 0.98, 1.0);
    let hot = vec3<f32>(1.0, 0.76, 0.28);
    if c < 0.35 {
        return mix(bg, cyan, c / 0.35);
    } else if c < 0.75 {
        return mix(cyan, plume, (c - 0.35) / 0.40);
    }
    return mix(plume, hot, (c - 0.75) / 0.25);
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    if s.clip_min_lat.w > 0.5 {
        if in.lat_pos.x < s.clip_min_lat.x || in.lat_pos.x > s.clip_max_lat.x
            || in.lat_pos.y < s.clip_min_lat.y || in.lat_pos.y > s.clip_max_lat.y
            || in.lat_pos.z < s.clip_min_lat.z || in.lat_pos.z > s.clip_max_lat.z
        {
            discard;
        }
    }
    if sample_sdf(in.lat_pos) < 0.0 {
        discard;
    }

    if s.scalar_mode == 3u {
        let c = clamp(sample_scalar(in.lat_pos), 0.0, 1.0);
        let rgb = colormap_smoke(c);
        let a = s.opacity * clamp(0.18 + 0.82 * c, 0.0, 1.0);
        return vec4<f32>(rgb, a);
    }

    if s.scalar_mode == 4u {
        let raw = sample_scalar(in.lat_pos);
        let span = max(s.field_range.y - s.field_range.x, 1e-6);
        let t_field = clamp((raw - s.field_range.x) / span, 0.0, 1.0);
        let rgb = eval_colormap(t_field);
        return vec4<f32>(rgb, s.opacity);
    }

    let m = sample_macro(in.lat_pos);
    var t = 0.0;
    if s.scalar_mode == 0u {
        // Velocity magnitude normalized against 1.6 * u_ref
        t = length(m.xyz) / max(1.6 * s.u_ref, 1e-4);
    } else if s.scalar_mode == 1u {
        // Pressure coefficient Cp = (rho - 1) * cs^2 / (0.5 * u_ref^2), mapped [-1.2, +1.0] -> [0, 1]
        let q_dyn = max(0.5 * s.u_ref * s.u_ref, 1e-6);
        let cp = ((m.w - 1.0) / 3.0) / q_dyn;
        t = (cp + 1.2) / 2.2;
    } else {
        // Vorticity magnitude |curl u|
        let ix = i32(round(in.lat_pos.x));
        let iy = i32(round(in.lat_pos.y));
        let iz = i32(round(in.lat_pos.z));
        let ux_p = macro_field[idx3(ix + 1, iy, iz)].xyz;
        let ux_m = macro_field[idx3(ix - 1, iy, iz)].xyz;
        let uy_p = macro_field[idx3(ix, iy + 1, iz)].xyz;
        let uy_m = macro_field[idx3(ix, iy - 1, iz)].xyz;
        let uz_p = macro_field[idx3(ix, iy, iz + 1)].xyz;
        let uz_m = macro_field[idx3(ix, iy, iz - 1)].xyz;

        let wx = 0.5 * ((uy_p.z - uy_m.z) - (uz_p.y - uz_m.y));
        let wy = 0.5 * ((uz_p.x - uz_m.x) - (ux_p.z - ux_m.z));
        let wz = 0.5 * ((ux_p.y - ux_m.y) - (uy_p.x - uy_m.x));
        let omega = sqrt(wx * wx + wy * wy + wz * wz);
        let scale = max(s.u_ref * 0.25, 1e-4);
        t = tanh(omega / scale);
    }

    let rgb = eval_colormap(t);
    return vec4<f32>(rgb, s.opacity);
}
