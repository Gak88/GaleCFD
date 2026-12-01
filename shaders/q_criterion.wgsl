struct QUniforms {
    inv_view_proj: mat4x4<f32>,
    camera_pos: vec4<f32>,
    box_min: vec4<f32>,
    box_max: vec4<f32>,
    viewport_rect: vec4<f32>,
    nx: u32,
    ny: u32,
    nz: u32,
    color_mode: u32,
    u_lb: f32,
    char_length_lb: f32,
    q_threshold: f32,
    opacity: f32,
};

@group(0) @binding(0) var<uniform> qu: QUniforms;
@group(0) @binding(1) var<storage, read> macro_field: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> sdf: array<f32>;
@group(0) @binding(3) var q_out: texture_storage_3d<rgba16float, write>;

@group(1) @binding(0) var q_volume: texture_3d<f32>;
@group(1) @binding(1) var q_sampler: sampler;
@group(1) @binding(2) var depth_tex: texture_depth_2d;

fn idx3(x: u32, y: u32, z: u32) -> u32 {
    return x + qu.nx * (y + qu.ny * z);
}

@compute @workgroup_size(32, 2, 2)
fn compute_q(@builtin(global_invocation_id) gid: vec3<u32>) {
    let x = gid.x;
    let y = gid.y;
    let z = gid.z;
    if x >= qu.nx || y >= qu.ny || z >= qu.nz {
        return;
    }

    let coord = vec3<i32>(i32(x), i32(y), i32(z));
    // Exclude inlet relaxation band, outlet sponge, outer tunnel walls, and attached wall shell
    if x <= 8u || x + 17u >= qu.nx || y <= 4u || y + 5u >= qu.ny || z <= 1u || z + 2u >= qu.nz {
        textureStore(q_out, coord, vec4<f32>(0.0));
        return;
    }

    let c_idx = idx3(x, y, z);
    if sdf[c_idx] < 2.1 {
        textureStore(q_out, coord, vec4<f32>(0.0));
        return;
    }

    // Require immediate 6-neighbors fluid so central differences never smear across solid jumps
    let id_xm = idx3(x - 1u, y, z);
    let id_xp = idx3(x + 1u, y, z);
    let id_ym = idx3(x, y - 1u, z);
    let id_yp = idx3(x, y + 1u, z);
    let id_zm = idx3(x, y, z - 1u);
    let id_zp = idx3(x, y, z + 1u);
    if sdf[id_xm] < 0.0 || sdf[id_xp] < 0.0 || sdf[id_ym] < 0.0 || sdf[id_yp] < 0.0 || sdf[id_zm] < 0.0 || sdf[id_zp] < 0.0 {
        textureStore(q_out, coord, vec4<f32>(0.0));
        return;
    }

    let um = macro_field[c_idx].xyz;
    let ux_m = macro_field[id_xm].xyz;
    let ux_p = macro_field[id_xp].xyz;
    let uy_m = macro_field[id_ym].xyz;
    let uy_p = macro_field[id_yp].xyz;
    let uz_m = macro_field[id_zm].xyz;
    let uz_p = macro_field[id_zp].xyz;

    let dux = 0.5 * (ux_p - ux_m);
    let duy = 0.5 * (uy_p - uy_m);
    let duz = 0.5 * (uz_p - uz_m);

    // Rate-of-strain S_ij = 0.5 * (du_i/dx_j + du_j/dx_i)
    let sxx = dux.x;
    let syy = duy.y;
    let szz = duz.z;
    let sxy = 0.5 * (duy.x + dux.y);
    let sxz = 0.5 * (duz.x + dux.z);
    let syz = 0.5 * (duz.y + duy.z);
    let s_norm2 = sxx * sxx + syy * syy + szz * szz + 2.0 * (sxy * sxy + sxz * sxz + syz * syz);

    // Vorticity vector components: w_x = du_z/dy - du_y/dz, etc.; ||Omega||_F^2 = 0.5 * |omega|^2
    let wx = duy.z - duz.y;
    let wy = duz.x - dux.z;
    let wz = dux.y - duy.x;
    let omega_norm2 = 0.5 * (wx * wx + wy * wy + wz * wz);

    // Dimensionless Q* = 0.5 * (||Omega||^2 - ||S||^2) * (L_char / U_lb)^2
    let inv_t = qu.char_length_lb / max(qu.u_lb, 1.0e-4);
    let q_raw = 0.5 * (omega_norm2 - s_norm2);
    let q_star = max(q_raw, 0.0) * inv_t * inv_t;
    let wx_star = wx * inv_t;
    let speed_norm = length(um) / max(qu.u_lb, 1.0e-4);

    textureStore(q_out, coord, vec4<f32>(q_star, wx_star, speed_norm, 1.0));
}

struct VsOut {
    @builtin(position) pos: vec4<f32>,
};

@vertex
fn vs_fullscreen(@builtin(vertex_index) vid: u32) -> VsOut {
    var positions = array<vec2<f32>, 3>(
        vec2<f32>(-1.0, -1.0),
        vec2<f32>(3.0, -1.0),
        vec2<f32>(-1.0, 3.0)
    );
    var out: VsOut;
    out.pos = vec4<f32>(positions[vid], 0.0, 1.0);
    return out;
}

@fragment
fn fs_raymarch(in: VsOut) -> @location(0) vec4<f32> {
    let dim_i = vec2<i32>(textureDimensions(depth_tex, 0));
    let px = clamp(vec2<i32>(in.pos.xy), vec2<i32>(0), dim_i - vec2<i32>(1));
    let depth_val = textureLoad(depth_tex, px, 0);

    let uv_vp = (in.pos.xy - qu.viewport_rect.xy) / max(qu.viewport_rect.zw, vec2<f32>(1.0));
    let ndc = vec2<f32>(uv_vp.x * 2.0 - 1.0, (1.0 - uv_vp.y) * 2.0 - 1.0);

    let p_far_h = qu.inv_view_proj * vec4<f32>(ndc, 1.0, 1.0);
    let p_far = p_far_h.xyz / p_far_h.w;
    let ro = qu.camera_pos.xyz;
    let rd = normalize(p_far - ro);

    let safe_rd = select(rd, vec3<f32>(1.0e-7), abs(rd) < vec3<f32>(1.0e-7));
    let inv_rd = 1.0 / safe_rd;
    let t0 = (qu.box_min.xyz - ro) * inv_rd;
    let t1 = (qu.box_max.xyz - ro) * inv_rd;
    let tmin_v = min(t0, t1);
    let tmax_v = max(t0, t1);
    let t_enter = max(max(tmin_v.x, tmin_v.y), max(tmin_v.z, 0.01));
    var t_exit = min(min(tmax_v.x, tmax_v.y), tmax_v.z);

    if depth_val < 0.99998 {
        let hit_h = qu.inv_view_proj * vec4<f32>(ndc, depth_val, 1.0);
        let hit_w = hit_h.xyz / hit_h.w;
        t_exit = min(t_exit, dot(hit_w - ro, rd));
    }

    if t_exit <= t_enter {
        return vec4<f32>(0.0);
    }

    // Interleaved gradient noise per pixel eliminates raymarch banding artifacts
    let ign = fract(52.9829189 * fract(0.06711056 * in.pos.x + 0.00583715 * in.pos.y));
    let steps = 144u;
    let dt = (t_exit - t_enter) / f32(steps);
    let dims = vec3<f32>(f32(qu.nx), f32(qu.ny), f32(qu.nz));
    let ny_f = f32(qu.ny);
    let ds_char = (dt * ny_f) / max(qu.char_length_lb * 0.14, 1.0);

    var accum_rgb = vec3<f32>(0.0);
    var accum_a = 0.0;
    let q_thr = max(qu.q_threshold, 0.05);
    let skip_thr = q_thr * 0.12;

    var t = t_enter + ign * dt;
    var coarse = true;
    var iters = 0u;
    while t < t_exit && accum_a <= 0.96 && iters < 180u {
        iters = iters + 1u;
        let p_world = ro + rd * t;
        let uvw = (p_world * ny_f + 0.5 * dims + 0.5) / dims;
        let sample = textureSampleLevel(q_volume, q_sampler, uvw, 0.0);

        let q_val = sample.x;
        if q_val < skip_thr {
            coarse = true;
            t = t + 3.0 * dt;
            continue;
        }
        if coarse {
            // Backtrack half a coarse stride once upon entering an active vortex neighborhood
            t = max(t_enter, t - 1.5 * dt);
            coarse = false;
            continue;
        }

        if q_val > q_thr {
            let excess = clamp((q_val - q_thr) / (q_thr * 2.8), 0.0, 1.0);
            let density = pow(excess, 0.72) * qu.opacity;
            let step_alpha = clamp(1.0 - exp(-density * ds_char * 1.85), 0.0, 0.65);

            var core_col = vec3<f32>(0.32, 0.90, 0.76);
            if qu.color_mode == 0u {
                // Streamwise vorticity swirl sign: cyan (-) vs emerald-gold (~0) vs orange-red (+)
                let swirl = clamp(sample.y / 6.0, -1.0, 1.0);
                let col_neg = vec3<f32>(0.12, 0.76, 1.00);
                let col_mid = vec3<f32>(0.38, 0.94, 0.74);
                let col_pos = vec3<f32>(1.00, 0.48, 0.14);
                if swirl < 0.0 {
                    core_col = mix(col_mid, col_neg, -swirl);
                } else {
                    core_col = mix(col_mid, col_pos, swirl);
                }
            } else {
                // Velocity magnitude glow
                let spd = clamp((sample.z - 0.35) / 1.05, 0.0, 1.0);
                core_col = mix(vec3<f32>(0.18, 0.62, 1.0), vec3<f32>(1.0, 0.85, 0.25), spd);
            }
            // Brighten dense inner core ridge slightly for crisp 3D filament depth cues
            core_col = mix(core_col, vec3<f32>(0.96, 0.99, 1.0), 0.28 * excess);

            let trans = 1.0 - accum_a;
            accum_rgb = accum_rgb + trans * (core_col * step_alpha);
            accum_a = accum_a + trans * step_alpha;
        }
        t = t + dt;
    }

    if accum_a < 0.002 {
        return vec4<f32>(0.0);
    }
    // Premultiplied-compatible straight alpha output cleanly blended with AlphaBlending
    return vec4<f32>(accum_rgb / max(accum_a, 1.0e-4), accum_a);
}
