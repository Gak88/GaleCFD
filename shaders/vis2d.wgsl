struct Vis2dUniforms {
    nx: u32,
    ny: u32,
    mode: u32, // 0 = Vorticity (Coolwarm), 1 = Velocity |u| (Turbo)
    _pad: u32,
    u_ref: f32,
    vort_scale: f32,
    _pad1: f32,
    _pad2: f32,
};

@group(0) @binding(0) var<uniform> vis: Vis2dUniforms;
@group(0) @binding(1) var<storage, read> macro_field: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> solid: array<u32>;

struct VsOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

@vertex
fn vs_main(@builtin(vertex_index) vid: u32) -> VsOut {
    // Fullscreen triangle covering NDC [-1, 1] x [-1, 1]
    var positions = array<vec2<f32>, 3>(
        vec2<f32>(-1.0, -1.0),
        vec2<f32>(3.0, -1.0),
        vec2<f32>(-1.0, 3.0)
    );
    let p = positions[vid];
    var out: VsOut;
    out.pos = vec4<f32>(p, 0.0, 1.0);
    // Map NDC y=+1 to top (uv.y = 1.0) so y=0 is bottom and y=ny-1 is top
    out.uv = vec2<f32>((p.x + 1.0) * 0.5, (p.y + 1.0) * 0.5);
    return out;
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

fn colormap_coolwarm(t_in: f32) -> vec3<f32> {
    // Symmetric diverging palette: deep cyan-blue -> clean near-white/slate -> vivid amber-red
    let t = clamp(t_in, -1.0, 1.0);
    let mid = vec3<f32>(0.11, 0.14, 0.19);
    let pos_mid = vec3<f32>(0.92, 0.36, 0.18);
    let pos_hi = vec3<f32>(1.00, 0.84, 0.36);
    let neg_mid = vec3<f32>(0.15, 0.55, 0.94);
    let neg_hi = vec3<f32>(0.42, 0.92, 1.00);
    if t >= 0.0 {
        if t < 0.6 {
            return mix(mid, pos_mid, t / 0.6);
        }
        return mix(pos_mid, pos_hi, (t - 0.6) / 0.4);
    } else {
        let a = -t;
        if a < 0.6 {
            return mix(mid, neg_mid, a / 0.6);
        }
        return mix(neg_mid, neg_hi, (a - 0.6) / 0.4);
    }
}

fn sample_vel(x: i32, y: i32) -> vec2<f32> {
    let cx = u32(clamp(x, 0, i32(vis.nx) - 1));
    let cy = u32(clamp(y, 0, i32(vis.ny) - 1));
    return macro_field[cx + vis.nx * cy].xy;
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    let fx = clamp(in.uv.x, 0.0, 0.999999) * f32(vis.nx);
    let fy = clamp(in.uv.y, 0.0, 0.999999) * f32(vis.ny);
    let ix = i32(fx);
    let iy = i32(fy);
    let idx = u32(ix) + vis.nx * u32(iy);

    if solid[idx] != 0u {
        // Subtle metallic cylinder/wall shading
        return vec4<f32>(0.84, 0.87, 0.91, 1.0);
    }

    // Bilinear sample velocity
    let x0 = i32(floor(fx - 0.5));
    let y0 = i32(floor(fy - 0.5));
    let tx = (fx - 0.5) - f32(x0);
    let ty = (fy - 0.5) - f32(y0);
    let v00 = sample_vel(x0, y0);
    let v10 = sample_vel(x0 + 1, y0);
    let v01 = sample_vel(x0, y0 + 1);
    let v11 = sample_vel(x0 + 1, y0 + 1);
    let vel = mix(mix(v00, v10, tx), mix(v01, v11, tx), ty);

    var rgb = vec3<f32>(0.0);
    if vis.mode == 0u {
        // Central-difference vorticity omega_z = dv/dx - du/dy
        let dv_dx = 0.5 * (sample_vel(ix + 1, iy).y - sample_vel(ix - 1, iy).y);
        let du_dy = 0.5 * (sample_vel(ix, iy + 1).x - sample_vel(ix, iy - 1).x);
        let omega = (dv_dx - du_dy) / max(vis.vort_scale, 1e-4);
        let norm_v = tanh(omega * 1.4);
        rgb = colormap_coolwarm(norm_v);
    } else {
        let speed = length(vel) / max(vis.u_ref, 1e-4);
        rgb = colormap_turbo(speed / 1.45);
    }

    return vec4<f32>(rgb, 1.0);
}
