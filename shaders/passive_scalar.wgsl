// Passive scalar advection-diffusion solver using conservative upwind + van Leer TVD limiter.
// Strictly uses 4 storage buffers (1: macro_field RO, 2: sdf RO, 3: scalar_in RO, 4: scalar_out RW).

struct ScalarUniformsWgsl {
    nx: u32,
    ny: u32,
    nz: u32,
    source_mode: u32, // 0 = InletFace, 1 = InletTopHalf, 2 = FanPorts, 3 = BoxRegion
    diffusivity_lb: f32,
    num_fan_boxes: u32,
    _pad0: u32,
    _pad1: u32,
    box_min: vec4<f32>,
    box_max: vec4<f32>,
    fan_box_min: array<vec4<f32>, 8>,
    fan_box_max: array<vec4<f32>, 8>,
};

@group(0) @binding(0) var<uniform> sc: ScalarUniformsWgsl;
@group(0) @binding(1) var<storage, read> macro_field: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> sdf: array<f32>;
@group(0) @binding(3) var<storage, read> c_in: array<f32>;
@group(0) @binding(4) var<storage, read_write> c_out: array<f32>;

fn idx3(x: u32, y: u32, z: u32) -> u32 {
    return x + sc.nx * (y + sc.ny * z);
}

fn van_leer(r: f32) -> f32 {
    if r <= 0.0 {
        return 0.0;
    }
    return (r + abs(r)) / (1.0 + abs(r));
}

fn axis_flux(
    c_m2: f32,
    c_m1: f32,
    c_0: f32,
    c_p1: f32,
    c_p2: f32,
    u_face_p: f32,
    u_face_m: f32,
    u0_axis: f32,
    f_p: bool,
    f_m: bool,
    out_p: bool,
    out_m: bool,
) -> f32 {
    // Advective + diffusive fluxes across + and - faces; solid walls = zero flux, domain exits = upwind outflow
    var f_plus = 0.0;
    if f_p {
        let diff_p = -sc.diffusivity_lb * (c_p1 - c_0);
        var c_face = 0.0;
        if u_face_p >= 0.0 {
            let dc = c_p1 - c_0;
            let r = select(0.0, (c_0 - c_m1) / dc, abs(dc) > 1.0e-7);
            c_face = c_0 + 0.5 * van_leer(r) * dc;
        } else {
            let dc = c_0 - c_p1;
            let r = select(0.0, (c_p1 - c_p2) / dc, abs(dc) > 1.0e-7);
            c_face = c_p1 + 0.5 * van_leer(r) * dc;
        }
        f_plus = u_face_p * c_face + diff_p;
    } else if out_p {
        f_plus = max(u0_axis, 0.0) * c_0;
    }

    var f_minus = 0.0;
    if f_m {
        let diff_m = -sc.diffusivity_lb * (c_0 - c_m1);
        var c_face = 0.0;
        if u_face_m >= 0.0 {
            let dc = c_0 - c_m1;
            let r = select(0.0, (c_m1 - c_m2) / dc, abs(dc) > 1.0e-7);
            c_face = c_m1 + 0.5 * van_leer(r) * dc;
        } else {
            let dc = c_m1 - c_0;
            let r = select(0.0, (c_0 - c_p1) / dc, abs(dc) > 1.0e-7);
            c_face = c_0 + 0.5 * van_leer(r) * dc;
        }
        f_minus = u_face_m * c_face + diff_m;
    } else if out_m {
        f_minus = min(u0_axis, 0.0) * c_0;
    }

    return f_plus - f_minus;
}

@compute @workgroup_size(32, 2, 2)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let x = gid.x;
    let y = gid.y;
    let z = gid.z;
    if x >= sc.nx || y >= sc.ny || z >= sc.nz {
        return;
    }

    let id = idx3(x, y, z);
    if sdf[id] < 0.0 {
        c_out[id] = 0.0;
        return;
    }

    // Source Dirichlet regions
    if sc.source_mode == 0u && x <= 1u {
        c_out[id] = 1.0;
        return;
    }
    if sc.source_mode == 1u && x <= 1u {
        let val = select(0.0, 1.0, f32(y) >= 0.5 * f32(sc.ny));
        c_out[id] = val;
        return;
    }
    if sc.source_mode == 2u {
        let count = min(sc.num_fan_boxes, 8u);
        let px = f32(x);
        let py = f32(y);
        let pz = f32(z);
        for (var i = 0u; i < count; i = i + 1u) {
            let bmin = sc.fan_box_min[i];
            let bmax = sc.fan_box_max[i];
            if px >= bmin.x && px <= bmax.x && py >= bmin.y && py <= bmax.y && pz >= bmin.z && pz <= bmax.z {
                c_out[id] = 1.0;
                return;
            }
        }
    }
    if sc.source_mode == 3u
        && f32(x) >= sc.box_min.x && f32(x) <= sc.box_max.x
        && f32(y) >= sc.box_min.y && f32(y) <= sc.box_max.y
        && f32(z) >= sc.box_min.z && f32(z) <= sc.box_max.z
    {
        c_out[id] = 1.0;
        return;
    }
    if sc.source_mode != 0u && sc.source_mode != 1u && x <= 1u {
        c_out[id] = 0.0;
        return;
    }

    let xm1 = select(x - 1u, 0u, x == 0u);
    let xm2 = select(x - 2u, 0u, x < 2u);
    let xp1 = min(x + 1u, sc.nx - 1u);
    let xp2 = min(x + 2u, sc.nx - 1u);

    let ym1 = select(y - 1u, 0u, y == 0u);
    let ym2 = select(y - 2u, 0u, y < 2u);
    let yp1 = min(y + 1u, sc.ny - 1u);
    let yp2 = min(y + 2u, sc.ny - 1u);

    let zm1 = select(z - 1u, 0u, z == 0u);
    let zm2 = select(z - 2u, 0u, z < 2u);
    let zp1 = min(z + 1u, sc.nz - 1u);
    let zp2 = min(z + 2u, sc.nz - 1u);

    let c0 = c_in[id];
    let u0 = macro_field[id].xyz;

    let id_xm = idx3(xm1, y, z);
    let id_xp = idx3(xp1, y, z);
    let id_ym = idx3(x, ym1, z);
    let id_yp = idx3(x, yp1, z);
    let id_zm = idx3(x, y, zm1);
    let id_zp = idx3(x, y, zp1);

    let fx_m = x > 0u && sdf[id_xm] >= 0.0;
    let fx_p = x + 1u < sc.nx && sdf[id_xp] >= 0.0;
    let fy_m = y > 0u && sdf[id_ym] >= 0.0;
    let fy_p = y + 1u < sc.ny && sdf[id_yp] >= 0.0;
    let fz_m = z > 0u && sdf[id_zm] >= 0.0;
    let fz_p = z + 1u < sc.nz && sdf[id_zp] >= 0.0;

    let ux_p = 0.5 * (u0.x + macro_field[id_xp].x);
    let ux_m = 0.5 * (u0.x + macro_field[id_xm].x);
    let uy_p = 0.5 * (u0.y + macro_field[id_yp].y);
    let uy_m = 0.5 * (u0.y + macro_field[id_ym].y);
    let uz_p = 0.5 * (u0.z + macro_field[id_zp].z);
    let uz_m = 0.5 * (u0.z + macro_field[id_zm].z);

    let div_x = axis_flux(
        c_in[idx3(xm2, y, z)], c_in[id_xm], c0, c_in[id_xp], c_in[idx3(xp2, y, z)],
        ux_p, ux_m, u0.x, fx_p, fx_m, x + 1u == sc.nx, x == 0u
    );
    let div_y = axis_flux(
        c_in[idx3(x, ym2, z)], c_in[id_ym], c0, c_in[id_yp], c_in[idx3(x, yp2, z)],
        uy_p, uy_m, u0.y, fy_p, fy_m, y + 1u == sc.ny, y == 0u
    );
    let div_z = axis_flux(
        c_in[idx3(x, y, zm2)], c_in[id_zm], c0, c_in[id_zp], c_in[idx3(x, y, zp2)],
        uz_p, uz_m, u0.z, fz_p, fz_m, z + 1u == sc.nz, z == 0u
    );

    let next_c = clamp(c0 - (div_x + div_y + div_z), 0.0, 1.0);
    c_out[id] = next_c;
}
