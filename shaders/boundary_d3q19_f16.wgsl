struct Uniforms {
    nx: u32,
    ny: u32,
    nz: u32,
    step: u32,
    ramp_start_step: u32,
    ramp_steps: u32,
    z_periodic: u32,
    use_bouzidi: u32,
    use_trt: u32,
    collect_forces: u32,
    _pad1: u32,
    _pad2: u32,
    u_lb: f32,
    u_prev_lb: f32,
    tau_0: f32,
    smagorinsky_cs: f32,
};

struct PartialReduce {
    fx: f32,
    fy: f32,
    fz: f32,
    mass: f32,
    fluid_count: u32,
    bad_count: u32,
    fan_rho_sum: f32,
    fan_u_sum: f32,
    fan_cell_count: u32,
    amb_rho_sum: f32,
    amb_cell_count: u32,
    peak_u_lb: f32,
    jet_u_sum: f32,
    jet_cell_count: u32,
    _pad0: u32,
    _pad1: u32,
    mx: f32,
    my: f32,
    mz: f32,
    _pad_m: f32,
};

@group(0) @binding(0) var<uniform> u: Uniforms;
@group(0) @binding(1) var<storage, read> f_src: array<u32>;
@group(0) @binding(2) var<storage, read_write> f_dst: array<u32>;
@group(0) @binding(3) var<storage, read> sdf: array<f32>;
@group(0) @binding(4) var<storage, read_write> macro_field: array<vec4<f32>>;
@group(0) @binding(5) var<storage, read_write> partial_reduce: array<PartialReduce>;

const EX = array<i32, 19>(0, 1, -1, 0, 0, 0, 0, 1, -1, 1, -1, 1, -1, 1, -1, 0, 0, 0, 0);
const EY = array<i32, 19>(0, 0, 0, 1, -1, 0, 0, 1, 1, -1, -1, 0, 0, 0, 0, 1, -1, 1, -1);
const EZ = array<i32, 19>(0, 0, 0, 0, 0, 1, -1, 0, 0, 0, 0, 1, 1, -1, -1, 1, 1, -1, -1);
const W = array<f32, 19>(
    0.3333333333,
    0.0555555556, 0.0555555556, 0.0555555556, 0.0555555556, 0.0555555556, 0.0555555556,
    0.0277777778, 0.0277777778, 0.0277777778, 0.0277777778,
    0.0277777778, 0.0277777778, 0.0277777778, 0.0277777778,
    0.0277777778, 0.0277777778, 0.0277777778, 0.0277777778
);

fn feq(q: u32, rho: f32, ux: f32, uy: f32, uz: f32) -> f32 {
    let eu = f32(EX[q]) * ux + f32(EY[q]) * uy + f32(EZ[q]) * uz;
    let u2 = ux * ux + uy * uy + uz * uz;
    return W[q] * rho * (1.0 + 3.0 * eu + 4.5 * eu * eu - 1.5 * u2);
}

@compute @workgroup_size(1, 8, 8)
fn outlet_main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let y = gid.y;
    let z = gid.z;
    if y >= u.ny || z >= u.nz || u.nx < 2u {
        return;
    }

    let n = u.nx * u.ny * u.nz;
    let x_out = u.nx - 1u;
    let idx_out = x_out + u.nx * (y + u.ny * z);
    let idx_in = (x_out - 1u) + u.nx * (y + u.ny * z);

    if sdf[idx_out] < 0.0 {
        return;
    }

    let _dummy = f_src[0];
    let m_in = macro_field[idx_in];
    let ux_in = m_in.x;
    let uy_in = m_in.y;
    let uz_in = m_in.z;
    let rho_in = m_in.w;
    let ux_out = max(ux_in, 0.0);
    let rho_out = 1.0;

    let p0 = unpack2x16float(f_dst[idx_in]);
    let f0_out = feq(0u, rho_out, ux_out, uy_in, uz_in)
        + ((p0.x + W[0]) - feq(0u, rho_in, ux_in, uy_in, uz_in));
    f_dst[idx_out] = pack2x16float(vec2<f32>(f0_out - W[0], 0.0));

    let pairs_a = array<u32, 9>(1u, 3u, 5u, 7u, 8u, 11u, 12u, 15u, 16u);
    let pairs_b = array<u32, 9>(2u, 4u, 6u, 10u, 9u, 14u, 13u, 18u, 17u);
    for (var p = 0u; p < 9u; p = p + 1u) {
        let qa = pairs_a[p];
        let qb = pairs_b[p];
        let pair_in = unpack2x16float(f_dst[(p + 1u) * n + idx_in]);
        let fa_out = feq(qa, rho_out, ux_out, uy_in, uz_in)
            + ((pair_in.x + W[qa]) - feq(qa, rho_in, ux_in, uy_in, uz_in));
        let fb_out = feq(qb, rho_out, ux_out, uy_in, uz_in)
            + ((pair_in.y + W[qb]) - feq(qb, rho_in, ux_in, uy_in, uz_in));
        f_dst[(p + 1u) * n + idx_out] = pack2x16float(vec2<f32>(fa_out - W[qa], fb_out - W[qb]));
    }

    macro_field[idx_out] = vec4<f32>(ux_out, uy_in, uz_in, rho_out);
}
