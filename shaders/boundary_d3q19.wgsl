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

@group(0) @binding(0) var<uniform> u: Uniforms;
@group(0) @binding(1) var<storage, read> f_src: array<f32>;
@group(0) @binding(2) var<storage, read_write> f_dst: array<f32>;
@group(0) @binding(3) var<storage, read> sdf: array<f32>;
@group(0) @binding(4) var<storage, read_write> macro_field: array<vec4<f32>>;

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

    // Touch f_src cleanly so layout matches lbm_d3q19.wgsl identically
    let _dummy = f_src[0];

    let m_in = macro_field[idx_in];
    let ux_in = m_in.x;
    let uy_in = m_in.y;
    let uz_in = m_in.z;
    let rho_in = m_in.w;
    let ux_out = max(ux_in, 0.0);
    let rho_out = 1.0;

    for (var q = 0u; q < 19u; q = q + 1u) {
        let f_nb = f_dst[q * n + idx_in];
        let feq_nb = feq(q, rho_in, ux_in, uy_in, uz_in);
        let feq_out = feq(q, rho_out, ux_out, uy_in, uz_in);
        f_dst[q * n + idx_out] = feq_out + (f_nb - feq_nb);
    }

    macro_field[idx_out] = vec4<f32>(ux_out, uy_in, uz_in, rho_out);
}
