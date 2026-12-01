struct Uniforms {
    nx: u32,
    ny: u32,
    step: u32,
    ramp_steps: u32,
    u_lb: f32,
    tau: f32,
    _pad0: f32,
    _pad1: f32,
};

@group(0) @binding(0) var<uniform> u: Uniforms;
@group(0) @binding(1) var<storage, read> f_src: array<f32>;
@group(0) @binding(2) var<storage, read_write> f_dst: array<f32>;
@group(0) @binding(3) var<storage, read> solid: array<u32>;
@group(0) @binding(4) var<storage, read_write> macro_field: array<vec4<f32>>;

const EX = array<i32, 9>(0, 1, -1, 0, 0, 1, -1, 1, -1);
const EY = array<i32, 9>(0, 0, 0, 1, -1, 1, 1, -1, -1);
const OPP = array<u32, 9>(0u, 2u, 1u, 4u, 3u, 8u, 7u, 6u, 5u);
const REFLECT_Y = array<u32, 9>(0u, 1u, 2u, 4u, 3u, 7u, 8u, 5u, 6u);
const W = array<f32, 9>(
    0.4444444444,
    0.1111111111, 0.1111111111, 0.1111111111, 0.1111111111,
    0.0277777778, 0.0277777778, 0.0277777778, 0.0277777778
);

fn feq(q: u32, rho: f32, ux: f32, uy: f32) -> f32 {
    let eu = f32(EX[q]) * ux + f32(EY[q]) * uy;
    let u2 = ux * ux + uy * uy;
    return W[q] * rho * (1.0 + 3.0 * eu + 4.5 * eu * eu - 1.5 * u2);
}

@compute @workgroup_size(16, 16, 1)
fn step_main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let x = gid.x;
    let y = gid.y;
    if x >= u.nx || y >= u.ny {
        return;
    }

    let n = u.nx * u.ny;
    let idx = x + u.nx * y;

    if solid[idx] != 0u {
        for (var q = 0u; q < 9u; q = q + 1u) {
            f_dst[q * n + idx] = W[q];
        }
        macro_field[idx] = vec4<f32>(0.0, 0.0, 1.0, 1.0);
        return;
    }

    var f: array<f32, 9>;
    for (var q = 0u; q < 9u; q = q + 1u) {
        var sx = i32(x) - EX[q];
        var sy = i32(y) - EY[q];
        var q_src = q;

        // Free-slip top/bottom tunnel walls
        if sy < 0 {
            sy = 0;
            q_src = REFLECT_Y[q];
        } else if sy >= i32(u.ny) {
            sy = i32(u.ny) - 1;
            q_src = REFLECT_Y[q];
        }

        if sx < 0 || sx >= i32(u.nx) {
            f[q] = f_src[q * n + idx];
        } else {
            let nb_idx = u32(sx) + u.nx * u32(sy);
            if solid[nb_idx] != 0u {
                // Half-way bounce-back on fluid-solid link
                f[q] = f_src[OPP[q] * n + idx];
            } else {
                f[q] = f_src[q_src * n + nb_idx];
            }
        }
    }

    // Zou-He velocity inlet at x = 0 matching initialized freestream velocity u_lb
    if x == 0u {
        let u_in = u.u_lb;
        let rho_in = (f[0] + f[3] + f[4] + 2.0 * (f[2] + f[6] + f[8])) / max(1.0 - u_in, 0.1);
        f[1] = f[2] + (2.0 / 3.0) * rho_in * u_in;
        f[5] = f[8] - 0.5 * (f[3] - f[4]) + (1.0 / 6.0) * rho_in * u_in;
        f[7] = f[6] + 0.5 * (f[3] - f[4]) + (1.0 / 6.0) * rho_in * u_in;
    }

    let rho = f[0] + f[1] + f[2] + f[3] + f[4] + f[5] + f[6] + f[7] + f[8];
    let inv_rho = 1.0 / max(rho, 0.05);
    let ux = ((f[1] + f[5] + f[7]) - (f[2] + f[6] + f[8])) * inv_rho;
    let uy = ((f[3] + f[5] + f[6]) - (f[4] + f[7] + f[8])) * inv_rho;

    // Smooth absorbing sponge over the last 20 cells before outlet to damp vortex/acoustic reflections
    var tau_eff = u.tau;
    if x + 21u >= u.nx {
        let s = f32(x + 21u - u.nx) / 20.0;
        tau_eff = min(tau_eff + 0.65 * s * s, 2.0);
    }

    // Two-Relaxation-Time (TRT) collision with magic parameter Lambda = 1/4
    let omega_plus = 1.0 / tau_eff;
    let tau_minus = 0.5 + 0.25 / max(tau_eff - 0.5, 0.002);
    let omega_minus = 1.0 / tau_minus;

    var eq: array<f32, 9>;
    for (var q = 0u; q < 9u; q = q + 1u) {
        eq[q] = feq(q, rho, ux, uy);
    }

    // Rest population
    f_dst[idx] = f[0] - omega_plus * (f[0] - eq[0]);

    // Symmetric/antisymmetric pairs: (1,2), (3,4), (5,8), (6,7)
    let pairs_a = array<u32, 4>(1u, 3u, 5u, 6u);
    let pairs_b = array<u32, 4>(2u, 4u, 8u, 7u);
    for (var p = 0u; p < 4u; p = p + 1u) {
        let qa = pairs_a[p];
        let qb = pairs_b[p];
        let f_plus = 0.5 * (f[qa] + f[qb]);
        let f_minus = 0.5 * (f[qa] - f[qb]);
        let eq_plus = 0.5 * (eq[qa] + eq[qb]);
        let eq_minus = 0.5 * (eq[qa] - eq[qb]);
        let dp = omega_plus * (f_plus - eq_plus);
        let dm = omega_minus * (f_minus - eq_minus);
        f_dst[qa * n + idx] = f[qa] - dp - dm;
        f_dst[qb * n + idx] = f[qb] - dp + dm;
    }

    macro_field[idx] = vec4<f32>(ux, uy, rho, 0.0);
}

@compute @workgroup_size(1, 64, 1)
fn outlet_main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let y = gid.y;
    if y >= u.ny || u.nx < 2u {
        return;
    }
    let n = u.nx * u.ny;
    let x_out = u.nx - 1u;
    let idx_out = x_out + u.nx * y;
    let idx_in = (x_out - 1u) + u.nx * y;

    if solid[idx_out] != 0u {
        return;
    }

    // Guo non-equilibrium extrapolation pressure outlet pinned cleanly at rho_out = 1.0
    let m_in = macro_field[idx_in];
    let ux_in = m_in.x;
    let uy_in = m_in.y;
    let rho_in = m_in.z;
    let ux_out = max(ux_in, 0.0);
    let rho_out = 1.0;

    for (var q = 0u; q < 9u; q = q + 1u) {
        let f_nb = f_dst[q * n + idx_in];
        let feq_nb = feq(q, rho_in, ux_in, uy_in);
        let feq_out = feq(q, rho_out, ux_out, uy_in);
        f_dst[q * n + idx_out] = feq_out + (f_nb - feq_nb);
    }
    macro_field[idx_out] = vec4<f32>(ux_out, uy_in, rho_out, 0.0);
}
