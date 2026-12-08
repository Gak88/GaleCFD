// Dynamic Multi-Level 2:1 GPU AMR Kernels (D2Q9 volumetric cell-centered AMR):
// 1. `compute_error_indicator`: evaluates |Q| (2D vorticity/strain), |grad u|, |grad rho| per cell
// 2. `prolongate_c2f`: conservative coarse -> 2x2 fine prolongation with Dupuis-Chopard/Rohde
//    non-equilibrium viscous stress rescaling: f_fine = f_eq + (tau_f / (2 * tau_c)) * f_neq_c
// 3. `restrict_f2c`: conservative volumetric 2x2 fine -> coarse restriction preserving exact
//    mass, momentum, and rescaled viscous stress: f_coarse = f_eq + (2 * tau_c / tau_f) * f_neq_bar
// Strictly 5 storage buffers (<= 8 WebGPU guaranteed minimum).

struct AmrUniforms {
    c_nx: u32,
    c_ny: u32,
    f_nx: u32,
    f_ny: u32,
    // x = tau_coarse, y = tau_fine, z = refine_x0 (coarse origin), w = refine_y0 (coarse origin)
    params: vec4<f32>,
};

@group(0) @binding(0) var<uniform> u: AmrUniforms;
@group(0) @binding(1) var<storage, read> coarse_f: array<f32>;        // [9 * c_nx * c_ny]
@group(0) @binding(2) var<storage, read_write> fine_f: array<f32>;    // [9 * f_nx * f_ny]
@group(0) @binding(3) var<storage, read_write> coarse_out: array<f32>; // [9 * c_nx * c_ny]
@group(0) @binding(4) var<storage, read> coarse_macro: array<vec4<f32>>; // (ux, uy, rho, 0)
@group(0) @binding(5) var<storage, read_write> error_ind: array<vec4<f32>>; // (|Q|, |grad_u|, |grad_rho|, combined)

const EX = array<i32, 9>(0, 1, 0, -1, 0, 1, -1, -1, 1);
const EY = array<i32, 9>(0, 0, 1, 0, -1, 1, 1, -1, -1);
const W = array<f32, 9>(
    0.4444444444,
    0.1111111111, 0.1111111111, 0.1111111111, 0.1111111111,
    0.0277777778, 0.0277777778, 0.0277777778, 0.0277777778
);

fn feq9(q: u32, rho: f32, ux: f32, uy: f32) -> f32 {
    let eu = f32(EX[q]) * ux + f32(EY[q]) * uy;
    let uu = ux * ux + uy * uy;
    return W[q] * rho * (1.0 + 3.0 * eu + 4.5 * eu * eu - 1.5 * uu);
}

@compute @workgroup_size(64, 1, 1)
fn compute_error_indicator(
    @builtin(local_invocation_index) lid: u32,
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(num_workgroups) nwg: vec3<u32>,
) {
    let n = u.c_nx * u.c_ny;
    let idx = (wid.x + wid.y * nwg.x) * 64u + lid;
    if idx >= n {
        return;
    }
    let x = idx % u.c_nx;
    let y = idx / u.c_nx;
    let xm = select(x - 1u, 0u, x == 0u);
    let xp = select(x + 1u, u.c_nx - 1u, x + 1u == u.c_nx);
    let ym = select(y - 1u, 0u, y == 0u);
    let yp = select(y + 1u, u.c_ny - 1u, y + 1u == u.c_ny);

    let m_xm = coarse_macro[xm + u.c_nx * y];
    let m_xp = coarse_macro[xp + u.c_nx * y];
    let m_ym = coarse_macro[x + u.c_nx * ym];
    let m_yp = coarse_macro[x + u.c_nx * yp];

    let dudx = 0.5 * (m_xp.x - m_xm.x);
    let dvdx = 0.5 * (m_xp.y - m_xm.y);
    let dudy = 0.5 * (m_yp.x - m_ym.x);
    let dvdy = 0.5 * (m_yp.y - m_ym.y);
    let drdx = 0.5 * (m_xp.z - m_xm.z);
    let drdy = 0.5 * (m_yp.z - m_ym.z);

    let omega_z = dvdx - dudy;
    let s2 = dudx * dudx + dvdy * dvdy + 0.5 * (dudy + dvdx) * (dudy + dvdx);
    let q_crit = 0.5 * (0.5 * omega_z * omega_z - s2);
    let grad_u = sqrt(dudx * dudx + dvdx * dvdx + dudy * dudy + dvdy * dvdy);
    let grad_r = sqrt(drdx * drdx + drdy * drdy);
    let score = abs(omega_z) + 0.5 * grad_u + 2.0 * grad_r + 2.0 * max(q_crit, 0.0);
    error_ind[idx] = vec4<f32>(q_crit, grad_u, grad_r, score);
}

@compute @workgroup_size(64, 1, 1)
fn prolongate_c2f(
    @builtin(local_invocation_index) lid: u32,
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(num_workgroups) nwg: vec3<u32>,
) {
    let nf = u.f_nx * u.f_ny;
    let nc = u.c_nx * u.c_ny;
    let f_idx = (wid.x + wid.y * nwg.x) * 64u + lid;
    if f_idx >= nf {
        return;
    }
    let fx = f_idx % u.f_nx;
    let fy = f_idx / u.f_nx;
    let cx = min(u32(u.params.z) + (fx >> 1u), u.c_nx - 1u);
    let cy = min(u32(u.params.w) + (fy >> 1u), u.c_ny - 1u);
    let c_idx = cx + u.c_nx * cy;

    var rho = 0.0;
    var mx = 0.0;
    var my = 0.0;
    var fc: array<f32, 9>;
    for (var q = 0u; q < 9u; q = q + 1u) {
        let v = coarse_f[q * nc + c_idx];
        fc[q] = v;
        rho += v;
        mx += f32(EX[q]) * v;
        my += f32(EY[q]) * v;
    }
    rho = max(rho, 1.0e-4);
    let ux = mx / rho;
    let uy = my / rho;
    // Exact Dupuis-Chopard (2003) / Rohde (2006) viscous stress rescaling across 2:1 AMR jump
    let scale = clamp(u.params.y / max(2.0 * u.params.x, 1.0e-4), 0.1, 2.0);
    for (var q = 0u; q < 9u; q = q + 1u) {
        let feq = feq9(q, rho, ux, uy);
        fine_f[q * nf + f_idx] = feq + scale * (fc[q] - feq);
    }
}

@compute @workgroup_size(64, 1, 1)
fn restrict_f2c(
    @builtin(local_invocation_index) lid: u32,
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(num_workgroups) nwg: vec3<u32>,
) {
    let sub_cx = u.f_nx >> 1u;
    let sub_cy = u.f_ny >> 1u;
    let n_sub = sub_cx * sub_cy;
    let nf = u.f_nx * u.f_ny;
    let nc = u.c_nx * u.c_ny;
    let tid = (wid.x + wid.y * nwg.x) * 64u + lid;
    if tid >= n_sub {
        return;
    }
    let lx = tid % sub_cx;
    let ly = tid / sub_cx;
    let cx = u32(u.params.z) + lx;
    let cy = u32(u.params.w) + ly;
    if cx >= u.c_nx || cy >= u.c_ny {
        return;
    }
    let c_idx = cx + u.c_nx * cy;
    let fx0 = lx * 2u;
    let fy0 = ly * 2u;
    let f00 = fx0 + u.f_nx * fy0;
    let f10 = (fx0 + 1u) + u.f_nx * fy0;
    let f01 = fx0 + u.f_nx * (fy0 + 1u);
    let f11 = (fx0 + 1u) + u.f_nx * (fy0 + 1u);

    // Exact volumetric average of 2x2 fine child cells preserves mass and momentum identically!
    var f_bar: array<f32, 9>;
    var rho = 0.0;
    var mx = 0.0;
    var my = 0.0;
    for (var q = 0u; q < 9u; q = q + 1u) {
        let qoff = q * nf;
        let v = 0.25 * (fine_f[qoff + f00] + fine_f[qoff + f10] + fine_f[qoff + f01] + fine_f[qoff + f11]);
        f_bar[q] = v;
        rho += v;
        mx += f32(EX[q]) * v;
        my += f32(EY[q]) * v;
    }
    rho = max(rho, 1.0e-4);
    let ux = mx / rho;
    let uy = my / rho;
    let scale = clamp((2.0 * u.params.x) / max(u.params.y, 1.0e-4), 0.1, 4.0);
    for (var q = 0u; q < 9u; q = q + 1u) {
        let feq = feq9(q, rho, ux, uy);
        coarse_out[q * nc + c_idx] = feq + scale * (f_bar[q] - feq);
    }
}
