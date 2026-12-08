// GPU 3D Local Mean Age of Air PDE Solver (Sandberg 1981 / ASHRAE 129 HVAC & Data-Center Ventilation):
//   d(tau)/dt + u . grad(tau) = D_eff * Laplacian(tau) + 1.0
// Boundary conditions:
//   - Fresh-air supply inlet (cell_type == 2): tau = 0.0
//   - Solid obstacle / wall  (cell_type == 1): zero-flux Neumann (d(tau)/dn = 0)
//   - Exhaust outlet         (cell_type == 3): zero-gradient outflow
// Strictly 4 storage buffers (<= 8 WebGPU guaranteed minimum).

struct AgeUniforms {
    nx: u32,
    ny: u32,
    nz: u32,
    n_cells: u32,
    // x = dt [s], y = dx [m], z = d_eff [m^2/s], w = u_scale [m/s per velocity unit]
    phys: vec4<f32>,
};

@group(0) @binding(0) var<uniform> u: AgeUniforms;
@group(0) @binding(1) var<storage, read> vel: array<vec4<f32>>;         // (ux, uy, uz, rho)
@group(0) @binding(2) var<storage, read> cell_type: array<u32>;         // 0=fluid, 1=solid, 2=supply, 3=exhaust
@group(0) @binding(3) var<storage, read> age_in: array<f32>;            // tau_age [s]
@group(0) @binding(4) var<storage, read_write> age_out: array<f32>;

fn idx3(x: u32, y: u32, z: u32) -> u32 {
    return x + u.nx * (y + u.ny * z);
}

@compute @workgroup_size(64, 1, 1)
fn main(
    @builtin(local_invocation_index) lid: u32,
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(num_workgroups) nwg: vec3<u32>,
) {
    let idx = (wid.x + wid.y * nwg.x) * 64u + lid;
    if idx >= u.n_cells {
        return;
    }
    let ct = cell_type[idx];
    if ct == 1u {
        age_out[idx] = 0.0;
        return;
    }
    if ct == 2u {
        // Fresh supply air has age = 0 s
        age_out[idx] = 0.0;
        return;
    }

    let x = idx % u.nx;
    let rem = idx / u.nx;
    let y = rem % u.ny;
    let z = rem / u.ny;

    let tc = age_in[idx];
    let xm = select(x - 1u, 0u, x == 0u);
    let xp = select(x + 1u, u.nx - 1u, x + 1u == u.nx);
    let ym = select(y - 1u, 0u, y == 0u);
    let yp = select(y + 1u, u.ny - 1u, y + 1u == u.ny);
    let zm = select(z - 1u, 0u, z == 0u);
    let zp = select(z + 1u, u.nz - 1u, z + 1u == u.nz);

    let i_xm = idx3(xm, y, z);
    let i_xp = idx3(xp, y, z);
    let i_ym = idx3(x, ym, z);
    let i_yp = idx3(x, yp, z);
    let i_zm = idx3(x, y, zm);
    let i_zp = idx3(x, y, zp);

    // Zero-flux Neumann reflection against walls / solid cells / domain walls
    let t_xm = select(tc, age_in[i_xm], x > 0u && cell_type[i_xm] != 1u);
    let t_xp = select(tc, age_in[i_xp], x + 1u < u.nx && cell_type[i_xp] != 1u);
    let t_ym = select(tc, age_in[i_ym], y > 0u && cell_type[i_ym] != 1u);
    let t_yp = select(tc, age_in[i_yp], y + 1u < u.ny && cell_type[i_yp] != 1u);
    let t_zm = select(tc, age_in[i_zm], z > 0u && cell_type[i_zm] != 1u);
    let t_zp = select(tc, age_in[i_zp], z + 1u < u.nz && cell_type[i_zp] != 1u);

    let v = vel[idx];
    let u_s = u.phys.w;
    let ux = v.x * u_s;
    let uy = v.y * u_s;
    let uz = v.z * u_s;
    let dx = max(u.phys.y, 1.0e-5);
    let inv_dx = 1.0 / dx;

    // 1st-order monotone upwind advection (strictly positive, zero spurious negative ages)
    let adv = (max(ux, 0.0) * (tc - t_xm) + min(ux, 0.0) * (t_xp - tc)
             + max(uy, 0.0) * (tc - t_ym) + min(uy, 0.0) * (t_yp - tc)
             + max(uz, 0.0) * (tc - t_zm) + min(uz, 0.0) * (t_zp - tc)) * inv_dx;

    let lap = (t_xm + t_xp + t_ym + t_yp + t_zm + t_zp - 6.0 * tc) * (inv_dx * inv_dx);
    let dt = u.phys.x;
    let d_eff = max(u.phys.z, 0.0);

    let t_new = max(tc + dt * (-adv + d_eff * lap + 1.0), 0.0);
    age_out[idx] = t_new;
}
