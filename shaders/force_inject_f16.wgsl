enable f16;
// Strang-split 2nd-order Dellar/Guo body-force & Low-Mach mass-source injector (f16).
// Runs in pre-collide (phase=0) and post-collide (phase=1) halves around each AA step.
// Zero overhead when no module attaches `FieldKey::Force` (not dispatched).

struct ForceInjectUniforms {
    nx: u32,
    ny: u32,
    nz: u32,
    n_cells: u32,
    parity: u32,
    phase: u32,
    flags: u32,
    mode: u32,
};

@group(0) @binding(0) var<uniform> u: ForceInjectUniforms;
@group(0) @binding(1) var<storage, read_write> f_buf_a: array<f16>;
@group(0) @binding(2) var<storage, read_write> f_buf_b: array<f16>;
@group(0) @binding(3) var<storage, read> sdf: array<f32>;
@group(0) @binding(4) var<storage, read_write> macro_field: array<vec4<f32>>;
@group(0) @binding(5) var<storage, read_write> force_field: array<vec4<f32>>;

const EX = array<i32, 19>(0, 1, -1, 0, 0, 0, 0, 1, -1, 1, -1, 1, -1, 1, -1, 0, 0, 0, 0);
const EY = array<i32, 19>(0, 0, 0, 1, -1, 0, 0, 1, 1, -1, -1, 0, 0, 0, 0, 1, -1, 1, -1);
const EZ = array<i32, 19>(0, 0, 0, 0, 0, 1, -1, 0, 0, 0, 0, 1, 1, -1, -1, 1, 1, -1, -1);
const OPP = array<u32, 19>(
    0u, 2u, 1u, 4u, 3u, 6u, 5u, 10u, 9u, 8u, 7u, 14u, 13u, 12u, 11u, 18u, 17u, 16u, 15u
);
const W = array<f32, 19>(
    0.3333333333,
    0.0555555556, 0.0555555556, 0.0555555556, 0.0555555556, 0.0555555556, 0.0555555556,
    0.0277777778, 0.0277777778, 0.0277777778, 0.0277777778,
    0.0277777778, 0.0277777778, 0.0277777778, 0.0277777778,
    0.0277777778, 0.0277777778, 0.0277777778, 0.0277777778
);

fn read_f_raw(cell: u32, slot: u32) -> f32 {
    if slot < 10u {
        return f32(f_buf_a[slot * u.n_cells + cell]);
    }
    return f32(f_buf_b[(slot - 10u) * u.n_cells + cell]);
}

// Unbiased IEEE-754 f16 stochastic rounding (Croci et al. 2022):
// Prevents sub-ULP buoyancy force increments (|delta| < 0.5*ULP_f16) from stagnating to zero
// while preserving exact expectation E[SR_f16(x)] = x and exact momentum conservation.
fn round_f16_sr(val: f32, seed: u32) -> f16 {
    let lo = f16(val);
    let lo_f = f32(lo);
    let err = val - lo_f;
    if abs(err) < 1.0e-30 {
        return lo;
    }
    let bits = bitcast<u32>(val);
    let exp_raw = i32((bits >> 23u) & 0xffu) - 127;
    let ulp_exp = max(exp_raw, -14) - 10;
    let ulp = bitcast<f32>(u32(ulp_exp + 127) << 23u);
    var h = seed * 747796405u + 2891336453u;
    h = ((h >> ((h >> 28u) + 4u)) ^ h) * 277803737u;
    let u01 = f32((h ^ (h >> 22u)) & 0x00ffffffu) * (1.0 / 16777216.0);
    if abs(err) > u01 * ulp {
        return f16(lo_f + select(-ulp, ulp, err > 0.0));
    }
    return lo;
}

fn write_f_raw(cell: u32, slot: u32, val: f32, seed: u32) {
    let hval = round_f16_sr(val, seed);
    if slot < 10u {
        f_buf_a[slot * u.n_cells + cell] = hval;
    } else {
        f_buf_b[(slot - 10u) * u.n_cells + cell] = hval;
    }
}

fn neighbor_cell(x: i32, y: i32, z: i32, dx: i32, dy: i32, dz: i32) -> i32 {
    var nx_i = x + dx;
    var ny_i = y + dy;
    var nz_i = z + dz;
    let nx = i32(u.nx);
    let ny = i32(u.ny);
    let nz = i32(u.nz);

    if (u.flags & 2u) != 0u {
        nx_i = (nx_i + nx) % nx;
    } else if nx_i < 0 || nx_i >= nx {
        return -1;
    }
    if (u.flags & 4u) != 0u {
        ny_i = (ny_i + ny) % ny;
    } else if ny_i < 0 || ny_i >= ny {
        return -1;
    }
    if (u.flags & 1u) != 0u {
        nz_i = (nz_i + nz) % nz;
    } else if nz_i < 0 || nz_i >= nz {
        return -1;
    }
    return nx_i + nx * (ny_i + ny * nz_i);
}

@compute @workgroup_size(64, 1, 1)
fn main(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(num_workgroups) nwg: vec3<u32>,
) {
    let idx = (wid.y * nwg.x + wid.x) * 64u + lid.x;
    if idx >= u.n_cells {
        return;
    }
    if sdf[idx] < 0.0 {
        return;
    }
    if u.mode == 1u && u.phase == 1u {
        return;
    }
    let f4 = force_field[idx];
    let f_vec = f4.xyz;
    let q_mass = f4.w;
    if u.mode == 0u {
        if dot(f_vec, f_vec) < 1.0e-30 && abs(q_mass) < 1.0e-30 {
            return;
        }
    } else {
        if q_mass <= 1.0e-6 {
            force_field[idx] = vec4<f32>(0.0);
            return;
        }
    }

    let x = i32(idx % u.nx);
    let yz = idx / u.nx;
    let y = i32(yz % u.ny);
    let z = i32(yz / u.ny);

    var f_loc: array<f32, 19>;
    var cells: array<i32, 19>;
    var slots: array<u32, 19>;

    let m_prev = macro_field[idx];
    var rho = 0.0;
    var mx = 0.0;
    var my = 0.0;
    var mz = 0.0;
    var all_in = true;

    for (var q = 0u; q < 19u; q = q + 1u) {
        var c_idx = i32(idx);
        var sl = q;
        if u.parity == 0u {
            if u.phase == 0u {
                c_idx = i32(idx);
                sl = q;
            } else {
                c_idx = i32(idx);
                sl = OPP[q];
            }
        } else {
            if u.phase == 0u {
                c_idx = neighbor_cell(x, y, z, -EX[q], -EY[q], -EZ[q]);
                sl = OPP[q];
            } else {
                c_idx = neighbor_cell(x, y, z, EX[q], EY[q], EZ[q]);
                sl = q;
            }
        }
        cells[q] = c_idx;
        slots[q] = sl;
        if c_idx >= 0 {
            let raw_v = read_f_raw(u32(c_idx), sl);
            let fv = raw_v + W[sl];
            f_loc[q] = raw_v;
            rho += fv;
            mx += f32(EX[q]) * fv;
            my += f32(EY[q]) * fv;
            mz += f32(EZ[q]) * fv;
        } else {
            all_in = false;
            f_loc[q] = 0.0;
        }
    }

    let base_seed = (idx * 2654435761u)
        ^ (u.parity * 3266489917u)
        ^ (u.phase * 668265263u)
        ^ bitcast<u32>(m_prev.x)
        ^ bitcast<u32>(m_prev.y)
        ^ bitcast<u32>(m_prev.w);

    if u.mode == 1u {
        if !all_in || rho <= 0.05 {
            force_field[idx] = vec4<f32>(0.0);
            return;
        }
        let inv_rho = 1.0 / rho;
        let u_star = vec3<f32>(mx, my, mz) * inv_rho;
        let alpha = clamp(q_mass, 0.0, 1.0);
        var f_ibm = (alpha * rho) * (f_vec - u_star);
        let fm = length(f_ibm);
        let f_max = 0.25 * rho;
        if fm > f_max {
            f_ibm = f_ibm * (f_max / fm);
        }
        let u_mid = u_star + 0.5 * f_ibm * inv_rho;
        var actual_md = 0.0;
        for (var q = 1u; q < 19u; q = q + 1u) {
            let c_idx = cells[q];
            if c_idx < 0 {
                continue;
            }
            let eq = vec3<f32>(f32(EX[q]), f32(EY[q]), f32(EZ[q]));
            let eu = dot(eq, u_mid);
            let ef = dot(eq, f_ibm);
            let uf = dot(u_mid, f_ibm);
            let s_guo = W[q] * (3.0 * (ef - uf) + 9.0 * eu * ef);
            let hv = round_f16_sr(f_loc[q] + s_guo, base_seed ^ (q * 2246822519u));
            if slots[q] < 10u {
                f_buf_a[slots[q] * u.n_cells + u32(c_idx)] = hv;
            } else {
                f_buf_b[(slots[q] - 10u) * u.n_cells + u32(c_idx)] = hv;
            }
            actual_md += f32(hv) - f_loc[q];
        }
        f_buf_a[idx] = round_f16_sr(f_loc[0] - actual_md, base_seed);
        force_field[idx] = vec4<f32>(f_ibm, alpha);
        return;
    }

    var u_vel = m_prev.xyz;
    if all_in && rho > 0.05 {
        let inv_rho = 1.0 / rho;
        if u.phase == 0u {
            u_vel = (vec3<f32>(mx, my, mz) + 0.5 * f_vec) * inv_rho;
        } else {
            u_vel = vec3<f32>(mx, my, mz) * inv_rho;
        }
    }

    var actual_mass_delta = 0.0;
    for (var q = 1u; q < 19u; q = q + 1u) {
        let c_idx = cells[q];
        if c_idx < 0 {
            continue;
        }
        let eq = vec3<f32>(f32(EX[q]), f32(EY[q]), f32(EZ[q]));
        let eu = dot(eq, u_vel);
        let ef = dot(eq, f_vec);
        let uf = dot(u_vel, f_vec);
        let s_guo = W[q] * (3.0 * (ef - uf) + 9.0 * eu * ef);
        let s_mass = W[q] * q_mass * (1.0 + 3.0 * eu);
        let delta = 0.5 * (s_guo + s_mass);
        let hv = round_f16_sr(f_loc[q] + delta, base_seed ^ (q * 2246822519u));
        if slots[q] < 10u {
            f_buf_a[slots[q] * u.n_cells + u32(c_idx)] = hv;
        } else {
            f_buf_b[(slots[q] - 10u) * u.n_cells + u32(c_idx)] = hv;
        }
        actual_mass_delta += f32(hv) - f_loc[q];
    }
    // Rest population q=0 (always at cell idx, slot 0) absorbs exact f16 mass quantization residual
    let target_mass_delta = 0.5 * q_mass;
    let f0_new = f_loc[0] + (target_mass_delta - actual_mass_delta);
    f_buf_a[idx] = round_f16_sr(f0_new, base_seed);

    if u.phase == 1u && all_in && rho > 0.05 {
        let rho_new = max(rho + 0.5 * q_mass, 0.05);
        let inv_rn = 1.0 / rho_new;
        let u_new = (vec3<f32>(mx, my, mz) + 0.5 * f_vec + 0.5 * q_mass * u_vel) * inv_rn;
        macro_field[idx] = vec4<f32>(u_new, rho_new);
    }
}
