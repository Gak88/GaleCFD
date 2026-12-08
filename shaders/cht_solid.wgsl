// GPU 3D Solid Conjugate Heat Transfer (CHT) conduction solver with:
// - Temperature-dependent / heterogeneous solid conductivity (harmonic-mean interface conductance)
// - Exact thin interface contact resistance R_contact [m^2*K/W] between distinct solid body_ids
// - Exact fluid-solid interface temperature & flux continuity (coupled to D3Q7 temp_field)
// - Surface thermal radiation q_rad = eps * sigma * (T_s^4 - T_env^4) (including vacuum mode!)
// - Volumetric solid heat sources q_vol [W/m^3] (e.g. CPU/GPU die TDP)
// Dispatched with automatic sub-stepping for Copper-Air / Copper-Water diffusivity stiffness.

struct ChtUniforms {
    nx: u32,
    ny: u32,
    nz: u32,
    n_cells: u32,
    flags: u32,           // bit0=z_per, bit1=x_per, bit2=y_per, bit3=radiation, bit4=vacuum_mode
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
    dx_phys_m: f32,
    dt_sub_s: f32,        // sub-step time increment [s] (satisfies Fo_sub <= 0.12)
    k_fluid_w_m_k: f32,   // fluid thermal conductivity [W/(m*K)] (0 in vacuum_mode)
    t_env_k: f32,         // radiation ambient temperature [K]
    r_contact_m2_k_w: f32,// inter-body thin contact resistance [m^2*K/W]
    _pad3: f32,
    _pad4: f32,
    _pad5: f32,
};

// solid_props[idx] = (k_s [W/mK], rho_cp_s [J/(m^3*K)], q_vol [W/m^3], emissivity)
// solid_meta[idx]  = (body_id, bc_flags [0=CHT, 1=Dirichlet T, 2=Fixed Flux], bc_val_f32_bits, 0)
@group(0) @binding(0) var<uniform> u: ChtUniforms;
@group(0) @binding(1) var<storage, read> t_in: array<f32>;
@group(0) @binding(2) var<storage, read_write> t_out: array<f32>;
@group(0) @binding(3) var<storage, read> sdf: array<f32>;
@group(0) @binding(4) var<storage, read> solid_props: array<vec4<f32>>;
@group(0) @binding(5) var<storage, read> solid_meta: array<vec4<u32>>;
@group(0) @binding(6) var<storage, read_write> heat_flux_field: array<f32>;

const DX6 = array<i32, 6>(1, -1, 0, 0, 0, 0);
const DY6 = array<i32, 6>(0, 0, 1, -1, 0, 0);
const DZ6 = array<i32, 6>(0, 0, 0, 0, 1, -1);
const SIGMA_SB: f32 = 5.6703744e-8;
const T_MIN_K: f32 = 173.0;
const T_MAX_K: f32 = 1273.0;

fn neighbor_idx(x: i32, y: i32, z: i32, dx: i32, dy: i32, dz: i32) -> i32 {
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
    let t_here = t_in[idx];
    // Fluid cells pass through untouched so t_in/t_out ping-pong stays coherent
    if sdf[idx] >= 0.0 {
        t_out[idx] = t_here;
        return;
    }

    let smeta = solid_meta[idx];
    let btype = smeta.y;
    if btype == 1u {
        // Fixed Dirichlet temperature solid boundary cell
        t_out[idx] = clamp(bitcast<f32>(smeta.z), T_MIN_K, T_MAX_K);
        return;
    }
    if btype == 0u && solid_props[idx].y <= 0.0 {
        // Non-CHT passive/adiabatic solid cell
        t_out[idx] = t_here;
        return;
    }

    let props = solid_props[idx];
    let k_a = max(props.x, 1.0e-4);
    let rho_cp = max(props.y, 1.0);
    let q_vol = props.z;
    let eps = clamp(props.w, 0.0, 1.0);
    let body_a = smeta.x;

    let x = i32(idx % u.nx);
    let yz = idx / u.nx;
    let y = i32(yz % u.ny);
    let z = i32(yz / u.ny);

    let dx = max(u.dx_phys_m, 1.0e-6);
    let inv_dx = 1.0 / dx;
    let rad_enabled = (u.flags & 8u) != 0u;
    let vacuum_mode = (u.flags & 16u) != 0u;
    let gf_cond = select((2.0 * u.k_fluid_w_m_k) * inv_dx, 0.0, vacuum_mode);
    let gs_cond = (2.0 * k_a) * inv_dx;

    var q_net_faces = 0.0; // sum of incoming heat flux across all 6 faces [W/m^2]
    var q_surf_out = 0.0;
    var surf_faces = 0.0;

    for (var d = 0u; d < 6u; d = d + 1u) {
        let nb = neighbor_idx(x, y, z, DX6[d], DY6[d], DZ6[d]);
        if nb < 0 {
            // Outer domain face: adiabatic (zero flux)
            continue;
        }
        let nb_u = u32(nb);
        let t_nb = t_in[nb_u];
        if sdf[nb_u] < 0.0 {
            // Solid-to-solid face
            let meta_b = solid_meta[nb_u];
            let props_b = solid_props[nb_u];
            if meta_b.y == 0u && props_b.y <= 0.0 {
                // Neighbor is an adiabatic non-CHT solid mask
                continue;
            }
            let k_b = select(max(props_b.x, 1.0e-4), k_a, meta_b.y == 1u && props_b.x <= 0.0);
            let r_c = select(0.0, max(u.r_contact_m2_k_w, 0.0), meta_b.x != body_a && body_a != 0u && meta_b.x != 0u);
            let r_face = (0.5 * dx / k_a) + r_c + (0.5 * dx / k_b);
            let g_face = 1.0 / max(r_face, 1.0e-12);
            q_net_faces += g_face * (t_nb - t_here);
        } else {
            // Solid-to-fluid (or vacuum) exposed surface face!
            var h_rad = 0.0;
            if rad_enabled && eps > 0.0 {
                h_rad = eps * SIGMA_SB * (t_here * t_here + u.t_env_k * u.t_env_k) * (t_here + u.t_env_k);
            }
            if vacuum_mode {
                // Exact Stefan-Boltzmann radiative loss to T_env
                let q_rad = select(0.0, eps * SIGMA_SB * (pow(t_here, 4.0) - pow(u.t_env_k, 4.0)), rad_enabled && eps > 0.0);
                q_net_faces -= q_rad;
                q_surf_out += q_rad;
                surf_faces += 1.0;
            } else {
                // Exact interface continuity: T_w = (G_f T_f + G_s T_s + h_rad T_env) / (G_f + G_s + h_rad)
                let t_w = (gf_cond * t_nb + gs_cond * t_here + h_rad * u.t_env_k)
                    / max(gf_cond + gs_cond + h_rad, 1.0e-6);
                let q_out = gs_cond * (t_here - t_w);
                q_net_faces -= q_out;
                q_surf_out += q_out;
                surf_faces += 1.0;
            }
        }
    }

    // Explicit finite-volume energy balance: rho*cp * dT/dt = (sum q_in_faces)/dx + q_vol
    let dt_update = (u.dt_sub_s / rho_cp) * (q_net_faces * inv_dx + q_vol);
    t_out[idx] = clamp(t_here + dt_update, T_MIN_K, T_MAX_K);
    if surf_faces > 0.5 {
        heat_flux_field[idx] = q_surf_out / surf_faces;
    }
}
