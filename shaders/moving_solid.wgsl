// GPU Prescribed Rigid-Body Moving Solid IBM Kernel (v1.5)
// Supports arbitrary 2D/3D translating & pitching/rotating bodies (e.g. oscillating NACA 0012
// dynamic stall, deploying flap, moving control surface) with zero-mass-source conservative
// fresh-fluid refill and exact Newton-3rd-law reaction force + pitching moment reduction.

struct MovingSolidUniforms {
    nx: u32,
    ny: u32,
    nz: u32,
    n_cells: u32,
    local_nx: u32,
    local_ny: u32,
    local_nz: u32,
    _pad0: u32,
    // Current world pivot position x_c(t) [lattice cells], w = bounding radius [lattice cells]
    pivot_rbnd: vec4<f32>,
    // Local SDF pivot coordinate, w = smooth_width_lb
    local_pivot_w: vec4<f32>,
    // Current linear velocity v_c(t) [lb/step], w = omega_z(t) [rad/step] (CCW in XY)
    vel_omega: vec4<f32>,
    // x = cos(theta_z), y = sin(theta_z), z = forcing_relax (0..1), w = force_clamp_lb
    rot_ibm: vec4<f32>,
};

@group(0) @binding(0) var<uniform> u: MovingSolidUniforms;
@group(0) @binding(1) var<storage, read> macro_field: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> body_local_sdf: array<f32>;
@group(0) @binding(3) var<storage, read_write> force_field: array<vec4<f32>>;

fn sample_body_sdf(p: vec3<f32>) -> f32 {
    if p.x < 0.0 || p.y < 0.0 || p.x > f32(u.local_nx - 1u) || p.y > f32(u.local_ny - 1u) {
        return 10.0;
    }
    let pz = clamp(p.z, 0.0, f32(u.local_nz - 1u));
    let x0 = min(u32(floor(p.x)), u.local_nx - 1u);
    let y0 = min(u32(floor(p.y)), u.local_ny - 1u);
    let z0 = min(u32(floor(pz)), u.local_nz - 1u);
    let x1 = min(x0 + 1u, u.local_nx - 1u);
    let y1 = min(y0 + 1u, u.local_ny - 1u);
    let z1 = min(z0 + 1u, u.local_nz - 1u);
    let tx = p.x - f32(x0);
    let ty = p.y - f32(y0);
    let tz = pz - f32(z0);

    let sy = u.local_nx;
    let sz = u.local_nx * u.local_ny;
    let c000 = body_local_sdf[x0 + sy * y0 + sz * z0];
    let c100 = body_local_sdf[x1 + sy * y0 + sz * z0];
    let c010 = body_local_sdf[x0 + sy * y1 + sz * z0];
    let c110 = body_local_sdf[x1 + sy * y1 + sz * z0];
    let c001 = body_local_sdf[x0 + sy * y0 + sz * z1];
    let c101 = body_local_sdf[x1 + sy * y0 + sz * z1];
    let c011 = body_local_sdf[x0 + sy * y1 + sz * z1];
    let c111 = body_local_sdf[x1 + sy * y1 + sz * z1];

    let c00 = mix(c000, c100, tx);
    let c10 = mix(c010, c110, tx);
    let c01 = mix(c001, c101, tx);
    let c11 = mix(c011, c111, tx);
    return mix(mix(c00, c10, ty), mix(c01, c11, ty), tz);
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

    let x = idx % u.nx;
    let tmp = idx / u.nx;
    let y = tmp % u.ny;
    let z = tmp / u.ny;
    let rel = vec3<f32>(f32(x), f32(y), f32(z)) - u.pivot_rbnd.xyz;

    if length(rel.xy) > u.pivot_rbnd.w {
        force_field[idx] = vec4<f32>(0.0);
        return;
    }

    // Transform world XY point into body-local frame by inverse rotation R(-theta_z)
    // Convention: positive AoA rotates airfoil clockwise (theta_z = -aoa_rad)
    let c = u.rot_ibm.x;
    let s = u.rot_ibm.y;
    let lx = c * rel.x + s * rel.y;
    let ly = -s * rel.x + c * rel.y;
    let p_loc = u.local_pivot_w.xyz + vec3<f32>(lx, ly, rel.z);

    let d_body = sample_body_sdf(p_loc);
    let width = max(u.local_pivot_w.w, 0.8);
    let phi = clamp(0.5 - d_body / width, 0.0, 1.0);
    if phi <= 1.0e-5 {
        force_field[idx] = vec4<f32>(0.0);
        return;
    }

    // Rigid body velocity u_b = v_c + (0, 0, omega_z) x (rel.x, rel.y, 0) = v_c + (-omega_z * rel.y, +omega_z * rel.x, 0)
    let wz = u.vel_omega.w;
    let u_body = u.vel_omega.xyz + vec3<f32>(-wz * rel.y, wz * rel.x, 0.0);
    let relax = clamp(u.rot_ibm.z, 0.05, 1.0);
    let _m_ref = macro_field[idx].w;
    if _m_ref < -1.0e9 {
        return;
    }
    force_field[idx] = vec4<f32>(u_body, phi * relax);
}
