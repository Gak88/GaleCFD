// GPU Unsteady Sliding Mesh Kernel for Real 3D Rotating Impellers (v1.5)
// Rotates a pre-voxelized 3D rotor-frame SDF inside a cylindrical sliding zone by theta(t) = omega * t,
// trilinearly sampling the instantaneous blade surface on GPU and enforcing moving-blade no-slip
// u_w = omega x (r - r0) via mass-conserving Direct-Forcing IBM (q_mass = 0 => exact continuity
// across freshly uncovered trailing cells and across the cylindrical sliding interface).

struct SlidingUniforms {
    nx: u32,
    ny: u32,
    nz: u32,
    n_cells: u32,
    local_nx: u32,
    local_ny: u32,
    local_nz: u32,
    _pad0: u32,
    // Global center of rotor in lattice cells, w = sliding cylinder radius R_slide_lb
    center_rslide: vec4<f32>,
    // Local SDF origin in rotor-local grid coordinates, w = axial half-length [lattice cells]
    local_center_hlen: vec4<f32>,
    // x = cos(theta), y = sin(theta), z = omega_x_lb [rad/step], w = smooth_width_lb
    rot_params: vec4<f32>,
    // x = forcing_relax (0..1), y = force_clamp_lb, z = reserved, w = reserved
    ibm_params: vec4<f32>,
};

@group(0) @binding(0) var<uniform> u: SlidingUniforms;
@group(0) @binding(1) var<storage, read> macro_field: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> rotor_local_sdf: array<f32>;
@group(0) @binding(3) var<storage, read_write> force_field: array<vec4<f32>>;

fn sample_local_sdf(p: vec3<f32>) -> f32 {
    if p.x < 0.0 || p.y < 0.0 || p.z < 0.0
        || p.x > f32(u.local_nx - 1u)
        || p.y > f32(u.local_ny - 1u)
        || p.z > f32(u.local_nz - 1u)
    {
        return 10.0;
    }
    let x0 = min(u32(floor(p.x)), u.local_nx - 1u);
    let y0 = min(u32(floor(p.y)), u.local_ny - 1u);
    let z0 = min(u32(floor(p.z)), u.local_nz - 1u);
    let x1 = min(x0 + 1u, u.local_nx - 1u);
    let y1 = min(y0 + 1u, u.local_ny - 1u);
    let z1 = min(z0 + 1u, u.local_nz - 1u);
    let tx = p.x - f32(x0);
    let ty = p.y - f32(y0);
    let tz = p.z - f32(z0);

    let sy = u.local_nx;
    let sz = u.local_nx * u.local_ny;
    let c000 = rotor_local_sdf[x0 + sy * y0 + sz * z0];
    let c100 = rotor_local_sdf[x1 + sy * y0 + sz * z0];
    let c010 = rotor_local_sdf[x0 + sy * y1 + sz * z0];
    let c110 = rotor_local_sdf[x1 + sy * y1 + sz * z0];
    let c001 = rotor_local_sdf[x0 + sy * y0 + sz * z1];
    let c101 = rotor_local_sdf[x1 + sy * y0 + sz * z1];
    let c011 = rotor_local_sdf[x0 + sy * y1 + sz * z1];
    let c111 = rotor_local_sdf[x1 + sy * y1 + sz * z1];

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
    let rel = vec3<f32>(f32(x), f32(y), f32(z)) - u.center_rslide.xyz;

    let r_slide = u.center_rslide.w;
    let hlen = u.local_center_hlen.w;
    let r_yz = length(rel.yz);
    if abs(rel.x) > hlen || r_yz > r_slide {
        force_field[idx] = vec4<f32>(0.0);
        return;
    }

    // Rotate global YZ vector backward by -theta into rotor-local frame (axis = +X)
    let c = u.rot_params.x;
    let s = u.rot_params.y;
    let ly = c * rel.y + s * rel.z;
    let lz = -s * rel.y + c * rel.z;
    let p_loc = u.local_center_hlen.xyz + vec3<f32>(rel.x, ly, lz);

    let d_blade = sample_local_sdf(p_loc);
    let width = max(u.rot_params.w, 0.8);
    // Smooth solid volume indicator phi in [0, 1] with smooth outer cylindrical interface fade
    let slide_fade = 1.0 - smoothstep(max(r_slide - 1.0, 0.0), r_slide, r_yz);
    let phi = clamp(0.5 - d_blade / width, 0.0, 1.0) * slide_fade;
    if phi <= 1.0e-5 {
        force_field[idx] = vec4<f32>(0.0);
        return;
    }

    // Rigid-body blade surface velocity u_w = (omega_x, 0, 0) x (0, rel.y, rel.z) = (0, -omega*rel.z, +omega*rel.y)
    let omega = u.rot_params.z;
    let u_blade = vec3<f32>(0.0, -omega * rel.z, omega * rel.y);
    let relax = clamp(u.ibm_params.x, 0.05, 1.0);
    // Keep macro_field binding referenced for bind-group layout compatibility
    let _m_ref = macro_field[idx].w;
    if _m_ref < -1.0e9 {
        return;
    }
    force_field[idx] = vec4<f32>(u_blade, phi * relax);
}
