// GPU Multiple Reference Frames (MRF) & Rotating Wall (Magnus / Spinning Wheel) Kernel (v1.5)
// - mode = 0 (MRF): applies exact Coriolis + centrifugal force -rho*(2*omega x u + omega x (omega x r))
//   inside a cylindrical rotor subdomain.
// - mode = 1 (Rotating Wall IBM): enforces exact moving-wall tangential velocity u_w = omega x (r - r0)
//   on a rotating solid shell (e.g. Magnus cylinder, car wheel, spinner) via Direct-Forcing IBM,
//   injecting exact reaction force into FieldKey::Force (zero mass source, exact Newton 3rd law).

struct MrfUniforms {
    nx: u32,
    ny: u32,
    nz: u32,
    n_cells: u32,
    mode: u32, // 0 = MRF volume, 1 = Rotating Wall cylinder/body shell
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
    // xyz = rotation axis origin r0 [lattice cells], w = outer zone / cylinder radius R_lb
    center_r: vec4<f32>,
    // xyz = angular velocity vector omega_lb [rad/step], w = axial half-length [lattice cells] (<=0 => infinite)
    omega_hlen: vec4<f32>,
    // x = shell_width_lb, y = forcing_relax (0..1), z = force_clamp_lb, w = reserved
    params: vec4<f32>,
};

@group(0) @binding(0) var<uniform> u: MrfUniforms;
@group(0) @binding(1) var<storage, read> macro_field: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> sdf: array<f32>;
@group(0) @binding(3) var<storage, read_write> force_field: array<vec4<f32>>;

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
    let pos = vec3<f32>(f32(x), f32(y), f32(z));
    let r_vec = pos - u.center_r.xyz;
    let omega = u.omega_hlen.xyz;
    let omega_mag = length(omega);
    let r_out = max(u.center_r.w, 1.0);
    let hlen = u.omega_hlen.w;

    // Default axis is +Z when omega == 0 (allows stationary RotatingWall cylinder with alpha_spin = 0)
    var axis = vec3<f32>(0.0, 0.0, 1.0);
    if omega_mag >= 1.0e-9 {
        axis = omega / omega_mag;
    }
    let x_ax = dot(r_vec, axis);
    let r_perp = r_vec - x_ax * axis;
    let r = length(r_perp);

    if hlen > 0.0 && abs(x_ax) > hlen {
        force_field[idx] = vec4<f32>(0.0);
        return;
    }

    if u.mode == 0u {
        if omega_mag < 1.0e-9 || sdf[idx] < 0.0 || r > r_out {
            force_field[idx] = vec4<f32>(0.0);
            return;
        }
        let m = macro_field[idx];
        let vel = m.xyz;
        let rho = clamp(m.w, 0.7, 1.3);
        let f_lim = max(u.params.z, 1.0e-4);
        // Smooth radial transition over outer 1.5 cells to avoid interface discontinuity
        let mask = 1.0 - smoothstep(max(r_out - 1.5, 0.0), r_out, r);
        let f_cor = -2.0 * rho * cross(omega, vel);
        let f_cent = -rho * cross(omega, cross(omega, r_perp));
        var f_tot = (f_cor + f_cent) * mask;
        let fm = length(f_tot);
        if fm > f_lim {
            f_tot = f_tot * (f_lim / fm);
        }
        force_field[idx] = vec4<f32>(f_tot, 0.0);
    } else {
        // Rotating Wall Direct-Forcing IBM (e.g. spinning cylinder Magnus effect):
        // Writes target wall velocity and relaxation weight `(u_wall.xyz, alpha * relax)`
        // consumed by ForceInjectMode::DirectForcingIbm directly on incoming post-streaming populations.
        let delta = max(u.params.x, 1.0);
        let alpha = clamp(0.5 + (r_out - r) / delta, 0.0, 1.0);
        if alpha <= 1.0e-5 {
            force_field[idx] = vec4<f32>(0.0);
            return;
        }
        // Cap effective lever arm at nominal cylinder surface r_out so the 1-cell IBM
        // transition layer never over-drives outer fluid above the true wall speed omega*R.
        let r_scale = min(1.0, r_out / max(r, 1.0e-6));
        let u_wall = cross(omega, r_perp * r_scale);
        let relax = clamp(u.params.y, 0.05, 1.0);
        force_field[idx] = vec4<f32>(u_wall, alpha * relax);
    }
}
