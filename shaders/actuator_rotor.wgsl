// GPU BEMT Actuator Disk & Rotating 2-6 Blade Actuator Line (ALM) Kernel (v1.5)
// Computes local inflow velocity, angle of attack, Prandtl tip/root loss, and airfoil Cl/Cd,
// injecting exact axial thrust and tangential swirl reaction forces into FieldKey::Force.

struct RotorUniforms {
    nx: u32,
    ny: u32,
    nz: u32,
    n_cells: u32,
    mode: u32,       // 0 = Actuator Disk (BEMT), 1 = Actuator Line (ALM)
    num_blades: u32, // 2..6
    _pad0: u32,
    _pad1: u32,
    // Rotor center in lattice cells, w = outer radius R_lb
    center_r: vec4<f32>,
    // Unit thrust axis (pointing downstream, e.g. +X = (1,0,0)), w = hub radius r_hub_lb
    axis_rhub: vec4<f32>,
    // Basis vector e1 perpendicular to axis, w = omega_lb [rad/step]
    e1_omega: vec4<f32>,
    // Basis vector e2 = axis x e1, w = current blade azimuth theta_rad
    e2_theta: vec4<f32>,
    // x = root_chord_lb, y = tip_chord_lb, z = root_pitch_rad, w = tip_pitch_rad
    blade_geom: vec4<f32>,
    // x = disk_half_thick_lb / gaussian_eps_lb, y = cl_alpha (e.g. 5.7), z = cd0 (e.g. 0.015), w = force_clamp_lb
    aero_cfg: vec4<f32>,
};

@group(0) @binding(0) var<uniform> u: RotorUniforms;
@group(0) @binding(1) var<storage, read> macro_field: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> sdf: array<f32>;
@group(0) @binding(3) var<storage, read_write> force_field: array<vec4<f32>>;

const PI: f32 = 3.14159265359;
const TWO_PI: f32 = 6.28318530718;

fn prandtl_loss(n_blades: f32, r_frac: f32, r_hub_frac: f32, sin_phi: f32) -> f32 {
    let sp = max(abs(sin_phi), 0.05);
    let r_safe = clamp(r_frac, r_hub_frac + 0.01, 0.995);
    let f_tip = 0.5 * n_blades * (1.0 - r_safe) / (r_safe * sp);
    let g_tip = (2.0 / PI) * acos(clamp(exp(-min(f_tip, 20.0)), 0.0, 1.0));
    let f_root = 0.5 * n_blades * (r_safe - r_hub_frac) / (max(r_hub_frac, 0.05) * sp);
    let g_root = (2.0 / PI) * acos(clamp(exp(-min(f_root, 20.0)), 0.0, 1.0));
    return clamp(g_tip * g_root, 0.05, 1.0);
}

fn airfoil_cl_cd(alpha: f32, cl_alpha: f32, cd0: f32) -> vec2<f32> {
    // Smooth pre-stall linear polar blended into post-stall Viterna flat-plate model
    let a_stall = 0.244; // ~14 deg
    let abs_a = abs(alpha);
    let sgn = select(-1.0, 1.0, alpha >= 0.0);
    let cl_lin = cl_alpha * alpha;
    let cd_lin = cd0 + 0.025 * cl_lin * cl_lin;
    let cl_post = 1.15 * sin(2.0 * alpha);
    let cd_post = cd0 + 1.8 * sin(abs_a) * sin(abs_a);
    let w_post = smoothstep(a_stall - 0.04, a_stall + 0.08, abs_a);
    let cl = mix(cl_lin, cl_post, w_post);
    let cd = mix(cd_lin, cd_post, w_post);
    let _unused = sgn;
    return vec2<f32>(cl, cd);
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
    if sdf[idx] < 0.0 {
        force_field[idx] = vec4<f32>(0.0);
        return;
    }

    let x = idx % u.nx;
    let tmp = idx / u.nx;
    let y = tmp % u.ny;
    let z = tmp / u.ny;
    let pos = vec3<f32>(f32(x), f32(y), f32(z));
    let rel = pos - u.center_r.xyz;

    let axis = u.axis_rhub.xyz;
    let r_out = max(u.center_r.w, 1.0);
    let r_hub = u.axis_rhub.w;
    let eps = max(u.aero_cfg.x, 1.0);

    let x_ax = dot(rel, axis);
    if abs(x_ax) > 3.2 * eps {
        force_field[idx] = vec4<f32>(0.0);
        return;
    }

    let r_vec = rel - x_ax * axis;
    let r = length(r_vec);
    if r < r_hub || r > r_out + 2.5 * eps {
        force_field[idx] = vec4<f32>(0.0);
        return;
    }

    let r_hat = r_vec / max(r, 1.0e-5);
    // Right-hand tangential direction of blade rotation: t_hat = axis x r_hat
    let t_hat = cross(axis, r_hat);
    let m = macro_field[idx];
    let vel = m.xyz;
    let rho = clamp(m.w, 0.7, 1.3);

    let r_clamped = clamp(r, r_hub, r_out);
    let r_frac = r_clamped / r_out;
    let hub_frac = r_hub / r_out;
    let span_t = clamp((r_clamped - r_hub) / max(r_out - r_hub, 1.0e-4), 0.0, 1.0);
    let chord_lb = mix(u.blade_geom.x, u.blade_geom.y, span_t);
    let pitch_rad = mix(u.blade_geom.z, u.blade_geom.w, span_t);

    let u_ax = dot(vel, axis);
    let u_tan = dot(vel, t_hat);
    let omega = u.e1_omega.w;
    // Relative velocity seen by blade element moving at +omega*r along +t_hat
    let v_tan_rel = omega * r_clamped - u_tan;
    let v_rel2 = u_ax * u_ax + v_tan_rel * v_tan_rel;
    if v_rel2 < 1.0e-10 {
        force_field[idx] = vec4<f32>(0.0);
        return;
    }

    let phi = atan2(u_ax, max(abs(v_tan_rel), 1.0e-5)) * select(-1.0, 1.0, v_tan_rel >= 0.0);
    let alpha = pitch_rad - phi;
    let cl_cd = airfoil_cl_cd(alpha, u.aero_cfg.y, u.aero_cfg.z);
    let nb_f = f32(max(u.num_blades, 1u));
    let f_prandtl = prandtl_loss(nb_f, r_frac, hub_frac, sin(phi));

    // Aerodynamic lift & drag per unit span on a single blade element
    let q_loc = 0.5 * rho * v_rel2 * chord_lb * f_prandtl;
    let d_lift = q_loc * cl_cd.x;
    let d_drag = q_loc * cl_cd.y;
    let c_phi = cos(phi);
    let s_phi = sin(phi);
    // Reaction force ON FLUID: pushes fluid along +axis (thrust) and +t_hat (swirl in direction of rotation)
    let f_ax_blade = d_lift * c_phi - d_drag * s_phi;
    let f_tan_blade = d_lift * s_phi + d_drag * c_phi;

    var weight = 0.0;
    if u.mode == 0u {
        // Actuator Disk: normalized 1D axial Gaussian distributed uniformly around circumference 2*pi*r
        if r <= r_out {
            let g_ax = exp(-(x_ax * x_ax) / (eps * eps)) / (sqrt(PI) * eps);
            weight = nb_f * g_ax / max(TWO_PI * r_clamped, 1.0);
        }
    } else {
        // Actuator Line (ALM): sum 2D Gaussian regularization kernels around each discrete rotating blade line
        let az_cell = atan2(dot(r_vec, u.e2_theta.xyz), dot(r_vec, u.e1_omega.xyz));
        let theta0 = u.e2_theta.w;
        let inv_pi_eps2 = 1.0 / (PI * eps * eps);
        let tip_roll = 1.0 - smoothstep(r_out - 0.5 * eps, r_out + 1.5 * eps, r);
        for (var b = 0u; b < u.num_blades; b = b + 1u) {
            let az_b = theta0 + TWO_PI * f32(b) / nb_f;
            var d_az = az_cell - az_b;
            d_az = atan2(sin(d_az), cos(d_az));
            let d_tan = r * d_az;
            let d2 = x_ax * x_ax + d_tan * d_tan;
            if d2 < 9.0 * eps * eps {
                weight = weight + exp(-d2 / (eps * eps)) * inv_pi_eps2 * tip_roll;
            }
        }
    }

    var f_vec = (f_ax_blade * weight) * axis + (f_tan_blade * weight) * t_hat;
    let f_mag = length(f_vec);
    let f_lim = max(u.aero_cfg.w, 1.0e-4);
    if f_mag > f_lim {
        f_vec = f_vec * (f_lim / f_mag);
    }
    force_field[idx] = vec4<f32>(f_vec, 0.0);
}
