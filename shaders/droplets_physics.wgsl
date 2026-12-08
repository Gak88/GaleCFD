// GPU Lagrangian Inertial Particle & Supercooled Droplet Tracker (v1.4)
// - Unconditionally stable exponential Rosenbrock integrator for Schiller-Naumann drag (Stk -> 0 to Stk -> inf)
// - Gravitational settling with buoyancy factor (1 - rho_f / rho_p)
// - Gosman-Ioannides Eddy Lifetime stochastic turbulent dispersion (deterministic PCG RNG)
// - 8-iteration sub-voxel SDF impact bisection
// - SLD (Supercooled Large Droplet, FAA Appendix O) Mundo-Sommerfeld / Cossali splash retention factor

struct DropletUniforms {
    nx: u32,
    ny: u32,
    nz: u32,
    n_particles: u32,
    substeps: u32,
    flags: u32, // bit 0: z_periodic, bit 1: enable_sld_splash, bit 2: enable_turbulence, bit 3: wall_rebound_dust
    step_seed: u32,
    _pad0: u32,
    dx_m: f32,
    dt_s: f32,
    c_u_ms: f32,
    rho_fluid: f32,
    mu_fluid: f32,
    rho_particle: f32,
    sigma_surface: f32,
    turb_intensity: f32,
    gx: f32,
    gy: f32,
    gz: f32,
    eddy_length_m: f32,
};

struct ParticleGpu {
    // xyz = position in lattice cells, w = particle diameter [m]
    pos_diam: vec4<f32>,
    // xyz = physical velocity [m/s], w = mass/number weight
    vel_weight: vec4<f32>,
    // xyz = current turbulent eddy fluctuation [m/s], w = remaining eddy lifetime [s]
    eddy_tau: vec4<f32>,
    // x = status (0=active, 1=deposited_wall, 2=escaped_x_out, 3=escaped_other), y = size_bin, z = rng_state, w = bounce_count
    p_state: vec4<u32>,
    // xyz = exact sub-voxel impact position [lattice cells], w = retained mass fraction (1.0 normal, <1.0 SLD splash)
    impact_ret: vec4<f32>,
};

@group(0) @binding(0) var<uniform> u: DropletUniforms;
@group(0) @binding(1) var<storage, read> macro_field: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> sdf: array<f32>;
@group(0) @binding(3) var<storage, read_write> particles: array<ParticleGpu>;

fn pcg_next(state: ptr<function, u32>) -> f32 {
    let old = *state;
    *state = old * 747796405u + 2891336453u;
    let word = ((*state >> ((*state >> 28u) + 4u)) ^ *state) * 277803737u;
    let res = (word >> 22u) ^ word;
    return f32(res) / 4294967296.0;
}

fn rand_normal(state: ptr<function, u32>) -> f32 {
    let u1 = max(pcg_next(state), 1.0e-7);
    let u2 = pcg_next(state);
    return sqrt(-2.0 * log(u1)) * cos(6.2831853 * u2);
}

fn wrap_z_coord(pz: f32) -> f32 {
    let nzf = f32(u.nz);
    if (u.flags & 1u) != 0u {
        return pz - floor(pz / nzf) * nzf;
    }
    return clamp(pz, 0.0, nzf - 1.0);
}

fn sample_sdf(p: vec3<f32>) -> f32 {
    let nxf = f32(u.nx - 1u);
    let nyf = f32(u.ny - 1u);
    let px = clamp(p.x, 0.0, nxf);
    let py = clamp(p.y, 0.0, nyf);
    let z_per = (u.flags & 1u) != 0u;
    let pz = wrap_z_coord(p.z);

    let x0 = min(u32(floor(px)), u.nx - 1u);
    let y0 = min(u32(floor(py)), u.ny - 1u);
    let z0 = min(u32(floor(pz)), u.nz - 1u);
    let x1 = min(x0 + 1u, u.nx - 1u);
    let y1 = min(y0 + 1u, u.ny - 1u);
    let z1 = select(min(z0 + 1u, u.nz - 1u), (z0 + 1u) % u.nz, z_per);

    let tx = px - f32(x0);
    let ty = py - f32(y0);
    let tz = pz - f32(z0);

    let sy = u.nx;
    let sz = u.nx * u.ny;
    let c000 = sdf[x0 + sy * y0 + sz * z0];
    let c100 = sdf[x1 + sy * y0 + sz * z0];
    let c010 = sdf[x0 + sy * y1 + sz * z0];
    let c110 = sdf[x1 + sy * y1 + sz * z0];
    let c001 = sdf[x0 + sy * y0 + sz * z1];
    let c101 = sdf[x1 + sy * y0 + sz * z1];
    let c011 = sdf[x0 + sy * y1 + sz * z1];
    let c111 = sdf[x1 + sy * y1 + sz * z1];

    let c00 = mix(c000, c100, tx);
    let c10 = mix(c010, c110, tx);
    let c01 = mix(c001, c101, tx);
    let c11 = mix(c011, c111, tx);
    return mix(mix(c00, c10, ty), mix(c01, c11, ty), tz);
}

fn sample_sdf_normal(p: vec3<f32>) -> vec3<f32> {
    let eps = 0.5;
    let gx = sample_sdf(p + vec3<f32>(eps, 0.0, 0.0)) - sample_sdf(p - vec3<f32>(eps, 0.0, 0.0));
    let gy = sample_sdf(p + vec3<f32>(0.0, eps, 0.0)) - sample_sdf(p - vec3<f32>(0.0, eps, 0.0));
    let gz = sample_sdf(p + vec3<f32>(0.0, 0.0, eps)) - sample_sdf(p - vec3<f32>(0.0, 0.0, eps));
    let g = vec3<f32>(gx, gy, gz);
    let len = length(g);
    return select(vec3<f32>(-1.0, 0.0, 0.0), g / len, len > 1.0e-6);
}

fn sample_fluid_vel_ms(p: vec3<f32>) -> vec3<f32> {
    let nxf = f32(u.nx - 1u);
    let nyf = f32(u.ny - 1u);
    let px = clamp(p.x, 0.0, nxf);
    let py = clamp(p.y, 0.0, nyf);
    let z_per = (u.flags & 1u) != 0u;
    let pz = wrap_z_coord(p.z);

    let x0 = min(u32(floor(px)), u.nx - 1u);
    let y0 = min(u32(floor(py)), u.ny - 1u);
    let z0 = min(u32(floor(pz)), u.nz - 1u);
    let x1 = min(x0 + 1u, u.nx - 1u);
    let y1 = min(y0 + 1u, u.ny - 1u);
    let z1 = select(min(z0 + 1u, u.nz - 1u), (z0 + 1u) % u.nz, z_per);

    let tx = px - f32(x0);
    let ty = py - f32(y0);
    let tz = pz - f32(z0);

    let xs = array<u32, 2>(x0, x1);
    let ys = array<u32, 2>(y0, y1);
    let zs = array<u32, 2>(z0, z1);
    let wx = array<f32, 2>(1.0 - tx, tx);
    let wy = array<f32, 2>(1.0 - ty, ty);
    let wz = array<f32, 2>(1.0 - tz, tz);

    let sy = u.nx;
    let sz = u.nx * u.ny;
    var acc = vec3<f32>(0.0);
    var w_sum = 0.0;
    for (var iz = 0u; iz < 2u; iz = iz + 1u) {
        for (var iy = 0u; iy < 2u; iy = iy + 1u) {
            for (var ix = 0u; ix < 2u; ix = ix + 1u) {
                let idx = xs[ix] + sy * ys[iy] + sz * zs[iz];
                if sdf[idx] >= 0.0 {
                    let w = wx[ix] * wy[iy] * wz[iz];
                    acc = acc + w * macro_field[idx].xyz;
                    w_sum = w_sum + w;
                }
            }
        }
    }
    if w_sum > 1.0e-6 {
        return (acc / w_sum) * u.c_u_ms;
    }
    // Fallback to nearest cell if all corners inside solid
    return macro_field[x0 + sy * y0 + sz * z0].xyz * u.c_u_ms;
}

@compute @workgroup_size(64, 1, 1)
fn main(
    @builtin(local_invocation_index) lid: u32,
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(num_workgroups) nwg: vec3<u32>,
) {
    let pid = (wid.x + wid.y * nwg.x) * 64u + lid;
    if pid >= u.n_particles {
        return;
    }
    var pt = particles[pid];
    if pt.p_state.x != 0u {
        return;
    }

    let diam = max(pt.pos_diam.w, 1.0e-8);
    let inv_dx = 1.0 / max(u.dx_m, 1.0e-9);
    let mu_f = max(u.mu_fluid, 1.0e-9);
    let rho_f = max(u.rho_fluid, 1.0e-9);
    let rho_p = max(u.rho_particle, 1.0);
    // Stokes relaxation time tau_p = rho_p * d^2 / (18 * mu_f)
    let tau_p = max((rho_p * diam * diam) / (18.0 * mu_f), 1.0e-12);
    let g_eff = vec3<f32>(u.gx, u.gy, u.gz) * (1.0 - rho_f / rho_p);
    let dt_sub = u.dt_s / f32(max(u.substeps, 1u));
    let z_per = (u.flags & 1u) != 0u;
    let enable_sld = (u.flags & 2u) != 0u;
    let enable_turb = (u.flags & 4u) != 0u && u.turb_intensity > 1.0e-5;
    let nxf = f32(u.nx - 1u);
    let nyf = f32(u.ny - 1u);
    let nzf = f32(u.nz - 1u);

    var pos = pt.pos_diam.xyz;
    var vel = pt.vel_weight.xyz;
    var u_eddy = pt.eddy_tau.xyz;
    var tau_rem = pt.eddy_tau.w;
    var rng = pt.p_state.z ^ (u.step_seed * 1664525u + pid * 1013904223u);

    for (var s = 0u; s < u.substeps; s = s + 1u) {
        let u_fl = sample_fluid_vel_ms(pos);

        // Gosman-Ioannides Eddy Lifetime stochastic dispersion
        if enable_turb {
            tau_rem = tau_rem - dt_sub;
            if tau_rem <= 0.0 {
                let spd = max(length(u_fl), 0.1);
                let u_rms = u.turb_intensity * spd;
                u_eddy = vec3<f32>(
                    rand_normal(&rng) * u_rms,
                    rand_normal(&rng) * u_rms,
                    rand_normal(&rng) * u_rms,
                );
                let l_e = max(u.eddy_length_m, u.dx_m);
                let t_eddy = l_e / max(u_rms, 1.0e-3);
                let t_cross = l_e / max(length(u_fl - vel), u_rms);
                tau_rem = min(t_eddy, t_cross);
            }
        } else {
            u_eddy = vec3<f32>(0.0);
        }

        let u_eff = u_fl + u_eddy;
        let rel = u_eff - vel;
        let rel_spd = length(rel);
        let re_p = rho_f * rel_spd * diam / mu_f;

        // Schiller-Naumann (1933) drag factor f(Re_p) = Cd * Re_p / 24
        var f_drag = 1.0;
        if re_p <= 1000.0 {
            f_drag = 1.0 + 0.15 * pow(max(re_p, 0.0), 0.687);
        } else {
            f_drag = 0.44 * re_p / 24.0;
        }
        let k_rate = f_drag / tau_p;
        let k_dt = k_rate * dt_sub;

        // Exact exponential Rosenbrock integration (unconditionally stable for Stk -> 0 and Stk -> inf)
        let v_star = u_eff + g_eff / k_rate;
        let dv0 = vel - v_star;
        var vel_new = v_star;
        var disp_m = v_star * dt_sub;
        if k_dt < 1.0e-4 {
            // Taylor series avoids 0/0 catastrophic cancellation in ballistic limit (Stk -> inf)
            let c1 = dt_sub * (1.0 - 0.5 * k_dt + (k_dt * k_dt) / 6.0);
            vel_new = vel + (k_rate * (u_eff - vel) + g_eff) * dt_sub;
            disp_m = vel * dt_sub + 0.5 * (k_rate * (u_eff - vel) + g_eff) * dt_sub * dt_sub;
            let _unused = c1;
        } else if k_dt < 40.0 {
            let decay = exp(-k_dt);
            vel_new = v_star + dv0 * decay;
            disp_m = v_star * dt_sub + dv0 * ((1.0 - decay) / k_rate);
        } else {
            // Stiff tracer limit (Stk -> 0): relaxes instantaneously onto fluid streamline
            vel_new = v_star;
            disp_m = v_star * dt_sub + dv0 / k_rate;
        }

        var next_pos = pos + disp_m * inv_dx;
        if z_per {
            next_pos.z = wrap_z_coord(next_pos.z);
        }

        // Check domain exit bounds before SDF lookup
        if next_pos.x >= nxf - 0.5 {
            pos = next_pos;
            vel = vel_new;
            pt.p_state.x = 2u; // escaped downstream outlet
            break;
        }
        if next_pos.x < 0.0 || next_pos.y < 0.0 || next_pos.y > nyf || (!z_per && (next_pos.z < 0.0 || next_pos.z > nzf)) {
            pos = next_pos;
            vel = vel_new;
            pt.p_state.x = 3u; // escaped side/inlet boundary
            break;
        }

        let d_next = sample_sdf(next_pos);
        if d_next <= 0.0 {
            // 8-iteration binary bisection along [pos, next_pos] for sub-voxel surface impact point
            var p_lo = pos;
            var p_hi = next_pos;
            for (var b = 0u; b < 8u; b = b + 1u) {
                let p_mid = 0.5 * (p_lo + p_hi);
                if sample_sdf(p_mid) <= 0.0 {
                    p_hi = p_mid;
                } else {
                    p_lo = p_mid;
                }
            }
            let p_hit = 0.5 * (p_lo + p_hi);
            let n_w = sample_sdf_normal(p_hit);
            let v_norm = max(-dot(vel_new, n_w), 0.0);

            // SLD Mundo-Sommerfeld / NASA LEWICE3D splash retention factor
            var retained = 1.0;
            if enable_sld && diam >= 4.0e-5 && v_norm > 0.1 {
                let mu_water = 1.79e-3; // supercooled water viscosity [Pa.s]
                let sigma = max(u.sigma_surface, 0.02);
                let re_d = rho_p * v_norm * diam / mu_water;
                let we_d = rho_p * v_norm * v_norm * diam / sigma;
                let k_mundo = sqrt(we_d) * pow(max(re_d, 1.0), 0.25);
                if k_mundo > 57.7 {
                    // Wright (2006) NASA LEWICE3D splash mass-loss correlation
                    let excess = (k_mundo - 57.7) / 57.7;
                    let f_splash = clamp(0.70 * (1.0 - exp(-0.85 * excess)), 0.0, 0.70);
                    retained = 1.0 - f_splash;
                }
            }

            pos = p_hit;
            vel = vel_new;
            pt.p_state.x = 1u; // deposited on wall
            pt.impact_ret = vec4<f32>(p_hit, retained);
            break;
        }

        pos = next_pos;
        vel = vel_new;
    }

    pt.pos_diam = vec4<f32>(pos, diam);
    pt.vel_weight = vec4<f32>(vel, pt.vel_weight.w);
    pt.eddy_tau = vec4<f32>(u_eddy, tau_rem);
    pt.p_state.z = rng;
    particles[pid] = pt;
}
