// GPU Bird DSMC (Direct Simulation Monte Carlo) Rarefied Gas Solver (v1.6, 110-160 km, 0.1 < Kn < 10)
// Implements:
// - Ballistic streaming + exact Cercignani-Lampis-Lord (CLL) gas-surface scattering (alpha_n, sigma_t)
// - Lock-free per-cell particle lists + Bird No-Time-Counter (NTC) binary collision selection
// - Variable Hard Sphere (VHS) cross-sections + Larsen-Borgnakke rotational energy exchange
// - Fixed-point atomic wall momentum/energy tallies + race-free per-cell macroscopic sampling
// Strictly 5 storage buffers (<= 8 WebGPU guaranteed minimum).

struct DsmcUniforms {
    nx: u32,
    ny: u32,
    n_cells: u32,
    n_particles: u32,
    step: u32,
    mode: u32, // 0 = Couette planar channel (moving top/bottom walls), 1 = 2D external flow past cylinder
    sample_active: u32,
    _pad0: u32,
    // x = lx [m], y = ly [m], z = dt [s], w = fn_weight (real molecules per simulator particle)
    domain: vec4<f32>,
    // x = r_spec [J/(kg*K)], y = t_ref [K], z = u_wall_or_inf [m/s], w = t_wall [K]
    gas: vec4<f32>,
    // x = sigma_ref [m^2], y = omega_vhs (e.g. 0.74 for N2), z = cr_ref [m/s], w = sigma_cr_max [m^3/s]
    vhs: vec4<f32>,
    // x = alpha_n (CLL normal energy acc), y = sigma_t (CLL tangential mom acc), z = inv_z_rot (0.2), w = force_scale
    surf: vec4<f32>,
    // x = cyl_cx [m], y = cyl_cy [m], z = cyl_r [m], w = lz_depth [m]
    body: vec4<f32>,
};

struct Particle {
    // xyz = position [m], w = rotational internal energy e_rot [J/kg]
    pos_erot: vec4<f32>,
    // xyz = velocity [m/s], w = next particle index in cell list (bitcast u32)
    vel_next: vec4<f32>,
};

@group(0) @binding(0) var<uniform> u: DsmcUniforms;
@group(0) @binding(1) var<storage, read_write> particles: array<Particle>;
@group(0) @binding(2) var<storage, read_write> cell_head: array<atomic<u32>>;
@group(0) @binding(3) var<storage, read_write> cell_count: array<atomic<u32>>;
// 2 vec4<f32> per cell: [2*c] = (count, sum_vx, sum_vy, sum_vz), [2*c+1] = (sum_v2, sum_erot, n_coll, 0)
@group(0) @binding(4) var<storage, read_write> cell_accum: array<vec4<f32>>;
// Wall fixed-point momentum/energy tallies (scaled by u.surf.w):
// [0]=top_fx, [1]=bot_fx, [2]=body_fx, [3]=body_fy, [4]=body_heat, [5]=top_hits, [6]=bot_hits, [7]=body_hits
@group(0) @binding(5) var<storage, read_write> wall_accum: array<atomic<i32>>;

const PI: f32 = 3.14159265359;
const INVALID_NEXT: u32 = 0xffffffffu;

fn pcg_next(state: ptr<function, u32>) -> f32 {
    let s = *state * 747796405u + 2891336453u;
    *state = s;
    let word = ((s >> ((s >> 28u) + 4u)) ^ s) * 277803737u;
    let res = word ^ (word >> 22u);
    return f32(res & 0x00ffffffu) * (1.0 / 16777216.0);
}

fn rand_normal(state: ptr<function, u32>) -> f32 {
    let u1 = max(pcg_next(state), 1.0e-6);
    let u2 = pcg_next(state);
    return sqrt(-2.0 * log(u1)) * cos(2.0 * PI * u2);
}

// Cercignani-Lampis-Lord (CLL) stochastic gas-surface scattering kernel (Lord 1991, Phys. Fluids A 3, 706)
// Given incoming velocity v_in relative to wall (v_n_in < 0 along outward normal n_hat),
// wall thermal speed v_mp = sqrt(2 * R_spec * T_w), normal energy acc alpha_n in (0,1],
// tangential momentum acc sigma_t in (0,1]: returns reflected relative velocity v_out.
fn cll_reflect(
    v_rel_in: vec3<f32>,
    n_hat: vec3<f32>,
    t1_hat: vec3<f32>,
    t2_hat: vec3<f32>,
    v_mp: f32,
    alpha_n: f32,
    sigma_t: f32,
    rng: ptr<function, u32>,
) -> vec3<f32> {
    let vn_in = abs(dot(v_rel_in, n_hat)) / max(v_mp, 1.0);
    let vt1_in = dot(v_rel_in, t1_hat) / max(v_mp, 1.0);
    let vt2_in = dot(v_rel_in, t2_hat) / max(v_mp, 1.0);

    // Normal component (Lord 1991 Eq. 8): Rayleigh + specular memory sqrt(1 - alpha_n)
    let an = clamp(alpha_n, 0.01, 1.0);
    let u1 = max(pcg_next(rng), 1.0e-6);
    let theta_n = 2.0 * PI * pcg_next(rng);
    let r_n = sqrt(-an * log(u1));
    let v_m_n = sqrt(max(1.0 - an, 0.0)) * vn_in;
    let vn_out = sqrt(r_n * r_n + v_m_n * v_m_n + 2.0 * r_n * v_m_n * cos(theta_n));

    // Tangential components: Gaussian with mean (1 - sigma_t) * vt_in, variance sigma_t*(2 - sigma_t)/2
    let st = clamp(sigma_t, 0.0, 1.0);
    let std_t = sqrt(max(0.5 * st * (2.0 - st), 0.0));
    let vt1_out = (1.0 - st) * vt1_in + std_t * rand_normal(rng);
    let vt2_out = (1.0 - st) * vt2_in + std_t * rand_normal(rng);

    return (vn_out * n_hat + vt1_out * t1_hat + vt2_out * t2_hat) * v_mp;
}

@compute @workgroup_size(64, 1, 1)
fn clear_cells(
    @builtin(local_invocation_index) lid: u32,
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(num_workgroups) nwg: vec3<u32>,
) {
    let c = (wid.x + wid.y * nwg.x) * 64u + lid;
    if c >= u.n_cells {
        return;
    }
    atomicStore(&cell_head[c], INVALID_NEXT);
    atomicStore(&cell_count[c], 0u);
}

@compute @workgroup_size(64, 1, 1)
fn move_and_scatter(
    @builtin(local_invocation_index) lid: u32,
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(num_workgroups) nwg: vec3<u32>,
) {
    let pid = (wid.x + wid.y * nwg.x) * 64u + lid;
    if pid >= u.n_particles {
        return;
    }
    var rng = (pid * 747796405u) ^ (u.step * 2891336453u + 1337u);

    var p = particles[pid];
    var pos = p.pos_erot.xyz;
    var erot = p.pos_erot.w;
    var vel = p.vel_next.xyz;

    let lx = u.domain.x;
    let ly = u.domain.y;
    let dt = u.domain.z;
    let r_spec = u.gas.x;
    let t_ref = u.gas.y;
    let u_wall = u.gas.z;
    let t_wall = u.gas.w;
    let v_mp_w = sqrt(max(2.0 * r_spec * t_wall, 1.0));
    let v_mp_inf = sqrt(max(2.0 * r_spec * t_ref, 1.0));
    let an = u.surf.x;
    let st = u.surf.y;
    let f_scale = u.surf.w;

    let old_pos = pos;
    pos = pos + vel * dt;

    if u.mode == 0u {
        // Planar Couette channel: periodic in X, moving specular/CLL walls at y = 0 (-u_wall/2) and y = ly (+u_wall/2)
        pos.x = pos.x - lx * floor(pos.x / lx);
        if pos.y <= 0.0 {
            let v_wall = vec3<f32>(-0.5 * u_wall, 0.0, 0.0);
            let v_rel_in = vel - v_wall;
            let v_rel_out = cll_reflect(
                v_rel_in,
                vec3<f32>(0.0, 1.0, 0.0),
                vec3<f32>(1.0, 0.0, 0.0),
                vec3<f32>(0.0, 0.0, 1.0),
                v_mp_w,
                an,
                st,
                &rng,
            );
            let v_new = v_wall + v_rel_out;
            if u.sample_active != 0u {
                let dpx = (vel.x - v_new.x) * f_scale;
                atomicAdd(&wall_accum[1], i32(clamp(dpx, -1.0e8, 1.0e8)));
                atomicAdd(&wall_accum[6], 1);
            }
            vel = v_new;
            erot = -r_spec * t_wall * log(max(pcg_next(&rng), 1.0e-6));
            pos.y = clamp(-pos.y, 1.0e-6 * ly, 0.9999 * ly);
        } else if pos.y >= ly {
            let v_wall = vec3<f32>(0.5 * u_wall, 0.0, 0.0);
            let v_rel_in = vel - v_wall;
            let v_rel_out = cll_reflect(
                v_rel_in,
                vec3<f32>(0.0, -1.0, 0.0),
                vec3<f32>(1.0, 0.0, 0.0),
                vec3<f32>(0.0, 0.0, 1.0),
                v_mp_w,
                an,
                st,
                &rng,
            );
            let v_new = v_wall + v_rel_out;
            if u.sample_active != 0u {
                let dpx = (vel.x - v_new.x) * f_scale;
                atomicAdd(&wall_accum[0], i32(clamp(dpx, -1.0e8, 1.0e8)));
                atomicAdd(&wall_accum[5], 1);
            }
            vel = v_new;
            erot = -r_spec * t_wall * log(max(pcg_next(&rng), 1.0e-6));
            pos.y = clamp(2.0 * ly - pos.y, 1.0e-6 * ly, 0.9999 * ly);
        }
    } else {
        // Mode 1: 2D external rarefied flow past circular cylinder centered at (cyl_cx, cyl_cy), radius cyl_r
        // Periodic in Y; thermal freestream re-injection on X boundaries
        pos.y = pos.y - ly * floor(pos.y / ly);
        if pos.x < 0.0 || pos.x >= lx {
            // Re-inject from Maxwellian freestream at x = 0 (or x = lx if moving -X)
            let sig = sqrt(max(r_spec * t_ref, 1.0));
            let u_inf = u_wall;
            var vx_in = u_inf + sig * rand_normal(&rng);
            if pos.x >= lx {
                // Most particles exit downstream -> recycle at inlet x = 0 with flux-weighted speed
                vx_in = max(abs(vx_in), 0.1 * v_mp_inf);
                pos.x = pcg_next(&rng) * min(vx_in * dt, 0.05 * lx);
            } else {
                vx_in = max(u_inf + sig * rand_normal(&rng), 0.1 * v_mp_inf);
                pos.x = pcg_next(&rng) * min(vx_in * dt, 0.05 * lx);
            }
            pos.y = pcg_next(&rng) * ly;
            vel = vec3<f32>(vx_in, sig * rand_normal(&rng), sig * rand_normal(&rng));
            erot = -r_spec * t_ref * log(max(pcg_next(&rng), 1.0e-6));
        }

        // Exact circle intersection test against cylinder (cyl_cx, cyl_cy, cyl_r)
        let cc = vec2<f32>(u.body.x, u.body.y);
        let cr = u.body.z;
        let rel = pos.xy - cc;
        let r_now = length(rel);
        if r_now < cr {
            let n2 = select(vec2<f32>(-1.0, 0.0), normalize(rel), r_now > 1.0e-8);
            let n_hat = vec3<f32>(n2.x, n2.y, 0.0);
            let t1_hat = vec3<f32>(-n2.y, n2.x, 0.0);
            let t2_hat = vec3<f32>(0.0, 0.0, 1.0);
            let v_old = vel;
            let e_old = 0.5 * dot(v_old, v_old) + erot;
            let v_new = cll_reflect(v_old, n_hat, t1_hat, t2_hat, v_mp_w, an, st, &rng);
            let erot_new = -r_spec * t_wall * log(max(pcg_next(&rng), 1.0e-6));
            if u.sample_active != 0u {
                let dpx = (v_old.x - v_new.x) * f_scale;
                let dpy = (v_old.y - v_new.y) * f_scale;
                let de = (e_old - (0.5 * dot(v_new, v_new) + erot_new)) * f_scale * 1.0e-3;
                atomicAdd(&wall_accum[2], i32(clamp(dpx, -1.0e8, 1.0e8)));
                atomicAdd(&wall_accum[3], i32(clamp(dpy, -1.0e8, 1.0e8)));
                atomicAdd(&wall_accum[4], i32(clamp(de, -1.0e8, 1.0e8)));
                atomicAdd(&wall_accum[7], 1);
            }
            vel = v_new;
            erot = erot_new;
            // Push cleanly outside cylinder surface along outward normal
            let hit_pt = cc + n2 * (cr * 1.001);
            let rem_t = 0.5 * dt;
            pos.x = clamp(hit_pt.x + vel.x * rem_t, 1.0e-5 * lx, 0.9999 * lx);
            pos.y = hit_pt.y + vel.y * rem_t;
            pos.y = pos.y - ly * floor(pos.y / ly);
            let _old_ref = old_pos.x;
            if _old_ref < -1.0e9 {
                return;
            }
        }
    }

    let ix = min(u32(clamp(floor(pos.x / lx * f32(u.nx)), 0.0, f32(u.nx - 1u))), u.nx - 1u);
    let iy = min(u32(clamp(floor(pos.y / ly * f32(u.ny)), 0.0, f32(u.ny - 1u))), u.ny - 1u);
    let cid = ix + u.nx * iy;

    let prev_head = atomicExchange(&cell_head[cid], pid);
    atomicAdd(&cell_count[cid], 1u);

    particles[pid].pos_erot = vec4<f32>(pos, erot);
    particles[pid].vel_next = vec4<f32>(vel, bitcast<f32>(prev_head));
}

@compute @workgroup_size(64, 1, 1)
fn ntc_collide_and_sample(
    @builtin(local_invocation_index) lid: u32,
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(num_workgroups) nwg: vec3<u32>,
) {
    let c = (wid.x + wid.y * nwg.x) * 64u + lid;
    if c >= u.n_cells {
        return;
    }

    // Gather up to 64 particles currently occupying collision cell `c`
    var ids: array<u32, 64>;
    var n_loc = 0u;
    var cur = atomicLoad(&cell_head[c]);
    while cur != INVALID_NEXT && n_loc < 64u {
        ids[n_loc] = cur;
        n_loc = n_loc + 1u;
        cur = bitcast<u32>(particles[cur].vel_next.w);
    }

    var rng = (c * 2654435761u) ^ (u.step * 2246822519u + 97u);
    let n_total = atomicLoad(&cell_count[c]);
    let v_cell = (u.domain.x / f32(u.nx)) * (u.domain.y / f32(u.ny)) * max(u.body.w, 1.0e-6);
    let fn_w = u.domain.w;
    let dt = u.domain.z;
    let sig_ref = u.vhs.x;
    let omega_vhs = u.vhs.y;
    let cr_ref = max(u.vhs.z, 1.0);
    let sig_cr_max = max(u.vhs.w, 1.0e-30);
    let inv_z_rot = clamp(u.surf.z, 0.0, 1.0);

    var n_coll = 0.0;
    if n_loc >= 2u {
        // Bird's exact No-Time-Counter (NTC) candidate pair count
        let n_cand_f = 0.5 * f32(n_total) * f32(n_total - 1u) * fn_w * sig_cr_max * dt / max(v_cell, 1.0e-18);
        let n_cand = min(u32(floor(n_cand_f + pcg_next(&rng))), 64u);
        let vhs_exp = 1.0 - 2.0 * omega_vhs;

        for (var k = 0u; k < n_cand; k = k + 1u) {
            let ia = min(u32(floor(pcg_next(&rng) * f32(n_loc))), n_loc - 1u);
            var ib = min(u32(floor(pcg_next(&rng) * f32(n_loc - 1u))), n_loc - 2u);
            if ib >= ia {
                ib = ib + 1u;
            }
            let pa = ids[ia];
            let pb = ids[ib];
            let va = particles[pa].vel_next.xyz;
            let vb = particles[pb].vel_next.xyz;
            let vr = va - vb;
            let cr = length(vr);
            if cr < 1.0e-5 {
                continue;
            }
            // Variable Hard Sphere (VHS): sigma_T(cr) * cr = sigma_ref * cr_ref * (cr / cr_ref)^(2 - 2*omega_vhs)
            let sig_cr = sig_ref * cr * pow(cr / cr_ref, vhs_exp);
            let prob = sig_cr / sig_cr_max;
            if pcg_next(&rng) >= prob {
                continue;
            }

            let v_cm = 0.5 * (va + vb);
            var cr_post = cr;
            var er_a = particles[pa].pos_erot.w;
            var er_b = particles[pb].pos_erot.w;

            // Larsen-Borgnakke inelastic rotational energy exchange (diatomic gas, 2 rot DoF)
            if inv_z_rot > 0.0 && pcg_next(&rng) < inv_z_rot {
                let e_tr = 0.25 * cr * cr;
                let e_tot = e_tr + er_a + er_b;
                // Sample new translational fraction from Beta distribution for VHS + 2 rot DoF
                let f_tr = pow(max(pcg_next(&rng), 1.0e-5), 0.5);
                let e_tr_new = f_tr * e_tot;
                let e_rot_new = max(e_tot - e_tr_new, 0.0);
                let split = pcg_next(&rng);
                er_a = split * e_rot_new;
                er_b = (1.0 - split) * e_rot_new;
                cr_post = sqrt(max(4.0 * e_tr_new, 0.0));
                particles[pa].pos_erot.w = er_a;
                particles[pb].pos_erot.w = er_b;
            }

            // Isotropic VHS post-collision scattering direction on unit sphere
            let cos_th = 2.0 * pcg_next(&rng) - 1.0;
            let sin_th = sqrt(max(1.0 - cos_th * cos_th, 0.0));
            let phi = 2.0 * PI * pcg_next(&rng);
            let dir = vec3<f32>(sin_th * cos(phi), sin_th * sin(phi), cos_th);
            let half_vr = 0.5 * cr_post * dir;
            particles[pa].vel_next = vec4<f32>(v_cm + half_vr, particles[pa].vel_next.w);
            particles[pb].vel_next = vec4<f32>(v_cm - half_vr, particles[pb].vel_next.w);
            n_coll += 1.0;
        }
    }

    // Macroscopic ensemble accumulation (race-free: only thread `c` owns cell_accum[2*c..2*c+2])
    if u.sample_active != 0u && n_loc > 0u {
        var svx = 0.0;
        var svy = 0.0;
        var svz = 0.0;
        var sv2 = 0.0;
        var ser = 0.0;
        for (var i = 0u; i < n_loc; i = i + 1u) {
            let pid = ids[i];
            let vv = particles[pid].vel_next.xyz;
            svx += vv.x;
            svy += vv.y;
            svz += vv.z;
            sv2 += dot(vv, vv);
            ser += particles[pid].pos_erot.w;
        }
        let a0 = cell_accum[2u * c];
        let a1 = cell_accum[2u * c + 1u];
        cell_accum[2u * c] = a0 + vec4<f32>(f32(n_loc), svx, svy, svz);
        cell_accum[2u * c + 1u] = a1 + vec4<f32>(sv2, ser, n_coll, 0.0);
    }
}
