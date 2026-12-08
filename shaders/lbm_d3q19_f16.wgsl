// Compressed f16 (pack2x16float) 10-plane SoA D3Q19 solver (~47% less VRAM & bandwidth)
struct Uniforms {
    nx: u32,
    ny: u32,
    nz: u32,
    step: u32,
    ramp_start_step: u32,
    ramp_steps: u32,
    z_periodic: u32,
    use_bouzidi: u32,
    use_trt: u32,
    collect_forces: u32,
    _pad1: u32,
    _pad2: u32,
    u_lb: f32,
    u_prev_lb: f32,
    tau_0: f32,
    smagorinsky_cs: f32,
};

struct PartialReduce {
    fx: f32,
    fy: f32,
    fz: f32,
    mass: f32,
    fluid_count: u32,
    bad_count: u32,
    fan_rho_sum: f32,
    fan_u_sum: f32,
    fan_cell_count: u32,
    amb_rho_sum: f32,
    amb_cell_count: u32,
    peak_u_lb: f32,
    jet_u_sum: f32,
    jet_cell_count: u32,
    _pad0: u32,
    _pad1: u32,
    mx: f32,
    my: f32,
    mz: f32,
    _pad_m: f32,
};

@group(0) @binding(0) var<uniform> u: Uniforms;
@group(0) @binding(1) var<storage, read> f_src: array<u32>;
@group(0) @binding(2) var<storage, read_write> f_dst: array<u32>;
@group(0) @binding(3) var<storage, read> sdf: array<f32>;
@group(0) @binding(4) var<storage, read_write> macro_field: array<vec4<f32>>;
@group(0) @binding(5) var<storage, read_write> partial_reduce: array<PartialReduce>;

const EX = array<i32, 19>(0, 1, -1, 0, 0, 0, 0, 1, -1, 1, -1, 1, -1, 1, -1, 0, 0, 0, 0);
const EY = array<i32, 19>(0, 0, 0, 1, -1, 0, 0, 1, 1, -1, -1, 0, 0, 0, 0, 1, -1, 1, -1);
const EZ = array<i32, 19>(0, 0, 0, 0, 0, 1, -1, 0, 0, 0, 0, 1, 1, -1, -1, 1, 1, -1, -1);
const OPP = array<u32, 19>(
    0u, 2u, 1u, 4u, 3u, 6u, 5u, 10u, 9u, 8u, 7u, 14u, 13u, 12u, 11u, 18u, 17u, 16u, 15u
);
const REFLECT_Y = array<u32, 19>(
    0u, 1u, 2u, 4u, 3u, 5u, 6u, 9u, 10u, 7u, 8u, 11u, 12u, 13u, 14u, 16u, 15u, 18u, 17u
);
const REFLECT_Z = array<u32, 19>(
    0u, 1u, 2u, 3u, 4u, 6u, 5u, 7u, 8u, 9u, 10u, 13u, 14u, 11u, 12u, 17u, 18u, 15u, 16u
);
const W = array<f32, 19>(
    0.3333333333,
    0.0555555556, 0.0555555556, 0.0555555556, 0.0555555556, 0.0555555556, 0.0555555556,
    0.0277777778, 0.0277777778, 0.0277777778, 0.0277777778,
    0.0277777778, 0.0277777778, 0.0277777778, 0.0277777778,
    0.0277777778, 0.0277777778, 0.0277777778, 0.0277777778
);
const PLANE_FOR_Q = array<u32, 19>(
    0u, 1u, 1u, 2u, 2u, 3u, 3u, 4u, 5u, 5u, 4u, 6u, 7u, 7u, 6u, 8u, 9u, 9u, 8u
);
const SLOT_FOR_Q = array<u32, 19>(
    0u, 0u, 1u, 0u, 1u, 0u, 1u, 0u, 0u, 1u, 1u, 0u, 0u, 1u, 1u, 0u, 0u, 1u, 1u
);

var<workgroup> wg_fx: array<f32, 128>;
var<workgroup> wg_fy: array<f32, 128>;
var<workgroup> wg_fz: array<f32, 128>;
var<workgroup> wg_mass: array<f32, 128>;
var<workgroup> wg_fluid: array<u32, 128>;
var<workgroup> wg_bad: array<u32, 128>;

fn read_f_src(q: u32, idx: u32, n: u32) -> f32 {
    let pair = unpack2x16float(f_src[PLANE_FOR_Q[q] * n + idx]);
    return select(pair.x, pair.y, SLOT_FOR_Q[q] != 0u) + W[q];
}

fn feq(q: u32, rho: f32, ux: f32, uy: f32, uz: f32) -> f32 {
    let eu = f32(EX[q]) * ux + f32(EY[q]) * uy + f32(EZ[q]) * uz;
    let u2 = ux * ux + uy * uy + uz * uz;
    return W[q] * rho * (1.0 + 3.0 * eu + 4.5 * eu * eu - 1.5 * u2);
}

fn is_bad_f32(v: f32) -> bool {
    return (v != v) || (abs(v) > 1.0e6);
}

fn wrap_yz(y_in: i32, z_in: i32, q_in: u32) -> vec3<u32> {
    var sy = y_in;
    var sz = z_in;
    var q_src = q_in;
    if sy < 0 {
        sy = 0;
        q_src = REFLECT_Y[q_src];
    } else if sy >= i32(u.ny) {
        sy = i32(u.ny) - 1;
        q_src = REFLECT_Y[q_src];
    }
    if u.z_periodic != 0u {
        sz = (sz + i32(u.nz)) % i32(u.nz);
    } else if sz < 0 {
        sz = 0;
        q_src = REFLECT_Z[q_src];
    } else if sz >= i32(u.nz) {
        sz = i32(u.nz) - 1;
        q_src = REFLECT_Z[q_src];
    }
    return vec3<u32>(u32(sy), u32(sz), q_src);
}

@compute @workgroup_size(8, 4, 4)
fn main(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(local_invocation_index) lid: u32,
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(num_workgroups) nwg: vec3<u32>,
) {
    let x = gid.x;
    let y = gid.y;
    let z = gid.z;

    var local_fx = 0.0;
    var local_fy = 0.0;
    var local_fz = 0.0;
    var local_mass = 0.0;
    var local_fluid = 0u;
    var local_bad = 0u;

    if x < u.nx && y < u.ny && z < u.nz {
        let n = u.nx * u.ny * u.nz;
        let idx = x + u.nx * (y + u.ny * z);
        let d_here = sdf[idx];

        if d_here < 0.0 {
            for (var p = 0u; p < 10u; p = p + 1u) {
                f_dst[p * n + idx] = 0u;
            }
            macro_field[idx] = vec4<f32>(0.0, 0.0, 0.0, 1.0);
        } else {
            local_fluid = 1u;
            var f: array<f32, 19>;

            for (var q = 0u; q < 19u; q = q + 1u) {
                let sx = i32(x) - EX[q];
                let yzq = wrap_yz(i32(y) - EY[q], i32(z) - EZ[q], q);
                let sy = yzq.x;
                let sz = yzq.y;
                let q_src = yzq.z;

                if sx < 0 || sx >= i32(u.nx) {
                    f[q] = read_f_src(q, idx, n);
                } else {
                    let nb_idx = u32(sx) + u.nx * (sy + u.ny * sz);
                    let d_nb = sdf[nb_idx];
                    if d_nb < 0.0 {
                        let opp_q = OPP[q];
                        let f_out = read_f_src(opp_q, idx, n);
                        var f_in = f_out;

                        if u.use_bouzidi != 0u {
                            let qw = clamp(d_here / max(d_here - d_nb, 1.0e-5), 0.02, 1.0);
                            let fx = i32(x) + EX[q];
                            if fx >= 0 && fx < i32(u.nx) {
                                let fyz = wrap_yz(i32(y) + EY[q], i32(z) + EZ[q], opp_q);
                                let ff_idx = u32(fx) + u.nx * (fyz.x + u.ny * fyz.y);
                                if sdf[ff_idx] >= 0.0 {
                                    if qw < 0.5 {
                                        let f_ff = read_f_src(fyz.z, ff_idx, n);
                                        f_in = 2.0 * qw * f_out + (1.0 - 2.0 * qw) * f_ff;
                                    } else {
                                        let inv_2q = 0.5 / qw;
                                        f_in = inv_2q * f_out + (1.0 - inv_2q) * read_f_src(q, idx, n);
                                    }
                                }
                            }
                        }

                        f[q] = f_in;

                        if u.collect_forces != 0u {
                            let imp = -((f_out - W[opp_q]) + (f_in - W[q]));
                            local_fx = local_fx + imp * f32(EX[q]);
                            local_fy = local_fy + imp * f32(EY[q]);
                            local_fz = local_fz + imp * f32(EZ[q]);
                        }
                    } else {
                        f[q] = read_f_src(q_src, nb_idx, n);
                    }
                }
            }

            if x == 0u {
                let elapsed = f32(u.step - min(u.step, u.ramp_start_step));
                let t_norm = min(elapsed / max(f32(u.ramp_steps), 1.0), 1.0);
                let blend = 0.5 * (1.0 - cos(3.14159265 * t_norm));
                let u_in = mix(u.u_prev_lb, u.u_lb, blend);

                let s0 = f[0] + f[3] + f[4] + f[5] + f[6] + f[15] + f[16] + f[17] + f[18];
                let sm = f[2] + f[8] + f[10] + f[12] + f[14];
                let rho_in = (s0 + 2.0 * sm) / max(1.0 - u_in, 0.1);

                for (var q = 0u; q < 19u; q = q + 1u) {
                    f[q] = feq(q, rho_in, u_in, 0.0, 0.0);
                }
            }

            var rho = 0.0;
            var mx = 0.0;
            var my = 0.0;
            var mz = 0.0;
            for (var q = 0u; q < 19u; q = q + 1u) {
                let fq = f[q];
                rho = rho + fq;
                mx = mx + fq * f32(EX[q]);
                my = my + fq * f32(EY[q]);
                mz = mz + fq * f32(EZ[q]);
            }

            if is_bad_f32(rho) || rho <= 0.01 || is_bad_f32(mx) || is_bad_f32(my) || is_bad_f32(mz) {
                local_bad = 1u;
            }
            local_mass = rho;

            let inv_rho = 1.0 / max(rho, 0.05);
            let ux = mx * inv_rho;
            let uy = my * inv_rho;
            let uz = mz * inv_rho;

            var eq: array<f32, 19>;
            var pi_xx = 0.0;
            var pi_yy = 0.0;
            var pi_zz = 0.0;
            var pi_xy = 0.0;
            var pi_xz = 0.0;
            var pi_yz = 0.0;

            for (var q = 0u; q < 19u; q = q + 1u) {
                let fq_eq = feq(q, rho, ux, uy, uz);
                eq[q] = fq_eq;
                let df = f[q] - fq_eq;
                let ex = f32(EX[q]);
                let ey = f32(EY[q]);
                let ez = f32(EZ[q]);
                pi_xx = pi_xx + ex * ex * df;
                pi_yy = pi_yy + ey * ey * df;
                pi_zz = pi_zz + ez * ez * df;
                pi_xy = pi_xy + ex * ey * df;
                pi_xz = pi_xz + ex * ez * df;
                pi_yz = pi_yz + ey * ez * df;
            }

            let tr_pi = pi_xx + pi_yy + pi_zz;
            let tr3 = tr_pi * 0.3333333333;
            let d_xx = pi_xx - tr3;
            let d_yy = pi_yy - tr3;
            let d_zz = pi_zz - tr3;
            let pi_sq = d_xx * d_xx + d_yy * d_yy + d_zz * d_zz
                + 2.0 * (pi_xy * pi_xy + pi_xz * pi_xz + pi_yz * pi_yz);
            let pi_norm = sqrt(max(2.0 * pi_sq, 0.0));
            let wd = clamp((d_here + 0.5) / 2.5, 0.30, 1.0);
            let cs_local = u.smagorinsky_cs * wd;
            let cs2 = cs_local * cs_local;
            let tau_sgs = 0.5 * (u.tau_0 + sqrt(u.tau_0 * u.tau_0 + 18.0 * cs2 * pi_norm * inv_rho));
            var tau_eff = clamp(tau_sgs, max(0.50005, u.tau_0), 2.5);

            if x < 4u {
                let s_in = 1.0 - f32(x) / 4.0;
                tau_eff = max(tau_eff, mix(tau_eff, 0.54, s_in));
            }
            let ny_sp = select(0u, min(14u, u.ny / 10u), u.ny >= 128u);
            var s_y = 0.0;
            if ny_sp > 0u {
                if y < ny_sp {
                    s_y = f32(ny_sp - y) / f32(ny_sp);
                } else if y + ny_sp >= u.ny {
                    s_y = f32(y + ny_sp + 1u - u.ny) / f32(ny_sp);
                }
            }
            var s_out = 0.0;
            let nx_sp = min(24u, max(12u, u.nx / 8u));
            if x + nx_sp >= u.nx {
                s_out = f32(x + nx_sp + 1u - u.nx) / f32(nx_sp);
            }
            if s_out > 0.0 || s_y > 0.0 {
                tau_eff = min(tau_eff + 0.70 * s_out * s_out + 0.45 * s_y * s_y, 2.5);
                let alpha_rho = max(0.12 * s_out * s_out, 0.04 * s_y * s_y);
                let alpha_uy = 0.22 * s_y * s_y;
                let rho_sp = mix(rho, 1.0, alpha_rho);
                let uy_sp = mix(uy, 0.0, alpha_uy);
                for (var q = 0u; q < 19u; q = q + 1u) {
                    eq[q] = feq(q, rho_sp, ux, uy_sp, uz);
                }
            }

            let omega_plus = 1.0 / tau_eff;
            let omega_bulk = min(omega_plus, 1.8181818);
            let d_omega_b = omega_plus - omega_bulk;
            let reg_w = select(0.0, clamp((0.504 - tau_eff) / 0.003, 0.0, 1.0), u.smagorinsky_cs > 0.0);
            let f_iso_0 = -1.5 * W[0] * tr_pi;
            let f1_0 = f_iso_0;
            let f0_neq = mix(f[0] - eq[0], f1_0, reg_w);
            let f0_out = eq[0] + (1.0 - omega_plus) * f0_neq + d_omega_b * f_iso_0;
            f_dst[idx] = pack2x16float(vec2<f32>(f0_out - W[0], 0.0));

            let pairs_a = array<u32, 9>(1u, 3u, 5u, 7u, 8u, 11u, 12u, 15u, 16u);
            let pairs_b = array<u32, 9>(2u, 4u, 6u, 10u, 9u, 14u, 13u, 18u, 17u);
            let tau_minus = clamp(0.5 + 0.25 / max(tau_eff - 0.5, 0.002), 0.55, 1.0);
            let omega_minus = select(omega_plus, 1.0 / tau_minus, u.use_trt != 0u);

            for (var p = 0u; p < 9u; p = p + 1u) {
                let qa = pairs_a[p];
                let qb = pairs_b[p];
                let ex = f32(EX[qa]);
                let ey = f32(EY[qa]);
                let ez = f32(EZ[qa]);
                let q_pi = (ex * ex - 0.3333333333) * pi_xx
                    + (ey * ey - 0.3333333333) * pi_yy
                    + (ez * ez - 0.3333333333) * pi_zz
                    + 2.0 * (ex * ey * pi_xy + ex * ez * pi_xz + ey * ez * pi_yz);
                let f1_p = 4.5 * W[qa] * q_pi;
                let f_iso_p = select(0.0, 1.5 * W[qa] * tr_pi, p >= 3u);
                let f_plus = 0.5 * (f[qa] + f[qb]);
                let f_minus = 0.5 * (f[qa] - f[qb]);
                let eq_plus = 0.5 * (eq[qa] + eq[qb]);
                let eq_minus = 0.5 * (eq[qa] - eq[qb]);
                let f_plus_neq = mix(f_plus - eq_plus, f1_p, reg_w);
                let f_minus_neq = (1.0 - reg_w) * (f_minus - eq_minus);
                let out_plus = eq_plus + (1.0 - omega_plus) * f_plus_neq + d_omega_b * f_iso_p;
                let out_minus = eq_minus + (1.0 - omega_minus) * f_minus_neq;
                let out_a = (out_plus + out_minus) - W[qa];
                let out_b = (out_plus - out_minus) - W[qb];
                f_dst[(p + 1u) * n + idx] = pack2x16float(vec2<f32>(out_a, out_b));
            }

            macro_field[idx] = vec4<f32>(ux, uy, uz, rho);
        }
    }

    if u.collect_forces != 0u {
        wg_fx[lid] = local_fx;
        wg_fy[lid] = local_fy;
        wg_fz[lid] = local_fz;
        wg_mass[lid] = local_mass;
        wg_fluid[lid] = local_fluid;
        wg_bad[lid] = local_bad;
        workgroupBarrier();

        for (var stride = 64u; stride > 0u; stride = stride >> 1u) {
            if lid < stride {
                wg_fx[lid] = wg_fx[lid] + wg_fx[lid + stride];
                wg_fy[lid] = wg_fy[lid] + wg_fy[lid + stride];
                wg_fz[lid] = wg_fz[lid] + wg_fz[lid + stride];
                wg_mass[lid] = wg_mass[lid] + wg_mass[lid + stride];
                wg_fluid[lid] = wg_fluid[lid] + wg_fluid[lid + stride];
                wg_bad[lid] = wg_bad[lid] + wg_bad[lid + stride];
            }
            workgroupBarrier();
        }

        if lid == 0u {
            let wg_idx = wid.x + nwg.x * (wid.y + nwg.y * wid.z);
            partial_reduce[wg_idx] = PartialReduce(
                wg_fx[0],
                wg_fy[0],
                wg_fz[0],
                wg_mass[0],
                wg_fluid[0],
                wg_bad[0],
                0.0,
                0.0,
                0u,
                0.0,
                0u,
                0.0,
                0.0,
                0u,
                0u,
                0u,
                0.0,
                0.0,
                0.0,
                0.0,
            );
        }
    }
}
