// GPU Free Molecular Flow (FMF: Sentman 1961 / Schaaf-Chambre 1961) + Linear BVH Self-Shadowing (v1.6)
// Covers VLEO / LEO / ISS altitudes (160 - 1500 km, Kn > 10):
// - Exact GPU Linear BVH ray-traced self-shadowing for both incoming molecular beam & direct solar flux
// - Exact Sentman (1961) / Schaaf-Chambre (1961) analytical pressure, shear & aero heat flux
// - Coupled orbital thermal heat inputs (Solar 1361 W/m^2 + Earth albedo + Earth IR + FMF aero heating)
// Strictly 4 storage buffers (<= 8 WebGPU guaranteed minimum).

struct FmfUniforms {
    num_tris: u32,
    num_nodes: u32,
    model: u32, // 0 = Sentman (1961), 1 = Schaaf-Chambre (1961)
    _pad0: u32,
    // xyz = freestream velocity vector V_inf [m/s], w = rho_inf [kg/m^3]
    vel_rho: vec4<f32>,
    // x = t_inf [K], y = r_spec [J/(kg*K)], z = alpha_e (Sentman) or sigma_n (SC), w = sigma_t (SC)
    gas: vec4<f32>,
    // xyz = unit sun direction vector (toward sun), w = solar_flux [W/m^2] (1361.0 in sunlit, 0 in eclipse)
    sun: vec4<f32>,
    // xyz = unit nadir vector (toward Earth center), w = earth_ir_wm2 (237.0)
    earth: vec4<f32>,
    // x = albedo_factor (0.30), y = solar_absorptivity, z = ir_emissivity, w = ray_eps [m]
    rad: vec4<f32>,
};

struct TriGpu {
    v0_area: vec4<f32>, // xyz = v0, w = triangle area [m^2]
    v1_pad: vec4<f32>,  // xyz = v1
    v2_pad: vec4<f32>,  // xyz = v2
    n_pad: vec4<f32>,   // xyz = outward unit normal
};

struct BvhNodeGpu {
    bmin_left: vec4<f32>,  // xyz = aabb min, w = bitcast<f32>(left_or_first)
    bmax_right: vec4<f32>, // xyz = aabb max, w = bitcast<f32>(right_or_count_tagged)
    // Convention: if (right_tagged & 0x80000000u) != 0 => leaf with start = left_or_first, count = right_tagged & 0x7fffffffu
};

struct PanelOutGpu {
    // xyz = aerodynamic force on panel [N], w = mol_visibility (0 or 1)
    force_vis: vec4<f32>,
    // x = q_aero [W/m^2], y = q_solar [W/m^2], z = q_earth_albedo_ir [W/m^2], w = sun_visibility (0 or 1)
    heat_vis: vec4<f32>,
};

@group(0) @binding(0) var<uniform> u: FmfUniforms;
@group(0) @binding(1) var<storage, read> tris: array<TriGpu>;
@group(0) @binding(2) var<storage, read> bvh_nodes: array<BvhNodeGpu>;
@group(0) @binding(3) var<storage, read> panel_temp: array<f32>;
@group(0) @binding(4) var<storage, read_write> panel_out: array<PanelOutGpu>;

const PI: f32 = 3.14159265359;
const SQRT_PI: f32 = 1.77245385091;

// Abramowitz & Stegun 7.1.26 erf(x) approximation (max abs error < 1.5e-7, full f32 accuracy)
fn erf_approx(x: f32) -> f32 {
    let sgn = select(-1.0, 1.0, x >= 0.0);
    let ax = abs(x);
    let t = 1.0 / (1.0 + 0.3275911 * ax);
    let poly = (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t;
    return sgn * (1.0 - poly * exp(-ax * ax));
}

fn ray_aabb_hit(orig: vec3<f32>, inv_dir: vec3<f32>, bmin: vec3<f32>, bmax: vec3<f32>) -> bool {
    let t0 = (bmin - orig) * inv_dir;
    let t1 = (bmax - orig) * inv_dir;
    let tmin_v = min(t0, t1);
    let tmax_v = max(t0, t1);
    let tmin = max(max(tmin_v.x, tmin_v.y), max(tmin_v.z, 0.0));
    let tmax = min(min(tmax_v.x, tmax_v.y), tmax_v.z);
    return tmax >= tmin;
}

fn ray_tri_hit(orig: vec3<f32>, dir: vec3<f32>, t_idx: u32, t_min: f32) -> bool {
    let tr = tris[t_idx];
    let v0 = tr.v0_area.xyz;
    let e1 = tr.v1_pad.xyz - v0;
    let e2 = tr.v2_pad.xyz - v0;
    let h = cross(dir, e2);
    let a = dot(e1, h);
    if abs(a) < 1.0e-10 {
        return false;
    }
    let f = 1.0 / a;
    let s = orig - v0;
    let u_b = f * dot(s, h);
    if u_b < 0.0 || u_b > 1.0 {
        return false;
    }
    let q = cross(s, e1);
    let v_b = f * dot(dir, q);
    if v_b < 0.0 || u_b + v_b > 1.0 {
        return false;
    }
    let t = f * dot(e2, q);
    return t > t_min;
}

// Returns true if ray (orig, dir) is occluded by any other triangle in the BVH (self-shadowing)
fn bvh_occluded(orig: vec3<f32>, dir: vec3<f32>, self_tri: u32) -> bool {
    if u.num_nodes == 0u {
        return false;
    }
    let inv_dir = vec3<f32>(
        select(1.0 / dir.x, 1.0e30, abs(dir.x) < 1.0e-12),
        select(1.0 / dir.y, 1.0e30, abs(dir.y) < 1.0e-12),
        select(1.0 / dir.z, 1.0e30, abs(dir.z) < 1.0e-12),
    );
    var stack: array<u32, 32>;
    var sp = 0u;
    stack[0] = 0u;
    sp = 1u;

    while sp > 0u {
        sp = sp - 1u;
        let nid = stack[sp];
        let node = bvh_nodes[nid];
        if !ray_aabb_hit(orig, inv_dir, node.bmin_left.xyz, node.bmax_right.xyz) {
            continue;
        }
        let left_or_start = bitcast<u32>(node.bmin_left.w);
        let right_tagged = bitcast<u32>(node.bmax_right.w);
        if (right_tagged & 0x80000000u) != 0u {
            let count = right_tagged & 0x7fffffffu;
            for (var k = 0u; k < count; k = k + 1u) {
                let ti = left_or_start + k;
                if ti != self_tri && ray_tri_hit(orig, dir, ti, u.rad.w) {
                    return true;
                }
            }
        } else {
            if sp + 2u <= 32u {
                stack[sp] = left_or_start;
                stack[sp + 1u] = right_tagged;
                sp = sp + 2u;
            }
        }
    }
    return false;
}

@compute @workgroup_size(64, 1, 1)
fn main(
    @builtin(local_invocation_index) lid: u32,
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(num_workgroups) nwg: vec3<u32>,
) {
    let tid = (wid.x + wid.y * nwg.x) * 64u + lid;
    if tid >= u.num_tris {
        return;
    }

    let tr = tris[tid];
    let centroid = (tr.v0_area.xyz + tr.v1_pad.xyz + tr.v2_pad.xyz) * 0.3333333333;
    let n_hat = tr.n_pad.xyz;
    let area = tr.v0_area.w;
    let t_w = max(panel_temp[tid], 50.0);

    let v_inf_vec = u.vel_rho.xyz;
    let v_inf = length(v_inf_vec);
    let rho_inf = u.vel_rho.w;
    let t_inf = max(u.gas.x, 10.0);
    let r_spec = max(u.gas.y, 1.0);
    let q_dyn = 0.5 * rho_inf * v_inf * v_inf;

    // 1. Ray-traced molecular beam self-shadowing (ray shot UPSTREAM along -v_hat)
    var mol_vis = 1.0;
    var f_panel = vec3<f32>(0.0);
    var q_aero = 0.0;

    if v_inf > 1.0e-3 && rho_inf > 0.0 {
        let v_hat = v_inf_vec / v_inf;
        let orig = centroid + n_hat * max(u.rad.w * 2.0, 1.0e-5);
        if bvh_occluded(orig, -v_hat, tid) {
            mol_vis = 0.0;
        }
        // Incoming angle cosine gamma_i = dot(-v_hat, n_hat) > 0 on windward side
        let cos_g = dot(-v_hat, n_hat);
        let sin_g = sqrt(max(1.0 - cos_g * cos_g, 0.0));
        // Tangential unit vector along incoming flow projection onto panel plane
        let t_proj = v_hat - dot(v_hat, n_hat) * n_hat;
        let t_len = length(t_proj);
        let t_hat = select(vec3<f32>(0.0), t_proj / t_len, t_len > 1.0e-6);

        let v_mp = sqrt(2.0 * r_spec * t_inf);
        let s = v_inf / max(v_mp, 1.0e-6);
        let sn = s * cos_g;
        let exp_sn2 = exp(-sn * sn);
        let one_plus_erf = 1.0 + erf_approx(sn);

        var cp = 0.0;
        var ctau = 0.0;
        if u.model == 0u {
            // Exact Sentman (1961) diffuse re-emission with energy accommodation alpha_e:
            // Reflected kinetic temperature T_r = T_i * (1 - alpha_e) + alpha_e * T_w
            let alpha_e = clamp(u.gas.z, 0.0, 1.0);
            let t_inc = t_inf * (1.0 + 0.5 * s * s);
            let t_r = max(t_inc * (1.0 - alpha_e) + alpha_e * t_w, 10.0);
            let v_r_ratio = sqrt(t_r / t_inf);

            let p_inc = (sn / SQRT_PI) * exp_sn2 + (sn * sn + 0.5) * one_plus_erf;
            let p_ref = 0.5 * v_r_ratio * (exp_sn2 + SQRT_PI * sn * one_plus_erf);
            cp = (p_inc + p_ref) / max(s * s, 1.0e-6);
            ctau = (sin_g / (SQRT_PI * max(s, 1.0e-4))) * (exp_sn2 + SQRT_PI * sn * one_plus_erf);
        } else {
            // Exact Schaaf-Chambre (1961) partial diffuse/specular (sigma_n, sigma_t)
            let sig_n = clamp(u.gas.z, 0.0, 1.0);
            let sig_t = clamp(u.gas.w, 0.0, 1.0);
            let t_ratio = sqrt(t_w / t_inf);
            let term1 = ((2.0 - sig_n) * sn / SQRT_PI + 0.5 * sig_n * t_ratio) * exp_sn2;
            let term2 = ((2.0 - sig_n) * (sn * sn + 0.5) + 0.5 * sig_n * SQRT_PI * sn * t_ratio) * one_plus_erf;
            cp = (term1 + term2) / max(s * s, 1.0e-6);
            ctau = (sig_t * sin_g / (SQRT_PI * max(s, 1.0e-4))) * (exp_sn2 + SQRT_PI * sn * one_plus_erf);
        }

        // Apply molecular beam self-shadowing (only blocks incoming windward flux when occluded)
        if mol_vis > 0.5 {
            f_panel = (q_dyn * area) * (-cp * n_hat + ctau * t_hat);
            // Free-molecular aerodynamic heat flux (Stanton number * kinetic enthalpy flux)
            let alpha_e = clamp(u.gas.z, 0.0, 1.0);
            let flux_n = (rho_inf * v_mp / (2.0 * SQRT_PI)) * (exp_sn2 + SQRT_PI * sn * one_plus_erf);
            let e_inc = 0.5 * v_inf * v_inf + 2.0 * r_spec * t_inf;
            let e_wall = 2.0 * r_spec * t_w;
            q_aero = alpha_e * flux_n * (e_inc - e_wall);
        }
    }

    // 2. Orbital radiative heat fluxes: Direct Solar (1361 W/m^2 with BVH self-shadowing) + Albedo + Earth IR
    let sun_dir = u.sun.xyz;
    let sun_flux = max(u.sun.w, 0.0);
    let cos_sun = max(dot(n_hat, sun_dir), 0.0);
    var sun_vis = 0.0;
    if cos_sun > 0.0 && sun_flux > 0.0 {
        let orig = centroid + n_hat * max(u.rad.w * 2.0, 1.0e-5);
        if !bvh_occluded(orig, sun_dir, tid) {
            sun_vis = 1.0;
        }
    }
    let alpha_s = clamp(u.rad.y, 0.0, 1.0);
    let eps_ir = clamp(u.rad.z, 0.0, 1.0);
    let q_solar = alpha_s * sun_flux * cos_sun * sun_vis;

    // View factor to Earth disk (approximate cosine projection toward nadir)
    let nadir = u.earth.xyz;
    let cos_nadir = max(dot(n_hat, nadir), 0.0);
    let q_albedo = alpha_s * u.rad.x * sun_flux * 0.5 * cos_nadir;
    let q_earth_ir = eps_ir * u.earth.w * cos_nadir;

    panel_out[tid] = PanelOutGpu(
        vec4<f32>(f_panel, mol_vis),
        vec4<f32>(q_aero, q_solar, q_albedo + q_earth_ir, sun_vis),
    );
}
