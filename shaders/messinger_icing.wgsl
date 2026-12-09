// GPU Messinger (1953) / NASA LEWICE Surface Icing Thermodynamics Kernel (v1.4)
// Evaluates per-surface-panel local heat & mass balance (convection, Chilton-Colburn evaporation,
// aerodynamic recovery heating, anti-icing heater flux, freezing fraction n, glaze/rime density,
// and ice accretion rate delta_ice) in parallel on GPU (<= 3 storage bindings).

struct MessingerUniforms {
    n_panels: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
    t_inf_k: f32,
    p_inf_pa: f32,
    u_inf_ms: f32,
    lwc_kg_m3: f32,
    rh_frac: f32,
    exposure_s: f32,
    rho_glaze: f32,
    rho_rime: f32,
};

struct PanelInputGpu {
    // x = beta, y = h_c [W/(m^2 K)], z = q_anti_ice [W/m^2], w = m_runback_in [kg/(m^2 s)]
    thermo_a: vec4<f32>,
    // x = t_runback_in [K], y = u_edge_ms [m/s], z = ds_m [m], w = recovery_factor
    thermo_b: vec4<f32>,
};

struct PanelOutputGpu {
    // x = freezing_fraction n, y = t_surface_k, z = ice_thickness_m, w = m_runback_out [kg/(m^2 s)]
    state: vec4<f32>,
    // x = q_conv, y = q_evap, z = q_lat, w = m_evap [kg/(m^2 s)]
    fluxes: vec4<f32>,
};

@group(0) @binding(0) var<uniform> u: MessingerUniforms;
@group(0) @binding(1) var<storage, read> panels_in: array<PanelInputGpu>;
@group(0) @binding(2) var<storage, read_write> panels_out: array<PanelOutputGpu>;

const T_FREEZE: f32 = 273.15;
const CP_AIR: f32 = 1005.0;
const CP_WATER: f32 = 4186.0;
const CP_ICE: f32 = 2050.0;
const L_FUSION: f32 = 334000.0;
const L_EVAP: f32 = 2501000.0;
const L_SUB: f32 = 2835000.0;
const LEWIS_23: f32 = 0.91; // Le^(2/3) for water vapor in air (Le ~ 0.865)

fn sat_vapor_pressure_pa(t_k: f32) -> f32 {
    let tc = clamp(t_k - 273.15, -60.0, 100.0);
    if tc >= 0.0 {
        return 611.21 * exp((18.678 - tc / 234.5) * (tc / (257.14 + tc)));
    }
    return 611.15 * exp((23.036 - tc / 333.7) * (tc / (279.82 + tc)));
}

@compute @workgroup_size(64, 1, 1)
fn main(
    @builtin(local_invocation_index) lid: u32,
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(num_workgroups) nwg: vec3<u32>,
) {
    let id = (wid.x + wid.y * nwg.x) * 64u + lid;
    if id >= u.n_panels {
        return;
    }
    let inp = panels_in[id];
    let beta = max(inp.thermo_a.x, 0.0);
    let h_c = max(inp.thermo_a.y, 1.0);
    let q_anti = max(inp.thermo_a.z, 0.0);
    let m_in = max(inp.thermo_a.w, 0.0);
    let t_in = inp.thermo_b.x;
    let u_edge = inp.thermo_b.y;
    let r_rec = inp.thermo_b.w;

    let m_imp = u.lwc_kg_m3 * u.u_inf_ms * beta;
    let m_tot = m_imp + m_in;

    // Aerodynamic recovery & droplet kinetic heating
    let q_aero = h_c * r_rec * (u_edge * u_edge) / (2.0 * CP_AIR) + 0.5 * m_imp * u.u_inf_ms * u.u_inf_ms;

    // Evaluate heat balance at T_s = T_FREEZE (273.15 K)
    let e_inf = u.rh_frac * sat_vapor_pressure_pa(u.t_inf_k);
    let e_f = sat_vapor_pressure_pa(T_FREEZE);
    let hm_coeff = (h_c / (CP_AIR * LEWIS_23)) * 0.622 / max(u.p_inf_pa, 1000.0);
    let m_evap_f = max(hm_coeff * (e_f - e_inf), 0.0);

    let q_conv_f = h_c * (T_FREEZE - u.t_inf_k);
    let m_evap_f_eff = min(m_evap_f, m_tot);
    let q_evap_f = m_evap_f_eff * L_EVAP;
    let q_sens_imp = m_imp * CP_WATER * (T_FREEZE - u.t_inf_k);
    let q_sens_in = m_in * CP_WATER * (t_in - T_FREEZE);

    var n_freeze = 0.0;
    var t_s = T_FREEZE;
    var m_evap = m_evap_f_eff;
    var q_conv = q_conv_f;
    var q_evap = q_evap_f;

    if m_tot > 1.0e-12 {
        let q_cool_net = q_conv_f + q_evap_f + q_sens_imp - q_aero - q_anti - q_sens_in;
        let q_lat_max = max(m_tot - m_evap_f_eff, 0.0) * L_FUSION;
        if q_cool_net <= 0.0 {
            n_freeze = 0.0;
            // Strictly monotonic bisection for wet equilibrium T_s >= T_FREEZE (immune to dryout kink oscillation)
            var t_lo = T_FREEZE;
            var t_hi = clamp(u.t_inf_k + (q_anti + q_aero) / h_c + 20.0, 500.0, 2500.0);
            for (var it = 0u; it < 28u; it = it + 1u) {
                let mid = 0.5 * (t_lo + t_hi);
                let es = sat_vapor_pressure_pa(mid);
                let me = min(max(hm_coeff * (es - e_inf), 0.0), m_tot);
                let f_bal = h_c * (mid - u.t_inf_k) + me * L_EVAP + m_imp * CP_WATER * (mid - u.t_inf_k)
                    - m_in * CP_WATER * (t_in - mid) - q_aero - q_anti;
                if f_bal < 0.0 {
                    t_lo = mid;
                } else {
                    t_hi = mid;
                }
            }
            t_s = 0.5 * (t_lo + t_hi);
            m_evap = min(max(hm_coeff * (sat_vapor_pressure_pa(t_s) - e_inf), 0.0), m_tot);
            q_conv = h_c * (t_s - u.t_inf_k);
            q_evap = m_evap * L_EVAP;
        } else if q_cool_net >= q_lat_max {
            n_freeze = 1.0;
            // Strictly monotonic bisection for rime equilibrium T_s <= T_FREEZE
            var t_lo = 180.0;
            var t_hi = T_FREEZE;
            for (var it = 0u; it < 26u; it = it + 1u) {
                let mid = 0.5 * (t_lo + t_hi);
                let es = sat_vapor_pressure_pa(mid);
                let me = min(max(hm_coeff * (es - e_inf), 0.0), m_tot);
                let m_ice = max(m_tot - me, 0.0);
                let f_bal = h_c * (mid - u.t_inf_k) + me * L_SUB
                    + m_imp * CP_WATER * (T_FREEZE - u.t_inf_k)
                    - m_ice * (L_FUSION + CP_ICE * (T_FREEZE - mid))
                    - q_aero - q_anti - q_sens_in;
                if f_bal < 0.0 {
                    t_lo = mid;
                } else {
                    t_hi = mid;
                }
            }
            t_s = 0.5 * (t_lo + t_hi);
            m_evap = min(max(hm_coeff * (sat_vapor_pressure_pa(t_s) - e_inf), 0.0), m_tot);
            q_conv = h_c * (t_s - u.t_inf_k);
            q_evap = m_evap * L_SUB;
        } else {
            n_freeze = clamp(q_cool_net / max(q_lat_max, 1.0e-15), 0.0, 1.0);
            t_s = T_FREEZE;
            m_evap = m_evap_f_eff;
            q_conv = q_conv_f;
            q_evap = q_evap_f;
        }
    } else {
        // Dry surface recovery equilibrium
        t_s = u.t_inf_k + (q_aero + q_anti) / h_c;
        m_evap = 0.0;
        q_conv = q_aero + q_anti;
        q_evap = 0.0;
    }

    let m_ice_rate = n_freeze * max(m_tot - m_evap, 0.0);
    let m_runback_out = max((1.0 - n_freeze) * m_tot - m_evap, 0.0);
    let rho_eff = mix(u.rho_glaze, u.rho_rime, clamp(n_freeze, 0.0, 1.0));
    let ice_thick_m = (m_ice_rate * u.exposure_s) / max(rho_eff, 100.0);
    let q_lat = m_ice_rate * L_FUSION;

    panels_out[id] = PanelOutputGpu(
        vec4<f32>(n_freeze, t_s, ice_thick_m, m_runback_out),
        vec4<f32>(q_conv, q_evap, q_lat, m_evap),
    );
}
