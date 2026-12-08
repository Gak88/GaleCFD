//! Engineering thermal metrics: `T_min / T_max / T_avg`, local heat transfer coefficient `h(s)`,
//! Nusselt number `Nu`, thermal resistance `R_th [°C/W]`, and Flux-Plane thermal power `Q_dot [W]`.

use crate::thermo::evaluate_thermo;
use galecfd_fluids::FluidPreset;

/// Summary thermal telemetry computed over a 3D temperature and heat-flux field.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct ThermalMetrics {
    pub t_fluid_min_k: f64,
    pub t_fluid_max_k: f64,
    pub t_fluid_avg_k: f64,
    pub t_solid_max_k: f64,
    pub t_solid_avg_k: f64,
    pub mean_wall_flux_w_m2: f64,
    pub mean_h_w_m2_k: f64,
    pub nusselt_avg: f64,
    /// Junction-to-ambient thermal resistance `R_th = (T_max - T_in) / P_heat` `[°C/W]`.
    pub r_th_c_per_w: Option<f64>,
}

/// Computes engineering thermal metrics over fluid and solid regions.
#[must_use]
#[allow(clippy::too_many_arguments)]
pub fn compute_thermal_metrics(
    temp_k: &[f32],
    heat_flux_w_m2: &[f32],
    sdf: &[f32],
    t_ref_k: f64,
    t_wall_ref_k: f64,
    k_fluid_w_m_k: f64,
    l_char_m: f64,
    total_heat_power_w: Option<f64>,
) -> ThermalMetrics {
    let mut f_min = f64::INFINITY;
    let mut f_max = f64::NEG_INFINITY;
    let mut f_sum = 0.0_f64;
    let mut f_cnt = 0usize;

    let mut s_max = f64::NEG_INFINITY;
    let mut s_sum = 0.0_f64;
    let mut s_cnt = 0usize;

    let mut q_sum = 0.0_f64;
    let mut q_cnt = 0usize;

    for i in 0..temp_k.len() {
        let t = f64::from(temp_k[i]);
        if !t.is_finite() {
            continue;
        }
        if sdf[i] >= 0.0 {
            f_min = f_min.min(t);
            f_max = f_max.max(t);
            f_sum += t;
            f_cnt += 1;
            let q = f64::from(heat_flux_w_m2[i]);
            if q.is_finite() && q.abs() > 1.0e-9 {
                q_sum += q;
                q_cnt += 1;
            }
        } else {
            s_max = s_max.max(t);
            s_sum += t;
            s_cnt += 1;
        }
    }

    let t_fluid_avg_k = if f_cnt > 0 {
        f_sum / f_cnt as f64
    } else {
        t_ref_k
    };
    let t_fluid_min_k = if f_cnt > 0 { f_min } else { t_ref_k };
    let t_fluid_max_k = if f_cnt > 0 { f_max } else { t_ref_k };
    let t_solid_avg_k = if s_cnt > 0 {
        s_sum / s_cnt as f64
    } else {
        t_ref_k
    };
    let t_solid_max_k = if s_cnt > 0 { s_max } else { t_fluid_max_k };

    let mean_wall_flux_w_m2 = if q_cnt > 0 { q_sum / q_cnt as f64 } else { 0.0 };
    let dt_wall = (t_wall_ref_k - t_ref_k).abs();
    let mean_h_w_m2_k = if dt_wall > 1.0e-6 {
        mean_wall_flux_w_m2.abs() / dt_wall
    } else {
        0.0
    };
    let nusselt_avg = if k_fluid_w_m_k > 1.0e-9 {
        mean_h_w_m2_k * l_char_m / k_fluid_w_m_k
    } else {
        0.0
    };
    let r_th_c_per_w = total_heat_power_w.and_then(|p| {
        if p > 1.0e-9 {
            Some((t_solid_max_k.max(t_fluid_max_k) - t_ref_k) / p)
        } else {
            None
        }
    });

    ThermalMetrics {
        t_fluid_min_k,
        t_fluid_max_k,
        t_fluid_avg_k,
        t_solid_max_k,
        t_solid_avg_k,
        mean_wall_flux_w_m2,
        mean_h_w_m2_k,
        nusselt_avg,
        r_th_c_per_w,
    }
}

/// Integrates net convective enthalpy power `Q_dot = ∫ ρ(T) c_p(T) u_x (T - T_ref) dA` `[W]`
/// across an X-plane slice `x_idx` (`u_scale_m_s = u_phys / u_lb`).
#[must_use]
#[allow(clippy::too_many_arguments)]
pub fn integrate_x_plane_thermal_power_w(
    macro_field: &[[f32; 4]],
    temp_k: &[f32],
    sdf: &[f32],
    nx: u32,
    ny: u32,
    nz: u32,
    x_idx: u32,
    dx_phys_m: f64,
    u_scale_m_s: f64,
    t_ref_k: f64,
    preset: FluidPreset,
    pressure_pa: f64,
) -> (f64, f64) {
    let x = x_idx.min(nx.saturating_sub(1));
    let da = dx_phys_m * dx_phys_m;
    let mut q_dot_w = 0.0_f64;
    let mut m_dot_kg_s = 0.0_f64;

    for z in 0..nz {
        for y in 0..ny {
            let idx = (x + nx * (y + ny * z)) as usize;
            if sdf[idx] < 0.0 {
                continue;
            }
            let ux_m_s = f64::from(macro_field[idx][0]) * u_scale_m_s;
            let t = f64::from(temp_k[idx]);
            let st = evaluate_thermo(preset, t, pressure_pa);
            let dm = st.density_kg_m3 * ux_m_s * da;
            m_dot_kg_s += dm;
            q_dot_w += dm * st.cp_j_kg_k * (t - t_ref_k);
        }
    }
    (q_dot_w, m_dot_kg_s)
}

/// Computes the average Nusselt number across a differentially heated vertical cavity (De Vahl Davis)
/// with hot wall at `x = 0` (`x_w = 0.5`), cold wall at `x = nx - 1` (`x_w = nx - 1.5`), width `L = (nx - 2) * dx`,
/// using the exact energy-flux definition `Nu_avg = (1 / (L * ΔT)) ∫∫ (u_x * (T - T_c) / α - ∂T/∂x) dy dx`
/// (averaged across the entire cavity interior — immune to single-cell wall discretization noise!).
#[must_use]
#[allow(clippy::too_many_arguments)]
pub fn compute_cavity_nusselt_avg(
    macro_field: &[[f32; 4]],
    temp_k: &[f32],
    nx: u32,
    ny: u32,
    nz: u32,
    t_hot_k: f64,
    t_cold_k: f64,
    alpha_lb: f64,
) -> f64 {
    let dt = (t_hot_k - t_cold_k).abs().max(1.0e-9);
    let l_lb = (nx.saturating_sub(2)).max(1) as f64;
    let mut nu_x_sum = 0.0_f64;
    let mut x_count = 0usize;

    // Average over interior x planes [2..nx-2] where central difference is 2nd-order exact
    for x in 2..(nx.saturating_sub(2)) {
        let mut plane_sum = 0.0_f64;
        let mut plane_cnt = 0usize;
        for z in 0..nz {
            for y in 1..(ny.saturating_sub(1)) {
                let idx = (x + nx * (y + ny * z)) as usize;
                let idx_p = ((x + 1) + nx * (y + ny * z)) as usize;
                let idx_m = ((x - 1) + nx * (y + ny * z)) as usize;
                let ux = f64::from(macro_field[idx][0]);
                let t = f64::from(temp_k[idx]);
                let dtdx = 0.5 * (f64::from(temp_k[idx_p]) - f64::from(temp_k[idx_m]));
                // Local dimensionless horizontal heat flux: q_x* = (L / ΔT) * (u_x * (T - T_mid) / α - ∂T/∂x)
                let t_mid = 0.5 * (t_hot_k + t_cold_k);
                let q_star = (l_lb / dt) * ((ux * (t - t_mid)) / alpha_lb.max(1.0e-12) - dtdx);
                plane_sum += q_star;
                plane_cnt += 1;
            }
        }
        if plane_cnt > 0 {
            nu_x_sum += plane_sum / plane_cnt as f64;
            x_count += 1;
        }
    }
    if x_count > 0 {
        nu_x_sum / x_count as f64
    } else {
        0.0
    }
}
