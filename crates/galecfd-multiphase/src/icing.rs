//! Messinger (1953) / Myers (2001) / NASA LEWICE surface icing thermodynamics,
//! downstream runback water film transport, glaze/rime classification, GPU batch kernel,
//! and anti-icing IPS (`Running-Wet` with runback-ice warning vs `Fully Evaporative`) kW sizing.

use bytemuck::{Pod, Zeroable};
use galecfd_gpu::GpuContext;
#[cfg(not(target_arch = "wasm32"))]
use galecfd_gpu::GpuError;
#[cfg(not(target_arch = "wasm32"))]
use galecfd_lbm::lbm3d::dispatch_2d_for_wgs;
#[cfg(not(target_arch = "wasm32"))]
use wgpu::util::DeviceExt;

const SHADER_MESSINGER: &str = include_str!("../../../shaders/messinger_icing.wgsl");

pub const T_FREEZE_K: f64 = 273.15;
pub const CP_AIR_J_KGK: f64 = 1005.0;
pub const CP_WATER_J_KGK: f64 = 4186.0;
pub const CP_ICE_J_KGK: f64 = 2050.0;
pub const L_FUSION_J_KG: f64 = 334_000.0;
pub const L_EVAP_J_KG: f64 = 2_501_000.0;
pub const L_SUB_J_KG: f64 = 2_835_000.0;
pub const LEWIS_23: f64 = 0.91;

/// Physical icing regime classified from local freezing fraction `n`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum IcingRegime {
    Dry,
    WetUnfrozen,
    Glaze,
    Rime,
}

/// Anti-icing Ice Protection System (IPS) design target.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum IpsMode {
    /// Unheated surface — pure ice accretion analysis.
    Off,
    /// Maintain heated zone surface temperature `>= target_t_min_k` (e.g. `274.15 K = +1 °C`);
    /// unheated aft surface is still marched to detect barrier/runback ice!
    RunningWet { target_t_min_k: f64 },
    /// Evaporate 100% of impinging + incoming water within the heated zone (`m_runback_out == 0`),
    /// completely preventing aft runback ice.
    FullyEvaporative,
}

/// Ambient atmospheric & cloud icing conditions (FAA Appendix C / NASA IRT).
#[derive(Clone, Copy, Debug)]
pub struct IcingConditions {
    pub t_inf_k: f64,
    pub p_inf_pa: f64,
    pub u_inf_ms: f64,
    /// Liquid Water Content `[kg/m^3]` (e.g. `1.0 g/m^3 = 1.0e-3 kg/m^3`).
    pub lwc_kg_m3: f64,
    /// Median Volumetric Diameter `[µm]` (used for Macklin rime density correlation).
    pub mvd_um: f64,
    /// Relative humidity fraction in `[0, 1]` (cloud = `1.0`).
    pub relative_humidity: f64,
    /// Icing exposure duration `[s]`.
    pub exposure_s: f64,
}

impl Default for IcingConditions {
    fn default() -> Self {
        Self {
            t_inf_k: 263.15, // -10 C
            p_inf_pa: 101_325.0,
            u_inf_ms: 67.0,
            lwc_kg_m3: 1.0e-3,
            mvd_um: 20.0,
            relative_humidity: 1.0,
            exposure_s: 360.0,
        }
    }
}

/// Single ordered surface control volume along an airfoil/intake surface (marching downstream from stagnation).
#[derive(Clone, Copy, Debug)]
pub struct SurfacePanelInput {
    pub s_m: f64,
    pub ds_m: f64,
    pub beta: f64,
    /// Local convective heat transfer coefficient `h_c [W/(m^2 K)]`.
    pub h_c_w_m2k: f64,
    /// Local boundary-layer edge velocity `U_e [m/s]`.
    pub u_edge_ms: f64,
    /// Recovery factor (`Pr^0.5 ~ 0.845` laminar, `Pr^(1/3) ~ 0.89` turbulent).
    pub recovery_factor: f64,
    /// Applied anti-icing surface heat flux `q_anti_ice [W/m^2]` (`0` if unheated).
    pub q_anti_ice_w_m2: f64,
    /// Whether this panel belongs to an actively heated IPS zone.
    pub heated_zone: bool,
}

/// Solved thermodynamic & accretion state on a single surface control volume.
#[derive(Clone, Copy, Debug)]
pub struct PanelIcingResult {
    pub s_m: f64,
    pub ds_m: f64,
    pub beta: f64,
    pub freezing_fraction: f64,
    pub regime: IcingRegime,
    pub t_surface_k: f64,
    pub rho_ice_kg_m3: f64,
    pub ice_thickness_m: f64,
    pub m_imp_kg_m2s: f64,
    pub m_runback_in_kg_m2s: f64,
    pub m_evap_kg_m2s: f64,
    pub m_ice_kg_m2s: f64,
    pub m_runback_out_kg_m2s: f64,
    pub q_conv_w_m2: f64,
    pub q_evap_w_m2: f64,
    pub q_aero_w_m2: f64,
    pub q_lat_w_m2: f64,
    pub q_anti_ice_w_m2: f64,
    /// Relative energy-balance conservation residual `[%]`.
    pub energy_residual_pct: f64,
}

/// Summary of an airfoil branch (or full closed profile) Messinger icing solve.
#[derive(Clone, Debug)]
pub struct BranchIcingResult {
    pub panels: Vec<PanelIcingResult>,
    pub dominant_regime: IcingRegime,
    pub max_ice_thickness_m: f64,
    pub total_ice_mass_kg_per_m: f64,
    pub total_imp_mass_kg_per_m: f64,
    pub total_evap_mass_kg_per_m: f64,
    pub exit_runback_mass_kg_per_m: f64,
    pub mass_conservation_err_pct: f64,
    pub max_energy_residual_pct: f64,
}

/// Result of an anti-icing IPS design run (`RunningWet` vs `FullyEvaporative`).
#[derive(Clone, Debug)]
pub struct IpsDesignResult {
    pub mode: IpsMode,
    pub panels: Vec<PanelIcingResult>,
    /// Required electrical/thermal power per unit wingspan `[kW/m]`.
    pub required_power_kw_per_m: f64,
    pub peak_flux_w_m2: f64,
    /// True if unfrozen runback water exiting the heated zone refreezes aft as barrier/runback ice!
    pub has_runback_ice: bool,
    pub max_runback_ice_mm: f64,
    /// Optional required internal hot-air bleed temperature `[K]` when coupled to skin CHT resistance.
    pub required_bleed_temp_k: Option<f64>,
}

/// Buck (1981) exact saturation vapor pressure `[Pa]` over liquid water (`T >= 273.15 K`)
/// and ice (`T < 273.15 K`).
#[must_use]
pub fn sat_vapor_pressure_pa(t_k: f64) -> f64 {
    let tc = (t_k - 273.15).clamp(-60.0, 150.0);
    if tc >= 0.0 {
        611.21 * ((18.678 - tc / 234.5) * (tc / (257.14 + tc))).exp()
    } else {
        611.15 * ((23.036 - tc / 333.7) * (tc / (279.82 + tc))).exp()
    }
}

/// Macklin (1962) / NASA LEWICE ice density correlation `[kg/m^3]` smoothly transitioning
/// from porous rime (`~450-850 kg/m^3`) to solid glaze (`917 kg/m^3`).
#[must_use]
pub fn macklin_ice_density_kg_m3(
    freezing_fraction: f64,
    mvd_um: f64,
    u_inf_ms: f64,
    t_surface_k: f64,
) -> f64 {
    if freezing_fraction < 0.99 {
        return 917.0;
    }
    let dt_sub = (T_FREEZE_K - t_surface_k).max(0.5);
    let r_mvd_um = 0.5 * mvd_um.max(1.0);
    // Macklin parameter R_M = r_mvd [um] * v_0 [m/s] / (-T_s [C])
    let r_m = (r_mvd_um * (0.5 * u_inf_ms.max(1.0))) / dt_sub;
    let rho_rime = if r_m <= 10.0 {
        110.0 * r_m.powf(0.76)
    } else {
        917.0 * (r_m / (r_m + 5.61))
    };
    rho_rime.clamp(400.0, 917.0)
}

/// Solves a single surface panel's exact Messinger energy & mass balance given incoming runback flux
/// `m_in_kg_m2s` at temperature `t_in_k`.
#[must_use]
pub fn solve_messinger_panel(
    panel: &SurfacePanelInput,
    cond: &IcingConditions,
    m_in_kg_m2s: f64,
    t_in_k: f64,
) -> PanelIcingResult {
    let beta = panel.beta.max(0.0);
    let h_c = panel.h_c_w_m2k.max(1.0);
    let q_anti = panel.q_anti_ice_w_m2.max(0.0);
    let m_imp = cond.lwc_kg_m3.max(0.0) * cond.u_inf_ms.max(0.0) * beta;
    let m_in = m_in_kg_m2s.max(0.0);
    let m_tot = m_imp + m_in;

    let q_aero = h_c * panel.recovery_factor * panel.u_edge_ms.powi(2) / (2.0 * CP_AIR_J_KGK)
        + 0.5 * m_imp * cond.u_inf_ms.powi(2);

    let e_inf = cond.relative_humidity.clamp(0.0, 1.0) * sat_vapor_pressure_pa(cond.t_inf_k);
    let e_f = sat_vapor_pressure_pa(T_FREEZE_K);
    let hm_coeff = (h_c / (CP_AIR_J_KGK * LEWIS_23)) * 0.622 / cond.p_inf_pa.max(1000.0);
    let m_evap_f = (hm_coeff * (e_f - e_inf)).max(0.0);

    let q_conv_f = h_c * (T_FREEZE_K - cond.t_inf_k);
    let m_evap_f_eff = m_evap_f.min(m_tot);
    let q_evap_f = m_evap_f_eff * L_EVAP_J_KG;
    let q_sens_imp_f = m_imp * CP_WATER_J_KGK * (T_FREEZE_K - cond.t_inf_k);
    let q_sens_in_f = m_in * CP_WATER_J_KGK * (t_in_k - T_FREEZE_K);

    let (n_freeze, t_s, m_evap, q_conv, q_evap, regime) = if m_tot <= 1.0e-12 {
        let ts = cond.t_inf_k + (q_aero + q_anti) / h_c;
        (0.0, ts, 0.0, q_aero + q_anti, 0.0, IcingRegime::Dry)
    } else {
        let q_cool_net = q_conv_f + q_evap_f + q_sens_imp_f - q_aero - q_anti - q_sens_in_f;
        let q_lat_max = (m_tot - m_evap_f_eff).max(0.0) * L_FUSION_J_KG;
        if q_cool_net <= 0.0 {
            // Wet unfrozen equilibrium T_s >= T_FREEZE.
            // Energy balance f(ts) is strictly monotonically increasing in ts, so guaranteed
            // bisection converges to machine precision even across the dryout kink (me == m_tot)
            // where undamped Newton oscillates in a 2-cycle!
            let mut lo = T_FREEZE_K;
            let t_dry_bound = cond.t_inf_k + (q_anti + q_aero) / h_c + 20.0;
            let mut hi = t_dry_bound.clamp(500.0, 2500.0);
            for _ in 0..56 {
                let mid = 0.5 * (lo + hi);
                let me = (hm_coeff * (sat_vapor_pressure_pa(mid) - e_inf)).clamp(0.0, m_tot);
                let f = h_c * (mid - cond.t_inf_k)
                    + me * L_EVAP_J_KG
                    + m_imp * CP_WATER_J_KGK * (mid - cond.t_inf_k)
                    - m_in * CP_WATER_J_KGK * (t_in_k - mid)
                    - q_aero
                    - q_anti;
                if f < 0.0 {
                    lo = mid;
                } else {
                    hi = mid;
                }
            }
            let ts = 0.5 * (lo + hi);
            let me = (hm_coeff * (sat_vapor_pressure_pa(ts) - e_inf)).clamp(0.0, m_tot);
            (
                0.0,
                ts,
                me,
                h_c * (ts - cond.t_inf_k),
                me * L_EVAP_J_KG,
                IcingRegime::WetUnfrozen,
            )
        } else if q_cool_net >= q_lat_max {
            // Rime equilibrium T_s <= T_FREEZE via strictly monotonic bisection
            let mut lo = 180.0_f64;
            let mut hi = T_FREEZE_K;
            for _ in 0..52 {
                let mid = 0.5 * (lo + hi);
                let me = (hm_coeff * (sat_vapor_pressure_pa(mid) - e_inf)).clamp(0.0, m_tot);
                let m_ice = (m_tot - me).max(0.0);
                let f = h_c * (mid - cond.t_inf_k)
                    + me * L_SUB_J_KG
                    + m_imp * CP_WATER_J_KGK * (T_FREEZE_K - cond.t_inf_k)
                    - m_ice * (L_FUSION_J_KG + CP_ICE_J_KGK * (T_FREEZE_K - mid))
                    - q_aero
                    - q_anti
                    - q_sens_in_f;
                if f < 0.0 {
                    lo = mid;
                } else {
                    hi = mid;
                }
            }
            let ts = 0.5 * (lo + hi);
            let me = (hm_coeff * (sat_vapor_pressure_pa(ts) - e_inf)).clamp(0.0, m_tot);
            (
                1.0,
                ts,
                me,
                h_c * (ts - cond.t_inf_k),
                me * L_SUB_J_KG,
                IcingRegime::Rime,
            )
        } else {
            // Glaze ice at T_s = 273.15 K with partial freezing & downstream runback
            let n_eff = (q_cool_net / q_lat_max.max(1.0e-15)).clamp(0.0, 1.0);
            (
                n_eff,
                T_FREEZE_K,
                m_evap_f_eff,
                q_conv_f,
                q_evap_f,
                if n_eff >= 0.999 {
                    IcingRegime::Rime
                } else {
                    IcingRegime::Glaze
                },
            )
        }
    };

    let m_avail = (m_tot - m_evap).max(0.0);
    let m_ice = n_freeze * m_avail;
    let m_runback_out = (m_avail - m_ice).max(0.0);
    let rho_ice = macklin_ice_density_kg_m3(n_freeze, cond.mvd_um, cond.u_inf_ms, t_s);
    let ice_thickness_m = (m_ice * cond.exposure_s.max(0.0)) / rho_ice;
    let q_lat = m_ice * L_FUSION_J_KG;

    // Exact residual check: q_gain - q_loss
    let q_gain = q_anti
        + q_aero
        + q_lat
        + match regime {
            IcingRegime::Rime => m_ice * CP_ICE_J_KGK * (T_FREEZE_K - t_s) + q_sens_in_f,
            IcingRegime::Glaze => q_sens_in_f,
            IcingRegime::WetUnfrozen => m_in * CP_WATER_J_KGK * (t_in_k - t_s),
            IcingRegime::Dry => 0.0,
        };
    let q_loss = q_conv
        + q_evap
        + match regime {
            IcingRegime::Rime | IcingRegime::Glaze => q_sens_imp_f,
            IcingRegime::WetUnfrozen => m_imp * CP_WATER_J_KGK * (t_s - cond.t_inf_k),
            IcingRegime::Dry => 0.0,
        };
    let q_scale = q_gain.abs().max(q_loss.abs()).max(1.0);
    let energy_residual_pct = ((q_gain - q_loss).abs() / q_scale) * 100.0;

    PanelIcingResult {
        s_m: panel.s_m,
        ds_m: panel.ds_m,
        beta,
        freezing_fraction: n_freeze,
        regime,
        t_surface_k: t_s,
        rho_ice_kg_m3: rho_ice,
        ice_thickness_m,
        m_imp_kg_m2s: m_imp,
        m_runback_in_kg_m2s: m_in,
        m_evap_kg_m2s: m_evap,
        m_ice_kg_m2s: m_ice,
        m_runback_out_kg_m2s: m_runback_out,
        q_conv_w_m2: q_conv,
        q_evap_w_m2: q_evap,
        q_aero_w_m2: q_aero,
        q_lat_w_m2: q_lat,
        q_anti_ice_w_m2: q_anti,
        energy_residual_pct,
    }
}

/// Marches the complete Messinger + downstream runback water film solver from stagnation (`panels[0]`)
/// toward the trailing edge (`panels[N-1]`) conserving water mass exactly across variable `ds_i`.
#[must_use]
pub fn solve_messinger_branch(
    panels: &[SurfacePanelInput],
    cond: &IcingConditions,
) -> BranchIcingResult {
    let mut results = Vec::with_capacity(panels.len());
    let mut runback_mass_rate_per_span = 0.0_f64; // [kg/(m·s)]
    let mut t_runback = T_FREEZE_K;

    let mut total_imp_rate = 0.0_f64;
    let mut total_ice_rate = 0.0_f64;
    let mut total_evap_rate = 0.0_f64;
    let mut max_thick = 0.0_f64;
    let mut max_e_res = 0.0_f64;
    let mut glaze_ice = 0.0_f64;
    let mut rime_ice = 0.0_f64;

    for p in panels {
        let ds = p.ds_m.max(1.0e-6);
        let m_in_flux = runback_mass_rate_per_span / ds;
        let res = solve_messinger_panel(p, cond, m_in_flux, t_runback);
        runback_mass_rate_per_span = res.m_runback_out_kg_m2s * ds;
        t_runback = res.t_surface_k;

        total_imp_rate += res.m_imp_kg_m2s * ds;
        total_ice_rate += res.m_ice_kg_m2s * ds;
        total_evap_rate += res.m_evap_kg_m2s * ds;
        max_thick = max_thick.max(res.ice_thickness_m);
        max_e_res = max_e_res.max(res.energy_residual_pct);
        match res.regime {
            IcingRegime::Glaze => glaze_ice += res.m_ice_kg_m2s * ds,
            IcingRegime::Rime => rime_ice += res.m_ice_kg_m2s * ds,
            _ => {}
        }
        results.push(res);
    }

    let accounted = total_ice_rate + total_evap_rate + runback_mass_rate_per_span;
    let mass_err_pct = if total_imp_rate > 1.0e-12 {
        ((accounted - total_imp_rate).abs() / total_imp_rate) * 100.0
    } else {
        0.0
    };
    let dominant_regime = if total_ice_rate <= 1.0e-12 {
        if total_imp_rate > 1.0e-12 {
            IcingRegime::WetUnfrozen
        } else {
            IcingRegime::Dry
        }
    } else if glaze_ice >= rime_ice {
        IcingRegime::Glaze
    } else {
        IcingRegime::Rime
    };

    BranchIcingResult {
        panels: results,
        dominant_regime,
        max_ice_thickness_m: max_thick,
        total_ice_mass_kg_per_m: total_ice_rate * cond.exposure_s,
        total_imp_mass_kg_per_m: total_imp_rate * cond.exposure_s,
        total_evap_mass_kg_per_m: total_evap_rate * cond.exposure_s,
        exit_runback_mass_kg_per_m: runback_mass_rate_per_span * cond.exposure_s,
        mass_conservation_err_pct: mass_err_pct,
        max_energy_residual_pct: max_e_res,
    }
}

/// Computes local convective heat-transfer coefficient `h_c [W/(m^2 K)]` along an airfoil or
/// nacelle leading edge using Frössling stagnation theory (`Nu_D = 1.14 Re_D^0.5 Pr^0.4` based on
/// freestream `u_inf_ms` and leading-edge diameter `D = 2 * r_le_m`), smoothly blending into a
/// laminar boundary layer (`u_edge_ms`) and tripping to a turbulent boundary layer via the NASA
/// LEWICE roughness Reynolds criterion (`Re_k = u_e * k_s / nu >= 600`) or natural transition
/// (`Re_s >= 3.5e5`).
#[must_use]
#[allow(clippy::too_many_arguments)]
pub fn airfoil_convective_hc_w_m2k(
    s_m: f64,
    r_le_m: f64,
    u_inf_ms: f64,
    u_edge_ms: f64,
    rho_air: f64,
    mu_air: f64,
    k_air: f64,
    pr: f64,
    roughness_k_m: f64,
) -> f64 {
    let s = s_m.max(0.0);
    let d_le = 2.0 * r_le_m.max(1.0e-4);
    let u_inf = u_inf_ms.max(0.5);
    let u_e = u_edge_ms.max(0.25 * u_inf);
    let rho = rho_air.max(0.05);
    let nu = mu_air.max(1.0e-9) / rho;
    let k_f = k_air.max(1.0e-4);
    let pr_clamped = pr.clamp(0.5, 2.0);

    // 1. Exact Frössling stagnation-line cylinder correlation (Nu_D = 1.14 Re_D^0.5 Pr^0.4 using U_inf)
    let re_d = u_inf * d_le / nu;
    let h_stag = 1.14 * re_d.sqrt() * pr_clamped.powf(0.4) * k_f / d_le;
    if s <= 1.0e-6 {
        return h_stag;
    }

    // 2. Smooth harmonic blend from Frössling stagnation into laminar favorable-gradient BL
    //    (Falkner-Skan / Smith-Spalding nose factor ~0.48 vs zero-gradient Blasius 0.332)
    let re_s = (u_e * s / nu).max(10.0);
    let h_lam_bl = 0.45 * re_s.sqrt() * pr_clamped.cbrt() * k_f / s;
    let h_lam = (h_stag.powi(-2) + h_lam_bl.powi(-2)).powf(-0.5);

    // 3. Turbulent boundary layer (smooth Chilton-Colburn + Kays-Crawford roughness augmentation)
    let st_smooth = 0.0296 * re_s.max(1.0e3).powf(-0.2) * pr_clamped.powf(-2.0 / 3.0);
    let rough_boost = if roughness_k_m > 1.0e-5 {
        let re_k = u_e * roughness_k_m / nu;
        // Kays-Crawford / LEWICE rough-wall Stanton enhancement only activates once roughness
        // protrudes past the viscous sublayer (Re_k > 70; smooth thin water films stay ~1.0)
        if re_k > 70.0 {
            (1.0 + 0.14 * ((re_k - 70.0) / 150.0).ln_1p()).clamp(1.0, 1.85)
        } else {
            1.0
        }
    } else {
        1.0
    };
    let h_turb = (st_smooth * rough_boost * rho * CP_AIR_J_KGK * u_e).min(h_stag * 1.45);

    // 4. Transition criterion: roughness-tripped (NASA LEWICE Re_k >= 600 past stagnation shoulder)
    //    or natural/film-disturbed smooth-skin transition (Re_s >= 3.5e5 on wet heated airfoil)
    let s_tr_nat = 3.5e5 * nu / u_e;
    let s_tr_rough = if roughness_k_m > 1.0e-6 {
        let re_k = u_e * roughness_k_m / nu;
        if re_k >= 600.0 {
            (0.45 * r_le_m).max(0.006)
        } else {
            let ratio = (600.0 / re_k.max(1.0)).min(1.0);
            s_tr_nat * ratio.powf(0.75)
        }
    } else {
        s_tr_nat
    };
    let s_tr = s_tr_nat.min(s_tr_rough).max(0.003);
    let w_tr = ((s - 0.8 * s_tr) / (0.6 * s_tr).max(1.0e-4)).clamp(0.0, 1.0);
    let w_smooth = w_tr * w_tr * (3.0 - 2.0 * w_tr);
    (1.0 - w_smooth) * h_lam + w_smooth * h_turb
}

/// Evaluates one contiguous heated zone under a scaled physical anti-icing heat-flux distribution
/// `q_i = max(q_rw_min_i, q_scale * w_i)` (with realistic nose-biased heater zoning
/// `w_i = 0.55 + 0.90 * (beta_i / beta_max)` matching Al-Khalil / piccolo-tube heated pads),
/// allowing liquid water from stagnation to run back and evaporate cleanly across the entire
/// heated zone without unphysical stagnation flux spikes.
/// Returns `(exit_runback_rate_kg_per_m_s, panel_results)`.
fn eval_evaporative_heated_block(
    block: &[SurfacePanelInput],
    cond: &IcingConditions,
    e_inf: f64,
    runback_in_span0: f64,
    t_in0: f64,
    q_scale_w_m2: f64,
) -> (f64, Vec<PanelIcingResult>) {
    let beta_max = block
        .iter()
        .map(|p| p.beta.max(0.0))
        .fold(0.0_f64, f64::max);
    let mut runback_span = runback_in_span0;
    let mut t_rb = t_in0;
    let mut out = Vec::with_capacity(block.len());
    let t_min_wet = T_FREEZE_K + 1.0;

    for p in block {
        let ds = p.ds_m.max(1.0e-6);
        let m_in = runback_span / ds;
        let m_imp = cond.lwc_kg_m3.max(0.0) * cond.u_inf_ms.max(0.0) * p.beta.max(0.0);
        let m_tot = m_imp + m_in;
        let mut p_eff = *p;
        if m_tot <= 1.0e-12 {
            // Surface already bone-dry aft of dryout within the heated zone
            p_eff.q_anti_ice_w_m2 = 0.0;
        } else {
            let h_c = p.h_c_w_m2k.max(1.0);
            let hm_coeff = (h_c / (CP_AIR_J_KGK * LEWIS_23)) * 0.622 / cond.p_inf_pa.max(1000.0);
            let q_aero = h_c * p.recovery_factor * p.u_edge_ms.powi(2) / (2.0 * CP_AIR_J_KGK)
                + 0.5 * m_imp * cond.u_inf_ms.powi(2);
            // Minimum flux to stay ice-free (running-wet floor at +1 C)
            let me_min = (hm_coeff * (sat_vapor_pressure_pa(t_min_wet) - e_inf)).clamp(0.0, m_tot);
            let q_rw_floor = (h_c * (t_min_wet - cond.t_inf_k)
                + me_min * L_EVAP_J_KG
                + m_imp * CP_WATER_J_KGK * (t_min_wet - cond.t_inf_k)
                - m_in * CP_WATER_J_KGK * (t_rb - t_min_wet)
                - q_aero)
                .max(0.0);
            // Balanced evaporative flux weighting (gentle 1.15x nose bias vs 0.85x aft evaporation apron):
            // keeps stagnation cool where h_c is highest and lets the aft heated zone dry out the runback film!
            let w_i = if beta_max > 1.0e-9 {
                0.85 + 0.30 * (p.beta.max(0.0) / beta_max)
            } else {
                1.0
            };
            // Never exceed exact local dryout flux on this panel (prevents wasting heat past dryout)
            let e_dry = e_inf + m_tot / hm_coeff.max(1.0e-15);
            let mut t_lo = T_FREEZE_K;
            let mut t_hi = 420.0_f64;
            for _ in 0..32 {
                let mid = 0.5 * (t_lo + t_hi);
                if sat_vapor_pressure_pa(mid) < e_dry {
                    t_lo = mid;
                } else {
                    t_hi = mid;
                }
            }
            let q_dry_cap = (h_c * (t_hi - cond.t_inf_k)
                + m_tot * L_EVAP_J_KG
                + m_imp * CP_WATER_J_KGK * (t_hi - cond.t_inf_k)
                - m_in * CP_WATER_J_KGK * (t_rb - t_hi)
                - q_aero)
                .max(q_rw_floor);

            p_eff.q_anti_ice_w_m2 = (q_scale_w_m2 * w_i).clamp(q_rw_floor, q_dry_cap);
        }
        let res = solve_messinger_panel(&p_eff, cond, m_in, t_rb);
        runback_span = res.m_runback_out_kg_m2s * ds;
        t_rb = res.t_surface_k;
        out.push(res);
    }
    (runback_span, out)
}

/// Designs an Ice Protection System (IPS) over `panels` (`panel.heated_zone == true` marks heated pads),
/// solving exact minimum `q_anti_ice(s)` `[W/m^2]` and total power `[kW/m span]` for `RunningWet`
/// or zone-integrated `FullyEvaporative` (water film evaporates completely by the exit of each
/// contiguous heated zone, matching NASA ANTICE / Al-Khalil wind-tunnel evaporative physics without
/// artificial per-panel stagnation flux spikes), and marching aft unheated panels to flag any
/// **runback / barrier ice**!
/// If `skin_r_th_m2k_w` (e.g. `t_skin / k_skin + 1 / h_bleed`) is supplied, also computes the
/// required hot-air bleed temperature `T_bleed [K]`.
#[must_use]
pub fn design_anti_icing_ips(
    panels: &[SurfacePanelInput],
    cond: &IcingConditions,
    mode: IpsMode,
    skin_r_th_m2k_w: Option<f64>,
) -> IpsDesignResult {
    let e_inf = cond.relative_humidity.clamp(0.0, 1.0) * sat_vapor_pressure_pa(cond.t_inf_k);
    let mut results = Vec::with_capacity(panels.len());
    let mut runback_rate_span = 0.0_f64;
    let mut t_runback = T_FREEZE_K;
    let mut heated_runback_active = false;
    let mut power_w_per_m = 0.0_f64;
    let mut peak_flux = 0.0_f64;
    let mut max_runback_ice_m = 0.0_f64;
    let mut peak_bleed_k = 0.0_f64;

    let mut idx = 0usize;
    while idx < panels.len() {
        // Zone-integrated FullyEvaporative solver for each contiguous heated block `[idx..end]`
        if mode == IpsMode::FullyEvaporative && panels[idx].heated_zone {
            let start = idx;
            while idx < panels.len() && panels[idx].heated_zone {
                idx += 1;
            }
            let block = &panels[start..idx];
            let block_water: f64 = runback_rate_span
                + block
                    .iter()
                    .map(|p| {
                        cond.lwc_kg_m3.max(0.0)
                            * cond.u_inf_ms.max(0.0)
                            * p.beta.max(0.0)
                            * p.ds_m.max(1.0e-6)
                    })
                    .sum::<f64>();

            let block_results = if block_water <= 1.0e-12 {
                let (_, res) = eval_evaporative_heated_block(
                    block,
                    cond,
                    e_inf,
                    runback_rate_span,
                    t_runback,
                    0.0,
                );
                res
            } else {
                // Bisect minimum nominal heat flux scale q_scale [W/m^2] so that liquid runback
                // exiting the heated zone is strictly zero (100% evaporation over the heated zone).
                let mut lo = 0.0_f64;
                let mut hi = 20_000.0_f64;
                // Expand upper bound dynamically if severe icing requires higher flux
                for _ in 0..14 {
                    let (exit_rb, _) = eval_evaporative_heated_block(
                        block,
                        cond,
                        e_inf,
                        runback_rate_span,
                        t_runback,
                        hi,
                    );
                    if exit_rb <= 1.0e-11 {
                        break;
                    }
                    hi *= 2.0;
                }
                for _ in 0..48 {
                    let mid = 0.5 * (lo + hi);
                    let (exit_rb, _) = eval_evaporative_heated_block(
                        block,
                        cond,
                        e_inf,
                        runback_rate_span,
                        t_runback,
                        mid,
                    );
                    if exit_rb > 1.0e-11 {
                        lo = mid;
                    } else {
                        hi = mid;
                    }
                }
                let (_, res) = eval_evaporative_heated_block(
                    block,
                    cond,
                    e_inf,
                    runback_rate_span,
                    t_runback,
                    hi,
                );
                res
            };

            for (p, res) in block.iter().zip(block_results) {
                let ds = p.ds_m.max(1.0e-6);
                power_w_per_m += res.q_anti_ice_w_m2 * ds;
                peak_flux = peak_flux.max(res.q_anti_ice_w_m2);
                if let Some(r_th) = skin_r_th_m2k_w {
                    peak_bleed_k = peak_bleed_k.max(res.t_surface_k + res.q_anti_ice_w_m2 * r_th);
                }
                runback_rate_span = res.m_runback_out_kg_m2s * ds;
                t_runback = res.t_surface_k;
                heated_runback_active = runback_rate_span > 1.0e-10;
                results.push(res);
            }
            continue;
        }

        let p = &panels[idx];
        idx += 1;
        let ds = p.ds_m.max(1.0e-6);
        let m_in = runback_rate_span / ds;
        let m_imp = cond.lwc_kg_m3.max(0.0) * cond.u_inf_ms.max(0.0) * p.beta.max(0.0);
        let m_tot = m_imp + m_in;
        let h_c = p.h_c_w_m2k.max(1.0);
        let hm_coeff = (h_c / (CP_AIR_J_KGK * LEWIS_23)) * 0.622 / cond.p_inf_pa.max(1000.0);
        let q_aero = h_c * p.recovery_factor * p.u_edge_ms.powi(2) / (2.0 * CP_AIR_J_KGK)
            + 0.5 * m_imp * cond.u_inf_ms.powi(2);

        let mut p_eff = *p;
        if p.heated_zone {
            let q_req = match mode {
                IpsMode::Off => p.q_anti_ice_w_m2.max(0.0),
                IpsMode::RunningWet { target_t_min_k } => {
                    let t_tar = target_t_min_k.max(T_FREEZE_K + 0.25);
                    let me = (hm_coeff * (sat_vapor_pressure_pa(t_tar) - e_inf)).clamp(0.0, m_tot);
                    let q_need = h_c * (t_tar - cond.t_inf_k)
                        + me * L_EVAP_J_KG
                        + m_imp * CP_WATER_J_KGK * (t_tar - cond.t_inf_k)
                        - m_in * CP_WATER_J_KGK * (t_runback - t_tar)
                        - q_aero;
                    q_need.max(0.0)
                }
                IpsMode::FullyEvaporative => unreachable!(),
            };
            p_eff.q_anti_ice_w_m2 = q_req;
            power_w_per_m += q_req * ds;
            peak_flux = peak_flux.max(q_req);
        }

        let res = solve_messinger_panel(&p_eff, cond, m_in, t_runback);
        if p.heated_zone {
            if let Some(r_th) = skin_r_th_m2k_w {
                peak_bleed_k = peak_bleed_k.max(res.t_surface_k + res.q_anti_ice_w_m2 * r_th);
            }
            heated_runback_active = res.m_runback_out_kg_m2s * ds > 1.0e-10;
        } else if heated_runback_active && res.m_runback_in_kg_m2s > 1.0e-9 {
            if res.ice_thickness_m > 1.0e-5 {
                max_runback_ice_m = max_runback_ice_m.max(res.ice_thickness_m);
            }
            if res.m_runback_out_kg_m2s * ds <= 1.0e-10 {
                heated_runback_active = false;
            }
        }
        runback_rate_span = res.m_runback_out_kg_m2s * ds;
        t_runback = res.t_surface_k;
        results.push(res);
    }

    IpsDesignResult {
        mode,
        panels: results,
        required_power_kw_per_m: power_w_per_m * 1.0e-3,
        peak_flux_w_m2: peak_flux,
        has_runback_ice: max_runback_ice_m > 1.0e-5,
        max_runback_ice_mm: max_runback_ice_m * 1000.0,
        required_bleed_temp_k: skin_r_th_m2k_w.map(|_| peak_bleed_k),
    }
}

/// Solves a Messinger surface branch coupled with **1D chordwise metallic skin conduction**
/// (`q_cond(s) = d/ds(k_skin * t_skin * dT_s/ds)`, NASA ANTICE / Al-Khalil heated erosion-shield
/// physics) using an unconditionally stable implicit Thomas tridiagonal linear solver.
/// Reduces identically to [`solve_messinger_branch`] when `k_skin * t_skin <= 0`.
#[must_use]
pub fn solve_messinger_branch_coupled_skin(
    panels: &[SurfacePanelInput],
    cond: &IcingConditions,
    skin_k_w_mk: f64,
    skin_thickness_m: f64,
) -> BranchIcingResult {
    let kt = skin_k_w_mk.max(0.0) * skin_thickness_m.max(0.0);
    if panels.len() < 2 || kt <= 1.0e-9 {
        return solve_messinger_branch(panels, cond);
    }

    let n = panels.len();
    let mut cur = solve_messinger_branch(panels, cond);
    let mut t_skin: Vec<f64> = cur.panels.iter().map(|r| r.t_surface_k).collect();
    let mut eff_panels: Vec<SurfacePanelInput> = panels.to_vec();

    // Unconditionally stable implicit Thomas tridiagonal solver for chordwise skin temperature:
    //   (h_eff_i + g_l + g_r) * T_i - g_l * T_{i-1} - g_r * T_{i+1} = h_eff_i * T_messinger_i
    // where h_eff_i = h_c_i + d(q_evap)/dT is the local linearized surface film conductance.
    let mut a = vec![0.0_f64; n];
    let mut b = vec![0.0_f64; n];
    let mut c = vec![0.0_f64; n];
    let mut d = vec![0.0_f64; n];

    for _iter in 0..24 {
        // 1. Implicitly diffuse skin temperature using local linearized surface conductance
        for i in 0..n {
            let ds_i = panels[i].ds_m.max(1.0e-6);
            let h_c = panels[i].h_c_w_m2k.max(1.0);
            let t_m = cur.panels[i].t_surface_k.clamp(180.0, 500.0);
            // Effective tangent conductance including evaporation/phase-change stiffness
            let h_eff = if cur.panels[i].regime == IcingRegime::Glaze {
                h_c * 8.0 // Latent-heat pinning near 0 C during partial glaze freezing
            } else {
                let des = (sat_vapor_pressure_pa(t_m + 0.1) - sat_vapor_pressure_pa(t_m)) * 10.0;
                let hm = (h_c / (CP_AIR_J_KGK * LEWIS_23)) * 0.622 / cond.p_inf_pa.max(1000.0);
                let h_ev = if cur.panels[i].m_evap_kg_m2s > 1.0e-10
                    && cur.panels[i].m_runback_out_kg_m2s > 1.0e-10
                {
                    hm * des * L_EVAP_J_KG
                } else {
                    0.0
                };
                h_c + h_ev
            };

            let g_l = if i > 0 {
                let d_s = 0.5 * (panels[i - 1].ds_m.max(1.0e-6) + ds_i);
                kt / (ds_i * d_s)
            } else {
                0.0
            };
            let g_r = if i + 1 < n {
                let d_s = 0.5 * (ds_i + panels[i + 1].ds_m.max(1.0e-6));
                kt / (ds_i * d_s)
            } else {
                0.0
            };
            a[i] = -g_l;
            b[i] = h_eff + g_l + g_r;
            c[i] = -g_r;
            d[i] = h_eff * t_m;
        }

        // Thomas forward sweep (strictly diagonally dominant -> zero pivoting needed)
        for i in 1..n {
            let m = a[i] / b[i - 1].max(1.0e-12);
            b[i] -= m * c[i - 1];
            d[i] -= m * d[i - 1];
        }
        let mut t_new = vec![0.0_f64; n];
        t_new[n - 1] = (d[n - 1] / b[n - 1].max(1.0e-12)).clamp(180.0, 500.0);
        for i in (0..(n - 1)).rev() {
            t_new[i] = ((d[i] - c[i] * t_new[i + 1]) / b[i].max(1.0e-12)).clamp(180.0, 500.0);
        }

        let mut max_dt = 0.0_f64;
        for i in 0..n {
            let tn = 0.5 * t_skin[i] + 0.5 * t_new[i];
            max_dt = max_dt.max((tn - t_skin[i]).abs());
            t_skin[i] = tn;
        }

        // 2. Compute exact conservative lateral heat flux redistribution q_cond_i (sum q_cond_i * ds_i == 0!)
        for i in 0..n {
            let ds_i = panels[i].ds_m.max(1.0e-6);
            let f_l = if i > 0 {
                let d_s = 0.5 * (panels[i - 1].ds_m.max(1.0e-6) + ds_i);
                kt * (t_skin[i - 1] - t_skin[i]) / d_s
            } else {
                0.0
            };
            let f_r = if i + 1 < n {
                let d_s = 0.5 * (ds_i + panels[i + 1].ds_m.max(1.0e-6));
                kt * (t_skin[i + 1] - t_skin[i]) / d_s
            } else {
                0.0
            };
            let q_cond = (f_l + f_r) / ds_i;
            eff_panels[i].q_anti_ice_w_m2 = (panels[i].q_anti_ice_w_m2 + q_cond).max(0.0);
        }
        cur = solve_messinger_branch(&eff_panels, cond);
        if max_dt < 0.05 {
            break;
        }
    }
    cur
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
struct MessingerUniformsRaw {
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
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub struct MessingerPanelInGpu {
    pub thermo_a: [f32; 4],
    pub thermo_b: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub struct MessingerPanelOutGpu {
    pub state: [f32; 4],
    pub fluxes: [f32; 4],
}

/// GPU batch Messinger surface thermodynamics solver (`shaders/messinger_icing.wgsl`).
#[cfg_attr(target_arch = "wasm32", allow(dead_code))]
pub struct GpuMessingerSolver {
    gpu: GpuContext,
    pipeline: wgpu::ComputePipeline,
    bgl: wgpu::BindGroupLayout,
}

impl GpuMessingerSolver {
    pub fn new(gpu: GpuContext) -> Self {
        let shader = gpu
            .device
            .create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("messinger_icing.wgsl"),
                source: wgpu::ShaderSource::Wgsl(SHADER_MESSINGER.into()),
            });
        let bgl = gpu
            .device
            .create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("messinger-bgl"),
                entries: &[
                    wgpu::BindGroupLayoutEntry {
                        binding: 0,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Uniform,
                            has_dynamic_offset: false,
                            min_binding_size: std::num::NonZeroU64::new(std::mem::size_of::<
                                MessingerUniformsRaw,
                            >(
                            )
                                as u64),
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 1,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Storage { read_only: true },
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 2,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Storage { read_only: false },
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                ],
            });
        let layout = gpu
            .device
            .create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("messinger-layout"),
                bind_group_layouts: &[&bgl],
                push_constant_ranges: &[],
            });
        let pipeline = gpu
            .device
            .create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("messinger-pipeline"),
                layout: Some(&layout),
                module: &shader,
                entry_point: Some("main"),
                compilation_options: Default::default(),
                cache: None,
            });
        Self { gpu, pipeline, bgl }
    }

    /// Evaluates a batch of surface control volumes on GPU and returns `MessingerPanelOutGpu`.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn evaluate_blocking(
        &self,
        cond: &IcingConditions,
        inputs: &[MessingerPanelInGpu],
    ) -> Result<Vec<MessingerPanelOutGpu>, GpuError> {
        if inputs.is_empty() {
            return Ok(Vec::new());
        }
        let n = inputs.len() as u32;
        let u = MessingerUniformsRaw {
            n_panels: n,
            _pad0: 0,
            _pad1: 0,
            _pad2: 0,
            t_inf_k: cond.t_inf_k as f32,
            p_inf_pa: cond.p_inf_pa as f32,
            u_inf_ms: cond.u_inf_ms as f32,
            lwc_kg_m3: cond.lwc_kg_m3 as f32,
            rh_frac: cond.relative_humidity as f32,
            exposure_s: cond.exposure_s as f32,
            rho_glaze: 917.0,
            rho_rime: macklin_ice_density_kg_m3(1.0, cond.mvd_um, cond.u_inf_ms, cond.t_inf_k)
                as f32,
        };
        let u_buf = self
            .gpu
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("messinger-u"),
                contents: bytemuck::bytes_of(&u),
                usage: wgpu::BufferUsages::UNIFORM,
            });
        let in_buf = self
            .gpu
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("messinger-in"),
                contents: bytemuck::cast_slice(inputs),
                usage: wgpu::BufferUsages::STORAGE,
            });
        let out_bytes = (inputs.len() * std::mem::size_of::<MessingerPanelOutGpu>()) as u64;
        let out_buf = self.gpu.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("messinger-out"),
            size: out_bytes,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let staging = self.gpu.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("messinger-staging"),
            size: out_bytes,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let bg = self
            .gpu
            .device
            .create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("messinger-bg"),
                layout: &self.bgl,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: u_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: in_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: out_buf.as_entire_binding(),
                    },
                ],
            });
        let dispatch = dispatch_2d_for_wgs(n.div_ceil(64));
        let mut enc = self
            .gpu
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("messinger-enc"),
            });
        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("messinger-pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.pipeline);
            pass.set_bind_group(0, &bg, &[]);
            pass.dispatch_workgroups(dispatch.0, dispatch.1, 1);
        }
        enc.copy_buffer_to_buffer(&out_buf, 0, &staging, 0, out_bytes);
        self.gpu.queue.submit(Some(enc.finish()));
        self.gpu.read_buffer_blocking(&staging, inputs.len())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn messinger_glaze_vs_rime_and_ips_running_wet_vs_evaporative() {
        // 10 ordered wing leading-edge panels (first 4 heated, aft 6 unheated)
        let panels: Vec<SurfacePanelInput> = (0..10)
            .map(|i| {
                let s = (i as f64) * 0.015;
                let beta = if i < 4 {
                    0.75 * (1.0 - (i as f64) / 4.2)
                } else {
                    0.0
                };
                SurfacePanelInput {
                    s_m: s,
                    ds_m: 0.015,
                    beta,
                    h_c_w_m2k: 320.0 - 15.0 * (i as f64),
                    u_edge_ms: 67.0,
                    recovery_factor: 0.85,
                    q_anti_ice_w_m2: 0.0,
                    heated_zone: i < 4,
                }
            })
            .collect();

        // Warm glaze condition (-4 C, high LWC 1.2 g/m^3): partial freezing 0 < n < 1 + runback!
        let glaze_cond = IcingConditions {
            t_inf_k: 269.15,
            lwc_kg_m3: 1.2e-3,
            u_inf_ms: 67.0,
            exposure_s: 360.0,
            ..Default::default()
        };
        let glaze = solve_messinger_branch(&panels, &glaze_cond);
        assert_eq!(glaze.dominant_regime, IcingRegime::Glaze);
        assert!(
            glaze.panels[0].freezing_fraction > 0.05 && glaze.panels[0].freezing_fraction < 0.95
        );
        assert!(glaze.mass_conservation_err_pct < 1.0e-9);
        assert!(glaze.max_energy_residual_pct < 1.0e-4);
        assert!(
            glaze.panels[4].ice_thickness_m > 0.0,
            "Glaze runback must freeze aft!"
        );

        // Cold rime condition (-26 C, low LWC 0.4 g/m^3): n == 1.0, zero aft runback!
        let rime_cond = IcingConditions {
            t_inf_k: 247.15,
            lwc_kg_m3: 0.4e-3,
            u_inf_ms: 67.0,
            exposure_s: 360.0,
            ..Default::default()
        };
        let rime = solve_messinger_branch(&panels, &rime_cond);
        assert_eq!(rime.dominant_regime, IcingRegime::Rime);
        assert!((rime.panels[0].freezing_fraction - 1.0).abs() < 1.0e-9);
        assert_eq!(rime.panels[4].ice_thickness_m, 0.0);
        assert!(rime.panels[0].rho_ice_kg_m3 < 880.0);
        assert!(rime.mass_conservation_err_pct < 1.0e-9);

        // IPS comparison under glaze condition: Running-Wet produces barrier runback ice aft;
        // Fully Evaporative uses higher kW and completely eliminates runback ice!
        let rw = design_anti_icing_ips(
            &panels,
            &glaze_cond,
            IpsMode::RunningWet {
                target_t_min_k: 274.15,
            },
            Some(0.002),
        );
        let evap =
            design_anti_icing_ips(&panels, &glaze_cond, IpsMode::FullyEvaporative, Some(0.002));
        assert!(
            rw.has_runback_ice,
            "Running-wet must detect aft runback barrier ice!"
        );
        assert!(rw.max_runback_ice_mm > 0.5);
        assert!(
            !evap.has_runback_ice,
            "Fully evaporative must eliminate runback ice!"
        );
        assert!(evap.required_power_kw_per_m > rw.required_power_kw_per_m * 1.5);
        assert!(evap.required_bleed_temp_k.unwrap() > rw.required_bleed_temp_k.unwrap());
    }

    #[test]
    fn high_flux_evaporation_monotonic_and_coupled_skin_stable() {
        // Guard against undamped Newton 2-cycle oscillation at high anti-icing heat fluxes
        // (25..150 kW/m^2) and verify unconditional stability of implicit Thomas skin conduction.
        let r_le = 0.0145_f64;
        let u_inf = 89.4_f64;
        let cond = IcingConditions {
            t_inf_k: 251.35, // -21.8 C (NASA IRT Al-Khalil Case 67A/67B)
            p_inf_pa: 90_000.0,
            u_inf_ms: u_inf,
            lwc_kg_m3: 0.55e-3,
            mvd_um: 20.0,
            relative_humidity: 1.0,
            exposure_s: 360.0,
        };
        let rho_air = cond.p_inf_pa / (287.05 * cond.t_inf_k);
        let ds = 0.005_f64;
        let base_panels: Vec<SurfacePanelInput> = (0..24)
            .map(|i| {
                let s = (i as f64 + 0.5) * ds;
                let u_e = u_inf * (0.35 + 0.80 * (1.0 - (-s / 0.02).exp()));
                let h_c = airfoil_convective_hc_w_m2k(
                    s, r_le, u_inf, u_e, rho_air, 1.60e-5, 0.0235, 0.71, 4.0e-5,
                );
                let beta = if s < 0.040 {
                    0.60 * (1.0 - (s / 0.040).powf(1.6)).max(0.0)
                } else {
                    0.0
                };
                SurfacePanelInput {
                    s_m: s,
                    ds_m: ds,
                    beta,
                    h_c_w_m2k: h_c,
                    u_edge_ms: u_e,
                    recovery_factor: 0.87,
                    q_anti_ice_w_m2: 0.0,
                    heated_zone: s <= 0.072,
                }
            })
            .collect();

        // 1. Strictly non-decreasing evaporation fraction as uniform heater flux increases
        let mut prev_evap = 0.0_f64;
        for q_kw in [15.0_f64, 25.0, 35.0, 45.0, 60.0, 90.0, 140.0] {
            let p_q: Vec<SurfacePanelInput> = base_panels
                .iter()
                .map(|p| {
                    let mut c = *p;
                    if c.heated_zone {
                        c.q_anti_ice_w_m2 = q_kw * 1000.0;
                    }
                    c
                })
                .collect();
            let br = solve_messinger_branch(&p_q, &cond);
            let evap_frac = br.total_evap_mass_kg_per_m / br.total_imp_mass_kg_per_m.max(1.0e-12);
            assert!(
                evap_frac + 1.0e-6 >= prev_evap,
                "Evaporation dropped non-monotonically at q={q_kw} kW/m^2 ({evap_frac:.4} < {prev_evap:.4})"
            );
            assert!(br.max_energy_residual_pct < 0.05);
            prev_evap = evap_frac;
        }
        assert!(
            prev_evap > 0.99,
            "High heat flux must evaporate >99% of water"
        );

        // 2. Zone-integrated FullyEvaporative keeps peak flux near NASA IRT Case 67A (~46.4 kW/m^2)
        let evap = design_anti_icing_ips(&base_panels, &cond, IpsMode::FullyEvaporative, None);
        assert!(!evap.has_runback_ice);
        assert_eq!(evap.max_runback_ice_mm, 0.0);
        assert!(
            evap.peak_flux_w_m2 < 65_000.0,
            "Zone-integrated evaporative peak flux should stay realistic (<65 kW/m^2), got {:.1} kW/m^2",
            evap.peak_flux_w_m2 * 1.0e-3
        );

        // 3. Implicit Thomas 1D skin conduction remains finite & bounded even for high-k aluminum (160 W/mK)
        let p_hot: Vec<SurfacePanelInput> = base_panels
            .iter()
            .map(|p| {
                let mut c = *p;
                if c.heated_zone {
                    c.q_anti_ice_w_m2 = 40_000.0;
                }
                c
            })
            .collect();
        let coupled = solve_messinger_branch_coupled_skin(&p_hot, &cond, 160.0, 0.002);
        for r in &coupled.panels {
            assert!(
                r.t_surface_k.is_finite() && r.t_surface_k >= 180.0 && r.t_surface_k <= 500.0,
                "Coupled skin temperature diverged: {}",
                r.t_surface_k
            );
        }
    }
}
