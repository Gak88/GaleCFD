//! High-temperature fluid thermodynamics (`173 K – 1273 K`, i.e., `-100 °C .. +1000 °C`):
//! - NASA Glenn 7-coefficient polynomials (McBride, Zehe & Gordon, NASA/TP-2002-211556) for $c_p(T), h(T), \gamma(T)$
//! - Sutherland dynamic viscosity $\mu(T)$ and modified-Eucken thermal conductivity $\lambda(T)$ for gases
//! - Smooth NIST/VFT correlations for liquids (`Water`, `WaterGlycol50`, `DielectricOil`)
//! - Exact thermal diffusivity $\alpha(T)$, Prandtl number $Pr(T)$, thermal expansion $\beta(T)$, and ideal-gas $\rho(T, p_0)$

use galecfd_fluids::FluidPreset;

/// Minimum supported physical temperature `[K]` (`-100.15 °C`).
pub const T_MIN_K: f64 = 173.0;
/// Maximum supported physical temperature `[K]` (`+999.85 °C`).
pub const T_MAX_K: f64 = 1273.0;
/// Universal molar gas constant `[J/(mol·K)]`.
pub const R_UNIVERSAL: f64 = 8.314_462_618;
/// Stefan–Boltzmann constant `[W/(m²·K⁴)]`.
pub const STEFAN_BOLTZMANN: f64 = 5.670_374_419e-8;

/// Complete thermodynamic & transport state of a fluid evaluated at `(T [K], p0 [Pa])`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ThermoState {
    pub temperature_k: f64,
    pub pressure_pa: f64,
    pub density_kg_m3: f64,
    pub cp_j_kg_k: f64,
    pub enthalpy_j_kg: f64,
    pub gamma: f64,
    pub r_specific_j_kg_k: f64,
    pub mu_pa_s: f64,
    pub nu_m2_s: f64,
    pub k_w_m_k: f64,
    pub alpha_m2_s: f64,
    pub prandtl: f64,
    pub beta_1_k: f64,
    pub is_liquid: bool,
}

/// 7-coefficient NASA Glenn polynomial `(a1..a7)` for `Cp/R` and `H/(R*T)` over a temperature band:
/// `Cp(T)/R = a1*T^-2 + a2*T^-1 + a3 + a4*T + a5*T^2 + a6*T^3 + a7*T^4`
/// Using the classic NASA 5-term standard polynomial (`a1..a5`) for `[200..1000 K]` and `[1000..6000 K]`:
/// `Cp(T)/R = a1 + a2*T + a3*T^2 + a4*T^3 + a5*T^4`
/// `H(T)/(R*T) = a1 + a2*T/2 + a3*T^2/3 + a4*T^3/4 + a5*T^4/5 + a6/T`
#[derive(Clone, Copy, Debug)]
struct NasaPoly5 {
    low: [f64; 6],  // 173..1000 K (a1..a6)
    high: [f64; 6], // 1000..1500 K (a1..a6)
    molar_mass_kg_mol: f64,
}

impl NasaPoly5 {
    #[inline]
    fn cp_over_r(&self, t: f64) -> f64 {
        let c = if t < 1000.0 { &self.low } else { &self.high };
        c[0] + t * (c[1] + t * (c[2] + t * (c[3] + t * c[4])))
    }

    /// Sensible enthalpy referenced to `298.15 K`: `h(T) - h(298.15 K)` `[J/kg]`.
    #[inline]
    fn sensible_enthalpy_j_kg(&self, t: f64) -> f64 {
        let eval_raw = |tk: f64| -> f64 {
            let c = if tk < 1000.0 { &self.low } else { &self.high };
            let r_s = R_UNIVERSAL / self.molar_mass_kg_mol;
            r_s * tk
                * (c[0]
                    + tk * (c[1] * 0.5
                        + tk * (c[2] / 3.0 + tk * (c[3] * 0.25 + tk * (c[4] * 0.2))))
                    + c[5] / tk)
        };
        // Stitch at 1000 K for strict C0 enthalpy continuity
        let h_ref = eval_raw(298.15);
        if t < 1000.0 {
            eval_raw(t) - h_ref
        } else {
            let low_1000 = {
                let c = &self.low;
                let r_s = R_UNIVERSAL / self.molar_mass_kg_mol;
                r_s * 1000.0
                    * (c[0]
                        + 1000.0
                            * (c[1] * 0.5
                                + 1000.0
                                    * (c[2] / 3.0
                                        + 1000.0 * (c[3] * 0.25 + 1000.0 * (c[4] * 0.2))))
                        + c[5] / 1000.0)
            };
            let high_1000 = eval_raw(1000.0);
            (eval_raw(t) - high_1000) + (low_1000 - h_ref)
        }
    }
}

// NASA/TP-2002-211556 / Burcat standard 5-term NASA polynomials (`[200-1000 K]` & `[1000-6000 K]`).
const NASA_N2: NasaPoly5 = NasaPoly5 {
    low: [
        3.531_005_28,
        -1.236_609_88e-4,
        -5.029_994_33e-7,
        2.435_306_12e-9,
        -1.408_812_35e-12,
        -1.046_976_28e3,
    ],
    high: [
        2.952_576_37,
        1.396_900_40e-3,
        -4.926_316_03e-7,
        7.860_101_95e-11,
        -4.607_552_04e-15,
        -9.239_486_88e2,
    ],
    molar_mass_kg_mol: 0.028_013_4,
};

const NASA_O2: NasaPoly5 = NasaPoly5 {
    low: [
        3.782_456_36,
        -2.996_734_16e-3,
        9.847_302_01e-6,
        -9.681_295_09e-9,
        3.243_728_37e-12,
        -1.063_943_56e3,
    ],
    high: [
        3.660_960_65,
        6.563_658_11e-4,
        -1.411_496_27e-7,
        2.057_979_35e-11,
        -1.299_134_36e-15,
        -1.215_977_18e3,
    ],
    molar_mass_kg_mol: 0.031_998_8,
};

const NASA_AR: NasaPoly5 = NasaPoly5 {
    low: [2.5, 0.0, 0.0, 0.0, 0.0, -7.453_75e2],
    high: [2.5, 0.0, 0.0, 0.0, 0.0, -7.453_75e2],
    molar_mass_kg_mol: 0.039_948,
};

const NASA_HE: NasaPoly5 = NasaPoly5 {
    low: [2.5, 0.0, 0.0, 0.0, 0.0, -7.453_75e2],
    high: [2.5, 0.0, 0.0, 0.0, 0.0, -7.453_75e2],
    molar_mass_kg_mol: 0.004_002_602,
};

const NASA_CO2: NasaPoly5 = NasaPoly5 {
    low: [
        2.356_773_52,
        8.984_596_77e-3,
        -7.123_562_69e-6,
        2.459_190_22e-9,
        -1.436_995_48e-13,
        -4.837_196_97e4,
    ],
    high: [
        4.636_594_93,
        2.741_319_91e-3,
        -9.958_285_31e-7,
        1.603_730_11e-10,
        -9.161_034_68e-15,
        -4.902_493_40e4,
    ],
    molar_mass_kg_mol: 0.044_009_5,
};

const NASA_CH4: NasaPoly5 = NasaPoly5 {
    low: [
        5.149_876_13,
        -1.367_097_88e-2,
        4.918_005_99e-5,
        -4.847_430_26e-8,
        1.666_939_56e-11,
        -1.024_664_76e4,
    ],
    high: [
        1.635_526_43,
        1.008_427_95e-2,
        -3.369_162_54e-6,
        5.349_586_67e-10,
        -3.155_188_33e-14,
        -1.000_594_55e4,
    ],
    molar_mass_kg_mol: 0.016_042_5,
};

/// Sutherland dynamic viscosity law: `mu(T) = mu0 * (T / T0)^(3/2) * (T0 + S) / (T + S)`.
#[inline]
#[must_use]
pub fn sutherland_mu(t_k: f64, mu0: f64, t0: f64, s_k: f64) -> f64 {
    let t = t_k.clamp(T_MIN_K, T_MAX_K);
    mu0 * (t / t0).powf(1.5) * (t0 + s_k) / (t + s_k)
}

/// Evaluates dry air specific heat `cp(T)` `[J/(kg·K)]` from NASA Glenn mixture (`78.084% N2, 20.946% O2, 0.934% Ar, 0.036% CO2`).
#[must_use]
pub fn air_cp_enthalpy(t_k: f64) -> (f64, f64, f64) {
    let t = t_k.clamp(T_MIN_K, T_MAX_K);
    let specs: [(f64, &NasaPoly5); 4] = [
        (0.780_84, &NASA_N2),
        (0.209_46, &NASA_O2),
        (0.009_34, &NASA_AR),
        (0.000_36, &NASA_CO2),
    ];
    let mut m_mix = 0.0_f64;
    let mut cp_molar = 0.0_f64;
    for &(y, p) in &specs {
        m_mix += y * p.molar_mass_kg_mol;
        cp_molar += y * p.cp_over_r(t) * R_UNIVERSAL;
    }
    let mut h_mass = 0.0_f64;
    for &(y, p) in &specs {
        let w = (y * p.molar_mass_kg_mol) / m_mix;
        h_mass += w * p.sensible_enthalpy_j_kg(t);
    }
    let r_s = R_UNIVERSAL / m_mix;
    let cp = cp_molar / m_mix;
    (cp, h_mass, r_s)
}

/// Evaluates complete fluid thermophysical properties at `(preset, T_K, p0_Pa)` across `173..1273 K`.
#[must_use]
pub fn evaluate_thermo(preset: FluidPreset, t_k_in: f64, pressure_pa_in: f64) -> ThermoState {
    let t = if t_k_in.is_finite() {
        t_k_in.clamp(T_MIN_K, T_MAX_K)
    } else {
        293.15
    };
    let p0 = if pressure_pa_in.is_finite() && pressure_pa_in > 1.0 {
        pressure_pa_in
    } else {
        101_325.0
    };

    match preset {
        FluidPreset::AirAtmosphere | FluidPreset::Custom => {
            let (cp, h, r_s) = air_cp_enthalpy(t);
            let gamma = (cp / (cp - r_s)).clamp(1.05, 1.67);
            let rho = p0 / (r_s * t);
            let mu = sutherland_mu(t, 1.716e-5, 273.15, 110.4);
            // Sutherland thermal conductivity for air (White, Viscous Fluid Flow: k0=0.0241, T0=273.15, S=194 K)
            let k = 0.024_1 * (t / 273.15).powf(1.5) * (273.15 + 194.0) / (t + 194.0);
            let nu = mu / rho;
            let alpha = k / (rho * cp);
            let pr = mu * cp / k;
            ThermoState {
                temperature_k: t,
                pressure_pa: p0,
                density_kg_m3: rho,
                cp_j_kg_k: cp,
                enthalpy_j_kg: h,
                gamma,
                r_specific_j_kg_k: r_s,
                mu_pa_s: mu,
                nu_m2_s: nu,
                k_w_m_k: k,
                alpha_m2_s: alpha,
                prandtl: pr,
                beta_1_k: 1.0 / t,
                is_liquid: false,
            }
        }
        FluidPreset::Helium => {
            let r_s = R_UNIVERSAL / NASA_HE.molar_mass_kg_mol;
            let cp = NASA_HE.cp_over_r(t) * r_s;
            let h = NASA_HE.sensible_enthalpy_j_kg(t);
            let gamma = cp / (cp - r_s);
            let rho = p0 / (r_s * t);
            let mu = sutherland_mu(t, 1.865e-5, 273.15, 79.4);
            // Monatomic gas exact Chapman-Enskog relation: k = (15/4) * R_s * mu
            let k = 3.75 * r_s * mu;
            let nu = mu / rho;
            let alpha = k / (rho * cp);
            let pr = mu * cp / k;
            ThermoState {
                temperature_k: t,
                pressure_pa: p0,
                density_kg_m3: rho,
                cp_j_kg_k: cp,
                enthalpy_j_kg: h,
                gamma,
                r_specific_j_kg_k: r_s,
                mu_pa_s: mu,
                nu_m2_s: nu,
                k_w_m_k: k,
                alpha_m2_s: alpha,
                prandtl: pr,
                beta_1_k: 1.0 / t,
                is_liquid: false,
            }
        }
        FluidPreset::Argon => {
            let r_s = R_UNIVERSAL / NASA_AR.molar_mass_kg_mol;
            let cp = NASA_AR.cp_over_r(t) * r_s;
            let h = NASA_AR.sensible_enthalpy_j_kg(t);
            let gamma = cp / (cp - r_s);
            let rho = p0 / (r_s * t);
            let mu = sutherland_mu(t, 2.125e-5, 273.15, 144.4);
            let k = 3.75 * r_s * mu;
            let nu = mu / rho;
            let alpha = k / (rho * cp);
            let pr = mu * cp / k;
            ThermoState {
                temperature_k: t,
                pressure_pa: p0,
                density_kg_m3: rho,
                cp_j_kg_k: cp,
                enthalpy_j_kg: h,
                gamma,
                r_specific_j_kg_k: r_s,
                mu_pa_s: mu,
                nu_m2_s: nu,
                k_w_m_k: k,
                alpha_m2_s: alpha,
                prandtl: pr,
                beta_1_k: 1.0 / t,
                is_liquid: false,
            }
        }
        FluidPreset::MarsCo2 => {
            let r_s = R_UNIVERSAL / NASA_CO2.molar_mass_kg_mol;
            let cp = NASA_CO2.cp_over_r(t) * r_s;
            let h = NASA_CO2.sensible_enthalpy_j_kg(t);
            let gamma = (cp / (cp - r_s)).clamp(1.05, 1.67);
            let rho = p0 / (r_s * t);
            let mu = sutherland_mu(t, 1.370e-5, 273.15, 222.0);
            // Modified Eucken relation for polyatomic gas: k = mu * (1.32 * cv + 1.77 * R_s)
            let cv = cp - r_s;
            let k = mu * (1.32 * cv + 1.77 * r_s);
            let nu = mu / rho;
            let alpha = k / (rho * cp);
            let pr = mu * cp / k;
            ThermoState {
                temperature_k: t,
                pressure_pa: p0,
                density_kg_m3: rho,
                cp_j_kg_k: cp,
                enthalpy_j_kg: h,
                gamma,
                r_specific_j_kg_k: r_s,
                mu_pa_s: mu,
                nu_m2_s: nu,
                k_w_m_k: k,
                alpha_m2_s: alpha,
                prandtl: pr,
                beta_1_k: 1.0 / t,
                is_liquid: false,
            }
        }
        FluidPreset::Methane => {
            let r_s = R_UNIVERSAL / NASA_CH4.molar_mass_kg_mol;
            let cp = NASA_CH4.cp_over_r(t) * r_s;
            let h = NASA_CH4.sensible_enthalpy_j_kg(t);
            let gamma = (cp / (cp - r_s)).clamp(1.05, 1.67);
            let rho = p0 / (r_s * t);
            let mu = sutherland_mu(t, 1.024e-5, 273.15, 169.0);
            let cv = cp - r_s;
            let k = mu * (1.32 * cv + 1.77 * r_s);
            let nu = mu / rho;
            let alpha = k / (rho * cp);
            let pr = mu * cp / k;
            ThermoState {
                temperature_k: t,
                pressure_pa: p0,
                density_kg_m3: rho,
                cp_j_kg_k: cp,
                enthalpy_j_kg: h,
                gamma,
                r_specific_j_kg_k: r_s,
                mu_pa_s: mu,
                nu_m2_s: nu,
                k_w_m_k: k,
                alpha_m2_s: alpha,
                prandtl: pr,
                beta_1_k: 1.0 / t,
                is_liquid: false,
            }
        }
        FluidPreset::Water => {
            // Liquid water correlations over 0..100 °C (smoothly clamped to liquid band 273.15..373.15 K)
            let tl = t.clamp(273.15, 373.15);
            let tc = tl - 273.15;
            // Tanaka et al. (2001) density correlation [kg/m³]
            let rho = 999.974_95
                * (1.0
                    - (tc - 3.983_035).powi(2) * (tc + 301.797) / (522_528.9 * (tc + 69.348_81)));
            // Numerical derivative for exact thermal expansion beta = -(1/rho) d(rho)/dT
            let dt = 0.05;
            let tc_p = (tc + dt).min(100.0);
            let tc_m = (tc - dt).max(0.0);
            let rho_fn = |c: f64| {
                999.974_95
                    * (1.0
                        - (c - 3.983_035).powi(2) * (c + 301.797) / (522_528.9 * (c + 69.348_81)))
            };
            let beta = -((rho_fn(tc_p) - rho_fn(tc_m)) / (tc_p - tc_m).max(1e-6)) / rho;
            // Vogel-Fulcher-Tammann viscosity [Pa·s]
            let mu = 2.414e-5 * 10.0_f64.powf(247.8 / (tl - 140.0));
            // NIST liquid water thermal conductivity [W/(m·K)]
            let k = -0.869_08 + 0.008_948_8 * tl - 1.583_66e-5 * tl * tl + 7.975_43e-9 * tl.powi(3);
            let cp = 4217.4 - 3.720_28 * tc + 0.141_285 * tc.powi(2) - 2.654_38e-3 * tc.powi(3)
                + 2.093_23e-5 * tc.powi(4);
            let h = cp * (tl - 298.15);
            let nu = mu / rho;
            let alpha = k / (rho * cp);
            let pr = mu * cp / k;
            ThermoState {
                temperature_k: t,
                pressure_pa: p0,
                density_kg_m3: rho,
                cp_j_kg_k: cp,
                enthalpy_j_kg: h,
                gamma: 1.01,
                r_specific_j_kg_k: 461.52,
                mu_pa_s: mu,
                nu_m2_s: nu,
                k_w_m_k: k,
                alpha_m2_s: alpha,
                prandtl: pr,
                beta_1_k: beta,
                is_liquid: true,
            }
        }
        FluidPreset::WaterGlycol50 => {
            let tl = t.clamp(238.15, 383.15);
            let tc = tl - 273.15;
            let rho = (1082.0 - 0.52 * tc - 0.0016 * tc * tc).clamp(950.0, 1120.0);
            let mu = (2.25e-5 * (745.0 / (tl - 149.0)).exp()).clamp(3.0e-4, 0.25);
            let k = (0.375 + 0.000_55 * tc).clamp(0.30, 0.48);
            let cp = (3280.0 + 3.6 * tc).clamp(2900.0, 3800.0);
            let beta = (0.52 + 0.0032 * tc) / rho;
            let nu = mu / rho;
            let alpha = k / (rho * cp);
            let pr = mu * cp / k;
            ThermoState {
                temperature_k: t,
                pressure_pa: p0,
                density_kg_m3: rho,
                cp_j_kg_k: cp,
                enthalpy_j_kg: cp * (tl - 298.15),
                gamma: 1.02,
                r_specific_j_kg_k: 200.0,
                mu_pa_s: mu,
                nu_m2_s: nu,
                k_w_m_k: k,
                alpha_m2_s: alpha,
                prandtl: pr,
                beta_1_k: beta,
                is_liquid: true,
            }
        }
        FluidPreset::DielectricOil => {
            let tl = t.clamp(253.15, 453.15);
            let tc = tl - 273.15;
            let rho = (890.0 - 0.65 * tc).clamp(720.0, 940.0);
            let mu = (1.5e-5 * (1050.0 / (tl - 145.0)).exp()).clamp(5.0e-4, 0.5);
            let k = (0.138 - 0.000_08 * tc).clamp(0.10, 0.16);
            let cp = (1820.0 + 3.4 * tc).clamp(1650.0, 2600.0);
            let beta = 0.65 / rho;
            let nu = mu / rho;
            let alpha = k / (rho * cp);
            let pr = mu * cp / k;
            ThermoState {
                temperature_k: t,
                pressure_pa: p0,
                density_kg_m3: rho,
                cp_j_kg_k: cp,
                enthalpy_j_kg: cp * (tl - 298.15),
                gamma: 1.05,
                r_specific_j_kg_k: 100.0,
                mu_pa_s: mu,
                nu_m2_s: nu,
                k_w_m_k: k,
                alpha_m2_s: alpha,
                prandtl: pr,
                beta_1_k: beta,
                is_liquid: true,
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nasa_glenn_air_matches_nist_from_173k_to_1273k() {
        let s300 = evaluate_thermo(FluidPreset::AirAtmosphere, 300.0, 101_325.0);
        // NIST Air at 300 K, 1 atm: cp=1005.0, gamma=1.400, rho=1.177, mu=1.846e-5, k=0.0262, Pr=0.707
        assert!(
            (s300.cp_j_kg_k - 1005.0).abs() < 4.0,
            "cp300={}",
            s300.cp_j_kg_k
        );
        assert!(
            (s300.gamma - 1.400).abs() < 0.003,
            "gamma300={}",
            s300.gamma
        );
        assert!(
            (s300.density_kg_m3 - 1.177).abs() < 0.01,
            "rho300={}",
            s300.density_kg_m3
        );
        assert!(
            (s300.mu_pa_s - 1.846e-5).abs() / 1.846e-5 < 0.015,
            "mu300={}",
            s300.mu_pa_s
        );
        assert!(
            (s300.k_w_m_k - 0.0262).abs() / 0.0262 < 0.02,
            "k300={}",
            s300.k_w_m_k
        );
        assert!(
            (s300.prandtl - 0.707).abs() < 0.02,
            "pr300={}",
            s300.prandtl
        );

        // High-temperature air at 1000 K (727 °C): cp≈1141 J/(kg·K), gamma≈1.336, mu≈4.24e-5 Pa·s
        let s1000 = evaluate_thermo(FluidPreset::AirAtmosphere, 1000.0, 101_325.0);
        assert!(
            (s1000.cp_j_kg_k - 1141.0).abs() < 8.0,
            "cp1000={}",
            s1000.cp_j_kg_k
        );
        assert!(
            (s1000.gamma - 1.336).abs() < 0.005,
            "gamma1000={}",
            s1000.gamma
        );
        assert!(
            (s1000.mu_pa_s - 4.24e-5).abs() / 4.24e-5 < 0.03,
            "mu1000={}",
            s1000.mu_pa_s
        );

        // Continuity across 1000 K NASA knot
        let s999 = evaluate_thermo(FluidPreset::AirAtmosphere, 999.9, 101_325.0);
        let s1000p = evaluate_thermo(FluidPreset::AirAtmosphere, 1000.1, 101_325.0);
        assert!((s999.cp_j_kg_k - s1000p.cp_j_kg_k).abs() < 1.5);
        assert!((s999.enthalpy_j_kg - s1000p.enthalpy_j_kg).abs() < 300.0);

        // Ideal-gas 4x density drop from 300 K to 1200 K
        let s1200 = evaluate_thermo(FluidPreset::AirAtmosphere, 1200.0, 101_325.0);
        assert!((s300.density_kg_m3 / s1200.density_kg_m3 - 4.0).abs() < 1e-9);

        // Extreme bounds & non-finite inputs never produce NaN/Inf
        for &tk in &[T_MIN_K, T_MAX_K, -50.0, 99999.0, f64::NAN, f64::INFINITY] {
            let st = evaluate_thermo(FluidPreset::AirAtmosphere, tk, 101_325.0);
            assert!(st.density_kg_m3.is_finite() && st.density_kg_m3 > 0.0);
            assert!(st.cp_j_kg_k.is_finite() && st.cp_j_kg_k > 0.0);
            assert!(st.mu_pa_s.is_finite() && st.mu_pa_s > 0.0);
            assert!(st.k_w_m_k.is_finite() && st.k_w_m_k > 0.0);
        }
    }

    #[test]
    fn water_and_all_presets_physically_consistent() {
        let w20 = evaluate_thermo(FluidPreset::Water, 293.15, 101_325.0);
        assert!((w20.density_kg_m3 - 998.2).abs() < 0.2);
        assert!((w20.k_w_m_k - 0.598).abs() < 0.01);
        assert!((w20.prandtl - 7.0).abs() < 0.25);
        assert!(w20.beta_1_k > 1.8e-4 && w20.beta_1_k < 2.3e-4);

        // Water density anomaly near 4 °C: beta < 0 at 2 °C, beta > 0 at 10 °C
        let w2 = evaluate_thermo(FluidPreset::Water, 275.15, 101_325.0);
        let w10 = evaluate_thermo(FluidPreset::Water, 283.15, 101_325.0);
        assert!(w2.beta_1_k < 0.0 && w10.beta_1_k > 0.0);

        for preset in [
            FluidPreset::AirAtmosphere,
            FluidPreset::Helium,
            FluidPreset::Argon,
            FluidPreset::MarsCo2,
            FluidPreset::Methane,
            FluidPreset::Water,
            FluidPreset::WaterGlycol50,
            FluidPreset::DielectricOil,
        ] {
            let st = evaluate_thermo(preset, 300.0, 101_325.0);
            assert!(
                st.prandtl > 0.5 && st.prandtl < 1000.0,
                "{preset:?} pr={}",
                st.prandtl
            );
            assert!(st.alpha_m2_s > 0.0 && st.nu_m2_s > 0.0);
        }
    }
}
