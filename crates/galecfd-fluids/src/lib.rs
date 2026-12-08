//! Working fluid library (`Air`, `Water`, `Water-Glycol 50/50`, `Dielectric Oil`, `Helium`,
//! `Argon`, `Mars CO2`, `Methane`, and custom mixtures) plus dimensionless numbers (`Re`, `Ma`, `Kn`, dew point).

use galecfd_atmosphere::{
    earth_atmosphere, sutherland_air_viscosity, AtmosphereState, FlowRegime, SolarActivity,
    AIR_MOLAR_MASS_KG_KMOL, BOLTZMANN_J_K, UNIVERSAL_GAS_CONST_JKMOL_K,
};

/// Reference sea-level air density `[kg/m^3]` (ISA / GOST 4401-81).
pub const AIR_DENSITY_KG_M3: f64 = 1.225;

/// Built-in working fluid presets across aerodynamics, liquid cooling, cryogenics/gas, and Mars flight.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum FluidPreset {
    #[default]
    AirAtmosphere,
    Water,
    WaterGlycol50,
    DielectricOil,
    Helium,
    Argon,
    MarsCo2,
    Methane,
    Custom,
}

impl FluidPreset {
    pub const ALL: &'static [Self] = &[
        Self::AirAtmosphere,
        Self::Water,
        Self::WaterGlycol50,
        Self::DielectricOil,
        Self::Helium,
        Self::Argon,
        Self::MarsCo2,
        Self::Methane,
        Self::Custom,
    ];

    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::AirAtmosphere => "Air (ISA / 0–1500 km)",
            Self::Water => "Water (0–100 °C)",
            Self::WaterGlycol50 => "Water-Glycol 50/50",
            Self::DielectricOil => "Dielectric Immersion Oil",
            Self::Helium => "Helium (He)",
            Self::Argon => "Argon (Ar)",
            Self::MarsCo2 => "Mars Atmosphere (CO2)",
            Self::Methane => "Methane (CH4)",
            Self::Custom => "Custom Fluid",
        }
    }

    #[must_use]
    pub const fn code(self) -> &'static str {
        match self {
            Self::AirAtmosphere => "air",
            Self::Water => "water",
            Self::WaterGlycol50 => "water-glycol",
            Self::DielectricOil => "dielectric-oil",
            Self::Helium => "helium",
            Self::Argon => "argon",
            Self::MarsCo2 => "mars-co2",
            Self::Methane => "methane",
            Self::Custom => "custom",
        }
    }

    #[must_use]
    pub fn from_code(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "air" | "air-atmosphere" | "isa" => Some(Self::AirAtmosphere),
            "water" | "h2o" => Some(Self::Water),
            "water-glycol" | "glycol" | "coolant" | "eg50" => Some(Self::WaterGlycol50),
            "dielectric-oil" | "oil" | "dielectric" => Some(Self::DielectricOil),
            "helium" | "he" => Some(Self::Helium),
            "argon" | "ar" => Some(Self::Argon),
            "mars-co2" | "mars" | "co2" => Some(Self::MarsCo2),
            "methane" | "ch4" => Some(Self::Methane),
            "custom" => Some(Self::Custom),
            _ => None,
        }
    }
}

/// Complete thermophysical specification of the active simulation fluid.
#[derive(Clone, Debug, PartialEq)]
pub struct FluidSpec {
    pub preset: FluidPreset,
    pub name: String,
    /// Fluid mass density `rho [kg/m^3]`.
    pub density_kg_m3: f64,
    /// Dynamic viscosity `mu [Pa*s]`.
    pub dynamic_viscosity_pa_s: f64,
    /// Static temperature `T [K]`.
    pub temperature_k: f64,
    /// Reference static pressure `p [Pa]`.
    pub pressure_pa: f64,
    /// Adiabatic index `gamma = cp / cv`.
    pub gamma: f64,
    /// Acoustic speed `a [m/s]`.
    pub speed_of_sound_ms: f64,
    /// Molar mass `[kg/kmol]`.
    pub molar_mass_kg_kmol: f64,
    /// Mean free path `lambda_mfp [m]`.
    pub mean_free_path_m: f64,
    /// Earth altitude `[km]` (applicable when `preset == FluidPreset::AirAtmosphere`).
    pub altitude_km: f64,
    /// Solar activity level for `AirAtmosphere` above `86 km`.
    pub solar_activity: SolarActivity,
    /// Relative humidity `[0..100]%` for air moist diagnostics / dew point calculation.
    pub relative_humidity_pct: f64,
    /// True for incompressible liquids (water, glycol, dielectric oil, custom liquids).
    pub is_liquid: bool,
}

impl Default for FluidSpec {
    fn default() -> Self {
        Self::from_atmosphere(0.0, SolarActivity::Nominal)
    }
}

impl FluidSpec {
    /// Builds Earth atmospheric air at `altitude_km` (`0..=1500 km`) and `solar`.
    #[must_use]
    pub fn from_atmosphere(altitude_km: f64, solar: SolarActivity) -> Self {
        let atm: AtmosphereState = earth_atmosphere(altitude_km, solar);
        Self {
            preset: FluidPreset::AirAtmosphere,
            name: format!("Air ({:.1} km)", atm.altitude_km),
            density_kg_m3: atm.density_kg_m3,
            dynamic_viscosity_pa_s: atm.dynamic_viscosity_pa_s,
            temperature_k: atm.temperature_k,
            pressure_pa: atm.pressure_pa,
            gamma: atm.gamma,
            speed_of_sound_ms: atm.speed_of_sound_ms,
            molar_mass_kg_kmol: atm.molar_mass_kg_kmol,
            mean_free_path_m: atm.mean_free_path_m,
            altitude_km: atm.altitude_km,
            solar_activity: solar,
            relative_humidity_pct: 40.0,
            is_liquid: false,
        }
    }

    /// Builds a preset working fluid (with optional temperature `temp_c` for liquids/gases).
    #[must_use]
    pub fn from_preset(
        preset: FluidPreset,
        altitude_km: f64,
        solar: SolarActivity,
        temp_c: f64,
    ) -> Self {
        let t_c = if temp_c.is_finite() {
            temp_c.clamp(-100.0, 200.0)
        } else {
            20.0
        };
        let t_k = t_c + 273.15;

        match preset {
            FluidPreset::AirAtmosphere => Self::from_atmosphere(altitude_km, solar),
            FluidPreset::Water => {
                // Liquid water 0..100 °C: Kell density polynomial, Vogel viscosity, Marczak (1997) sound speed
                let tc = t_c.clamp(0.0, 100.0);
                let tk = tc + 273.15;
                let rho = 999.83952 + 16.945_176 * tc
                    - 7.987_040_1e-3 * tc * tc
                    - 46.170_461e-6 * tc.powi(3);
                let rho_den = 1.0 + 16.879_850e-3 * tc;
                let rho_clean = (rho / rho_den).clamp(950.0, 1005.0);
                // Vogel-Fulcher-Tammann fit for liquid water viscosity: mu(20 C) ~= 1.0016 mPa*s
                let mu = (2.414e-5 * 10.0_f64.powf(247.8 / (tk - 140.0))).clamp(2.5e-4, 2.5e-3);
                let speed_of_sound_ms = 1.402_387_44e3
                    + tc * (5.038_213_44
                        + tc * (-5.805_393_49e-2
                            + tc * (3.340_008_70e-4
                                + tc * (-1.478_004_17e-6 + tc * 3.146_430_91e-9))));
                Self {
                    preset,
                    name: format!("Water ({tc:.0} °C)"),
                    density_kg_m3: rho_clean,
                    dynamic_viscosity_pa_s: mu,
                    temperature_k: tk,
                    pressure_pa: 101_325.0,
                    gamma: 1.01,
                    speed_of_sound_ms,
                    molar_mass_kg_kmol: 18.015_28,
                    mean_free_path_m: 3.0e-10,
                    altitude_km: 0.0,
                    solar_activity: solar,
                    relative_humidity_pct: 100.0,
                    is_liquid: true,
                }
            }
            FluidPreset::WaterGlycol50 => {
                let tc = t_c.clamp(-35.0, 110.0);
                let tk = tc + 273.15;
                let rho = (1085.0 - 0.65 * tc).clamp(980.0, 1130.0);
                // VFT correlation fitted to Melinder (2010) / DOWTHERM SR-1 50% EG-Water (-30..+90 °C)
                let mu = (3.540_671e-5 * (693.3245 / (tk - 145.20)).exp()).clamp(3.0e-4, 0.15);
                Self {
                    preset,
                    name: format!("Water-Glycol 50/50 ({tc:.0} °C)"),
                    density_kg_m3: rho,
                    dynamic_viscosity_pa_s: mu,
                    temperature_k: tk,
                    pressure_pa: 101_325.0,
                    gamma: 1.01,
                    speed_of_sound_ms: 1680.0,
                    molar_mass_kg_kmol: 40.04,
                    mean_free_path_m: 3.5e-10,
                    altitude_km: 0.0,
                    solar_activity: solar,
                    relative_humidity_pct: 50.0,
                    is_liquid: true,
                }
            }
            FluidPreset::DielectricOil => {
                let tc = t_c.clamp(-20.0, 120.0);
                let tk = tc + 273.15;
                let rho = (854.0 - 0.70 * tc).clamp(760.0, 900.0);
                let mu = (1.2e-2 * (-0.03 * (tc - 20.0)).exp()).clamp(1.5e-3, 1.5e-1);
                Self {
                    preset,
                    name: format!("Dielectric Oil ({tc:.0} °C)"),
                    density_kg_m3: rho,
                    dynamic_viscosity_pa_s: mu,
                    temperature_k: tk,
                    pressure_pa: 101_325.0,
                    gamma: 1.02,
                    speed_of_sound_ms: 1350.0,
                    molar_mass_kg_kmol: 250.0,
                    mean_free_path_m: 5.0e-10,
                    altitude_km: 0.0,
                    solar_activity: solar,
                    relative_humidity_pct: 0.0,
                    is_liquid: true,
                }
            }
            FluidPreset::Helium => ideal_gas_spec(
                preset,
                "Helium (He)",
                4.002_602,
                5.0 / 3.0,
                t_k.max(50.0),
                101_325.0,
                1.96e-5 * (t_k / 293.15).powf(0.70),
                2.18e-10,
                solar,
            ),
            FluidPreset::Argon => ideal_gas_spec(
                preset,
                "Argon (Ar)",
                39.948,
                5.0 / 3.0,
                t_k.max(80.0),
                101_325.0,
                2.23e-5 * (t_k / 293.15).powf(0.81),
                3.42e-10,
                solar,
            ),
            FluidPreset::MarsCo2 => {
                // Thermodynamically consistent Martian CO2 surface condition matching rho = 0.020 kg/m^3 at T = 210 K
                let t_mars = 210.0_f64;
                let m_co2 = 44.01;
                let gamma = 1.29;
                let p_mars = 0.020 * (UNIVERSAL_GAS_CONST_JKMOL_K / m_co2) * t_mars;
                let mu = 1.48e-5 * (t_mars / 293.15).powf(0.79);
                ideal_gas_spec(
                    preset, "Mars CO2", m_co2, gamma, t_mars, p_mars, mu, 3.90e-10, solar,
                )
            }
            FluidPreset::Methane => ideal_gas_spec(
                preset,
                "Methane (CH4)",
                16.0425,
                1.30,
                t_k.max(115.0),
                101_325.0,
                1.10e-5 * (t_k / 293.15).powf(0.84),
                3.80e-10,
                solar,
            ),
            FluidPreset::Custom => Self::custom(
                1.225,
                sutherland_air_viscosity(288.15),
                288.15,
                101_325.0,
                1.4,
            ),
        }
    }

    /// Constructs a sanitized custom working fluid (never panics on invalid floats).
    #[must_use]
    pub fn custom(
        density_kg_m3: f64,
        dynamic_viscosity_pa_s: f64,
        temperature_k: f64,
        pressure_pa: f64,
        gamma: f64,
    ) -> Self {
        let rho = sanitize_f64(density_kg_m3, AIR_DENSITY_KG_M3, 1.0e-18, 25_000.0);
        let mu = sanitize_f64(dynamic_viscosity_pa_s, 1.8375e-5, 1.0e-10, 100.0);
        let temp_k = sanitize_f64(temperature_k, 288.15, 2.0, 5_000.0);
        let press_pa = sanitize_f64(pressure_pa, 101_325.0, 1.0e-12, 1.0e9);
        let g = sanitize_f64(gamma, 1.4, 1.001, 2.0);
        let a = (g * press_pa / rho).sqrt().clamp(1.0, 50_000.0);
        let n_m3 = (press_pa / (BOLTZMANN_J_K * temp_k)).max(1.0);
        let mfp =
            1.0 / (std::f64::consts::SQRT_2 * std::f64::consts::PI * 3.65e-10 * 3.65e-10 * n_m3);

        Self {
            preset: FluidPreset::Custom,
            name: "Custom Fluid".to_string(),
            density_kg_m3: rho,
            dynamic_viscosity_pa_s: mu,
            temperature_k: temp_k,
            pressure_pa: press_pa,
            gamma: g,
            speed_of_sound_ms: a,
            molar_mass_kg_kmol: AIR_MOLAR_MASS_KG_KMOL,
            mean_free_path_m: mfp,
            altitude_km: 0.0,
            solar_activity: SolarActivity::Nominal,
            relative_humidity_pct: 40.0,
            is_liquid: false,
        }
    }

    /// Constructs a sanitized custom working liquid (always stays in the continuum regime).
    #[must_use]
    pub fn custom_liquid(
        density_kg_m3: f64,
        dynamic_viscosity_pa_s: f64,
        temperature_k: f64,
        speed_of_sound_ms: f64,
    ) -> Self {
        let rho = sanitize_f64(density_kg_m3, 998.2, 100.0, 25_000.0);
        let mu = sanitize_f64(dynamic_viscosity_pa_s, 1.002e-3, 1.0e-6, 100.0);
        let temp_k = sanitize_f64(temperature_k, 293.15, 100.0, 2_000.0);
        let a = sanitize_f64(speed_of_sound_ms, 1482.0, 50.0, 10_000.0);
        Self {
            preset: FluidPreset::Custom,
            name: "Custom Liquid".to_string(),
            density_kg_m3: rho,
            dynamic_viscosity_pa_s: mu,
            temperature_k: temp_k,
            pressure_pa: 101_325.0,
            gamma: 1.01,
            speed_of_sound_ms: a,
            molar_mass_kg_kmol: 18.015_28,
            mean_free_path_m: 3.0e-10,
            altitude_km: 0.0,
            solar_activity: SolarActivity::Nominal,
            relative_humidity_pct: 100.0,
            is_liquid: true,
        }
    }

    #[inline]
    #[must_use]
    pub fn kinematic_viscosity_m2_s(&self) -> f64 {
        (self.dynamic_viscosity_pa_s / self.density_kg_m3.max(1.0e-30)).max(1.0e-12)
    }

    #[inline]
    #[must_use]
    pub fn reynolds_number(&self, speed_ms: f64, l_ref_m: f64) -> f64 {
        let u = if speed_ms.is_finite() {
            speed_ms.abs()
        } else {
            0.0
        };
        let l = if l_ref_m.is_finite() && l_ref_m > 0.0 {
            l_ref_m
        } else {
            1.0e-4
        };
        (self.density_kg_m3 * u * l) / self.dynamic_viscosity_pa_s.max(1.0e-15)
    }

    #[inline]
    #[must_use]
    pub fn mach_number(&self, speed_ms: f64) -> f64 {
        if !speed_ms.is_finite() {
            return 0.0;
        }
        speed_ms.abs() / self.speed_of_sound_ms.max(1.0e-6)
    }

    #[inline]
    #[must_use]
    pub fn knudsen_number(&self, l_ref_m: f64) -> f64 {
        let l = if l_ref_m.is_finite() && l_ref_m > 1.0e-6 {
            l_ref_m
        } else {
            1.0e-6
        };
        self.mean_free_path_m / l
    }

    #[inline]
    #[must_use]
    pub fn flow_regime(&self, l_ref_m: f64) -> FlowRegime {
        if self.is_liquid {
            return FlowRegime::Continuum;
        }
        FlowRegime::from_knudsen(self.knudsen_number(l_ref_m))
    }

    /// Ratio `rho / 1.225` used for fan P-Q affinity pressure scaling.
    #[inline]
    #[must_use]
    pub fn density_ratio_to_sea_level(&self) -> f64 {
        (self.density_kg_m3 / AIR_DENSITY_KG_M3).max(1.0e-18)
    }

    /// Magnus–Tetens dew point temperature `[°C]` at the fluid's static temperature and `rh_pct`.
    #[must_use]
    pub fn dew_point_c(&self, rh_pct: f64) -> f64 {
        let t_c = (self.temperature_k - 273.15).clamp(-80.0, 100.0);
        let rh = if rh_pct.is_finite() {
            rh_pct.clamp(0.5, 100.0)
        } else {
            50.0
        };
        const A: f64 = 17.625;
        const B: f64 = 243.04;
        let alpha = (rh / 100.0).ln() + (A * t_c) / (B + t_c);
        (B * alpha) / (A - alpha)
    }

    /// Mixed relative humidity `[0..100]%` for a dimensionless scalar mixing fraction `c in [0, 1]`.
    #[inline]
    #[must_use]
    pub fn mixed_rh_pct(scalar_c: f64, ambient_rh_pct: f64, source_rh_pct: f64) -> f64 {
        let c = if scalar_c.is_finite() {
            scalar_c.clamp(0.0, 1.0)
        } else {
            0.0
        };
        let a = if ambient_rh_pct.is_finite() {
            ambient_rh_pct.clamp(0.0, 100.0)
        } else {
            40.0
        };
        let s = if source_rh_pct.is_finite() {
            source_rh_pct.clamp(0.0, 100.0)
        } else {
            90.0
        };
        (a * (1.0 - c) + s * c).clamp(0.0, 100.0)
    }

    /// Formats fluid density cleanly across standard liquids/gases (`>= 0.01`) and rarefied air (`< 0.01`).
    #[must_use]
    pub fn format_density_kg_m3(rho: f64) -> String {
        if !rho.is_finite() || rho == 0.0 || rho.abs() >= 0.01 {
            format!("{rho:.5}")
        } else {
            format!("{rho:.4e}")
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn ideal_gas_spec(
    preset: FluidPreset,
    name: &str,
    molar_mass_kg_kmol: f64,
    gamma: f64,
    temperature_k: f64,
    pressure_pa: f64,
    dynamic_viscosity_pa_s: f64,
    diam_m: f64,
    solar: SolarActivity,
) -> FluidSpec {
    let r_spec = UNIVERSAL_GAS_CONST_JKMOL_K / molar_mass_kg_kmol;
    let rho = pressure_pa / (r_spec * temperature_k);
    let a = (gamma * r_spec * temperature_k).sqrt();
    let n_m3 = pressure_pa / (BOLTZMANN_J_K * temperature_k);
    let mfp = 1.0 / (std::f64::consts::SQRT_2 * std::f64::consts::PI * diam_m * diam_m * n_m3);

    FluidSpec {
        preset,
        name: name.to_string(),
        density_kg_m3: rho,
        dynamic_viscosity_pa_s,
        temperature_k,
        pressure_pa,
        gamma,
        speed_of_sound_ms: a,
        molar_mass_kg_kmol,
        mean_free_path_m: mfp,
        altitude_km: 0.0,
        solar_activity: solar,
        relative_humidity_pct: 40.0,
        is_liquid: false,
    }
}

#[inline]
fn sanitize_f64(val: f64, default: f64, min_v: f64, max_v: f64) -> f64 {
    if val.is_finite() && val > 0.0 {
        val.clamp(min_v, max_v)
    } else {
        default
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn all_fluid_presets_and_dimensionless_metrics() {
        for &p in FluidPreset::ALL {
            let f = FluidSpec::from_preset(p, 0.0, SolarActivity::Nominal, 20.0);
            assert!(f.density_kg_m3.is_finite() && f.density_kg_m3 > 0.0);
            assert!(f.dynamic_viscosity_pa_s.is_finite() && f.dynamic_viscosity_pa_s > 0.0);
            assert!(f.speed_of_sound_ms.is_finite() && f.speed_of_sound_ms > 0.0);
            assert!(f.reynolds_number(10.0, 0.1).is_finite());
            assert!(f.mach_number(10.0).is_finite());
        }

        let water = FluidSpec::from_preset(FluidPreset::Water, 0.0, SolarActivity::Nominal, 20.0);
        assert!((water.density_kg_m3 - 998.2).abs() < 0.05);
        assert!((water.dynamic_viscosity_pa_s - 1.002e-3).abs() < 5e-5);
        assert_eq!(water.flow_regime(0.01), FlowRegime::Continuum);

        let mars = FluidSpec::from_preset(FluidPreset::MarsCo2, 0.0, SolarActivity::Nominal, -63.0);
        assert!((mars.density_kg_m3 - 0.020).abs() < 1e-6);

        let air = FluidSpec::default();
        assert!((air.density_kg_m3 - 1.225).abs() < 1e-4);
        assert!((air.mach_number(340.294) - 1.0).abs() < 1e-3);
        let dp_c = air.dew_point_c(50.0);
        assert!(dp_c < 15.0 && dp_c > 0.0);

        let bad = FluidSpec::custom(f64::NAN, -1.0, f64::INFINITY, 0.0, -5.0);
        assert!(bad.density_kg_m3.is_finite() && bad.density_kg_m3 > 0.0);
        assert!(bad.kinematic_viscosity_m2_s().is_finite());
    }

    #[test]
    fn mars_co2_thermodynamic_consistency() {
        let mars = FluidSpec::from_preset(FluidPreset::MarsCo2, 0.0, SolarActivity::Nominal, -63.0);
        assert!(!mars.is_liquid);
        assert!((mars.density_kg_m3 - 0.020).abs() < 1e-12);
        let r_spec = UNIVERSAL_GAS_CONST_JKMOL_K / mars.molar_mass_kg_kmol;
        let expected_p = mars.density_kg_m3 * r_spec * mars.temperature_k;
        assert!(
            (mars.pressure_pa - expected_p).abs() < 1e-12,
            "Mars CO2 state equation mismatch: {} vs {}",
            mars.pressure_pa,
            expected_p
        );
        let n_m3 = mars.pressure_pa / (BOLTZMANN_J_K * mars.temperature_k);
        let expected_mfp =
            1.0 / (std::f64::consts::SQRT_2 * std::f64::consts::PI * 3.90e-10 * 3.90e-10 * n_m3);
        assert!(
            (mars.mean_free_path_m - expected_mfp).abs() / expected_mfp < 1e-12,
            "Mars CO2 MFP mismatch: {} vs {}",
            mars.mean_free_path_m,
            expected_mfp
        );
    }

    #[test]
    fn water_speed_of_sound_and_smooth_density_derivative() {
        let check_a = |tc: f64, expected: f64| {
            let w = FluidSpec::from_preset(FluidPreset::Water, 0.0, SolarActivity::Nominal, tc);
            assert!(w.is_liquid);
            assert!(
                (w.speed_of_sound_ms - expected).abs() / expected < 1e-3,
                "Water a({tc}°C)={} expected ~{expected}",
                w.speed_of_sound_ms
            );
        };
        check_a(0.0, 1402.4);
        check_a(20.0, 1482.3);
        check_a(74.0, 1555.1);
        check_a(99.0, 1543.2);

        let a74 = FluidSpec::from_preset(FluidPreset::Water, 0.0, SolarActivity::Nominal, 74.0)
            .speed_of_sound_ms;
        let a99 = FluidSpec::from_preset(FluidPreset::Water, 0.0, SolarActivity::Nominal, 99.0)
            .speed_of_sound_ms;
        assert!(
            a74 > a99,
            "Water sound speed must peak near 74°C ({a74} > {a99})"
        );

        let r1 = FluidSpec::from_preset(FluidPreset::Water, 0.0, SolarActivity::Nominal, 19.95)
            .density_kg_m3;
        let r2 = FluidSpec::from_preset(FluidPreset::Water, 0.0, SolarActivity::Nominal, 20.00)
            .density_kg_m3;
        let r3 = FluidSpec::from_preset(FluidPreset::Water, 0.0, SolarActivity::Nominal, 20.05)
            .density_kg_m3;
        assert!(
            r1 > r2 && r2 > r3,
            "Water rho must vary smoothly through 20°C: {r1}, {r2}, {r3}"
        );
        let d_lo = (r2 - r1) / 0.05;
        let d_hi = (r3 - r2) / 0.05;
        assert!(
            ((d_hi - d_lo) / d_lo).abs() < 0.05,
            "Water drho/dT discontinuity across 20°C: {d_lo} vs {d_hi}"
        );
    }

    #[test]
    fn water_glycol_50_vft_viscosity_matches_ashrae() {
        let benchmarks = [
            (-30.0, 0.0418),
            (-20.0, 0.0221),
            (0.0, 0.0081),
            (20.0, 0.0038),
            (60.0, 0.00143),
            (90.0, 0.00083),
        ];
        let mut prev_mu = f64::INFINITY;
        for (tc, expected) in benchmarks {
            let f =
                FluidSpec::from_preset(FluidPreset::WaterGlycol50, 0.0, SolarActivity::Nominal, tc);
            assert!(f.is_liquid);
            assert!(
                f.dynamic_viscosity_pa_s < prev_mu,
                "Water-Glycol mu must strictly decrease with T at {tc}°C"
            );
            let rel_err = (f.dynamic_viscosity_pa_s - expected).abs() / expected;
            assert!(
                rel_err < 0.05,
                "Water-Glycol mu({tc}°C)={} differs from ASHRAE ~{expected} by {:.2}%",
                f.dynamic_viscosity_pa_s,
                rel_err * 100.0
            );
            prev_mu = f.dynamic_viscosity_pa_s;
        }
    }

    #[test]
    fn custom_liquid_has_liquid_sound_speed_and_continuum_regime() {
        let liq = FluidSpec::custom_liquid(1200.0, 2.5e-3, 300.0, 1520.0);
        assert!(liq.is_liquid);
        assert_eq!(liq.preset, FluidPreset::Custom);
        assert!((liq.speed_of_sound_ms - 1520.0).abs() < 1e-9);
        assert_eq!(liq.flow_regime(1.0e-6), FlowRegime::Continuum);
    }
}
