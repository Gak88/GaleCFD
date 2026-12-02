//! Earth standard & upper atmosphere model from `0 km` to `1500 km`:
//! - `0 – 86 km`: Exact 7-layer ISA / GOST 4401-81 over geopotential altitude.
//! - `86 – 1500 km`: Smooth Fritsch–Carlson PCHIP spline fit to diffusive-equilibrium US76 /
//!   NRLMSISE-00 / GOST R 25645.166 species profiles across Low, Nominal, and High solar activity.

/// Mean Earth effective radius for geopotential altitude conversion `[km]`.
pub const EARTH_RADIUS_KM: f64 = 6_356.766;
/// Standard gravitational acceleration at sea level `[m/s^2]`.
pub const GRAVITY_SEA_LEVEL_MS2: f64 = 9.806_65;
/// Sea-level standard temperature `[K]`.
pub const ISA_T0_K: f64 = 288.15;
/// Sea-level standard pressure `[Pa]`.
pub const ISA_P0_PA: f64 = 101_325.0;
/// Sea-level standard density `[kg/m^3]`.
pub const ISA_RHO0_KG_M3: f64 = 1.225;
/// Specific gas constant for dry air `[J/(kg*K)]` matching GOST 4401-81 / US76.
pub const AIR_SPECIFIC_GAS_CONST: f64 = 287.052_874_2;
/// Standard dry air molar mass `[kg/kmol]`.
pub const AIR_MOLAR_MASS_KG_KMOL: f64 = 28.964_42;
/// Universal gas constant `[J/(kmol*K)]`.
pub const UNIVERSAL_GAS_CONST_JKMOL_K: f64 = 8_314.462_618;
/// Boltzmann constant `[J/K]`.
pub const BOLTZMANN_J_K: f64 = 1.380_649e-23;
/// Avogadro constant `[1/mol]`.
pub const AVOGADRO_PER_MOL: f64 = 6.022_140_76e23;

const SPECIES_MOLAR_MASS: [f64; 6] = [
    28.0134,  // N2
    31.9988,  // O2
    15.9994,  // O
    39.948,   // Ar
    4.002602, // He
    1.00794,  // H
];

// Effective kinetic diameters [m] (Bird / Hirschfelder / Chapman-Enskog):
// weighted dry air average d_eff ~ 3.65e-10 m at sea level.
const SPECIES_DIAM_M: [f64; 6] = [
    3.70e-10, // N2
    3.46e-10, // O2
    2.96e-10, // O
    3.42e-10, // Ar
    2.18e-10, // He
    2.30e-10, // H
];

const ISA_GEOPOTENTIAL_BASES_KM: [f64; 8] = [0.0, 11.0, 20.0, 32.0, 47.0, 51.0, 71.0, 84.8520458];
const ISA_LAPSE_K_PER_KM: [f64; 7] = [-6.5, 0.0, 1.0, 2.8, 0.0, -2.8, -2.0];

const UPPER_ALTS_KM: [f64; 17] = [
    86.0, 90.0, 100.0, 110.0, 120.0, 140.0, 160.0, 200.0, 250.0, 300.0, 400.0, 500.0, 600.0, 800.0,
    1000.0, 1250.0, 1500.0,
];

#[rustfmt::skip]
const TEMP_LOW: [f64; 17] = [
    186.9459, 187.7799, 199.4730, 248.8889, 360.0000, 501.6490, 587.5634, 671.2793, 706.0413,
    716.0008, 719.6717, 719.9731, 719.9978, 720.0000, 720.0000, 720.0000, 720.0000,
];
#[rustfmt::skip]
const LN_N_LOW: [[f64; 6]; 17] = [
    [46.1738568527, 44.8580957637, 35.3137815115, 41.7477928416, 34.2620528088, 28.3358000000],
    [45.4511338606, 44.1172260885, 40.8667131786, 40.9924013938, 33.5714972809, 27.8452773285],
    [43.6393019009, 42.2258565507, 41.2480807352, 38.9695931938, 32.0207846490, 27.1509043572],
    [41.8111747875, 40.1555474926, 40.5302409420, 36.8901516521, 31.0343048072, 26.8197679797],
    [40.2257517513, 38.1763625546, 39.2572752662, 34.5387763949, 30.5213928738, 26.4915868327],
    [38.4274412963, 36.1694146457, 38.0879030288, 32.1156843475, 30.1061410167, 26.1899733033],
    [37.1163332363, 34.6942685239, 37.2712881880, 30.3133511525, 29.8433831177, 26.0299240764],
    [35.0157204668, 32.3137567657, 36.0144317415, 27.3745584085, 29.4796913103, 25.8592344998],
    [32.7382990232, 29.7195148410, 34.6920665684, 24.1483926196, 29.1302005300, 25.7412417131],
    [30.5924390537, 27.2703612774, 33.4604860282, 21.0942956533, 28.8169131834, 25.6540306645],
    [26.4560644707, 22.5462420373, 31.0958694397, 15.1978725469, 28.2234610299, 25.5015498187],
    [22.4524468521, 17.9730987883, 28.8090885061,  9.4887647419, 27.6512176387, 25.3571982016],
    [18.5649022867, 13.5324873621, 26.5887656157,  3.9450170963, 27.0957423010, 25.2172973387],
    [11.1158933333,  5.0237260002, 22.3343834091, -6.6775054554, 26.0314138396, 24.9492750665],
    [ 4.0719069971, -3.0223915683, 18.3113246145,-16.7224541555, 25.0249571413, 24.6958279306],
    [-4.2121919157,-12.4850495923, 13.5799956025,-28.5358428682, 23.8413110691, 24.3977607677],
    [-11.9690956113,-21.3455095855, 9.1497656058,-39.5974344220, 22.7329915418, 24.1186624251],
];

#[rustfmt::skip]
const TEMP_NOMINAL: [f64; 17] = [
    186.9459, 187.7799, 199.4730, 248.8889, 360.0000, 570.9952, 712.4295, 870.7862, 952.4649,
    982.5128, 997.6334, 999.6797, 999.9567, 999.9992, 1000.0000, 1000.0000, 1000.0000,
];
#[rustfmt::skip]
const LN_N_NOMINAL: [[f64; 6]; 17] = [
    [46.1738568527, 44.8580957637, 35.3137815115, 41.7477928416, 34.2620528088, 28.3358000000],
    [45.4511338606, 44.1172260885, 40.8667131786, 40.9924013938, 33.5797036747, 27.7386606818],
    [43.6393019009, 42.2258565507, 41.2480807352, 38.9695931938, 32.0923539369, 26.7182001152],
    [41.8111747875, 40.1555474926, 40.5302409420, 36.8901516521, 31.2032503472, 26.2620169141],
    [40.2590881715, 38.2276558490, 39.3908066588, 34.6340865747, 30.7220635693, 25.9162226878],
    [38.4310833263, 36.2052098339, 38.1489452911, 32.2238120485, 30.2407915753, 25.5210893979],
    [37.2300330591, 34.8647728413, 37.3680767168, 30.6053570509, 29.9635971245, 25.3198622469],
    [35.4655536751, 32.8778204923, 36.2742427390, 28.1746645269, 29.6157202335, 25.1130603238],
    [33.6964964911, 30.8698389906, 35.2254236121, 25.6901293075, 29.3201774715, 24.9853918612],
    [32.1003323794, 29.0510112452, 34.3004796779, 23.4271810832, 29.0772954885, 24.9057833290],
    [29.0938846918, 25.6190161487, 32.5768459037, 19.1463975431, 28.6404423887, 24.7867045973],
    [26.2070513861, 22.3217714333, 30.9271989973, 15.0305543488, 28.2269890986, 24.6813713984],
    [23.4074163090, 19.1238783187, 29.3281139436, 11.0383036309, 27.8268403425, 24.5804409643],
    [18.0440349068, 12.9974674145, 26.2648872148,  3.3899691767, 27.0604910281, 24.3874326965],
    [12.9723629984,  7.2042608793, 23.3682835575, -3.8423960518, 26.3358415910, 24.2049501499],
    [ 7.0078117494,  0.3911470678, 19.9617266445,-12.3480359642, 25.4836164077, 23.9903417812],
    [ 1.4228410884, -5.9883841276, 16.7719610467,-20.3123818832, 24.6856263479, 23.7893909745],
];

#[rustfmt::skip]
const TEMP_HIGH: [f64; 17] = [
    186.9459, 187.7799, 199.4730, 248.8889, 360.0000, 653.9943, 863.2507, 1118.2060, 1268.1053,
    1332.1746, 1371.2631, 1378.4039, 1379.7084, 1379.9903, 1379.9997, 1380.0000, 1380.0000,
];
#[rustfmt::skip]
const LN_N_HIGH: [[f64; 6]; 17] = [
    [46.1738568527, 44.8580957637, 35.3137815115, 41.7477928416, 34.2620528088, 28.3358000000],
    [45.4511338606, 44.1172260885, 40.8667131786, 40.9924013938, 33.5906305554, 27.6787122204],
    [43.6393019009, 42.2258565507, 41.2480807352, 38.9695931938, 32.1792262317, 26.3664106389],
    [41.8111747875, 40.1555474926, 40.5302409420, 36.8901516521, 31.3830362121, 25.7108353074],
    [40.3226015772, 38.3229660288, 39.5359886687, 34.7210979517, 30.9268579819, 25.3284360229],
    [38.4579342411, 36.2779498923, 38.2149833206, 32.3163616657, 30.3755941233, 24.8350784281],
    [37.3500182269, 35.0519077148, 37.4631589725, 30.8547073797, 30.0848420558, 24.5969984738],
    [35.8405517743, 33.3645084671, 36.4900714530, 28.8124068988, 29.7457002670, 24.3579159827],
    [34.4325812033, 31.7741262879, 35.6319812109, 26.8581901341, 29.4845063747, 24.2174338780],
    [33.2195143355, 30.3954914566, 34.9180194549, 25.1493167182, 29.2876647958, 24.1385938860],
    [31.0028370189, 27.8675670455, 33.6395974182, 22.0005850097, 28.9571440890, 24.0381872234],
    [28.9029633897, 25.4696883078, 32.4380610636, 19.0083111778, 28.6546324523, 23.9589238346],
    [26.8726462540, 23.1506573444, 31.2780726091, 16.1134173250, 28.3640859760, 23.8851963056],
    [22.9857698650, 18.7108333267, 29.0580584700, 10.5706949057, 27.8086250433, 23.7451981680],
    [19.3106323034, 14.5128436275, 26.9590602123,  5.3298346759, 27.2835119168, 23.6129595075],
    [14.9884932681,  9.5758041521, 24.4905403586, -0.8336730531, 26.6659572663, 23.4574460226],
    [10.9414130726,  4.9529554530, 22.1791160074, -6.6049382195, 26.0877035974, 23.3118294934],
];

/// Solar & geomagnetic activity level for upper-atmosphere density (`86 – 1500 km`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum SolarActivity {
    /// Quiet Sun (`F10.7 = 70`, `Ap = 4`).
    Low,
    /// Mean solar cycle (`F10.7 = 140`, `Ap = 15`).
    #[default]
    Nominal,
    /// Active Sun / solar maximum (`F10.7 = 250`, `Ap = 45`).
    High,
}

impl SolarActivity {
    pub const ALL: &'static [Self] = &[Self::Low, Self::Nominal, Self::High];

    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Low => "Low (F10.7=70)",
            Self::Nominal => "Nominal (F10.7=140)",
            Self::High => "High (F10.7=250)",
        }
    }

    #[must_use]
    pub const fn code(self) -> &'static str {
        match self {
            Self::Low => "low",
            Self::Nominal => "nominal",
            Self::High => "high",
        }
    }

    #[must_use]
    pub fn from_code(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "low" | "min" | "quiet" => Some(Self::Low),
            "nominal" | "nom" | "mid" | "medium" | "mean" => Some(Self::Nominal),
            "high" | "max" | "active" => Some(Self::High),
            _ => None,
        }
    }
}

/// Knudsen-number gasdynamics flow regime classification.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FlowRegime {
    /// `Kn < 0.001`: continuum Navier–Stokes / LBM fully valid.
    Continuum,
    /// `0.001 <= Kn <= 0.1`: velocity-slip & temperature-jump regime.
    SlipFlow,
    /// `0.1 < Kn < 10.0`: rarefied transitional regime (DSMC).
    Transitional,
    /// `Kn >= 10.0`: free-molecular orbital regime.
    FreeMolecular,
}

impl FlowRegime {
    #[must_use]
    pub fn from_knudsen(kn: f64) -> Self {
        if !kn.is_finite() || kn < 0.001 {
            Self::Continuum
        } else if kn <= 0.1 {
            Self::SlipFlow
        } else if kn < 10.0 {
            Self::Transitional
        } else {
            Self::FreeMolecular
        }
    }

    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Continuum => "Continuum (Kn < 0.001)",
            Self::SlipFlow => "Slip Flow (0.001 <= Kn <= 0.1)",
            Self::Transitional => "Transitional (0.1 < Kn < 10)",
            Self::FreeMolecular => "Free Molecular (Kn >= 10)",
        }
    }
}

/// Atmospheric gas composition in mole fractions (sum = `1.0`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GasComposition {
    pub n2: f64,
    pub o2: f64,
    pub o: f64,
    pub ar: f64,
    pub he: f64,
    pub h: f64,
}

impl Default for GasComposition {
    fn default() -> Self {
        Self {
            n2: 0.780_84,
            o2: 0.209_476,
            o: 0.000_015,
            ar: 0.009_34,
            he: 0.000_005_24,
            h: 1.40e-8,
        }
        .normalized()
    }
}

impl GasComposition {
    #[must_use]
    pub fn normalized(self) -> Self {
        let s = (self.n2 + self.o2 + self.o + self.ar + self.he + self.h).max(1.0e-30);
        Self {
            n2: self.n2 / s,
            o2: self.o2 / s,
            o: self.o / s,
            ar: self.ar / s,
            he: self.he / s,
            h: self.h / s,
        }
    }
}

/// Thermodynamic & transport state of Earth's atmosphere at a given geometric altitude.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AtmosphereState {
    pub altitude_km: f64,
    pub geopotential_km: f64,
    pub solar_activity: SolarActivity,
    pub temperature_k: f64,
    pub pressure_pa: f64,
    pub density_kg_m3: f64,
    pub molar_mass_kg_kmol: f64,
    pub gamma: f64,
    pub speed_of_sound_ms: f64,
    pub dynamic_viscosity_pa_s: f64,
    pub kinematic_viscosity_m2_s: f64,
    pub number_density_m3: f64,
    pub mean_free_path_m: f64,
    pub composition: GasComposition,
}

impl AtmosphereState {
    /// Knudsen number `Kn = lambda_mfp / L_ref` (clamping degenerate `L_ref` to `1e-6 m`).
    #[must_use]
    pub fn knudsen_number(&self, l_ref_m: f64) -> f64 {
        let l = if l_ref_m.is_finite() && l_ref_m > 1.0e-6 {
            l_ref_m
        } else {
            1.0e-6
        };
        self.mean_free_path_m / l
    }

    #[must_use]
    pub fn flow_regime(&self, l_ref_m: f64) -> FlowRegime {
        FlowRegime::from_knudsen(self.knudsen_number(l_ref_m))
    }

    #[must_use]
    pub fn is_continuum(&self, l_ref_m: f64) -> bool {
        matches!(self.flow_regime(l_ref_m), FlowRegime::Continuum)
    }
}

#[inline]
#[must_use]
pub fn sutherland_air_viscosity(temp_k: f64) -> f64 {
    let t = temp_k.clamp(100.0, 2500.0);
    1.458e-6 * t * t.sqrt() / (t + 110.4)
}

#[inline]
#[must_use]
pub fn geometric_to_geopotential_km(altitude_km: f64) -> f64 {
    let h = altitude_km.max(0.0);
    (EARTH_RADIUS_KM * h) / (EARTH_RADIUS_KM + h)
}

fn pchip_eval_17(xs: &[f64; 17], ys: &[f64; 17], x: f64) -> f64 {
    if x <= xs[0] {
        return ys[0];
    }
    if x >= xs[16] {
        return ys[16];
    }

    let mut slopes = [0.0_f64; 16];
    let mut hs = [1.0_f64; 16];
    for i in 0..16 {
        hs[i] = xs[i + 1] - xs[i];
        slopes[i] = (ys[i + 1] - ys[i]) / hs[i];
    }

    let mut d = [0.0_f64; 17];
    for i in 1..16 {
        let s0 = slopes[i - 1];
        let s1 = slopes[i];
        if s0 * s1 > 0.0 {
            let w1 = 2.0 * hs[i] + hs[i - 1];
            let w2 = hs[i] + 2.0 * hs[i - 1];
            d[i] = (w1 + w2) / (w1 / s0 + w2 / s1);
        }
    }
    // Endpoint one-sided shape-preserving derivatives
    d[0] = ((2.0 * hs[0] + hs[1]) * slopes[0] - hs[0] * slopes[1]) / (hs[0] + hs[1]);
    if d[0] * slopes[0] <= 0.0 {
        d[0] = 0.0;
    } else if d[0].abs() > 3.0 * slopes[0].abs() {
        d[0] = 3.0 * slopes[0];
    }

    d[16] = ((2.0 * hs[15] + hs[14]) * slopes[15] - hs[15] * slopes[14]) / (hs[15] + hs[14]);
    if d[16] * slopes[15] <= 0.0 {
        d[16] = 0.0;
    } else if d[16].abs() > 3.0 * slopes[15].abs() {
        d[16] = 3.0 * slopes[15];
    }

    let idx = xs.partition_point(|&v| v <= x).saturating_sub(1).min(15);
    let h_seg = hs[idx];
    let t = (x - xs[idx]) / h_seg;
    let t2 = t * t;
    let t3 = t2 * t;
    let h00 = 2.0 * t3 - 3.0 * t2 + 1.0;
    let h10 = t3 - 2.0 * t2 + t;
    let h01 = -2.0 * t3 + 3.0 * t2;
    let h11 = t3 - t2;
    h00 * ys[idx] + h10 * h_seg * d[idx] + h01 * ys[idx + 1] + h11 * h_seg * d[idx + 1]
}

/// Evaluates Earth atmosphere thermodynamic & transport state from `0` to `1500 km`.
#[must_use]
pub fn earth_atmosphere(altitude_km: f64, solar_activity: SolarActivity) -> AtmosphereState {
    let h_km = if altitude_km.is_finite() {
        altitude_km.clamp(0.0, 1500.0)
    } else {
        0.0
    };
    let h_geopot_km = geometric_to_geopotential_km(h_km);

    if h_km <= 86.0 {
        let mut temp_k = ISA_T0_K;
        let mut pressure_pa = ISA_P0_PA;
        for i in 0..7 {
            let h0 = ISA_GEOPOTENTIAL_BASES_KM[i];
            let h1 = ISA_GEOPOTENTIAL_BASES_KM[i + 1];
            let lapse_km = ISA_LAPSE_K_PER_KM[i];
            let dh_km = h_geopot_km.min(h1) - h0;
            if lapse_km.abs() < 1.0e-12 {
                pressure_pa *= (-GRAVITY_SEA_LEVEL_MS2 * dh_km * 1000.0
                    / (AIR_SPECIFIC_GAS_CONST * temp_k))
                    .exp();
            } else {
                let t_next = temp_k + lapse_km * dh_km;
                let exponent =
                    GRAVITY_SEA_LEVEL_MS2 / (AIR_SPECIFIC_GAS_CONST * (lapse_km * 1.0e-3));
                pressure_pa *= (t_next / temp_k).powf(-exponent);
                temp_k = t_next;
            }
            if h_geopot_km <= h1 {
                break;
            }
        }

        let density_kg_m3 = pressure_pa / (AIR_SPECIFIC_GAS_CONST * temp_k);
        let gamma = 1.4;
        let speed_of_sound_ms = (gamma * AIR_SPECIFIC_GAS_CONST * temp_k).sqrt();
        let dynamic_viscosity_pa_s = sutherland_air_viscosity(temp_k);
        let kinematic_viscosity_m2_s = dynamic_viscosity_pa_s / density_kg_m3.max(1.0e-30);
        let number_density_m3 = pressure_pa / (BOLTZMANN_J_K * temp_k);
        let comp = GasComposition::default();
        let fracs = [comp.n2, comp.o2, comp.o, comp.ar, comp.he, comp.h];
        let d2_eff: f64 = fracs
            .iter()
            .zip(SPECIES_DIAM_M.iter())
            .map(|(&f, &d)| f * d * d)
            .sum();
        let mean_free_path_m =
            1.0 / (std::f64::consts::SQRT_2 * std::f64::consts::PI * d2_eff * number_density_m3);

        return AtmosphereState {
            altitude_km: h_km,
            geopotential_km: h_geopot_km,
            solar_activity,
            temperature_k: temp_k,
            pressure_pa,
            density_kg_m3,
            molar_mass_kg_kmol: AIR_MOLAR_MASS_KG_KMOL,
            gamma,
            speed_of_sound_ms,
            dynamic_viscosity_pa_s,
            kinematic_viscosity_m2_s,
            number_density_m3,
            mean_free_path_m,
            composition: comp,
        };
    }

    let (temp_table, ln_n_table) = match solar_activity {
        SolarActivity::Low => (&TEMP_LOW, &LN_N_LOW),
        SolarActivity::Nominal => (&TEMP_NOMINAL, &LN_N_NOMINAL),
        SolarActivity::High => (&TEMP_HIGH, &LN_N_HIGH),
    };

    let temperature_k = pchip_eval_17(&UPPER_ALTS_KM, temp_table, h_km).clamp(150.0, 2000.0);
    let mut n_species = [0.0_f64; 6];
    for s in 0..6 {
        let col: [f64; 17] = std::array::from_fn(|k| ln_n_table[k][s]);
        n_species[s] = pchip_eval_17(&UPPER_ALTS_KM, &col, h_km).exp();
    }

    let number_density_m3: f64 = n_species.iter().sum::<f64>().max(1.0e-30);
    let mut x = [0.0_f64; 6];
    for s in 0..6 {
        x[s] = n_species[s] / number_density_m3;
    }

    let molar_mass_kg_kmol: f64 = x
        .iter()
        .zip(SPECIES_MOLAR_MASS.iter())
        .map(|(&fi, &mi)| fi * mi)
        .sum();
    let density_kg_m3: f64 = n_species
        .iter()
        .zip(SPECIES_MOLAR_MASS.iter())
        .map(|(&ni, &mi)| ni * (mi * 1.0e-3 / AVOGADRO_PER_MOL))
        .sum();
    let pressure_pa = number_density_m3 * BOLTZMANN_J_K * temperature_k;

    // Equipartition adiabatic index: diatomic (N2, O2) have 5 active DOF, monatomic (O, Ar, He, H) have 3
    let diatomic = x[0] + x[1];
    let monatomic = x[2] + x[3] + x[4] + x[5];
    let cv_over_r = 2.5 * diatomic + 1.5 * monatomic;
    let gamma = (1.0 + 1.0 / cv_over_r.max(1.5)).clamp(1.3, 5.0 / 3.0);
    let r_spec = UNIVERSAL_GAS_CONST_JKMOL_K / molar_mass_kg_kmol.max(1.0);
    let speed_of_sound_ms = (gamma * r_spec * temperature_k).sqrt();

    let d2_eff: f64 = x
        .iter()
        .zip(SPECIES_DIAM_M.iter())
        .map(|(&fi, &d)| fi * d * d)
        .sum::<f64>()
        .max(1.0e-22);
    let mean_free_path_m =
        1.0 / (std::f64::consts::SQRT_2 * std::f64::consts::PI * d2_eff * number_density_m3);

    // Chapman-Enskog / Sutherland effective dynamic viscosity [Pa*s]
    let d_eff = d2_eff.sqrt();
    let avg_mass_kg = molar_mass_kg_kmol * 1.0e-3 / AVOGADRO_PER_MOL;
    let mu_kinetic = (5.0
        * (std::f64::consts::PI * avg_mass_kg * BOLTZMANN_J_K * temperature_k).sqrt())
        / (16.0 * std::f64::consts::PI * d_eff * d_eff);
    let w_blend = ((h_km - 86.0) / 40.0).clamp(0.0, 1.0);
    let dynamic_viscosity_pa_s =
        sutherland_air_viscosity(temperature_k) * (1.0 - w_blend) + mu_kinetic * w_blend;
    let kinematic_viscosity_m2_s = dynamic_viscosity_pa_s / density_kg_m3.max(1.0e-30);

    AtmosphereState {
        altitude_km: h_km,
        geopotential_km: h_geopot_km,
        solar_activity,
        temperature_k,
        pressure_pa,
        density_kg_m3,
        molar_mass_kg_kmol,
        gamma,
        speed_of_sound_ms,
        dynamic_viscosity_pa_s,
        kinematic_viscosity_m2_s,
        number_density_m3,
        mean_free_path_m,
        composition: GasComposition {
            n2: x[0],
            o2: x[1],
            o: x[2],
            ar: x[3],
            he: x[4],
            h: x[5],
        },
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn assert_rel_close(actual: f64, expected: f64, tol: f64, label: &str) {
        let rel = (actual - expected).abs() / expected.abs().max(1.0e-30);
        assert!(
            rel <= tol,
            "{label}: expected {expected:.6e}, got {actual:.6e} (rel err {:.3}% > {:.3}%)",
            rel * 100.0,
            tol * 100.0
        );
    }

    #[test]
    fn gost_4401_81_checkpoints_0_to_86_km() {
        // GOST 4401-81 / ISO 2533 reference values by geometric altitude
        let s0 = earth_atmosphere(0.0, SolarActivity::Nominal);
        assert_rel_close(s0.temperature_k, 288.15, 1e-6, "0 km T");
        assert_rel_close(s0.pressure_pa, 101_325.0, 1e-6, "0 km p");
        assert_rel_close(s0.density_kg_m3, 1.225, 5e-5, "0 km rho");
        assert_rel_close(s0.speed_of_sound_ms, 340.294, 5e-4, "0 km a");
        assert_eq!(s0.flow_regime(0.25), FlowRegime::Continuum);

        let s11 = earth_atmosphere(11.0, SolarActivity::Nominal);
        assert_rel_close(s11.temperature_k, 216.77, 5e-4, "11 km T");
        assert_rel_close(s11.pressure_pa, 22_700.0, 2e-3, "11 km p");
        assert_rel_close(s11.density_kg_m3, 0.3648, 2e-3, "11 km rho");

        let s20 = earth_atmosphere(20.0, SolarActivity::Nominal);
        assert_rel_close(s20.temperature_k, 216.65, 1e-4, "20 km T");
        assert_rel_close(s20.pressure_pa, 5_529.3, 2e-3, "20 km p");
        assert_rel_close(s20.density_kg_m3, 0.08891, 2e-3, "20 km rho");

        let s50 = earth_atmosphere(50.0, SolarActivity::Nominal);
        assert_rel_close(s50.temperature_k, 270.65, 1e-4, "50 km T");
        assert_rel_close(s50.pressure_pa, 79.779, 2e-3, "50 km p");
        assert_rel_close(s50.density_kg_m3, 1.0269e-3, 2e-3, "50 km rho");

        let s86 = earth_atmosphere(86.0, SolarActivity::Nominal);
        assert_rel_close(s86.temperature_k, 186.946, 2e-3, "86 km T");
        assert_rel_close(s86.pressure_pa, 0.3734, 5e-3, "86 km p");
        assert_rel_close(s86.density_kg_m3, 6.958e-6, 5e-3, "86 km rho");
    }

    #[test]
    fn upper_atmosphere_continuity_monotonicity_and_knudsen_regimes() {
        // C0 continuity across the 86 km ISA <-> upper atmosphere boundary
        let below = earth_atmosphere(86.0, SolarActivity::Nominal);
        let above = earth_atmosphere(86.0001, SolarActivity::Nominal);
        assert_rel_close(
            above.temperature_k,
            below.temperature_k,
            1e-4,
            "86km cont T",
        );
        assert_rel_close(
            above.density_kg_m3,
            below.density_kg_m3,
            1e-3,
            "86km cont rho",
        );
        assert_rel_close(above.pressure_pa, below.pressure_pa, 1e-3, "86km cont p");

        // Monotonic decrease of density & pressure from 0 to 1500 km for all solar activities
        for &solar in SolarActivity::ALL {
            let mut prev = earth_atmosphere(0.0, solar);
            for step in 1..=300 {
                let h = (step as f64) * 5.0;
                let cur = earth_atmosphere(h, solar);
                assert!(
                    cur.density_kg_m3.is_finite()
                        && cur.pressure_pa.is_finite()
                        && cur.temperature_k.is_finite()
                        && cur.speed_of_sound_ms.is_finite()
                        && cur.mean_free_path_m.is_finite()
                        && cur.molar_mass_kg_kmol.is_finite(),
                    "Non-finite atmosphere state at {h} km ({solar:?})"
                );
                assert!(
                    cur.density_kg_m3 > 0.0 && cur.density_kg_m3 < prev.density_kg_m3,
                    "Density must strictly decrease: h={h} km ({solar:?}): {} >= {}",
                    cur.density_kg_m3,
                    prev.density_kg_m3
                );
                assert!(
                    cur.pressure_pa > 0.0 && cur.pressure_pa < prev.pressure_pa,
                    "Pressure must strictly decrease: h={h} km ({solar:?}): {} >= {}",
                    cur.pressure_pa,
                    prev.pressure_pa
                );
                let comp_sum = cur.composition.n2
                    + cur.composition.o2
                    + cur.composition.o
                    + cur.composition.ar
                    + cur.composition.he
                    + cur.composition.h;
                assert!((comp_sum - 1.0).abs() < 1e-9);
                prev = cur;
            }
        }

        // Checkpieces at 100, 200, 400, 800, 1500 km and solar activity ordering
        for &h in &[100.0, 200.0, 400.0, 800.0, 1500.0] {
            let low = earth_atmosphere(h, SolarActivity::Low);
            let nom = earth_atmosphere(h, SolarActivity::Nominal);
            let high = earth_atmosphere(h, SolarActivity::High);
            assert!(nom.density_kg_m3 > 0.0 && nom.molar_mass_kg_kmol <= 29.0);
            if h >= 140.0 {
                assert!(
                    low.density_kg_m3 < nom.density_kg_m3 && nom.density_kg_m3 < high.density_kg_m3,
                    "Expected Low < Nominal < High density at {h} km: {:?} / {:?} / {:?}",
                    low.density_kg_m3,
                    nom.density_kg_m3,
                    high.density_kg_m3
                );
            }
        }

        // Sanity checks against US76 / NRLMSISE-00 ranges at Nominal
        let a100 = earth_atmosphere(100.0, SolarActivity::Nominal);
        let a200 = earth_atmosphere(200.0, SolarActivity::Nominal);
        let a400 = earth_atmosphere(400.0, SolarActivity::Nominal);
        let a800 = earth_atmosphere(800.0, SolarActivity::Nominal);
        let a1500 = earth_atmosphere(1500.0, SolarActivity::Nominal);
        assert!((4.0e-7..=7.0e-7).contains(&a100.density_kg_m3));
        assert!((1.5e-10..=4.5e-10).contains(&a200.density_kg_m3));
        assert!((2.0e-12..=6.0e-12).contains(&a400.density_kg_m3));
        assert!((5.0e-15..=2.0e-14).contains(&a800.density_kg_m3));
        assert!((1.0e-16..=8.0e-16).contains(&a1500.density_kg_m3));
        assert!(a1500.molar_mass_kg_kmol < 5.0);

        // Knudsen regime ladder for L_ref = 0.25 m
        assert_eq!(
            earth_atmosphere(0.0, SolarActivity::Nominal).flow_regime(0.25),
            FlowRegime::Continuum
        );
        assert_eq!(
            earth_atmosphere(85.0, SolarActivity::Nominal).flow_regime(0.25),
            FlowRegime::SlipFlow
        );
        assert_eq!(
            earth_atmosphere(115.0, SolarActivity::Nominal).flow_regime(0.25),
            FlowRegime::Transitional
        );
        assert_eq!(
            earth_atmosphere(400.0, SolarActivity::Nominal).flow_regime(0.25),
            FlowRegime::FreeMolecular
        );

        // NaN/negative/extreme altitudes never panic
        assert_rel_close(
            earth_atmosphere(f64::NAN, SolarActivity::Nominal).density_kg_m3,
            1.225,
            1e-4,
            "NaN alt fallback",
        );
        assert_eq!(
            earth_atmosphere(9999.0, SolarActivity::Nominal).altitude_km,
            1500.0
        );
    }

    #[test]
    fn upper_atmosphere_he_and_h_smoothness_all_solar_levels() {
        for &solar in SolarActivity::ALL {
            let below = earth_atmosphere(86.0, solar);
            let above = earth_atmosphere(86.0001, solar);
            let n_he_below = below.number_density_m3 * below.composition.he;
            let n_he_above = above.number_density_m3 * above.composition.he;
            let n_h_below = below.number_density_m3 * below.composition.h;
            let n_h_above = above.number_density_m3 * above.composition.h;
            assert_rel_close(n_he_above, n_he_below, 1e-2, "86km He cont");
            assert_rel_close(n_h_above, n_h_below, 1e-2, "86km H cont");

            for h in [100.0, 110.0, 120.0, 130.0] {
                let s0 = earth_atmosphere(h, solar);
                let s1 = earth_atmosphere(h + 10.0, solar);
                let he_ratio = (s0.number_density_m3 * s0.composition.he)
                    / (s1.number_density_m3 * s1.composition.he);
                let h_ratio = (s0.number_density_m3 * s0.composition.h)
                    / (s1.number_density_m3 * s1.composition.h);
                assert!(
                    (1.0 / 3.0..=3.0).contains(&he_ratio),
                    "He 10 km ratio out of smooth range at {h} km ({solar:?}): {he_ratio}"
                );
                assert!(
                    (1.0 / 3.0..=3.0).contains(&h_ratio),
                    "H 10 km ratio out of smooth range at {h} km ({solar:?}): {h_ratio}"
                );
            }
        }
    }
}
