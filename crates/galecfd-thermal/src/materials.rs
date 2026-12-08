//! Solid engineering material database (`173 K – 1273 K`) and thermal contact interfaces
//! for Conjugate Heat Transfer (CHT) and surface thermal radiation.

use crate::thermo::{T_MAX_K, T_MIN_K};

/// Built-in solid material catalog spanning electronics cooling, aerospace structures, and hot gas paths.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum SolidMaterialPreset {
    #[default]
    Aluminum6061,
    CopperC110,
    StainlessSteel304,
    TitaniumTi6Al4V,
    SiliconDie,
    Fr4Pcb,
    Inconel718,
    AluminaCeramic,
    MineralWoolInsulation,
    Custom,
}

impl SolidMaterialPreset {
    pub const ALL: &'static [Self] = &[
        Self::Aluminum6061,
        Self::CopperC110,
        Self::StainlessSteel304,
        Self::TitaniumTi6Al4V,
        Self::SiliconDie,
        Self::Fr4Pcb,
        Self::Inconel718,
        Self::AluminaCeramic,
        Self::MineralWoolInsulation,
        Self::Custom,
    ];

    #[must_use]
    pub fn name(self) -> &'static str {
        match self {
            Self::Aluminum6061 => "Aluminum 6061-T6",
            Self::CopperC110 => "Copper C110 (OFHC)",
            Self::StainlessSteel304 => "Stainless Steel 304",
            Self::TitaniumTi6Al4V => "Titanium Ti-6Al-4V",
            Self::SiliconDie => "Silicon (Semiconductor Die)",
            Self::Fr4Pcb => "FR-4 PCB Composite",
            Self::Inconel718 => "Inconel 718 (Superalloy)",
            Self::AluminaCeramic => "Alumina Ceramic (Al2O3)",
            Self::MineralWoolInsulation => "Mineral Wool Insulation",
            Self::Custom => "Custom Solid",
        }
    }
}

/// Complete thermophysical specification of a solid body (`CHT` + radiation).
#[derive(Clone, Debug, PartialEq)]
pub struct SolidMaterial {
    pub preset: SolidMaterialPreset,
    pub name: String,
    /// Thermal conductivity at 300 K `[W/(m·K)]`.
    pub k_300_w_m_k: f64,
    /// Linear temperature slope `dk/dT` `[W/(m·K²)]` (clamped positive for all `T`).
    pub dk_dt: f64,
    /// Density `[kg/m³]`.
    pub density_kg_m3: f64,
    /// Specific heat capacity at 300 K `[J/(kg·K)]`.
    pub cp_300_j_kg_k: f64,
    /// Linear temperature slope `dcp/dT` `[J/(kg·K²)]`.
    pub dcp_dt: f64,
    /// Total hemispherical surface emissivity `ε ∈ [0, 1]`.
    pub emissivity: f64,
}

impl Default for SolidMaterial {
    fn default() -> Self {
        Self::from_preset(SolidMaterialPreset::Aluminum6061)
    }
}

impl SolidMaterial {
    #[must_use]
    pub fn from_preset(preset: SolidMaterialPreset) -> Self {
        let (k300, dk, rho, cp300, dcp, eps) = match preset {
            SolidMaterialPreset::Aluminum6061 => (167.0, 0.06, 2700.0, 896.0, 0.42, 0.20),
            SolidMaterialPreset::CopperC110 => (398.0, -0.065, 8960.0, 385.0, 0.095, 0.08),
            SolidMaterialPreset::StainlessSteel304 => (14.9, 0.015, 7900.0, 477.0, 0.16, 0.35),
            SolidMaterialPreset::TitaniumTi6Al4V => (6.7, 0.014, 4430.0, 526.0, 0.24, 0.45),
            SolidMaterialPreset::SiliconDie => (148.0, -0.22, 2329.0, 712.0, 0.25, 0.65),
            SolidMaterialPreset::Fr4Pcb => (0.35, 0.0, 1850.0, 1150.0, 0.0, 0.85),
            SolidMaterialPreset::Inconel718 => (11.4, 0.016, 8190.0, 435.0, 0.18, 0.55),
            SolidMaterialPreset::AluminaCeramic => (30.0, -0.028, 3950.0, 775.0, 0.35, 0.80),
            SolidMaterialPreset::MineralWoolInsulation => {
                (0.040, 0.000_12, 120.0, 840.0, 0.1, 0.90)
            }
            SolidMaterialPreset::Custom => (100.0, 0.0, 2700.0, 900.0, 0.0, 0.50),
        };
        Self {
            preset,
            name: preset.name().to_string(),
            k_300_w_m_k: k300,
            dk_dt: dk,
            density_kg_m3: rho,
            cp_300_j_kg_k: cp300,
            dcp_dt: dcp,
            emissivity: eps,
        }
    }

    /// Evaluates thermal conductivity `λ_s(T)` `[W/(m·K)]` across `173..1273 K`.
    #[inline]
    #[must_use]
    pub fn conductivity(&self, t_k: f64) -> f64 {
        let t = t_k.clamp(T_MIN_K, T_MAX_K);
        // Silicon exhibits strong 1/T phonon scattering above 300 K
        if self.preset == SolidMaterialPreset::SiliconDie {
            return (148.0 * (300.0 / t).powf(1.3)).clamp(22.0, 350.0);
        }
        (self.k_300_w_m_k + self.dk_dt * (t - 300.0)).max(0.01)
    }

    /// Evaluates specific heat capacity `c_p,s(T)` `[J/(kg·K)]`.
    #[inline]
    #[must_use]
    pub fn cp(&self, t_k: f64) -> f64 {
        let t = t_k.clamp(T_MIN_K, T_MAX_K);
        (self.cp_300_j_kg_k + self.dcp_dt * (t - 300.0)).max(100.0)
    }

    /// Evaluates thermal diffusivity `α_s(T) = λ_s / (ρ_s c_p,s)` `[m²/s]`.
    #[inline]
    #[must_use]
    pub fn diffusivity(&self, t_k: f64) -> f64 {
        self.conductivity(t_k) / (self.density_kg_m3.max(1.0) * self.cp(t_k))
    }
}

/// Thin thermal interface resistance between adjacent solid bodies (TIM, paste, oxide, air gap)
/// modeled as an exact flux jump `ΔT = q * R_contact` without needing `0.05 mm` mesh resolution.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub enum ContactInterface {
    #[default]
    PerfectBond,
    ThermalPaste,
    ThermalPad,
    AnodizedOxide,
    DryMetalContact,
    Custom {
        r_contact_m2_k_w: f64,
    },
}

impl ContactInterface {
    /// Returns contact thermal resistance `R_contact` in `[m²·K/W]`.
    #[inline]
    #[must_use]
    pub fn r_contact_m2_k_w(self) -> f64 {
        match self {
            Self::PerfectBond => 0.0,
            Self::ThermalPaste => 1.5e-5,    // ~0.05 mm @ 3.3 W/m·K
            Self::ThermalPad => 2.5e-4,      // ~1.0 mm @ 4.0 W/m·K
            Self::AnodizedOxide => 8.0e-5,   // ~25 µm Al2O3 coat
            Self::DryMetalContact => 5.0e-4, // dry machined aluminum/steel joint
            Self::Custom { r_contact_m2_k_w } => {
                if r_contact_m2_k_w.is_finite() {
                    r_contact_m2_k_w.max(0.0)
                } else {
                    0.0
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn all_solid_materials_positive_across_173_to_1273k() {
        for &p in SolidMaterialPreset::ALL {
            let m = SolidMaterial::from_preset(p);
            for &t in &[173.0, 300.0, 700.0, 1273.0] {
                let k = m.conductivity(t);
                let cp = m.cp(t);
                let alpha = m.diffusivity(t);
                assert!(k.is_finite() && k > 0.0, "{p:?} k({t})={k}");
                assert!(cp.is_finite() && cp > 0.0, "{p:?} cp({t})={cp}");
                assert!(alpha.is_finite() && alpha > 0.0, "{p:?} alpha({t})={alpha}");
            }
            assert!((0.0..=1.0).contains(&m.emissivity));
        }
        // Copper diffusivity > 1e-4 m²/s, Mineral Wool < 1e-6 m²/s
        let cu = SolidMaterial::from_preset(SolidMaterialPreset::CopperC110);
        let ins = SolidMaterial::from_preset(SolidMaterialPreset::MineralWoolInsulation);
        assert!(cu.diffusivity(300.0) > 1.0e-4);
        assert!(ins.conductivity(300.0) < 0.05);
        assert_eq!(ContactInterface::PerfectBond.r_contact_m2_k_w(), 0.0);
        assert!(
            ContactInterface::ThermalPaste.r_contact_m2_k_w()
                < ContactInterface::DryMetalContact.r_contact_m2_k_w()
        );
    }
}
