use galecfd_atmosphere::SolarActivity;
use galecfd_fluids::{FluidPreset, FluidSpec};

fn main() {
    for &preset in FluidPreset::ALL {
        let f = FluidSpec::from_preset(preset, 0.0, SolarActivity::Nominal, 20.0);
        println!(
            "{:<26} rho={} kg/m^3, mu={:.3e} Pa*s, a={:.1} m/s, liquid={}",
            preset.label(),
            FluidSpec::format_density_kg_m3(f.density_kg_m3),
            f.dynamic_viscosity_pa_s,
            f.speed_of_sound_ms,
            f.is_liquid
        );
    }
}
