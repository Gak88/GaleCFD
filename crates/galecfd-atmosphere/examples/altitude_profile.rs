use galecfd_atmosphere::{earth_atmosphere, SolarActivity};

fn main() {
    println!("Alt[km] | T[K]    | rho[kg/m^3]  | a[m/s]  | Kn(L=1m)     | Regime");
    for &h in &[
        0.0, 11.0, 20.0, 50.0, 86.0, 120.0, 200.0, 400.0, 800.0, 1500.0,
    ] {
        let s = earth_atmosphere(h, SolarActivity::Nominal);
        let kn = s.knudsen_number(1.0);
        println!(
            "{h:7.1} | {:7.2} | {:12.4e} | {:7.1} | {:12.3e} | {}",
            s.temperature_k,
            s.density_kg_m3,
            s.speed_of_sound_ms,
            kn,
            s.flow_regime(1.0).label()
        );
    }
}
