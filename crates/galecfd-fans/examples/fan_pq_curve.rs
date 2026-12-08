use galecfd_fans::{all_fan_presets, find_fan_preset};

fn main() {
    let presets = all_fan_presets();
    println!("Loaded {} fan presets.", presets.len());
    if let Some(fan) = find_fan_preset("5015") {
        let dp_zero = fan.pressure_at_flow_pa(0.0, 100.0);
        let dp_half = fan.pressure_at_flow_pa(0.5 * f64::from(fan.q_max_cfm), 100.0);
        println!(
            "{}: Q_max={:.1} CFM, P_max={:.0} Pa, P(0)={:.1} Pa, P(0.5 Q_max)={:.1} Pa",
            fan.name, fan.q_max_cfm, fan.p_max_pa, dp_zero, dp_half
        );
    }
}
