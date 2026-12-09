//! GaleCFD Layer-2 multiphase dispersed-phase & aircraft icing module (`v1.4`):
//! - GPU Lagrangian inertial particle & supercooled droplet tracking (`particles_physics`, `shaders/droplets_physics.wgsl`)
//! - 7-bin Langmuir A–E icing spectra, Rosin–Rammler dust/aerosol spectra & FAA Appendix O SLD splash
//! - Messinger (1953) / Myers / NASA LEWICE icing thermodynamics + runback water film (`icing`, `shaders/messinger_icing.wgsl`)
//! - Anti-icing IPS kW sizing (`Running-Wet` with barrier-ice detection vs `Fully Evaporative`)

pub mod icing;
pub mod module;
pub mod particles_physics;

pub use icing::{
    airfoil_convective_hc_w_m2k, design_anti_icing_ips, macklin_ice_density_kg_m3,
    sat_vapor_pressure_pa, solve_messinger_branch, solve_messinger_branch_coupled_skin,
    solve_messinger_panel, BranchIcingResult, GpuMessingerSolver, IcingConditions, IcingRegime,
    IpsDesignResult, IpsMode, MessingerPanelInGpu, MessingerPanelOutGpu, PanelIcingResult,
    SurfacePanelInput,
};
pub use module::MultiphaseModule;
pub use particles_physics::{
    evaluate_cylinder_beta, evaluate_grade_efficiency, evaluate_panel_beta, inertia_parameter_k,
    langmuir_blodgett_cylinder_beta0, langmuir_blodgett_cylinder_exact_ode,
    langmuir_blodgett_cylinder_theta_max_deg, modified_inertia_k0, seed_vertical_droplet_rake,
    CollectionBin, DropletTrackerConfig, GpuDropletTracker, GradeEfficiencyBin, ParticleGpu,
    ParticleSpectrum, SizeBin,
};

#[cfg(test)]
mod edge_case_tests {
    use super::*;

    #[test]
    fn multiphase_extreme_and_degenerate_inputs_never_panic() {
        // 1. Zero LWC / zero wind / extreme cryogenic & hot temperatures in Messinger
        let p = SurfacePanelInput {
            s_m: 0.0,
            ds_m: 0.01,
            beta: 0.5,
            h_c_w_m2k: 200.0,
            u_edge_ms: 0.0,
            recovery_factor: 0.85,
            q_anti_ice_w_m2: 0.0,
            heated_zone: true,
        };
        for t_k in [190.0_f64, 273.15, 340.0] {
            let cond = IcingConditions {
                t_inf_k: t_k,
                lwc_kg_m3: 0.0,
                u_inf_ms: 0.0,
                ..Default::default()
            };
            let res = solve_messinger_panel(&p, &cond, 0.0, t_k);
            assert!(res.t_surface_k.is_finite() && res.ice_thickness_m == 0.0);
        }
        // Empty branch & empty IPS
        let empty = solve_messinger_branch(&[], &IcingConditions::default());
        assert_eq!(empty.dominant_regime, IcingRegime::Dry);
        let empty_ips = design_anti_icing_ips(
            &[],
            &IcingConditions::default(),
            IpsMode::FullyEvaporative,
            None,
        );
        assert_eq!(empty_ips.required_power_kw_per_m, 0.0);

        // Empty particle arrays for beta & grade efficiency
        let (b0, tmax, bins) = evaluate_cylinder_beta(&[], 0.1, 10.0, 10.0, 5.0, 12);
        assert_eq!(b0, 0.0);
        assert_eq!(tmax, 0.0);
        assert_eq!(bins.len(), 12);
        assert!(evaluate_panel_beta(&[], 0.1, &[]).is_empty());
        let (ge, d50) = evaluate_grade_efficiency(&[], &[]);
        assert!(ge.is_empty() && d50.is_none());
    }
}
