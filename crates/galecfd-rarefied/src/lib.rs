//! GaleCFD Layer-2 `galecfd-rarefied` module (`v1.6`):
//! - Hybrid Compressible Subsonic HRR-CLBM (`Ma <= 0.65`, zero shocks) + Smooth Total-Energy PDE
//! - Transitional Turbulence (`Sigma` / `Vreman` / `DDES` + GPU Langtry–Menter `gamma-Re_theta`)
//! - GPU Curle / Farassat 1A FW-H Aeroacoustics (`SPL dB / dB(A)`, 1/3-octave, Beamforming)
//! - Seamless Rarefied & Space Ladder (`70-1500 km`: Maxwell Slip, GPU Bird DSMC, GPU BVH FMF)

pub mod acoustics;
pub mod compressible_subsonic;
pub mod dsmc;
pub mod fmf;
pub mod module;
pub mod transition;

pub use acoustics::{
    analyze_mic_signal, delay_and_sum_beamforming, iec61672_a_weighting_db, spl_db_from_rms,
    AcousticPanelGpu, GpuFwhAcoustics, MicAcousticSpectrum, ONE_THIRD_OCTAVE_CENTERS_HZ, P_REF_PA,
};
pub use compressible_subsonic::{
    build_naca0012_2d_sdf, isentropic_area_ratio, isentropic_p_over_p0, isentropic_t_over_t0,
    karman_tsien_cp, maxwell_slip_poiseuille_ratio, maxwell_slip_reflection_weight,
    prandtl_glauert_factor, smoluchowski_temperature_jump, GpuSubsonicSolver, SubsonicConfig,
    SubsonicTelemetry, LATTICE_CS2, MAX_SUBSONIC_MA_INF, TRANSONIC_MA_GUARD,
};
pub use dsmc::{
    couette_free_molecular_shear, lees_liu_couette_shear_ratio, DsmcConfig, DsmcGasSpec, DsmcMode,
    DsmcResult, GpuDsmcSolver, K_BOLTZMANN,
};
pub use fmf::{
    generate_cubesat_3u_mesh, leo_circular_velocity, orbital_decay_m_per_day,
    sentman_sphere_cd_exact, FmfModel, FmfSpacecraftResult, GpuFmfSolver, OrbitalEnvironment,
    MU_EARTH, R_EARTH_M, SIGMA_SB, SOLAR_CONSTANT_WM2,
};
pub use module::RarefiedModule;
pub use transition::{
    build_eppler_e387_sdf, eppler_e387_surface, langtry_menter_re_theta_t, sigma_sgs_operator,
    vreman_sgs_eddy_viscosity, GpuTransitionSolver, SgsTransitionModel, TransitionConfig,
    TransitionSummary,
};

#[cfg(test)]
mod edge_case_tests {
    use super::*;

    #[test]
    fn rarefied_edge_cases_never_panic_or_produce_nan() {
        assert!(prandtl_glauert_factor(-1.0).is_finite());
        assert!(prandtl_glauert_factor(0.99).is_finite());
        assert!(karman_tsien_cp(-5.0, 0.99).is_finite());
        assert!(isentropic_t_over_t0(0.0, 1.4).is_finite());
        assert!(isentropic_p_over_p0(0.0, 1.4).is_finite());
        assert!(maxwell_slip_reflection_weight(-0.1, 0.0, 0.0, 0.5).is_finite());
        assert!(smoluchowski_temperature_jump(0.0, 0.0, 0.0, 0.0, 0.0, 0.0).is_finite());
        assert!(sigma_sgs_operator([[0.0; 3]; 3]).is_finite());
        assert!(vreman_sgs_eddy_viscosity([[0.0; 3]; 3], 0.07).is_finite());
        assert!(langtry_menter_re_theta_t(0.0).is_finite());
        assert!(iec61672_a_weighting_db(0.0).is_finite());
        assert!(spl_db_from_rms(0.0).is_finite());
        assert!(analyze_mic_signal(&[], 0.0).oaspl_db.is_finite());
        assert!(delay_and_sum_beamforming(&[], &[], &[[0.0; 3]], 0.0, 0.0)[0].is_finite());
        assert!(sentman_sphere_cd_exact(0.0, 0.0, 0.0, 0.0).is_finite());
        assert!(orbital_decay_m_per_day(0.0, 0.0, 0.0).is_finite());
        assert!(lees_liu_couette_shear_ratio(0.0).is_finite());
    }
}
