//! `galecfd-opt`: Stage 8 (`v1.8`) Auto-Design Optimization (CST/FFD/NSGA-II),
//! POD/DMD Modal Analysis, RBF/Sobol/Neural MLP Surrogate & FNO `.npy` Export.

pub mod modal;
pub mod module;
pub mod nsga2;
pub mod parameterize;
pub mod surrogate;

pub use modal::{
    compute_dmd, compute_pod, pod_reconstruction_error, DmdModeInfo, DmdResult, PodResult,
};
pub use module::OptModule;
pub use nsga2::{assign_ranks_and_crowding, dominates, nsga2_optimize, Candidate, Nsga2Config};
pub use parameterize::{bernstein, CstAirfoil, FfdLattice3D};
pub use surrogate::{
    compute_sobol_indices, export_npy_f32, NeuralPredictor, RbfSurrogate, SobolSensitivity,
};

#[cfg(test)]
mod edge_case_tests {
    use super::*;

    #[test]
    fn opt_extreme_and_empty_inputs_never_panic() {
        // Empty POD / DMD / RBF / MLP / NSGA-II / Sobol
        assert_eq!(compute_pod(&[], 4).n_snaps, 0);
        assert_eq!(compute_dmd(&[], 0.01, 4).modes.len(), 0);
        let rbf = RbfSurrogate::fit(&[], &[], 0.0, 0.0);
        assert!(rbf.predict(&[0.0]).is_finite());
        let mlp = NeuralPredictor::train(&[], &[], 4, 10, 0.01, 1);
        assert!(mlp.predict(&[0.0]).iter().all(|v| v.is_finite()));
        let sob = compute_sobol_indices(&[], &[], 10, |_| 0.0);
        assert!(sob.first_order.is_empty());
        let front = nsga2_optimize(
            &Nsga2Config {
                lower: vec![],
                upper: vec![],
                pop_size: 2,
                generations: 2,
                crossover_prob: 0.9,
                sbx_eta: 15.0,
                mut_eta: 20.0,
                seed: 1,
            },
            |_| (vec![0.0], 0.0),
        );
        assert!(front.is_empty());
    }
}
