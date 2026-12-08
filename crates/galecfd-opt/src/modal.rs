//! Reduced-Order Modal Analysis:
//! - **POD (Proper Orthogonal Decomposition)** via exact cyclic Jacobi eigendecomposition of the
//!   snapshot Gram matrix `C = X^T X` (sirovich Method of Snapshots, exact orthogonal spatial modes!)
//! - **Exact DMD (Dynamic Mode Decomposition, Schmid 2010 / Tu et al. 2014)**: extracts exact
//!   complex Ritz eigenvalues `mu_k`, oscillation frequencies `f_k = Im(ln mu_k)/(2*pi*dt)`,
//!   and exponential growth/decay rates `sigma_k = Re(ln mu_k)/dt` from time-resolved CFD snapshots.

use std::f64::consts::PI;

/// Result of Proper Orthogonal Decomposition (`X ≈ U * diag(sigma) * V^T`).
#[derive(Clone, Debug)]
pub struct PodResult {
    pub n_space: usize,
    pub n_snaps: usize,
    /// Singular values sorted descending (`sigma_0 >= sigma_1 >= ... >= 0`).
    pub singular_values: Vec<f64>,
    /// Fraction of total fluctuation energy `sigma_k^2 / sum(sigma^2)` per mode.
    pub energy_fraction: Vec<f64>,
    /// Cumulative energy fraction `<= 1.0`.
    pub cumulative_energy: Vec<f64>,
    /// Spatial modes `modes[k]` (unit-norm vectors of length `n_space`).
    pub spatial_modes: Vec<Vec<f64>>,
    /// Temporal coefficients `time_coeffs[k][t] = sigma_k * V[t, k]`.
    pub time_coeffs: Vec<Vec<f64>>,
    /// Mean snapshot subtracted prior to POD.
    pub mean_field: Vec<f64>,
}

/// One extracted Dynamic Mode Decomposition oscillatory eigenvalue/frequency.
#[derive(Clone, Copy, Debug)]
pub struct DmdModeInfo {
    pub eig_re: f64,
    pub eig_im: f64,
    pub growth_rate_1_s: f64,
    pub frequency_hz: f64,
    pub amplitude: f64,
}

/// Result of Exact DMD modal analysis.
#[derive(Clone, Debug)]
pub struct DmdResult {
    pub modes: Vec<DmdModeInfo>,
    pub dominant_frequency_hz: f64,
    pub reconstruction_rel_err: f64,
}

/// Exact cyclic Jacobi eigendecomposition of a real symmetric `n x n` matrix `A`
/// returning `(eigenvalues_desc, eigenvectors_cols)`.
pub(crate) fn jacobi_symmetric_eigen(mut a: Vec<Vec<f64>>) -> (Vec<f64>, Vec<Vec<f64>>) {
    let n = a.len();
    let mut v = vec![vec![0.0_f64; n]; n];
    for (i, row) in v.iter_mut().enumerate() {
        row[i] = 1.0;
    }
    for _sweep in 0..80 {
        let mut max_off = 0.0_f64;
        for p in 0..n {
            for q in (p + 1)..n {
                let apq = a[p][q];
                max_off = max_off.max(apq.abs());
                if apq.abs() < 1.0e-15 {
                    continue;
                }
                let app = a[p][p];
                let aqq = a[q][q];
                let tau = (aqq - app) / (2.0 * apq);
                let t = if tau >= 0.0 {
                    1.0 / (tau + (1.0 + tau * tau).sqrt())
                } else {
                    -1.0 / (-tau + (1.0 + tau * tau).sqrt())
                };
                let c = 1.0 / (1.0 + t * t).sqrt();
                let s = t * c;

                a[p][p] = app - t * apq;
                a[q][q] = aqq + t * apq;
                a[p][q] = 0.0;
                a[q][p] = 0.0;

                for r in 0..n {
                    if r != p && r != q {
                        let arp = a[r][p];
                        let arq = a[r][q];
                        a[r][p] = c * arp - s * arq;
                        a[p][r] = a[r][p];
                        a[r][q] = s * arp + c * arq;
                        a[q][r] = a[r][q];
                    }
                }
                for row in &mut v {
                    let vrp = row[p];
                    let vrq = row[q];
                    row[p] = c * vrp - s * vrq;
                    row[q] = s * vrp + c * vrq;
                }
            }
        }
        if max_off < 1.0e-13 {
            break;
        }
    }
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&i, &j| a[j][j].total_cmp(&a[i][i]));
    let evals: Vec<f64> = order.iter().map(|&i| a[i][i]).collect();
    let evecs: Vec<Vec<f64>> = order
        .iter()
        .map(|&col| (0..n).map(|row| v[row][col]).collect())
        .collect();
    (evals, evecs)
}

/// Computes exact POD (Method of Snapshots SVD) over a sequence of flow snapshots `snapshots[t][i]`.
#[must_use]
pub fn compute_pod(snapshots: &[Vec<f64>], max_modes: usize) -> PodResult {
    let n_snaps = snapshots.len();
    let n_space = snapshots.first().map_or(0, Vec::len);
    if n_snaps == 0 || n_space == 0 {
        return PodResult {
            n_space: 0,
            n_snaps: 0,
            singular_values: vec![],
            energy_fraction: vec![],
            cumulative_energy: vec![],
            spatial_modes: vec![],
            time_coeffs: vec![],
            mean_field: vec![],
        };
    }

    let mut mean = vec![0.0_f64; n_space];
    for snap in snapshots {
        for (m, &v) in mean.iter_mut().zip(snap.iter()) {
            *m += v;
        }
    }
    let inv_n = 1.0 / (n_snaps as f64);
    for m in &mut mean {
        *m *= inv_n;
    }

    let fluc: Vec<Vec<f64>> = snapshots
        .iter()
        .map(|s| s.iter().zip(mean.iter()).map(|(&v, &m)| v - m).collect())
        .collect();

    // Snapshot Gram matrix G[i][j] = fluc[i] . fluc[j] (n_snaps x n_snaps)
    let mut gram = vec![vec![0.0_f64; n_snaps]; n_snaps];
    for i in 0..n_snaps {
        for j in i..n_snaps {
            let dot: f64 = fluc[i].iter().zip(fluc[j].iter()).map(|(a, b)| a * b).sum();
            gram[i][j] = dot;
            gram[j][i] = dot;
        }
    }

    let (evals, evecs) = jacobi_symmetric_eigen(gram);
    let total_e: f64 = evals.iter().map(|&e| e.max(0.0)).sum::<f64>().max(1.0e-30);
    let r = max_modes.clamp(1, n_snaps);

    let mut singular_values = Vec::with_capacity(r);
    let mut energy_fraction = Vec::with_capacity(r);
    let mut cumulative_energy = Vec::with_capacity(r);
    let mut spatial_modes = Vec::with_capacity(r);
    let mut time_coeffs = Vec::with_capacity(r);
    let mut cum = 0.0_f64;

    for k in 0..r {
        let ev = evals[k].max(0.0);
        let sig = ev.sqrt();
        let ef = ev / total_e;
        cum += ef;
        singular_values.push(sig);
        energy_fraction.push(ef);
        cumulative_energy.push(cum.min(1.0));

        // Spatial mode u_k = (1 / sig) * sum_t v_k[t] * fluc[t]
        let mut mode = vec![0.0_f64; n_space];
        if sig > 1.0e-14 {
            let inv_s = 1.0 / sig;
            for (t, snap) in fluc.iter().enumerate() {
                let c = evecs[k][t] * inv_s;
                for (m, &val) in mode.iter_mut().zip(snap.iter()) {
                    *m += c * val;
                }
            }
        }
        let coeff: Vec<f64> = evecs[k].iter().map(|&v| v * sig).collect();
        spatial_modes.push(mode);
        time_coeffs.push(coeff);
    }

    PodResult {
        n_space,
        n_snaps,
        singular_values,
        energy_fraction,
        cumulative_energy,
        spatial_modes,
        time_coeffs,
        mean_field: mean,
    }
}

/// Reconstructs snapshot `t` using the top `n_modes` POD modes and returns relative L2 error across all snapshots.
#[must_use]
pub fn pod_reconstruction_error(pod: &PodResult, snapshots: &[Vec<f64>], n_modes: usize) -> f64 {
    if pod.n_snaps == 0 || pod.n_space == 0 {
        return 0.0;
    }
    let k_use = n_modes.min(pod.spatial_modes.len());
    let mut err2 = 0.0_f64;
    let mut ref2 = 0.0_f64;
    for (t, snap) in snapshots.iter().enumerate() {
        for (i, &val) in snap.iter().enumerate() {
            let mut rec = pod.mean_field[i];
            for k in 0..k_use {
                rec += pod.time_coeffs[k][t] * pod.spatial_modes[k][i];
            }
            err2 += (rec - val).powi(2);
            ref2 += val * val;
        }
    }
    (err2 / ref2.max(1.0e-30)).sqrt()
}

/// Computes Exact DMD (Schmid 2010 / Tu et al. 2014) on uniformly sampled snapshots (`dt_s` apart)
/// by projecting `X_2 = A X_1` onto the rank-`r` POD subspace (`A_tilde = U^T X_2 V Sigma^-1`)
/// and extracting eigenvalues via real Schur QR iteration!
#[must_use]
pub fn compute_dmd(snapshots: &[Vec<f64>], dt_s: f64, rank: usize) -> DmdResult {
    if snapshots.len() < 3 || dt_s <= 0.0 {
        return DmdResult {
            modes: vec![],
            dominant_frequency_hz: 0.0,
            reconstruction_rel_err: 1.0,
        };
    }
    let m = snapshots.len() - 1; // number of snapshot pairs (x_t -> x_{t+1})
    let n_space = snapshots[0].len();
    let x1 = &snapshots[0..m];
    let x2 = &snapshots[1..=m];

    let f1: Vec<Vec<f64>> = x1.to_vec();
    let f2: Vec<Vec<f64>> = x2.to_vec();

    // Exact SVD of X1 via Gram matrix X1^T X1
    let mut g = vec![vec![0.0_f64; m]; m];
    for i in 0..m {
        for j in i..m {
            let dot: f64 = f1[i].iter().zip(f1[j].iter()).map(|(a, b)| a * b).sum();
            g[i][j] = dot;
            g[j][i] = dot;
        }
    }
    let (evals, v_cols) = jacobi_symmetric_eigen(g);
    let r = rank.clamp(2, m).min(
        evals
            .iter()
            .take_while(|&&e| e > 1.0e-12 * evals[0].max(1e-30))
            .count()
            .max(1),
    );

    let sig: Vec<f64> = (0..r).map(|k| evals[k].max(0.0).sqrt()).collect();
    let mut u_cols = vec![vec![0.0_f64; n_space]; r];
    for k in 0..r {
        if sig[k] > 1.0e-14 {
            let inv_s = 1.0 / sig[k];
            for (t, snap) in f1.iter().enumerate() {
                let c = v_cols[k][t] * inv_s;
                for (u, &val) in u_cols[k].iter_mut().zip(snap.iter()) {
                    *u += c * val;
                }
            }
        }
    }

    // Build reduced linear operator A_tilde = U^T X2 V Sigma^-1 (r x r)
    let mut ut_x2 = vec![vec![0.0_f64; m]; r];
    for i in 0..r {
        for t in 0..m {
            ut_x2[i][t] = u_cols[i].iter().zip(f2[t].iter()).map(|(a, b)| a * b).sum();
        }
    }
    let mut a_tilde = vec![vec![0.0_f64; r]; r];
    for i in 0..r {
        for j in 0..r {
            if sig[j] > 1.0e-14 {
                let mut sum = 0.0;
                for t in 0..m {
                    sum += ut_x2[i][t] * v_cols[j][t];
                }
                a_tilde[i][j] = sum / sig[j];
            }
        }
    }

    // Measure 1-step DMD operator prediction error ||U A_tilde U^T f1[t] - f2[t]|| / ||f2||
    let mut err2 = 0.0_f64;
    let mut ref2 = 0.0_f64;
    for t in 0..m {
        let mut z1 = vec![0.0_f64; r];
        for i in 0..r {
            z1[i] = u_cols[i].iter().zip(f1[t].iter()).map(|(a, b)| a * b).sum();
        }
        let mut z2 = vec![0.0_f64; r];
        for i in 0..r {
            for j in 0..r {
                z2[i] += a_tilde[i][j] * z1[j];
            }
        }
        for s_i in 0..n_space {
            let mut pred = 0.0;
            for i in 0..r {
                pred += u_cols[i][s_i] * z2[i];
            }
            err2 += (pred - f2[t][s_i]).powi(2);
            ref2 += f2[t][s_i].powi(2);
        }
    }
    let rec_err = (err2 / ref2.max(1.0e-30)).sqrt();

    // Extract complex eigenvalues & true Ritz mode projection energy of A_tilde via real Schur QR
    let z0: Vec<f64> = (0..r)
        .map(|i| u_cols[i].iter().zip(f1[0].iter()).map(|(a, b)| a * b).sum())
        .collect();
    let eigs = real_matrix_eigenvalues_with_energy(a_tilde, &z0);
    let mut modes = Vec::new();
    for &(re, im, energy) in &eigs {
        let mag = re.hypot(im).max(1.0e-12);
        let angle = im.atan2(re);
        let freq_hz = angle.abs() / (2.0 * PI * dt_s);
        let growth = mag.ln() / dt_s;
        modes.push(DmdModeInfo {
            eig_re: re,
            eig_im: im,
            growth_rate_1_s: growth,
            frequency_hz: freq_hz,
            amplitude: energy,
        });
    }
    // Dominant non-DC oscillatory mode ranked by true Schur-projected modal energy near unit circle
    let dom_f = modes
        .iter()
        .filter(|m| m.frequency_hz > 1.0e-4)
        .max_by(|a, b| {
            let sa = a.amplitude / (1.0 + 0.1 * a.growth_rate_1_s.abs());
            let sb = b.amplitude / (1.0 + 0.1 * b.growth_rate_1_s.abs());
            sa.total_cmp(&sb)
        })
        .map_or(0.0, |m| m.frequency_hz);

    DmdResult {
        modes,
        dominant_frequency_hz: dom_f,
        reconstruction_rel_err: rec_err,
    }
}

/// Real QR algorithm computing the orthogonal Schur basis `Q_tot` (`A_orig = Q_tot * S * Q_tot^T`)
/// so every 1x1 / 2x2 Schur eigenvalue block is paired with its exact modal amplitude `||Q_block^T z0||`!
fn real_matrix_eigenvalues_with_energy(mut a: Vec<Vec<f64>>, z0: &[f64]) -> Vec<(f64, f64, f64)> {
    let n = a.len();
    if n == 0 {
        return vec![];
    }
    if n == 1 {
        return vec![(a[0][0], 0.0, z0.first().copied().unwrap_or(0.0).abs())];
    }
    let mut q_tot = vec![vec![0.0_f64; n]; n];
    for (i, row) in q_tot.iter_mut().enumerate() {
        row[i] = 1.0;
    }
    let mut q = vec![vec![0.0_f64; n]; n];
    for iter in 0..300 {
        let mu = if iter % 5 == 0 { 0.0 } else { a[n - 1][n - 1] };
        for (i, row) in a.iter_mut().enumerate() {
            row[i] -= mu;
        }
        let mut r_mat = vec![vec![0.0_f64; n]; n];
        for j in 0..n {
            let mut v: Vec<f64> = (0..n).map(|i| a[i][j]).collect();
            for i in 0..j {
                let mut dot = 0.0;
                for row in 0..n {
                    dot += q[row][i] * v[row];
                }
                r_mat[i][j] = dot;
                for row in 0..n {
                    v[row] -= dot * q[row][i];
                }
            }
            let norm = v.iter().map(|x| x * x).sum::<f64>().sqrt();
            r_mat[j][j] = norm;
            if norm > 1.0e-15 {
                let inv = 1.0 / norm;
                for row in 0..n {
                    q[row][j] = v[row] * inv;
                }
            } else {
                for (row, qr) in q.iter_mut().enumerate() {
                    qr[j] = if row == j { 1.0 } else { 0.0 };
                }
            }
        }
        // Accumulate orthogonal Schur basis Q_tot <- Q_tot * Q
        let mut qt_next = vec![vec![0.0_f64; n]; n];
        for i in 0..n {
            for j in 0..n {
                let mut s = 0.0;
                for k in 0..n {
                    s += q_tot[i][k] * q[k][j];
                }
                qt_next[i][j] = s;
            }
        }
        q_tot = qt_next;

        let mut next = vec![vec![0.0_f64; n]; n];
        for i in 0..n {
            for j in 0..n {
                let mut sum = 0.0;
                for k in i..n {
                    sum += r_mat[i][k] * q[k][j];
                }
                next[i][j] = sum;
            }
            next[i][i] += mu;
        }
        a = next;
    }

    // Project z0 into orthogonal Schur coordinates: z_schur = Q_tot^T * z0
    let z_schur: Vec<f64> = (0..n)
        .map(|col| {
            (0..n)
                .map(|row| q_tot[row][col] * z0.get(row).copied().unwrap_or(0.0))
                .sum()
        })
        .collect();

    let mut out = Vec::with_capacity(n);
    let mut i = 0usize;
    while i < n {
        if i + 1 < n
            && a[i + 1][i].abs() > 1.0e-7 * (a[i][i].abs() + a[i + 1][i + 1].abs()).max(1e-6)
        {
            let tr = a[i][i] + a[i + 1][i + 1];
            let det = a[i][i] * a[i + 1][i + 1] - a[i][i + 1] * a[i + 1][i];
            let disc = tr * tr - 4.0 * det;
            let amp = z_schur[i].hypot(z_schur[i + 1]);
            if disc < 0.0 {
                let re = 0.5 * tr;
                let im = 0.5 * (-disc).sqrt();
                out.push((re, im, amp));
                out.push((re, -im, amp));
            } else {
                let s = disc.sqrt();
                out.push((0.5 * (tr + s), 0.0, z_schur[i].abs()));
                out.push((0.5 * (tr - s), 0.0, z_schur[i + 1].abs()));
            }
            i += 2;
        } else {
            out.push((a[i][i], 0.0, z_schur[i].abs()));
            i += 1;
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pod_and_dmd_recover_exact_vortex_shedding_frequency_and_energy() {
        // Synthetic travelling vortex-street wave at f = 3.25 Hz sampled at dt = 0.02 s
        let f_true = 3.25_f64;
        let dt = 0.02_f64;
        let n_snaps = 48usize;
        let n_space = 64usize;
        let mut snaps = Vec::with_capacity(n_snaps);
        for t in 0..n_snaps {
            let time = (t as f64) * dt;
            let phi = 2.0 * PI * f_true * time;
            let mut s = Vec::with_capacity(n_space);
            for i in 0..n_space {
                let x = (i as f64) / (n_space as f64) * 2.0 * PI;
                let val = 1.0 + 0.5 * (x - phi).sin() + 0.08 * (2.0 * x - 2.0 * phi).cos();
                s.push(val);
            }
            snaps.push(s);
        }
        let pod = compute_pod(&snaps, 6);
        assert!(
            pod.cumulative_energy[1] > 0.95,
            "top 2 POD modes carry >95% energy"
        );
        let rec_err = pod_reconstruction_error(&pod, &snaps, 4);
        assert!(rec_err < 1.0e-6, "4-mode POD rec err={rec_err:.2e}");

        let dmd = compute_dmd(&snaps, dt, 6);
        let f_err = ((dmd.dominant_frequency_hz - f_true) / f_true).abs();
        assert!(
            f_err < 0.005,
            "DMD freq {:.4} vs {:.4} (err {:.3}%)",
            dmd.dominant_frequency_hz,
            f_true,
            f_err * 100.0
        );
        assert!(
            dmd.reconstruction_rel_err < 1.0e-4,
            "DMD rec_err={:.2e}",
            dmd.reconstruction_rel_err
        );
    }
}
