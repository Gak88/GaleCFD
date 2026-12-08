//! Surrogate Modeling, Global Sensitivity, Pure-Rust Neural MLP Predictor & FNO/GNN `.npy` Export:
//! - Gaussian / Multiquadric Radial Basis Function (`RbfSurrogate`) response surface
//! - Saltelli / Sobol First-Order (`S_i`) & Total-Effect (`S_Ti`) variance-based sensitivity indices
//! - Pure-Rust 2-hidden-layer `tanh` Neural MLP Predictor (`NeuralPredictor`, Adam optimizer) for
//!   millisecond live UI preview of `(Cl, Cd, T_max)` during geometry slider exploration
//! - NumPy v1.0 `.npy` binary `float32` tensor serializer (`export_npy_f32`) for PyTorch/JAX FNO/GNN

/// Gaussian Radial Basis Function surrogate model (`y(x) = sum_i w_i * exp(-||x - c_i||^2 / (2 * l^2))`).
#[derive(Clone, Debug)]
pub struct RbfSurrogate {
    centers: Vec<Vec<f64>>,
    weights: Vec<f64>,
    mean_y: f64,
    length_scale: f64,
}

impl RbfSurrogate {
    /// Fits an RBF surrogate to training samples `(xs, ys)` with Tikhonov ridge `lambda`.
    #[must_use]
    pub fn fit(xs: &[Vec<f64>], ys: &[f64], length_scale: f64, ridge: f64) -> Self {
        let n = xs.len().min(ys.len());
        if n == 0 {
            return Self {
                centers: vec![],
                weights: vec![],
                mean_y: 0.0,
                length_scale: 1.0,
            };
        }
        let l = length_scale.max(1.0e-4);
        let inv_2l2 = 0.5 / (l * l);
        let mean_y = ys[..n].iter().sum::<f64>() / (n as f64);

        let mut a = vec![vec![0.0_f64; n]; n];
        let mut b = vec![0.0_f64; n];
        for i in 0..n {
            b[i] = ys[i] - mean_y;
            for j in 0..n {
                let d2: f64 = xs[i]
                    .iter()
                    .zip(xs[j].iter())
                    .map(|(u, v)| (u - v) * (u - v))
                    .sum();
                a[i][j] = (-d2 * inv_2l2).exp();
            }
            a[i][i] += ridge.max(1.0e-9);
        }
        let weights = solve_dense_linear(a, b);
        Self {
            centers: xs[..n].to_vec(),
            weights,
            mean_y,
            length_scale: l,
        }
    }

    #[must_use]
    pub fn predict(&self, x: &[f64]) -> f64 {
        let inv_2l2 = 0.5 / (self.length_scale * self.length_scale);
        let mut y = self.mean_y;
        for (c, &w) in self.centers.iter().zip(self.weights.iter()) {
            let d2: f64 = c.iter().zip(x.iter()).map(|(u, v)| (u - v) * (u - v)).sum();
            y += w * (-d2 * inv_2l2).exp();
        }
        y
    }
}

fn solve_dense_linear(mut a: Vec<Vec<f64>>, mut b: Vec<f64>) -> Vec<f64> {
    let n = b.len();
    for k in 0..n {
        let mut piv = k;
        let mut mv = a[k][k].abs();
        for (i, row) in a.iter().enumerate().skip(k + 1) {
            if row[k].abs() > mv {
                mv = row[k].abs();
                piv = i;
            }
        }
        if mv < 1.0e-24 {
            continue;
        }
        if piv != k {
            a.swap(k, piv);
            b.swap(k, piv);
        }
        let inv_d = 1.0 / a[k][k];
        for i in (k + 1)..n {
            let f = a[i][k] * inv_d;
            for j in k..n {
                a[i][j] -= f * a[k][j];
            }
            b[i] -= f * b[k];
        }
    }
    let mut x = vec![0.0_f64; n];
    for i in (0..n).rev() {
        let mut s = b[i];
        for j in (i + 1)..n {
            s -= a[i][j] * x[j];
        }
        x[i] = if a[i][i].abs() > 1.0e-24 {
            s / a[i][i]
        } else {
            0.0
        };
    }
    x
}

/// First-order (`S_i`) and total-effect (`S_Ti`) Sobol variance-based sensitivity indices.
#[derive(Clone, Debug)]
pub struct SobolSensitivity {
    pub first_order: Vec<f64>,
    pub total_effect: Vec<f64>,
}

/// Computes Saltelli/Jansen (2010) Sobol sensitivity indices over `x in [lower, upper]^d`.
#[must_use]
pub fn compute_sobol_indices<F>(
    lower: &[f64],
    upper: &[f64],
    n_samples: usize,
    eval: F,
) -> SobolSensitivity
where
    F: Fn(&[f64]) -> f64,
{
    let d = lower.len().min(upper.len());
    let n = n_samples.clamp(64, 16_384);
    if d == 0 {
        return SobolSensitivity {
            first_order: vec![],
            total_effect: vec![],
        };
    }
    // Deterministic Halton quasi-random sequences for two independent sample matrices A and B
    const PRIMES: [u64; 16] = [2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53];
    let halton = |mut idx: u64, base: u64| -> f64 {
        let mut f = 1.0_f64;
        let mut r = 0.0_f64;
        while idx > 0 {
            f /= base as f64;
            r += f * ((idx % base) as f64);
            idx /= base;
        }
        r
    };

    let mut mat_a = vec![vec![0.0_f64; d]; n];
    let mut mat_b = vec![vec![0.0_f64; d]; n];
    for s in 0..n {
        for j in 0..d {
            let lo = lower[j].min(upper[j]);
            let hi = upper[j].max(lower[j]);
            let ba = PRIMES[(2 * j) % PRIMES.len()];
            let bb = PRIMES[(2 * j + 1) % PRIMES.len()];
            mat_a[s][j] = lo + halton((s + 1) as u64, ba) * (hi - lo);
            mat_b[s][j] = lo + halton((s + 1) as u64, bb) * (hi - lo);
        }
    }

    let ya: Vec<f64> = mat_a.iter().map(|x| eval(x)).collect();
    let yb: Vec<f64> = mat_b.iter().map(|x| eval(x)).collect();
    let all_mean = (ya.iter().sum::<f64>() + yb.iter().sum::<f64>()) / ((2 * n) as f64);
    let var_y = (ya
        .iter()
        .chain(yb.iter())
        .map(|&y| (y - all_mean).powi(2))
        .sum::<f64>()
        / ((2 * n) as f64))
        .max(1.0e-18);

    let mut s1 = vec![0.0_f64; d];
    let mut st = vec![0.0_f64; d];
    for j in 0..d {
        let mut sum_s1 = 0.0_f64;
        let mut sum_st = 0.0_f64;
        let mut x_ab = vec![0.0_f64; d];
        for s in 0..n {
            x_ab.copy_from_slice(&mat_a[s]);
            x_ab[j] = mat_b[s][j];
            let yab = eval(&x_ab);
            // Saltelli (2010) / Jansen (1999) low-variance estimators
            sum_s1 += yb[s] * (yab - ya[s]);
            sum_st += (ya[s] - yab).powi(2);
        }
        s1[j] = (sum_s1 / ((n as f64) * var_y)).clamp(0.0, 1.0);
        st[j] = (sum_st / (2.0 * (n as f64) * var_y)).clamp(0.0, 1.0);
    }

    SobolSensitivity {
        first_order: s1,
        total_effect: st,
    }
}

/// Lightweight pure-Rust 2-hidden-layer `tanh` Neural MLP Surrogate Predictor
/// for sub-millisecond live aerodynamic/thermal preview `(Cl, Cd, T_max)`!
#[derive(Clone, Debug)]
pub struct NeuralPredictor {
    in_dim: usize,
    h_dim: usize,
    out_dim: usize,
    x_mean: Vec<f64>,
    x_std: Vec<f64>,
    y_mean: Vec<f64>,
    y_std: Vec<f64>,
    w1: Vec<f64>, // h_dim * in_dim
    b1: Vec<f64>, // h_dim
    w2: Vec<f64>, // h_dim * h_dim
    b2: Vec<f64>, // h_dim
    w3: Vec<f64>, // out_dim * h_dim
    b3: Vec<f64>, // out_dim
}

impl NeuralPredictor {
    /// Trains a compact 2-hidden-layer `tanh` MLP via Adam on `(xs, ys)` with z-score normalization.
    #[must_use]
    pub fn train(
        xs: &[Vec<f64>],
        ys: &[Vec<f64>],
        hidden: usize,
        epochs: usize,
        lr: f64,
        seed: u64,
    ) -> Self {
        let n = xs.len().min(ys.len());
        let in_dim = xs.first().map_or(1, Vec::len).max(1);
        let out_dim = ys.first().map_or(1, Vec::len).max(1);
        let h_dim = hidden.clamp(4, 64);

        let mut x_mean = vec![0.0_f64; in_dim];
        let mut x_std = vec![1.0_f64; in_dim];
        let mut y_mean = vec![0.0_f64; out_dim];
        let mut y_std = vec![1.0_f64; out_dim];

        if n > 0 {
            for s in 0..n {
                for j in 0..in_dim {
                    x_mean[j] += xs[s][j];
                }
                for j in 0..out_dim {
                    y_mean[j] += ys[s][j];
                }
            }
            for m in &mut x_mean {
                *m /= n as f64;
            }
            for m in &mut y_mean {
                *m /= n as f64;
            }
            for s in 0..n {
                for j in 0..in_dim {
                    x_std[j] += (xs[s][j] - x_mean[j]).powi(2);
                }
                for j in 0..out_dim {
                    y_std[j] += (ys[s][j] - y_mean[j]).powi(2);
                }
            }
            for sd in &mut x_std {
                *sd = ((*sd - 1.0).max(0.0) / (n as f64)).sqrt().max(1.0e-6);
            }
            for sd in &mut y_std {
                *sd = ((*sd - 1.0).max(0.0) / (n as f64)).sqrt().max(1.0e-6);
            }
        }

        let mut state = seed ^ 0x517C_C1B7_2722_0A95;
        let mut next_r = || -> f64 {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (((state >> 11) as f64) / ((1u64 << 53) as f64)) * 2.0 - 1.0
        };

        let s1 = (2.0 / ((in_dim + h_dim) as f64)).sqrt();
        let s2 = (2.0 / ((2 * h_dim) as f64)).sqrt();
        let s3 = (2.0 / ((h_dim + out_dim) as f64)).sqrt();

        let mut w1: Vec<f64> = (0..(h_dim * in_dim)).map(|_| next_r() * s1).collect();
        let mut b1 = vec![0.0_f64; h_dim];
        let mut w2: Vec<f64> = (0..(h_dim * h_dim)).map(|_| next_r() * s2).collect();
        let mut b2 = vec![0.0_f64; h_dim];
        let mut w3: Vec<f64> = (0..(out_dim * h_dim)).map(|_| next_r() * s3).collect();
        let mut b3 = vec![0.0_f64; out_dim];

        let n_params = w1.len() + b1.len() + w2.len() + b2.len() + w3.len() + b3.len();
        let mut m_adam = vec![0.0_f64; n_params];
        let mut v_adam = vec![0.0_f64; n_params];

        let xn: Vec<Vec<f64>> = (0..n)
            .map(|s| {
                (0..in_dim)
                    .map(|j| (xs[s][j] - x_mean[j]) / x_std[j])
                    .collect()
            })
            .collect();
        let yn: Vec<Vec<f64>> = (0..n)
            .map(|s| {
                (0..out_dim)
                    .map(|j| (ys[s][j] - y_mean[j]) / y_std[j])
                    .collect()
            })
            .collect();

        let mut h1 = vec![0.0_f64; h_dim];
        let mut h2 = vec![0.0_f64; h_dim];
        let mut pred = vec![0.0_f64; out_dim];
        let mut dh2 = vec![0.0_f64; h_dim];
        let mut dh1 = vec![0.0_f64; h_dim];

        for ep in 1..=epochs {
            if n == 0 {
                break;
            }
            let mut gw1 = vec![0.0_f64; w1.len()];
            let mut gb1 = vec![0.0_f64; b1.len()];
            let mut gw2 = vec![0.0_f64; w2.len()];
            let mut gb2 = vec![0.0_f64; b2.len()];
            let mut gw3 = vec![0.0_f64; w3.len()];
            let mut gb3 = vec![0.0_f64; b3.len()];

            for s in 0..n {
                for i in 0..h_dim {
                    let mut z = b1[i];
                    for j in 0..in_dim {
                        z += w1[i * in_dim + j] * xn[s][j];
                    }
                    h1[i] = z.tanh();
                }
                for i in 0..h_dim {
                    let mut z = b2[i];
                    for j in 0..h_dim {
                        z += w2[i * h_dim + j] * h1[j];
                    }
                    h2[i] = z.tanh();
                }
                for o in 0..out_dim {
                    let mut z = b3[o];
                    for j in 0..h_dim {
                        z += w3[o * h_dim + j] * h2[j];
                    }
                    pred[o] = z;
                }

                // Backpropagation
                let inv_n = 2.0 / ((n * out_dim) as f64);
                dh2.fill(0.0);
                for o in 0..out_dim {
                    let d_o = (pred[o] - yn[s][o]) * inv_n;
                    gb3[o] += d_o;
                    for j in 0..h_dim {
                        gw3[o * h_dim + j] += d_o * h2[j];
                        dh2[j] += d_o * w3[o * h_dim + j];
                    }
                }
                dh1.fill(0.0);
                for i in 0..h_dim {
                    let dz2 = dh2[i] * (1.0 - h2[i] * h2[i]);
                    gb2[i] += dz2;
                    for j in 0..h_dim {
                        gw2[i * h_dim + j] += dz2 * h1[j];
                        dh1[j] += dz2 * w2[i * h_dim + j];
                    }
                }
                for i in 0..h_dim {
                    let dz1 = dh1[i] * (1.0 - h1[i] * h1[i]);
                    gb1[i] += dz1;
                    for j in 0..in_dim {
                        gw1[i * in_dim + j] += dz1 * xn[s][j];
                    }
                }
            }

            // Adam parameter update
            let (b1_a, b2_a) = (0.9_f64, 0.999_f64);
            let bc1 = 1.0 - b1_a.powi(ep as i32);
            let bc2 = 1.0 - b2_a.powi(ep as i32);
            let mut offset = 0usize;
            for (params, grads) in [
                (&mut w1, &gw1),
                (&mut b1, &gb1),
                (&mut w2, &gw2),
                (&mut b2, &gb2),
                (&mut w3, &gw3),
                (&mut b3, &gb3),
            ] {
                for (p, &g) in params.iter_mut().zip(grads.iter()) {
                    let m = b1_a * m_adam[offset] + (1.0 - b1_a) * g;
                    let v = b2_a * v_adam[offset] + (1.0 - b2_a) * g * g;
                    m_adam[offset] = m;
                    v_adam[offset] = v;
                    *p -= lr * (m / bc1) / ((v / bc2).sqrt() + 1.0e-8);
                    offset += 1;
                }
            }
        }

        Self {
            in_dim,
            h_dim,
            out_dim,
            x_mean,
            x_std,
            y_mean,
            y_std,
            w1,
            b1,
            w2,
            b2,
            w3,
            b3,
        }
    }

    /// Runs sub-millisecond forward inference returning predicted targets `(e.g. [Cl, Cd, T_max])`.
    #[must_use]
    pub fn predict(&self, x: &[f64]) -> Vec<f64> {
        let mut h1 = vec![0.0_f64; self.h_dim];
        let mut h2 = vec![0.0_f64; self.h_dim];
        for (i, h1_i) in h1.iter_mut().enumerate().take(self.h_dim) {
            let mut z = self.b1[i];
            for j in 0..self.in_dim {
                let xj = x.get(j).copied().unwrap_or(0.0);
                z += self.w1[i * self.in_dim + j] * ((xj - self.x_mean[j]) / self.x_std[j]);
            }
            *h1_i = z.tanh();
        }
        for (i, h2_i) in h2.iter_mut().enumerate().take(self.h_dim) {
            let mut z = self.b2[i];
            for (j, &v) in h1.iter().enumerate() {
                z += self.w2[i * self.h_dim + j] * v;
            }
            *h2_i = z.tanh();
        }
        let mut out = vec![0.0_f64; self.out_dim];
        for (o, out_o) in out.iter_mut().enumerate().take(self.out_dim) {
            let mut z = self.b3[o];
            for (j, &v) in h2.iter().enumerate() {
                z += self.w3[o * self.h_dim + j] * v;
            }
            *out_o = z * self.y_std[o] + self.y_mean[o];
        }
        out
    }
}

/// Serializes an N-dimensional `f32` tensor into standard NumPy v1.0 `.npy` binary format
/// (`\x93NUMPY` magic + 64-byte-aligned little-endian `<f4` payload) for PyTorch/JAX FNO/GNN pipelines.
#[must_use]
pub fn export_npy_f32(shape: &[usize], data: &[f32]) -> Vec<u8> {
    let shape_str = if shape.len() == 1 {
        format!("({},)", shape[0])
    } else {
        let parts: Vec<String> = shape.iter().map(ToString::to_string).collect();
        format!("({})", parts.join(", "))
    };
    let mut header = format!("{{'descr': '<f4', 'fortran_order': False, 'shape': {shape_str}, }}");
    // Pad header so (10 + header_len) is a multiple of 64 bytes, ending with '\n'
    while (10 + header.len() + 1) % 64 != 0 {
        header.push(' ');
    }
    header.push('\n');
    let hlen = header.len() as u16;
    let mut out = Vec::with_capacity(10 + header.len() + data.len() * 4);
    out.extend_from_slice(b"\x93NUMPY");
    out.push(1);
    out.push(0);
    out.extend_from_slice(&hlen.to_le_bytes());
    out.extend_from_slice(header.as_bytes());
    for &v in data {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f64::consts::PI;

    #[test]
    fn rbf_mlp_sobol_ishigami_and_npy_export_are_accurate() {
        // 1. Exact Sobol Ishigami benchmark: f(x1,x2,x3) = sin(x1) + 7*sin(x2)^2 + 0.1*x3^4*sin(x1)
        //    Exact analytical indices: S1 = 0.3139, S2 = 0.4424, S3 = 0.0000, ST1 = 0.5576, ST2 = 0.4424, ST3 = 0.2437
        let sob = compute_sobol_indices(&[-PI, -PI, -PI], &[PI, PI, PI], 2048, |x| {
            x[0].sin() + 7.0 * x[1].sin().powi(2) + 0.1 * x[2].powi(4) * x[0].sin()
        });
        assert!(
            (sob.first_order[0] - 0.314).abs() < 0.04,
            "S1={:.3}",
            sob.first_order[0]
        );
        assert!(
            (sob.first_order[1] - 0.442).abs() < 0.04,
            "S2={:.3}",
            sob.first_order[1]
        );
        assert!(sob.first_order[2] < 0.04, "S3={:.3}", sob.first_order[2]);
        assert!(
            (sob.total_effect[2] - 0.244).abs() < 0.04,
            "ST3={:.3}",
            sob.total_effect[2]
        );

        // 2. RBF + Neural MLP surrogate accuracy on nonlinear aerodynamic polar (AoA, thickness) -> (Cl, Cd)
        let mut xs = Vec::new();
        let mut ys = Vec::new();
        let mut ys_cl = Vec::new();
        for ia in 0..9 {
            for it in 0..5 {
                let aoa = -2.0 + 1.5 * (ia as f64); // -2..10 deg
                let tc = 0.08 + 0.02 * (it as f64); // 8..16%
                let cl = 0.105 * aoa * (1.0 + 0.4 * tc);
                let cd = 0.012 + 0.08 * tc * tc + 0.018 * cl * cl;
                xs.push(vec![aoa, tc]);
                ys.push(vec![cl, cd]);
                ys_cl.push(cl);
            }
        }
        let rbf = RbfSurrogate::fit(&xs, &ys_cl, 2.5, 1.0e-6);
        let mlp = NeuralPredictor::train(&xs, &ys, 16, 450, 0.015, 7);
        let test_x = [4.5, 0.11];
        let cl_true = 0.105 * 4.5 * (1.0 + 0.4 * 0.11);
        let cd_true = 0.012 + 0.08 * 0.11 * 0.11 + 0.018 * cl_true * cl_true;
        assert!((rbf.predict(&test_x) - cl_true).abs() < 0.01);
        let mp = mlp.predict(&test_x);
        assert!(
            (mp[0] - cl_true).abs() < 0.02,
            "MLP Cl={:.4} vs {cl_true:.4}",
            mp[0]
        );
        assert!(
            (mp[1] - cd_true).abs() < 0.004,
            "MLP Cd={:.4} vs {cd_true:.4}",
            mp[1]
        );

        // 3. Valid NumPy v1.0 `.npy` header + payload length
        let payload = vec![1.0_f32, 2.0, 3.0, 4.0, 5.0, 6.0];
        let npy = export_npy_f32(&[2, 3], &payload);
        assert_eq!(&npy[0..6], b"\x93NUMPY");
        let hlen = u16::from_le_bytes([npy[8], npy[9]]) as usize;
        assert_eq!((10 + hlen) % 64, 0);
        assert_eq!(npy.len(), 10 + hlen + payload.len() * 4);
    }
}
