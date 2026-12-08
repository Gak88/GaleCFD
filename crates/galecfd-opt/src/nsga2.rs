//! Multi-Objective Evolutionary Optimization — **NSGA-II** (Deb, Pratap, Agarwal & Meyarivan 2002).
//!
//! Supports arbitrary real-valued design variables `x in [lo, hi]^d`, multi-objective minimization
//! `(f_1(x), ..., f_m(x))`, inequality constraint violation handling, fast non-dominated sorting
//! into Pareto fronts, crowding-distance diversity preservation, SBX crossover & polynomial mutation.

/// One evaluated candidate design in the NSGA-II population.
#[derive(Clone, Debug)]
pub struct Candidate {
    pub x: Vec<f64>,
    /// Objective values to MINIMIZE (negate objectives like `L/D` that should be maximized).
    pub objectives: Vec<f64>,
    /// Total constraint violation `>= 0.0` (`0.0` = strictly feasible).
    pub constraint_violation: f64,
    pub rank: usize,
    pub crowding_distance: f64,
}

/// Configuration for [`nsga2_optimize`].
#[derive(Clone, Debug)]
pub struct Nsga2Config {
    pub lower: Vec<f64>,
    pub upper: Vec<f64>,
    pub pop_size: usize,
    pub generations: usize,
    pub crossover_prob: f64,
    pub sbx_eta: f64,
    pub mut_eta: f64,
    pub seed: u64,
}

struct XorShift64(u64);
impl XorShift64 {
    fn next_u64(&mut self) -> u64 {
        let mut x = self.0.max(1);
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }
    fn next_f64(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
    }
}

/// Returns `true` iff candidate `a` Pareto-dominates `b` (constrained-domination rule of Deb 2002).
#[must_use]
pub fn dominates(a: &Candidate, b: &Candidate) -> bool {
    let a_feas = a.constraint_violation <= 0.0;
    let b_feas = b.constraint_violation <= 0.0;
    if a_feas && !b_feas {
        return true;
    }
    if !a_feas && b_feas {
        return false;
    }
    if !a_feas && !b_feas {
        return a.constraint_violation < b.constraint_violation;
    }
    let mut strictly_better = false;
    for (&fa, &fb) in a.objectives.iter().zip(b.objectives.iter()) {
        if fa > fb {
            return false;
        }
        if fa < fb {
            strictly_better = true;
        }
    }
    strictly_better
}

/// Fast non-dominated sorting into fronts `[F_0, F_1, ...]` with crowding distances assigned.
pub fn assign_ranks_and_crowding(pop: &mut [Candidate]) -> Vec<Vec<usize>> {
    let n = pop.len();
    let mut s_dom = vec![Vec::<usize>::new(); n];
    let mut n_dom = vec![0usize; n];
    let mut fronts: Vec<Vec<usize>> = Vec::new();
    let mut f0 = Vec::new();

    for p in 0..n {
        for q in 0..n {
            if p == q {
                continue;
            }
            if dominates(&pop[p], &pop[q]) {
                s_dom[p].push(q);
            } else if dominates(&pop[q], &pop[p]) {
                n_dom[p] += 1;
            }
        }
        if n_dom[p] == 0 {
            pop[p].rank = 0;
            f0.push(p);
        }
    }
    fronts.push(f0);

    let mut i = 0usize;
    while i < fronts.len() && !fronts[i].is_empty() {
        let mut next_f = Vec::new();
        for &p in &fronts[i] {
            for &q in &s_dom[p] {
                n_dom[q] = n_dom[q].saturating_sub(1);
                if n_dom[q] == 0 {
                    pop[q].rank = i + 1;
                    next_f.push(q);
                }
            }
        }
        i += 1;
        if !next_f.is_empty() {
            fronts.push(next_f);
        }
    }

    // Assign crowding distances within each Pareto front
    let n_obj = pop.first().map_or(0, |c| c.objectives.len());
    for front in &fronts {
        for &idx in front {
            pop[idx].crowding_distance = 0.0;
        }
        if front.len() <= 2 {
            for &idx in front {
                pop[idx].crowding_distance = f64::INFINITY;
            }
            continue;
        }
        for m in 0..n_obj {
            let mut order = front.clone();
            order.sort_by(|&a, &b| pop[a].objectives[m].total_cmp(&pop[b].objectives[m]));
            pop[order[0]].crowding_distance = f64::INFINITY;
            pop[*order.last().unwrap()].crowding_distance = f64::INFINITY;
            let f_min = pop[order[0]].objectives[m];
            let f_max = pop[*order.last().unwrap()].objectives[m];
            let span = (f_max - f_min).max(1.0e-12);
            for k in 1..(order.len() - 1) {
                if pop[order[k]].crowding_distance.is_finite() {
                    let prev = pop[order[k - 1]].objectives[m];
                    let next = pop[order[k + 1]].objectives[m];
                    pop[order[k]].crowding_distance += (next - prev) / span;
                }
            }
        }
    }
    fronts
}

/// Runs NSGA-II multi-objective optimization returning the final rank-0 Pareto front sorted by objective 0.
pub fn nsga2_optimize<F>(cfg: &Nsga2Config, eval: F) -> Vec<Candidate>
where
    F: Fn(&[f64]) -> (Vec<f64>, f64),
{
    let dim = cfg.lower.len().min(cfg.upper.len());
    if dim == 0 || cfg.pop_size < 4 {
        return Vec::new();
    }
    let pop_n = cfg.pop_size.max(8);
    let mut rng = XorShift64(cfg.seed ^ 0x9E37_79B9_7F4A_7C15);

    let make_cand = |x: Vec<f64>| -> Candidate {
        let (objectives, cv) = eval(&x);
        Candidate {
            x,
            objectives,
            constraint_violation: cv.max(0.0),
            rank: 0,
            crowding_distance: 0.0,
        }
    };

    // Latin-like stratified initial population
    let mut pop: Vec<Candidate> = (0..pop_n)
        .map(|i| {
            let x: Vec<f64> = (0..dim)
                .map(|d| {
                    let lo = cfg.lower[d].min(cfg.upper[d]);
                    let hi = cfg.upper[d].max(cfg.lower[d]);
                    let u = ((i as f64) + rng.next_f64()) / (pop_n as f64);
                    lo + u * (hi - lo)
                })
                .collect();
            make_cand(x)
        })
        .collect();
    assign_ranks_and_crowding(&mut pop);

    let mut_prob = 1.0 / (dim as f64);
    for _gen in 0..cfg.generations {
        let mut offspring = Vec::with_capacity(pop_n);
        while offspring.len() < pop_n {
            // Binary crowded tournament selection
            let pick = |rng: &mut XorShift64| -> usize {
                let a = (rng.next_u64() as usize) % pop.len();
                let b = (rng.next_u64() as usize) % pop.len();
                if pop[a].rank < pop[b].rank
                    || (pop[a].rank == pop[b].rank
                        && pop[a].crowding_distance > pop[b].crowding_distance)
                {
                    a
                } else {
                    b
                }
            };
            let p1 = &pop[pick(&mut rng)].x;
            let p2 = &pop[pick(&mut rng)].x;
            let mut c1 = p1.clone();
            let mut c2 = p2.clone();

            // Simulated Binary Crossover (SBX)
            if rng.next_f64() < cfg.crossover_prob {
                for d in 0..dim {
                    if rng.next_f64() < 0.5 && (p1[d] - p2[d]).abs() > 1.0e-12 {
                        let u = rng.next_f64().clamp(1.0e-9, 1.0 - 1.0e-9);
                        let exp = 1.0 / (cfg.sbx_eta.max(1.0) + 1.0);
                        let beta = if u <= 0.5 {
                            (2.0 * u).powf(exp)
                        } else {
                            (1.0 / (2.0 * (1.0 - u))).powf(exp)
                        };
                        let lo = cfg.lower[d].min(cfg.upper[d]);
                        let hi = cfg.upper[d].max(cfg.lower[d]);
                        c1[d] = (0.5 * ((1.0 + beta) * p1[d] + (1.0 - beta) * p2[d])).clamp(lo, hi);
                        c2[d] = (0.5 * ((1.0 - beta) * p1[d] + (1.0 + beta) * p2[d])).clamp(lo, hi);
                    }
                }
            }
            // Polynomial mutation
            for child in [&mut c1, &mut c2] {
                for (d, val) in child.iter_mut().enumerate().take(dim) {
                    if rng.next_f64() < mut_prob {
                        let lo = cfg.lower[d].min(cfg.upper[d]);
                        let hi = cfg.upper[d].max(cfg.lower[d]);
                        let u = rng.next_f64();
                        let exp = 1.0 / (cfg.mut_eta.max(1.0) + 1.0);
                        let delta = if u < 0.5 {
                            (2.0 * u).powf(exp) - 1.0
                        } else {
                            1.0 - (2.0 * (1.0 - u)).powf(exp)
                        };
                        *val = (*val + delta * (hi - lo)).clamp(lo, hi);
                    }
                }
            }
            offspring.push(make_cand(c1));
            if offspring.len() < pop_n {
                offspring.push(make_cand(c2));
            }
        }

        let mut combined = pop;
        combined.extend(offspring);
        let fronts = assign_ranks_and_crowding(&mut combined);
        let mut next_pop = Vec::with_capacity(pop_n);
        for mut front in fronts {
            if next_pop.len() + front.len() <= pop_n {
                for idx in front {
                    next_pop.push(combined[idx].clone());
                }
            } else {
                front.sort_by(|&a, &b| {
                    combined[b]
                        .crowding_distance
                        .total_cmp(&combined[a].crowding_distance)
                });
                let need = pop_n - next_pop.len();
                for &idx in front.iter().take(need) {
                    next_pop.push(combined[idx].clone());
                }
                break;
            }
        }
        pop = next_pop;
    }

    let fronts = assign_ranks_and_crowding(&mut pop);
    let mut pareto: Vec<Candidate> = fronts
        .into_iter()
        .next()
        .unwrap_or_default()
        .into_iter()
        .map(|i| pop[i].clone())
        .collect();
    pareto.sort_by(|a, b| a.objectives[0].total_cmp(&b.objectives[0]));
    pareto
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nsga2_converges_to_exact_zdt1_pareto_front() {
        let dim = 6;
        let cfg = Nsga2Config {
            lower: vec![0.0; dim],
            upper: vec![1.0; dim],
            pop_size: 40,
            generations: 80,
            crossover_prob: 0.9,
            sbx_eta: 15.0,
            mut_eta: 20.0,
            seed: 42,
        };
        let front = nsga2_optimize(&cfg, |x| {
            let f1 = x[0];
            let g = 1.0 + 9.0 * x[1..].iter().sum::<f64>() / ((dim - 1) as f64);
            let f2 = g * (1.0 - (f1 / g).sqrt());
            (vec![f1, f2], 0.0)
        });
        assert!(front.len() >= 15);
        // Mean distance to exact Pareto curve f2 = 1 - sqrt(f1) must be < 0.015
        let mean_err: f64 = front
            .iter()
            .map(|c| (c.objectives[1] - (1.0 - c.objectives[0].sqrt())).abs())
            .sum::<f64>()
            / (front.len() as f64);
        assert!(mean_err < 0.015, "ZDT1 Pareto mean err={mean_err:.5}");
    }
}
