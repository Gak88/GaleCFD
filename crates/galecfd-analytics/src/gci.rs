//! ASME V&V 20-2009 Grid Convergence Index (Richardson extrapolation), integral domain
//! conservation verifier (mass, momentum, heat), and FIPS 180-4 SHA-256 simulation passport.

/// Result of an ASME V&V 20-2009 Grid Convergence Index analysis on 2 or 3 nested grids.
#[derive(Clone, Copy, Debug, Default)]
pub struct GciResult {
    /// Grid refinement ratio `r21 = h2 / h1` (`> 1.0`, ASME recommends `>= 1.3`).
    pub r21: f64,
    /// Coarse-to-medium refinement ratio `r32 = h3 / h2` (`None` for 2-grid estimate).
    pub r32: Option<f64>,
    /// Observed (3-grid) or formal (2-grid) order of spatial accuracy `p`.
    pub observed_order_p: f64,
    /// Richardson-extrapolated continuum estimate `f_ext^{21}`.
    pub f_extrapolated: f64,
    /// Approximate relative error between fine and medium grids `e_a^{21} [%]`.
    pub ea21_pct: f64,
    /// Extrapolated relative error `e_ext^{21} [%]`.
    pub e_ext21_pct: f64,
    /// Fine-grid uncertainty `GCI_fine^{21} [%]` (`Fs = 1.25` for 3 grids, `3.0` for 2 grids).
    pub gci_fine_pct: f64,
    /// Medium-grid uncertainty `GCI_med^{32} [%]` (`None` for 2-grid estimate).
    pub gci_med_pct: Option<f64>,
    /// Asymptotic range ratio `GCI_32 / (r21^p * GCI_21)` (close to `1.0` confirms asymptotic regime).
    pub asymptotic_ratio: Option<f64>,
    /// True when `eps_32 / eps_21 < 0` (oscillatory convergence).
    pub oscillatory: bool,
    /// True when `r21 >= 1.25` and `observed_order_p` converged cleanly.
    pub valid: bool,
}

/// Computes the exact 3-grid ASME V&V 20-2009 (Celik et al., J. Fluids Eng. 2008) Grid Convergence Index
/// for arbitrary refinement ratios `h1 < h2 < h3` with corresponding functional values `(f1, f2, f3)`.
#[must_use]
pub fn compute_gci_3grid(h1: f64, h2: f64, h3: f64, f1: f64, f2: f64, f3: f64) -> GciResult {
    if !(h1 > 0.0 && h2 > h1 && h3 > h2) {
        return GciResult::default();
    }
    let r21 = h2 / h1;
    let r32 = h3 / h2;
    let eps21 = f2 - f1;
    let eps32 = f3 - f2;
    if eps21.abs() < 1.0e-15 || eps32.abs() < 1.0e-15 {
        return GciResult {
            r21,
            r32: Some(r32),
            observed_order_p: 2.0,
            f_extrapolated: f1,
            ea21_pct: 0.0,
            e_ext21_pct: 0.0,
            gci_fine_pct: 0.0,
            gci_med_pct: Some(0.0),
            asymptotic_ratio: Some(1.0),
            oscillatory: false,
            valid: true,
        };
    }

    let ratio = eps32 / eps21;
    let s = if ratio < 0.0 { -1.0_f64 } else { 1.0_f64 };
    let oscillatory = ratio < 0.0;
    let abs_ratio = ratio.abs();

    // Fixed-point iteration for p = (1/ln(r21)) * |ln|eps32/eps21| + q(p)|
    // where q(p) = ln((r21^p - s) / (r32^p - s)).
    let ln_r21 = r21.ln();
    let mut p = (abs_ratio.ln().abs() / ln_r21).clamp(0.25, 6.0);
    for _ in 0..80 {
        let q_num = r21.powf(p) - s;
        let q_den = r32.powf(p) - s;
        let q = if q_num > 1.0e-12 && q_den > 1.0e-12 {
            (q_num / q_den).ln()
        } else {
            0.0
        };
        let p_next = ((abs_ratio.ln() + q).abs() / ln_r21).clamp(0.1, 8.0);
        let diff = (p_next - p).abs();
        p = 0.5 * p + 0.5 * p_next;
        if diff < 1.0e-10 {
            break;
        }
    }

    let r21_p = r21.powf(p);
    let r32_p = r32.powf(p);
    let f_ext = (r21_p * f1 - f2) / (r21_p - 1.0);
    let denom1 = f1.abs().max(1.0e-12);
    let denom2 = f2.abs().max(1.0e-12);
    let ea21 = (eps21 / denom1).abs();
    let ea32 = (eps32 / denom2).abs();
    let e_ext21 = ((f_ext - f1) / f_ext.abs().max(1.0e-12)).abs();
    let fs = 1.25_f64;
    let gci_fine = (fs * ea21 / (r21_p - 1.0).max(1.0e-12)) * 100.0;
    let gci_med = (fs * ea32 / (r32_p - 1.0).max(1.0e-12)) * 100.0;
    let asym = if gci_fine > 1.0e-12 {
        Some(gci_med / (r21_p * gci_fine))
    } else {
        Some(1.0)
    };

    GciResult {
        r21,
        r32: Some(r32),
        observed_order_p: p,
        f_extrapolated: f_ext,
        ea21_pct: ea21 * 100.0,
        e_ext21_pct: e_ext21 * 100.0,
        gci_fine_pct: gci_fine,
        gci_med_pct: Some(gci_med),
        asymptotic_ratio: asym,
        oscillatory,
        valid: r21 >= 1.25 && r32 >= 1.25 && p.is_finite(),
    }
}

/// Computes a conservative 2-grid ASME GCI (`Fs = 3.0`) using formal spatial order `formal_order_p`.
#[must_use]
pub fn compute_gci_2grid(h1: f64, h2: f64, f1: f64, f2: f64, formal_order_p: f64) -> GciResult {
    if !(h1 > 0.0 && h2 > h1 && formal_order_p > 0.0) {
        return GciResult::default();
    }
    let r21 = h2 / h1;
    let r21_p = r21.powf(formal_order_p);
    let f_ext = (r21_p * f1 - f2) / (r21_p - 1.0);
    let ea21 = ((f2 - f1) / f1.abs().max(1.0e-12)).abs();
    let e_ext21 = ((f_ext - f1) / f_ext.abs().max(1.0e-12)).abs();
    let gci_fine = (3.0 * ea21 / (r21_p - 1.0).max(1.0e-12)) * 100.0;
    GciResult {
        r21,
        r32: None,
        observed_order_p: formal_order_p,
        f_extrapolated: f_ext,
        ea21_pct: ea21 * 100.0,
        e_ext21_pct: e_ext21 * 100.0,
        gci_fine_pct: gci_fine,
        gci_med_pct: None,
        asymptotic_ratio: None,
        oscillatory: false,
        valid: r21 >= 1.25,
    }
}

/// Integral boundary balance diagnostics for mass, X-momentum, and thermal energy flux.
#[derive(Clone, Copy, Debug, Default)]
pub struct ConservationBalance {
    pub mass_in_kg_s: f64,
    pub mass_out_kg_s: f64,
    pub mass_residual_pct: f64,
    /// Control-volume X-momentum + pressure force balance `(M_in + P_in) - (M_out + P_out) [N]`.
    pub cv_drag_n: f64,
    /// Optional MEM body drag `[N]` and relative residual vs control-volume flux.
    pub mem_drag_n: Option<f64>,
    pub momentum_residual_pct: Option<f64>,
    /// Net advected thermal power `Q_out - Q_in [W]` (when temperature field is provided).
    pub net_heat_advected_w: Option<f64>,
}

/// Computes integral inlet/outlet mass, X-momentum, and optional thermal enthalpy balances
/// between `x = x_in` and `x = x_out` planes of a 3D `macro_field`.
#[must_use]
#[allow(clippy::too_many_arguments)]
pub fn compute_domain_conservation(
    macro_field: &[[f32; 4]],
    sdf: &[f32],
    temp_field: Option<&[f32]>,
    dims: [u32; 3],
    x_in: u32,
    x_out: u32,
    dx_m: f64,
    c_u_ms: f64,
    rho_phys: f64,
    cp_j_kgk: f64,
    t_ref_k: f64,
    mem_drag_n: Option<f64>,
) -> ConservationBalance {
    let [nx, ny, nz] = dims;
    let xi = x_in.min(nx.saturating_sub(1));
    let xo = x_out.min(nx.saturating_sub(1));
    let d_area = dx_m * dx_m;
    let c_p = rho_phys * c_u_ms * c_u_ms;

    let integrate_plane = |x_plane: u32| -> (f64, f64, f64) {
        let mut m_dot = 0.0_f64;
        let mut mom_p = 0.0_f64;
        let mut q_dot = 0.0_f64;
        for z in 0..nz {
            for y in 0..ny {
                let idx = (x_plane + nx * (y + ny * z)) as usize;
                if idx >= sdf.len() || idx >= macro_field.len() || sdf[idx] < 0.0 {
                    continue;
                }
                let m = macro_field[idx];
                if !m.iter().all(|v| v.is_finite()) || m[3] <= 0.0 {
                    continue;
                }
                let rho_loc = f64::from(m[3]) * rho_phys;
                let ux = f64::from(m[0]) * c_u_ms;
                let p_gauge = ((f64::from(m[3]) - 1.0) / 3.0) * c_p;
                let dm = rho_loc * ux * d_area;
                m_dot += dm;
                mom_p += (rho_loc * ux * ux + p_gauge) * d_area;
                if let Some(tf) = temp_field {
                    if idx < tf.len() && tf[idx].is_finite() {
                        q_dot += dm * cp_j_kgk * (f64::from(tf[idx]) - t_ref_k);
                    }
                }
            }
        }
        (m_dot, mom_p, q_dot)
    };

    let (m_in, mom_in, q_in) = integrate_plane(xi);
    let (m_out, mom_out, q_out) = integrate_plane(xo);
    let mass_res = ((m_out - m_in).abs() / m_in.abs().max(m_out.abs()).max(1.0e-12)) * 100.0;
    let cv_drag_n = mom_in - mom_out;
    let mom_res = mem_drag_n
        .map(|fd| ((cv_drag_n - fd).abs() / fd.abs().max(cv_drag_n.abs()).max(1.0e-12)) * 100.0);

    ConservationBalance {
        mass_in_kg_s: m_in,
        mass_out_kg_s: m_out,
        mass_residual_pct: mass_res,
        cv_drag_n,
        mem_drag_n,
        momentum_residual_pct: mom_res,
        net_heat_advected_w: temp_field.map(|_| q_out - q_in),
    }
}

/// Pure-Rust FIPS 180-4 SHA-256 hash returning raw 32-byte digest (zero external crates).
#[must_use]
pub fn sha256_bytes(data: &[u8]) -> [u8; 32] {
    const K: [u32; 64] = [
        0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4,
        0xab1c5ed5, 0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe,
        0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f,
        0x4a7484aa, 0x5cb0a9dc, 0x76f988da, 0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7,
        0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967, 0x27b70a85, 0x2e1b2138, 0x4d2c6dfc,
        0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85, 0xa2bfe8a1, 0xa81a664b,
        0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070, 0x19a4c116,
        0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
        0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7,
        0xc67178f2,
    ];
    let mut h: [u32; 8] = [
        0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab,
        0x5be0cd19,
    ];

    let bit_len = (data.len() as u64).wrapping_mul(8);
    let mut msg = Vec::with_capacity((data.len() + 9 + 63) & !63);
    msg.extend_from_slice(data);
    msg.push(0x80);
    while (msg.len() % 64) != 56 {
        msg.push(0);
    }
    msg.extend_from_slice(&bit_len.to_be_bytes());

    let mut w = [0_u32; 64];
    for chunk in msg.as_chunks::<64>().0 {
        for i in 0..16 {
            w[i] = u32::from_be_bytes([
                chunk[4 * i],
                chunk[4 * i + 1],
                chunk[4 * i + 2],
                chunk[4 * i + 3],
            ]);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }

        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut hh] = h;
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let temp1 = hh
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(K[i])
                .wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let temp2 = s0.wrapping_add(maj);

            hh = g;
            g = f;
            f = e;
            e = d.wrapping_add(temp1);
            d = c;
            c = b;
            b = a;
            a = temp1.wrapping_add(temp2);
        }
        h[0] = h[0].wrapping_add(a);
        h[1] = h[1].wrapping_add(b);
        h[2] = h[2].wrapping_add(c);
        h[3] = h[3].wrapping_add(d);
        h[4] = h[4].wrapping_add(e);
        h[5] = h[5].wrapping_add(f);
        h[6] = h[6].wrapping_add(g);
        h[7] = h[7].wrapping_add(hh);
    }

    let mut out = [0_u8; 32];
    for (i, word) in h.iter().enumerate() {
        out[4 * i..4 * i + 4].copy_from_slice(&word.to_be_bytes());
    }
    out
}

/// Returns lowercase hexadecimal FIPS 180-4 SHA-256 digest string (64 chars).
#[must_use]
pub fn sha256_hex(data: &[u8]) -> String {
    let bytes = sha256_bytes(data);
    let mut s = String::with_capacity(64);
    const HEX: &[u8; 16] = b"0123456789abcdef";
    for b in bytes {
        s.push(HEX[(b >> 4) as usize] as char);
        s.push(HEX[(b & 0x0f) as usize] as char);
    }
    s
}

/// Reproducibility & provenance passport attached to every exported R&D report.
#[derive(Clone, Debug)]
pub struct SimulationPassport {
    pub case_title: String,
    pub engine_version: String,
    pub geometry_sha256: String,
    pub grid_dims: [u32; 3],
    pub dx_m: f64,
    pub fluid_name: String,
    pub density_kg_m3: f64,
    pub viscosity_pa_s: f64,
    pub reynolds: f64,
    pub mach: f64,
    pub boundary_summary: String,
    pub convergence_summary: String,
}

impl SimulationPassport {
    /// Computes deterministic SHA-256 fingerprint over a geometry byte stream (STL/OBJ/STEP/IGES or SDF).
    #[must_use]
    pub fn hash_geometry(bytes: &[u8]) -> String {
        sha256_hex(bytes)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sha256_matches_nist_fips_180_4_vectors() {
        assert_eq!(
            sha256_hex(b""),
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        );
        assert_eq!(
            sha256_hex(b"abc"),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
        assert_eq!(
            sha256_hex(b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq"),
            "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1"
        );
    }

    #[test]
    fn gci_3grid_recovers_exact_second_order_for_equal_and_unequal_ratios() {
        // Synthetic exact 2nd-order sequence f(h) = 1.500 + 2.0 * h^2
        let f = |h: f64| 1.5 + 2.0 * h * h;
        // Equal ratios r = 2.0
        let g_eq = compute_gci_3grid(0.01, 0.02, 0.04, f(0.01), f(0.02), f(0.04));
        assert!(g_eq.valid);
        assert!(!g_eq.oscillatory);
        assert!((g_eq.observed_order_p - 2.0).abs() < 1.0e-6);
        assert!((g_eq.f_extrapolated - 1.5).abs() < 1.0e-9);
        assert!((g_eq.asymptotic_ratio.unwrap() - 1.0).abs() < 0.01);

        // Unequal ratios r21 = 1.5, r32 = 1.4
        let g_uneq = compute_gci_3grid(0.01, 0.015, 0.021, f(0.01), f(0.015), f(0.021));
        assert!(g_uneq.valid);
        assert!((g_uneq.observed_order_p - 2.0).abs() < 1.0e-5);
        assert!((g_uneq.f_extrapolated - 1.5).abs() < 1.0e-8);
    }
}
