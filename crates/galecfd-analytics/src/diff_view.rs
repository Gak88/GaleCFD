//! 3D A/B Design Diff: trilinear comparison of two CFD flow/thermal snapshots on a common
//! visualization grid (`delta |u|`, `delta Cp`, `delta T`, L2/Linf norms, and force deltas).

use crate::analytics::{sample_macro_trilinear, sample_scalar_trilinear};
use galecfd_lbm::ForceSample;
use glam::Vec3;

/// Complete 3D fluid (+ optional temperature) snapshot from one design iteration (`A` or `B`).
#[derive(Clone, Debug)]
pub struct FieldSnapshot {
    pub label: String,
    pub dims: [u32; 3],
    pub macro_field: Vec<[f32; 4]>,
    pub sdf: Vec<f32>,
    pub temp_field: Option<Vec<f32>>,
    pub u_lb: f64,
    pub c_u_ms: f64,
    pub force: ForceSample,
}

/// Summary metrics and 3D voxel difference volumes (`B - A`) on a common comparison grid.
#[derive(Clone, Debug)]
pub struct DesignDiffResult {
    pub label_a: String,
    pub label_b: String,
    pub dims: [u32; 3],
    /// `|u_B| - |u_A|` in `[m/s]` per voxel (`0.0` where either design is solid).
    pub delta_speed_ms: Vec<f32>,
    /// `Cp_B - Cp_A` per voxel.
    pub delta_cp: Vec<f32>,
    /// `T_B - T_A [K]` per voxel when both snapshots carry temperature fields.
    pub delta_temp_k: Option<Vec<f32>>,
    pub overlap_fluid_cells: usize,
    pub speed_l2_ms: f64,
    pub speed_linf_ms: f64,
    pub cp_l2: f64,
    pub cp_linf: f64,
    pub temp_l2_k: Option<f64>,
    pub temp_linf_k: Option<f64>,
    pub delta_cd: f64,
    pub delta_cd_pct: f64,
    pub delta_cl: f64,
    pub delta_cl_pct: f64,
    pub delta_l_over_d: f64,
    pub delta_cm_z: f64,
}

/// Computes an A/B design diff (`B - A`) by trilinearly resampling both snapshots onto `target_dims`
/// (in normalized `[0, 1]^3` domain coordinates so even different grid resolutions can be compared).
#[must_use]
pub fn compute_ab_diff(
    a: &FieldSnapshot,
    b: &FieldSnapshot,
    target_dims: [u32; 3],
) -> DesignDiffResult {
    let [nx, ny, nz] = [
        target_dims[0].max(2),
        target_dims[1].max(2),
        target_dims[2].max(1),
    ];
    let n = (nx as usize) * (ny as usize) * (nz as usize);
    let mut delta_speed_ms = vec![0.0_f32; n];
    let mut delta_cp = vec![0.0_f32; n];
    let has_temp = a.temp_field.is_some() && b.temp_field.is_some();
    let mut delta_temp_k = has_temp.then(|| vec![0.0_f32; n]);

    let q_a = (0.5 * a.u_lb.max(1.0e-5).powi(2)).max(1.0e-12);
    let q_b = (0.5 * b.u_lb.max(1.0e-5).powi(2)).max(1.0e-12);

    let mut overlap = 0usize;
    let mut sum_du2 = 0.0_f64;
    let mut max_du = 0.0_f64;
    let mut sum_dcp2 = 0.0_f64;
    let mut max_dcp = 0.0_f64;
    let mut sum_dt2 = 0.0_f64;
    let mut max_dt = 0.0_f64;

    let inv_x = 1.0 / f64::from(nx - 1);
    let inv_y = 1.0 / f64::from(ny - 1);
    let inv_z = if nz > 1 { 1.0 / f64::from(nz - 1) } else { 0.0 };

    for z in 0..nz {
        let fz = f64::from(z) * inv_z;
        for y in 0..ny {
            let fy = f64::from(y) * inv_y;
            for x in 0..nx {
                let fx = f64::from(x) * inv_x;
                let pa = Vec3::new(
                    (fx * f64::from(a.dims[0].saturating_sub(1))) as f32,
                    (fy * f64::from(a.dims[1].saturating_sub(1))) as f32,
                    (fz * f64::from(a.dims[2].saturating_sub(1))) as f32,
                );
                let pb = Vec3::new(
                    (fx * f64::from(b.dims[0].saturating_sub(1))) as f32,
                    (fy * f64::from(b.dims[1].saturating_sub(1))) as f32,
                    (fz * f64::from(b.dims[2].saturating_sub(1))) as f32,
                );
                let (Some(ma), Some(mb)) = (
                    sample_macro_trilinear(&a.macro_field, &a.sdf, a.dims, pa),
                    sample_macro_trilinear(&b.macro_field, &b.sdf, b.dims, pb),
                ) else {
                    continue;
                };
                let idx = (x + nx * (y + ny * z)) as usize;
                let spd_a = (ma[0] * ma[0] + ma[1] * ma[1] + ma[2] * ma[2]).sqrt() * a.c_u_ms;
                let spd_b = (mb[0] * mb[0] + mb[1] * mb[1] + mb[2] * mb[2]).sqrt() * b.c_u_ms;
                let du = spd_b - spd_a;

                let cp_a = ((ma[3] - 1.0) / 3.0) / q_a;
                let cp_b = ((mb[3] - 1.0) / 3.0) / q_b;
                let dcp = cp_b - cp_a;

                delta_speed_ms[idx] = du as f32;
                delta_cp[idx] = dcp as f32;
                sum_du2 += du * du;
                max_du = max_du.max(du.abs());
                sum_dcp2 += dcp * dcp;
                max_dcp = max_dcp.max(dcp.abs());
                overlap += 1;

                if let (Some(dt_buf), Some(ta_buf), Some(tb_buf)) = (
                    delta_temp_k.as_mut(),
                    a.temp_field.as_deref(),
                    b.temp_field.as_deref(),
                ) {
                    if let (Some(ta), Some(tb)) = (
                        sample_scalar_trilinear(ta_buf, Some(&a.sdf), a.dims, pa, true),
                        sample_scalar_trilinear(tb_buf, Some(&b.sdf), b.dims, pb, true),
                    ) {
                        let dt = tb - ta;
                        dt_buf[idx] = dt as f32;
                        sum_dt2 += dt * dt;
                        max_dt = max_dt.max(dt.abs());
                    }
                }
            }
        }
    }

    let inv_ov = 1.0 / (overlap.max(1) as f64);
    let delta_cd = b.force.cd - a.force.cd;
    let delta_cd_pct = if a.force.cd.abs() > 1.0e-9 {
        (delta_cd / a.force.cd.abs()) * 100.0
    } else {
        0.0
    };
    let delta_cl = b.force.cl - a.force.cl;
    let delta_cl_pct = if a.force.cl.abs() > 1.0e-9 {
        (delta_cl / a.force.cl.abs()) * 100.0
    } else {
        0.0
    };

    DesignDiffResult {
        label_a: a.label.clone(),
        label_b: b.label.clone(),
        dims: [nx, ny, nz],
        delta_speed_ms,
        delta_cp,
        delta_temp_k,
        overlap_fluid_cells: overlap,
        speed_l2_ms: (sum_du2 * inv_ov).sqrt(),
        speed_linf_ms: max_du,
        cp_l2: (sum_dcp2 * inv_ov).sqrt(),
        cp_linf: max_dcp,
        temp_l2_k: has_temp.then(|| (sum_dt2 * inv_ov).sqrt()),
        temp_linf_k: has_temp.then_some(max_dt),
        delta_cd,
        delta_cd_pct,
        delta_cl,
        delta_cl_pct,
        delta_l_over_d: b.force.l_over_d - a.force.l_over_d,
        delta_cm_z: b.force.cm_z - a.force.cm_z,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ab_diff_self_is_zero_and_shifted_design_is_exact() {
        let dims = [8, 6, 4];
        let n = (8 * 6 * 4) as usize;
        let sdf = vec![2.0_f32; n];
        let snap_a = FieldSnapshot {
            label: "Baseline".to_string(),
            dims,
            macro_field: vec![[0.05, 0.0, 0.0, 1.0]; n],
            sdf: sdf.clone(),
            temp_field: Some(vec![300.0; n]),
            u_lb: 0.05,
            c_u_ms: 200.0,
            force: ForceSample {
                cd: 0.05,
                cl: 0.40,
                l_over_d: 8.0,
                ..Default::default()
            },
        };
        let mut snap_b = snap_a.clone();
        snap_b.label = "Modified".to_string();
        snap_b.macro_field = vec![[0.06, 0.0, 0.0, 1.0015]; n];
        snap_b.temp_field = Some(vec![315.0; n]);
        snap_b.force.cd = 0.045;
        snap_b.force.cl = 0.44;
        snap_b.force.l_over_d = 0.44 / 0.045;

        let self_diff = compute_ab_diff(&snap_a, &snap_a, [12, 8, 4]);
        assert!(self_diff.speed_linf_ms < 1.0e-5);
        assert!(self_diff.cp_linf < 1.0e-5);
        assert!(self_diff.temp_linf_k.unwrap() < 1.0e-5);

        let diff = compute_ab_diff(&snap_a, &snap_b, [10, 8, 4]);
        // Speed delta = (0.06 - 0.05) * 200 = 2.0 m/s
        assert!((diff.speed_l2_ms - 2.0).abs() < 1.0e-4);
        assert!((diff.temp_l2_k.unwrap() - 15.0).abs() < 1.0e-4);
        assert!((diff.delta_cd_pct + 10.0).abs() < 1.0e-6);
        assert!((diff.delta_cl_pct - 10.0).abs() < 1.0e-6);
    }
}
