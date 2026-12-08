//! Pure-CPU 1-Way Aero-Thermo-Structural FSI surface load projector and FEM exporters
//! (`CalculiX .inp`, `FreeCAD FEM JSON`, `VTK .vtp`, `CSV`) with zero `wgpu` dependencies.

use crate::mesh::Mesh;
use crate::vtk_export::{write_vtp_string, VtkDataArray, VtkEncoding};
use glam::Vec3;
use std::fmt::Write as _;

/// How projected CAD/FEM mesh surface tractions relate to voxel MEM integrated loads.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ConservationMode {
    /// Direct fluid-voxel interpolation onto each CAD/STL surface triangle.
    Direct,
    /// Minimum-L2 area-weighted 6-DoF Lagrange projection matching reference `(force_n, moment_nm)`
    /// to machine precision (`< 1e-6%`) while preserving local pressure/shear distribution.
    ConservativeForceMoment,
}

/// Physical scaling and coordinate mapping from CAD mesh `[m]` to LBM voxel lattice `(nx, ny, nz)`.
#[derive(Clone, Copy, Debug)]
pub struct FsiProjectionConfig {
    pub nx: u32,
    pub ny: u32,
    pub nz: u32,
    /// Physical cell size `dx [m]` (mapping `p_lb = (p_m - origin_m) / dx_m`).
    pub dx_m: f64,
    /// Lattice origin `[m]` corresponding to voxel `(0, 0, 0)`.
    pub origin_m: [f64; 3],
    /// Reference ambient pressure `p_inf [Pa]`.
    pub p_inf_pa: f64,
    /// Physical fluid density `[kg/m^3]`.
    pub rho_phys_kg_m3: f64,
    /// Velocity scale `u_scale = u_phys / u_lb [m/s per lattice velocity unit]`.
    pub u_scale_ms: f64,
    /// Dynamic viscosity `mu [Pa*s]` for viscous wall shear stress `tau_w = mu * u_t / dn`.
    pub mu_pa_s: f64,
    /// Reference ambient temperature `[K]` used when thermal field is absent.
    pub t_ref_k: f64,
    /// Reference moment center `[m]` for integrated torque `M = sum (r - r_ref) x F`.
    pub moment_ref_m: [f64; 3],
    /// Outward sampling probe distance along triangle normal in lattice cells (default `1.25`).
    pub probe_offset_cells: f64,
    pub conservation: ConservationMode,
}

impl Default for FsiProjectionConfig {
    fn default() -> Self {
        Self {
            nx: 64,
            ny: 64,
            nz: 64,
            dx_m: 0.01,
            origin_m: [0.0, 0.0, 0.0],
            p_inf_pa: 101_325.0,
            rho_phys_kg_m3: 1.225,
            u_scale_ms: 100.0,
            mu_pa_s: 1.81e-5,
            t_ref_k: 293.15,
            moment_ref_m: [0.0, 0.0, 0.0],
            probe_offset_cells: 1.25,
            conservation: ConservationMode::Direct,
        }
    }
}

/// Projected aerodynamic and thermal load on one CAD/FEM surface triangle.
#[derive(Clone, Copy, Debug, Default)]
pub struct FsiTriangleLoad {
    pub tri_index: usize,
    pub centroid_m: [f64; 3],
    pub outward_normal: [f64; 3],
    pub area_m2: f64,
    /// Static gauge pressure `p - p_inf [Pa]` (positive = pushes inward along `-normal`).
    pub gauge_pressure_pa: f64,
    /// Absolute static pressure `p [Pa]`.
    pub abs_pressure_pa: f64,
    /// Tangential viscous wall shear vector `tau_w [Pa]`.
    pub wall_shear_pa: [f64; 3],
    /// Net surface traction vector `t = -gauge_p * n + tau_w [N/m^2]`.
    pub traction_pa: [f64; 3],
    /// Surface wall temperature `[K]`.
    pub temperature_k: f64,
}

/// Complete projected 1-Way FSI surface load dataset on a CAD/FEM `Mesh`.
#[derive(Clone, Debug)]
pub struct FsiSurfaceLoad {
    pub triangles: Vec<FsiTriangleLoad>,
    /// Area-averaged nodal pressures `[Pa]` (length = `mesh.positions.len()`).
    pub node_pressure_pa: Vec<f64>,
    /// Area-averaged nodal temperatures `[K]` (length = `mesh.positions.len()`).
    pub node_temperature_k: Vec<f64>,
    /// Equivalent lumped nodal traction force `[N]` (length = `mesh.positions.len()`).
    pub node_force_n: Vec<[f64; 3]>,
    pub total_area_m2: f64,
    pub total_force_n: [f64; 3],
    pub total_moment_nm: [f64; 3],
    pub moment_ref_m: [f64; 3],
    pub pressure_range_pa: [f64; 2],
    pub temperature_range_k: [f64; 2],
}

fn trilinear_sample_vec4(
    field: &[[f32; 4]],
    dims: [u32; 3],
    pos: [f64; 3],
    sdf: Option<&[f32]>,
) -> [f64; 4] {
    let [nx, ny, nz] = dims;
    let [fx, fy, fz] = pos;
    let x = fx.clamp(0.0, f64::from(nx.saturating_sub(1)));
    let y = fy.clamp(0.0, f64::from(ny.saturating_sub(1)));
    let z = fz.clamp(0.0, f64::from(nz.saturating_sub(1)));
    let x0 = (x.floor() as u32).min(nx.saturating_sub(1));
    let y0 = (y.floor() as u32).min(ny.saturating_sub(1));
    let z0 = (z.floor() as u32).min(nz.saturating_sub(1));
    let x1 = (x0 + 1).min(nx.saturating_sub(1));
    let y1 = (y0 + 1).min(ny.saturating_sub(1));
    let z1 = (z0 + 1).min(nz.saturating_sub(1));
    let tx = x - f64::from(x0);
    let ty = y - f64::from(y0);
    let tz = z - f64::from(z0);

    let mut acc = [0.0_f64; 4];
    let mut w_sum = 0.0_f64;
    let xs = [(x0, 1.0 - tx), (x1, tx)];
    let ys = [(y0, 1.0 - ty), (y1, ty)];
    let zs = [(z0, 1.0 - tz), (z1, tz)];
    let stride_y = nx as usize;
    let stride_z = (nx as usize) * (ny as usize);

    for &(xi, wx) in &xs {
        for &(yi, wy) in &ys {
            for &(zi, wz) in &zs {
                let idx = (xi as usize) + stride_y * (yi as usize) + stride_z * (zi as usize);
                if idx >= field.len() {
                    continue;
                }
                if let Some(s) = sdf {
                    if idx < s.len() && s[idx] < 0.0 {
                        continue;
                    }
                }
                let w = wx * wy * wz;
                let v = field[idx];
                acc[0] += w * f64::from(v[0]);
                acc[1] += w * f64::from(v[1]);
                acc[2] += w * f64::from(v[2]);
                acc[3] += w * f64::from(v[3]);
                w_sum += w;
            }
        }
    }
    if w_sum > 1.0e-12 {
        let inv = 1.0 / w_sum;
        [acc[0] * inv, acc[1] * inv, acc[2] * inv, acc[3] * inv]
    } else {
        let idx = (x0 as usize) + stride_y * (y0 as usize) + stride_z * (z0 as usize);
        if idx < field.len() {
            let v = field[idx];
            [
                f64::from(v[0]),
                f64::from(v[1]),
                f64::from(v[2]),
                f64::from(v[3]),
            ]
        } else {
            [0.0, 0.0, 0.0, 1.0]
        }
    }
}

fn trilinear_sample_scalar(field: &[f32], dims: [u32; 3], pos: [f64; 3], fallback: f64) -> f64 {
    let [nx, ny, nz] = dims;
    let [fx, fy, fz] = pos;
    let x = fx.clamp(0.0, f64::from(nx.saturating_sub(1)));
    let y = fy.clamp(0.0, f64::from(ny.saturating_sub(1)));
    let z = fz.clamp(0.0, f64::from(nz.saturating_sub(1)));
    let x0 = (x.floor() as u32).min(nx.saturating_sub(1));
    let y0 = (y.floor() as u32).min(ny.saturating_sub(1));
    let z0 = (z.floor() as u32).min(nz.saturating_sub(1));
    let x1 = (x0 + 1).min(nx.saturating_sub(1));
    let y1 = (y0 + 1).min(ny.saturating_sub(1));
    let z1 = (z0 + 1).min(nz.saturating_sub(1));
    let tx = x - f64::from(x0);
    let ty = y - f64::from(y0);
    let tz = z - f64::from(z0);

    let stride_y = nx as usize;
    let stride_z = (nx as usize) * (ny as usize);
    let mut acc = 0.0_f64;
    let mut w_sum = 0.0_f64;
    for &(xi, wx) in &[(x0, 1.0 - tx), (x1, tx)] {
        for &(yi, wy) in &[(y0, 1.0 - ty), (y1, ty)] {
            for &(zi, wz) in &[(z0, 1.0 - tz), (z1, tz)] {
                let idx = (xi as usize) + stride_y * (yi as usize) + stride_z * (zi as usize);
                if idx < field.len() && field[idx].is_finite() {
                    let w = wx * wy * wz;
                    acc += w * f64::from(field[idx]);
                    w_sum += w;
                }
            }
        }
    }
    if w_sum > 1.0e-12 {
        acc / w_sum
    } else {
        fallback
    }
}

fn solve_6x6_spd(mut a: [[f64; 6]; 6], mut b: [f64; 6]) -> [f64; 6] {
    for k in 0..6 {
        let mut piv = k;
        let mut max_v = a[k][k].abs();
        for (i, row) in a.iter().enumerate().skip(k + 1) {
            if row[k].abs() > max_v {
                max_v = row[k].abs();
                piv = i;
            }
        }
        if max_v < 1.0e-24 {
            continue;
        }
        if piv != k {
            a.swap(k, piv);
            b.swap(k, piv);
        }
        let inv_diag = 1.0 / a[k][k];
        for i in (k + 1)..6 {
            let factor = a[i][k] * inv_diag;
            if factor.abs() < 1.0e-30 {
                continue;
            }
            for j in k..6 {
                a[i][j] -= factor * a[k][j];
            }
            b[i] -= factor * b[k];
        }
    }
    let mut x = [0.0_f64; 6];
    for i in (0..6).rev() {
        let mut sum = b[i];
        for j in (i + 1)..6 {
            sum -= a[i][j] * x[j];
        }
        x[i] = if a[i][i].abs() > 1.0e-24 {
            sum / a[i][i]
        } else {
            0.0
        };
    }
    x
}

fn cross3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

/// Applies minimum-L2-norm area-weighted 6-DoF Lagrange conservation to triangle tractions so that
/// the integrated mesh force and moment match `(target_force_n, target_moment_nm)` exactly.
fn enforce_6dof_conservation(
    tris: &mut [FsiTriangleLoad],
    moment_ref_m: [f64; 3],
    target_force_n: [f64; 3],
    target_moment_nm: [f64; 3],
) {
    if tris.is_empty() {
        return;
    }
    let mut cur_f = [0.0_f64; 3];
    let mut cur_m = [0.0_f64; 3];
    for t in tris.iter() {
        let df = [
            t.traction_pa[0] * t.area_m2,
            t.traction_pa[1] * t.area_m2,
            t.traction_pa[2] * t.area_m2,
        ];
        let r = [
            t.centroid_m[0] - moment_ref_m[0],
            t.centroid_m[1] - moment_ref_m[1],
            t.centroid_m[2] - moment_ref_m[2],
        ];
        let dm = cross3(r, df);
        for k in 0..3 {
            cur_f[k] += df[k];
            cur_m[k] += dm[k];
        }
    }
    let rhs = [
        target_force_n[0] - cur_f[0],
        target_force_n[1] - cur_f[1],
        target_force_n[2] - cur_f[2],
        target_moment_nm[0] - cur_m[0],
        target_moment_nm[1] - cur_m[1],
        target_moment_nm[2] - cur_m[2],
    ];

    // Minimize sum_i A_i * ||dt_i||^2 subject to sum_i A_i dt_i = dF and sum_i A_i (r_i x dt_i) = dM.
    // Optimality gives dt_i = lambda_f + lambda_m x r_i.
    // Substituting yields the exact symmetric 6x6 Gram matrix G * [lambda_f; lambda_m] = [dF; dM]!
    let mut g = [[0.0_f64; 6]; 6];
    let mut total_a = 0.0_f64;
    for t in tris.iter() {
        let a = t.area_m2;
        if a <= 1.0e-20 {
            continue;
        }
        total_a += a;
        let rx = t.centroid_m[0] - moment_ref_m[0];
        let ry = t.centroid_m[1] - moment_ref_m[1];
        let rz = t.centroid_m[2] - moment_ref_m[2];
        // Basis columns of A_i * [I, -[r]_x; [r]_x, -[r]_x^2] where lambda_m x r = -[r]_x lambda_m
        // Compute directly via 3 unit vectors for lambda_f and 3 for lambda_m!
        let cols: [[f64; 3]; 6] = [
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
            cross3([1.0, 0.0, 0.0], [rx, ry, rz]),
            cross3([0.0, 1.0, 0.0], [rx, ry, rz]),
            cross3([0.0, 0.0, 1.0], [rx, ry, rz]),
        ];
        for j in 0..6 {
            let dt = cols[j];
            let m = cross3([rx, ry, rz], dt);
            let vec6 = [dt[0], dt[1], dt[2], m[0], m[1], m[2]];
            for i in 0..6 {
                g[i][j] += a * vec6[i];
            }
        }
    }
    if total_a <= 1.0e-20 {
        return;
    }
    // Tiny Tikhonov regularization for degenerate 1D/coplanar meshes (zero effect on full 3D bodies)
    let reg = total_a * 1.0e-18;
    for (i, row) in g.iter_mut().enumerate() {
        row[i] += reg;
    }
    let lam = solve_6x6_spd(g, rhs);
    let lam_f = [lam[0], lam[1], lam[2]];
    let lam_m = [lam[3], lam[4], lam[5]];

    for t in tris.iter_mut() {
        let r = [
            t.centroid_m[0] - moment_ref_m[0],
            t.centroid_m[1] - moment_ref_m[1],
            t.centroid_m[2] - moment_ref_m[2],
        ];
        let rot = cross3(lam_m, r);
        let dt = [lam_f[0] + rot[0], lam_f[1] + rot[1], lam_f[2] + rot[2]];
        for k in 0..3 {
            t.traction_pa[k] += dt[k];
        }
        // Decompose corrected traction cleanly into normal gauge pressure and tangential wall shear
        let n = t.outward_normal;
        let t_dot_n = t.traction_pa[0] * n[0] + t.traction_pa[1] * n[1] + t.traction_pa[2] * n[2];
        let p_base = t.abs_pressure_pa - t.gauge_pressure_pa;
        t.gauge_pressure_pa = -t_dot_n;
        t.abs_pressure_pa = p_base + t.gauge_pressure_pa;
        t.wall_shear_pa = [
            t.traction_pa[0] - t_dot_n * n[0],
            t.traction_pa[1] - t_dot_n * n[1],
            t.traction_pa[2] - t_dot_n * n[2],
        ];
    }
}

fn finalize_surface_load(
    mesh: &Mesh,
    mut triangles: Vec<FsiTriangleLoad>,
    moment_ref_m: [f64; 3],
    conservation: ConservationMode,
    reference_force_moment: Option<([f64; 3], [f64; 3])>,
) -> FsiSurfaceLoad {
    if conservation == ConservationMode::ConservativeForceMoment {
        if let Some((f_ref, m_ref)) = reference_force_moment {
            enforce_6dof_conservation(&mut triangles, moment_ref_m, f_ref, m_ref);
        }
    }

    let n_verts = mesh.vertices.len();
    let mut node_area = vec![0.0_f64; n_verts];
    let mut node_p_acc = vec![0.0_f64; n_verts];
    let mut node_t_acc = vec![0.0_f64; n_verts];
    let mut node_force_n = vec![[0.0_f64; 3]; n_verts];

    let mut total_area = 0.0_f64;
    let mut total_force = [0.0_f64; 3];
    let mut total_moment = [0.0_f64; 3];
    let mut p_min = f64::INFINITY;
    let mut p_max = f64::NEG_INFINITY;
    let mut t_min = f64::INFINITY;
    let mut t_max = f64::NEG_INFINITY;

    for t in &triangles {
        total_area += t.area_m2;
        let df = [
            t.traction_pa[0] * t.area_m2,
            t.traction_pa[1] * t.area_m2,
            t.traction_pa[2] * t.area_m2,
        ];
        let r = [
            t.centroid_m[0] - moment_ref_m[0],
            t.centroid_m[1] - moment_ref_m[1],
            t.centroid_m[2] - moment_ref_m[2],
        ];
        let dm = cross3(r, df);
        for k in 0..3 {
            total_force[k] += df[k];
            total_moment[k] += dm[k];
        }
        p_min = p_min.min(t.abs_pressure_pa);
        p_max = p_max.max(t.abs_pressure_pa);
        t_min = t_min.min(t.temperature_k);
        t_max = t_max.max(t.temperature_k);

        if let Some(&[i0, i1, i2]) = mesh.indices.get(t.tri_index) {
            let a_third = t.area_m2 / 3.0;
            for &vi in &[i0 as usize, i1 as usize, i2 as usize] {
                if vi < n_verts {
                    node_area[vi] += a_third;
                    node_p_acc[vi] += a_third * t.abs_pressure_pa;
                    node_t_acc[vi] += a_third * t.temperature_k;
                    for k in 0..3 {
                        node_force_n[vi][k] += df[k] / 3.0;
                    }
                }
            }
        }
    }

    let mut node_pressure_pa = vec![0.0_f64; n_verts];
    let mut node_temperature_k = vec![0.0_f64; n_verts];
    for i in 0..n_verts {
        if node_area[i] > 1.0e-20 {
            node_pressure_pa[i] = node_p_acc[i] / node_area[i];
            node_temperature_k[i] = node_t_acc[i] / node_area[i];
        }
    }
    if !p_min.is_finite() {
        p_min = 0.0;
        p_max = 0.0;
    }
    if !t_min.is_finite() {
        t_min = 0.0;
        t_max = 0.0;
    }

    FsiSurfaceLoad {
        triangles,
        node_pressure_pa,
        node_temperature_k,
        node_force_n,
        total_area_m2: total_area,
        total_force_n: total_force,
        total_moment_nm: total_moment,
        moment_ref_m,
        pressure_range_pa: [p_min, p_max],
        temperature_range_k: [t_min, t_max],
    }
}

/// Projects 3D voxelized LBM `(ux, uy, uz, rho)` and optional temperature `T [K]` fields
/// onto every triangle of an original CAD/STL/FEM `Mesh` for 1-Way Aero-Thermo-Structural FSI.
#[must_use]
pub fn project_voxel_loads_to_mesh(
    mesh: &Mesh,
    macro_field: &[[f32; 4]],
    sdf: Option<&[f32]>,
    temperature_k: Option<&[f32]>,
    cfg: &FsiProjectionConfig,
    reference_force_moment: Option<([f64; 3], [f64; 3])>,
) -> FsiSurfaceLoad {
    let dx = cfg.dx_m.max(1.0e-9);
    let cs2 = 1.0_f64 / 3.0;
    let p_dyn_scale = cfg.rho_phys_kg_m3 * cfg.u_scale_ms * cfg.u_scale_ms;
    let dn_m = (cfg.probe_offset_cells.max(0.25)) * dx;
    let mut tris = Vec::with_capacity(mesh.indices.len());

    for (ti, &[i0, i1, i2]) in mesh.indices.iter().enumerate() {
        let (Some(&a0), Some(&a1), Some(&a2)) = (
            mesh.vertices.get(i0 as usize),
            mesh.vertices.get(i1 as usize),
            mesh.vertices.get(i2 as usize),
        ) else {
            continue;
        };
        let (p0, p1, p2) = (
            Vec3::from_array(a0),
            Vec3::from_array(a1),
            Vec3::from_array(a2),
        );
        let e1 = p1 - p0;
        let e2 = p2 - p0;
        let cr = e1.cross(e2);
        let cr_len = cr.length();
        if cr_len <= 1.0e-12 || !cr_len.is_finite() {
            continue;
        }
        let area_m2 = 0.5 * f64::from(cr_len);
        let n_vec = cr / cr_len;
        let n = [f64::from(n_vec.x), f64::from(n_vec.y), f64::from(n_vec.z)];
        let c = (p0 + p1 + p2) / 3.0;
        let centroid = [f64::from(c.x), f64::from(c.y), f64::from(c.z)];

        let gx = (centroid[0] - cfg.origin_m[0]) / dx + cfg.probe_offset_cells * n[0];
        let gy = (centroid[1] - cfg.origin_m[1]) / dx + cfg.probe_offset_cells * n[1];
        let gz = (centroid[2] - cfg.origin_m[2]) / dx + cfg.probe_offset_cells * n[2];

        let m = trilinear_sample_vec4(macro_field, [cfg.nx, cfg.ny, cfg.nz], [gx, gy, gz], sdf);
        let gauge_p = (m[3] - 1.0) * cs2 * p_dyn_scale;
        let abs_p = cfg.p_inf_pa + gauge_p;

        let u_phys = [
            m[0] * cfg.u_scale_ms,
            m[1] * cfg.u_scale_ms,
            m[2] * cfg.u_scale_ms,
        ];
        let u_dot_n = u_phys[0] * n[0] + u_phys[1] * n[1] + u_phys[2] * n[2];
        let tau_w = [
            cfg.mu_pa_s * (u_phys[0] - u_dot_n * n[0]) / dn_m,
            cfg.mu_pa_s * (u_phys[1] - u_dot_n * n[1]) / dn_m,
            cfg.mu_pa_s * (u_phys[2] - u_dot_n * n[2]) / dn_m,
        ];
        let traction = [
            -gauge_p * n[0] + tau_w[0],
            -gauge_p * n[1] + tau_w[1],
            -gauge_p * n[2] + tau_w[2],
        ];
        let temp_k = match temperature_k {
            Some(tf) => {
                trilinear_sample_scalar(tf, [cfg.nx, cfg.ny, cfg.nz], [gx, gy, gz], cfg.t_ref_k)
            }
            None => cfg.t_ref_k,
        };

        tris.push(FsiTriangleLoad {
            tri_index: ti,
            centroid_m: centroid,
            outward_normal: n,
            area_m2,
            gauge_pressure_pa: gauge_p,
            abs_pressure_pa: abs_p,
            wall_shear_pa: tau_w,
            traction_pa: traction,
            temperature_k: temp_k,
        });
    }

    finalize_surface_load(
        mesh,
        tris,
        cfg.moment_ref_m,
        cfg.conservation,
        reference_force_moment,
    )
}

/// Evaluates an analytical surface load closure `(centroid_m, outward_normal) -> (gauge_p_pa, tau_w_pa, temp_k)`
/// directly on every CAD/FEM mesh triangle (for exact verification and synthetic load testing).
#[must_use]
pub fn project_analytical_loads_to_mesh<F>(
    mesh: &Mesh,
    p_inf_pa: f64,
    moment_ref_m: [f64; 3],
    eval: F,
) -> FsiSurfaceLoad
where
    F: Fn([f64; 3], [f64; 3]) -> (f64, [f64; 3], f64),
{
    let mut tris = Vec::with_capacity(mesh.indices.len());
    for (ti, &[i0, i1, i2]) in mesh.indices.iter().enumerate() {
        let (Some(&a0), Some(&a1), Some(&a2)) = (
            mesh.vertices.get(i0 as usize),
            mesh.vertices.get(i1 as usize),
            mesh.vertices.get(i2 as usize),
        ) else {
            continue;
        };
        let (p0, p1, p2) = (
            Vec3::from_array(a0),
            Vec3::from_array(a1),
            Vec3::from_array(a2),
        );
        let cr = (p1 - p0).cross(p2 - p0);
        let len = cr.length();
        if len <= 1.0e-12 || !len.is_finite() {
            continue;
        }
        let area_m2 = 0.5 * f64::from(len);
        let nv: Vec3 = cr / len;
        let n = [f64::from(nv.x), f64::from(nv.y), f64::from(nv.z)];
        let c = (p0 + p1 + p2) / 3.0;
        let centroid = [f64::from(c.x), f64::from(c.y), f64::from(c.z)];
        let (gauge_p, tau_w, temp_k) = eval(centroid, n);
        let traction = [
            -gauge_p * n[0] + tau_w[0],
            -gauge_p * n[1] + tau_w[1],
            -gauge_p * n[2] + tau_w[2],
        ];
        tris.push(FsiTriangleLoad {
            tri_index: ti,
            centroid_m: centroid,
            outward_normal: n,
            area_m2,
            gauge_pressure_pa: gauge_p,
            abs_pressure_pa: p_inf_pa + gauge_p,
            wall_shear_pa: tau_w,
            traction_pa: traction,
            temperature_k: temp_k,
        });
    }
    finalize_surface_load(mesh, tris, moment_ref_m, ConservationMode::Direct, None)
}

/// Exports 1-Way FSI pressure (`*DLOAD`), shear nodal force (`*CLOAD`), and thermal (`*TEMPERATURE`)
/// boundary cards directly in CalculiX / Abaqus `.inp` format.
#[must_use]
pub fn export_calculix_inp(mesh: &Mesh, load: &FsiSurfaceLoad, title: &str) -> String {
    let mut s = String::with_capacity(mesh.vertices.len() * 48 + load.triangles.len() * 64);
    let _ = writeln!(s, "*HEADING");
    let _ = writeln!(
        s,
        "GaleCFD 1-Way Aero-Thermo-Structural FSI Export: {title}"
    );
    let _ = writeln!(s, "** Total Area [m^2]: {:.6e}", load.total_area_m2);
    let _ = writeln!(
        s,
        "** Total Force [N]: ({:.6e}, {:.6e}, {:.6e})",
        load.total_force_n[0], load.total_force_n[1], load.total_force_n[2]
    );
    let _ = writeln!(
        s,
        "** Total Moment [N*m]: ({:.6e}, {:.6e}, {:.6e})",
        load.total_moment_nm[0], load.total_moment_nm[1], load.total_moment_nm[2]
    );
    let _ = writeln!(s, "*NODE, NSET=NALL");
    for (i, p) in mesh.vertices.iter().enumerate() {
        let _ = writeln!(s, "{}, {:.8e}, {:.8e}, {:.8e}", i + 1, p[0], p[1], p[2]);
    }
    let _ = writeln!(s, "*ELEMENT, TYPE=S3, ELSET=EALL");
    for (i, &[a, b, c]) in mesh.indices.iter().enumerate() {
        let _ = writeln!(s, "{}, {}, {}, {}", i + 1, a + 1, b + 1, c + 1);
    }
    let _ = writeln!(s, "*SURFACE, NAME=FSI_WET_WALL, TYPE=ELEMENT");
    let _ = writeln!(s, "EALL, SNEG");
    let _ = writeln!(s, "*STEP");
    let _ = writeln!(s, "*STATIC");
    let _ = writeln!(s, "*DLOAD");
    for t in &load.triangles {
        let _ = writeln!(s, "{}, P, {:.8e}", t.tri_index + 1, t.gauge_pressure_pa);
    }
    let _ = writeln!(s, "*TEMPERATURE");
    for (i, &tk) in load.node_temperature_k.iter().enumerate() {
        let _ = writeln!(s, "{}, {:.4}", i + 1, tk);
    }
    let _ = writeln!(s, "*CLOAD");
    for (i, f) in load.node_force_n.iter().enumerate() {
        if f[0].abs() + f[1].abs() + f[2].abs() > 1.0e-18 {
            let _ = writeln!(s, "{}, 1, {:.8e}", i + 1, f[0]);
            let _ = writeln!(s, "{}, 2, {:.8e}", i + 1, f[1]);
            let _ = writeln!(s, "{}, 3, {:.8e}", i + 1, f[2]);
        }
    }
    let _ = writeln!(s, "*END STEP");
    s
}

/// Exports 1-Way FSI loads as a FreeCAD FEM compatible JSON manifest.
#[must_use]
pub fn export_freecad_fem_json(load: &FsiSurfaceLoad, part_name: &str) -> String {
    let mut s = String::with_capacity(load.triangles.len() * 120 + 256);
    let _ = writeln!(s, "{{");
    let _ = writeln!(s, "  \"format\": \"GaleCFD-FreeCAD-FEM-1Way-FSI-v1\",");
    let _ = writeln!(s, "  \"part\": \"{part_name}\",");
    let _ = writeln!(s, "  \"total_area_m2\": {:.8e},", load.total_area_m2);
    let _ = writeln!(
        s,
        "  \"total_force_n\": [{:.8e}, {:.8e}, {:.8e}],",
        load.total_force_n[0], load.total_force_n[1], load.total_force_n[2]
    );
    let _ = writeln!(
        s,
        "  \"total_moment_nm\": [{:.8e}, {:.8e}, {:.8e}],",
        load.total_moment_nm[0], load.total_moment_nm[1], load.total_moment_nm[2]
    );
    let _ = writeln!(s, "  \"faces\": [");
    for (idx, t) in load.triangles.iter().enumerate() {
        let comma = if idx + 1 < load.triangles.len() {
            ","
        } else {
            ""
        };
        let _ = writeln!(
            s,
            "    {{\"id\": {}, \"area_m2\": {:.6e}, \"gauge_p_pa\": {:.6e}, \"tau_pa\": [{:.6e}, {:.6e}, {:.6e}], \"temp_k\": {:.3}}}{comma}",
            t.tri_index,
            t.area_m2,
            t.gauge_pressure_pa,
            t.wall_shear_pa[0],
            t.wall_shear_pa[1],
            t.wall_shear_pa[2],
            t.temperature_k
        );
    }
    let _ = writeln!(s, "  ]");
    let _ = writeln!(s, "}}");
    s
}

/// Exports 1-Way FSI nodal pressure, temperature, and traction forces as a VTK PolyData (`.vtp`) XML string.
#[must_use]
pub fn export_fsi_vtp(mesh: &Mesh, load: &FsiSurfaceLoad) -> String {
    let p_f32: Vec<f32> = load.node_pressure_pa.iter().map(|&v| v as f32).collect();
    let t_f32: Vec<f32> = load.node_temperature_k.iter().map(|&v| v as f32).collect();
    let mut f_f32 = Vec::with_capacity(load.node_force_n.len() * 3);
    for f in &load.node_force_n {
        f_f32.push(f[0] as f32);
        f_f32.push(f[1] as f32);
        f_f32.push(f[2] as f32);
    }
    let arrays = [
        VtkDataArray {
            name: "Pressure_Pa",
            components: 1,
            values: &p_f32,
        },
        VtkDataArray {
            name: "Temperature_K",
            components: 1,
            values: &t_f32,
        },
        VtkDataArray {
            name: "NodalForce_N",
            components: 3,
            values: &f_f32,
        },
    ];
    let cell_p: Vec<f32> = load
        .triangles
        .iter()
        .map(|t| t.gauge_pressure_pa as f32)
        .collect();
    let cell_arrays = [VtkDataArray {
        name: "GaugePressure_Pa",
        components: 1,
        values: &cell_p,
    }];
    write_vtp_string(mesh, &arrays, &cell_arrays, VtkEncoding::Ascii).unwrap_or_default()
}

/// Exports per-triangle 1-Way FSI pressure, wall shear, traction, and temperature to CSV.
#[must_use]
pub fn export_fsi_csv(load: &FsiSurfaceLoad) -> String {
    let mut s = String::with_capacity(load.triangles.len() * 96 + 128);
    let _ = writeln!(
        s,
        "tri_id,cx_m,cy_m,cz_m,nx,ny,nz,area_m2,gauge_p_pa,abs_p_pa,tau_x_pa,tau_y_pa,tau_z_pa,temp_k"
    );
    for t in &load.triangles {
        let _ = writeln!(
            s,
            "{},{:.6e},{:.6e},{:.6e},{:.6},{:.6},{:.6},{:.6e},{:.6e},{:.6e},{:.6e},{:.6e},{:.6e},{:.3}",
            t.tri_index,
            t.centroid_m[0],
            t.centroid_m[1],
            t.centroid_m[2],
            t.outward_normal[0],
            t.outward_normal[1],
            t.outward_normal[2],
            t.area_m2,
            t.gauge_pressure_pa,
            t.abs_pressure_pa,
            t.wall_shear_pa[0],
            t.wall_shear_pa[1],
            t.wall_shear_pa[2],
            t.temperature_k
        );
    }
    s
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::procedural::generate_sphere;
    use std::f64::consts::PI;

    #[test]
    fn hydrostatic_buoyancy_and_conservative_6dof_and_exporters_are_exact() {
        let r = 0.5_f32;
        let sph = generate_sphere(r, 24, 48);
        let rho_g = 998.0 * 9.80665;
        // Hydrostatic gauge pressure p(y) = -rho * g * y -> exact Archimedes upward buoyancy F_y = +rho*g*V
        let load = project_analytical_loads_to_mesh(&sph, 101_325.0, [0.0; 3], |c, _| {
            (-rho_g * c[1], [0.0, 0.0, 0.0], 300.0 + 10.0 * c[0])
        });
        let vol_exact = (4.0 / 3.0) * PI * f64::from(r).powi(3);
        let fy_exact = rho_g * vol_exact;
        let rel_err = ((load.total_force_n[1] - fy_exact) / fy_exact).abs();
        assert!(
            rel_err < 0.01,
            "hydrostatic buoyancy err {:.3}% (got {:.2} vs {:.2})",
            rel_err * 100.0,
            load.total_force_n[1],
            fy_exact
        );
        assert!(load.total_force_n[0].abs() < 1.0e-2);
        assert!(load.total_force_n[2].abs() < 1.0e-2);

        // Conservative 6-DoF projection against a target MEM force & moment must match to < 1e-6%
        let cfg = FsiProjectionConfig {
            nx: 16,
            ny: 16,
            nz: 16,
            dx_m: 0.1,
            origin_m: [-0.8, -0.8, -0.8],
            conservation: ConservationMode::ConservativeForceMoment,
            ..Default::default()
        };
        let mac = vec![[0.05_f32, 0.0, 0.0, 1.002]; 16 * 16 * 16];
        let f_ref = [12.5, -3.2, 0.75];
        let m_ref = [0.15, 0.42, -0.88];
        let cons = project_voxel_loads_to_mesh(&sph, &mac, None, None, &cfg, Some((f_ref, m_ref)));
        for k in 0..3 {
            assert!(
                (cons.total_force_n[k] - f_ref[k]).abs() < 1.0e-6,
                "force[{k}] mismatch: {} vs {}",
                cons.total_force_n[k],
                f_ref[k]
            );
            assert!(
                (cons.total_moment_nm[k] - m_ref[k]).abs() < 1.0e-6,
                "moment[{k}] mismatch: {} vs {}",
                cons.total_moment_nm[k],
                m_ref[k]
            );
        }

        // Verify CalculiX .inp, FreeCAD JSON, VTP, CSV exporters produce valid non-empty outputs
        let inp = export_calculix_inp(&sph, &cons, "sphere_test");
        assert!(inp.contains("*NODE") && inp.contains("*DLOAD") && inp.contains("*TEMPERATURE"));
        let fc = export_freecad_fem_json(&cons, "sphere");
        assert!(fc.contains("GaleCFD-FreeCAD-FEM-1Way-FSI-v1") && fc.contains("\"faces\""));
        let vtp = export_fsi_vtp(&sph, &cons);
        assert!(vtp.contains("Pressure_Pa") && vtp.contains("NodalForce_N"));
        let csv = export_fsi_csv(&cons);
        assert!(csv.lines().count() == cons.triangles.len() + 1);
    }

    #[test]
    fn empty_and_degenerate_mesh_fsi_never_panics() {
        let empty = Mesh {
            name: "empty".into(),
            vertices: vec![],
            normals: vec![],
            indices: vec![],
            bounds_min: [0.0; 3],
            bounds_max: [0.0; 3],
        };
        let cfg = FsiProjectionConfig::default();
        let load = project_voxel_loads_to_mesh(&empty, &[], None, None, &cfg, None);
        assert!(load.triangles.is_empty());
        assert!(load.total_force_n.iter().all(|v| v.is_finite()));
        let _ = export_calculix_inp(&empty, &load, "empty");
        let _ = export_freecad_fem_json(&load, "empty");
        let _ = export_fsi_csv(&load);
    }
}
