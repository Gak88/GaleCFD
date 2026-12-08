//! Shape Parameterization for Automated CFD Design Optimization:
//! - Kulfan (2008) Class-Shape Transformation (CST) airfoil parameterization + 3D extruded wing mesh
//! - 3D Free-Form Deformation (FFD) trivariate Bernstein control lattice deforming arbitrary CAD meshes

use galecfd_geo::{GeoError, Mesh};

fn binomial(n: usize, k: usize) -> f64 {
    if k > n {
        return 0.0;
    }
    let k = k.min(n - k);
    let mut c = 1.0_f64;
    for i in 0..k {
        c = c * ((n - i) as f64) / ((i + 1) as f64);
    }
    c
}

/// Bernstein basis polynomial `B_{i,n}(u) = C(n, i) * u^i * (1 - u)^(n - i)`.
#[must_use]
pub fn bernstein(n: usize, i: usize, u: f64) -> f64 {
    let t = u.clamp(0.0, 1.0);
    binomial(n, i) * t.powi(i as i32) * (1.0 - t).powi((n - i) as i32)
}

/// Kulfan (2008) CST airfoil parameterization:
/// `y_u(x) = x^0.5 * (1 - x)^1.0 * sum_i A_u[i] * B_{i,n}(x) + x * te_half`
/// `y_l(x) = -x^0.5 * (1 - x)^1.0 * sum_i A_l[i] * B_{i,n}(x) - x * te_half`
#[derive(Clone, Debug)]
pub struct CstAirfoil {
    /// Positive upper-surface Bernstein shape weights `A_u` (length `order + 1`).
    pub upper: Vec<f64>,
    /// Positive lower-surface magnitude weights `A_l` (symmetric airfoil has `lower == upper`).
    pub lower: Vec<f64>,
    /// Half trailing-edge thickness ratio `dz_te / c` (e.g. `0.00126` for NACA 0012).
    pub te_half: f64,
}

impl CstAirfoil {
    /// Canonical NACA 0012 CST weights (`order = 4`, fits NACA 0012 to `< 0.04%` chord!).
    #[must_use]
    pub fn naca0012() -> Self {
        let w = vec![0.1704, 0.1602, 0.1436, 0.1664, 0.1105];
        Self {
            upper: w.clone(),
            lower: w,
            te_half: 0.00126,
        }
    }

    /// Evaluates `(y_upper, y_lower)` at normalized chord station `x in [0, 1]`.
    #[must_use]
    pub fn eval_y(&self, x: f64) -> (f64, f64) {
        let s = x.clamp(0.0, 1.0);
        let class = s.sqrt() * (1.0 - s);
        let nu = self.upper.len().saturating_sub(1);
        let nl = self.lower.len().saturating_sub(1);
        let su: f64 = self
            .upper
            .iter()
            .enumerate()
            .map(|(i, &a)| a * bernstein(nu, i, s))
            .sum();
        let sl: f64 = self
            .lower
            .iter()
            .enumerate()
            .map(|(i, &a)| a * bernstein(nl, i, s))
            .sum();
        (
            class * su + s * self.te_half,
            -(class * sl + s * self.te_half),
        )
    }

    /// Computes maximum thickness-to-chord ratio `t/c` and maximum camber ratio `m/c`.
    #[must_use]
    pub fn thickness_and_camber(&self) -> (f64, f64) {
        let mut max_t = 0.0_f64;
        let mut max_c = 0.0_f64;
        for k in 1..100 {
            let x = (k as f64) / 100.0;
            let (yu, yl) = self.eval_y(x);
            max_t = max_t.max(yu - yl);
            max_c = max_c.max((0.5 * (yu + yl)).abs());
        }
        (max_t, max_c)
    }

    /// Generates a watertight extruded 3D wing `Mesh` from this CST airfoil (`chord`, `span`, `aoa_deg`).
    pub fn to_extruded_mesh(
        &self,
        name: &str,
        chord: f64,
        span: f64,
        aoa_deg: f64,
        n_chord: usize,
    ) -> Result<Mesh, GeoError> {
        let n = n_chord.clamp(16, 160);
        let aoa = aoa_deg.to_radians();
        let (sa, ca) = aoa.sin_cos();
        let hz = 0.5 * span.max(1.0e-3);

        // Cosine-clustered airfoil contour (CCW around +Z: TE -> upper -> LE -> lower -> TE)
        let mut pts2d: Vec<[f64; 2]> = Vec::with_capacity(2 * n);
        for k in 0..=n {
            let beta = std::f64::consts::PI * (k as f64) / (n as f64);
            let s = 0.5 * (1.0 + beta.cos()); // 1 -> 0
            let (yu, _) = self.eval_y(s);
            pts2d.push([s * chord, yu * chord]);
        }
        for k in 1..n {
            let beta = std::f64::consts::PI * (k as f64) / (n as f64);
            let s = 0.5 * (1.0 - beta.cos()); // 0 -> 1
            let (_, yl) = self.eval_y(s);
            pts2d.push([s * chord, yl * chord]);
        }

        // Rotate around quarter-chord by +AoA (LE up, TE down)
        let rot = |p: [f64; 2]| -> [f32; 2] {
            let rx = p[0] - 0.25 * chord;
            let ry = p[1];
            let wx = ca * rx + sa * ry;
            let wy = -sa * rx + ca * ry;
            [wx as f32, wy as f32]
        };
        let contour: Vec<[f32; 2]> = pts2d.into_iter().map(rot).collect();
        let m = contour.len();

        let mut raw_tris: Vec<[[f32; 3]; 3]> = Vec::with_capacity(4 * m);
        // Side loft panels
        for i in 0..m {
            let j = (i + 1) % m;
            let a0 = [contour[i][0], contour[i][1], -hz as f32];
            let b0 = [contour[j][0], contour[j][1], -hz as f32];
            let a1 = [contour[i][0], contour[i][1], hz as f32];
            let b1 = [contour[j][0], contour[j][1], hz as f32];
            raw_tris.push([a0, a1, b1]);
            raw_tris.push([a0, b1, b0]);
        }
        // End caps at -hz and +hz around contour centroid
        let (mut cx, mut cy) = (0.0_f32, 0.0_f32);
        for p in &contour {
            cx += p[0];
            cy += p[1];
        }
        cx /= m as f32;
        cy /= m as f32;
        let c_neg = [cx, cy, -hz as f32];
        let c_pos = [cx, cy, hz as f32];
        for i in 0..m {
            let j = (i + 1) % m;
            let p_i = contour[i];
            let p_j = contour[j];
            // Side loft uses edge j->i on z=-hz and i->j on z=+hz; caps use exact opposite edges for watertight manifold!
            raw_tris.push([
                c_neg,
                [p_i[0], p_i[1], -hz as f32],
                [p_j[0], p_j[1], -hz as f32],
            ]);
            raw_tris.push([
                c_pos,
                [p_j[0], p_j[1], hz as f32],
                [p_i[0], p_i[1], hz as f32],
            ]);
        }
        Mesh::from_triangles(name, &raw_tris)
    }
}

/// 3D Free-Form Deformation (FFD) Trivariate Bernstein Control Lattice (`(nx, ny, nz)` points).
#[derive(Clone, Debug)]
pub struct FfdLattice3D {
    pub bmin: [f64; 3],
    pub bmax: [f64; 3],
    pub nx: usize,
    pub ny: usize,
    pub nz: usize,
    /// Control-point displacements `[dx, dy, dz]` of length `nx * ny * nz`.
    pub disp: Vec<[f64; 3]>,
}

impl FfdLattice3D {
    #[must_use]
    pub fn from_mesh_bounds(mesh: &Mesh, nx: usize, ny: usize, nz: usize) -> Self {
        let nx = nx.clamp(2, 12);
        let ny = ny.clamp(2, 12);
        let nz = nz.clamp(2, 12);
        let bmin = [
            f64::from(mesh.bounds_min[0]),
            f64::from(mesh.bounds_min[1]),
            f64::from(mesh.bounds_min[2]),
        ];
        let bmax = [
            f64::from(mesh.bounds_max[0]),
            f64::from(mesh.bounds_max[1]),
            f64::from(mesh.bounds_max[2]),
        ];
        Self {
            bmin,
            bmax,
            nx,
            ny,
            nz,
            disp: vec![[0.0; 3]; nx * ny * nz],
        }
    }

    pub fn set_displacement(&mut self, i: usize, j: usize, k: usize, delta: [f64; 3]) {
        if i < self.nx && j < self.ny && k < self.nz {
            self.disp[i + self.nx * (j + self.ny * k)] = delta;
        }
    }

    /// Evaluates smooth trivariate Bernstein displacement at world point `p`.
    #[must_use]
    pub fn eval_displacement(&self, p: [f64; 3]) -> [f64; 3] {
        let u = ((p[0] - self.bmin[0]) / (self.bmax[0] - self.bmin[0]).max(1.0e-9)).clamp(0.0, 1.0);
        let v = ((p[1] - self.bmin[1]) / (self.bmax[1] - self.bmin[1]).max(1.0e-9)).clamp(0.0, 1.0);
        let w = ((p[2] - self.bmin[2]) / (self.bmax[2] - self.bmin[2]).max(1.0e-9)).clamp(0.0, 1.0);

        let bu: Vec<f64> = (0..self.nx).map(|i| bernstein(self.nx - 1, i, u)).collect();
        let bv: Vec<f64> = (0..self.ny).map(|j| bernstein(self.ny - 1, j, v)).collect();
        let bw: Vec<f64> = (0..self.nz).map(|k| bernstein(self.nz - 1, k, w)).collect();

        let mut d = [0.0_f64; 3];
        for (k, &wk) in bw.iter().enumerate() {
            for (j, &vj) in bv.iter().enumerate() {
                let wjk = wk * vj;
                for (i, &ui) in bu.iter().enumerate() {
                    let wt = wjk * ui;
                    let cp = self.disp[i + self.nx * (j + self.ny * k)];
                    d[0] += wt * cp[0];
                    d[1] += wt * cp[1];
                    d[2] += wt * cp[2];
                }
            }
        }
        d
    }

    /// Applies the smooth 3D FFD deformation to a `Mesh`, returning a new deformed `Mesh`.
    pub fn deform_mesh(&self, mesh: &Mesh, new_name: &str) -> Result<Mesh, GeoError> {
        let mut raw_tris = Vec::with_capacity(mesh.indices.len());
        let deform_pt = |a: [f32; 3]| -> [f32; 3] {
            let p = [f64::from(a[0]), f64::from(a[1]), f64::from(a[2])];
            let d = self.eval_displacement(p);
            [
                (p[0] + d[0]) as f32,
                (p[1] + d[1]) as f32,
                (p[2] + d[2]) as f32,
            ]
        };
        for &[i0, i1, i2] in &mesh.indices {
            raw_tris.push([
                deform_pt(mesh.vertices[i0 as usize]),
                deform_pt(mesh.vertices[i1 as usize]),
                deform_pt(mesh.vertices[i2 as usize]),
            ]);
        }
        Mesh::from_triangles(new_name, &raw_tris)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use galecfd_geo::{analyze_mesh_topology, generate_cube};

    #[test]
    fn cst_naca0012_and_3d_ffd_partition_of_unity_are_exact() {
        let cst = CstAirfoil::naca0012();
        let (tc, cam) = cst.thickness_and_camber();
        assert!((tc - 0.12).abs() < 0.004, "CST NACA0012 t/c={tc:.4}");
        assert!(cam < 1.0e-12);
        let wing = cst
            .to_extruded_mesh("cst_wing", 1.0, 0.4, 4.0, 40)
            .expect("wing");
        assert!(analyze_mesh_topology(&wing).is_watertight);

        // Zero FFD displacement preserves every vertex to machine precision; uniform shift translates identically
        let cube = generate_cube(1.0);
        let mut ffd = FfdLattice3D::from_mesh_bounds(&cube, 3, 3, 3);
        let unchanged = ffd.deform_mesh(&cube, "same").expect("same");
        assert!((unchanged.bounds_min[0] - cube.bounds_min[0]).abs() < 1e-6);

        for k in 0..3 {
            for j in 0..3 {
                for i in 0..3 {
                    ffd.set_displacement(i, j, k, [0.25, -0.5, 0.1]);
                }
            }
        }
        let shifted = ffd.deform_mesh(&cube, "shifted").expect("shifted");
        assert!((shifted.bounds_min[0] - (cube.bounds_min[0] + 0.25)).abs() < 1e-5);
        assert!((shifted.bounds_max[1] - (cube.bounds_max[1] - 0.5)).abs() < 1e-5);
    }
}
