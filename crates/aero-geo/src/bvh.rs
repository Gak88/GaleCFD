//! Cache-friendly flat linear BVH for fast parallel parity raycasting and narrow-band SDF queries.

use glam::Vec3;

const EPS_RAY: f32 = 1.0e-5;
const MAX_TREE_DEPTH: usize = 48;

/// 32-byte aligned flat BVH node in DFS preorder.
/// When `count > 0`, the node is a leaf referencing `tris[right_or_first .. right_or_first + count]`.
/// When `count == 0`, the node is internal: left child is `node_idx + 1`, right child is `right_or_first`.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct BvhNode {
    pub aabb_min: [f32; 3],
    pub right_or_first: u32,
    pub aabb_max: [f32; 3],
    pub count: u32,
}

#[derive(Clone, Copy, Debug)]
pub struct BvhTri {
    pub a: Vec3,
    pub b: Vec3,
    pub c: Vec3,
}

#[derive(Clone, Debug)]
pub struct Bvh {
    nodes: Vec<BvhNode>,
    tris: Vec<BvhTri>,
}

#[derive(Clone, Copy)]
struct BuildTri {
    tri: BvhTri,
    centroid: Vec3,
    aabb_min: Vec3,
    aabb_max: Vec3,
}

impl Bvh {
    /// Builds a balanced flat linear BVH over `raw_tris` without deep call-stack recursion risk.
    #[must_use]
    pub fn build(raw_tris: &[[Vec3; 3]]) -> Self {
        if raw_tris.is_empty() {
            return Self {
                nodes: Vec::new(),
                tris: Vec::new(),
            };
        }

        let mut items: Vec<BuildTri> = raw_tris
            .iter()
            .filter_map(|&[a, b, c]| {
                if !a.is_finite() || !b.is_finite() || !c.is_finite() {
                    return None;
                }
                let aabb_min = a.min(b).min(c);
                let aabb_max = a.max(b).max(c);
                let centroid = (a + b + c) * (1.0 / 3.0);
                Some(BuildTri {
                    tri: BvhTri { a, b, c },
                    centroid,
                    aabb_min,
                    aabb_max,
                })
            })
            .collect();

        if items.is_empty() {
            return Self {
                nodes: Vec::new(),
                tris: Vec::new(),
            };
        }

        let n_tris = items.len();
        let mut nodes = Vec::with_capacity(n_tris * 2);
        Self::build_recursive(&mut items, 0, n_tris, 0, &mut nodes);
        let tris = items.into_iter().map(|it| it.tri).collect();
        Self { nodes, tris }
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.nodes.is_empty() || self.tris.is_empty()
    }

    fn build_recursive(
        items: &mut [BuildTri],
        start: usize,
        end: usize,
        depth: usize,
        nodes: &mut Vec<BvhNode>,
    ) {
        let mut b_min = Vec3::splat(f32::INFINITY);
        let mut b_max = Vec3::splat(f32::NEG_INFINITY);
        let mut c_min = Vec3::splat(f32::INFINITY);
        let mut c_max = Vec3::splat(f32::NEG_INFINITY);

        for item in &items[start..end] {
            b_min = b_min.min(item.aabb_min);
            b_max = b_max.max(item.aabb_max);
            c_min = c_min.min(item.centroid);
            c_max = c_max.max(item.centroid);
        }

        let count = end - start;
        let node_idx = nodes.len();
        nodes.push(BvhNode {
            aabb_min: b_min.to_array(),
            right_or_first: start as u32,
            aabb_max: b_max.to_array(),
            count: count as u32,
        });

        if count <= 4 || depth >= MAX_TREE_DEPTH {
            return;
        }

        let c_ext = c_max - c_min;
        let axis = if c_ext.x >= c_ext.y && c_ext.x >= c_ext.z {
            0
        } else if c_ext.y >= c_ext.z {
            1
        } else {
            2
        };

        let mid = if c_ext[axis] <= 1.0e-6 {
            start + count / 2
        } else {
            let split_val = 0.5 * (c_min[axis] + c_max[axis]);
            let mut i = start;
            let mut j = end;
            while i < j {
                if items[i].centroid[axis] < split_val {
                    i += 1;
                } else {
                    j -= 1;
                    items.swap(i, j);
                }
            }
            if i == start || i == end {
                start + count / 2
            } else {
                i
            }
        };

        // Mark internal node (`count = 0`); left child immediately follows at `node_idx + 1`.
        nodes[node_idx].count = 0;
        Self::build_recursive(items, start, mid, depth + 1, nodes);
        let right_idx = nodes.len() as u32;
        nodes[node_idx].right_or_first = right_idx;
        Self::build_recursive(items, mid, end, depth + 1, nodes);
    }

    /// Appends all `+X` ray intersection coordinates at fixed `(py, pz)` into caller-owned `out_xs`.
    pub fn x_ray_intersections(&self, py: f32, pz: f32, out_xs: &mut Vec<f32>) {
        out_xs.clear();
        if self.nodes.is_empty() {
            return;
        }

        let mut stack = [0_u32; 64];
        let mut sp = 1usize;
        stack[0] = 0;

        while sp > 0 {
            sp -= 1;
            let idx = stack[sp] as usize;
            let node = self.nodes[idx];

            if py < node.aabb_min[1] - EPS_RAY
                || py > node.aabb_max[1] + EPS_RAY
                || pz < node.aabb_min[2] - EPS_RAY
                || pz > node.aabb_max[2] + EPS_RAY
            {
                continue;
            }

            if node.count > 0 {
                let first = node.right_or_first as usize;
                let last = first + node.count as usize;
                for tri in &self.tris[first..last] {
                    let p0 = tri.a;
                    let p1 = tri.b;
                    let p2 = tri.c;

                    let det = (p1.y - p0.y) * (p2.z - p0.z) - (p1.z - p0.z) * (p2.y - p0.y);
                    if det.abs() < 1.0e-12 {
                        continue;
                    }
                    let e0 = (p1.y - p0.y) * (pz - p0.z) - (p1.z - p0.z) * (py - p0.y);
                    let e1 = (p2.y - p1.y) * (pz - p1.z) - (p2.z - p1.z) * (py - p1.y);
                    let e2 = (p0.y - p2.y) * (pz - p2.z) - (p0.z - p2.z) * (py - p2.y);

                    let same_pos = e0 >= 0.0 && e1 >= 0.0 && e2 >= 0.0;
                    let same_neg = e0 <= 0.0 && e1 <= 0.0 && e2 <= 0.0;
                    if same_pos || same_neg {
                        let inv_det = 1.0 / det;
                        let x_hit = (e1 * p0.x + e2 * p1.x + e0 * p2.x) * inv_det;
                        if x_hit.is_finite() {
                            out_xs.push(x_hit);
                        }
                    }
                }
            } else if sp + 2 <= stack.len() {
                stack[sp] = node.right_or_first;
                stack[sp + 1] = (idx + 1) as u32;
                sp += 2;
            }
        }
    }

    /// Returns `true` if any triangle AABB expanded by `pad` overlaps `[box_min, box_max]`.
    /// Because node AABBs tighten around leaf triangle AABBs, checking `(node.min - pad) <= box_max`
    /// is conservative and prunes empty spatial macro-cells in O(log N) time.
    #[must_use]
    pub fn overlaps_padded_box(&self, box_min: Vec3, box_max: Vec3, pad: f32) -> bool {
        if self.nodes.is_empty() {
            return false;
        }
        let q_min = box_min - Vec3::splat(pad);
        let q_max = box_max + Vec3::splat(pad);

        let mut stack = [0_u32; 64];
        let mut sp = 1usize;
        stack[0] = 0;

        while sp > 0 {
            sp -= 1;
            let idx = stack[sp] as usize;
            let node = self.nodes[idx];

            if node.aabb_max[0] < q_min.x
                || node.aabb_min[0] > q_max.x
                || node.aabb_max[1] < q_min.y
                || node.aabb_min[1] > q_max.y
                || node.aabb_max[2] < q_min.z
                || node.aabb_min[2] > q_max.z
            {
                continue;
            }

            if node.count > 0 {
                let first = node.right_or_first as usize;
                let last = first + node.count as usize;
                for tri in &self.tris[first..last] {
                    let t_min = tri.a.min(tri.b).min(tri.c);
                    let t_max = tri.a.max(tri.b).max(tri.c);
                    if t_max.x >= q_min.x
                        && t_min.x <= q_max.x
                        && t_max.y >= q_min.y
                        && t_min.y <= q_max.y
                        && t_max.z >= q_min.z
                        && t_min.z <= q_max.z
                    {
                        return true;
                    }
                }
            } else if sp + 2 <= stack.len() {
                stack[sp] = node.right_or_first;
                stack[sp + 1] = (idx + 1) as u32;
                sp += 2;
            }
        }
        false
    }

    /// Returns exact squared distance from `p` to the nearest triangle within `max_dist_sq`,
    /// or `max_dist_sq` if no triangle lies closer.
    #[must_use]
    pub fn closest_dist_sq(&self, p: Vec3, max_dist_sq: f32) -> f32 {
        if self.nodes.is_empty() {
            return max_dist_sq;
        }
        let mut best_d2 = max_dist_sq;
        let root = self.nodes[0];
        if point_aabb_dist_sq(p, root.aabb_min, root.aabb_max) >= best_d2 {
            return best_d2;
        }

        let mut stack = [0_u32; 64];
        let mut sp = 1usize;
        stack[0] = 0;

        while sp > 0 {
            sp -= 1;
            let idx = stack[sp] as usize;
            let node = self.nodes[idx];

            if point_aabb_dist_sq(p, node.aabb_min, node.aabb_max) >= best_d2 {
                continue;
            }

            if node.count > 0 {
                let first = node.right_or_first as usize;
                let last = first + node.count as usize;
                for tri in &self.tris[first..last] {
                    let d2 = point_triangle_distance_sq(p, tri.a, tri.b, tri.c);
                    if d2 < best_d2 {
                        best_d2 = d2;
                    }
                }
            } else if sp + 2 <= stack.len() {
                let left_idx = idx + 1;
                let right_idx = node.right_or_first as usize;
                let d_l = point_aabb_dist_sq(
                    p,
                    self.nodes[left_idx].aabb_min,
                    self.nodes[left_idx].aabb_max,
                );
                let d_r = point_aabb_dist_sq(
                    p,
                    self.nodes[right_idx].aabb_min,
                    self.nodes[right_idx].aabb_max,
                );
                if d_l <= d_r {
                    if d_r < best_d2 {
                        stack[sp] = right_idx as u32;
                        sp += 1;
                    }
                    if d_l < best_d2 {
                        stack[sp] = left_idx as u32;
                        sp += 1;
                    }
                } else {
                    if d_l < best_d2 {
                        stack[sp] = left_idx as u32;
                        sp += 1;
                    }
                    if d_r < best_d2 {
                        stack[sp] = right_idx as u32;
                        sp += 1;
                    }
                }
            }
        }
        best_d2
    }
}

#[inline]
fn point_aabb_dist_sq(p: Vec3, b_min: [f32; 3], b_max: [f32; 3]) -> f32 {
    let dx = (b_min[0] - p.x).max(0.0).max(p.x - b_max[0]);
    let dy = (b_min[1] - p.y).max(0.0).max(p.y - b_max[1]);
    let dz = (b_min[2] - p.z).max(0.0).max(p.z - b_max[2]);
    dx * dx + dy * dy + dz * dz
}

/// Exact squared distance from point `p` to triangle `(a, b, c)` (Christer Ericson).
#[inline]
pub fn point_triangle_distance_sq(p: Vec3, a: Vec3, b: Vec3, c: Vec3) -> f32 {
    let ab = b - a;
    let ac = c - a;
    let ap = p - a;

    let d1 = ab.dot(ap);
    let d2 = ac.dot(ap);
    if d1 <= 0.0 && d2 <= 0.0 {
        return ap.length_squared();
    }

    let bp = p - b;
    let d3 = ab.dot(bp);
    let d4 = ac.dot(bp);
    if d3 >= 0.0 && d4 <= d3 {
        return bp.length_squared();
    }

    let vc = d1 * d4 - d3 * d2;
    if vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0 {
        let v = d1 / (d1 - d3);
        let proj = a + ab * v;
        return (p - proj).length_squared();
    }

    let cp = p - c;
    let d5 = ab.dot(cp);
    let d6 = ac.dot(cp);
    if d6 >= 0.0 && d5 <= d6 {
        return cp.length_squared();
    }

    let vb = d5 * d2 - d1 * d6;
    if vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0 {
        let w = d2 / (d2 - d6);
        let proj = a + ac * w;
        return (p - proj).length_squared();
    }

    let va = d3 * d6 - d5 * d4;
    if va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0 {
        let w = (d4 - d3) / ((d4 - d3) + (d5 - d6));
        let proj = b + (c - b) * w;
        return (p - proj).length_squared();
    }

    let denom = 1.0 / (va + vb + vc);
    let v = vb * denom;
    let w = vc * denom;
    let proj = a + ab * v + ac * w;
    (p - proj).length_squared()
}
