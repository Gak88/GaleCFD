//! Multi-body assembly scene tree, 3D transforms, and composite SDF voxelization.

use crate::spec::{DuctBoundaryConfig, PorousZone};
use galecfd_fans::{FanPort, FanShape};
use galecfd_geo::{
    voxelize_composite_meshes, CompositeBodyInput, Mesh, ThreeMfPart, TransformConfig, VoxelGrid,
};
use glam::{Mat3, Vec3};

/// Simulation role assigned to each object in a multi-body assembly.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum BodyRole {
    #[default]
    Solid,
    FanZone(usize),
    PorousZone(usize),
    InletPatch,
    OutletPatch,
}

impl BodyRole {
    #[must_use]
    pub const fn is_solid(self) -> bool {
        matches!(self, Self::Solid)
    }

    #[must_use]
    pub fn code(self) -> String {
        match self {
            Self::Solid => "solid".to_string(),
            Self::FanZone(i) => format!("fan:{i}"),
            Self::PorousZone(i) => format!("porous:{i}"),
            Self::InletPatch => "inlet_patch".to_string(),
            Self::OutletPatch => "outlet_patch".to_string(),
        }
    }

    #[must_use]
    pub fn from_code(raw: &str) -> Option<Self> {
        let s = raw.trim().to_ascii_lowercase();
        if s == "solid" {
            Some(Self::Solid)
        } else if s == "inlet_patch" || s == "inlet-patch" {
            Some(Self::InletPatch)
        } else if s == "outlet_patch" || s == "outlet-patch" {
            Some(Self::OutletPatch)
        } else if let Some(rest) = s.strip_prefix("fan:") {
            rest.parse::<usize>().ok().map(|i| Self::FanZone(i.min(7)))
        } else if let Some(rest) = s.strip_prefix("porous:") {
            rest.parse::<usize>()
                .ok()
                .map(|i| Self::PorousZone(i.min(7)))
        } else {
            None
        }
    }
}

/// Per-object rigid + scale + mirror transform applied prior to assembly fitting.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ObjectTransform {
    pub translate: [f32; 3],
    pub rotate_deg: [f32; 3],
    pub scale: [f32; 3],
    pub mirror: [bool; 3],
}

impl Default for ObjectTransform {
    fn default() -> Self {
        Self {
            translate: [0.0, 0.0, 0.0],
            rotate_deg: [0.0, 0.0, 0.0],
            scale: [1.0, 1.0, 1.0],
            mirror: [false, false, false],
        }
    }
}

impl ObjectTransform {
    #[must_use]
    pub fn sanitized(&self) -> Self {
        let san_t = |v: f32| {
            if v.is_finite() {
                v.clamp(-1.0e6, 1.0e6)
            } else {
                0.0
            }
        };
        let san_r = |v: f32| {
            if v.is_finite() {
                v.clamp(-360.0, 360.0)
            } else {
                0.0
            }
        };
        let san_s = |v: f32| {
            if v.is_finite() && v.abs() > 1.0e-4 {
                v.clamp(-1000.0, 1000.0)
            } else {
                1.0
            }
        };
        Self {
            translate: [
                san_t(self.translate[0]),
                san_t(self.translate[1]),
                san_t(self.translate[2]),
            ],
            rotate_deg: [
                san_r(self.rotate_deg[0]),
                san_r(self.rotate_deg[1]),
                san_r(self.rotate_deg[2]),
            ],
            scale: [
                san_s(self.scale[0]),
                san_s(self.scale[1]),
                san_s(self.scale[2]),
            ],
            mirror: self.mirror,
        }
    }

    #[must_use]
    pub fn apply_to_mesh(&self, src: &Mesh) -> Mesh {
        let t = self.sanitized();
        let center = Vec3::from_array(src.center().to_array());
        let rx = t.rotate_deg[0].to_radians();
        let ry = t.rotate_deg[1].to_radians();
        let rz = t.rotate_deg[2].to_radians();
        let rot = Mat3::from_rotation_y(ry) * Mat3::from_rotation_z(rz) * Mat3::from_rotation_x(rx);
        let sx = if t.mirror[0] { -t.scale[0] } else { t.scale[0] };
        let sy = if t.mirror[1] { -t.scale[1] } else { t.scale[1] };
        let sz = if t.mirror[2] { -t.scale[2] } else { t.scale[2] };
        let scale_v = Vec3::new(sx, sy, sz);
        let trans_v = Vec3::from_array(t.translate);
        let flip_winding = (sx * sy * sz) < 0.0;

        let mut tris = Vec::with_capacity(src.indices.len());
        let xf = |p: [f32; 3]| -> [f32; 3] {
            let rel = (Vec3::from_array(p) - center) * scale_v;
            (rot * rel + center + trans_v).to_array()
        };
        for &[i0, i1, i2] in &src.indices {
            if let (Some(&v0), Some(&v1), Some(&v2)) = (
                src.vertices.get(i0 as usize),
                src.vertices.get(i1 as usize),
                src.vertices.get(i2 as usize),
            ) {
                let a = xf(v0);
                let b = xf(v1);
                let c = xf(v2);
                if flip_winding {
                    tris.push([a, c, b]);
                } else {
                    tris.push([a, b, c]);
                }
            }
        }
        Mesh::from_triangles(&src.name, &tris).unwrap_or_else(|_| src.clone())
    }
}

/// Single part / zone body inside `SceneTree`.
#[derive(Clone, Debug)]
pub struct SceneObject {
    pub id: u16,
    pub name: String,
    pub preset_code: Option<String>,
    pub visible: bool,
    pub role: BodyRole,
    pub transform: ObjectTransform,
    pub source_mesh: Mesh,
}

/// Lightweight extracted lattice-space zone bounds from `SceneAssemblyBuild`.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct SceneZoneBounds {
    pub inlet_patch_bounds_lb: Option<([f32; 3], [f32; 3])>,
    pub outlet_patch_bounds_lb: Option<([f32; 3], [f32; 3])>,
    pub porous_bounds_lb: Vec<(usize, [f32; 3], [f32; 3])>,
    pub fan_bounds_lb: Vec<(usize, [f32; 3], [f32; 3])>,
}

impl SceneZoneBounds {
    /// Applies patch, porous, and fan bounds onto simulation zone arrays while always
    /// resetting stale `center_lb_override` / `half_extents_lb_override` / `size_lb_override`
    /// fields when a role object is removed, hidden, or switched back to a single mesh.
    pub fn apply_to_zones(
        &self,
        nx: u32,
        ny: u32,
        nz: u32,
        duct_bc: &mut DuctBoundaryConfig,
        porous_zones: &mut [PorousZone],
        fan_ports: &mut [FanPort],
    ) {
        duct_bc.inlet_patch_bounds_lb = self.inlet_patch_bounds_lb;
        duct_bc.outlet_patch_bounds_lb = self.outlet_patch_bounds_lb;
        for pz in porous_zones.iter_mut() {
            pz.center_lb_override = None;
            pz.half_extents_lb_override = None;
        }
        for &(z_idx, bmin, bmax) in &self.porous_bounds_lb {
            if let Some(pz) = porous_zones.get_mut(z_idx) {
                pz.center_lb_override = Some([
                    0.5 * (bmin[0] + bmax[0]),
                    0.5 * (bmin[1] + bmax[1]),
                    0.5 * (bmin[2] + bmax[2]),
                ]);
                pz.half_extents_lb_override = Some([
                    (0.5 * (bmax[0] - bmin[0])).max(0.5),
                    (0.5 * (bmax[1] - bmin[1])).max(0.5),
                    (0.5 * (bmax[2] - bmin[2])).max(0.5),
                ]);
            }
        }
        self.apply_to_ports(nx, ny, nz, fan_ports);
    }

    /// Maps `BodyRole::FanZone(idx)` lattice AABBs onto `fan_ports`, clearing stale
    /// `size_lb_override` on any ports without a matching `FanZone` body.
    pub fn apply_to_ports(&self, nx: u32, ny: u32, nz: u32, fan_ports: &mut [FanPort]) {
        for fp in fan_ports.iter_mut() {
            fp.size_lb_override = None;
        }
        let fx = (nx.saturating_sub(1)).max(1) as f32;
        let fy = (ny.saturating_sub(1)).max(1) as f32;
        let fz = (nz.saturating_sub(1)).max(1) as f32;
        for &(f_idx, bmin, bmax) in &self.fan_bounds_lb {
            if let Some(fp) = fan_ports.get_mut(f_idx) {
                let cx = 0.5 * (bmin[0] + bmax[0]);
                let cy = 0.5 * (bmin[1] + bmax[1]);
                let cz = 0.5 * (bmin[2] + bmax[2]);
                fp.center_norm = [
                    (cx / fx).clamp(0.0, 1.0),
                    (cy / fy).clamp(0.0, 1.0),
                    (cz / fz).clamp(0.0, 1.0),
                ];
                let dx = (bmax[0] - bmin[0]).abs().max(2.0);
                let dy = (bmax[1] - bmin[1]).abs().max(2.0);
                let dz = (bmax[2] - bmin[2]).abs().max(2.0);
                let (span_a, span_b) = match fp.axis.pair_index() {
                    0 => (dy, dz),
                    1 => (dx, dz),
                    _ => (dx, dy),
                };
                fp.size_lb_override = match fp.fan.shape {
                    FanShape::AxialCircle { .. } => {
                        let d = 0.5 * (span_a + span_b);
                        Some([d, d])
                    }
                    FanShape::RadialBlower { .. } => Some([span_a, span_b]),
                };
            }
        }
    }
}

/// Output of assembling and voxelizing `SceneTree`.
#[derive(Clone, Debug)]
pub struct SceneAssemblyBuild {
    pub grid: VoxelGrid,
    pub inlet_patch_bounds_lb: Option<([f32; 3], [f32; 3])>,
    pub outlet_patch_bounds_lb: Option<([f32; 3], [f32; 3])>,
    pub porous_bounds_lb: Vec<(usize, [f32; 3], [f32; 3])>,
    pub fan_bounds_lb: Vec<(usize, [f32; 3], [f32; 3])>,
}

impl SceneAssemblyBuild {
    #[must_use]
    pub fn zone_bounds(&self) -> SceneZoneBounds {
        SceneZoneBounds {
            inlet_patch_bounds_lb: self.inlet_patch_bounds_lb,
            outlet_patch_bounds_lb: self.outlet_patch_bounds_lb,
            porous_bounds_lb: self.porous_bounds_lb.clone(),
            fan_bounds_lb: self.fan_bounds_lb.clone(),
        }
    }

    pub fn apply_to_zones(
        &self,
        nx: u32,
        ny: u32,
        nz: u32,
        duct_bc: &mut DuctBoundaryConfig,
        porous_zones: &mut [PorousZone],
        fan_ports: &mut [FanPort],
    ) {
        self.zone_bounds()
            .apply_to_zones(nx, ny, nz, duct_bc, porous_zones, fan_ports);
    }
}

/// Hierarchical/flat multi-body scene graph managing CAD parts and physical zone bodies.
#[derive(Clone, Debug)]
pub struct SceneTree {
    pub objects: Vec<SceneObject>,
    next_id: u16,
}

impl Default for SceneTree {
    fn default() -> Self {
        Self {
            objects: Vec::new(),
            next_id: 1,
        }
    }
}

impl SceneTree {
    #[must_use]
    pub fn from_single_mesh(
        name: impl Into<String>,
        preset_code: Option<String>,
        mesh: Mesh,
    ) -> Self {
        let mut tree = Self::default();
        tree.add_object(
            name,
            preset_code,
            mesh,
            BodyRole::Solid,
            ObjectTransform::default(),
        );
        tree
    }

    pub fn clear(&mut self) {
        self.objects.clear();
        self.next_id = 1;
    }

    /// Recomputes `next_id` after deserializing objects with explicit IDs so subsequent
    /// additions never collide with loaded `body_id` values.
    pub fn sync_next_id(&mut self) {
        let max_id = self.objects.iter().map(|o| o.id).max().unwrap_or(0);
        self.next_id = max_id.saturating_add(1).max(1);
    }

    pub fn add_object(
        &mut self,
        name: impl Into<String>,
        preset_code: Option<String>,
        mesh: Mesh,
        role: BodyRole,
        transform: ObjectTransform,
    ) -> u16 {
        let id = self.next_id.max(1);
        self.next_id = self.next_id.saturating_add(1).max(1);
        self.objects.push(SceneObject {
            id,
            name: name.into(),
            preset_code,
            visible: true,
            role,
            transform,
            source_mesh: mesh,
        });
        id
    }

    pub fn add_3mf_parts(&mut self, parts: Vec<ThreeMfPart>) -> Vec<u16> {
        parts
            .into_iter()
            .map(|p| {
                self.add_object(
                    p.name,
                    None,
                    p.mesh,
                    BodyRole::Solid,
                    ObjectTransform::default(),
                )
            })
            .collect()
    }

    pub fn remove(&mut self, id: u16) -> bool {
        let before = self.objects.len();
        self.objects.retain(|o| o.id != id);
        self.objects.len() != before
    }

    /// Transforms all visible parts rigidly together into `(0..nx, 0..ny, 0..nz)` and builds
    /// a composite multi-body `VoxelGrid` with `body_ids` + extracted non-solid zone boxes.
    #[must_use]
    pub fn build_voxel_grid(
        &self,
        nx: u32,
        ny: u32,
        nz: u32,
        cfg: Option<&TransformConfig>,
    ) -> SceneAssemblyBuild {
        let default_cfg = TransformConfig::default();
        let tcfg = cfg.unwrap_or(&default_cfg);

        let visible: Vec<&SceneObject> = self.objects.iter().filter(|o| o.visible).collect();
        if visible.is_empty() {
            let fallback = galecfd_geo::generate_cube(1.0);
            let grid = galecfd_geo::voxelize_mesh(&fallback, nx, ny, nz, tcfg);
            return SceneAssemblyBuild {
                grid,
                inlet_patch_bounds_lb: None,
                outlet_patch_bounds_lb: None,
                porous_bounds_lb: Vec::new(),
                fan_bounds_lb: Vec::new(),
            };
        }

        // Single solid body without extra local transform reuses fast exact single-mesh pipeline
        if visible.len() == 1
            && visible[0].role.is_solid()
            && visible[0].transform == ObjectTransform::default()
        {
            let mut grid = galecfd_geo::voxelize_mesh(&visible[0].source_mesh, nx, ny, nz, tcfg);
            let bid = visible[0].id.max(1);
            for slot in &mut grid.body_ids {
                if *slot != 0 {
                    *slot = bid;
                }
            }
            return SceneAssemblyBuild {
                grid,
                inlet_patch_bounds_lb: None,
                outlet_patch_bounds_lb: None,
                porous_bounds_lb: Vec::new(),
                fan_bounds_lb: Vec::new(),
            };
        }

        // Apply per-object transforms first, then map entire assembly rigidly into tunnel domain
        let mut world_meshes: Vec<(u16, BodyRole, Mesh)> = Vec::with_capacity(visible.len());
        let mut bmin = Vec3::splat(f32::INFINITY);
        let mut bmax = Vec3::splat(f32::NEG_INFINITY);
        for obj in &visible {
            let xm = obj.transform.apply_to_mesh(&obj.source_mesh);
            bmin = bmin.min(Vec3::from_array(xm.bounds_min));
            bmax = bmax.max(Vec3::from_array(xm.bounds_max));
            world_meshes.push((obj.id, obj.role, xm));
        }

        let center_raw = if bmin.is_finite() && bmax.is_finite() {
            0.5 * (bmin + bmax)
        } else {
            Vec3::ZERO
        };
        let extent_raw = if bmin.is_finite() && bmax.is_finite() {
            (bmax - bmin).max(Vec3::splat(1.0e-6))
        } else {
            Vec3::ONE
        };

        let pitch = clamp_deg(tcfg.pitch_aoa_deg).to_radians();
        let yaw = clamp_deg(tcfg.yaw_deg).to_radians();
        let roll = clamp_deg(tcfg.roll_deg).to_radians();
        let rot = Mat3::from_rotation_y(yaw)
            * Mat3::from_rotation_z(-pitch)
            * Mat3::from_rotation_x(roll);

        let max_xy = extent_raw.x.max(extent_raw.y).max(1.0e-6);
        let scale = match tcfg.target_length_lb {
            Some(tl) if tl.is_finite() && tl > 0.0 => tl / extent_raw.x.max(1.0e-6),
            _ => {
                let s_xy = (0.38 * ny as f32) / max_xy;
                let s_z = if extent_raw.z > 1.0e-6 && !tcfg.full_span_z {
                    (0.72 * nz as f32) / extent_raw.z
                } else {
                    f32::INFINITY
                };
                s_xy.min(s_z)
            }
        };
        let target_center = match tcfg.center_lb {
            Some(c) if c.iter().all(|v| v.is_finite()) => Vec3::from_array(c),
            _ => Vec3::new(
                nx as f32 * 0.28,
                (ny as f32 - 1.0) * 0.5,
                (nz as f32 - 1.0) * 0.5,
            ),
        };
        let z_span_scale = if tcfg.full_span_z && extent_raw.z > 1.0e-6 {
            let denom = extent_raw.z * scale;
            if denom > 1.0e-9 {
                (nz as f32 + 16.0) / denom
            } else {
                1.0
            }
        } else {
            1.0
        };

        let map_pt = |v: [f32; 3]| -> [f32; 3] {
            let p_in = Vec3::from_array(v);
            let safe = if p_in.is_finite() { p_in } else { center_raw };
            let mut p = rot * ((safe - center_raw) * scale);
            p.z *= z_span_scale;
            (p + target_center).to_array()
        };

        let mut mapped_meshes: Vec<(u16, BodyRole, Mesh)> = Vec::with_capacity(world_meshes.len());
        let mut inlet_patch_bounds_lb = None;
        let mut outlet_patch_bounds_lb = None;
        let mut porous_bounds_lb = Vec::new();
        let mut fan_bounds_lb = Vec::new();

        for (id, role, xm) in world_meshes {
            let mut tris = Vec::with_capacity(xm.indices.len());
            for &[i0, i1, i2] in &xm.indices {
                if let (Some(&v0), Some(&v1), Some(&v2)) = (
                    xm.vertices.get(i0 as usize),
                    xm.vertices.get(i1 as usize),
                    xm.vertices.get(i2 as usize),
                ) {
                    tris.push([map_pt(v0), map_pt(v1), map_pt(v2)]);
                }
            }
            let lat_mesh = Mesh::from_triangles(&xm.name, &tris).unwrap_or(xm);
            match role {
                BodyRole::InletPatch => {
                    inlet_patch_bounds_lb = Some((lat_mesh.bounds_min, lat_mesh.bounds_max));
                }
                BodyRole::OutletPatch => {
                    outlet_patch_bounds_lb = Some((lat_mesh.bounds_min, lat_mesh.bounds_max));
                }
                BodyRole::PorousZone(idx) => {
                    porous_bounds_lb.push((idx, lat_mesh.bounds_min, lat_mesh.bounds_max));
                }
                BodyRole::FanZone(idx) => {
                    fan_bounds_lb.push((idx, lat_mesh.bounds_min, lat_mesh.bounds_max));
                }
                BodyRole::Solid => {}
            }
            mapped_meshes.push((id, role, lat_mesh));
        }

        let inputs: Vec<CompositeBodyInput<'_>> = mapped_meshes
            .iter()
            .map(|(id, role, m)| CompositeBodyInput {
                body_id: *id,
                mesh: m,
                is_solid: role.is_solid(),
            })
            .collect();
        let grid = voxelize_composite_meshes(&inputs, nx, ny, nz);

        SceneAssemblyBuild {
            grid,
            inlet_patch_bounds_lb,
            outlet_patch_bounds_lb,
            porous_bounds_lb,
            fan_bounds_lb,
        }
    }
}

fn clamp_deg(deg: f32) -> f32 {
    if deg.is_finite() {
        deg.clamp(-360.0, 360.0)
    } else {
        0.0
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use galecfd_geo::{generate_cube, generate_sphere};

    #[test]
    fn composite_scene_tree_tracks_body_ids_and_zone_bounds() {
        let mut tree = SceneTree::default();
        let id1 = tree.add_object(
            "WingBlock",
            None,
            generate_cube(1.0),
            BodyRole::Solid,
            ObjectTransform {
                translate: [-1.0, 0.0, 0.0],
                ..Default::default()
            },
        );
        let id2 = tree.add_object(
            "PayloadPod",
            None,
            generate_sphere(0.6, 12, 16),
            BodyRole::Solid,
            ObjectTransform {
                translate: [1.5, 0.0, 0.0],
                ..Default::default()
            },
        );
        let _id3 = tree.add_object(
            "FilterBlock",
            None,
            generate_cube(0.8),
            BodyRole::PorousZone(0),
            ObjectTransform::default(),
        );

        let build = tree.build_voxel_grid(48, 24, 24, None);
        assert!(build.grid.solid_count > 10);
        assert!(build.grid.body_ids.contains(&id1));
        assert!(build.grid.body_ids.contains(&id2));
        assert_eq!(build.porous_bounds_lb.len(), 1);
    }

    #[test]
    fn fan_zone_and_stale_override_clearing() {
        use crate::spec::{DuctBoundaryConfig, PorousPreset, PorousZone};
        use galecfd_fans::{find_fan_preset, FlowAxis};

        let mut tree = SceneTree::default();
        tree.add_object(
            "DuctShell",
            None,
            generate_cube(2.0),
            BodyRole::Solid,
            ObjectTransform::default(),
        );
        let fan_id = tree.add_object(
            "FanAperture",
            None,
            generate_cube(0.6),
            BodyRole::FanZone(0),
            ObjectTransform {
                translate: [0.8, 0.2, 0.0],
                ..Default::default()
            },
        );
        tree.add_object(
            "Inlet",
            None,
            generate_cube(0.4),
            BodyRole::InletPatch,
            ObjectTransform {
                translate: [-0.9, 0.0, 0.0],
                ..Default::default()
            },
        );
        let porous_id = tree.add_object(
            "Filter",
            None,
            generate_cube(0.5),
            BodyRole::PorousZone(0),
            ObjectTransform::default(),
        );

        let build = tree.build_voxel_grid(48, 24, 24, None);
        assert_eq!(build.fan_bounds_lb.len(), 1);
        assert!(build.inlet_patch_bounds_lb.is_some());

        let fan_spec = find_fan_preset("4028").expect("4028");
        let mut ports = vec![FanPort::new(
            fan_spec,
            [0.1, 0.5, 0.5],
            FlowAxis::PosX,
            100.0,
        )];
        let mut duct_bc = DuctBoundaryConfig::default();
        let mut porous = vec![PorousZone::from_preset(PorousPreset::DustFilter)];

        build.apply_to_zones(48, 24, 24, &mut duct_bc, &mut porous, &mut ports);
        assert!(ports[0].size_lb_override.is_some());
        assert!(ports[0].center_norm[0] > 0.25);
        assert!(duct_bc.inlet_patch_bounds_lb.is_some());
        assert!(porous[0].center_lb_override.is_some());

        // Hide/remove FanZone, InletPatch, and PorousZone and rebuild -> stale overrides cleared
        tree.remove(fan_id);
        tree.remove(porous_id);
        tree.objects
            .iter_mut()
            .filter(|o| o.role == BodyRole::InletPatch)
            .for_each(|o| o.visible = false);
        let cleared_build = tree.build_voxel_grid(48, 24, 24, None);
        cleared_build.apply_to_zones(48, 24, 24, &mut duct_bc, &mut porous, &mut ports);
        assert!(ports[0].size_lb_override.is_none());
        assert!(duct_bc.inlet_patch_bounds_lb.is_none());
        assert!(porous[0].center_lb_override.is_none());
        assert!(porous[0].half_extents_lb_override.is_none());
    }
}
