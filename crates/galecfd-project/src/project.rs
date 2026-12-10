//! Pure-Rust zero-panic JSON `.galecfd` project serialization & parser (`format_version = 1`).

use crate::scene_tree::{BodyRole, ObjectTransform, SceneObject, SceneTree};
use crate::spec::{
    ClipBox, DuctBoundaryConfig, DuctInletMode, DuctOutletMode, FluxPlaneSpec, GridPreset,
    GroundMode, LineRakeSpec, OrbitCamera, PassiveScalarConfig, PointProbeSpec, PorousPreset,
    PorousShape, PorousZone, ScalarSourceMode, SimulationMode, StoragePrecision, TurbulenceModel,
    MAX_POROUS_ZONES,
};
use galecfd_atmosphere::SolarActivity;
use galecfd_fans::{FanPort, FanPortRole, FanShape, FanSpec, FlowAxis, MAX_FAN_PORTS};
use galecfd_fluids::{FluidPreset, FluidSpec};
use galecfd_geo::{GeometryPreset, Mesh};
use glam::Vec3;
use std::collections::{BTreeMap, HashMap};
use std::fmt::Write as _;

pub const PROJECT_FORMAT_VERSION: u32 = 1;
const MAX_JSON_DEPTH: usize = 64;
const MAX_MESH_TRIS: usize = 2_000_000;

/// Serialized representation of one scene object (either lightweight preset reference or embedded triangles).
#[derive(Clone, Debug)]
pub struct ProjectObject {
    pub id: u16,
    pub name: String,
    pub visible: bool,
    pub role: BodyRole,
    pub transform: ObjectTransform,
    pub preset_code: Option<String>,
    pub vertices: Vec<[f32; 3]>,
    pub indices: Vec<[u32; 3]>,
}

/// Complete `.galecfd` engineering project manifest.
#[derive(Clone, Debug)]
pub struct ProjectFile {
    pub format_version: u32,
    pub sim_mode: SimulationMode,
    pub grid_preset: GridPreset,
    pub nx: u32,
    pub ny: u32,
    pub nz: u32,
    pub u_phys: f32,
    pub u_lb: f32,
    pub l_phys: f32,
    pub aoa_deg: f32,
    pub re_override: Option<f32>,
    pub turbulence: TurbulenceModel,
    pub ground_mode: GroundMode,
    pub precision: StoragePrecision,
    pub fluid: FluidSpec,
    pub objects: Vec<ProjectObject>,
    pub ports: Vec<FanPort>,
    pub duct_bc: DuctBoundaryConfig,
    pub porous_zones: Vec<PorousZone>,
    pub passive_scalar: PassiveScalarConfig,
    pub point_probe: Option<PointProbeSpec>,
    pub line_rake: Option<LineRakeSpec>,
    pub flux_planes: Vec<FluxPlaneSpec>,
    pub clip_box: ClipBox,
    pub camera: OrbitCamera,
    /// Preserved raw JSON module configurations for disabled/unloaded or future physics modules
    /// under `"modules": { "<name>": ... }`. Round-tripped losslessly even in `Lite` builds.
    pub unknown_modules: BTreeMap<String, JsonVal>,
}

/// Pure-CPU snapshot of runtime solver parameters for building a [`ProjectFile`] without GPU types.
#[derive(Clone, Debug)]
pub struct ProjectRuntimeSnapshot<'a> {
    pub simulation_mode: SimulationMode,
    pub nx: u32,
    pub ny: u32,
    pub nz: u32,
    pub u_phys: f32,
    pub u_lb: f32,
    pub l_phys: f32,
    pub re_override: Option<f32>,
    pub turbulence: TurbulenceModel,
    pub ground_mode: GroundMode,
    pub precision: StoragePrecision,
    pub fluid: &'a FluidSpec,
    pub ports: &'a [FanPort],
    pub duct_bc: &'a DuctBoundaryConfig,
    pub porous_zones: &'a [PorousZone],
    pub passive_scalar: PassiveScalarConfig,
}

impl Default for ProjectFile {
    fn default() -> Self {
        Self {
            format_version: PROJECT_FORMAT_VERSION,
            sim_mode: SimulationMode::ExternalTunnel,
            grid_preset: GridPreset::Default,
            nx: 256,
            ny: 128,
            nz: 128,
            u_phys: 15.0,
            u_lb: 0.06,
            l_phys: 0.25,
            aoa_deg: 0.0,
            re_override: None,
            turbulence: TurbulenceModel::Auto,
            ground_mode: GroundMode::FreeSlip,
            precision: StoragePrecision::F32,
            fluid: FluidSpec::default(),
            objects: Vec::new(),
            ports: Vec::new(),
            duct_bc: DuctBoundaryConfig::default(),
            porous_zones: Vec::new(),
            passive_scalar: PassiveScalarConfig::default(),
            point_probe: Some(PointProbeSpec::default()),
            line_rake: Some(LineRakeSpec::default()),
            flux_planes: vec![FluxPlaneSpec::default()],
            clip_box: ClipBox::default(),
            camera: OrbitCamera::default(),
            unknown_modules: BTreeMap::new(),
        }
    }
}

impl ProjectFile {
    /// Extracts serializable [`ProjectObject`] descriptors from a [`SceneTree`].
    #[must_use]
    pub fn objects_from_scene_tree(tree: &SceneTree) -> Vec<ProjectObject> {
        tree.objects
            .iter()
            .map(|o| {
                let (vertices, indices) = if o.preset_code.is_some() {
                    (Vec::new(), Vec::new())
                } else {
                    (
                        o.source_mesh.vertices.clone(),
                        o.source_mesh.indices.clone(),
                    )
                };
                ProjectObject {
                    id: o.id,
                    name: o.name.clone(),
                    visible: o.visible,
                    role: o.role,
                    transform: o.transform,
                    preset_code: o.preset_code.clone(),
                    vertices,
                    indices,
                }
            })
            .collect()
    }

    #[must_use]
    #[allow(clippy::too_many_arguments)]
    pub fn from_snapshot(
        cfg: &ProjectRuntimeSnapshot<'_>,
        grid_preset: GridPreset,
        aoa_deg: f32,
        tree: &SceneTree,
        point_probe: Option<PointProbeSpec>,
        line_rake: Option<LineRakeSpec>,
        flux_planes: Vec<FluxPlaneSpec>,
        clip_box: ClipBox,
        camera: &OrbitCamera,
        unknown_modules: BTreeMap<String, JsonVal>,
    ) -> Self {
        Self {
            format_version: PROJECT_FORMAT_VERSION,
            sim_mode: cfg.simulation_mode,
            grid_preset,
            nx: cfg.nx,
            ny: cfg.ny,
            nz: cfg.nz,
            u_phys: cfg.u_phys,
            u_lb: cfg.u_lb,
            l_phys: cfg.l_phys,
            aoa_deg,
            re_override: cfg.re_override,
            turbulence: cfg.turbulence,
            ground_mode: cfg.ground_mode,
            precision: cfg.precision,
            fluid: cfg.fluid.clone(),
            objects: Self::objects_from_scene_tree(tree),
            ports: cfg.ports.to_vec(),
            duct_bc: cfg.duct_bc.clone(),
            porous_zones: cfg.porous_zones.to_vec(),
            passive_scalar: cfg.passive_scalar,
            point_probe,
            line_rake,
            flux_planes,
            clip_box,
            camera: camera.clone(),
            unknown_modules,
        }
    }

    /// Lists physics module names required to execute this project faithfully.
    #[must_use]
    pub fn required_modules(&self) -> Vec<String> {
        let mut req = Vec::new();
        let needs_internal = self.sim_mode == SimulationMode::InternalFlow
            || !self.ports.is_empty()
            || !self.porous_zones.is_empty()
            || self.duct_bc.inlet != DuctInletMode::DefaultVelocity
            || self.duct_bc.outlet != DuctOutletMode::DefaultAmbient;
        if needs_internal {
            req.push("internal".to_string());
        }
        let needs_transport = self.passive_scalar.enabled
            || self.point_probe.is_some()
            || self.line_rake.is_some()
            || !self.flux_planes.is_empty();
        if needs_transport {
            req.push("transport".to_string());
        }
        for key in self.unknown_modules.keys() {
            if !req.iter().any(|k| k == key) {
                req.push(key.clone());
            }
        }
        req
    }

    /// Validates that every required module is present in `available_modules` (for `--strict-modules`).
    pub fn check_strict_modules(&self, available_modules: &[&str]) -> Result<(), Vec<String>> {
        let missing: Vec<String> = self
            .required_modules()
            .into_iter()
            .filter(|m| !available_modules.iter().any(|a| a.eq_ignore_ascii_case(m)))
            .collect();
        if missing.is_empty() {
            Ok(())
        } else {
            Err(missing)
        }
    }

    #[must_use]
    pub fn into_scene_tree(&self) -> SceneTree {
        let mut tree = SceneTree::default();
        for o in &self.objects {
            let mesh_opt = if let Some(code) = &o.preset_code {
                preset_from_code(code).map(|gp| gp.build_mesh())
            } else {
                None
            }
            .or_else(|| {
                let tris: Vec<[[f32; 3]; 3]> = o
                    .indices
                    .iter()
                    .filter_map(|&[i0, i1, i2]| {
                        Some([
                            *o.vertices.get(i0 as usize)?,
                            *o.vertices.get(i1 as usize)?,
                            *o.vertices.get(i2 as usize)?,
                        ])
                    })
                    .collect();
                Mesh::from_triangles(&o.name, &tris).ok()
            });
            if let Some(mesh) = mesh_opt {
                let obj = SceneObject {
                    id: o.id.max(1),
                    name: o.name.clone(),
                    preset_code: o.preset_code.clone(),
                    visible: o.visible,
                    role: o.role,
                    transform: o.transform,
                    source_mesh: mesh,
                };
                tree.objects.push(obj);
            }
        }
        tree.sync_next_id();
        tree
    }

    #[must_use]
    pub fn to_json(&self) -> String {
        let mut s = String::with_capacity(4096);
        s.push_str("{\n");
        let _ = writeln!(s, "  \"format_version\": {},", self.format_version);
        let sim_s = match self.sim_mode {
            SimulationMode::ExternalTunnel => "external",
            SimulationMode::InternalFlow => "internal",
        };
        let _ = writeln!(s, "  \"sim_mode\": \"{sim_s}\",");
        let _ = writeln!(
            s,
            "  \"grid\": {{\"nx\": {}, \"ny\": {}, \"nz\": {}, \"preset\": \"{}\"}},",
            self.nx,
            self.ny,
            self.nz,
            grid_code(self.grid_preset)
        );
        let _ = writeln!(
            s,
            "  \"flow\": {{\"u_phys\": {}, \"u_lb\": {}, \"l_phys\": {}, \"aoa_deg\": {}, \"re_override\": {}, \"turbulence\": \"{}\", \"ground_mode\": \"{}\", \"precision\": \"{}\"}},",
            self.u_phys,
            self.u_lb,
            self.l_phys,
            self.aoa_deg,
            self.re_override
                .map_or_else(|| "null".to_string(), |v| format!("{v}")),
            turb_code(self.turbulence),
            ground_code(self.ground_mode),
            prec_code(self.precision),
        );

        let _ = writeln!(
            s,
            "  \"fluid\": {{\"preset\": \"{}\", \"name\": \"{}\", \"density_kg_m3\": {}, \"dynamic_viscosity_pa_s\": {}, \"temperature_k\": {}, \"pressure_pa\": {}, \"gamma\": {}, \"speed_of_sound_ms\": {}, \"molar_mass_kg_kmol\": {}, \"mean_free_path_m\": {}, \"altitude_km\": {}, \"solar_activity\": \"{}\", \"relative_humidity_pct\": {}, \"is_liquid\": {}}},",
            self.fluid.preset.code(),
            esc(&self.fluid.name),
            self.fluid.density_kg_m3,
            self.fluid.dynamic_viscosity_pa_s,
            self.fluid.temperature_k,
            self.fluid.pressure_pa,
            self.fluid.gamma,
            self.fluid.speed_of_sound_ms,
            self.fluid.molar_mass_kg_kmol,
            self.fluid.mean_free_path_m,
            self.fluid.altitude_km,
            self.fluid.solar_activity.code(),
            self.fluid.relative_humidity_pct,
            self.fluid.is_liquid,
        );

        // Objects
        s.push_str("  \"objects\": [");
        for (i, o) in self.objects.iter().enumerate() {
            if i > 0 {
                s.push(',');
            }
            let _ = write!(
                s,
                "\n    {{\"id\": {}, \"name\": \"{}\", \"visible\": {}, \"role\": \"{}\", \"translate\": [{},{},{}], \"rotate_deg\": [{},{},{}], \"scale\": [{},{},{}], \"mirror\": [{},{},{}], \"preset_code\": {}, \"vertices\": [",
                o.id,
                esc(&o.name),
                o.visible,
                o.role.code(),
                o.transform.translate[0],
                o.transform.translate[1],
                o.transform.translate[2],
                o.transform.rotate_deg[0],
                o.transform.rotate_deg[1],
                o.transform.rotate_deg[2],
                o.transform.scale[0],
                o.transform.scale[1],
                o.transform.scale[2],
                o.transform.mirror[0],
                o.transform.mirror[1],
                o.transform.mirror[2],
                o.preset_code
                    .as_ref()
                    .map_or_else(|| "null".to_string(), |c| format!("\"{}\"", esc(c))),
            );
            for (vi, v) in o.vertices.iter().enumerate() {
                if vi > 0 {
                    s.push(',');
                }
                let _ = write!(s, "[{},{},{}]", v[0], v[1], v[2]);
            }
            s.push_str("], \"indices\": [");
            for (ti, tri) in o.indices.iter().enumerate() {
                if ti > 0 {
                    s.push(',');
                }
                let _ = write!(s, "[{},{},{}]", tri[0], tri[1], tri[2]);
            }
            s.push_str("]}");
        }
        s.push_str("\n  ],\n");

        // Modular namespace: `"modules": { "internal": {...}, "transport": {...}, ...unknown }`
        s.push_str("  \"modules\": {\n");
        s.push_str("    \"internal\": {\n");
        // Fans
        s.push_str("      \"ports\": [");
        for (i, p) in self.ports.iter().enumerate() {
            if i > 0 {
                s.push(',');
            }
            let (sk, d1, d2) = match p.fan.shape {
                FanShape::AxialCircle {
                    diameter_mm,
                    hub_ratio,
                } => ("axial", diameter_mm, hub_ratio),
                FanShape::RadialBlower {
                    width_mm,
                    height_mm,
                } => ("blower", width_mm, height_mm),
            };
            let role_s = match p.role {
                FanPortRole::Intake => "intake",
                FanPortRole::Exhaust => "exhaust",
            };
            let _ = write!(
                s,
                "\n        {{\"name\": \"{}\", \"enabled\": {}, \"role\": \"{role_s}\", \"fan_name\": \"{}\", \"shape\": \"{sk}\", \"dim_a\": {d1}, \"dim_b\": {d2}, \"q_max_cfm\": {}, \"p_max_pa\": {}, \"swirl\": {}, \"center_norm\": [{},{},{}], \"axis\": {}, \"pwm_pct\": {}, \"has_suction\": {}, \"custom_pq\": [",
                esc(&p.name),
                p.enabled,
                esc(&p.fan.name),
                p.fan.q_max_cfm,
                p.fan.p_max_pa,
                p.fan.swirl_ratio,
                p.center_norm[0],
                p.center_norm[1],
                p.center_norm[2],
                p.axis.index(),
                p.pwm_pct,
                p.has_suction,
            );
            for (qi, &[q, dp]) in p.fan.custom_pq_points.iter().enumerate() {
                if qi > 0 {
                    s.push(',');
                }
                let _ = write!(s, "[{q},{dp}]");
            }
            s.push_str("]}");
        }
        s.push_str("\n      ],\n");

        // Duct BC
        let (in_m, in_v) = match self.duct_bc.inlet {
            DuctInletMode::DefaultVelocity => ("velocity", 0.0),
            DuctInletMode::MassFlow { mass_flow_kg_s } => ("mass_flow", mass_flow_kg_s),
            DuctInletMode::Pressure { gauge_pressure_pa } => ("pressure", gauge_pressure_pa),
        };
        let (out_m, out_v) = match self.duct_bc.outlet {
            DuctOutletMode::DefaultAmbient => ("ambient", 0.0),
            DuctOutletMode::Pressure { gauge_pressure_pa } => ("pressure", gauge_pressure_pa),
        };
        let _ = writeln!(
            s,
            "      \"duct_bc\": {{\"inlet_mode\": \"{in_m}\", \"inlet_val\": {in_v}, \"outlet_mode\": \"{out_m}\", \"outlet_val\": {out_v}}},",
        );

        // Porous zones
        s.push_str("      \"porous_zones\": [");
        for (i, pz) in self.porous_zones.iter().enumerate() {
            if i > 0 {
                s.push(',');
            }
            let sh = match pz.shape {
                PorousShape::Box => "box",
                PorousShape::Cylinder => "cylinder",
            };
            let _ = write!(
                s,
                "\n        {{\"name\": \"{}\", \"preset\": \"{}\", \"shape\": \"{sh}\", \"enabled\": {}, \"center_norm\": [{},{},{}], \"half_extents_norm\": [{},{},{}], \"rotation_deg\": [{},{},{}], \"viscous_d\": [{},{},{}], \"inertial_f\": [{},{},{}]}}",
                esc(&pz.name),
                pz.preset.code(),
                pz.enabled,
                pz.center_norm[0],
                pz.center_norm[1],
                pz.center_norm[2],
                pz.half_extents_norm[0],
                pz.half_extents_norm[1],
                pz.half_extents_norm[2],
                pz.rotation_deg[0],
                pz.rotation_deg[1],
                pz.rotation_deg[2],
                pz.viscous_d[0],
                pz.viscous_d[1],
                pz.viscous_d[2],
                pz.inertial_f[0],
                pz.inertial_f[1],
                pz.inertial_f[2],
            );
        }
        s.push_str("\n      ]\n    },\n");

        // Transport module (passive scalar + probes)
        s.push_str("    \"transport\": {\n");
        let (sc_mode, sc_bmin, sc_bmax) = match self.passive_scalar.source_mode {
            ScalarSourceMode::InletFace => ("inlet_face", [0.0; 3], [1.0; 3]),
            ScalarSourceMode::InletTopHalf => ("inlet_top_half", [0.0; 3], [1.0; 3]),
            ScalarSourceMode::FanPorts => ("fan_ports", [0.0; 3], [1.0; 3]),
            ScalarSourceMode::BoxRegion { min_norm, max_norm } => ("box", min_norm, max_norm),
        };
        let _ = writeln!(
            s,
            "      \"passive_scalar\": {{\"enabled\": {}, \"schmidt\": {}, \"source_mode\": \"{sc_mode}\", \"box_min\": [{},{},{}], \"box_max\": [{},{},{}], \"ambient_rh\": {}, \"source_rh\": {}}},",
            self.passive_scalar.enabled,
            self.passive_scalar.schmidt_number,
            sc_bmin[0],
            sc_bmin[1],
            sc_bmin[2],
            sc_bmax[0],
            sc_bmax[1],
            sc_bmax[2],
            self.passive_scalar.ambient_rh_pct,
            self.passive_scalar.source_rh_pct,
        );

        if let Some(pt) = &self.point_probe {
            let _ = writeln!(
                s,
                "      \"point_probe\": {{\"name\": \"{}\", \"pos_norm\": [{},{},{}]}},",
                esc(&pt.name),
                pt.pos_norm[0],
                pt.pos_norm[1],
                pt.pos_norm[2]
            );
        } else {
            s.push_str("      \"point_probe\": null,\n");
        }
        if let Some(rk) = &self.line_rake {
            let _ = writeln!(
                s,
                "      \"line_rake\": {{\"name\": \"{}\", \"start\": [{},{},{}], \"end\": [{},{},{}], \"samples\": {}}},",
                esc(&rk.name),
                rk.start_norm[0],
                rk.start_norm[1],
                rk.start_norm[2],
                rk.end_norm[0],
                rk.end_norm[1],
                rk.end_norm[2],
                rk.num_samples,
            );
        } else {
            s.push_str("      \"line_rake\": null,\n");
        }
        s.push_str("      \"flux_planes\": [");
        for (i, fp) in self.flux_planes.iter().enumerate() {
            if i > 0 {
                s.push(',');
            }
            let _ = write!(
                s,
                "{{\"name\": \"{}\", \"center\": [{},{},{}], \"normal\": [{},{},{}], \"span_u\": {}, \"span_v\": {}}}",
                esc(&fp.name),
                fp.center_norm[0],
                fp.center_norm[1],
                fp.center_norm[2],
                fp.normal[0],
                fp.normal[1],
                fp.normal[2],
                fp.span_u,
                fp.span_v,
            );
        }
        s.push_str("]\n    }");

        // Preserve any unknown / future / Lite-disabled module JSON blocks losslessly
        for (mod_key, mod_val) in &self.unknown_modules {
            let _ = write!(
                s,
                ",\n    \"{}\": {}",
                esc(mod_key),
                mod_val.to_json_string()
            );
        }
        s.push_str("\n  },\n");

        // Clip box & Camera
        let _ = writeln!(
            s,
            "  \"clip_box\": {{\"enabled\": {}, \"min_frac\": [{},{},{}], \"max_frac\": [{},{},{}]}},",
            self.clip_box.enabled,
            self.clip_box.min_frac[0],
            self.clip_box.min_frac[1],
            self.clip_box.min_frac[2],
            self.clip_box.max_frac[0],
            self.clip_box.max_frac[1],
            self.clip_box.max_frac[2],
        );
        let _ = writeln!(
            s,
            "  \"camera\": {{\"target\": [{},{},{}], \"yaw\": {}, \"pitch\": {}, \"distance\": {}, \"fov_y_rad\": {}}}",
            self.camera.target.x,
            self.camera.target.y,
            self.camera.target.z,
            self.camera.yaw,
            self.camera.pitch,
            self.camera.distance,
            self.camera.fov_y_rad,
        );
        s.push_str("}\n");
        s
    }

    pub fn from_json(raw: &str) -> Result<Self, String> {
        let root = parse_json(raw)?;
        let obj = root
            .as_obj()
            .ok_or_else(|| "Project root must be a JSON object".to_string())?;
        let ver = obj
            .get("format_version")
            .and_then(JsonVal::as_u64)
            .unwrap_or(1) as u32;
        if ver == 0 || ver > PROJECT_FORMAT_VERSION {
            return Err(format!("Unsupported .galecfd format_version: {ver}"));
        }

        let mut out = Self {
            format_version: ver,
            ..Self::default()
        };
        if let Some(sm) = obj.get("sim_mode").and_then(JsonVal::as_str) {
            out.sim_mode = if sm == "internal" {
                SimulationMode::InternalFlow
            } else {
                SimulationMode::ExternalTunnel
            };
        }
        if let Some(g) = obj.get("grid").and_then(JsonVal::as_obj) {
            out.nx = g
                .get("nx")
                .and_then(JsonVal::as_u64)
                .unwrap_or(256)
                .clamp(16, 2048) as u32;
            out.ny = g
                .get("ny")
                .and_then(JsonVal::as_u64)
                .unwrap_or(128)
                .clamp(8, 1024) as u32;
            out.nz = g
                .get("nz")
                .and_then(JsonVal::as_u64)
                .unwrap_or(128)
                .clamp(4, 1024) as u32;
            out.grid_preset = g
                .get("preset")
                .and_then(JsonVal::as_str)
                .map_or(GridPreset::Default, |c| {
                    grid_from_code(c, out.nx, out.ny, out.nz)
                });
            if g.get("preset").and_then(JsonVal::as_str) == Some("ultra_plus") {
                let (ux, uy, uz) = GridPreset::Ultra.dims();
                out.nx = ux;
                out.ny = uy;
                out.nz = uz;
            }
        }
        if let Some(f) = obj.get("flow").and_then(JsonVal::as_obj) {
            out.u_phys = f
                .get("u_phys")
                .and_then(JsonVal::as_f64)
                .unwrap_or(15.0)
                .clamp(0.05, 300.0) as f32;
            out.u_lb = f
                .get("u_lb")
                .and_then(JsonVal::as_f64)
                .unwrap_or(0.06)
                .clamp(0.002, 0.12) as f32;
            out.l_phys = f
                .get("l_phys")
                .and_then(JsonVal::as_f64)
                .unwrap_or(0.25)
                .clamp(1e-4, 500.0) as f32;
            out.aoa_deg = f
                .get("aoa_deg")
                .and_then(JsonVal::as_f64)
                .unwrap_or(0.0)
                .clamp(-90.0, 90.0) as f32;
            out.re_override = f
                .get("re_override")
                .and_then(JsonVal::as_f64)
                .map(|r| r.clamp(1.0, 1e9) as f32);
            if let Some(tc) = f.get("turbulence").and_then(JsonVal::as_str) {
                out.turbulence = turb_from_code(tc);
            }
            if let Some(gc) = f.get("ground_mode").and_then(JsonVal::as_str) {
                out.ground_mode = ground_from_code(gc);
            }
            if let Some(pc) = f.get("precision").and_then(JsonVal::as_str) {
                out.precision = prec_from_code(pc);
            }
        }
        if let Some(fl) = obj.get("fluid").and_then(JsonVal::as_obj) {
            let preset = fl
                .get("preset")
                .and_then(JsonVal::as_str)
                .and_then(FluidPreset::from_code)
                .unwrap_or(FluidPreset::AirAtmosphere);
            let alt = fl
                .get("altitude_km")
                .and_then(JsonVal::as_f64)
                .unwrap_or(0.0);
            let solar = fl
                .get("solar_activity")
                .and_then(JsonVal::as_str)
                .and_then(SolarActivity::from_code)
                .unwrap_or(SolarActivity::Nominal);
            let is_liquid = fl
                .get("is_liquid")
                .and_then(JsonVal::as_bool)
                .unwrap_or(false);
            let mut fluid = if preset == FluidPreset::Custom {
                let rho = fl
                    .get("density_kg_m3")
                    .and_then(JsonVal::as_f64)
                    .unwrap_or(if is_liquid { 998.2 } else { 1.225 });
                let mu = fl
                    .get("dynamic_viscosity_pa_s")
                    .and_then(JsonVal::as_f64)
                    .unwrap_or(if is_liquid { 1.002e-3 } else { 1.789e-5 });
                let temp_k = fl
                    .get("temperature_k")
                    .and_then(JsonVal::as_f64)
                    .unwrap_or(if is_liquid { 293.15 } else { 288.15 });
                let mut custom = if is_liquid {
                    FluidSpec::custom_liquid(
                        rho,
                        mu,
                        temp_k,
                        fl.get("speed_of_sound_ms")
                            .and_then(JsonVal::as_f64)
                            .unwrap_or(1482.0),
                    )
                } else {
                    FluidSpec::custom(
                        rho,
                        mu,
                        temp_k,
                        fl.get("pressure_pa")
                            .and_then(JsonVal::as_f64)
                            .unwrap_or(101325.0),
                        fl.get("gamma").and_then(JsonVal::as_f64).unwrap_or(1.4),
                    )
                };
                if let Some(name) = fl.get("name").and_then(JsonVal::as_str) {
                    if !name.is_empty() {
                        custom.name = name.to_string();
                    }
                }
                custom
            } else {
                let tc = fl
                    .get("temperature_k")
                    .and_then(JsonVal::as_f64)
                    .map_or(20.0, |k| k - 273.15);
                FluidSpec::from_preset(preset, alt, solar, tc)
            };
            if let Some(rh) = fl.get("relative_humidity_pct").and_then(JsonVal::as_f64) {
                fluid.relative_humidity_pct = rh.clamp(0.0, 100.0);
            }
            out.fluid = fluid;
        }
        if let Some(arr) = obj.get("objects").and_then(JsonVal::as_arr) {
            for item in arr.iter().take(128) {
                if let Some(m) = item.as_obj() {
                    let id = m
                        .get("id")
                        .and_then(JsonVal::as_u64)
                        .unwrap_or(1)
                        .clamp(1, 65535) as u16;
                    let name = m
                        .get("name")
                        .and_then(JsonVal::as_str)
                        .unwrap_or("Body")
                        .to_string();
                    let visible = m.get("visible").and_then(JsonVal::as_bool).unwrap_or(true);
                    let role = m
                        .get("role")
                        .and_then(JsonVal::as_str)
                        .and_then(BodyRole::from_code)
                        .unwrap_or(BodyRole::Solid);
                    let transform = ObjectTransform {
                        translate: json_f3(m.get("translate"), [0.0; 3]),
                        rotate_deg: json_f3(m.get("rotate_deg"), [0.0; 3]),
                        scale: json_f3(m.get("scale"), [1.0; 3]),
                        mirror: json_b3(m.get("mirror"), [false; 3]),
                    };
                    let preset_code = m
                        .get("preset_code")
                        .and_then(JsonVal::as_str)
                        .map(ToString::to_string);
                    let vertices = json_vec_f3(m.get("vertices"), MAX_MESH_TRIS);
                    let indices = json_vec_u3(m.get("indices"), MAX_MESH_TRIS);
                    out.objects.push(ProjectObject {
                        id,
                        name,
                        visible,
                        role,
                        transform,
                        preset_code,
                        vertices,
                        indices,
                    });
                }
            }
        }
        let modules_obj = obj.get("modules").and_then(JsonVal::as_obj);
        let internal_obj = modules_obj
            .and_then(|m| m.get("internal"))
            .and_then(JsonVal::as_obj);
        let transport_obj = modules_obj
            .and_then(|m| m.get("transport"))
            .and_then(JsonVal::as_obj);
        if let Some(mods) = modules_obj {
            for (k, v) in mods {
                if k != "internal" && k != "transport" {
                    out.unknown_modules.insert(k.clone(), v.clone());
                }
            }
        }
        let ports_val = internal_obj
            .and_then(|m| m.get("ports"))
            .or_else(|| obj.get("ports"));
        if let Some(arr) = ports_val.and_then(JsonVal::as_arr) {
            for item in arr.iter().take(MAX_FAN_PORTS) {
                if let Some(m) = item.as_obj() {
                    let name = m
                        .get("name")
                        .and_then(JsonVal::as_str)
                        .unwrap_or("Fan")
                        .to_string();
                    let enabled = m.get("enabled").and_then(JsonVal::as_bool).unwrap_or(true);
                    let role = match m.get("role").and_then(JsonVal::as_str) {
                        Some("exhaust") => FanPortRole::Exhaust,
                        _ => FanPortRole::Intake,
                    };
                    let fan_name = m
                        .get("fan_name")
                        .and_then(JsonVal::as_str)
                        .unwrap_or("Custom")
                        .to_string();
                    let da = m.get("dim_a").and_then(JsonVal::as_f64).unwrap_or(120.0) as f32;
                    let db = m.get("dim_b").and_then(JsonVal::as_f64).unwrap_or(0.32) as f32;
                    let shape = match m.get("shape").and_then(JsonVal::as_str) {
                        Some("blower") => FanShape::RadialBlower {
                            width_mm: da,
                            height_mm: db,
                        },
                        _ => FanShape::AxialCircle {
                            diameter_mm: da,
                            hub_ratio: db,
                        },
                    };
                    let q_max = m
                        .get("q_max_cfm")
                        .and_then(JsonVal::as_f64)
                        .unwrap_or(20.0)
                        .max(0.1) as f32;
                    let p_max = m
                        .get("p_max_pa")
                        .and_then(JsonVal::as_f64)
                        .unwrap_or(100.0)
                        .max(0.1) as f32;
                    let swirl = m.get("swirl").and_then(JsonVal::as_f64).unwrap_or(0.0) as f32;
                    let mut fan = FanSpec::custom(&fan_name, shape, q_max, p_max, swirl);
                    if let Some(pq) = m.get("custom_pq").and_then(JsonVal::as_arr) {
                        let pts: Vec<[f64; 2]> = pq
                            .iter()
                            .take(32)
                            .filter_map(|v| {
                                let a = v.as_arr()?;
                                Some([a.first()?.as_f64()?, a.get(1)?.as_f64()?])
                            })
                            .collect();
                        fan.set_custom_pq_points(pts);
                    }
                    let ax = match m.get("axis").and_then(JsonVal::as_u64).unwrap_or(0) {
                        1 => FlowAxis::NegX,
                        2 => FlowAxis::PosY,
                        3 => FlowAxis::NegY,
                        4 => FlowAxis::PosZ,
                        5 => FlowAxis::NegZ,
                        _ => FlowAxis::PosX,
                    };
                    let mut fp = FanPort::new(
                        fan,
                        json_f3(m.get("center_norm"), [0.06, 0.5, 0.5]),
                        ax,
                        m.get("pwm_pct").and_then(JsonVal::as_f64).unwrap_or(100.0) as f32,
                    );
                    fp.name = name;
                    fp.enabled = enabled;
                    fp.role = role;
                    fp.has_suction = m
                        .get("has_suction")
                        .and_then(JsonVal::as_bool)
                        .unwrap_or(true);
                    out.ports.push(fp);
                }
            }
        }
        let duct_val = internal_obj
            .and_then(|m| m.get("duct_bc"))
            .or_else(|| obj.get("duct_bc"));
        if let Some(d) = duct_val.and_then(JsonVal::as_obj) {
            let iv = d.get("inlet_val").and_then(JsonVal::as_f64).unwrap_or(0.0);
            out.duct_bc.inlet = match d.get("inlet_mode").and_then(JsonVal::as_str) {
                Some("mass_flow") => DuctInletMode::MassFlow { mass_flow_kg_s: iv },
                Some("pressure") => DuctInletMode::Pressure {
                    gauge_pressure_pa: iv,
                },
                _ => DuctInletMode::DefaultVelocity,
            };
            let ov = d.get("outlet_val").and_then(JsonVal::as_f64).unwrap_or(0.0);
            out.duct_bc.outlet = match d.get("outlet_mode").and_then(JsonVal::as_str) {
                Some("pressure") => DuctOutletMode::Pressure {
                    gauge_pressure_pa: ov,
                },
                _ => DuctOutletMode::DefaultAmbient,
            };
        }
        let porous_val = internal_obj
            .and_then(|m| m.get("porous_zones"))
            .or_else(|| obj.get("porous_zones"));
        if let Some(arr) = porous_val.and_then(JsonVal::as_arr) {
            for item in arr.iter().take(MAX_POROUS_ZONES) {
                if let Some(m) = item.as_obj() {
                    let preset = m
                        .get("preset")
                        .and_then(JsonVal::as_str)
                        .and_then(PorousPreset::from_code)
                        .unwrap_or(PorousPreset::Custom);
                    let mut pz = PorousZone::from_preset(preset);
                    if let Some(n) = m.get("name").and_then(JsonVal::as_str) {
                        pz.name = n.to_string();
                    }
                    pz.shape = match m.get("shape").and_then(JsonVal::as_str) {
                        Some("cylinder") => PorousShape::Cylinder,
                        _ => PorousShape::Box,
                    };
                    pz.enabled = m.get("enabled").and_then(JsonVal::as_bool).unwrap_or(true);
                    pz.center_norm = json_f3(m.get("center_norm"), pz.center_norm);
                    pz.half_extents_norm =
                        json_f3(m.get("half_extents_norm"), pz.half_extents_norm);
                    pz.rotation_deg = json_f3(m.get("rotation_deg"), pz.rotation_deg);
                    pz.viscous_d = json_d3(m.get("viscous_d"), pz.viscous_d);
                    pz.inertial_f = json_d3(m.get("inertial_f"), pz.inertial_f);
                    out.porous_zones.push(pz);
                }
            }
        }
        let scalar_val = transport_obj
            .and_then(|m| m.get("passive_scalar"))
            .or_else(|| obj.get("passive_scalar"));
        if let Some(sc) = scalar_val.and_then(JsonVal::as_obj) {
            let bmin = json_f3(sc.get("box_min"), [0.0; 3]);
            let bmax = json_f3(sc.get("box_max"), [1.0; 3]);
            let mode = match sc.get("source_mode").and_then(JsonVal::as_str) {
                Some("inlet_face") => ScalarSourceMode::InletFace,
                Some("fan_ports") => ScalarSourceMode::FanPorts,
                Some("box") => ScalarSourceMode::BoxRegion {
                    min_norm: bmin,
                    max_norm: bmax,
                },
                _ => ScalarSourceMode::InletTopHalf,
            };
            out.passive_scalar = PassiveScalarConfig {
                enabled: sc
                    .get("enabled")
                    .and_then(JsonVal::as_bool)
                    .unwrap_or(false),
                schmidt_number: sc.get("schmidt").and_then(JsonVal::as_f64).unwrap_or(0.71) as f32,
                source_mode: mode,
                ambient_rh_pct: sc
                    .get("ambient_rh")
                    .and_then(JsonVal::as_f64)
                    .unwrap_or(35.0) as f32,
                source_rh_pct: sc
                    .get("source_rh")
                    .and_then(JsonVal::as_f64)
                    .unwrap_or(90.0) as f32,
            };
        }
        let pp_val = transport_obj
            .and_then(|m| m.get("point_probe"))
            .or_else(|| obj.get("point_probe"));
        out.point_probe = pp_val.and_then(JsonVal::as_obj).map(|m| PointProbeSpec {
            name: m
                .get("name")
                .and_then(JsonVal::as_str)
                .unwrap_or("Probe 1")
                .to_string(),
            pos_norm: json_f3(m.get("pos_norm"), [0.55, 0.5, 0.5]),
        });
        let rk_val = transport_obj
            .and_then(|m| m.get("line_rake"))
            .or_else(|| obj.get("line_rake"));
        out.line_rake = rk_val.and_then(JsonVal::as_obj).map(|m| LineRakeSpec {
            name: m
                .get("name")
                .and_then(JsonVal::as_str)
                .unwrap_or("Wake Rake")
                .to_string(),
            start_norm: json_f3(m.get("start"), [0.55, 0.15, 0.5]),
            end_norm: json_f3(m.get("end"), [0.55, 0.85, 0.5]),
            num_samples: m
                .get("samples")
                .and_then(JsonVal::as_u64)
                .unwrap_or(32)
                .clamp(2, 512) as usize,
        });
        let fp_val = transport_obj
            .and_then(|m| m.get("flux_planes"))
            .or_else(|| obj.get("flux_planes"));
        if let Some(arr) = fp_val.and_then(JsonVal::as_arr) {
            out.flux_planes.clear();
            for item in arr.iter().take(16) {
                if let Some(m) = item.as_obj() {
                    out.flux_planes.push(FluxPlaneSpec {
                        name: m
                            .get("name")
                            .and_then(JsonVal::as_str)
                            .unwrap_or("Flux")
                            .to_string(),
                        center_norm: json_f3(m.get("center"), [0.5, 0.5, 0.5]),
                        normal: json_f3(m.get("normal"), [1.0, 0.0, 0.0]),
                        span_u: m.get("span_u").and_then(JsonVal::as_f64).unwrap_or(1.0) as f32,
                        span_v: m.get("span_v").and_then(JsonVal::as_f64).unwrap_or(1.0) as f32,
                    });
                }
            }
        }
        if let Some(cb) = obj.get("clip_box").and_then(JsonVal::as_obj) {
            out.clip_box = ClipBox {
                enabled: cb
                    .get("enabled")
                    .and_then(JsonVal::as_bool)
                    .unwrap_or(false),
                min_frac: json_f3(cb.get("min_frac"), [0.0; 3]),
                max_frac: json_f3(cb.get("max_frac"), [1.0; 3]),
            };
        }
        if let Some(cam) = obj.get("camera").and_then(JsonVal::as_obj) {
            let t = json_f3(cam.get("target"), [0.0; 3]);
            out.camera.target = Vec3::from_array(t);
            out.camera.yaw = cam.get("yaw").and_then(JsonVal::as_f64).unwrap_or(0.55) as f32;
            out.camera.pitch = cam.get("pitch").and_then(JsonVal::as_f64).unwrap_or(0.35) as f32;
            out.camera.distance =
                cam.get("distance").and_then(JsonVal::as_f64).unwrap_or(2.2) as f32;
            out.camera.fov_y_rad = cam
                .get("fov_y_rad")
                .and_then(JsonVal::as_f64)
                .unwrap_or(0.75) as f32;
        }
        Ok(out)
    }

    #[cfg(not(target_arch = "wasm32"))]
    pub fn save_file(&self, path: &std::path::Path) -> Result<(), String> {
        if let Some(p) = path.parent() {
            if !p.as_os_str().is_empty() {
                std::fs::create_dir_all(p).map_err(|e| e.to_string())?;
            }
        }
        std::fs::write(path, self.to_json()).map_err(|e| e.to_string())
    }

    #[cfg(not(target_arch = "wasm32"))]
    pub fn load_file(path: &std::path::Path) -> Result<Self, String> {
        let raw = std::fs::read_to_string(path).map_err(|e| e.to_string())?;
        Self::from_json(&raw)
    }
}

#[must_use]
pub fn preset_to_code(p: GeometryPreset) -> &'static str {
    match p {
        GeometryPreset::Naca0012 => "naca0012",
        GeometryPreset::Naca2412 => "naca2412",
        GeometryPreset::Naca4412 => "naca4412",
        GeometryPreset::SlottedFlap => "slotted_flap",
        GeometryPreset::SupercriticalSc20714 => "sc20714",
        GeometryPreset::EpplerE387 => "eppler_e387",
        GeometryPreset::Sphere => "sphere",
        GeometryPreset::Cylinder => "cylinder",
        GeometryPreset::CoolingDuct => "cooling_duct",
        GeometryPreset::PrinterDuct5015 => "printer_duct_5015",
        GeometryPreset::ServerChassis2U => "server_chassis_2u",
        GeometryPreset::FpvWing => "fpv_wing",
        GeometryPreset::Ahmed25 => "ahmed25",
        GeometryPreset::Ahmed25Stilts => "ahmed25_stilts",
        GeometryPreset::Ahmed35Stilts => "ahmed35_stilts",
        GeometryPreset::Cube => "cube",
        GeometryPreset::FlatPlate90 => "flat_plate90",
    }
}

#[must_use]
pub fn preset_from_code(c: &str) -> Option<GeometryPreset> {
    match c.trim() {
        "naca0012" => Some(GeometryPreset::Naca0012),
        "naca2412" => Some(GeometryPreset::Naca2412),
        "naca4412" => Some(GeometryPreset::Naca4412),
        "slotted_flap" => Some(GeometryPreset::SlottedFlap),
        "sc20714" => Some(GeometryPreset::SupercriticalSc20714),
        "eppler_e387" => Some(GeometryPreset::EpplerE387),
        "sphere" => Some(GeometryPreset::Sphere),
        "cylinder" => Some(GeometryPreset::Cylinder),
        "cooling_duct" => Some(GeometryPreset::CoolingDuct),
        "printer_duct_5015" => Some(GeometryPreset::PrinterDuct5015),
        "server_chassis_2u" => Some(GeometryPreset::ServerChassis2U),
        "fpv_wing" => Some(GeometryPreset::FpvWing),
        "ahmed25" => Some(GeometryPreset::Ahmed25),
        "ahmed25_stilts" => Some(GeometryPreset::Ahmed25Stilts),
        "ahmed35_stilts" => Some(GeometryPreset::Ahmed35Stilts),
        "cube" => Some(GeometryPreset::Cube),
        "flat_plate90" => Some(GeometryPreset::FlatPlate90),
        _ => None,
    }
}

fn grid_code(g: GridPreset) -> &'static str {
    match g {
        GridPreset::Fast => "fast",
        GridPreset::Default => "default",
        GridPreset::High => "high",
        GridPreset::Ultra => "ultra",
        GridPreset::Custom(_, _, _) => "custom",
    }
}

fn grid_from_code(c: &str, nx: u32, ny: u32, nz: u32) -> GridPreset {
    match c {
        "fast" => GridPreset::Fast,
        "default" => GridPreset::Default,
        "high" => GridPreset::High,
        // Legacy v1.x "ultra_plus" projects transparently upgrade to FP32 Ultra
        "ultra" | "ultra_plus" => GridPreset::Ultra,
        _ => GridPreset::Custom(nx, ny, nz),
    }
}

fn turb_code(t: TurbulenceModel) -> &'static str {
    match t {
        TurbulenceModel::Auto => "auto",
        TurbulenceModel::None => "none",
        TurbulenceModel::Smagorinsky => "smagorinsky",
        TurbulenceModel::Wale => "wale",
        TurbulenceModel::WaleWallModeled => "wmles",
    }
}

fn turb_from_code(c: &str) -> TurbulenceModel {
    match c {
        "none" => TurbulenceModel::None,
        "smagorinsky" => TurbulenceModel::Smagorinsky,
        "wale" => TurbulenceModel::Wale,
        "wmles" => TurbulenceModel::WaleWallModeled,
        _ => TurbulenceModel::Auto,
    }
}

fn ground_code(g: GroundMode) -> &'static str {
    match g {
        GroundMode::FreeSlip => "free_slip",
        GroundMode::StationaryWall => "no_slip",
        GroundMode::MovingBelt => "moving_belt",
    }
}

fn ground_from_code(c: &str) -> GroundMode {
    match c {
        "no_slip" => GroundMode::StationaryWall,
        "moving_belt" => GroundMode::MovingBelt,
        _ => GroundMode::FreeSlip,
    }
}

fn prec_code(p: StoragePrecision) -> &'static str {
    match p {
        StoragePrecision::F32 => "f32",
    }
}

fn prec_from_code(_c: &str) -> StoragePrecision {
    // Legacy v1.x "f16" projects transparently upgrade to pure FP32.
    StoragePrecision::F32
}

fn esc(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if c.is_control() => {}
            c => out.push(c),
        }
    }
    out
}

#[derive(Clone, Debug, PartialEq)]
pub enum JsonVal {
    Null,
    Bool(bool),
    Num(f64),
    Str(String),
    Arr(Vec<JsonVal>),
    Obj(HashMap<String, JsonVal>),
}

impl JsonVal {
    /// Deterministic JSON serializer for preserving unknown module configs losslessly.
    #[must_use]
    pub fn to_json_string(&self) -> String {
        let mut out = String::new();
        self.write_json(&mut out);
        out
    }

    fn write_json(&self, out: &mut String) {
        match self {
            Self::Null => out.push_str("null"),
            Self::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
            Self::Num(n) => {
                if n.is_finite() {
                    let _ = write!(out, "{n}");
                } else {
                    out.push('0');
                }
            }
            Self::Str(s) => {
                out.push('"');
                out.push_str(&esc(s));
                out.push('"');
            }
            Self::Arr(a) => {
                out.push('[');
                for (i, item) in a.iter().enumerate() {
                    if i > 0 {
                        out.push(',');
                    }
                    item.write_json(out);
                }
                out.push(']');
            }
            Self::Obj(m) => {
                let mut keys: Vec<&String> = m.keys().collect();
                keys.sort();
                out.push('{');
                for (i, k) in keys.into_iter().enumerate() {
                    if i > 0 {
                        out.push(',');
                    }
                    out.push('"');
                    out.push_str(&esc(k));
                    out.push_str("\":");
                    m[k].write_json(out);
                }
                out.push('}');
            }
        }
    }

    #[must_use]
    pub fn as_obj(&self) -> Option<&HashMap<String, JsonVal>> {
        match self {
            Self::Obj(m) => Some(m),
            _ => None,
        }
    }
    #[must_use]
    pub fn as_arr(&self) -> Option<&Vec<JsonVal>> {
        match self {
            Self::Arr(a) => Some(a),
            _ => None,
        }
    }
    #[must_use]
    pub fn as_str(&self) -> Option<&str> {
        match self {
            Self::Str(s) => Some(s),
            _ => None,
        }
    }
    #[must_use]
    pub fn as_bool(&self) -> Option<bool> {
        match self {
            Self::Bool(b) => Some(*b),
            _ => None,
        }
    }
    #[must_use]
    pub fn as_f64(&self) -> Option<f64> {
        match self {
            Self::Num(n) if n.is_finite() => Some(*n),
            _ => None,
        }
    }
    #[must_use]
    pub fn as_u64(&self) -> Option<u64> {
        match self {
            Self::Num(n) if n.is_finite() && *n >= 0.0 => Some(*n as u64),
            _ => None,
        }
    }
}

fn json_f3(v: Option<&JsonVal>, def: [f32; 3]) -> [f32; 3] {
    let Some(a) = v.and_then(JsonVal::as_arr) else {
        return def;
    };
    if a.len() < 3 {
        return def;
    }
    [
        a[0].as_f64().unwrap_or(f64::from(def[0])) as f32,
        a[1].as_f64().unwrap_or(f64::from(def[1])) as f32,
        a[2].as_f64().unwrap_or(f64::from(def[2])) as f32,
    ]
}

fn json_d3(v: Option<&JsonVal>, def: [f64; 3]) -> [f64; 3] {
    let Some(a) = v.and_then(JsonVal::as_arr) else {
        return def;
    };
    if a.len() < 3 {
        return def;
    }
    [
        a[0].as_f64().unwrap_or(def[0]),
        a[1].as_f64().unwrap_or(def[1]),
        a[2].as_f64().unwrap_or(def[2]),
    ]
}

fn json_b3(v: Option<&JsonVal>, def: [bool; 3]) -> [bool; 3] {
    let Some(a) = v.and_then(JsonVal::as_arr) else {
        return def;
    };
    if a.len() < 3 {
        return def;
    }
    [
        a[0].as_bool().unwrap_or(def[0]),
        a[1].as_bool().unwrap_or(def[1]),
        a[2].as_bool().unwrap_or(def[2]),
    ]
}

fn json_vec_f3(v: Option<&JsonVal>, cap: usize) -> Vec<[f32; 3]> {
    let Some(arr) = v.and_then(JsonVal::as_arr) else {
        return Vec::new();
    };
    arr.iter()
        .take(cap)
        .filter_map(|it| {
            let p = it.as_arr()?;
            if p.len() < 3 {
                return None;
            }
            Some([
                p[0].as_f64()? as f32,
                p[1].as_f64()? as f32,
                p[2].as_f64()? as f32,
            ])
        })
        .collect()
}

fn json_vec_u3(v: Option<&JsonVal>, cap: usize) -> Vec<[u32; 3]> {
    let Some(arr) = v.and_then(JsonVal::as_arr) else {
        return Vec::new();
    };
    arr.iter()
        .take(cap)
        .filter_map(|it| {
            let p = it.as_arr()?;
            if p.len() < 3 {
                return None;
            }
            Some([
                p[0].as_u64()? as u32,
                p[1].as_u64()? as u32,
                p[2].as_u64()? as u32,
            ])
        })
        .collect()
}

struct JsonParser<'a> {
    b: &'a [u8],
    i: usize,
}

impl<'a> JsonParser<'a> {
    fn skip_ws(&mut self) {
        while self.i < self.b.len() && self.b[self.i].is_ascii_whitespace() {
            self.i += 1;
        }
    }

    fn parse_val(&mut self, depth: usize) -> Result<JsonVal, String> {
        if depth > MAX_JSON_DEPTH {
            return Err("JSON nesting depth exceeded".to_string());
        }
        self.skip_ws();
        let &ch = self
            .b
            .get(self.i)
            .ok_or_else(|| "Unexpected EOF in JSON".to_string())?;
        match ch {
            b'n' if self.b[self.i..].starts_with(b"null") => {
                self.i += 4;
                Ok(JsonVal::Null)
            }
            b't' if self.b[self.i..].starts_with(b"true") => {
                self.i += 4;
                Ok(JsonVal::Bool(true))
            }
            b'f' if self.b[self.i..].starts_with(b"false") => {
                self.i += 5;
                Ok(JsonVal::Bool(false))
            }
            b'"' => self.parse_str().map(JsonVal::Str),
            b'[' => self.parse_arr(depth + 1),
            b'{' => self.parse_obj(depth + 1),
            b'-' | b'0'..=b'9' => self.parse_num(),
            _ => Err(format!("Unexpected JSON byte at offset {}", self.i)),
        }
    }

    fn parse_str(&mut self) -> Result<String, String> {
        if self.b.get(self.i) != Some(&b'"') {
            return Err("Expected '\"'".to_string());
        }
        self.i += 1;
        let mut out = String::new();
        while self.i < self.b.len() {
            let c = self.b[self.i];
            self.i += 1;
            if c == b'"' {
                return Ok(out);
            }
            if c == b'\\' {
                let esc = *self
                    .b
                    .get(self.i)
                    .ok_or_else(|| "Unterminated escape".to_string())?;
                self.i += 1;
                match esc {
                    b'"' => out.push('"'),
                    b'\\' => out.push('\\'),
                    b'/' => out.push('/'),
                    b'n' => out.push('\n'),
                    b'r' => out.push('\r'),
                    b't' => out.push('\t'),
                    b'b' => out.push('\x08'),
                    b'f' => out.push('\x0c'),
                    b'u' => {
                        let hex = self
                            .b
                            .get(self.i..self.i + 4)
                            .and_then(|s| std::str::from_utf8(s).ok())
                            .and_then(|s| u32::from_str_radix(s, 16).ok())
                            .ok_or_else(|| "Invalid \\u escape".to_string())?;
                        self.i += 4;
                        if let Some(ch) = char::from_u32(hex) {
                            out.push(ch);
                        }
                    }
                    _ => return Err("Invalid JSON escape".to_string()),
                }
            } else if c < 0x80 {
                out.push(c as char);
            } else {
                let start = self.i - 1;
                while self.i < self.b.len() && (self.b[self.i] & 0xC0) == 0x80 {
                    self.i += 1;
                }
                let s = std::str::from_utf8(&self.b[start..self.i])
                    .map_err(|_| "Invalid UTF-8 in JSON string".to_string())?;
                out.push_str(s);
            }
        }
        Err("Unterminated JSON string".to_string())
    }

    fn parse_num(&mut self) -> Result<JsonVal, String> {
        let start = self.i;
        while let Some(&c) = self.b.get(self.i) {
            if matches!(c, b'-' | b'+' | b'.' | b'e' | b'E' | b'0'..=b'9') {
                self.i += 1;
            } else {
                break;
            }
        }
        let s =
            std::str::from_utf8(&self.b[start..self.i]).map_err(|_| "Bad number".to_string())?;
        let val = s
            .parse::<f64>()
            .map_err(|_| format!("Invalid JSON number '{s}'"))?;
        Ok(JsonVal::Num(val))
    }

    fn parse_arr(&mut self, depth: usize) -> Result<JsonVal, String> {
        self.i += 1; // '['
        let mut out = Vec::new();
        self.skip_ws();
        if self.b.get(self.i) == Some(&b']') {
            self.i += 1;
            return Ok(JsonVal::Arr(out));
        }
        loop {
            if out.len() >= MAX_MESH_TRIS {
                return Err("Array size cap exceeded".to_string());
            }
            out.push(self.parse_val(depth)?);
            self.skip_ws();
            match self.b.get(self.i) {
                Some(&b',') => self.i += 1,
                Some(&b']') => {
                    self.i += 1;
                    return Ok(JsonVal::Arr(out));
                }
                _ => return Err(format!("Expected ',' or ']' at {}", self.i)),
            }
        }
    }

    fn parse_obj(&mut self, depth: usize) -> Result<JsonVal, String> {
        self.i += 1; // '{'
        let mut out = HashMap::new();
        self.skip_ws();
        if self.b.get(self.i) == Some(&b'}') {
            self.i += 1;
            return Ok(JsonVal::Obj(out));
        }
        loop {
            self.skip_ws();
            let k = self.parse_str()?;
            self.skip_ws();
            if self.b.get(self.i) != Some(&b':') {
                return Err(format!("Expected ':' at {}", self.i));
            }
            self.i += 1;
            let v = self.parse_val(depth)?;
            out.insert(k, v);
            self.skip_ws();
            match self.b.get(self.i) {
                Some(&b',') => self.i += 1,
                Some(&b'}') => {
                    self.i += 1;
                    return Ok(JsonVal::Obj(out));
                }
                _ => return Err(format!("Expected ',' or '}}' at {}", self.i)),
            }
        }
    }
}

fn parse_json(raw: &str) -> Result<JsonVal, String> {
    let mut p = JsonParser {
        b: raw.as_bytes(),
        i: 0,
    };
    p.parse_val(0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn project_json_full_roundtrip() {
        let cube = galecfd_geo::generate_cube(1.0);
        let mut tree = SceneTree::from_single_mesh(
            "Chassis",
            Some(preset_to_code(GeometryPreset::CoolingDuct).to_string()),
            cube.clone(),
        );
        tree.add_object(
            "CustomFilterMesh",
            None,
            cube,
            BodyRole::PorousZone(0),
            ObjectTransform {
                translate: [0.5, -0.2, 0.1],
                rotate_deg: [0.0, 45.0, 0.0],
                scale: [1.0, 0.8, 1.0],
                mirror: [false, false, true],
            },
        );

        let fluid = FluidSpec::from_atmosphere(120.0, SolarActivity::High);
        let porous_zones = vec![PorousZone::from_preset(PorousPreset::Honeycomb)];
        let duct_bc = DuctBoundaryConfig {
            inlet: DuctInletMode::MassFlow {
                mass_flow_kg_s: 0.12,
            },
            outlet: DuctOutletMode::Pressure {
                gauge_pressure_pa: -15.0,
            },
            ..Default::default()
        };
        let passive_scalar = PassiveScalarConfig {
            enabled: true,
            schmidt_number: 0.9,
            source_mode: ScalarSourceMode::BoxRegion {
                min_norm: [0.1, 0.2, 0.3],
                max_norm: [0.2, 0.8, 0.7],
            },
            ambient_rh_pct: 42.0,
            source_rh_pct: 88.0,
        };
        let mut fan = FanSpec::custom(
            "TestBlower",
            FanShape::AxialCircle {
                diameter_mm: 92.0,
                hub_ratio: 0.3,
            },
            40.0,
            180.0,
            0.1,
        );
        fan.set_custom_pq_points(vec![[0.0, 180.0], [20.0, 100.0], [40.0, 0.0]]);
        let mut fp = FanPort::new(fan, [0.1, 0.5, 0.5], FlowAxis::PosX, 85.0);
        fp.role = FanPortRole::Exhaust;
        let ports = vec![fp];

        let snap = ProjectRuntimeSnapshot {
            simulation_mode: SimulationMode::ExternalTunnel,
            nx: 384,
            ny: 160,
            nz: 160,
            u_phys: 15.0,
            u_lb: 0.06,
            l_phys: 0.25,
            re_override: None,
            turbulence: TurbulenceModel::Auto,
            ground_mode: GroundMode::FreeSlip,
            precision: StoragePrecision::F32,
            fluid: &fluid,
            ports: &ports,
            duct_bc: &duct_bc,
            porous_zones: &porous_zones,
            passive_scalar,
        };

        let proj = ProjectFile::from_snapshot(
            &snap,
            GridPreset::High,
            7.5,
            &tree,
            Some(PointProbeSpec::default()),
            Some(LineRakeSpec::default()),
            vec![FluxPlaneSpec::default()],
            ClipBox {
                enabled: true,
                min_frac: [0.1, 0.2, 0.0],
                max_frac: [0.9, 0.8, 1.0],
            },
            &OrbitCamera::default(),
            BTreeMap::new(),
        );
        let json = proj.to_json();
        assert!(json.contains("\"modules\""));
        let parsed = ProjectFile::from_json(&json).expect("roundtrip parse");
        assert_eq!(parsed.format_version, 1);
        assert_eq!(parsed.objects.len(), 2);
        assert_eq!(parsed.objects[1].role, BodyRole::PorousZone(0));
        assert!((parsed.fluid.altitude_km - 120.0).abs() < 1e-6);
        assert_eq!(parsed.fluid.solar_activity, SolarActivity::High);
        assert_eq!(parsed.ports.len(), 1);
        assert_eq!(parsed.ports[0].role, FanPortRole::Exhaust);
        assert_eq!(parsed.ports[0].fan.custom_pq_points.len(), 3);
        assert_eq!(parsed.porous_zones[0].preset, PorousPreset::Honeycomb);
        assert!(parsed.clip_box.enabled);
        assert!(parsed.passive_scalar.enabled);
        let rebuilt_tree = parsed.into_scene_tree();
        assert_eq!(rebuilt_tree.objects.len(), 2);

        // Custom liquid roundtrip preserves is_liquid & speed_of_sound_ms
        let mut liq_proj = parsed;
        liq_proj.fluid = FluidSpec::custom_liquid(1180.0, 2.2e-3, 305.0, 1540.0);
        liq_proj.fluid.name = "Brine 25%".to_string();
        let liq_parsed = ProjectFile::from_json(&liq_proj.to_json()).expect("liquid roundtrip");
        assert!(liq_parsed.fluid.is_liquid);
        assert_eq!(liq_parsed.fluid.name, "Brine 25%");
        assert!((liq_parsed.fluid.speed_of_sound_ms - 1540.0).abs() < 1e-6);
        assert_eq!(
            liq_parsed.fluid.flow_regime(1.0e-6),
            galecfd_atmosphere::FlowRegime::Continuum
        );
    }

    #[test]
    fn unknown_modules_preserved_verbatim_and_strict_modules_checked() {
        let raw = r#"{
  "format_version": 1,
  "sim_mode": "external",
  "modules": {
    "internal": {
      "ports": [],
      "duct_bc": {"inlet_mode": "mass_flow", "inlet_val": 0.08, "outlet_mode": "ambient", "outlet_val": 0.0},
      "porous_zones": []
    },
    "transport": {
      "passive_scalar": {"enabled": true, "schmidt": 0.71, "source_mode": "inlet_face", "box_min": [0,0,0], "box_max": [1,1,1], "ambient_rh": 40, "source_rh": 90},
      "point_probe": null,
      "line_rake": null,
      "flux_planes": []
    },
    "thermal": {
      "enabled": true,
      "gravity": [0.0, 9.81, 0.0],
      "low_mach": true,
      "t_wall_k": 1200.0
    },
    "future_v1_9_mhd": {
      "b_tesla": [0.0, 0.0, 1.5],
      "tags": ["plasma", "experimental"]
    }
  }
}"#;
        let parsed = ProjectFile::from_json(raw).expect("parse modular project");
        assert!(parsed.unknown_modules.contains_key("thermal"));
        assert!(parsed.unknown_modules.contains_key("future_v1_9_mhd"));
        let req = parsed.required_modules();
        assert!(req.contains(&"internal".to_string()));
        assert!(req.contains(&"transport".to_string()));
        assert!(req.contains(&"thermal".to_string()));
        assert!(req.contains(&"future_v1_9_mhd".to_string()));

        // Lite build with only core fails strict check and reports all missing modules
        let missing = parsed.check_strict_modules(&["core"]).unwrap_err();
        assert_eq!(missing.len(), 4);
        assert!(parsed
            .check_strict_modules(&["internal", "transport", "thermal", "future_v1_9_mhd"])
            .is_ok());

        // Re-save in Lite must preserve unknown modules losslessly
        let resaved = parsed.to_json();
        let reparsed = ProjectFile::from_json(&resaved).expect("reparse after lite save");
        assert_eq!(reparsed.unknown_modules, parsed.unknown_modules);
    }

    #[test]
    fn legacy_top_level_v1_project_remains_compatible() {
        let legacy = r#"{
  "format_version": 1,
  "sim_mode": "internal",
  "ports": [],
  "duct_bc": {"inlet_mode": "mass_flow", "inlet_val": 0.05, "outlet_mode": "pressure", "outlet_val": -10.0},
  "porous_zones": [],
  "passive_scalar": {"enabled": true, "schmidt": 0.85, "source_mode": "inlet_face", "box_min": [0,0,0], "box_max": [1,1,1], "ambient_rh": 30, "source_rh": 80},
  "point_probe": {"name": "P0", "pos_norm": [0.4, 0.5, 0.5]},
  "line_rake": null,
  "flux_planes": [{"name": "FP", "center": [0.6, 0.5, 0.5], "normal": [1, 0, 0], "span_u": 1.0, "span_v": 1.0}]
}"#;
        let p = ProjectFile::from_json(legacy).expect("parse legacy v1");
        assert_eq!(p.sim_mode, SimulationMode::InternalFlow);
        assert!(p.ports.is_empty());
        assert_eq!(
            p.duct_bc.inlet,
            DuctInletMode::MassFlow {
                mass_flow_kg_s: 0.05
            }
        );
        assert!(p.passive_scalar.enabled);
        assert_eq!(p.flux_planes.len(), 1);
        assert_eq!(p.point_probe.as_ref().map(|x| x.name.as_str()), Some("P0"));
    }

    #[test]
    fn into_scene_tree_syncs_next_id_without_collisions() {
        let mut tree = SceneTree::default();
        let id1 = tree.add_object(
            "Chassis",
            None,
            galecfd_geo::generate_cube(1.0),
            BodyRole::Solid,
            ObjectTransform::default(),
        );
        let id2 = tree.add_object(
            "Baffle",
            None,
            galecfd_geo::generate_cube(0.5),
            BodyRole::PorousZone(0),
            ObjectTransform::default(),
        );
        let fluid = FluidSpec::default();
        let duct_bc = DuctBoundaryConfig::default();
        let snap = ProjectRuntimeSnapshot {
            simulation_mode: SimulationMode::ExternalTunnel,
            nx: 128,
            ny: 64,
            nz: 64,
            u_phys: 15.0,
            u_lb: 0.06,
            l_phys: 0.25,
            re_override: None,
            turbulence: TurbulenceModel::Auto,
            ground_mode: GroundMode::FreeSlip,
            precision: StoragePrecision::F32,
            fluid: &fluid,
            ports: &[],
            duct_bc: &duct_bc,
            porous_zones: &[],
            passive_scalar: PassiveScalarConfig::default(),
        };
        let proj = ProjectFile::from_snapshot(
            &snap,
            GridPreset::Fast,
            0.0,
            &tree,
            None,
            None,
            Vec::new(),
            ClipBox::default(),
            &OrbitCamera::default(),
            BTreeMap::new(),
        );
        let parsed = ProjectFile::from_json(&proj.to_json()).expect("roundtrip");
        let mut restored = parsed.into_scene_tree();
        let id3 = restored.add_object(
            "Heatsink",
            None,
            galecfd_geo::generate_cube(0.3),
            BodyRole::Solid,
            ObjectTransform::default(),
        );
        assert!(id3 > id1 && id3 > id2);
        let ids: std::collections::HashSet<u16> = restored.objects.iter().map(|o| o.id).collect();
        assert_eq!(ids.len(), restored.objects.len());
    }

    #[test]
    fn project_json_malformed_fuzz_zero_panics() {
        let bad_inputs = [
            "",
            "{",
            "[]",
            "{\"format_version\": 999}",
            "{\"format_version\": 1, \"objects\": [{\"vertices\": NaN}]}",
            &"[".repeat(120),
            "{\"objects\": \"not-an-array\", \"fluid\": null, \"flux_planes\": 123}",
            "{\"modules\": \"invalid\", \"ports\": 42}",
        ];
        for raw in bad_inputs {
            let _ = ProjectFile::from_json(raw);
        }
    }

    #[test]
    fn legacy_f16_and_ultra_plus_projects_upgrade_to_fp32() {
        let legacy = r#"{
            "format_version": 1,
            "simulation_mode": "external",
            "grid": { "preset": "ultra_plus", "nx": 768, "ny": 384, "nz": 352 },
            "flow": { "precision": "f16", "aoa_deg": 4.0, "u_phys": 18.0 },
            "objects": []
        }"#;
        let parsed = ProjectFile::from_json(legacy).expect("legacy f16/ultra_plus project parses");
        assert_eq!(parsed.precision, StoragePrecision::F32);
        assert_eq!(parsed.grid_preset, GridPreset::Ultra);
        assert_eq!((parsed.nx, parsed.ny, parsed.nz), GridPreset::Ultra.dims());
        assert!((parsed.aoa_deg - 4.0).abs() < 1e-6);
        assert!((parsed.u_phys - 18.0).abs() < 1e-6);
    }
}
