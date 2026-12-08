//! GPU Free Molecular Flow (`Sentman 1961` / `Schaaf–Chambré 1961`) with Linear BVH Ray-Traced
//! Self-Shadowing, LEO Orbital Decay Rate (`m/day`), and Coupled Orbital Radiative-Conductive
//! Thermal Balance (`160-1500 km`, `Kn > 10`).

use bytemuck::{Pod, Zeroable};
#[cfg(not(target_arch = "wasm32"))]
use galecfd_atmosphere::earth_atmosphere;
use galecfd_atmosphere::SolarActivity;
use galecfd_geo::Mesh;
use galecfd_gpu::{GpuContext, GpuError};
#[cfg(not(target_arch = "wasm32"))]
use galecfd_lbm::lbm3d::dispatch_2d_for_wgs;
use glam::Vec3;
use std::f64::consts::PI;
use wgpu::util::DeviceExt;

const SHADER_FMF_BVHTRACE: &str = include_str!("../../../shaders/fmf_bvhtrace.wgsl");

/// Stefan–Boltzmann radiation constant `[W / (m^2 K^4)]`.
pub const SIGMA_SB: f64 = 5.670_374_419e-8;
/// Earth standard gravitational parameter `mu = G * M_earth [m^3 / s^2]`.
pub const MU_EARTH: f64 = 3.986_004_418e14;
/// Mean Earth radius `[m]`.
pub const R_EARTH_M: f64 = 6_371_000.0;
/// Mean solar constant at 1 AU `[W / m^2]`.
pub const SOLAR_CONSTANT_WM2: f64 = 1361.0;

/// Free-molecular gas–surface interaction model.
#[derive(Clone, Copy, Debug)]
pub enum FmfModel {
    /// Sentman (1961) diffuse re-emission with thermal energy accommodation `alpha_e in [0, 1]`.
    Sentman { alpha_e: f64 },
    /// Schaaf–Chambré (1961) partial diffuse/specular accommodation `(sigma_n, sigma_t)`.
    SchaafChambre { sigma_n: f64, sigma_t: f64 },
}

/// Orbital environment & spacecraft radiative-thermal properties.
#[derive(Clone, Copy, Debug)]
pub struct OrbitalEnvironment {
    /// Altitude above Earth mean sea level `[km]` (`160 .. 1500 km`).
    pub altitude_km: f64,
    pub solar_activity: SolarActivity,
    /// Freestream flow direction in spacecraft body coordinates (unit vector of incoming air velocity `V_inf`).
    pub flow_dir_body: [f64; 3],
    /// Unit vector pointing from spacecraft toward the Sun.
    pub sun_dir_body: [f64; 3],
    /// Unit vector pointing from spacecraft toward Earth center (nadir).
    pub nadir_dir_body: [f64; 3],
    /// `true` = sunlit side (`1361 W/m^2`), `false` = Earth umbra eclipse (`0 W/m^2`).
    pub in_sunlight: bool,
    pub earth_albedo: f64,
    pub earth_ir_wm2: f64,
    pub solar_absorptivity: f64,
    pub ir_emissivity: f64,
    /// Spacecraft dry mass `[kg]` for King-Hele orbital decay rate `m/day`.
    pub spacecraft_mass_kg: f64,
    /// Center of mass in mesh coordinates `[m]` for attitude torque integration.
    pub com_m: [f64; 3],
    /// Solid structural CHT conductance coupling each panel to spacecraft bus mean temperature `[W/(m^2 K)]`.
    pub bus_cht_conductance_w_m2k: f64,
    /// Internal electronics dissipation `[W]` distributed across spacecraft panels.
    pub internal_power_w: f64,
}

impl Default for OrbitalEnvironment {
    fn default() -> Self {
        Self {
            altitude_km: 400.0,
            solar_activity: SolarActivity::Nominal,
            flow_dir_body: [1.0, 0.0, 0.0],
            sun_dir_body: [0.5, 0.7, 0.51],
            nadir_dir_body: [0.0, -1.0, 0.0],
            in_sunlight: true,
            earth_albedo: 0.30,
            earth_ir_wm2: 237.0,
            solar_absorptivity: 0.45,
            ir_emissivity: 0.82,
            spacecraft_mass_kg: 4.0,
            com_m: [0.0, 0.0, 0.0],
            bus_cht_conductance_w_m2k: 12.0,
            internal_power_w: 3.0,
        }
    }
}

/// Circular LEO orbital speed `V = sqrt(mu / (R_earth + h)) [m/s]`.
#[must_use]
pub fn leo_circular_velocity(altitude_km: f64) -> f64 {
    let r = R_EARTH_M + altitude_km.max(0.0) * 1000.0;
    (MU_EARTH / r).sqrt()
}

/// Exact circular-orbit altitude decay rate `|da/dt| [m/day]` from total aerodynamic drag `drag_n [N]`:
/// `dE/dt = -F_drag * V`, `E = -mu * m / (2 a)` => `da/dt = -2 * a^2 * F_drag * V / (mu * m)`.
#[must_use]
pub fn orbital_decay_m_per_day(altitude_km: f64, drag_n: f64, mass_kg: f64) -> f64 {
    let a = R_EARTH_M + altitude_km.max(0.0) * 1000.0;
    let v = leo_circular_velocity(altitude_km);
    let m = mass_kg.max(1.0e-3);
    let da_dt_ms = (2.0 * a * a * drag_n.max(0.0) * v) / (MU_EARTH * m);
    da_dt_ms * 86_400.0
}

fn erf_f64(x: f64) -> f64 {
    let sgn = if x < 0.0 { -1.0 } else { 1.0 };
    let ax = x.abs();
    let t = 1.0 / (1.0 + 0.327_591_1 * ax);
    let poly = (((((1.061_405_429 * t - 1.453_152_027) * t) + 1.421_413_741) * t - 0.284_496_736)
        * t
        + 0.254_829_592)
        * t;
    sgn * (1.0 - poly * (-ax * ax).exp())
}

/// Exact analytical Sentman (1961) sphere drag coefficient `C_d(s, T_w, T_inf, alpha_e)`
/// referenced to projected sphere area `pi * R^2` (converges to `2 + (4/9)*sqrt(pi)*sqrt(T_r/T_inf)/s`
/// as `s -> infinity`, typically `2.05 .. 2.35` in LEO!).
#[must_use]
pub fn sentman_sphere_cd_exact(s: f64, t_w_k: f64, t_inf_k: f64, alpha_e: f64) -> f64 {
    let s = s.max(0.05);
    let t_inf = t_inf_k.max(10.0);
    let ae = alpha_e.clamp(0.0, 1.0);
    let t_inc = t_inf * (1.0 + 0.5 * s * s);
    let t_r = (t_inc * (1.0 - ae) + ae * t_w_k.max(10.0)).max(10.0);
    let vr_rat = (t_r / t_inf).sqrt();
    let sqrt_pi = PI.sqrt();

    // Integrate over sphere polar angle theta in [0, pi]:
    // dA = 2*pi*R^2*sin(theta)*dtheta -> dA / (pi*R^2) = 2*sin(theta)*dtheta
    // Drag projection along V_inf: cp * cos(theta) + ctau * sin(theta)
    let n = 400usize;
    let dth = PI / (n as f64);
    let mut sum = 0.0;
    for i in 0..n {
        let th = (i as f64 + 0.5) * dth;
        let cg = th.cos();
        let sg = th.sin();
        let sn = s * cg;
        let e = (-sn * sn).exp();
        let ope = 1.0 + erf_f64(sn);
        let p_inc = (sn / sqrt_pi) * e + (sn * sn + 0.5) * ope;
        let p_ref = 0.5 * vr_rat * (e + sqrt_pi * sn * ope);
        let cp = (p_inc + p_ref) / (s * s);
        let ctau = (sg / (sqrt_pi * s)) * (e + sqrt_pi * sn * ope);
        sum += 2.0 * sg * (cp * cg + ctau * sg) * dth;
    }
    sum
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
struct FmfUniformsRaw {
    num_tris: u32,
    num_nodes: u32,
    model: u32,
    _pad0: u32,
    vel_rho: [f32; 4],
    gas: [f32; 4],
    sun: [f32; 4],
    earth: [f32; 4],
    rad: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
struct TriGpu {
    v0_area: [f32; 4],
    v1_pad: [f32; 4],
    v2_pad: [f32; 4],
    n_pad: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
struct BvhNodeGpu {
    bmin_left: [f32; 4],
    bmax_right: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
struct PanelOutGpu {
    force_vis: [f32; 4],
    heat_vis: [f32; 4],
}

/// Complete aerodynamic, shadowing, orbital decay & thermal result from [`GpuFmfSolver`].
#[derive(Clone, Debug)]
pub struct FmfSpacecraftResult {
    pub altitude_km: f64,
    pub speed_ratio_s: f64,
    pub orbital_velocity_ms: f64,
    pub rho_inf_kg_m3: f64,
    pub force_n: [f64; 3],
    pub drag_n: f64,
    pub torque_nm: [f64; 3],
    pub cd_ref: f64,
    pub orbital_decay_m_per_day: f64,
    pub shadowed_mol_fraction: f64,
    pub shadowed_sun_fraction: f64,
    pub temp_min_k: f64,
    pub temp_mean_k: f64,
    pub temp_max_k: f64,
    pub total_aero_heat_w: f64,
    pub total_solar_heat_w: f64,
}

fn build_gpu_bvh(mesh: &Mesh) -> (Vec<TriGpu>, Vec<BvhNodeGpu>) {
    let n_tri = mesh.indices.len();
    let mut raw_tris = Vec::with_capacity(n_tri);
    let mut centroids = Vec::with_capacity(n_tri);
    let mut bounds = Vec::with_capacity(n_tri);

    for &[i0_u, i1_u, i2_u] in &mesh.indices {
        let i0 = i0_u as usize;
        let i1 = i1_u as usize;
        let i2 = i2_u as usize;
        let v0 = Vec3::from_array(mesh.vertices[i0]);
        let v1 = Vec3::from_array(mesh.vertices[i1]);
        let v2 = Vec3::from_array(mesh.vertices[i2]);
        let cross = (v1 - v0).cross(v2 - v0);
        let len = cross.length();
        let area = 0.5 * len;
        if area <= 1.0e-12 {
            continue;
        }
        let n = cross / len;
        raw_tris.push(TriGpu {
            v0_area: [v0.x, v0.y, v0.z, area],
            v1_pad: [v1.x, v1.y, v1.z, 0.0],
            v2_pad: [v2.x, v2.y, v2.z, 0.0],
            n_pad: [n.x, n.y, n.z, 0.0],
        });
        centroids.push((v0 + v1 + v2) * (1.0 / 3.0));
        bounds.push((v0.min(v1).min(v2), v0.max(v1).max(v2)));
    }
    if raw_tris.is_empty() {
        return (Vec::new(), Vec::new());
    }

    let mut order: Vec<usize> = (0..raw_tris.len()).collect();
    let mut nodes: Vec<BvhNodeGpu> = Vec::with_capacity(raw_tris.len() * 2);

    fn build_rec(
        order: &mut [usize],
        offset: usize,
        centroids: &[Vec3],
        bounds: &[(Vec3, Vec3)],
        nodes: &mut Vec<BvhNodeGpu>,
    ) -> u32 {
        let my_idx = nodes.len() as u32;
        nodes.push(BvhNodeGpu {
            bmin_left: [0.0; 4],
            bmax_right: [0.0; 4],
        });
        let mut bmin = Vec3::splat(f32::INFINITY);
        let mut bmax = Vec3::splat(f32::NEG_INFINITY);
        let mut cmin = Vec3::splat(f32::INFINITY);
        let mut cmax = Vec3::splat(f32::NEG_INFINITY);
        for &ti in order.iter() {
            bmin = bmin.min(bounds[ti].0);
            bmax = bmax.max(bounds[ti].1);
            cmin = cmin.min(centroids[ti]);
            cmax = cmax.max(centroids[ti]);
        }
        if order.len() <= 4 {
            let cnt_tagged = 0x8000_0000_u32 | (order.len() as u32);
            nodes[my_idx as usize] = BvhNodeGpu {
                bmin_left: [bmin.x, bmin.y, bmin.z, f32::from_bits(offset as u32)],
                bmax_right: [bmax.x, bmax.y, bmax.z, f32::from_bits(cnt_tagged)],
            };
            return my_idx;
        }
        let ext = cmax - cmin;
        let axis = if ext.x >= ext.y && ext.x >= ext.z {
            0
        } else if ext.y >= ext.z {
            1
        } else {
            2
        };
        let mid = order.len() / 2;
        order.select_nth_unstable_by(mid, |&a, &b| {
            centroids[a][axis].total_cmp(&centroids[b][axis])
        });
        let (left_slice, right_slice) = order.split_at_mut(mid);
        let left_id = build_rec(left_slice, offset, centroids, bounds, nodes);
        let right_id = build_rec(right_slice, offset + mid, centroids, bounds, nodes);
        nodes[my_idx as usize] = BvhNodeGpu {
            bmin_left: [bmin.x, bmin.y, bmin.z, f32::from_bits(left_id)],
            bmax_right: [bmax.x, bmax.y, bmax.z, f32::from_bits(right_id)],
        };
        my_idx
    }

    build_rec(&mut order, 0, &centroids, &bounds, &mut nodes);
    let sorted_tris: Vec<TriGpu> = order.iter().map(|&i| raw_tris[i]).collect();
    (sorted_tris, nodes)
}

/// GPU BVH-accelerated Free Molecular Flow & Orbital Thermal Solver (`shaders/fmf_bvhtrace.wgsl`).
pub struct GpuFmfSolver {
    #[cfg_attr(target_arch = "wasm32", allow(dead_code))]
    gpu: GpuContext,
    #[cfg_attr(target_arch = "wasm32", allow(dead_code))]
    pipeline: wgpu::ComputePipeline,
    #[cfg_attr(target_arch = "wasm32", allow(dead_code))]
    bgl: wgpu::BindGroupLayout,
    tris: Vec<TriGpu>,
    #[cfg_attr(target_arch = "wasm32", allow(dead_code))]
    bvh_nodes: Vec<BvhNodeGpu>,
    #[cfg_attr(target_arch = "wasm32", allow(dead_code))]
    tris_buf: wgpu::Buffer,
    #[cfg_attr(target_arch = "wasm32", allow(dead_code))]
    bvh_buf: wgpu::Buffer,
    vram_bytes: u64,
}

impl GpuFmfSolver {
    pub fn new(gpu: GpuContext, mesh: &Mesh) -> Result<Self, GpuError> {
        let (tris, bvh_nodes) = build_gpu_bvh(mesh);
        if tris.is_empty() {
            return Err(GpuError::Validation(
                "FMF mesh has zero non-degenerate triangles".to_string(),
            ));
        }
        let shader = gpu
            .device
            .create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("fmf_bvhtrace.wgsl"),
                source: wgpu::ShaderSource::Wgsl(SHADER_FMF_BVHTRACE.into()),
            });
        let bgl = gpu
            .device
            .create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("fmf-bgl"),
                entries: &[
                    wgpu::BindGroupLayoutEntry {
                        binding: 0,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Uniform,
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 1,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Storage { read_only: true },
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 2,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Storage { read_only: true },
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 3,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Storage { read_only: true },
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 4,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Storage { read_only: false },
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                ],
            });
        let layout = gpu
            .device
            .create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("fmf-pl"),
                bind_group_layouts: &[&bgl],
                push_constant_ranges: &[],
            });
        let pipeline = gpu
            .device
            .create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("fmf-pipe"),
                layout: Some(&layout),
                module: &shader,
                entry_point: Some("main"),
                compilation_options: Default::default(),
                cache: None,
            });
        let tris_buf = gpu
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("fmf-tris"),
                contents: bytemuck::cast_slice(&tris),
                usage: wgpu::BufferUsages::STORAGE,
            });
        let bvh_buf = gpu
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("fmf-bvh"),
                contents: bytemuck::cast_slice(&bvh_nodes),
                usage: wgpu::BufferUsages::STORAGE,
            });
        let vram_bytes = (tris.len() * std::mem::size_of::<TriGpu>()
            + bvh_nodes.len() * std::mem::size_of::<BvhNodeGpu>()) as u64;

        Ok(Self {
            gpu,
            pipeline,
            bgl,
            tris,
            bvh_nodes,
            tris_buf,
            bvh_buf,
            vram_bytes,
        })
    }

    #[must_use]
    pub fn vram_bytes(&self) -> u64 {
        self.vram_bytes
    }

    #[must_use]
    pub fn num_triangles(&self) -> usize {
        self.tris.len()
    }

    /// Evaluates GPU BVH-shadowed Free Molecular Flow forces, torques, orbital decay, and
    /// coupled orbital radiative-conductive equilibrium panel temperatures.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn solve_orbital_blocking(
        &self,
        env: &OrbitalEnvironment,
        model: FmfModel,
        ref_area_m2: f64,
        thermal_iters: u32,
        fixed_wall_temp_k: Option<f64>,
    ) -> Result<FmfSpacecraftResult, GpuError> {
        let atm = earth_atmosphere(env.altitude_km, env.solar_activity);
        let v_orb = leo_circular_velocity(env.altitude_km);
        let fdir = Vec3::new(
            env.flow_dir_body[0] as f32,
            env.flow_dir_body[1] as f32,
            env.flow_dir_body[2] as f32,
        )
        .normalize_or(Vec3::X);
        let sdir = Vec3::new(
            env.sun_dir_body[0] as f32,
            env.sun_dir_body[1] as f32,
            env.sun_dir_body[2] as f32,
        )
        .normalize_or(Vec3::Y);
        let ndir = Vec3::new(
            env.nadir_dir_body[0] as f32,
            env.nadir_dir_body[1] as f32,
            env.nadir_dir_body[2] as f32,
        )
        .normalize_or(Vec3::NEG_Y);

        let r_spec = 8_314.462_618 / atm.molar_mass_kg_kmol.max(0.1);
        let v_mp = (2.0 * r_spec * atm.temperature_k).sqrt();
        let speed_ratio = v_orb / v_mp.max(1.0);

        let n_tri = self.tris.len();
        let total_area: f64 = self.tris.iter().map(|t| f64::from(t.v0_area[3])).sum();
        let mut temps = vec![fixed_wall_temp_k.unwrap_or(280.0) as f32; n_tri];

        let (model_u, g2, g3) = match model {
            FmfModel::Sentman { alpha_e } => (0u32, alpha_e as f32, 0.0_f32),
            FmfModel::SchaafChambre { sigma_n, sigma_t } => (1u32, sigma_n as f32, sigma_t as f32),
        };
        let u_raw = FmfUniformsRaw {
            num_tris: n_tri as u32,
            num_nodes: self.bvh_nodes.len() as u32,
            model: model_u,
            _pad0: 0,
            vel_rho: [
                fdir.x * (v_orb as f32),
                fdir.y * (v_orb as f32),
                fdir.z * (v_orb as f32),
                atm.density_kg_m3 as f32,
            ],
            gas: [atm.temperature_k as f32, r_spec as f32, g2, g3],
            sun: [
                sdir.x,
                sdir.y,
                sdir.z,
                if env.in_sunlight {
                    SOLAR_CONSTANT_WM2 as f32
                } else {
                    0.0
                },
            ],
            earth: [ndir.x, ndir.y, ndir.z, env.earth_ir_wm2 as f32],
            rad: [
                env.earth_albedo as f32,
                env.solar_absorptivity as f32,
                env.ir_emissivity as f32,
                1.0e-4,
            ],
        };
        let u_buf = self
            .gpu
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("fmf-u"),
                contents: bytemuck::bytes_of(&u_raw),
                usage: wgpu::BufferUsages::UNIFORM,
            });
        let temp_buf = self
            .gpu
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("fmf-temp"),
                contents: bytemuck::cast_slice(&temps),
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            });
        let out_bytes = (n_tri * std::mem::size_of::<PanelOutGpu>()) as u64;
        let out_buf = self.gpu.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("fmf-out"),
            size: out_bytes,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let staging = self.gpu.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("fmf-staging"),
            size: out_bytes,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let bg = self
            .gpu
            .device
            .create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("fmf-bg"),
                layout: &self.bgl,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: u_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: self.tris_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: self.bvh_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: temp_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: out_buf.as_entire_binding(),
                    },
                ],
            });
        let dispatch = dispatch_2d_for_wgs((n_tri as u32).div_ceil(64));

        let n_iter = if fixed_wall_temp_k.is_some() {
            1
        } else {
            thermal_iters.clamp(1, 20)
        };
        let mut last_out: Vec<PanelOutGpu> = Vec::new();
        let q_int_wm2 = env.internal_power_w / total_area.max(1.0e-6);

        for _ in 0..n_iter {
            self.gpu
                .queue
                .write_buffer(&temp_buf, 0, bytemuck::cast_slice(&temps));
            let mut enc = self
                .gpu
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("fmf-eval"),
                });
            {
                let mut cp = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("fmf-pass"),
                    timestamp_writes: None,
                });
                cp.set_pipeline(&self.pipeline);
                cp.set_bind_group(0, &bg, &[]);
                cp.dispatch_workgroups(dispatch.0, dispatch.1, 1);
            }
            enc.copy_buffer_to_buffer(&out_buf, 0, &staging, 0, out_bytes);
            self.gpu.queue.submit(Some(enc.finish()));
            last_out = self.gpu.read_buffer_blocking(&staging, n_tri)?;

            if fixed_wall_temp_k.is_none() {
                // Solve coupled panel radiative-CHT equilibrium:
                //   eps * sigma * T_i^4 + G_bus * (T_i - T_mean) = q_aero + q_solar + q_earth + q_int
                let t_mean: f64 = self
                    .tris
                    .iter()
                    .zip(temps.iter())
                    .map(|(tr, &t)| f64::from(tr.v0_area[3]) * f64::from(t))
                    .sum::<f64>()
                    / total_area.max(1.0e-9);
                let g_bus = env.bus_cht_conductance_w_m2k.max(0.0);
                let eps_sig = env.ir_emissivity.clamp(0.05, 1.0) * SIGMA_SB;

                for (i, po) in last_out.iter().enumerate() {
                    let q_in = f64::from(po.heat_vis[0])
                        + f64::from(po.heat_vis[1])
                        + f64::from(po.heat_vis[2])
                        + q_int_wm2;
                    let mut ti = f64::from(temps[i]).clamp(80.0, 1200.0);
                    for _ in 0..8 {
                        let f = eps_sig * ti.powi(4) + g_bus * (ti - t_mean) - q_in;
                        let df = 4.0 * eps_sig * ti.powi(3) + g_bus;
                        ti = (ti - f / df.max(1.0e-9)).clamp(80.0, 1200.0);
                    }
                    temps[i] = ti as f32;
                }
            }
        }

        let mut f_tot = [0.0_f64; 3];
        let mut m_tot = [0.0_f64; 3];
        let mut mol_shad_area = 0.0;
        let mut sun_shad_area = 0.0;
        let mut q_aero_tot = 0.0;
        let mut q_solar_tot = 0.0;
        let mut t_min = f64::INFINITY;
        let mut t_max = f64::NEG_INFINITY;
        let mut t_area_sum = 0.0;
        let com = env.com_m;

        for (i, po) in last_out.iter().enumerate() {
            let tr = &self.tris[i];
            let area = f64::from(tr.v0_area[3]);
            let fp = [
                f64::from(po.force_vis[0]),
                f64::from(po.force_vis[1]),
                f64::from(po.force_vis[2]),
            ];
            f_tot[0] += fp[0];
            f_tot[1] += fp[1];
            f_tot[2] += fp[2];

            let cx = f64::from(tr.v0_area[0] + tr.v1_pad[0] + tr.v2_pad[0]) / 3.0 - com[0];
            let cy = f64::from(tr.v0_area[1] + tr.v1_pad[1] + tr.v2_pad[1]) / 3.0 - com[1];
            let cz = f64::from(tr.v0_area[2] + tr.v1_pad[2] + tr.v2_pad[2]) / 3.0 - com[2];
            m_tot[0] += cy * fp[2] - cz * fp[1];
            m_tot[1] += cz * fp[0] - cx * fp[2];
            m_tot[2] += cx * fp[1] - cy * fp[0];

            if po.force_vis[3] < 0.5 {
                mol_shad_area += area;
            }
            if po.heat_vis[3] < 0.5 {
                sun_shad_area += area;
            }
            q_aero_tot += f64::from(po.heat_vis[0]) * area;
            q_solar_tot += f64::from(po.heat_vis[1]) * area;

            let t = f64::from(temps[i]);
            t_min = t_min.min(t);
            t_max = t_max.max(t);
            t_area_sum += t * area;
        }

        let drag_n = f_tot[0] * f64::from(fdir.x)
            + f_tot[1] * f64::from(fdir.y)
            + f_tot[2] * f64::from(fdir.z);
        let q_dyn = 0.5 * atm.density_kg_m3 * v_orb * v_orb;
        let cd_ref = drag_n / (q_dyn * ref_area_m2.max(1.0e-9)).max(1.0e-30);
        let decay = orbital_decay_m_per_day(env.altitude_km, drag_n, env.spacecraft_mass_kg);

        Ok(FmfSpacecraftResult {
            altitude_km: env.altitude_km,
            speed_ratio_s: speed_ratio,
            orbital_velocity_ms: v_orb,
            rho_inf_kg_m3: atm.density_kg_m3,
            force_n: f_tot,
            drag_n,
            torque_nm: m_tot,
            cd_ref,
            orbital_decay_m_per_day: decay,
            shadowed_mol_fraction: mol_shad_area / total_area.max(1.0e-9),
            shadowed_sun_fraction: sun_shad_area / total_area.max(1.0e-9),
            temp_min_k: t_min,
            temp_mean_k: t_area_sum / total_area.max(1.0e-9),
            temp_max_k: t_max,
            total_aero_heat_w: q_aero_tot,
            total_solar_heat_w: q_solar_tot,
        })
    }
}

/// Generates a watertight 3U CubeSat (`0.34 × 0.10 × 0.10 m`) with two deployed aft-canted solar
/// wings (creating genuine aerodynamic weathercock restoring torque and BVH self-shadowing!).
#[must_use]
pub fn generate_cubesat_3u_mesh() -> Mesh {
    let mut tris = Vec::new();
    let mut push_box = |min: [f32; 3], max: [f32; 3]| {
        let [x0, y0, z0] = min;
        let [x1, y1, z1] = max;
        // 6 faces with outward CCW winding
        let faces: [[[f32; 3]; 4]; 6] = [
            [[x0, y0, z0], [x0, y0, z1], [x0, y1, z1], [x0, y1, z0]], // -X
            [[x1, y0, z0], [x1, y1, z0], [x1, y1, z1], [x1, y0, z1]], // +X
            [[x0, y0, z0], [x1, y0, z0], [x1, y0, z1], [x0, y0, z1]], // -Y
            [[x0, y1, z0], [x0, y1, z1], [x1, y1, z1], [x1, y1, z0]], // +Y
            [[x0, y0, z0], [x0, y1, z0], [x1, y1, z0], [x1, y0, z0]], // -Z
            [[x0, y0, z1], [x1, y0, z1], [x1, y1, z1], [x0, y1, z1]], // +Z
        ];
        for f in &faces {
            tris.push([f[0], f[1], f[2]]);
            tris.push([f[0], f[2], f[3]]);
        }
    };
    // 3U main spacecraft bus along X: [-0.17, +0.17] x [-0.05, +0.05] x [-0.05, +0.05] m
    push_box([-0.17, -0.05, -0.05], [0.17, 0.05, 0.05]);
    // Aft deployed solar panels (+Z and -Z wings, offset aft in +X for aerodynamic shuttlecock stability)
    push_box([0.04, -0.004, 0.055], [0.17, 0.004, 0.355]);
    push_box([0.04, -0.004, -0.355], [0.17, 0.004, -0.055]);
    // Forward deployable magnetometer boom / antenna plate (creates BVH self-shadowing onto aft bus)
    push_box([-0.24, -0.035, -0.035], [-0.23, 0.035, 0.035]);
    Mesh::from_triangles("cubesat_3u_leo".to_string(), &tris).expect("valid cubesat mesh")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sentman_sphere_and_leo_orbital_mechanics_are_exact() {
        // Hyperthermal cold-wall diffuse sphere limit: Cd -> 2 + (4/9)*sqrt(pi)*sqrt(T_r/T_inf)/s
        let cd_s8 = sentman_sphere_cd_exact(8.0, 300.0, 900.0, 0.90);
        assert!(cd_s8 > 2.05 && cd_s8 < 2.35, "cd_s8={cd_s8}");

        // LEO circular speed at 400 km ~ 7672 m/s
        let v400 = leo_circular_velocity(400.0);
        assert!((v400 - 7672.0).abs() < 15.0, "v400={v400}");

        // 1 mN drag on 100 kg satellite at 400 km -> ~1525 m/day decay
        let dec = orbital_decay_m_per_day(400.0, 1.0e-3, 100.0);
        assert!((dec - 1525.0).abs() < 25.0, "dec={dec}");

        // CubeSat 3U mesh builds cleanly
        let cs = generate_cubesat_3u_mesh();
        assert!(cs.indices.len() >= 48);
    }
}
