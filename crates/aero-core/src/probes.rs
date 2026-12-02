//! Interactive & headless 3D flow probes (`Point Probe`, `Line Rake`, and `Flux Plane` integrator).

use crate::fans::{cfm_to_lpm, cfm_to_m3h, m3s_to_cfm};
use crate::gpu::GpuContext;
#[cfg(not(target_arch = "wasm32"))]
use crate::gpu::GpuError;
use crate::lbm3d::Lbm3dSolver;
use bytemuck::{Pod, Zeroable};
use std::fmt::Write as _;
use std::sync::mpsc;

const SHADER_PROBES: &str = include_str!("../../../shaders/probes.wgsl");

#[derive(Clone, Debug, PartialEq)]
pub struct PointProbeSpec {
    pub name: String,
    pub pos_norm: [f32; 3],
}

impl Default for PointProbeSpec {
    fn default() -> Self {
        Self {
            name: "Probe 1".to_string(),
            pos_norm: [0.55, 0.50, 0.50],
        }
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub struct PointProbeReading {
    pub step: u64,
    pub velocity_ms: [f64; 3],
    pub speed_ms: f64,
    pub gauge_pressure_pa: f64,
    pub cp: f64,
    pub density_kg_m3: f64,
    pub mach: f64,
    pub scalar_c: f64,
    pub in_fluid: bool,
}

#[derive(Clone, Debug, PartialEq)]
pub struct LineRakeSpec {
    pub name: String,
    pub start_norm: [f32; 3],
    pub end_norm: [f32; 3],
    pub num_samples: usize,
}

impl Default for LineRakeSpec {
    fn default() -> Self {
        Self {
            name: "Wake Rake".to_string(),
            start_norm: [0.55, 0.15, 0.50],
            end_norm: [0.55, 0.85, 0.50],
            num_samples: 32,
        }
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub struct LineRakePoint {
    pub t: f64,
    pub pos_norm: [f32; 3],
    pub speed_ms: f64,
    pub velocity_ms: [f64; 3],
    pub gauge_pressure_pa: f64,
    pub cp: f64,
    pub scalar_c: f64,
    pub in_fluid: bool,
}

#[derive(Clone, Debug, Default)]
pub struct LineRakeReading {
    pub step: u64,
    pub points: Vec<LineRakePoint>,
}

impl LineRakeReading {
    #[must_use]
    pub fn to_csv(&self) -> String {
        let mut out = String::from(
            "t,x_norm,y_norm,z_norm,ux_ms,uy_ms,uz_ms,speed_ms,p_gauge_pa,cp,scalar_c,in_fluid\n",
        );
        for p in &self.points {
            let _ = writeln!(
                out,
                "{:.6},{:.5},{:.5},{:.5},{:.6},{:.6},{:.6},{:.6},{:.4},{:.6},{:.6},{}",
                p.t,
                p.pos_norm[0],
                p.pos_norm[1],
                p.pos_norm[2],
                p.velocity_ms[0],
                p.velocity_ms[1],
                p.velocity_ms[2],
                p.speed_ms,
                p.gauge_pressure_pa,
                p.cp,
                p.scalar_c,
                u8::from(p.in_fluid)
            );
        }
        out
    }
}

/// Arbitrarily oriented rectangular flux measurement plane in normalized `[0, 1]^3` coordinates.
#[derive(Clone, Debug, PartialEq)]
pub struct FluxPlaneSpec {
    pub name: String,
    pub center_norm: [f32; 3],
    pub normal: [f32; 3],
    pub span_u: f32,
    pub span_v: f32,
}

impl Default for FluxPlaneSpec {
    fn default() -> Self {
        Self {
            name: "Flux Plane 1".to_string(),
            center_norm: [0.50, 0.50, 0.50],
            normal: [1.0, 0.0, 0.0],
            span_u: 1.0,
            span_v: 1.0,
        }
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub struct FluxPlaneReading {
    pub step: u64,
    pub volumetric_flow_m3s: f64,
    pub volumetric_flow_cfm: f64,
    pub volumetric_flow_m3h: f64,
    pub volumetric_flow_lpm: f64,
    pub mass_flow_kg_s: f64,
    pub mass_flow_g_s: f64,
    pub mean_normal_vel_ms: f64,
    pub total_pressure_pa: f64,
    pub open_area_m2: f64,
    pub sample_count: usize,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
struct ProbeUniforms {
    nx: u32,
    ny: u32,
    nz: u32,
    num_points: u32,
    has_scalar: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
struct ProbeSampleOut {
    vel_rho: [f32; 4],
    meta: [f32; 4],
}

/// Batched evaluation request combining `PointProbe`, `LineRake`, and all active `FluxPlane`s.
#[derive(Clone, Debug)]
pub struct ProbeEvalRequest {
    pub point: Option<PointProbeSpec>,
    pub rake: Option<LineRakeSpec>,
    pub flux_planes: Vec<FluxPlaneSpec>,
}

#[derive(Clone, Debug, Default)]
pub struct ProbeEvalResults {
    pub point: Option<PointProbeReading>,
    pub rake: Option<LineRakeReading>,
    pub flux_planes: Vec<FluxPlaneReading>,
}

struct PendingProbeReadback {
    step: u64,
    num_points: usize,
    layout: ProbeEvalLayout,
    scales: ProbePhysicalScales,
    rx: mpsc::Receiver<Result<(), wgpu::BufferAsyncError>>,
}

#[derive(Clone, Debug)]
struct ProbeEvalLayout {
    has_point: bool,
    rake_range: Option<(usize, usize, LineRakeSpec)>,
    plane_ranges: Vec<(usize, usize, [f32; 3], f64)>,
}

#[derive(Clone, Copy, Debug)]
struct ProbePhysicalScales {
    u_phys: f64,
    u_lb: f64,
    rho_phys: f64,
    speed_of_sound_ms: f64,
}

pub struct ProbeEvaluator {
    uniform_buffer: wgpu::Buffer,
    coords_buffer: wgpu::Buffer,
    out_buffer: wgpu::Buffer,
    staging_buffer: wgpu::Buffer,
    cap_points: usize,
    bgl: wgpu::BindGroupLayout,
    pipeline: wgpu::ComputePipeline,
    pending: Option<PendingProbeReadback>,
    staging_mapped: bool,
}

impl ProbeEvaluator {
    #[must_use]
    pub fn new(gpu: &GpuContext) -> Self {
        let cap_points = 1024usize;
        let uniform_buffer = gpu.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("probes-uniform"),
            size: std::mem::size_of::<ProbeUniforms>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let coords_buffer = gpu.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("probes-coords"),
            size: (cap_points * std::mem::size_of::<[f32; 4]>()) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let out_buffer = gpu.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("probes-out"),
            size: (cap_points * std::mem::size_of::<ProbeSampleOut>()) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let staging_buffer = gpu.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("probes-staging"),
            size: (cap_points * std::mem::size_of::<ProbeSampleOut>()) as u64,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let shader = gpu
            .device
            .create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("probes.wgsl"),
                source: wgpu::ShaderSource::Wgsl(SHADER_PROBES.into()),
            });
        let storage_ro = wgpu::BufferBindingType::Storage { read_only: true };
        let storage_rw = wgpu::BufferBindingType::Storage { read_only: false };
        let bgl = gpu
            .device
            .create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("probes-bgl"),
                entries: &[
                    wgpu::BindGroupLayoutEntry {
                        binding: 0,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Uniform,
                            has_dynamic_offset: false,
                            min_binding_size: std::num::NonZeroU64::new(std::mem::size_of::<
                                ProbeUniforms,
                            >(
                            )
                                as u64),
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 1,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::Buffer {
                            ty: storage_ro,
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 2,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::Buffer {
                            ty: storage_ro,
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 3,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::Buffer {
                            ty: storage_ro,
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 4,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::Buffer {
                            ty: storage_ro,
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 5,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::Buffer {
                            ty: storage_rw,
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
                label: Some("probes-layout"),
                bind_group_layouts: &[&bgl],
                push_constant_ranges: &[],
            });
        let pipeline = gpu
            .device
            .create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("probes-pipeline"),
                layout: Some(&layout),
                module: &shader,
                entry_point: Some("main"),
                compilation_options: Default::default(),
                cache: None,
            });

        Self {
            uniform_buffer,
            coords_buffer,
            out_buffer,
            staging_buffer,
            cap_points,
            bgl,
            pipeline,
            pending: None,
            staging_mapped: false,
        }
    }

    fn ensure_capacity(&mut self, gpu: &GpuContext, needed: usize) {
        if needed <= self.cap_points {
            return;
        }
        self.flush_pending(gpu);
        let new_cap = needed.next_power_of_two().max(1024);
        self.coords_buffer = gpu.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("probes-coords"),
            size: (new_cap * std::mem::size_of::<[f32; 4]>()) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        self.out_buffer = gpu.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("probes-out"),
            size: (new_cap * std::mem::size_of::<ProbeSampleOut>()) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        self.staging_buffer = gpu.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("probes-staging"),
            size: (new_cap * std::mem::size_of::<ProbeSampleOut>()) as u64,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        self.cap_points = new_cap;
        self.staging_mapped = false;
        self.pending = None;
    }

    pub fn flush_pending(&mut self, gpu: &GpuContext) {
        if let Some(p) = self.pending.take() {
            #[cfg(not(target_arch = "wasm32"))]
            {
                let _ = gpu.device.poll(wgpu::PollType::Wait {
                    submission_index: None,
                    timeout: None,
                });
                if let Ok(Ok(())) = p.rx.recv() {
                    if self.staging_mapped {
                        self.staging_buffer.unmap();
                    }
                }
                self.staging_mapped = false;
            }
            #[cfg(target_arch = "wasm32")]
            {
                let _ = gpu.device.poll(wgpu::PollType::Poll);
                if let Ok(Ok(())) = p.rx.try_recv() {
                    if self.staging_mapped {
                        self.staging_buffer.unmap();
                    }
                    self.staging_mapped = false;
                }
            }
        }
    }

    fn assemble_points(
        solver: &Lbm3dSolver,
        req: &ProbeEvalRequest,
    ) -> (Vec<[f32; 4]>, ProbeEvalLayout) {
        let cfg = solver.config();
        let fx = (cfg.nx.saturating_sub(1)) as f32;
        let fy = (cfg.ny.saturating_sub(1)) as f32;
        let fz = (cfg.nz.saturating_sub(1)) as f32;
        let dx_m = solver.effective_dx_m();
        let mut coords = Vec::new();

        let has_point = if let Some(pt) = &req.point {
            coords.push([
                pt.pos_norm[0].clamp(0.0, 1.0) * fx,
                pt.pos_norm[1].clamp(0.0, 1.0) * fy,
                pt.pos_norm[2].clamp(0.0, 1.0) * fz,
                0.0,
            ]);
            true
        } else {
            false
        };

        let rake_range = req.rake.as_ref().map(|rk| {
            let start_idx = coords.len();
            let n = rk.num_samples.clamp(2, 512);
            for i in 0..n {
                let t = (i as f32) / ((n - 1) as f32);
                let pn = [
                    rk.start_norm[0] + (rk.end_norm[0] - rk.start_norm[0]) * t,
                    rk.start_norm[1] + (rk.end_norm[1] - rk.start_norm[1]) * t,
                    rk.start_norm[2] + (rk.end_norm[2] - rk.start_norm[2]) * t,
                ];
                coords.push([
                    pn[0].clamp(0.0, 1.0) * fx,
                    pn[1].clamp(0.0, 1.0) * fy,
                    pn[2].clamp(0.0, 1.0) * fz,
                    0.0,
                ]);
            }
            (start_idx, coords.len(), rk.clone())
        });

        let mut plane_ranges = Vec::with_capacity(req.flux_planes.len());
        for pl in &req.flux_planes {
            let start_idx = coords.len();
            let (pts, normal_u, da_m2) = build_flux_plane_points(pl, cfg.nx, cfg.ny, cfg.nz, dx_m);
            coords.extend(pts);
            plane_ranges.push((start_idx, coords.len(), normal_u, da_m2));
        }

        (
            coords,
            ProbeEvalLayout {
                has_point,
                rake_range,
                plane_ranges,
            },
        )
    }

    fn decode_results(
        step: u64,
        layout: &ProbeEvalLayout,
        scales: ProbePhysicalScales,
        raw: &[ProbeSampleOut],
    ) -> ProbeEvalResults {
        let c_u = scales.u_phys / scales.u_lb.max(1.0e-5);
        let c_p = scales.rho_phys * c_u * c_u;
        let q_dyn = (0.5 * scales.rho_phys * scales.u_phys * scales.u_phys).max(1.0e-12);

        let point = if layout.has_point && !raw.is_empty() {
            let s = raw[0];
            let ux = f64::from(s.vel_rho[0]) * c_u;
            let uy = f64::from(s.vel_rho[1]) * c_u;
            let uz = f64::from(s.vel_rho[2]) * c_u;
            let spd = (ux * ux + uy * uy + uz * uz).sqrt();
            let rho_lb = f64::from(s.vel_rho[3]);
            let p_g = ((rho_lb - 1.0) / 3.0) * c_p;
            Some(PointProbeReading {
                step,
                velocity_ms: [ux, uy, uz],
                speed_ms: spd,
                gauge_pressure_pa: p_g,
                cp: p_g / q_dyn,
                density_kg_m3: rho_lb * scales.rho_phys,
                mach: spd / scales.speed_of_sound_ms.max(1.0e-6),
                scalar_c: f64::from(s.meta[1]),
                in_fluid: s.meta[2] > 0.5,
            })
        } else {
            None
        };

        let rake = layout.rake_range.as_ref().map(|(s0, s1, spec)| {
            let n = (s1 - s0).max(2);
            let points = raw[*s0..*s1]
                .iter()
                .enumerate()
                .map(|(i, s)| {
                    let t = (i as f64) / ((n - 1) as f64);
                    let tf = t as f32;
                    let ux = f64::from(s.vel_rho[0]) * c_u;
                    let uy = f64::from(s.vel_rho[1]) * c_u;
                    let uz = f64::from(s.vel_rho[2]) * c_u;
                    let spd = (ux * ux + uy * uy + uz * uz).sqrt();
                    let p_g = ((f64::from(s.vel_rho[3]) - 1.0) / 3.0) * c_p;
                    LineRakePoint {
                        t,
                        pos_norm: [
                            spec.start_norm[0] + (spec.end_norm[0] - spec.start_norm[0]) * tf,
                            spec.start_norm[1] + (spec.end_norm[1] - spec.start_norm[1]) * tf,
                            spec.start_norm[2] + (spec.end_norm[2] - spec.start_norm[2]) * tf,
                        ],
                        speed_ms: spd,
                        velocity_ms: [ux, uy, uz],
                        gauge_pressure_pa: p_g,
                        cp: p_g / q_dyn,
                        scalar_c: f64::from(s.meta[1]),
                        in_fluid: s.meta[2] > 0.5,
                    }
                })
                .collect();
            LineRakeReading { step, points }
        });

        let flux_planes = layout
            .plane_ranges
            .iter()
            .map(|&(s0, s1, normal, da_m2)| {
                let mut q_m3s = 0.0_f64;
                let mut m_dot = 0.0_f64;
                let mut p0_num = 0.0_f64;
                let mut weight_sum = 0.0_f64;
                let mut open_cnt = 0usize;
                for s in &raw[s0..s1] {
                    if s.meta[2] <= 0.5 {
                        continue;
                    }
                    open_cnt += 1;
                    let ux = f64::from(s.vel_rho[0]) * c_u;
                    let uy = f64::from(s.vel_rho[1]) * c_u;
                    let uz = f64::from(s.vel_rho[2]) * c_u;
                    let un = ux * f64::from(normal[0])
                        + uy * f64::from(normal[1])
                        + uz * f64::from(normal[2]);
                    let rho_cell = f64::from(s.vel_rho[3]) * scales.rho_phys;
                    let p_stat = ((f64::from(s.vel_rho[3]) - 1.0) / 3.0) * c_p;
                    let u2 = ux * ux + uy * uy + uz * uz;
                    let p_tot = p_stat + 0.5 * rho_cell * u2;

                    q_m3s += un * da_m2;
                    m_dot += rho_cell * un * da_m2;
                    let w = un.abs() * da_m2;
                    p0_num += p_tot * w;
                    weight_sum += w;
                }
                let open_area_m2 = (open_cnt as f64) * da_m2;
                let q_cfm = m3s_to_cfm(q_m3s);
                FluxPlaneReading {
                    step,
                    volumetric_flow_m3s: q_m3s,
                    volumetric_flow_cfm: q_cfm,
                    volumetric_flow_m3h: cfm_to_m3h(q_cfm),
                    volumetric_flow_lpm: cfm_to_lpm(q_cfm),
                    mass_flow_kg_s: m_dot,
                    mass_flow_g_s: m_dot * 1000.0,
                    mean_normal_vel_ms: if open_area_m2 > 1.0e-12 {
                        q_m3s / open_area_m2
                    } else {
                        0.0
                    },
                    total_pressure_pa: if weight_sum > 1.0e-12 {
                        p0_num / weight_sum
                    } else {
                        0.0
                    },
                    open_area_m2,
                    sample_count: open_cnt,
                }
            })
            .collect();

        ProbeEvalResults {
            point,
            rake,
            flux_planes,
        }
    }

    /// Dispatches a non-blocking GPU probe evaluation for live GUI / WebGPU frames.
    pub fn schedule_eval(&mut self, solver: &Lbm3dSolver, req: &ProbeEvalRequest) {
        if self.pending.is_some() || self.staging_mapped {
            return;
        }
        let (coords, layout) = Self::assemble_points(solver, req);
        let n_pts = coords.len();
        if n_pts == 0 {
            return;
        }
        let gpu = solver.gpu_context();
        self.ensure_capacity(gpu, n_pts);

        let cfg = solver.config();
        let uni = ProbeUniforms {
            nx: cfg.nx,
            ny: cfg.ny,
            nz: cfg.nz,
            num_points: n_pts as u32,
            has_scalar: u32::from(solver.passive_scalar_enabled()),
            _pad0: 0,
            _pad1: 0,
            _pad2: 0,
        };
        gpu.queue
            .write_buffer(&self.uniform_buffer, 0, bytemuck::bytes_of(&uni));
        gpu.queue
            .write_buffer(&self.coords_buffer, 0, bytemuck::cast_slice(&coords));

        let bg = gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("probes-bg"),
            layout: &self.bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: self.uniform_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: solver.macro_buffer().as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: solver.sdf_buffer().as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: solver.scalar_buffer().as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: self.coords_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: self.out_buffer.as_entire_binding(),
                },
            ],
        });

        let mut encoder = gpu
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("probes-eval"),
            });
        {
            let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("probes-pass"),
                timestamp_writes: None,
            });
            cpass.set_pipeline(&self.pipeline);
            cpass.set_bind_group(0, &bg, &[]);
            cpass.dispatch_workgroups((n_pts as u32).div_ceil(64), 1, 1);
        }
        let copy_bytes = (n_pts * std::mem::size_of::<ProbeSampleOut>()) as u64;
        encoder.copy_buffer_to_buffer(&self.out_buffer, 0, &self.staging_buffer, 0, copy_bytes);
        gpu.queue.submit(Some(encoder.finish()));

        let slice = self.staging_buffer.slice(0..copy_bytes);
        let (tx, rx) = mpsc::channel();
        self.staging_mapped = true;
        slice.map_async(wgpu::MapMode::Read, move |res| {
            let _ = tx.send(res);
        });

        self.pending = Some(PendingProbeReadback {
            step: solver.step_count(),
            num_points: n_pts,
            layout,
            scales: ProbePhysicalScales {
                u_phys: f64::from(cfg.u_phys.max(0.05)),
                u_lb: f64::from(cfg.u_lb.max(1.0e-5)),
                rho_phys: cfg.fluid.density_kg_m3,
                speed_of_sound_ms: cfg.fluid.speed_of_sound_ms,
            },
            rx,
        });
    }

    pub fn poll_eval(&mut self, gpu: &GpuContext) -> Option<ProbeEvalResults> {
        let _ = gpu.device.poll(wgpu::PollType::Poll);
        let p = self.pending.take()?;
        match p.rx.try_recv() {
            Ok(Ok(())) => {
                let copy_bytes = (p.num_points * std::mem::size_of::<ProbeSampleOut>()) as u64;
                let samples = {
                    let data = self.staging_buffer.slice(0..copy_bytes).get_mapped_range();
                    bytemuck::cast_slice::<u8, ProbeSampleOut>(&data).to_vec()
                };
                self.staging_buffer.unmap();
                self.staging_mapped = false;
                Some(Self::decode_results(p.step, &p.layout, p.scales, &samples))
            }
            Ok(Err(_)) | Err(mpsc::TryRecvError::Disconnected) => {
                self.staging_mapped = false;
                None
            }
            Err(mpsc::TryRecvError::Empty) => {
                self.pending = Some(p);
                None
            }
        }
    }

    /// Blocking evaluation on native CLI / validation tests.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn eval_batch_blocking(
        &mut self,
        solver: &Lbm3dSolver,
        req: &ProbeEvalRequest,
    ) -> Result<ProbeEvalResults, GpuError> {
        let gpu = solver.gpu_context();
        self.flush_pending(gpu);
        let (coords, layout) = Self::assemble_points(solver, req);
        let n_pts = coords.len();
        if n_pts == 0 {
            return Ok(ProbeEvalResults::default());
        }
        self.ensure_capacity(gpu, n_pts);

        let cfg = solver.config();
        let uni = ProbeUniforms {
            nx: cfg.nx,
            ny: cfg.ny,
            nz: cfg.nz,
            num_points: n_pts as u32,
            has_scalar: u32::from(solver.passive_scalar_enabled()),
            _pad0: 0,
            _pad1: 0,
            _pad2: 0,
        };
        gpu.queue
            .write_buffer(&self.uniform_buffer, 0, bytemuck::bytes_of(&uni));
        gpu.queue
            .write_buffer(&self.coords_buffer, 0, bytemuck::cast_slice(&coords));

        let bg = gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("probes-bg-sync"),
            layout: &self.bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: self.uniform_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: solver.macro_buffer().as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: solver.sdf_buffer().as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: solver.scalar_buffer().as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: self.coords_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: self.out_buffer.as_entire_binding(),
                },
            ],
        });

        let mut encoder = gpu
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("probes-eval-sync"),
            });
        {
            let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("probes-pass-sync"),
                timestamp_writes: None,
            });
            cpass.set_pipeline(&self.pipeline);
            cpass.set_bind_group(0, &bg, &[]);
            cpass.dispatch_workgroups((n_pts as u32).div_ceil(64), 1, 1);
        }
        let copy_bytes = (n_pts * std::mem::size_of::<ProbeSampleOut>()) as u64;
        encoder.copy_buffer_to_buffer(&self.out_buffer, 0, &self.staging_buffer, 0, copy_bytes);
        gpu.queue.submit(Some(encoder.finish()));

        let samples: Vec<ProbeSampleOut> = gpu.read_buffer_blocking(&self.staging_buffer, n_pts)?;
        let scales = ProbePhysicalScales {
            u_phys: f64::from(cfg.u_phys.max(0.05)),
            u_lb: f64::from(cfg.u_lb.max(1.0e-5)),
            rho_phys: cfg.fluid.density_kg_m3,
            speed_of_sound_ms: cfg.fluid.speed_of_sound_ms,
        };
        Ok(Self::decode_results(
            solver.step_count(),
            &layout,
            scales,
            &samples,
        ))
    }

    #[cfg(not(target_arch = "wasm32"))]
    pub fn eval_flux_plane_blocking(
        &mut self,
        solver: &Lbm3dSolver,
        plane: &FluxPlaneSpec,
    ) -> Result<FluxPlaneReading, GpuError> {
        let res = self.eval_batch_blocking(
            solver,
            &ProbeEvalRequest {
                point: None,
                rake: None,
                flux_planes: vec![plane.clone()],
            },
        )?;
        Ok(res.flux_planes.into_iter().next().unwrap_or_default())
    }
}

fn build_flux_plane_points(
    spec: &FluxPlaneSpec,
    nx: u32,
    ny: u32,
    nz: u32,
    dx_m: f64,
) -> (Vec<[f32; 4]>, [f32; 3], f64) {
    let n_raw = glam::Vec3::from_array(spec.normal);
    let normal = if n_raw.is_finite() && n_raw.length_squared() > 1.0e-8 {
        n_raw.normalize()
    } else {
        glam::Vec3::X
    };
    let ref_up = if normal.y.abs() < 0.9 {
        glam::Vec3::Y
    } else {
        glam::Vec3::X
    };
    let u_dir = normal.cross(ref_up).normalize();
    let v_dir = normal.cross(u_dir).normalize();

    let c_lat = glam::Vec3::new(
        spec.center_norm[0].clamp(0.0, 1.0) * (nx.saturating_sub(1)) as f32,
        spec.center_norm[1].clamp(0.0, 1.0) * (ny.saturating_sub(1)) as f32,
        spec.center_norm[2].clamp(0.0, 1.0) * (nz.saturating_sub(1)) as f32,
    );

    // Sample across full cross-section cell extents up to 128x128 so axis-aligned planes hit exact cell centers
    let dom = glam::Vec3::new(nx.max(1) as f32, ny.max(1) as f32, nz.max(1) as f32);
    let len_u = (u_dir.abs() * dom).length().max(4.0) * spec.span_u.clamp(0.05, 1.0);
    let len_v = (v_dir.abs() * dom).length().max(4.0) * spec.span_v.clamp(0.05, 1.0);

    let nu = (len_u.round() as usize).clamp(4, 128);
    let nv = (len_v.round() as usize).clamp(4, 128);
    let du_lb = f64::from(len_u) / (nu as f64);
    let dv_lb = f64::from(len_v) / (nv as f64);
    let da_m2 = (du_lb * dx_m) * (dv_lb * dx_m);

    let max_x = (nx.saturating_sub(1)) as f32;
    let max_y = (ny.saturating_sub(1)) as f32;
    let max_z = (nz.saturating_sub(1)) as f32;
    let mut pts = Vec::with_capacity(nu * nv);
    for iv in 0..nv {
        let sv = (((iv as f32) + 0.5) / (nv as f32) - 0.5) * len_v;
        for iu in 0..nu {
            let su = (((iu as f32) + 0.5) / (nu as f32) - 0.5) * len_u;
            let p = c_lat + u_dir * su + v_dir * sv;
            if p.x >= -0.5
                && p.x <= max_x + 0.5
                && p.y >= -0.5
                && p.y <= max_y + 0.5
                && p.z >= -0.5
                && p.z <= max_z + 0.5
            {
                pts.push([
                    p.x.clamp(0.0, max_x),
                    p.y.clamp(0.0, max_y),
                    p.z.clamp(0.0, max_z),
                    0.0,
                ]);
            }
        }
    }
    if pts.is_empty() {
        pts.push([c_lat.x, c_lat.y, c_lat.z, 0.0]);
    }
    (pts, normal.to_array(), da_m2)
}
