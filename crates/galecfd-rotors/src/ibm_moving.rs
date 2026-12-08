//! GPU Prescribed Rigid-Body Moving Solid IBM solver (`v1.5`, `shaders/moving_solid.wgsl`):
//! supports harmonic pitching airfoils (dynamic stall hysteresis), deploying flaps, and
//! arbitrary translating/rotating solid kinematics with mass-conserving fresh-fluid refill.

use bytemuck::{Pod, Zeroable};
use galecfd_gpu::{GpuContext, GpuError};
use galecfd_lbm::lbm3d::dispatch_2d_for_wgs;
use galecfd_lbm::Lbm3dSolver;
use std::sync::Arc;
use wgpu::util::DeviceExt;

const SHADER_MOVING_SOLID: &str = include_str!("../../../shaders/moving_solid.wgsl");

/// Prescribed rigid-body kinematics evaluated at integer LBM step `step`.
#[derive(Clone, Copy, Debug)]
pub enum PrescribedMotion {
    /// Static pose at angle `aoa_deg` (positive = nose-up clockwise rotation in XY).
    Static { pivot_lb: [f32; 3], aoa_deg: f64 },
    /// Harmonic pitching `aoa(t) = mean_aoa_deg + amp_aoa_deg * sin(omega_lb * t + phase_rad)`
    /// (standard dynamic stall kinematics with reduced frequency `k = omega_lb * chord / (2 * u_lb)`).
    HarmonicPitch {
        pivot_lb: [f32; 3],
        mean_aoa_deg: f64,
        amp_aoa_deg: f64,
        omega_lb: f64,
        phase_rad: f64,
    },
    /// Linear translation + rotation ramp (e.g. flap deployment / control surface deflection).
    LinearRamp {
        start_pivot_lb: [f32; 3],
        end_pivot_lb: [f32; 3],
        start_aoa_deg: f64,
        end_aoa_deg: f64,
        ramp_steps: u64,
    },
}

/// Instantaneous rigid-body pose & velocity in lattice units.
#[derive(Clone, Copy, Debug)]
pub struct RigidPose {
    pub pivot_lb: [f32; 3],
    pub vel_lb: [f32; 3],
    /// Aerodynamic angle of attack `[deg]` (positive nose-up = negative CCW `theta_z`).
    pub aoa_deg: f64,
    /// CCW angular velocity `d(theta_z)/dt = -d(aoa_rad)/dt [rad/step]`.
    pub omega_z_lb: f64,
}

impl PrescribedMotion {
    #[must_use]
    pub fn evaluate(&self, step: u64) -> RigidPose {
        match *self {
            Self::Static { pivot_lb, aoa_deg } => RigidPose {
                pivot_lb,
                vel_lb: [0.0; 3],
                aoa_deg,
                omega_z_lb: 0.0,
            },
            Self::HarmonicPitch {
                pivot_lb,
                mean_aoa_deg,
                amp_aoa_deg,
                omega_lb,
                phase_rad,
            } => {
                let arg = omega_lb * (step as f64) + phase_rad;
                let aoa_deg = mean_aoa_deg + amp_aoa_deg * arg.sin();
                let daoa_rad_dt = amp_aoa_deg.to_radians() * omega_lb * arg.cos();
                RigidPose {
                    pivot_lb,
                    vel_lb: [0.0; 3],
                    aoa_deg,
                    omega_z_lb: -daoa_rad_dt,
                }
            }
            Self::LinearRamp {
                start_pivot_lb,
                end_pivot_lb,
                start_aoa_deg,
                end_aoa_deg,
                ramp_steps,
            } => {
                let denom = ramp_steps.max(1) as f64;
                let t = ((step as f64) / denom).clamp(0.0, 1.0);
                let active = step < ramp_steps;
                let pivot_lb = [
                    start_pivot_lb[0] + ((end_pivot_lb[0] - start_pivot_lb[0]) as f64 * t) as f32,
                    start_pivot_lb[1] + ((end_pivot_lb[1] - start_pivot_lb[1]) as f64 * t) as f32,
                    start_pivot_lb[2] + ((end_pivot_lb[2] - start_pivot_lb[2]) as f64 * t) as f32,
                ];
                let vel_lb = if active {
                    [
                        ((end_pivot_lb[0] - start_pivot_lb[0]) as f64 / denom) as f32,
                        ((end_pivot_lb[1] - start_pivot_lb[1]) as f64 / denom) as f32,
                        ((end_pivot_lb[2] - start_pivot_lb[2]) as f64 / denom) as f32,
                    ]
                } else {
                    [0.0; 3]
                };
                let aoa_deg = start_aoa_deg + (end_aoa_deg - start_aoa_deg) * t;
                let omega_z_lb = if active {
                    -((end_aoa_deg - start_aoa_deg).to_radians() / denom)
                } else {
                    0.0
                };
                RigidPose {
                    pivot_lb,
                    vel_lb,
                    aoa_deg,
                    omega_z_lb,
                }
            }
        }
    }
}

/// Configuration for [`GpuMovingSolidSolver`].
#[derive(Clone, Copy, Debug)]
pub struct MovingSolidConfig {
    pub global_dims: [u32; 3],
    pub local_dims: [u32; 3],
    pub local_pivot_lb: [f32; 3],
    pub bounding_radius_lb: f32,
    pub smooth_width_lb: f32,
    pub forcing_relax: f32,
    pub force_clamp_lb: f32,
    pub motion: PrescribedMotion,
}

/// Instantaneous hydrodynamic forces & pitching moment on the moving body.
#[derive(Clone, Copy, Debug, Default)]
pub struct MovingBodyForceSample {
    pub step: u64,
    pub aoa_deg: f64,
    pub fx_lb: f64,
    pub fy_lb: f64,
    pub mz_lb: f64,
    pub cd: f64,
    pub cl: f64,
    pub cm_z: f64,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
struct MovingSolidUniformsRaw {
    nx: u32,
    ny: u32,
    nz: u32,
    n_cells: u32,
    local_nx: u32,
    local_ny: u32,
    local_nz: u32,
    _pad0: u32,
    pivot_rbnd: [f32; 4],
    local_pivot_w: [f32; 4],
    vel_omega: [f32; 4],
    rot_ibm: [f32; 4],
}

/// GPU Prescribed Moving-Solid IBM solver coupled into `Lbm3dSolver` via `FieldKey::Force`.
pub struct GpuMovingSolidSolver {
    gpu: GpuContext,
    config: MovingSolidConfig,
    step_count: u64,
    pipeline: wgpu::ComputePipeline,
    uniform_buffer: wgpu::Buffer,
    _local_sdf_buffer: wgpu::Buffer,
    force_buffer: Arc<wgpu::Buffer>,
    bind_group: wgpu::BindGroup,
    vram_bytes: u64,
}

impl GpuMovingSolidSolver {
    pub fn new(
        gpu: GpuContext,
        config: MovingSolidConfig,
        body_local_sdf: &[f32],
        macro_buffer: &Arc<wgpu::Buffer>,
    ) -> Result<Self, GpuError> {
        let n_glob = (config.global_dims[0] as usize)
            * (config.global_dims[1] as usize)
            * (config.global_dims[2] as usize);
        let n_loc = (config.local_dims[0] as usize)
            * (config.local_dims[1] as usize)
            * (config.local_dims[2] as usize);
        if body_local_sdf.len() != n_loc {
            return Err(GpuError::Validation(format!(
                "body_local_sdf len {} != local_dims product {n_loc}",
                body_local_sdf.len()
            )));
        }
        let f_bytes = (n_glob * 16) as u64;
        let loc_bytes = (n_loc * 4) as u64;
        gpu.ensure_storage_binding_fits(f_bytes)?;
        gpu.ensure_storage_binding_fits(loc_bytes)?;

        let shader = gpu
            .device
            .create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("moving_solid.wgsl"),
                source: wgpu::ShaderSource::Wgsl(SHADER_MOVING_SOLID.into()),
            });
        let bgl = gpu
            .device
            .create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("moving-solid-bgl"),
                entries: &[
                    wgpu::BindGroupLayoutEntry {
                        binding: 0,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Uniform,
                            has_dynamic_offset: true,
                            min_binding_size: std::num::NonZeroU64::new(std::mem::size_of::<
                                MovingSolidUniformsRaw,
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
                label: Some("moving-solid-layout"),
                bind_group_layouts: &[&bgl],
                push_constant_ranges: &[],
            });
        let pipeline = gpu
            .device
            .create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("moving-solid-pipeline"),
                layout: Some(&layout),
                module: &shader,
                entry_point: Some("main"),
                compilation_options: Default::default(),
                cache: None,
            });

        let uniform_buffer = gpu.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("moving-solid-uniforms"),
            size: 64 * 256,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let local_sdf_buffer = gpu
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("moving-solid-local-sdf"),
                contents: bytemuck::cast_slice(body_local_sdf),
                usage: wgpu::BufferUsages::STORAGE,
            });
        let force_buffer = Arc::new(gpu.device.create_buffer_init(
            &wgpu::util::BufferInitDescriptor {
                label: Some("moving-solid-force"),
                contents: bytemuck::cast_slice(&vec![[0.0_f32; 4]; n_glob]),
                usage: wgpu::BufferUsages::STORAGE
                    | wgpu::BufferUsages::COPY_SRC
                    | wgpu::BufferUsages::COPY_DST,
            },
        ));
        let u_size =
            std::num::NonZeroU64::new(std::mem::size_of::<MovingSolidUniformsRaw>() as u64);
        let bind_group = gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("moving-solid-bg"),
            layout: &bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                        buffer: &uniform_buffer,
                        offset: 0,
                        size: u_size,
                    }),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: macro_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: local_sdf_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: force_buffer.as_entire_binding(),
                },
            ],
        });

        Ok(Self {
            gpu,
            config,
            step_count: 0,
            pipeline,
            uniform_buffer,
            _local_sdf_buffer: local_sdf_buffer,
            force_buffer,
            bind_group,
            vram_bytes: f_bytes + loc_bytes + 64 * 256,
        })
    }

    #[must_use]
    pub fn force_buffer_arc(&self) -> Arc<wgpu::Buffer> {
        Arc::clone(&self.force_buffer)
    }

    #[must_use]
    pub fn vram_bytes(&self) -> u64 {
        self.vram_bytes
    }

    #[must_use]
    pub fn current_pose(&self) -> RigidPose {
        self.config.motion.evaluate(self.step_count)
    }

    fn build_uniform(&self, step: u64) -> MovingSolidUniformsRaw {
        let pose = self.config.motion.evaluate(step);
        // Positive nose-up AoA corresponds to clockwise rotation theta_z = -aoa_rad
        let theta_z = -pose.aoa_deg.to_radians();
        let (s, c) = theta_z.sin_cos();
        let [nx, ny, nz] = self.config.global_dims;
        MovingSolidUniformsRaw {
            nx,
            ny,
            nz,
            n_cells: nx * ny * nz,
            local_nx: self.config.local_dims[0],
            local_ny: self.config.local_dims[1],
            local_nz: self.config.local_dims[2],
            _pad0: 0,
            pivot_rbnd: [
                pose.pivot_lb[0],
                pose.pivot_lb[1],
                pose.pivot_lb[2],
                self.config.bounding_radius_lb,
            ],
            local_pivot_w: [
                self.config.local_pivot_lb[0],
                self.config.local_pivot_lb[1],
                self.config.local_pivot_lb[2],
                self.config.smooth_width_lb,
            ],
            vel_omega: [
                pose.vel_lb[0],
                pose.vel_lb[1],
                pose.vel_lb[2],
                pose.omega_z_lb as f32,
            ],
            rot_ibm: [
                c as f32,
                s as f32,
                self.config.forcing_relax,
                self.config.force_clamp_lb,
            ],
        }
    }

    /// Runs `steps` coupled moving-body IBM + LBM steps in batched command encoders.
    pub fn step_coupled(&mut self, solver: &mut Lbm3dSolver, steps: u32) {
        if steps == 0 {
            return;
        }
        solver.prepare_coupled_uniforms();
        let [nx, ny, nz] = self.config.global_dims;
        let dispatch = dispatch_2d_for_wgs((nx * ny * nz).max(1).div_ceil(64));
        let u_sz = std::mem::size_of::<MovingSolidUniformsRaw>();
        let mut remaining = steps;
        while remaining > 0 {
            let chunk = remaining.min(64);
            let mut u_bytes = vec![0_u8; (chunk as usize) * 256];
            for i in 0..chunk {
                let u = self.build_uniform(self.step_count + u64::from(i));
                let off = (i as usize) * 256;
                u_bytes[off..off + u_sz].copy_from_slice(bytemuck::bytes_of(&u));
            }
            self.gpu
                .queue
                .write_buffer(&self.uniform_buffer, 0, &u_bytes);

            let mut enc = self
                .gpu
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("moving-solid-coupled"),
                });
            for i in 0..chunk {
                {
                    let mut cpass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                        label: Some("moving-solid-pass"),
                        timestamp_writes: None,
                    });
                    cpass.set_pipeline(&self.pipeline);
                    cpass.set_bind_group(0, &self.bind_group, &[i * 256]);
                    cpass.dispatch_workgroups(dispatch.0, dispatch.1, 1);
                }
                solver.encode_coupled_step(&mut enc);
            }
            self.gpu.queue.submit(Some(enc.finish()));
            self.step_count += u64::from(chunk);
            remaining -= chunk;
        }
    }

    /// Reads back instantaneous hydrodynamic force & pitching moment on the moving body
    /// (`F_body = -sum f_IBM`, `Mz_body = -sum ((r - pivot) x f_IBM)_z`).
    #[cfg(not(target_arch = "wasm32"))]
    pub fn read_body_force_blocking(
        &self,
        solver: &Lbm3dSolver,
    ) -> Result<MovingBodyForceSample, GpuError> {
        let [nx, ny, nz] = self.config.global_dims;
        let n = (nx as usize) * (ny as usize) * (nz as usize);
        let bytes = (n * 16) as u64;
        let staging = self.gpu.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("moving-solid-force-staging"),
            size: bytes,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut enc = self
            .gpu
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("moving-solid-force-copy"),
            });
        enc.copy_buffer_to_buffer(&self.force_buffer, 0, &staging, 0, bytes);
        self.gpu.queue.submit(Some(enc.finish()));
        let field: Vec<[f32; 4]> = self.gpu.read_buffer_blocking(&staging, n)?;

        let pose = self.current_pose();
        let px = f64::from(pose.pivot_lb[0]);
        let py = f64::from(pose.pivot_lb[1]);
        let mut fx_lb = 0.0_f64;
        let mut fy_lb = 0.0_f64;
        let mut mz_lb = 0.0_f64;
        for z in 0..nz {
            for y in 0..ny {
                let ry = f64::from(y) - py;
                for x in 0..nx {
                    let idx = (x + nx * (y + ny * z)) as usize;
                    let f = field[idx];
                    if f[0] == 0.0 && f[1] == 0.0 {
                        continue;
                    }
                    let bfx = -f64::from(f[0]);
                    let bfy = -f64::from(f[1]);
                    let rx = f64::from(x) - px;
                    fx_lb += bfx;
                    fy_lb += bfy;
                    mz_lb += rx * bfy - ry * bfx;
                }
            }
        }
        let u_lb = f64::from(solver.config().u_lb.max(1.0e-5));
        let a_ref = solver.config().active_area_lb().max(1.0);
        let l_ref = f64::from(solver.config().char_length_lb.max(1.0));
        let q_dyn = 0.5 * u_lb * u_lb * a_ref;

        Ok(MovingBodyForceSample {
            step: self.step_count,
            aoa_deg: pose.aoa_deg,
            fx_lb,
            fy_lb,
            mz_lb,
            cd: fx_lb / q_dyn,
            cl: fy_lb / q_dyn,
            cm_z: mz_lb / (q_dyn * l_ref),
        })
    }
}

/// Computes signed hysteresis loop area `oint Cl d(alpha_rad)` over a closed pitching cycle
/// using the shoelace formula (`> 0` for standard dynamic-stall counterclockwise loop where
/// upstroke lift exceeds downstroke lift).
#[must_use]
pub fn dynamic_stall_loop_area(samples: &[MovingBodyForceSample]) -> f64 {
    if samples.len() < 4 {
        return 0.0;
    }
    let mut area = 0.0_f64;
    for i in 0..samples.len() {
        let a = samples[i];
        let b = samples[(i + 1) % samples.len()];
        let da = (b.aoa_deg - a.aoa_deg).to_radians();
        area += 0.5 * (a.cl + b.cl) * da;
    }
    area
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn harmonic_kinematics_and_hysteresis_loop_sign_are_exact() {
        let mot = PrescribedMotion::HarmonicPitch {
            pivot_lb: [50.0, 48.0, 4.0],
            mean_aoa_deg: 8.0,
            amp_aoa_deg: 8.0,
            omega_lb: 0.01,
            phase_rad: 0.0,
        };
        let p0 = mot.evaluate(0);
        assert!((p0.aoa_deg - 8.0).abs() < 1.0e-9);
        // Increasing AoA -> clockwise -> negative CCW omega_z
        assert!(p0.omega_z_lb < 0.0);

        // Synthetic loop with higher Cl on upstroke (d_aoa > 0) than downstroke (d_aoa < 0) => positive area
        let pts = [
            MovingBodyForceSample {
                aoa_deg: 0.0,
                cl: 0.0,
                ..Default::default()
            },
            MovingBodyForceSample {
                aoa_deg: 8.0,
                cl: 1.0,
                ..Default::default()
            },
            MovingBodyForceSample {
                aoa_deg: 16.0,
                cl: 1.2,
                ..Default::default()
            },
            MovingBodyForceSample {
                aoa_deg: 8.0,
                cl: 0.5,
                ..Default::default()
            },
        ];
        assert!(dynamic_stall_loop_area(&pts) > 0.05);
    }
}
