//! GPU BEMT Actuator Disk & 2–6 Blade Actuator Line (ALM) rotor solver (`v1.5`)
//! coupled with `Lbm3dSolver` via 2nd-order Strang-split `FieldKey::Force` injection.

use bytemuck::{Pod, Zeroable};
use galecfd_gpu::{GpuContext, GpuError};
use galecfd_lbm::lbm3d::dispatch_2d_for_wgs;
use galecfd_lbm::Lbm3dSolver;
use glam::Vec3;
use std::f64::consts::PI;
use std::sync::Arc;
use wgpu::util::DeviceExt;

const SHADER_ACTUATOR_ROTOR: &str = include_str!("../../../shaders/actuator_rotor.wgsl");

/// Actuator rotor representation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RotorModel {
    /// Azimuthally averaged BEMT Actuator Disk.
    ActuatorDisk,
    /// Discrete rotating 2–6 blade Actuator Line (ALM) resolving helical tip vortices.
    ActuatorLine,
}

/// Physical & lattice configuration for an Actuator Disk / Actuator Line rotor.
#[derive(Clone, Copy, Debug)]
pub struct ActuatorRotorConfig {
    pub model: RotorModel,
    pub num_blades: u32,
    pub center_lb: [f32; 3],
    pub axis: [f32; 3],
    pub radius_lb: f32,
    pub hub_radius_lb: f32,
    pub rpm: f64,
    pub root_chord_lb: f32,
    pub tip_chord_lb: f32,
    pub root_pitch_deg: f32,
    pub tip_pitch_deg: f32,
    /// Gaussian regularization width `[lattice cells]` (disk thickness / ALM core radius `eps`).
    pub eps_lb: f32,
    pub cl_alpha: f32,
    pub cd0: f32,
    pub force_clamp_lb: f32,
}

impl Default for ActuatorRotorConfig {
    fn default() -> Self {
        Self {
            model: RotorModel::ActuatorDisk,
            num_blades: 3,
            center_lb: [48.0, 32.0, 32.0],
            axis: [1.0, 0.0, 0.0],
            radius_lb: 14.0,
            hub_radius_lb: 2.5,
            rpm: 2400.0,
            root_chord_lb: 2.4,
            tip_chord_lb: 1.4,
            root_pitch_deg: 28.0,
            tip_pitch_deg: 14.0,
            eps_lb: 2.0,
            cl_alpha: 5.5,
            cd0: 0.018,
            force_clamp_lb: 0.008,
        }
    }
}

/// Integrated shaft & propulsive performance metrics of a rotor.
#[derive(Clone, Copy, Debug, Default)]
pub struct RotorTelemetry {
    pub thrust_lb: f64,
    pub torque_lb: f64,
    pub thrust_n: f64,
    pub torque_nm: f64,
    pub shaft_power_w: f64,
    pub advance_ratio_j: f64,
    /// Standard propeller thrust coefficient `C_T = T / (rho * n^2 * D^4)`.
    pub ct: f64,
    /// Standard propeller power coefficient `C_P = P / (rho * n^3 * D^5)`.
    pub cp: f64,
    /// Disk thrust loading `C_T_disk = T / (0.5 * rho * U^2 * A_disk)`.
    pub ct_disk: f64,
    /// Actual propulsive efficiency `eta = T * U / P = J * C_T / C_P`.
    pub eta_propulsive: f64,
    /// Froude ideal actuator-disk upper-bound efficiency `2 / (1 + sqrt(1 + C_T_disk))`.
    pub eta_froude_ideal: f64,
}

/// Froude (1889) ideal actuator-disk propulsive efficiency `eta = 2 / (1 + sqrt(1 + C_T_disk))`.
#[must_use]
pub fn froude_ideal_efficiency(ct_disk: f64) -> f64 {
    let ct = ct_disk.max(0.0);
    2.0 / (1.0 + (1.0 + ct).sqrt())
}

/// Froude momentum theory far-wake velocity `U_wake = sqrt(U_inf^2 + 2*T/(rho*A_disk))`.
#[must_use]
pub fn froude_far_wake_velocity(
    u_inf_ms: f64,
    thrust_n: f64,
    rho_kg_m3: f64,
    disk_area_m2: f64,
) -> f64 {
    let term = u_inf_ms * u_inf_ms + 2.0 * thrust_n / (rho_kg_m3 * disk_area_m2).max(1.0e-12);
    term.max(0.0).sqrt()
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
struct RotorUniformsRaw {
    nx: u32,
    ny: u32,
    nz: u32,
    n_cells: u32,
    mode: u32,
    num_blades: u32,
    _pad0: u32,
    _pad1: u32,
    center_r: [f32; 4],
    axis_rhub: [f32; 4],
    e1_omega: [f32; 4],
    e2_theta: [f32; 4],
    blade_geom: [f32; 4],
    aero_cfg: [f32; 4],
}

/// GPU BEMT Actuator Disk / Actuator Line solver writing into `FieldKey::Force`.
pub struct GpuActuatorRotor {
    gpu: GpuContext,
    dims: [u32; 3],
    config: ActuatorRotorConfig,
    omega_lb: f64,
    theta_rad: f64,
    pipeline: wgpu::ComputePipeline,
    uniform_buffer: wgpu::Buffer,
    force_buffer: Arc<wgpu::Buffer>,
    bind_group: wgpu::BindGroup,
    vram_bytes: u64,
}

impl GpuActuatorRotor {
    pub fn new(
        gpu: GpuContext,
        dims: [u32; 3],
        dt_phys_s: f64,
        config: ActuatorRotorConfig,
        macro_buffer: &Arc<wgpu::Buffer>,
        sdf_buffer: &Arc<wgpu::Buffer>,
    ) -> Result<Self, GpuError> {
        let n = (dims[0] as usize) * (dims[1] as usize) * (dims[2] as usize);
        let f_bytes = (n * 16) as u64;
        gpu.ensure_storage_binding_fits(f_bytes)?;

        let shader = gpu
            .device
            .create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("actuator_rotor.wgsl"),
                source: wgpu::ShaderSource::Wgsl(SHADER_ACTUATOR_ROTOR.into()),
            });
        let bgl = gpu
            .device
            .create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("actuator-rotor-bgl"),
                entries: &[
                    wgpu::BindGroupLayoutEntry {
                        binding: 0,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Uniform,
                            has_dynamic_offset: true,
                            min_binding_size: std::num::NonZeroU64::new(std::mem::size_of::<
                                RotorUniformsRaw,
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
                label: Some("actuator-rotor-layout"),
                bind_group_layouts: &[&bgl],
                push_constant_ranges: &[],
            });
        let pipeline = gpu
            .device
            .create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("actuator-rotor-pipeline"),
                layout: Some(&layout),
                module: &shader,
                entry_point: Some("main"),
                compilation_options: Default::default(),
                cache: None,
            });

        let omega_phys = config.rpm * (2.0 * PI / 60.0);
        let omega_lb = omega_phys * dt_phys_s.max(1.0e-12);

        // 64 dynamic uniform slots (256 B stride) allow 64 coupled rotating ALM steps per encoder
        let uniform_buffer = gpu.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("actuator-rotor-uniforms"),
            size: 64 * 256,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let force_buffer = Arc::new(gpu.device.create_buffer_init(
            &wgpu::util::BufferInitDescriptor {
                label: Some("actuator-rotor-force"),
                contents: bytemuck::cast_slice(&vec![[0.0_f32; 4]; n]),
                usage: wgpu::BufferUsages::STORAGE
                    | wgpu::BufferUsages::COPY_SRC
                    | wgpu::BufferUsages::COPY_DST,
            },
        ));
        let u_size = std::num::NonZeroU64::new(std::mem::size_of::<RotorUniformsRaw>() as u64);
        let bind_group = gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("actuator-rotor-bg"),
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
                    resource: sdf_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: force_buffer.as_entire_binding(),
                },
            ],
        });

        Ok(Self {
            gpu,
            dims,
            config,
            omega_lb,
            theta_rad: 0.0,
            pipeline,
            uniform_buffer,
            force_buffer,
            bind_group,
            vram_bytes: f_bytes + 64 * 256,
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

    fn build_uniform(&self, theta_rad: f64) -> RotorUniformsRaw {
        let axis = Vec3::from_array(self.config.axis).normalize_or_zero();
        let axis = if axis.length_squared() > 0.5 {
            axis
        } else {
            Vec3::X
        };
        let ref_v = if axis.x.abs() < 0.9 { Vec3::X } else { Vec3::Y };
        let e1 = axis.cross(ref_v).normalize();
        let e2 = axis.cross(e1).normalize();
        let n_cells = self.dims[0] * self.dims[1] * self.dims[2];
        RotorUniformsRaw {
            nx: self.dims[0],
            ny: self.dims[1],
            nz: self.dims[2],
            n_cells,
            mode: match self.config.model {
                RotorModel::ActuatorDisk => 0,
                RotorModel::ActuatorLine => 1,
            },
            num_blades: self.config.num_blades.clamp(2, 6),
            _pad0: 0,
            _pad1: 0,
            center_r: [
                self.config.center_lb[0],
                self.config.center_lb[1],
                self.config.center_lb[2],
                self.config.radius_lb,
            ],
            axis_rhub: [axis.x, axis.y, axis.z, self.config.hub_radius_lb],
            e1_omega: [e1.x, e1.y, e1.z, self.omega_lb as f32],
            e2_theta: [e2.x, e2.y, e2.z, theta_rad as f32],
            blade_geom: [
                self.config.root_chord_lb,
                self.config.tip_chord_lb,
                self.config.root_pitch_deg.to_radians(),
                self.config.tip_pitch_deg.to_radians(),
            ],
            aero_cfg: [
                self.config.eps_lb,
                self.config.cl_alpha,
                self.config.cd0,
                self.config.force_clamp_lb,
            ],
        }
    }

    /// Runs `steps` tightly coupled `(ActuatorRotor -> LBM)` iterations on GPU in batched encoders.
    pub fn step_coupled(&mut self, solver: &mut Lbm3dSolver, steps: u32) {
        if steps == 0 {
            return;
        }
        solver.prepare_coupled_uniforms();
        let n_cells = (self.dims[0] * self.dims[1] * self.dims[2]).max(1);
        let dispatch = dispatch_2d_for_wgs(n_cells.div_ceil(64));
        let u_sz = std::mem::size_of::<RotorUniformsRaw>();
        let mut remaining = steps;
        while remaining > 0 {
            let chunk = remaining.min(64);
            let mut u_bytes = vec![0_u8; (chunk as usize) * 256];
            for i in 0..chunk {
                let th = self.theta_rad + self.omega_lb * f64::from(i);
                let u = self.build_uniform(th);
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
                    label: Some("actuator-rotor-coupled"),
                });
            for i in 0..chunk {
                {
                    let mut cpass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                        label: Some("actuator-rotor-pass"),
                        timestamp_writes: None,
                    });
                    cpass.set_pipeline(&self.pipeline);
                    cpass.set_bind_group(0, &self.bind_group, &[i * 256]);
                    cpass.dispatch_workgroups(dispatch.0, dispatch.1, 1);
                }
                solver.encode_coupled_step(&mut enc);
            }
            self.gpu.queue.submit(Some(enc.finish()));
            self.theta_rad = (self.theta_rad + self.omega_lb * f64::from(chunk)) % (2.0 * PI);
            remaining -= chunk;
        }
    }

    /// Reads back the instantaneous volumetric rotor reaction force buffer and integrates
    /// shaft thrust, shaft torque, power, `C_T`, `C_P`, `eta_propulsive`, and ideal Froude efficiency.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn read_telemetry_blocking(
        &self,
        solver: &Lbm3dSolver,
    ) -> Result<RotorTelemetry, GpuError> {
        let [nx, ny, nz] = self.dims;
        let n = (nx as usize) * (ny as usize) * (nz as usize);
        let bytes = (n * 16) as u64;
        let staging = self.gpu.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("rotor-force-staging"),
            size: bytes,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut enc = self
            .gpu
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("rotor-force-copy"),
            });
        enc.copy_buffer_to_buffer(&self.force_buffer, 0, &staging, 0, bytes);
        self.gpu.queue.submit(Some(enc.finish()));
        let field: Vec<[f32; 4]> = self.gpu.read_buffer_blocking(&staging, n)?;

        let axis = Vec3::from_array(self.config.axis).normalize_or_zero();
        let axis = if axis.length_squared() > 0.5 {
            axis
        } else {
            Vec3::X
        };
        let center = Vec3::from_array(self.config.center_lb);

        let mut thrust_lb = 0.0_f64;
        let mut torque_lb = 0.0_f64;
        for z in 0..nz {
            for y in 0..ny {
                for x in 0..nx {
                    let idx = (x + nx * (y + ny * z)) as usize;
                    let f = Vec3::new(field[idx][0], field[idx][1], field[idx][2]);
                    if f.length_squared() <= 1.0e-20 {
                        continue;
                    }
                    let rel = Vec3::new(x as f32, y as f32, z as f32) - center;
                    thrust_lb += f64::from(f.dot(axis));
                    torque_lb += f64::from(rel.cross(f).dot(axis));
                }
            }
        }

        let (dx_m, _, force_scale_n) = solver.config().physical_scales();
        let thrust_n = thrust_lb * force_scale_n;
        let torque_nm = torque_lb * force_scale_n * dx_m;
        let omega_phys = self.config.rpm * (2.0 * PI / 60.0);
        let n_rps = self.config.rpm / 60.0;
        let shaft_power_w = torque_nm * omega_phys;

        let r_m = f64::from(self.config.radius_lb) * dx_m;
        let d_m = 2.0 * r_m;
        let area_m2 = PI * r_m * r_m;
        let rho = solver.config().fluid.density_kg_m3.max(1.0e-9);
        let u_inf = f64::from(solver.config().u_phys.max(1.0e-5));

        let j = if n_rps > 1.0e-9 && d_m > 1.0e-9 {
            u_inf / (n_rps * d_m)
        } else {
            0.0
        };
        let ct = thrust_n / (rho * n_rps.powi(2) * d_m.powi(4)).max(1.0e-15);
        let cp = shaft_power_w / (rho * n_rps.powi(3) * d_m.powi(5)).max(1.0e-15);
        let ct_disk = thrust_n / (0.5 * rho * u_inf * u_inf * area_m2).max(1.0e-15);
        let eta_prop = if shaft_power_w > 1.0e-9 {
            (thrust_n * u_inf) / shaft_power_w
        } else {
            0.0
        };
        let eta_froude = froude_ideal_efficiency(ct_disk);

        Ok(RotorTelemetry {
            thrust_lb,
            torque_lb,
            thrust_n,
            torque_nm,
            shaft_power_w,
            advance_ratio_j: j,
            ct,
            cp,
            ct_disk,
            eta_propulsive: eta_prop,
            eta_froude_ideal: eta_froude,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn froude_ideal_efficiency_and_wake_limits_are_exact() {
        assert!((froude_ideal_efficiency(0.0) - 1.0).abs() < 1.0e-12);
        assert!((froude_ideal_efficiency(3.0) - 2.0 / 3.0).abs() < 1.0e-12);
        let u_w = froude_far_wake_velocity(10.0, 100.0, 1.225, 0.5);
        assert!(u_w > 10.0 && u_w < 30.0);
    }
}
