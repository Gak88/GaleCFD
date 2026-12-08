//! GPU Rotating Wall (Magnus / spinning wheels), Multiple Reference Frames (MRF Coriolis +
//! centrifugal), and Unsteady GPU Sliding Mesh (3D rotating impeller SDF + conservative IBM).

use bytemuck::{Pod, Zeroable};
use galecfd_gpu::{GpuContext, GpuError};
use galecfd_lbm::lbm3d::dispatch_2d_for_wgs;
use galecfd_lbm::Lbm3dSolver;
use std::f64::consts::PI;
use std::sync::Arc;
use wgpu::util::DeviceExt;

const SHADER_MRF: &str = include_str!("../../../shaders/mrf_lbm.wgsl");
const SHADER_SLIDING: &str = include_str!("../../../shaders/sliding_interp.wgsl");

/// Operating mode for [`GpuMrfSolver`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MrfMode {
    /// Stationary cylindrical rotor subdomain applying `-rho * (2*omega x u + omega x (omega x r))`.
    MultipleReferenceFrame,
    /// Rotating solid boundary enforcing `u_w = omega x (r - r0)` (Magnus cylinder, car wheels, spinner).
    RotatingWall,
}

/// Configuration for MRF volume or Rotating Wall boundary forcing.
#[derive(Clone, Copy, Debug)]
pub struct MrfConfig {
    pub mode: MrfMode,
    pub center_lb: [f32; 3],
    pub radius_lb: f32,
    /// Angular velocity vector `[rad/step]` in lattice units.
    pub omega_lb: [f32; 3],
    /// Axial half-length `[lattice cells]` (`<= 0.0` spans entire domain along rotation axis).
    pub half_length_lb: f32,
    pub shell_width_lb: f32,
    pub forcing_relax: f32,
    pub force_clamp_lb: f32,
}

impl Default for MrfConfig {
    fn default() -> Self {
        Self {
            mode: MrfMode::MultipleReferenceFrame,
            center_lb: [48.0, 32.0, 32.0],
            radius_lb: 16.0,
            omega_lb: [0.0, 0.0, 0.005],
            half_length_lb: -1.0,
            shell_width_lb: 1.5,
            forcing_relax: 0.9,
            force_clamp_lb: 0.05,
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
struct MrfUniformsRaw {
    nx: u32,
    ny: u32,
    nz: u32,
    n_cells: u32,
    mode: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
    center_r: [f32; 4],
    omega_hlen: [f32; 4],
    params: [f32; 4],
}

/// GPU MRF / Rotating Wall solver writing directly into `FieldKey::Force`.
pub struct GpuMrfSolver {
    gpu: GpuContext,
    dims: [u32; 3],
    config: MrfConfig,
    pipeline: wgpu::ComputePipeline,
    uniform_buffer: wgpu::Buffer,
    force_buffer: Arc<wgpu::Buffer>,
    bind_group: wgpu::BindGroup,
    vram_bytes: u64,
}

impl GpuMrfSolver {
    pub fn new(
        gpu: GpuContext,
        dims: [u32; 3],
        config: MrfConfig,
        macro_buffer: &Arc<wgpu::Buffer>,
        sdf_buffer: &Arc<wgpu::Buffer>,
    ) -> Result<Self, GpuError> {
        let n = (dims[0] as usize) * (dims[1] as usize) * (dims[2] as usize);
        let f_bytes = (n * 16) as u64;
        gpu.ensure_storage_binding_fits(f_bytes)?;

        let shader = gpu
            .device
            .create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("mrf_lbm.wgsl"),
                source: wgpu::ShaderSource::Wgsl(SHADER_MRF.into()),
            });
        let bgl = gpu
            .device
            .create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("mrf-bgl"),
                entries: &[
                    wgpu::BindGroupLayoutEntry {
                        binding: 0,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Uniform,
                            has_dynamic_offset: false,
                            min_binding_size: std::num::NonZeroU64::new(std::mem::size_of::<
                                MrfUniformsRaw,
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
                label: Some("mrf-layout"),
                bind_group_layouts: &[&bgl],
                push_constant_ranges: &[],
            });
        let pipeline = gpu
            .device
            .create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("mrf-pipeline"),
                layout: Some(&layout),
                module: &shader,
                entry_point: Some("main"),
                compilation_options: Default::default(),
                cache: None,
            });

        let u_raw = Self::build_uniform(dims, &config);
        let uniform_buffer = gpu
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("mrf-uniforms"),
                contents: bytemuck::bytes_of(&u_raw),
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            });
        let force_buffer = Arc::new(gpu.device.create_buffer_init(
            &wgpu::util::BufferInitDescriptor {
                label: Some("mrf-force"),
                contents: bytemuck::cast_slice(&vec![[0.0_f32; 4]; n]),
                usage: wgpu::BufferUsages::STORAGE
                    | wgpu::BufferUsages::COPY_SRC
                    | wgpu::BufferUsages::COPY_DST,
            },
        ));
        let bind_group = gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("mrf-bg"),
            layout: &bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: uniform_buffer.as_entire_binding(),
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
            pipeline,
            uniform_buffer,
            force_buffer,
            bind_group,
            vram_bytes: f_bytes + std::mem::size_of::<MrfUniformsRaw>() as u64,
        })
    }

    fn build_uniform(dims: [u32; 3], cfg: &MrfConfig) -> MrfUniformsRaw {
        MrfUniformsRaw {
            nx: dims[0],
            ny: dims[1],
            nz: dims[2],
            n_cells: dims[0] * dims[1] * dims[2],
            mode: match cfg.mode {
                MrfMode::MultipleReferenceFrame => 0,
                MrfMode::RotatingWall => 1,
            },
            _pad0: 0,
            _pad1: 0,
            _pad2: 0,
            center_r: [
                cfg.center_lb[0],
                cfg.center_lb[1],
                cfg.center_lb[2],
                cfg.radius_lb,
            ],
            omega_hlen: [
                cfg.omega_lb[0],
                cfg.omega_lb[1],
                cfg.omega_lb[2],
                cfg.half_length_lb,
            ],
            params: [
                cfg.shell_width_lb,
                cfg.forcing_relax,
                cfg.force_clamp_lb,
                0.0,
            ],
        }
    }

    pub fn set_omega_lb(&mut self, omega_lb: [f32; 3]) {
        self.config.omega_lb = omega_lb;
        let u_raw = Self::build_uniform(self.dims, &self.config);
        self.gpu
            .queue
            .write_buffer(&self.uniform_buffer, 0, bytemuck::bytes_of(&u_raw));
    }

    #[must_use]
    pub fn force_buffer_arc(&self) -> Arc<wgpu::Buffer> {
        Arc::clone(&self.force_buffer)
    }

    #[must_use]
    pub fn vram_bytes(&self) -> u64 {
        self.vram_bytes
    }

    /// Runs `steps` tightly coupled `(MRF/RotatingWall -> LBM)` iterations in batched command encoders.
    pub fn step_coupled(&self, solver: &mut Lbm3dSolver, steps: u32) {
        if steps == 0 {
            return;
        }
        solver.prepare_coupled_uniforms();
        let n_cells = (self.dims[0] * self.dims[1] * self.dims[2]).max(1);
        let dispatch = dispatch_2d_for_wgs(n_cells.div_ceil(64));
        let mut remaining = steps;
        while remaining > 0 {
            let chunk = remaining.min(64);
            let mut enc = self
                .gpu
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("mrf-coupled"),
                });
            for _ in 0..chunk {
                {
                    let mut cpass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                        label: Some("mrf-pass"),
                        timestamp_writes: None,
                    });
                    cpass.set_pipeline(&self.pipeline);
                    cpass.set_bind_group(0, &self.bind_group, &[]);
                    cpass.dispatch_workgroups(dispatch.0, dispatch.1, 1);
                }
                solver.encode_coupled_step(&mut enc);
            }
            self.gpu.queue.submit(Some(enc.finish()));
            remaining -= chunk;
        }
    }

    /// Integrates exact Newton-3rd-law hydrodynamic force on the rotating solid (`F_body = -sum f_IBM`)
    /// in lattice units `[Fx_lb, Fy_lb, Fz_lb]`.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn read_body_force_lb_blocking(&self) -> Result<[f64; 3], GpuError> {
        let n = (self.dims[0] as usize) * (self.dims[1] as usize) * (self.dims[2] as usize);
        let bytes = (n * 16) as u64;
        let staging = self.gpu.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("mrf-force-staging"),
            size: bytes,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut enc = self
            .gpu
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("mrf-force-copy"),
            });
        enc.copy_buffer_to_buffer(&self.force_buffer, 0, &staging, 0, bytes);
        self.gpu.queue.submit(Some(enc.finish()));
        let field: Vec<[f32; 4]> = self.gpu.read_buffer_blocking(&staging, n)?;
        let mut sum = [0.0_f64; 3];
        for f in &field {
            sum[0] -= f64::from(f[0]);
            sum[1] -= f64::from(f[1]);
            sum[2] -= f64::from(f[2]);
        }
        Ok(sum)
    }
}

/// Configuration for GPU Unsteady Sliding Mesh rotating a 3D impeller SDF around `+X`.
#[derive(Clone, Copy, Debug)]
pub struct SlidingMeshConfig {
    pub global_dims: [u32; 3],
    pub local_dims: [u32; 3],
    pub global_center_lb: [f32; 3],
    pub local_center_lb: [f32; 3],
    pub r_slide_lb: f32,
    pub axial_half_len_lb: f32,
    /// Rotation rate around `+X` in `[rad/step]` (lattice units).
    pub omega_x_lb: f64,
    pub smooth_width_lb: f32,
    pub forcing_relax: f32,
    pub force_clamp_lb: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
struct SlidingUniformsRaw {
    nx: u32,
    ny: u32,
    nz: u32,
    n_cells: u32,
    local_nx: u32,
    local_ny: u32,
    local_nz: u32,
    _pad0: u32,
    center_rslide: [f32; 4],
    local_center_hlen: [f32; 4],
    rot_params: [f32; 4],
    ibm_params: [f32; 4],
}

/// GPU Unsteady Sliding Mesh solver rotating a 3D impeller SDF directly on GPU every step.
pub struct GpuSlidingMeshSolver {
    gpu: GpuContext,
    config: SlidingMeshConfig,
    theta_rad: f64,
    pipeline: wgpu::ComputePipeline,
    uniform_buffer: wgpu::Buffer,
    _local_sdf_buffer: wgpu::Buffer,
    force_buffer: Arc<wgpu::Buffer>,
    bind_group: wgpu::BindGroup,
    vram_bytes: u64,
}

impl GpuSlidingMeshSolver {
    pub fn new(
        gpu: GpuContext,
        config: SlidingMeshConfig,
        rotor_local_sdf: &[f32],
        macro_buffer: &Arc<wgpu::Buffer>,
    ) -> Result<Self, GpuError> {
        let n_glob = (config.global_dims[0] as usize)
            * (config.global_dims[1] as usize)
            * (config.global_dims[2] as usize);
        let n_loc = (config.local_dims[0] as usize)
            * (config.local_dims[1] as usize)
            * (config.local_dims[2] as usize);
        if rotor_local_sdf.len() != n_loc {
            return Err(GpuError::Validation(format!(
                "rotor_local_sdf len {} != local_dims product {n_loc}",
                rotor_local_sdf.len()
            )));
        }
        let f_bytes = (n_glob * 16) as u64;
        let loc_bytes = (n_loc * 4) as u64;
        gpu.ensure_storage_binding_fits(f_bytes)?;
        gpu.ensure_storage_binding_fits(loc_bytes)?;

        let shader = gpu
            .device
            .create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("sliding_interp.wgsl"),
                source: wgpu::ShaderSource::Wgsl(SHADER_SLIDING.into()),
            });
        let bgl = gpu
            .device
            .create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("sliding-mesh-bgl"),
                entries: &[
                    wgpu::BindGroupLayoutEntry {
                        binding: 0,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Uniform,
                            has_dynamic_offset: true,
                            min_binding_size: std::num::NonZeroU64::new(std::mem::size_of::<
                                SlidingUniformsRaw,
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
                label: Some("sliding-mesh-layout"),
                bind_group_layouts: &[&bgl],
                push_constant_ranges: &[],
            });
        let pipeline = gpu
            .device
            .create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("sliding-mesh-pipeline"),
                layout: Some(&layout),
                module: &shader,
                entry_point: Some("main"),
                compilation_options: Default::default(),
                cache: None,
            });

        let uniform_buffer = gpu.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("sliding-mesh-uniforms"),
            size: 64 * 256,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let local_sdf_buffer = gpu
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("sliding-mesh-local-sdf"),
                contents: bytemuck::cast_slice(rotor_local_sdf),
                usage: wgpu::BufferUsages::STORAGE,
            });
        let force_buffer = Arc::new(gpu.device.create_buffer_init(
            &wgpu::util::BufferInitDescriptor {
                label: Some("sliding-mesh-force"),
                contents: bytemuck::cast_slice(&vec![[0.0_f32; 4]; n_glob]),
                usage: wgpu::BufferUsages::STORAGE
                    | wgpu::BufferUsages::COPY_SRC
                    | wgpu::BufferUsages::COPY_DST,
            },
        ));
        let u_size = std::num::NonZeroU64::new(std::mem::size_of::<SlidingUniformsRaw>() as u64);
        let bind_group = gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("sliding-mesh-bg"),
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
            theta_rad: 0.0,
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
    pub fn theta_rad(&self) -> f64 {
        self.theta_rad
    }

    #[must_use]
    pub fn vram_bytes(&self) -> u64 {
        self.vram_bytes
    }

    fn build_uniform(&self, theta: f64) -> SlidingUniformsRaw {
        let (s, c) = theta.sin_cos();
        let [nx, ny, nz] = self.config.global_dims;
        SlidingUniformsRaw {
            nx,
            ny,
            nz,
            n_cells: nx * ny * nz,
            local_nx: self.config.local_dims[0],
            local_ny: self.config.local_dims[1],
            local_nz: self.config.local_dims[2],
            _pad0: 0,
            center_rslide: [
                self.config.global_center_lb[0],
                self.config.global_center_lb[1],
                self.config.global_center_lb[2],
                self.config.r_slide_lb,
            ],
            local_center_hlen: [
                self.config.local_center_lb[0],
                self.config.local_center_lb[1],
                self.config.local_center_lb[2],
                self.config.axial_half_len_lb,
            ],
            rot_params: [
                c as f32,
                s as f32,
                self.config.omega_x_lb as f32,
                self.config.smooth_width_lb,
            ],
            ibm_params: [
                self.config.forcing_relax,
                self.config.force_clamp_lb,
                0.0,
                0.0,
            ],
        }
    }

    /// Runs `steps` unsteady GPU rotating-impeller steps coupled to `solver`.
    pub fn step_coupled(&mut self, solver: &mut Lbm3dSolver, steps: u32) {
        if steps == 0 {
            return;
        }
        solver.prepare_coupled_uniforms();
        let [nx, ny, nz] = self.config.global_dims;
        let dispatch = dispatch_2d_for_wgs((nx * ny * nz).max(1).div_ceil(64));
        let u_sz = std::mem::size_of::<SlidingUniformsRaw>();
        let mut remaining = steps;
        while remaining > 0 {
            let chunk = remaining.min(64);
            let mut u_bytes = vec![0_u8; (chunk as usize) * 256];
            for i in 0..chunk {
                let th = self.theta_rad + self.config.omega_x_lb * f64::from(i);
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
                    label: Some("sliding-mesh-coupled"),
                });
            for i in 0..chunk {
                {
                    let mut cpass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                        label: Some("sliding-mesh-pass"),
                        timestamp_writes: None,
                    });
                    cpass.set_pipeline(&self.pipeline);
                    cpass.set_bind_group(0, &self.bind_group, &[i * 256]);
                    cpass.dispatch_workgroups(dispatch.0, dispatch.1, 1);
                }
                solver.encode_coupled_step(&mut enc);
            }
            self.gpu.queue.submit(Some(enc.finish()));
            self.theta_rad =
                (self.theta_rad + self.config.omega_x_lb * f64::from(chunk)) % (2.0 * PI);
            remaining -= chunk;
        }
    }
}
