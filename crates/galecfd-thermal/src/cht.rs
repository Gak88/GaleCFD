//! GPU 3D Solid Conjugate Heat Transfer (CHT) solver with automatic sub-stepping for
//! high-diffusivity stiffness (Copper–Air / Copper–Water), thin contact resistance `R_contact`,
//! volumetric solid heat generation `q_vol`, and Stefan–Boltzmann surface radiation (including vacuum).

use crate::materials::SolidMaterial;
use crate::thermo::{T_MAX_K, T_MIN_K};
use bytemuck::{Pod, Zeroable};
use galecfd_gpu::{GpuContext, GpuError};
use std::sync::Arc;
use wgpu::util::DeviceExt;

const SHADER_CHT_SOLID: &str = include_str!("../../../shaders/cht_solid.wgsl");

/// Per-cell solid property descriptor for [`ChtSolidSolver`].
#[derive(Clone, Copy, Debug, Default)]
pub struct ChtSolidCell {
    pub body_id: u32,
    pub k_s_w_m_k: f32,
    pub rho_cp_s: f32,
    pub q_vol_w_m3: f32,
    pub emissivity: f32,
    /// `0` = CHT conducting solid (or passive if `rho_cp_s == 0`), `1` = Dirichlet fixed temperature `dirichlet_t_k`.
    pub bc_type: u32,
    pub dirichlet_t_k: f32,
}

impl ChtSolidCell {
    #[must_use]
    pub fn conducting(body_id: u32, mat: &SolidMaterial, t_ref_k: f64, q_vol_w_m3: f64) -> Self {
        Self {
            body_id,
            k_s_w_m_k: mat.conductivity(t_ref_k) as f32,
            rho_cp_s: (mat.density_kg_m3 * mat.cp(t_ref_k)) as f32,
            q_vol_w_m3: q_vol_w_m3 as f32,
            emissivity: mat.emissivity as f32,
            bc_type: 0,
            dirichlet_t_k: 0.0,
        }
    }

    #[must_use]
    pub fn dirichlet_solid(body_id: u32, k_s_w_m_k: f32, temp_k: f32) -> Self {
        Self {
            body_id,
            k_s_w_m_k,
            rho_cp_s: 1.0e6,
            q_vol_w_m3: 0.0,
            emissivity: 0.0,
            bc_type: 1,
            dirichlet_t_k: temp_k,
        }
    }
}

/// Configuration for [`ChtSolidSolver`].
#[derive(Clone, Debug)]
pub struct ChtConfig {
    pub nx: u32,
    pub ny: u32,
    pub nz: u32,
    pub dx_phys_m: f64,
    pub dt_phys_s: f64,
    pub k_fluid_w_m_k: f64,
    pub t_env_k: f64,
    pub r_contact_m2_k_w: f64,
    pub enable_radiation: bool,
    pub vacuum_mode: bool,
    pub x_periodic: bool,
    pub y_periodic: bool,
    pub z_periodic: bool,
    /// Maximum automatic sub-steps per fluid time step to resolve stiff Copper/Aluminum conduction.
    pub max_substeps: u32,
}

impl Default for ChtConfig {
    fn default() -> Self {
        Self {
            nx: 64,
            ny: 32,
            nz: 32,
            dx_phys_m: 0.001,
            dt_phys_s: 1.0e-4,
            k_fluid_w_m_k: 0.0262,
            t_env_k: 300.0,
            r_contact_m2_k_w: 0.0,
            enable_radiation: true,
            vacuum_mode: false,
            x_periodic: false,
            y_periodic: false,
            z_periodic: false,
            max_substeps: 256,
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
struct ChtUniformsRaw {
    nx: u32,
    ny: u32,
    nz: u32,
    n_cells: u32,
    flags: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
    dx_phys_m: f32,
    dt_sub_s: f32,
    k_fluid_w_m_k: f32,
    t_env_k: f32,
    r_contact_m2_k_w: f32,
    _pad3: f32,
    _pad4: f32,
    _pad5: f32,
}

#[inline]
fn dispatch_2d_for_wgs(total_wgs: u32) -> (u32, u32) {
    let max_x = 65_535_u32;
    if total_wgs <= max_x {
        (total_wgs.max(1), 1)
    } else {
        let y = total_wgs.div_ceil(max_x);
        let x = total_wgs.div_ceil(y);
        (x.max(1), y.max(1))
    }
}

/// GPU 3D solid conduction & radiation CHT solver operating directly on the shared `temp_buffer`.
pub struct ChtSolidSolver {
    gpu: GpuContext,
    pub config: ChtConfig,
    substeps_per_step: u32,
    vram_bytes: u64,
    temp_shared: Arc<wgpu::Buffer>,
    _temp_scratch: wgpu::Buffer,
    _props_buffer: wgpu::Buffer,
    _meta_buffer: wgpu::Buffer,
    _uniform_buffer: wgpu::Buffer,
    pipeline: wgpu::ComputePipeline,
    bind_groups: [wgpu::BindGroup; 2],
}

impl ChtSolidSolver {
    /// Creates a CHT solver sharing `temp_buffer`, `sdf_buffer`, and `heat_flux_buffer` zero-copy.
    pub fn new(
        gpu: GpuContext,
        config: ChtConfig,
        sdf_buffer: &wgpu::Buffer,
        temp_buffer: Arc<wgpu::Buffer>,
        heat_flux_buffer: &wgpu::Buffer,
        cells: &[ChtSolidCell],
    ) -> Result<Self, GpuError> {
        let n_cells = (config.nx * config.ny * config.nz) as usize;
        assert_eq!(cells.len(), n_cells);

        let mut max_alpha = 0.0_f64;
        let mut props_raw = Vec::with_capacity(n_cells);
        let mut meta_raw = Vec::with_capacity(n_cells);
        for c in cells {
            props_raw.push([c.k_s_w_m_k, c.rho_cp_s, c.q_vol_w_m3, c.emissivity]);
            meta_raw.push([
                c.body_id,
                c.bc_type,
                c.dirichlet_t_k
                    .clamp(T_MIN_K as f32, T_MAX_K as f32)
                    .to_bits(),
                0_u32,
            ]);
            if c.bc_type == 0 && c.rho_cp_s > 0.0 && c.k_s_w_m_k > 0.0 {
                max_alpha = max_alpha.max(f64::from(c.k_s_w_m_k) / f64::from(c.rho_cp_s));
            }
        }

        // Compute automatic stable explicit sub-steps (3D FTCS stability: Fo_sub <= 0.12 < 1/6)
        let dx = config.dx_phys_m.max(1.0e-6);
        let fo_full = max_alpha * config.dt_phys_s / (dx * dx);
        let n_sub = if fo_full > 0.12 {
            ((fo_full / 0.12).ceil() as u32).clamp(2, config.max_substeps.max(2))
        } else {
            1
        };
        // Ensure even number of substeps >= 2 (or copy back if 1) so result always lands in `temp_shared`!
        let substeps_per_step = if n_sub == 1 {
            2 // 2 half-substeps -> Fo_sub <= 0.06 and zero extra copy buffer pass!
        } else if n_sub % 2 == 1 {
            n_sub + 1
        } else {
            n_sub
        };
        let dt_sub_s = config.dt_phys_s / f64::from(substeps_per_step);

        let f32_bytes = (n_cells * 4) as u64;
        let vec4_bytes = (n_cells * 16) as u64;
        gpu.ensure_storage_binding_fits(vec4_bytes)?;

        let temp_scratch = gpu.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("cht-temp-scratch"),
            size: f32_bytes,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let props_buffer = gpu
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("cht-solid-props"),
                contents: bytemuck::cast_slice(&props_raw),
                usage: wgpu::BufferUsages::STORAGE,
            });
        let meta_buffer = gpu
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("cht-solid-meta"),
                contents: bytemuck::cast_slice(&meta_raw),
                usage: wgpu::BufferUsages::STORAGE,
            });

        let mut flags = 0_u32;
        if config.z_periodic {
            flags |= 1 << 0;
        }
        if config.x_periodic {
            flags |= 1 << 1;
        }
        if config.y_periodic {
            flags |= 1 << 2;
        }
        if config.enable_radiation {
            flags |= 1 << 3;
        }
        if config.vacuum_mode {
            flags |= 1 << 4;
        }
        let u_raw = ChtUniformsRaw {
            nx: config.nx,
            ny: config.ny,
            nz: config.nz,
            n_cells: n_cells as u32,
            flags,
            _pad0: 0,
            _pad1: 0,
            _pad2: 0,
            dx_phys_m: dx as f32,
            dt_sub_s: dt_sub_s as f32,
            k_fluid_w_m_k: config.k_fluid_w_m_k as f32,
            t_env_k: config.t_env_k.clamp(T_MIN_K, T_MAX_K) as f32,
            r_contact_m2_k_w: config.r_contact_m2_k_w.max(0.0) as f32,
            _pad3: 0.0,
            _pad4: 0.0,
            _pad5: 0.0,
        };
        let uniform_buffer = gpu
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("cht-uniforms"),
                contents: bytemuck::bytes_of(&u_raw),
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            });

        let shader = gpu
            .device
            .create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("cht_solid.wgsl"),
                source: wgpu::ShaderSource::Wgsl(SHADER_CHT_SOLID.into()),
            });
        let ro = |b: u32| wgpu::BindGroupLayoutEntry {
            binding: b,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Storage { read_only: true },
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        };
        let rw = |b: u32| wgpu::BindGroupLayoutEntry {
            binding: b,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Storage { read_only: false },
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        };
        let bgl = gpu
            .device
            .create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("cht-bgl"),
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
                    ro(1),
                    rw(2),
                    ro(3),
                    ro(4),
                    ro(5),
                    rw(6),
                ],
            });
        let pl = gpu
            .device
            .create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("cht-layout"),
                bind_group_layouts: &[&bgl],
                push_constant_ranges: &[],
            });
        let pipeline = gpu
            .device
            .create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("cht-pipeline"),
                layout: Some(&pl),
                module: &shader,
                entry_point: Some("main"),
                compilation_options: Default::default(),
                cache: None,
            });

        let mk_bg = |label, tin: &wgpu::Buffer, tout: &wgpu::Buffer| {
            gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some(label),
                layout: &bgl,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: uniform_buffer.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: tin.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: tout.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: sdf_buffer.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: props_buffer.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 5,
                        resource: meta_buffer.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 6,
                        resource: heat_flux_buffer.as_entire_binding(),
                    },
                ],
            })
        };
        let bind_groups = [
            mk_bg("cht-bg-0", &temp_buffer, &temp_scratch),
            mk_bg("cht-bg-1", &temp_scratch, &temp_buffer),
        ];

        let vram_bytes = f32_bytes + 2 * vec4_bytes + 128;
        Ok(Self {
            gpu,
            config,
            substeps_per_step,
            vram_bytes,
            temp_shared: temp_buffer,
            _temp_scratch: temp_scratch,
            _props_buffer: props_buffer,
            _meta_buffer: meta_buffer,
            _uniform_buffer: uniform_buffer,
            pipeline,
            bind_groups,
        })
    }

    #[must_use]
    pub fn substeps_per_step(&self) -> u32 {
        self.substeps_per_step
    }

    #[must_use]
    pub fn vram_bytes(&self) -> u64 {
        self.vram_bytes
    }

    /// Encodes `self.substeps_per_step` (always even) CHT sub-steps so final updated temperatures
    /// always land back in `temp_shared` (zero extra copies!).
    pub fn encode_step(&self, encoder: &mut wgpu::CommandEncoder) {
        let n_cells = self.config.nx * self.config.ny * self.config.nz;
        let (wx, wy) = dispatch_2d_for_wgs(n_cells.div_ceil(64));
        let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("cht-solid-substeps"),
            timestamp_writes: None,
        });
        cpass.set_pipeline(&self.pipeline);
        for s in 0..self.substeps_per_step {
            cpass.set_bind_group(0, &self.bind_groups[(s & 1) as usize], &[]);
            cpass.dispatch_workgroups(wx, wy, 1);
        }
    }

    /// Advances standalone solid CHT / vacuum radiation for `steps` outer time steps.
    pub fn step_standalone(&self, steps: u32, sync: bool) -> Result<(), GpuError> {
        const CHUNK: u32 = 64;
        let mut rem = steps;
        while rem > 0 {
            let batch = rem.min(CHUNK);
            let mut encoder =
                self.gpu
                    .device
                    .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                        label: Some("cht-standalone-batch"),
                    });
            for _ in 0..batch {
                self.encode_step(&mut encoder);
            }
            self.gpu.queue.submit(Some(encoder.finish()));
            rem -= batch;
        }
        if sync {
            let _ = self.gpu.device.poll(wgpu::PollType::wait_indefinitely());
        }
        Ok(())
    }

    /// Shared zero-copy handle to the 3D solid/fluid temperature buffer `[K]`.
    #[must_use]
    pub fn temp_buffer_arc(&self) -> Arc<wgpu::Buffer> {
        Arc::clone(&self.temp_shared)
    }

    /// Reads the current shared 3D temperature field `[K]` back to CPU memory.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn read_temperature_field(&self) -> Result<Vec<f32>, GpuError> {
        let n = (self.config.nx * self.config.ny * self.config.nz) as usize;
        let byte_len = (n * 4) as u64;
        let staging = self.gpu.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("cht-readback-staging"),
            size: byte_len,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut encoder = self
            .gpu
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("cht-readback"),
            });
        encoder.copy_buffer_to_buffer(&self.temp_shared, 0, &staging, 0, byte_len);
        self.gpu.queue.submit(Some(encoder.finish()));

        let slice = staging.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |r| {
            let _ = tx.send(r);
        });
        let _ = self.gpu.device.poll(wgpu::PollType::wait_indefinitely());
        rx.recv()
            .map_err(|e| GpuError::BufferMap(format!("cht channel closed: {e}")))?
            .map_err(|e| GpuError::BufferMap(format!("cht map failed: {e}")))?;
        let data = slice.get_mapped_range();
        let out: Vec<f32> = bytemuck::cast_slice(&data).to_vec();
        drop(data);
        staging.unmap();
        Ok(out)
    }
}
