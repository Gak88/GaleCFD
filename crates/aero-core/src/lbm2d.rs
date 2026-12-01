//! 2D D2Q9 Lattice Boltzmann solver (interactive & headless Kármán vortex lab).

use crate::gpu::{GpuContext, GpuError};
use crate::lattice::{d2q9_feq, physical_to_lattice_viscosity};
use bytemuck::{Pod, Zeroable};
use web_time::Instant;
use wgpu::util::DeviceExt;

const SHADER_D2Q9: &str = include_str!("../../../shaders/lbm_d2q9.wgsl");

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
struct Lbm2dUniforms {
    nx: u32,
    ny: u32,
    step: u32,
    ramp_steps: u32,
    u_lb: f32,
    tau: f32,
    _pad0: f32,
    _pad1: f32,
}

#[derive(Clone, Debug)]
pub struct Lbm2dConfig {
    pub nx: u32,
    pub ny: u32,
    pub u_lb: f32,
    pub reynolds: f32,
    pub cylinder_radius: f32,
    pub ramp_steps: u32,
}

impl Default for Lbm2dConfig {
    fn default() -> Self {
        Self {
            nx: 512,
            ny: 160,
            u_lb: 0.12,
            reynolds: 160.0,
            cylinder_radius: 7.0,
            ramp_steps: 150,
        }
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub struct Lbm2dStats {
    pub step: u64,
    pub mlups: f64,
    pub total_mass: f64,
    pub mass_drift_pct: f64,
    pub bad_cells: usize,
    pub vram_bytes: u64,
}

pub struct Lbm2dSolver {
    gpu: GpuContext,
    config: Lbm2dConfig,
    step_count: u64,
    ping_pong: bool,
    initial_mass: f64,
    vram_bytes: u64,
    last_mlups: f64,

    f_buffers: [wgpu::Buffer; 2],
    solid_buffer: wgpu::Buffer,
    macro_buffer: wgpu::Buffer,
    uniform_buffer: wgpu::Buffer,
    #[cfg_attr(target_arch = "wasm32", allow(dead_code))]
    staging_macro: wgpu::Buffer,

    solid_cpu: Vec<u32>,
    custom_solid_mask: Option<Vec<u32>>,
    step_pipeline: wgpu::ComputePipeline,
    outlet_pipeline: wgpu::ComputePipeline,
    bind_groups: [wgpu::BindGroup; 2],
}

impl Lbm2dSolver {
    pub fn new(gpu: GpuContext, config: Lbm2dConfig) -> Result<Self, GpuError> {
        if config.nx < 16 || config.ny < 16 {
            return Err(GpuError::Validation(format!(
                "2D grid too small ({}x{}), minimum is 16x16",
                config.nx, config.ny
            )));
        }
        if !config.u_lb.is_finite()
            || config.u_lb <= 0.0
            || !config.reynolds.is_finite()
            || config.reynolds <= 0.0
            || !config.cylinder_radius.is_finite()
        {
            return Err(GpuError::Validation(
                "2D solver parameters (u_lb, reynolds, cylinder_radius) must be positive finite numbers"
                    .to_string(),
            ));
        }

        let n = (config.nx as usize)
            .checked_mul(config.ny as usize)
            .ok_or_else(|| GpuError::Validation("2D grid cell count overflow".to_string()))?;
        let f_bytes = (9_usize)
            .checked_mul(n)
            .and_then(|v| v.checked_mul(std::mem::size_of::<f32>()))
            .ok_or_else(|| {
                GpuError::Validation("2D distribution buffer size overflow".to_string())
            })? as u64;
        let solid_bytes = (n * std::mem::size_of::<u32>()) as u64;
        let macro_bytes = (n * std::mem::size_of::<[f32; 4]>()) as u64;
        gpu.ensure_storage_binding_fits(f_bytes)?;
        gpu.ensure_storage_binding_fits(macro_bytes)?;

        let mut f_init = vec![0.0_f32; 9 * n];
        let mut macro_init = vec![[0.0_f32; 4]; n];
        let mut solid_cpu = vec![0_u32; n];
        let fluid_count =
            Self::populate_initial_state(&config, &mut solid_cpu, &mut f_init, &mut macro_init);
        let initial_mass = fluid_count as f64;

        let f_a = gpu
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("d2q9-f-a"),
                contents: bytemuck::cast_slice(&f_init),
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            });
        let f_b = gpu
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("d2q9-f-b"),
                contents: bytemuck::cast_slice(&f_init),
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            });
        let solid_buffer = gpu
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("d2q9-solid"),
                contents: bytemuck::cast_slice(&solid_cpu),
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            });
        let macro_buffer = gpu
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("d2q9-macro"),
                contents: bytemuck::cast_slice(&macro_init),
                usage: wgpu::BufferUsages::STORAGE
                    | wgpu::BufferUsages::COPY_SRC
                    | wgpu::BufferUsages::COPY_DST,
            });
        let staging_macro = gpu.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("d2q9-macro-staging"),
            size: macro_bytes,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let uniforms = Self::build_uniforms(&config, 0);
        let uniform_buffer = gpu
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("d2q9-uniforms"),
                contents: bytemuck::bytes_of(&uniforms),
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            });

        let shader = gpu
            .device
            .create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("lbm_d2q9.wgsl"),
                source: wgpu::ShaderSource::Wgsl(SHADER_D2Q9.into()),
            });

        let bind_group_layout =
            gpu.device
                .create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                    label: Some("d2q9-bgl"),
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
                                ty: wgpu::BufferBindingType::Storage { read_only: false },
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

        let pipeline_layout = gpu
            .device
            .create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("d2q9-pipeline-layout"),
                bind_group_layouts: &[&bind_group_layout],
                push_constant_ranges: &[],
            });

        let step_pipeline = gpu
            .device
            .create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("d2q9-step"),
                layout: Some(&pipeline_layout),
                module: &shader,
                entry_point: Some("step_main"),
                compilation_options: Default::default(),
                cache: None,
            });

        let outlet_pipeline =
            gpu.device
                .create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                    label: Some("d2q9-outlet"),
                    layout: Some(&pipeline_layout),
                    module: &shader,
                    entry_point: Some("outlet_main"),
                    compilation_options: Default::default(),
                    cache: None,
                });

        let make_bg = |label, src: &wgpu::Buffer, dst: &wgpu::Buffer| {
            gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some(label),
                layout: &bind_group_layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: uniform_buffer.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: src.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: dst.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: solid_buffer.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: macro_buffer.as_entire_binding(),
                    },
                ],
            })
        };

        let bg0 = make_bg("d2q9-bg-0", &f_a, &f_b);
        let bg1 = make_bg("d2q9-bg-1", &f_b, &f_a);
        let vram_bytes = 2 * f_bytes + solid_bytes + macro_bytes + 64;

        Ok(Self {
            gpu,
            config,
            step_count: 0,
            ping_pong: false,
            initial_mass,
            vram_bytes,
            last_mlups: 0.0,
            f_buffers: [f_a, f_b],
            solid_buffer,
            macro_buffer,
            uniform_buffer,
            staging_macro,
            solid_cpu,
            custom_solid_mask: None,
            step_pipeline,
            outlet_pipeline,
            bind_groups: [bg0, bg1],
        })
    }

    fn build_uniforms(config: &Lbm2dConfig, step: u64) -> Lbm2dUniforms {
        let diam_lb = (2.0 * config.cylinder_radius as f64).max(2.0);
        let (_, tau) =
            physical_to_lattice_viscosity(config.u_lb as f64, diam_lb, config.reynolds as f64);
        Lbm2dUniforms {
            nx: config.nx,
            ny: config.ny,
            step: step.min(u32::MAX as u64) as u32,
            ramp_steps: config.ramp_steps,
            u_lb: config.u_lb.clamp(0.002, 0.14),
            tau: tau.clamp(0.5005, 5.0) as f32,
            _pad0: 0.0,
            _pad1: 0.0,
        }
    }

    pub fn config(&self) -> &Lbm2dConfig {
        &self.config
    }

    pub fn set_reynolds(&mut self, re: f32) {
        if re.is_finite() {
            self.config.reynolds = re.clamp(1.0, 1.0e6);
        }
    }

    pub fn set_u_lb(&mut self, u_lb: f32) {
        if u_lb.is_finite() {
            self.config.u_lb = u_lb.clamp(0.002, 0.14);
        }
    }

    #[must_use]
    pub fn step_count(&self) -> u64 {
        self.step_count
    }

    #[must_use]
    pub fn vram_bytes(&self) -> u64 {
        self.vram_bytes
    }

    #[must_use]
    pub fn last_mlups(&self) -> f64 {
        self.last_mlups
    }

    #[must_use]
    pub fn macro_buffer(&self) -> &wgpu::Buffer {
        &self.macro_buffer
    }

    #[must_use]
    pub fn solid_buffer(&self) -> &wgpu::Buffer {
        &self.solid_buffer
    }

    fn populate_initial_state(
        config: &Lbm2dConfig,
        solid_cpu: &mut [u32],
        f_init: &mut [f32],
        macro_init: &mut [[f32; 4]],
    ) -> usize {
        let n = (config.nx * config.ny) as usize;
        let cx = config.nx as f32 * 0.25;
        let cy = (config.ny as f32 - 1.0) * 0.5 + 0.35;
        let r2 = config.cylinder_radius * config.cylinder_radius;

        let mut fluid_count = 0usize;
        for y in 0..config.ny {
            for x in 0..config.nx {
                let idx = (x + config.nx * y) as usize;
                let dx = x as f32 - cx;
                let dy = y as f32 - cy;
                if dx * dx + dy * dy <= r2 {
                    solid_cpu[idx] = 1;
                    macro_init[idx] = [0.0, 0.0, 1.0, 1.0];
                    for q in 0..9 {
                        f_init[q * n + idx] = d2q9_feq(q, 1.0, [0.0, 0.0]) as f32;
                    }
                } else {
                    solid_cpu[idx] = 0;
                    fluid_count += 1;
                    // Analytical 2D potential flow around a cylinder + decaying wake seed
                    // minimizes startup acoustic waves and triggers Kármán shedding cleanly.
                    let dist2 = (dx * dx + dy * dy).max(r2);
                    let ratio = r2 / dist2;
                    let inv_d2 = 1.0 / dist2;
                    let ux_pot =
                        config.u_lb as f64 * (1.0 - (ratio * (dx * dx - dy * dy) * inv_d2) as f64);
                    let uy_pot = config.u_lb as f64 * (-2.0 * ratio * dx * dy * inv_d2) as f64;
                    let wake_dx = (x as f32 - (cx + config.cylinder_radius * 2.2))
                        / (config.cylinder_radius * 2.0);
                    let wake_dy = (y as f32 - cy) / (config.cylinder_radius * 1.4);
                    let uy_seed = if wake_dx > -0.3 && wake_dx < 2.5 {
                        config.u_lb as f64
                            * 0.12
                            * (-(wake_dx * wake_dx + wake_dy * wake_dy) as f64).exp()
                    } else {
                        0.0
                    };
                    let u_init = [ux_pot, uy_pot + uy_seed];
                    macro_init[idx] = [u_init[0] as f32, u_init[1] as f32, 1.0, 0.0];
                    for q in 0..9 {
                        f_init[q * n + idx] = d2q9_feq(q, 1.0, u_init) as f32;
                    }
                }
            }
        }
        fluid_count
    }

    /// Resets fluid distributions to initial state, preserving any custom DXF/SVG obstacle mask.
    pub fn reset(&mut self) {
        if let Some(mask) = self.custom_solid_mask.clone() {
            let _ = self.apply_custom_mask_internal(&mask, None);
            return;
        }
        let n = (self.config.nx * self.config.ny) as usize;
        let mut f_init = vec![0.0_f32; 9 * n];
        let mut macro_init = vec![[0.0_f32; 4]; n];
        let fluid_count = Self::populate_initial_state(
            &self.config,
            &mut self.solid_cpu,
            &mut f_init,
            &mut macro_init,
        );
        self.initial_mass = fluid_count as f64;
        self.step_count = 0;
        self.ping_pong = false;

        self.gpu
            .queue
            .write_buffer(&self.f_buffers[0], 0, bytemuck::cast_slice(&f_init));
        self.gpu
            .queue
            .write_buffer(&self.f_buffers[1], 0, bytemuck::cast_slice(&f_init));
        self.gpu
            .queue
            .write_buffer(&self.solid_buffer, 0, bytemuck::cast_slice(&self.solid_cpu));
        self.gpu
            .queue
            .write_buffer(&self.macro_buffer, 0, bytemuck::cast_slice(&macro_init));
    }

    /// Clears any custom obstacle mask and resets back to the default circular cylinder.
    pub fn reset_to_cylinder(&mut self) {
        self.custom_solid_mask = None;
        self.config.cylinder_radius = Lbm2dConfig::default().cylinder_radius;
        self.reset();
    }

    /// Replaces the 2D obstacle with an arbitrary rasterized solid mask (`0` fluid, `1` solid)
    /// and reinitializes the fluid field cleanly with an asymmetric wake seed.
    pub fn set_obstacle_mask(
        &mut self,
        mask: &[u32],
        char_length_lb: Option<f32>,
    ) -> Result<(), GpuError> {
        self.apply_custom_mask_internal(mask, char_length_lb)
    }

    fn apply_custom_mask_internal(
        &mut self,
        mask: &[u32],
        char_length_lb: Option<f32>,
    ) -> Result<(), GpuError> {
        let nx = self.config.nx;
        let ny = self.config.ny;
        let n = (nx * ny) as usize;
        if mask.len() != n {
            return Err(GpuError::Validation(format!(
                "Custom 2D mask length {} does not match {}x{} grid ({n})",
                mask.len(),
                nx,
                ny
            )));
        }

        if let Some(cl) = char_length_lb {
            if cl.is_finite() && cl > 2.0 {
                self.config.cylinder_radius = (0.5 * cl).clamp(2.0, ny as f32 * 0.4);
            }
        }

        let mut clean_mask = vec![0_u32; n];
        let mut sx_sum = 0.0_f64;
        let mut sy_sum = 0.0_f64;
        let mut s_cnt = 0.0_f64;
        for y in 0..ny {
            for x in 0..nx {
                let idx = (x + nx * y) as usize;
                let rim = x < 2 || x >= nx - 2 || y < 1 || y >= ny - 1;
                if !rim && mask[idx] != 0 {
                    clean_mask[idx] = 1;
                    sx_sum += f64::from(x);
                    sy_sum += f64::from(y);
                    s_cnt += 1.0;
                }
            }
        }
        let (cx, cy) = if s_cnt > 0.0 {
            ((sx_sum / s_cnt) as f32, (sy_sum / s_cnt) as f32)
        } else {
            (nx as f32 * 0.28, ny as f32 * 0.5)
        };
        let char_r = self.config.cylinder_radius.max(4.0);

        let mut f_init = vec![0.0_f32; 9 * n];
        let mut macro_init = vec![[0.0_f32; 4]; n];
        let mut fluid_count = 0usize;
        for y in 0..ny {
            for x in 0..nx {
                let idx = (x + nx * y) as usize;
                if clean_mask[idx] != 0 {
                    macro_init[idx] = [0.0, 0.0, 1.0, 1.0];
                    for q in 0..9 {
                        f_init[q * n + idx] = d2q9_feq(q, 1.0, [0.0, 0.0]) as f32;
                    }
                } else {
                    fluid_count += 1;
                    let wake_dx = (x as f32 - (cx + char_r * 1.8)) / (char_r * 2.0);
                    let wake_dy = (y as f32 - cy) / (char_r * 1.4);
                    let uy_seed = if wake_dx > -0.3 && wake_dx < 2.5 {
                        f64::from(self.config.u_lb)
                            * 0.06
                            * f64::from(-(wake_dx * wake_dx + wake_dy * wake_dy)).exp()
                    } else {
                        0.0
                    };
                    let u_init = [f64::from(self.config.u_lb), uy_seed];
                    macro_init[idx] = [u_init[0] as f32, u_init[1] as f32, 1.0, 0.0];
                    for q in 0..9 {
                        f_init[q * n + idx] = d2q9_feq(q, 1.0, u_init) as f32;
                    }
                }
            }
        }

        self.solid_cpu = clean_mask.clone();
        self.custom_solid_mask = Some(clean_mask);
        self.initial_mass = fluid_count as f64;
        self.step_count = 0;
        self.ping_pong = false;

        self.gpu
            .queue
            .write_buffer(&self.f_buffers[0], 0, bytemuck::cast_slice(&f_init));
        self.gpu
            .queue
            .write_buffer(&self.f_buffers[1], 0, bytemuck::cast_slice(&f_init));
        self.gpu
            .queue
            .write_buffer(&self.solid_buffer, 0, bytemuck::cast_slice(&self.solid_cpu));
        self.gpu
            .queue
            .write_buffer(&self.macro_buffer, 0, bytemuck::cast_slice(&macro_init));
        Ok(())
    }

    /// Interactive brush tool: paints or erases solid cells inside a disk `(cx, cy, radius)`.
    pub fn paint_solid_disk(&mut self, cx: f32, cy: f32, radius: f32, make_solid: bool) {
        if !cx.is_finite() || !cy.is_finite() || !radius.is_finite() || radius <= 0.0 {
            return;
        }
        let nx = self.config.nx as i32;
        let ny = self.config.ny as i32;
        let r = radius.ceil() as i32;
        let min_x = (cx as i32 - r).max(2);
        let max_x = (cx as i32 + r).min(nx - 4);
        let min_y = (cy as i32 - r).max(2);
        let max_y = (cy as i32 + r).min(ny - 3);
        if min_x > max_x || min_y > max_y {
            return;
        }

        let r2 = radius * radius;
        let val = u32::from(make_solid);
        let mut changed = false;
        for y in min_y..=max_y {
            for x in min_x..=max_x {
                let dx = x as f32 - cx;
                let dy = y as f32 - cy;
                if dx * dx + dy * dy <= r2 {
                    let idx = (x + nx * y) as usize;
                    if self.solid_cpu[idx] != val {
                        self.solid_cpu[idx] = val;
                        changed = true;
                    }
                }
            }
        }
        if changed {
            self.gpu.queue.write_buffer(
                &self.solid_buffer,
                0,
                bytemuck::cast_slice(&self.solid_cpu),
            );
        }
    }

    /// Records `steps` compute dispatches into `encoder` (useful for interactive frame loops).
    pub fn step_in_encoder(&mut self, encoder: &mut wgpu::CommandEncoder, steps: u32) {
        if steps == 0 {
            return;
        }
        let uniforms = Self::build_uniforms(&self.config, self.step_count);
        self.gpu
            .queue
            .write_buffer(&self.uniform_buffer, 0, bytemuck::bytes_of(&uniforms));

        let wg_x = self.config.nx.div_ceil(16);
        let wg_y = self.config.ny.div_ceil(16);
        let out_wg_y = self.config.ny.div_ceil(64);

        for _ in 0..steps {
            let bg = &self.bind_groups[usize::from(self.ping_pong)];
            {
                let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("d2q9-step-pass"),
                    timestamp_writes: None,
                });
                cpass.set_pipeline(&self.step_pipeline);
                cpass.set_bind_group(0, bg, &[]);
                cpass.dispatch_workgroups(wg_x, wg_y, 1);

                cpass.set_pipeline(&self.outlet_pipeline);
                cpass.set_bind_group(0, bg, &[]);
                cpass.dispatch_workgroups(1, out_wg_y, 1);
            }

            self.ping_pong = !self.ping_pong;
            self.step_count += 1;
        }
    }

    /// Submits `steps` compute steps and updates `last_mlups` without blocking on GPU readback unless `sync` is true.
    pub fn step_batch(&mut self, steps: u32, sync: bool) -> Result<(), GpuError> {
        let t0 = Instant::now();
        let mut remaining = steps;
        while remaining > 0 {
            // During the inlet ramp window, submit 1 step per uniform write so the cosine ramp is exact.
            let batch = if self.step_count < self.config.ramp_steps as u64 {
                1
            } else {
                remaining.min(128)
            };
            let mut encoder =
                self.gpu
                    .device
                    .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                        label: Some("d2q9-batch"),
                    });
            self.step_in_encoder(&mut encoder, batch);
            self.gpu.queue.submit(Some(encoder.finish()));
            remaining -= batch;
        }
        #[cfg(not(target_arch = "wasm32"))]
        if sync {
            self.gpu
                .device
                .poll(wgpu::PollType::Wait {
                    submission_index: None,
                    timeout: None,
                })
                .map_err(|e| GpuError::Poll(e.to_string()))?;
            let elapsed = t0.elapsed().as_secs_f64();
            if elapsed > 1e-9 {
                let cells = (self.config.nx * self.config.ny) as f64 * steps as f64;
                self.last_mlups = cells / (elapsed * 1e6);
            }
        }
        #[cfg(target_arch = "wasm32")]
        let _ = (t0, sync);

        Ok(())
    }

    /// Reads back the macroscopic field on native targets to verify mass conservation and absence of NaNs.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn read_stats(&self) -> Result<Lbm2dStats, GpuError> {
        let n = (self.config.nx * self.config.ny) as usize;
        let bytes = (n * std::mem::size_of::<[f32; 4]>()) as u64;
        let mut encoder = self
            .gpu
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("d2q9-readback"),
            });
        encoder.copy_buffer_to_buffer(&self.macro_buffer, 0, &self.staging_macro, 0, bytes);
        self.gpu.queue.submit(Some(encoder.finish()));

        let data: Vec<[f32; 4]> = self.gpu.read_buffer_blocking(&self.staging_macro, n)?;
        let mut mass = 0.0_f64;
        let mut bad_cells = 0usize;
        for (idx, cell) in data.iter().enumerate() {
            let ux = cell[0];
            let uy = cell[1];
            let rho = cell[2];
            if !ux.is_finite() || !uy.is_finite() || !rho.is_finite() || rho <= 0.0 {
                bad_cells += 1;
            } else if self.solid_cpu[idx] == 0 {
                mass += rho as f64;
            }
        }
        let mass_drift_pct = if self.initial_mass > 0.0 {
            ((mass - self.initial_mass) / self.initial_mass).abs() * 100.0
        } else {
            0.0
        };
        Ok(Lbm2dStats {
            step: self.step_count,
            mlups: self.last_mlups,
            total_mass: mass,
            mass_drift_pct,
            bad_cells,
            vram_bytes: self.vram_bytes,
        })
    }
}
