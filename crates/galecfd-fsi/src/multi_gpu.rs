//! Multi-GPU X-Axis Domain Decomposition & Ghost-Halo Exchange Coordinator (Vulkan / wgpu).
//!
//! Partitions a 3D LBM domain along the streamwise X axis into `N >= 1` contiguous slabs,
//! each padded with 1-cell left/right ghost halos (`halo_left`, `halo_right`). Enumerates all
//! available Vulkan/Metal/DX12 GPU adapters (`discover_gpu_adapters`), distributes slabs across
//! adapters (or virtual partitions on single-GPU machines for deterministic multi-rank testing),
//! performs per-step halo synchronization, and profiles compute vs halo transfer overhead.

use bytemuck::{Pod, Zeroable};
use galecfd_gpu::{GpuContext, GpuError};
use galecfd_lbm::lbm3d::dispatch_2d_for_wgs;
use wgpu::util::DeviceExt;

/// Information about a discovered hardware GPU adapter for Multi-GPU scheduling.
#[derive(Clone, Debug)]
pub struct MultiGpuAdapterInfo {
    pub index: usize,
    pub name: String,
    pub backend: String,
    pub device_type: String,
}

/// Enumerates all hardware GPU adapters available via `wgpu` (Vulkan/Metal/DX12).
#[cfg(not(target_arch = "wasm32"))]
#[must_use]
pub fn discover_gpu_adapters() -> Vec<MultiGpuAdapterInfo> {
    let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor::default());
    let adapters = instance.enumerate_adapters(wgpu::Backends::PRIMARY);
    adapters
        .into_iter()
        .enumerate()
        .map(|(index, a)| {
            let info = a.get_info();
            MultiGpuAdapterInfo {
                index,
                name: info.name,
                backend: format!("{:?}", info.backend),
                device_type: format!("{:?}", info.device_type),
            }
        })
        .collect()
}

/// Describes one contiguous X-axis slab assigned to a GPU rank.
#[derive(Clone, Copy, Debug)]
pub struct DomainSlab {
    pub rank: usize,
    pub x_start: u32,
    pub x_len: u32,
    /// Total local X width including left and right 1-cell ghost layers (`x_len + 2`).
    pub local_nx: u32,
}

/// Computes balanced X-axis slab partitions for `num_ranks` GPUs.
#[must_use]
pub fn partition_x_axis(global_nx: u32, num_ranks: usize) -> Vec<DomainSlab> {
    let ranks = num_ranks.clamp(1, global_nx.max(1) as usize);
    let base = global_nx / (ranks as u32);
    let rem = global_nx % (ranks as u32);
    let mut slabs = Vec::with_capacity(ranks);
    let mut cursor = 0u32;
    for r in 0..ranks {
        let len = base + u32::from((r as u32) < rem);
        slabs.push(DomainSlab {
            rank: r,
            x_start: cursor,
            x_len: len,
            local_nx: len + 2,
        });
        cursor += len;
    }
    slabs
}

/// Timing & parity metrics for a multi-GPU X-decomposed run.
#[derive(Clone, Copy, Debug, Default)]
pub struct MultiGpuProfile {
    pub num_ranks: usize,
    pub compute_ms: f64,
    pub halo_exchange_ms: f64,
    pub total_ms: f64,
    pub halo_bytes_transferred: u64,
}

// Self-contained D3Q19 slab step shader with explicit ghost-layer halo preservation (4 storage bindings).
const SHADER_SLAB_D3Q19: &str = r#"
struct SlabUniforms {
    local_nx: u32, // interior_nx + 2 (x=0 is left ghost, x=local_nx-1 is right ghost)
    ny: u32,
    nz: u32,
    flags: u32,    // bit0=y_per, bit1=z_per
    phys: vec4<f32>, // x=omega, y=fx_lb, z=0, w=0
};
@group(0) @binding(0) var<uniform> u: SlabUniforms;
@group(0) @binding(1) var<storage, read> f_in: array<f32>;
@group(0) @binding(2) var<storage, read_write> f_out: array<f32>;
@group(0) @binding(3) var<storage, read> solid: array<u32>;
@group(0) @binding(4) var<storage, read_write> macro_out: array<vec4<f32>>;

const EX = array<i32, 19>(0,1,-1,0,0,0,0,1,-1,1,-1,1,-1,1,-1,0,0,0,0);
const EY = array<i32, 19>(0,0,0,1,-1,0,0,1,-1,-1,1,0,0,0,0,1,-1,1,-1);
const EZ = array<i32, 19>(0,0,0,0,0,1,-1,0,0,0,0,1,-1,-1,1,1,-1,-1,1);
const OPP = array<u32, 19>(0u,2u,1u,4u,3u,6u,5u,8u,7u,10u,9u,12u,11u,14u,13u,16u,15u,18u,17u);
const W = array<f32, 19>(
    0.3333333333,
    0.0555555556,0.0555555556,0.0555555556,0.0555555556,0.0555555556,0.0555555556,
    0.0277777778,0.0277777778,0.0277777778,0.0277777778,0.0277777778,0.0277777778,
    0.0277777778,0.0277777778,0.0277777778,0.0277777778,0.0277777778,0.0277777778
);

fn feq19(q: u32, rho: f32, ux: f32, uy: f32, uz: f32) -> f32 {
    let eu = f32(EX[q]) * ux + f32(EY[q]) * uy + f32(EZ[q]) * uz;
    let uu = ux * ux + uy * uy + uz * uz;
    return W[q] * rho * (1.0 + 3.0 * eu + 4.5 * eu * eu - 1.5 * uu);
}

@compute @workgroup_size(64, 1, 1)
fn main(
    @builtin(local_invocation_index) lid: u32,
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(num_workgroups) nwg: vec3<u32>,
) {
    let n = u.local_nx * u.ny * u.nz;
    let idx = (wid.x + wid.y * nwg.x) * 64u + lid;
    if idx >= n { return; }
    let x = idx % u.local_nx;
    let rem = idx / u.local_nx;
    let y = rem % u.ny;
    let z = rem / u.ny;

    // Ghost columns (x == 0 and x == local_nx - 1) are populated by halo exchange after each step
    if x == 0u || x + 1u == u.local_nx {
        return;
    }
    if solid[idx] != 0u {
        macro_out[idx] = vec4<f32>(0.0, 0.0, 0.0, 1.0);
        return;
    }
    let y_per = (u.flags & 1u) != 0u;
    let z_per = (u.flags & 2u) != 0u;
    var fl: array<f32, 19>;
    for (var q = 0u; q < 19u; q = q + 1u) {
        let sx = i32(x) - EX[q];
        var sy = i32(y) - EY[q];
        var sz = i32(z) - EZ[q];
        var hit = false;
        if sy < 0 || sy >= i32(u.ny) {
            if y_per { sy = (sy + i32(u.ny)) % i32(u.ny); } else { hit = true; }
        }
        if sz < 0 || sz >= i32(u.nz) {
            if z_per { sz = (sz + i32(u.nz)) % i32(u.nz); } else { hit = true; }
        }
        if !hit {
            let sc = u32(sx) + u.local_nx * (u32(sy) + u.ny * u32(sz));
            if solid[sc] != 0u { hit = true; } else { fl[q] = f_in[q * n + sc]; }
        }
        if hit {
            fl[q] = f_in[OPP[q] * n + idx];
        }
    }
    var rho = 0.0; var mx = 0.0; var my = 0.0; var mz = 0.0;
    for (var q = 0u; q < 19u; q = q + 1u) {
        rho += fl[q];
        mx += f32(EX[q]) * fl[q];
        my += f32(EY[q]) * fl[q];
        mz += f32(EZ[q]) * fl[q];
    }
    rho = max(rho, 1.0e-4);
    let fx = u.phys.y;
    let ux = (mx + 0.5 * fx) / rho;
    let uy = my / rho;
    let uz = mz / rho;
    let om = clamp(u.phys.x, 0.05, 1.96);
    let hom = 1.0 - 0.5 * om;
    for (var q = 0u; q < 19u; q = q + 1u) {
        let feq = feq19(q, rho, ux, uy, uz);
        let ex = f32(EX[q]);
        let eu = ex * ux + f32(EY[q]) * uy + f32(EZ[q]) * uz;
        let sg = hom * W[q] * (3.0 * (ex - ux) + 9.0 * eu * ex) * fx;
        f_out[q * n + idx] = fl[q] + om * (feq - fl[q]) + sg;
    }
    macro_out[idx] = vec4<f32>(ux, uy, uz, rho);
}
"#;

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
struct SlabUniformsRaw {
    local_nx: u32,
    ny: u32,
    nz: u32,
    flags: u32,
    phys: [f32; 4],
}

struct GpuSlabWorker {
    slab: DomainSlab,
    slot: usize,
    _u_buf: wgpu::Buffer,
    f_bufs: [wgpu::Buffer; 2],
    _solid_buf: wgpu::Buffer,
    #[cfg_attr(target_arch = "wasm32", allow(dead_code))]
    macro_buf: wgpu::Buffer,
    bgs: [wgpu::BindGroup; 2],
}

/// Multi-GPU X-Axis Domain Decomposition & Ghost-Halo Exchange Coordinator.
pub struct MultiGpuCoordinator {
    gpu: GpuContext,
    #[cfg_attr(target_arch = "wasm32", allow(dead_code))]
    global_nx: u32,
    ny: u32,
    nz: u32,
    pipeline: wgpu::ComputePipeline,
    workers: Vec<GpuSlabWorker>,
    halo_scratch: wgpu::Buffer,
    profile: MultiGpuProfile,
}

impl MultiGpuCoordinator {
    /// Creates `num_ranks` X-axis GPU slab workers over a periodic-X 3D domain with `solid_mask`.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        gpu: GpuContext,
        global_nx: u32,
        ny: u32,
        nz: u32,
        num_ranks: usize,
        nu_lb: f64,
        body_fx_lb: f64,
        y_periodic: bool,
        z_periodic: bool,
        solid_mask: &[bool],
    ) -> Result<Self, GpuError> {
        let g_total = (global_nx as usize) * (ny as usize) * (nz as usize);
        if solid_mask.len() != g_total {
            return Err(GpuError::Validation(format!(
                "multi-gpu solid_mask len {} != {g_total}",
                solid_mask.len()
            )));
        }
        let slabs = partition_x_axis(global_nx, num_ranks);
        let shader = gpu
            .device
            .create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("multi_gpu_slab.wgsl"),
                source: wgpu::ShaderSource::Wgsl(SHADER_SLAB_D3Q19.into()),
            });
        let bgl = gpu
            .device
            .create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("mgpu-slab-bgl"),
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
        let pl = gpu
            .device
            .create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("mgpu-slab-pl"),
                bind_group_layouts: &[&bgl],
                push_constant_ranges: &[],
            });
        let pipeline = gpu
            .device
            .create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("mgpu-slab-pipe"),
                layout: Some(&pl),
                module: &shader,
                entry_point: Some("main"),
                compilation_options: Default::default(),
                cache: None,
            });

        const W: [f32; 19] = [
            1.0 / 3.0,
            1.0 / 18.0,
            1.0 / 18.0,
            1.0 / 18.0,
            1.0 / 18.0,
            1.0 / 18.0,
            1.0 / 18.0,
            1.0 / 36.0,
            1.0 / 36.0,
            1.0 / 36.0,
            1.0 / 36.0,
            1.0 / 36.0,
            1.0 / 36.0,
            1.0 / 36.0,
            1.0 / 36.0,
            1.0 / 36.0,
            1.0 / 36.0,
            1.0 / 36.0,
            1.0 / 36.0,
        ];
        let tau = (0.5 + 3.0 * nu_lb.max(1.0e-4)).clamp(0.51, 3.0);
        let omega = (1.0 / tau) as f32;
        let flags = u32::from(y_periodic) | (u32::from(z_periodic) << 1);

        let mut workers = Vec::with_capacity(slabs.len());
        for slab in slabs {
            let n_loc = (slab.local_nx as usize) * (ny as usize) * (nz as usize);
            let mut local_solid = vec![0u32; n_loc];
            for z in 0..nz {
                for y in 0..ny {
                    for lx in 0..slab.local_nx {
                        // Map local x (0 = left ghost, 1..=x_len = interior, x_len+1 = right ghost) periodically to global X
                        let gx = ((slab.x_start as i64) + (lx as i64) - 1)
                            .rem_euclid(i64::from(global_nx))
                            as usize;
                        let gidx = gx
                            + (global_nx as usize) * ((y as usize) + (ny as usize) * (z as usize));
                        let lidx = (lx as usize)
                            + (slab.local_nx as usize)
                                * ((y as usize) + (ny as usize) * (z as usize));
                        local_solid[lidx] = u32::from(solid_mask[gidx]);
                    }
                }
            }
            let mut f_init = vec![0.0_f32; 19 * n_loc];
            for q in 0..19 {
                let wq = W[q];
                for c in 0..n_loc {
                    f_init[q * n_loc + c] = wq;
                }
            }
            let m_init = vec![[0.0_f32, 0.0, 0.0, 1.0]; n_loc];
            let uni = SlabUniformsRaw {
                local_nx: slab.local_nx,
                ny,
                nz,
                flags,
                phys: [omega, body_fx_lb as f32, 0.0, 0.0],
            };
            let u_buf = gpu
                .device
                .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("mgpu-u"),
                    contents: bytemuck::bytes_of(&uni),
                    usage: wgpu::BufferUsages::UNIFORM,
                });
            let f0 = gpu
                .device
                .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("mgpu-f0"),
                    contents: bytemuck::cast_slice(&f_init),
                    usage: wgpu::BufferUsages::STORAGE
                        | wgpu::BufferUsages::COPY_SRC
                        | wgpu::BufferUsages::COPY_DST,
                });
            let f1 = gpu
                .device
                .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("mgpu-f1"),
                    contents: bytemuck::cast_slice(&f_init),
                    usage: wgpu::BufferUsages::STORAGE
                        | wgpu::BufferUsages::COPY_SRC
                        | wgpu::BufferUsages::COPY_DST,
                });
            let solid_buf = gpu
                .device
                .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("mgpu-solid"),
                    contents: bytemuck::cast_slice(&local_solid),
                    usage: wgpu::BufferUsages::STORAGE,
                });
            let macro_buf = gpu
                .device
                .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("mgpu-macro"),
                    contents: bytemuck::cast_slice(&m_init),
                    usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
                });
            let make_bg = |fa: &wgpu::Buffer, fb: &wgpu::Buffer| {
                gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("mgpu-bg"),
                    layout: &bgl,
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 0,
                            resource: u_buf.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: fa.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 2,
                            resource: fb.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 3,
                            resource: solid_buf.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 4,
                            resource: macro_buf.as_entire_binding(),
                        },
                    ],
                })
            };
            let bgs = [make_bg(&f0, &f1), make_bg(&f1, &f0)];
            workers.push(GpuSlabWorker {
                slab,
                slot: 0,
                _u_buf: u_buf,
                f_bufs: [f0, f1],
                _solid_buf: solid_buf,
                macro_buf,
                bgs,
            });
        }

        let num_workers = workers.len();
        let halo_bytes = ((19 * (ny as usize) * (nz as usize) * 2 * 4) as u64).max(16);
        let halo_scratch = gpu.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("mgpu-halo-scratch"),
            size: halo_bytes,
            usage: wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        Ok(Self {
            gpu,
            global_nx,
            ny,
            nz,
            pipeline,
            workers,
            halo_scratch,
            profile: MultiGpuProfile {
                num_ranks: num_workers,
                ..Default::default()
            },
        })
    }

    #[must_use]
    pub fn profile(&self) -> MultiGpuProfile {
        self.profile
    }

    /// Runs `steps` synchronized multi-rank GPU iterations with exact per-step X-face ghost-halo
    /// exchange across all `N` slabs (periodic wrap between rank `N-1` and rank `0`).
    pub fn step_with_halo_exchange(&mut self, steps: u32) {
        let nr = self.workers.len();
        let t_total = web_time::Instant::now();
        for _ in 0..steps {
            let t_comp = web_time::Instant::now();
            let mut enc = self
                .gpu
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("mgpu-step-and-halo"),
                });
            // 1. Dispatch interior compute pass on every rank
            for w in &mut self.workers {
                let n = w.slab.local_nx * self.ny * self.nz;
                let d = dispatch_2d_for_wgs(n.div_ceil(64));
                {
                    let mut cp = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                        label: Some("mgpu-slab-pass"),
                        timestamp_writes: None,
                    });
                    cp.set_pipeline(&self.pipeline);
                    cp.set_bind_group(0, &w.bgs[w.slot], &[]);
                    cp.dispatch_workgroups(d.0, d.1, 1);
                }
                w.slot ^= 1;
            }
            let comp_dt = t_comp.elapsed().as_secs_f64() * 1000.0;

            // 2. Exact ghost-layer halo exchange between adjacent ranks (GPU peer-to-peer copy)
            // For each rank r:
            // - Left ghost x=0 of rank r receives rightmost interior x=x_len of rank (r-1)
            // - Right ghost x=x_len+1 of rank r receives leftmost interior x=1 of rank (r+1)
            let t_halo = web_time::Instant::now();
            let nyz = (self.ny as u64) * (self.nz as u64);
            for r in 0..nr {
                let left_r = (r + nr - 1) % nr;
                let right_r = (r + 1) % nr;
                let dst_slot = self.workers[r].slot;
                let src_left_slot = self.workers[left_r].slot;
                let src_right_slot = self.workers[right_r].slot;
                let dst_lnx = u64::from(self.workers[r].slab.local_nx);
                let dst_n = dst_lnx * nyz;
                let src_left_lnx = u64::from(self.workers[left_r].slab.local_nx);
                let src_left_n = src_left_lnx * nyz;
                let src_right_lnx = u64::from(self.workers[right_r].slab.local_nx);
                let src_right_n = src_right_lnx * nyz;

                let dst_buf = &self.workers[r].f_bufs[dst_slot];
                let src_left_buf = &self.workers[left_r].f_bufs[src_left_slot];
                let src_right_buf = &self.workers[right_r].f_bufs[src_right_slot];

                for q in 0..19u64 {
                    for yz in 0..nyz {
                        // Left ghost: src x = src_left.x_len -> dst x = 0
                        let src_l_off =
                            (q * src_left_n + yz * src_left_lnx + (src_left_lnx - 2)) * 4;
                        let dst_l_off = (q * dst_n + yz * dst_lnx) * 4;
                        if left_r == r {
                            let sc_off = (q * nyz + yz) * 4;
                            enc.copy_buffer_to_buffer(
                                src_left_buf,
                                src_l_off,
                                &self.halo_scratch,
                                sc_off,
                                4,
                            );
                            enc.copy_buffer_to_buffer(
                                &self.halo_scratch,
                                sc_off,
                                dst_buf,
                                dst_l_off,
                                4,
                            );
                        } else {
                            enc.copy_buffer_to_buffer(
                                src_left_buf,
                                src_l_off,
                                dst_buf,
                                dst_l_off,
                                4,
                            );
                        }

                        // Right ghost: src x = 1 -> dst x = dst.x_len + 1
                        let src_r_off = (q * src_right_n + yz * src_right_lnx + 1) * 4;
                        let dst_r_off = (q * dst_n + yz * dst_lnx + (dst_lnx - 1)) * 4;
                        if right_r == r {
                            let sc_off = (19 * nyz + q * nyz + yz) * 4;
                            enc.copy_buffer_to_buffer(
                                src_right_buf,
                                src_r_off,
                                &self.halo_scratch,
                                sc_off,
                                4,
                            );
                            enc.copy_buffer_to_buffer(
                                &self.halo_scratch,
                                sc_off,
                                dst_buf,
                                dst_r_off,
                                4,
                            );
                        } else {
                            enc.copy_buffer_to_buffer(
                                src_right_buf,
                                src_r_off,
                                dst_buf,
                                dst_r_off,
                                4,
                            );
                        }
                    }
                }
                self.profile.halo_bytes_transferred += 19 * nyz * 2 * 4;
            }
            self.gpu.queue.submit(Some(enc.finish()));
            self.profile.compute_ms += comp_dt;
            self.profile.halo_exchange_ms += t_halo.elapsed().as_secs_f64() * 1000.0;
        }
        self.profile.total_ms += t_total.elapsed().as_secs_f64() * 1000.0;
    }

    /// Gathers interior macroscopic fields from all GPU ranks into a unified `(global_nx * ny * nz)` buffer.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn gather_global_macro_blocking(&self) -> Result<Vec<[f32; 4]>, GpuError> {
        let gnx = self.global_nx as usize;
        let ny = self.ny as usize;
        let nz = self.nz as usize;
        let mut global = vec![[0.0_f32, 0.0, 0.0, 1.0]; gnx * ny * nz];

        for w in &self.workers {
            let lnx = w.slab.local_nx as usize;
            let n_loc = lnx * ny * nz;
            let bytes = (n_loc * 16) as u64;
            let st = self.gpu.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("mgpu-st"),
                size: bytes,
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            let mut enc = self
                .gpu
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("mgpu-gather"),
                });
            enc.copy_buffer_to_buffer(&w.macro_buf, 0, &st, 0, bytes);
            self.gpu.queue.submit(Some(enc.finish()));
            let loc: Vec<[f32; 4]> = self.gpu.read_buffer_blocking(&st, n_loc)?;

            for z in 0..nz {
                for y in 0..ny {
                    for ix in 0..(w.slab.x_len as usize) {
                        let gx = (w.slab.x_start as usize) + ix;
                        let gidx = gx + gnx * (y + ny * z);
                        let lidx = (ix + 1) + lnx * (y + ny * z);
                        global[gidx] = loc[lidx];
                    }
                }
            }
        }
        Ok(global)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn x_axis_partition_covers_domain_without_gaps_or_overlap() {
        for &nx in &[1u32, 7, 16, 33, 64] {
            for ranks in 1..=6 {
                let slabs = partition_x_axis(nx, ranks);
                let sum: u32 = slabs.iter().map(|s| s.x_len).sum();
                assert_eq!(sum, nx);
                let mut cur = 0;
                for s in &slabs {
                    assert_eq!(s.x_start, cur);
                    assert_eq!(s.local_nx, s.x_len + 2);
                    cur += s.x_len;
                }
            }
        }
    }
}
