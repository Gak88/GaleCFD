//! Cinema Visualization & Surface LIC (`shaders/surface_lic.wgsl`, zero Layer-2 physics deps):
//! - GPU Surface Line Integral Convolution (Cabral & Leedom 1993) for digital oil-flow streaklines
//! - Keyframed Director Camera Path with smooth Catmull–Rom interpolation & easing for 4K/GIF/WebM renders

use bytemuck::{Pod, Zeroable};
use galecfd_gpu::{GpuContext, GpuError};
use glam::Vec3;
#[cfg(not(target_arch = "wasm32"))]
use wgpu::util::DeviceExt;

const SHADER_SURFACE_LIC: &str = include_str!("../../../shaders/surface_lic.wgsl");

/// Time-easing curve between Director Camera keyframes.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum CameraEasing {
    Linear,
    #[default]
    Smoothstep,
    EaseInOutCubic,
}

impl CameraEasing {
    #[must_use]
    pub fn apply(self, t: f32) -> f32 {
        let u = t.clamp(0.0, 1.0);
        match self {
            Self::Linear => u,
            Self::Smoothstep => u * u * (3.0 - 2.0 * u),
            Self::EaseInOutCubic => {
                if u < 0.5 {
                    4.0 * u * u * u
                } else {
                    1.0 - (-2.0 * u + 2.0).powi(3) * 0.5
                }
            }
        }
    }
}

/// One camera pose keyframe along a Director Camera storyboard timeline.
#[derive(Clone, Copy, Debug)]
pub struct CameraKeyframe {
    pub time_s: f32,
    pub target: Vec3,
    pub distance: f32,
    pub yaw_rad: f32,
    pub pitch_rad: f32,
    pub fov_deg: f32,
}

/// Smooth `C^1` Catmull–Rom keyframed Director Camera path for cinematic automated captures.
#[derive(Clone, Debug)]
pub struct DirectorCameraPath {
    pub keyframes: Vec<CameraKeyframe>,
    pub easing: CameraEasing,
}

fn catmull_rom(p0: f32, p1: f32, p2: f32, p3: f32, t: f32) -> f32 {
    let t2 = t * t;
    let t3 = t2 * t;
    0.5 * ((2.0 * p1)
        + (-p0 + p2) * t
        + (2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3) * t2
        + (-p0 + 3.0 * p1 - 3.0 * p2 + p3) * t3)
}

impl DirectorCameraPath {
    #[must_use]
    pub fn new(mut keyframes: Vec<CameraKeyframe>, easing: CameraEasing) -> Self {
        keyframes.sort_by(|a, b| a.time_s.total_cmp(&b.time_s));
        Self { keyframes, easing }
    }

    #[must_use]
    pub fn duration_s(&self) -> f32 {
        match (self.keyframes.first(), self.keyframes.last()) {
            (Some(a), Some(b)) => (b.time_s - a.time_s).max(0.0),
            _ => 0.0,
        }
    }

    /// Evaluates the interpolated camera pose at wall-clock timeline `time_s`.
    #[must_use]
    pub fn sample(&self, time_s: f32) -> Option<CameraKeyframe> {
        let n = self.keyframes.len();
        if n == 0 {
            return None;
        }
        if n == 1 || time_s <= self.keyframes[0].time_s {
            return Some(self.keyframes[0]);
        }
        if time_s >= self.keyframes[n - 1].time_s {
            return Some(self.keyframes[n - 1]);
        }
        let mut seg = 0usize;
        while seg + 1 < n && self.keyframes[seg + 1].time_s < time_s {
            seg += 1;
        }
        let k0 = self.keyframes[seg.saturating_sub(1)];
        let k1 = self.keyframes[seg];
        let k2 = self.keyframes[(seg + 1).min(n - 1)];
        let k3 = self.keyframes[(seg + 2).min(n - 1)];
        let span = (k2.time_s - k1.time_s).max(1.0e-6);
        let t = self.easing.apply((time_s - k1.time_s) / span);

        Some(CameraKeyframe {
            time_s,
            target: Vec3::new(
                catmull_rom(k0.target.x, k1.target.x, k2.target.x, k3.target.x, t),
                catmull_rom(k0.target.y, k1.target.y, k2.target.y, k3.target.y, t),
                catmull_rom(k0.target.z, k1.target.z, k2.target.z, k3.target.z, t),
            ),
            distance: catmull_rom(k0.distance, k1.distance, k2.distance, k3.distance, t).max(0.05),
            yaw_rad: catmull_rom(k0.yaw_rad, k1.yaw_rad, k2.yaw_rad, k3.yaw_rad, t),
            pitch_rad: catmull_rom(k0.pitch_rad, k1.pitch_rad, k2.pitch_rad, k3.pitch_rad, t)
                .clamp(-1.55, 1.55),
            fov_deg: catmull_rom(k0.fov_deg, k1.fov_deg, k2.fov_deg, k3.fov_deg, t)
                .clamp(10.0, 120.0),
        })
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
struct LicUniformsRaw {
    nx: u32,
    ny: u32,
    half_len: u32,
    flags: u32,
    params: [f32; 4],
}

/// GPU Line Integral Convolution (LIC) digital oil-flow streakline compute pass.
pub struct GpuSurfaceLic {
    #[cfg_attr(target_arch = "wasm32", allow(dead_code))]
    gpu: GpuContext,
    #[cfg_attr(target_arch = "wasm32", allow(dead_code))]
    pipeline: wgpu::ComputePipeline,
    #[cfg_attr(target_arch = "wasm32", allow(dead_code))]
    bgl: wgpu::BindGroupLayout,
}

impl GpuSurfaceLic {
    pub fn new(gpu: GpuContext) -> Result<Self, GpuError> {
        let shader = gpu
            .device
            .create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("surface_lic.wgsl"),
                source: wgpu::ShaderSource::Wgsl(SHADER_SURFACE_LIC.into()),
            });
        let bgl = gpu
            .device
            .create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("surface-lic-bgl"),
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
                ],
            });
        let pl = gpu
            .device
            .create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("surface-lic-pl"),
                bind_group_layouts: &[&bgl],
                push_constant_ranges: &[],
            });
        let pipeline = gpu
            .device
            .create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("surface-lic-pipe"),
                layout: Some(&pl),
                module: &shader,
                entry_point: Some("main"),
                compilation_options: Default::default(),
                cache: None,
            });
        Ok(Self { gpu, pipeline, bgl })
    }

    /// Computes a 2D/surface LIC oil-flow texture (`[0, 1]`) on GPU from tangent velocity `(ux, uy, speed, mask)`.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn compute_blocking(
        &self,
        nx: u32,
        ny: u32,
        half_len: u32,
        step_size: f32,
        contrast: f32,
        vel_2d: &[[f32; 4]],
    ) -> Result<Vec<f32>, GpuError> {
        let n = (nx as usize) * (ny as usize);
        if vel_2d.len() != n || n == 0 {
            return Err(GpuError::Validation(
                "surface LIC buffer length mismatch".into(),
            ));
        }
        let uni = LicUniformsRaw {
            nx,
            ny,
            half_len,
            flags: 0,
            params: [step_size, contrast, 1.0, 0.0],
        };
        let u_buf = self
            .gpu
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("lic-u"),
                contents: bytemuck::bytes_of(&uni),
                usage: wgpu::BufferUsages::UNIFORM,
            });
        let v_buf = self
            .gpu
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("lic-vel"),
                contents: bytemuck::cast_slice(vel_2d),
                usage: wgpu::BufferUsages::STORAGE,
            });
        let out_buf = self
            .gpu
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("lic-out"),
                contents: bytemuck::cast_slice(&vec![0.0_f32; n]),
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            });
        let bg = self
            .gpu
            .device
            .create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("lic-bg"),
                layout: &self.bgl,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: u_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: v_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: out_buf.as_entire_binding(),
                    },
                ],
            });
        let st = self.gpu.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("lic-st"),
            size: (n * 4) as u64,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let wgs = (n as u32).div_ceil(64);
        let wg_x = wgs.min(65_535);
        let wg_y = wgs.div_ceil(wg_x);
        let mut enc = self
            .gpu
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("lic-pass"),
            });
        {
            let mut cp = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("lic-cp"),
                timestamp_writes: None,
            });
            cp.set_pipeline(&self.pipeline);
            cp.set_bind_group(0, &bg, &[]);
            cp.dispatch_workgroups(wg_x, wg_y, 1);
        }
        enc.copy_buffer_to_buffer(&out_buf, 0, &st, 0, (n * 4) as u64);
        self.gpu.queue.submit(Some(enc.finish()));
        self.gpu.read_buffer_blocking(&st, n)
    }
}

/// Measures directional coherence ratio `corr_parallel / corr_perp` of an oil-flow LIC image
/// along uniform X flow (`>> 1.0` confirms crisp streaklines aligned with velocity!).
#[must_use]
pub fn lic_directional_coherence_x(lic: &[f32], nx: u32, ny: u32) -> f64 {
    let (nx, ny) = (nx as usize, ny as usize);
    let mut diff_x = 0.0_f64;
    let mut diff_y = 0.0_f64;
    let mut cnt = 0usize;
    for y in 4..(ny.saturating_sub(4)) {
        for x in 4..(nx.saturating_sub(4)) {
            let c = f64::from(lic[x + nx * y]);
            let cx = f64::from(lic[(x + 1) + nx * y]);
            let cy = f64::from(lic[x + nx * (y + 1)]);
            diff_x += (cx - c).powi(2);
            diff_y += (cy - c).powi(2);
            cnt += 1;
        }
    }
    if cnt == 0 || diff_x < 1.0e-12 {
        return 1.0;
    }
    (diff_y / diff_x).sqrt()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn director_camera_catmull_rom_interpolates_smoothly() {
        let path = DirectorCameraPath::new(
            vec![
                CameraKeyframe {
                    time_s: 0.0,
                    target: Vec3::ZERO,
                    distance: 3.0,
                    yaw_rad: 0.0,
                    pitch_rad: 0.2,
                    fov_deg: 45.0,
                },
                CameraKeyframe {
                    time_s: 2.0,
                    target: Vec3::new(1.0, 0.5, 0.0),
                    distance: 2.0,
                    yaw_rad: 1.5,
                    pitch_rad: 0.4,
                    fov_deg: 40.0,
                },
                CameraKeyframe {
                    time_s: 4.0,
                    target: Vec3::new(2.0, 0.0, 0.0),
                    distance: 2.5,
                    yaw_rad: 3.0,
                    pitch_rad: 0.1,
                    fov_deg: 50.0,
                },
            ],
            CameraEasing::Smoothstep,
        );
        assert!((path.duration_s() - 4.0).abs() < 1e-6);
        let p0 = path.sample(0.0).unwrap();
        let pm = path.sample(2.0).unwrap();
        let p1 = path.sample(4.0).unwrap();
        assert!((p0.distance - 3.0).abs() < 1e-5);
        assert!((pm.distance - 2.0).abs() < 1e-5);
        assert!((p1.distance - 2.5).abs() < 1e-5);
        let p_mid = path.sample(1.0).unwrap();
        assert!(p_mid.yaw_rad > 0.2 && p_mid.yaw_rad < 1.3);
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn gpu_surface_lic_produces_flow_aligned_oil_streaklines() {
        let gpu = GpuContext::new_headless_blocking().expect("GPU");
        let lic = GpuSurfaceLic::new(gpu).expect("LIC");
        let (nx, ny) = (128u32, 64u32);
        let vel = vec![[1.0_f32, 0.0, 1.0, 1.0]; (nx * ny) as usize];
        let img = lic
            .compute_blocking(nx, ny, 14, 0.75, 2.5, &vel)
            .expect("run LIC");
        let ratio = lic_directional_coherence_x(&img, nx, ny);
        assert!(
            ratio > 3.0,
            "expected strong streakline anisotropy > 3x, got {ratio:.2}"
        );
    }
}
