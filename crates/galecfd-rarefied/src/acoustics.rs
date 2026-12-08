//! GPU Curle / Farassat 1A FW-H Aeroacoustics, SPL dB / IEC 61672 dB(A), 1/3-Octave Spectrum,
//! Blade Passing Frequency (BPF) extraction, and Delay-and-Sum 3D Acoustic Beamforming.

use bytemuck::{Pod, Zeroable};
use galecfd_gpu::{GpuContext, GpuError};
#[cfg(not(target_arch = "wasm32"))]
use galecfd_lbm::lbm3d::dispatch_2d_for_wgs;
use rustfft::{num_complex::Complex, FftPlanner};
use std::f64::consts::PI;
#[cfg(not(target_arch = "wasm32"))]
use wgpu::util::DeviceExt;

const SHADER_FWH_ACOUSTICS: &str = include_str!("../../../shaders/fwh_acoustics.wgsl");

/// Standard human hearing reference acoustic pressure `p_ref = 20 µPa`.
pub const P_REF_PA: f64 = 20.0e-6;

/// Surface panel element for Curle / Farassat 1A FW-H integration.
#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub struct AcousticPanelGpu {
    /// `[x, y, z, area_m2]`
    pub pos_area: [f32; 4],
    /// `[nx, ny, nz, 0.0]`
    pub normal_pad: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
struct FwhUniformsRaw {
    num_panels: u32,
    num_mics: u32,
    num_steps: u32,
    _pad0: u32,
    params: [f32; 4],
}

/// IEC 61672-1 exact A-weighting transfer function offset `Delta_A(f)` in dB.
#[must_use]
pub fn iec61672_a_weighting_db(freq_hz: f64) -> f64 {
    let f = freq_hz.max(1.0);
    let f2 = f * f;
    let c1 = 12194.0_f64.powi(2);
    let c2 = 20.6_f64.powi(2);
    let c3 = 107.7_f64.powi(2);
    let c4 = 737.9_f64.powi(2);
    let num = c1 * f2 * f2;
    let den = (f2 + c2) * ((f2 + c3) * (f2 + c4)).sqrt() * (f2 + c1);
    let ra = (num / den.max(1.0e-30)).max(1.0e-30);
    20.0 * ra.log10() + 2.0
}

/// Converts RMS acoustic pressure `p_rms [Pa]` to Sound Pressure Level `SPL [dB re 20 µPa]`.
#[must_use]
pub fn spl_db_from_rms(p_rms_pa: f64) -> f64 {
    20.0 * (p_rms_pa.max(1.0e-15) / P_REF_PA).log10()
}

/// ISO standard 1/3-octave band center frequencies `[Hz]` (`20 Hz .. 20 kHz`).
pub const ONE_THIRD_OCTAVE_CENTERS_HZ: &[f64] = &[
    20.0, 25.0, 31.5, 40.0, 50.0, 63.0, 80.0, 100.0, 125.0, 160.0, 200.0, 250.0, 315.0, 400.0,
    500.0, 630.0, 800.0, 1000.0, 1250.0, 1600.0, 2000.0, 2500.0, 3150.0, 4000.0, 5000.0, 6300.0,
    8000.0, 10000.0, 12500.0, 16000.0, 20000.0,
];

/// Spectral acoustic metrics for a single virtual microphone signal.
#[derive(Clone, Debug)]
pub struct MicAcousticSpectrum {
    pub p_rms_pa: f64,
    pub oaspl_db: f64,
    pub oaspl_dba: f64,
    pub peak_freq_hz: f64,
    pub peak_spl_db: f64,
    pub third_octave_bands: Vec<(f64, f64)>, // (center_hz, band_spl_db)
}

/// Computes Hann-windowed narrowband FFT spectrum, overall SPL (`dB` & `dB(A)`),
/// 1/3-octave bands, and peak tonal frequency (e.g. vortex shedding / Blade Passing Frequency).
#[must_use]
pub fn analyze_mic_signal(p_time_pa: &[f32], dt_s: f64) -> MicAcousticSpectrum {
    let n = p_time_pa.len();
    if n < 4 || dt_s <= 0.0 {
        return MicAcousticSpectrum {
            p_rms_pa: 0.0,
            oaspl_db: 0.0,
            oaspl_dba: 0.0,
            peak_freq_hz: 0.0,
            peak_spl_db: 0.0,
            third_octave_bands: Vec::new(),
        };
    }
    let mean = p_time_pa.iter().map(|&v| f64::from(v)).sum::<f64>() / (n as f64);
    let mut sum_sq = 0.0;
    let mut buf: Vec<Complex<f64>> = Vec::with_capacity(n);
    let mut win_pow = 0.0;
    for (i, &v) in p_time_pa.iter().enumerate() {
        let p = f64::from(v) - mean;
        sum_sq += p * p;
        let w = 0.5 * (1.0 - (2.0 * PI * (i as f64) / ((n - 1) as f64)).cos());
        win_pow += w * w;
        buf.push(Complex::new(p * w, 0.0));
    }
    let p_rms = (sum_sq / (n as f64)).sqrt();
    let oaspl_db = spl_db_from_rms(p_rms);

    let mut planner = FftPlanner::<f64>::new();
    let fft = planner.plan_fft_forward(n);
    fft.process(&mut buf);

    let df = 1.0 / (dt_s * (n as f64));
    let n_half = n / 2;
    let scale = 2.0 / ((n as f64) * win_pow.max(1.0e-12));

    let mut sum_a_sq = 0.0;
    let mut peak_f = 0.0;
    let mut peak_p2 = 0.0;
    let mut bin_p2 = vec![0.0_f64; n_half + 1];

    for (k, slot) in bin_p2.iter_mut().enumerate().take(n_half + 1).skip(1) {
        let p2 = buf[k].norm_sqr()
            * scale
            * if k == n_half && n.is_multiple_of(2) {
                0.5
            } else {
                1.0
            };
        *slot = p2;
        let freq = (k as f64) * df;
        let a_lin = 10.0_f64.powf(iec61672_a_weighting_db(freq) / 10.0);
        sum_a_sq += p2 * a_lin;
        if p2 > peak_p2 {
            peak_p2 = p2;
            peak_f = freq;
        }
    }

    let oaspl_dba = spl_db_from_rms(sum_a_sq.sqrt());
    let peak_spl_db = spl_db_from_rms(peak_p2.sqrt());

    let f_factor = 2.0_f64.powf(1.0 / 6.0);
    let mut bands = Vec::new();
    for &fc in ONE_THIRD_OCTAVE_CENTERS_HZ {
        let f_lo = fc / f_factor;
        let f_hi = fc * f_factor;
        let mut band_p2 = 0.0;
        for (k, &p2) in bin_p2.iter().enumerate().skip(1) {
            let f = (k as f64) * df;
            if f >= f_lo && f < f_hi {
                band_p2 += p2;
            }
        }
        if band_p2 > 0.0 {
            bands.push((fc, spl_db_from_rms(band_p2.sqrt())));
        }
    }

    MicAcousticSpectrum {
        p_rms_pa: p_rms,
        oaspl_db,
        oaspl_dba,
        peak_freq_hz: peak_f,
        peak_spl_db,
        third_octave_bands: bands,
    }
}

/// Delay-and-Sum 3D Acoustic Beamforming map over candidate source grid positions `scan_points`
/// using synchronized multi-microphone pressure recordings (`mic_signals[m][t]`).
/// Returns beamforming acoustic power `[Pa^2]` at each candidate point (peak localizes the true noise source).
#[must_use]
pub fn delay_and_sum_beamforming(
    mic_positions: &[[f32; 3]],
    mic_signals: &[Vec<f32>],
    scan_points: &[[f32; 3]],
    dt_s: f64,
    c0_ms: f64,
) -> Vec<f64> {
    let n_mics = mic_positions.len().min(mic_signals.len());
    if n_mics == 0 || dt_s <= 0.0 || c0_ms <= 0.0 {
        return vec![0.0; scan_points.len()];
    }
    let n_steps = mic_signals.iter().map(Vec::len).min().unwrap_or(0);
    if n_steps < 4 {
        return vec![0.0; scan_points.len()];
    }
    let mut power = vec![0.0_f64; scan_points.len()];
    let inv_m = 1.0 / (n_mics as f64);

    for (si, &sp) in scan_points.iter().enumerate() {
        let mut delays = Vec::with_capacity(n_mics);
        let mut min_d = f64::INFINITY;
        for &mp in &mic_positions[..n_mics] {
            let r = (f64::from(mp[0] - sp[0]).powi(2)
                + f64::from(mp[1] - sp[1]).powi(2)
                + f64::from(mp[2] - sp[2]).powi(2))
            .sqrt();
            min_d = min_d.min(r);
            delays.push(r / (c0_ms * dt_s));
        }
        let min_step_delay = min_d / (c0_ms * dt_s);
        let mut acc = 0.0;
        let mut cnt = 0usize;
        for t in 0..n_steps {
            let mut sum_p = 0.0;
            let mut valid = true;
            for m in 0..n_mics {
                let ts = (t as f64) + (delays[m] - min_step_delay);
                if ts < 0.0 || ts >= (n_steps - 1) as f64 {
                    valid = false;
                    break;
                }
                let i0 = ts.floor() as usize;
                let frac = ts - (i0 as f64);
                let p0 = f64::from(mic_signals[m][i0]);
                let p1 = f64::from(mic_signals[m][i0 + 1]);
                sum_p += p0 + frac * (p1 - p0);
            }
            if valid {
                let b = sum_p * inv_m;
                acc += b * b;
                cnt += 1;
            }
        }
        power[si] = acc / (cnt.max(1) as f64);
    }
    power
}

/// GPU Curle / Farassat 1A FW-H Aeroacoustics Evaluator (`shaders/fwh_acoustics.wgsl`).
pub struct GpuFwhAcoustics {
    #[cfg_attr(target_arch = "wasm32", allow(dead_code))]
    gpu: GpuContext,
    #[cfg_attr(target_arch = "wasm32", allow(dead_code))]
    pipeline: wgpu::ComputePipeline,
    #[cfg_attr(target_arch = "wasm32", allow(dead_code))]
    bgl: wgpu::BindGroupLayout,
}

impl GpuFwhAcoustics {
    pub fn new(gpu: GpuContext) -> Result<Self, GpuError> {
        let shader = gpu
            .device
            .create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("fwh_acoustics.wgsl"),
                source: wgpu::ShaderSource::Wgsl(SHADER_FWH_ACOUSTICS.into()),
            });
        let bgl = gpu
            .device
            .create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("fwh-bgl"),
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
                label: Some("fwh-pl"),
                bind_group_layouts: &[&bgl],
                push_constant_ranges: &[],
            });
        let pipeline = gpu
            .device
            .create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("fwh-pipe"),
                layout: Some(&layout),
                module: &shader,
                entry_point: Some("main"),
                compilation_options: Default::default(),
                cache: None,
            });
        Ok(Self { gpu, pipeline, bgl })
    }

    /// Evaluates retarded-time Curle / Farassat 1A acoustic pressures at all `mics` across `num_steps`
    /// from recorded panel pressures `panel_p_history` (`[step][panel]` in Pa).
    #[cfg(not(target_arch = "wasm32"))]
    pub fn evaluate_blocking(
        &self,
        panels: &[AcousticPanelGpu],
        panel_p_history: &[Vec<f32>],
        mics: &[[f32; 3]],
        dt_s: f64,
        c0_ms: f64,
        rho0: f64,
    ) -> Result<Vec<Vec<f32>>, GpuError> {
        let n_panels = panels.len();
        let n_steps = panel_p_history.len();
        let n_mics = mics.len();
        if n_panels == 0 || n_steps < 2 || n_mics == 0 {
            return Ok(vec![vec![0.0; n_steps]; n_mics]);
        }
        // Compute central-difference time derivative dp_s/dtau on host cleanly
        let mut hist_flat = vec![[0.0_f32; 2]; n_steps * n_panels];
        for s in 0..n_steps {
            let sm = s.saturating_sub(1);
            let sp = (s + 1).min(n_steps - 1);
            let inv_dt = 1.0 / (dt_s * ((sp - sm).max(1) as f64));
            for p in 0..n_panels {
                let ps = panel_p_history[s][p];
                let dp = (f64::from(panel_p_history[sp][p]) - f64::from(panel_p_history[sm][p]))
                    * inv_dt;
                hist_flat[s * n_panels + p] = [ps, dp as f32];
            }
        }
        let mics_v4: Vec<[f32; 4]> = mics.iter().map(|m| [m[0], m[1], m[2], 0.0]).collect();

        let u_raw = FwhUniformsRaw {
            num_panels: n_panels as u32,
            num_mics: n_mics as u32,
            num_steps: n_steps as u32,
            _pad0: 0,
            params: [dt_s as f32, c0_ms as f32, rho0 as f32, 0.0],
        };
        let u_buf = self
            .gpu
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("fwh-u"),
                contents: bytemuck::bytes_of(&u_raw),
                usage: wgpu::BufferUsages::UNIFORM,
            });
        let p_buf = self
            .gpu
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("fwh-panels"),
                contents: bytemuck::cast_slice(panels),
                usage: wgpu::BufferUsages::STORAGE,
            });
        let h_buf = self
            .gpu
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("fwh-hist"),
                contents: bytemuck::cast_slice(&hist_flat),
                usage: wgpu::BufferUsages::STORAGE,
            });
        let m_buf = self
            .gpu
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("fwh-mics"),
                contents: bytemuck::cast_slice(&mics_v4),
                usage: wgpu::BufferUsages::STORAGE,
            });
        let total_out = n_mics * n_steps;
        let out_bytes = (total_out * 4) as u64;
        let out_buf = self.gpu.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("fwh-out"),
            size: out_bytes,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let staging = self.gpu.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("fwh-staging"),
            size: out_bytes,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let bg = self
            .gpu
            .device
            .create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("fwh-bg"),
                layout: &self.bgl,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: u_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: p_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: h_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: m_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: out_buf.as_entire_binding(),
                    },
                ],
            });
        let dispatch = dispatch_2d_for_wgs((total_out as u32).div_ceil(64));
        let mut enc = self
            .gpu
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("fwh-eval"),
            });
        {
            let mut cpass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("fwh-pass"),
                timestamp_writes: None,
            });
            cpass.set_pipeline(&self.pipeline);
            cpass.set_bind_group(0, &bg, &[]);
            cpass.dispatch_workgroups(dispatch.0, dispatch.1, 1);
        }
        enc.copy_buffer_to_buffer(&out_buf, 0, &staging, 0, out_bytes);
        self.gpu.queue.submit(Some(enc.finish()));

        let flat: Vec<f32> = self.gpu.read_buffer_blocking(&staging, total_out)?;
        let mut per_mic = Vec::with_capacity(n_mics);
        for m in 0..n_mics {
            per_mic.push(flat[m * n_steps..(m + 1) * n_steps].to_vec());
        }
        Ok(per_mic)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn iec61672_a_weighting_and_fft_spl_and_beamforming_are_exact() {
        // IEC 61672-1 reference: A(1000 Hz) = 0.0 dB, A(100 Hz) = -19.1 dB
        assert!(iec61672_a_weighting_db(1000.0).abs() < 0.05);
        assert!((iec61672_a_weighting_db(100.0) - (-19.14)).abs() < 0.15);

        // Pure 1000 Hz sine wave of RMS 0.2 Pa -> SPL = 80.0 dB, dB(A) ≈ 80.0 dB(A)
        let fs = 16_000.0;
        let dt = 1.0 / fs;
        let amp = 0.2 * 2.0_f64.sqrt();
        let sig: Vec<f32> = (0..1024)
            .map(|i| (amp * (2.0 * PI * 1000.0 * (i as f64) * dt).sin()) as f32)
            .collect();
        let sp = analyze_mic_signal(&sig, dt);
        assert!((sp.oaspl_db - 80.0).abs() < 0.1);
        assert!((sp.oaspl_dba - 80.0).abs() < 0.5);
        assert!((sp.peak_freq_hz - 1000.0).abs() < 20.0);
        assert!(!sp.third_octave_bands.is_empty());

        // Beamforming localizes a point monopole source at (0, 0, 0) cleanly
        let c0 = 343.0;
        let mics: Vec<[f32; 3]> = (0..8)
            .map(|k| {
                let a = 2.0 * PI * (k as f64) / 8.0;
                [2.0 * a.cos() as f32, 2.0 * a.sin() as f32, 1.5]
            })
            .collect();
        let true_src = [0.3_f32, -0.2, 0.0];
        let mic_sigs: Vec<Vec<f32>> = mics
            .iter()
            .map(|mp| {
                let r = ((mp[0] - true_src[0]).powi(2)
                    + (mp[1] - true_src[1]).powi(2)
                    + (mp[2] - true_src[2]).powi(2))
                .sqrt();
                (0..256)
                    .map(|t| {
                        let tau = (t as f64) * dt - f64::from(r) / c0;
                        (2.0 * PI * 1200.0 * tau).sin() as f32
                    })
                    .collect()
            })
            .collect();
        let scans = vec![true_src, [-1.0, 1.0, 0.0], [1.2, 0.9, 0.0]];
        let map = delay_and_sum_beamforming(&mics, &mic_sigs, &scans, dt, c0);
        assert!(map[0] > map[1] * 2.0 && map[0] > map[2] * 2.0);
    }
}
