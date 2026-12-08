//! Shared preset setup & CSV formatting helpers for `SimulationMode::InternalFlow`.

use galecfd_fans::{
    find_fan_preset, DomainWallMode, FanPort, FanSpec, FlowAxis, InternalFlowConfig,
    InternalFlowTelemetry,
};
use galecfd_geo::{GeometryPreset, TransformConfig, VoxelGrid};

/// Complete voxelization + solver configuration derived for an internal-flow run.
#[derive(Clone, Debug)]
pub struct InternalPresetSetup {
    pub internal_flow: InternalFlowConfig,
    pub u_phys: f32,
    pub u_lb: f32,
    pub l_phys: f32,
    pub default_cutaway_z: bool,
    pub default_cutaway_y: Option<f32>,
    pub default_y_slice: Option<f32>,
}

/// Builds deterministic lattice placement (`TransformConfig`) for internal-flow presets and custom meshes.
#[must_use]
pub fn build_internal_transform(
    preset: Option<GeometryPreset>,
    nx: u32,
    ny: u32,
    nz: u32,
    aoa_deg: f32,
) -> TransformConfig {
    let clean_aoa = if aoa_deg.is_finite() {
        aoa_deg.clamp(-90.0, 90.0)
    } else {
        0.0
    };
    match preset {
        Some(GeometryPreset::PrinterDuct5015) => TransformConfig {
            pitch_aoa_deg: clean_aoa,
            target_length_lb: Some((0.56 * nx as f32).max(16.0)),
            center_lb: Some([0.44 * nx as f32, 0.52 * ny as f32, 0.5 * (nz - 1) as f32]),
            ..Default::default()
        },
        Some(GeometryPreset::ServerChassis2U) => TransformConfig {
            pitch_aoa_deg: clean_aoa,
            target_length_lb: Some((0.86 * nx as f32).max(24.0)),
            center_lb: Some([
                0.50 * nx as f32,
                0.50 * (ny.saturating_sub(1)) as f32,
                0.50 * (nz.saturating_sub(1)) as f32,
            ]),
            ..Default::default()
        },
        _ => TransformConfig {
            pitch_aoa_deg: clean_aoa,
            ..Default::default()
        },
    }
}

/// Derives fan port placements, true `dx_phys_override`, and ambient/wall domain boundary modes.
#[must_use]
pub fn build_internal_flow_setup(
    preset: Option<GeometryPreset>,
    voxel: &VoxelGrid,
    fan_override: Option<FanSpec>,
    pwm_pct: f32,
    axis_override: Option<FlowAxis>,
    custom_center_norm: Option<[f32; 3]>,
) -> InternalPresetSetup {
    let pwm = if pwm_pct.is_finite() {
        pwm_pct.clamp(20.0, 100.0)
    } else {
        100.0
    };
    let bmin = voxel.transformed_mesh.bounds_min;
    let bmax = voxel.transformed_mesh.bounds_max;
    let nx_f = (voxel.nx.saturating_sub(1)).max(1) as f32;
    let ny_f = (voxel.ny.saturating_sub(1)).max(1) as f32;
    let nz_f = (voxel.nz.saturating_sub(1)).max(1) as f32;

    match preset {
        Some(GeometryPreset::PrinterDuct5015) => {
            let fan = fan_override.unwrap_or_else(|| {
                find_fan_preset("5015").unwrap_or_else(|| FanPort::default_blower_5015().fan)
            });
            let scale = ((bmax[0] - bmin[0]).max(1.0)) / 0.088_f32;
            let dx_m = (1.0 / f64::from(scale)).max(1.0e-5);
            let x0 = bmin[0] + 0.042 * scale;
            let y0 = bmin[1] + 0.0285 * scale;
            let z0 = 0.5 * (bmin[2] + bmax[2]);
            let default_center = [
                ((x0 - 0.039 * scale) / nx_f).clamp(0.02, 0.98),
                ((y0 + 0.0168 * scale) / ny_f).clamp(0.02, 0.98),
                (z0 / nz_f).clamp(0.02, 0.98),
            ];
            let center = custom_center_norm
                .map(|c| {
                    [
                        c[0].clamp(0.0, 1.0),
                        c[1].clamp(0.0, 1.0),
                        c[2].clamp(0.0, 1.0),
                    ]
                })
                .unwrap_or(default_center);
            let axis = axis_override.unwrap_or(FlowAxis::PosX);
            let mut port = FanPort::new(fan.clone(), center, axis, pwm);
            port.has_suction = true;
            let u_phys = fan.open_air_velocity_ms(pwm) as f32;
            let u_lb = fan.recommended_u_lb(pwm);
            InternalPresetSetup {
                internal_flow: InternalFlowConfig {
                    face_modes: [DomainWallMode::AmbientOutlet; 6],
                    ports: vec![port],
                    dx_phys_override: Some(dx_m),
                    pq_relaxation: 0.35,
                },
                u_phys,
                u_lb,
                l_phys: 0.020,
                default_cutaway_z: true,
                default_cutaway_y: None,
                default_y_slice: None,
            }
        }
        Some(GeometryPreset::ServerChassis2U) => {
            let fan = fan_override.unwrap_or_else(|| {
                find_fan_preset("8038").unwrap_or_else(|| FanPort::default_blower_5015().fan)
            });
            let scale = ((bmax[0] - bmin[0]).max(1.0)) / 0.56_f32;
            let dx_m = (1.0 / f64::from(scale)).max(1.0e-5);
            let x0 = 0.5 * (bmin[0] + bmax[0]);
            let y0 = 0.5 * (bmin[1] + bmax[1]);
            let z0 = 0.5 * (bmin[2] + bmax[2]);
            let axis = axis_override.unwrap_or(FlowAxis::PosX);
            let (cx_norm, cy_norm, cz_shift) = if let Some(c) = custom_center_norm {
                (
                    c[0].clamp(0.02, 0.98),
                    c[1].clamp(0.02, 0.98),
                    (c[2].clamp(0.0, 1.0) - 0.5) * nz_f,
                )
            } else {
                (
                    ((x0 - 0.108 * scale) / nx_f).clamp(0.02, 0.98),
                    (y0 / ny_f).clamp(0.02, 0.98),
                    0.0,
                )
            };
            let ports: Vec<FanPort> = [-0.086_f32, 0.0_f32, 0.086_f32]
                .into_iter()
                .map(|z_off| {
                    let cz = ((z0 + z_off * scale + cz_shift) / nz_f).clamp(0.02, 0.98);
                    let mut port = FanPort::new(fan.clone(), [cx_norm, cy_norm, cz], axis, pwm);
                    port.has_suction = true;
                    port
                })
                .collect();
            let u_phys = fan.open_air_velocity_ms(pwm) as f32;
            let u_lb = fan.recommended_u_lb(pwm);
            InternalPresetSetup {
                internal_flow: InternalFlowConfig {
                    face_modes: [
                        DomainWallMode::AmbientOutlet,
                        DomainWallMode::AmbientOutlet,
                        DomainWallMode::NoSlip,
                        DomainWallMode::NoSlip,
                        DomainWallMode::NoSlip,
                        DomainWallMode::NoSlip,
                    ],
                    ports,
                    dx_phys_override: Some(dx_m),
                    pq_relaxation: 0.35,
                },
                u_phys,
                u_lb,
                l_phys: 0.080,
                default_cutaway_z: false,
                default_cutaway_y: Some(0.62),
                default_y_slice: Some(0.50),
            }
        }
        _ => {
            let fan = fan_override.unwrap_or_else(|| {
                find_fan_preset("5015").unwrap_or_else(|| FanPort::default_blower_5015().fan)
            });
            let axis = axis_override.unwrap_or(FlowAxis::PosX);
            let default_center = match axis {
                FlowAxis::PosX => [0.0, 0.5, 0.5],
                FlowAxis::NegX => [1.0, 0.5, 0.5],
                FlowAxis::PosY => [0.5, 0.0, 0.5],
                FlowAxis::NegY => [0.5, 1.0, 0.5],
                FlowAxis::PosZ => [0.5, 0.5, 0.0],
                FlowAxis::NegZ => [0.5, 0.5, 1.0],
            };
            let center = custom_center_norm
                .map(|c| {
                    [
                        c[0].clamp(0.0, 1.0),
                        c[1].clamp(0.0, 1.0),
                        c[2].clamp(0.0, 1.0),
                    ]
                })
                .unwrap_or(default_center);
            let pair = axis.pair_index() as usize;
            let on_boundary = center[pair] <= 0.02 || center[pair] >= 0.98;
            let mut face_modes = [DomainWallMode::NoSlip; 6];
            let outlet_idx = match axis {
                FlowAxis::PosX => 1,
                FlowAxis::NegX => 0,
                FlowAxis::PosY => 3,
                FlowAxis::NegY => 2,
                FlowAxis::PosZ => 5,
                FlowAxis::NegZ => 4,
            };
            face_modes[outlet_idx] = DomainWallMode::AmbientOutlet;
            if !on_boundary {
                face_modes[axis.index() as usize] = DomainWallMode::AmbientOutlet;
            }
            let mut port = FanPort::new(fan.clone(), center, axis, pwm);
            port.has_suction = !on_boundary;
            let l_phys = (fan.shape.hydraulic_diameter_m() as f32).max(0.005);
            let u_phys = fan.open_air_velocity_ms(pwm) as f32;
            let u_lb = fan.recommended_u_lb(pwm);
            InternalPresetSetup {
                internal_flow: InternalFlowConfig {
                    face_modes,
                    ports: vec![port],
                    dx_phys_override: None,
                    pq_relaxation: 0.35,
                },
                u_phys,
                u_lb,
                l_phys: l_phys.max(0.005),
                default_cutaway_z: false,
                default_cutaway_y: None,
                default_y_slice: None,
            }
        }
    }
}

/// Formats internal-flow P–Q telemetry rows into RFC-4180 CSV text (shared by CLI, desktop, and WASM).
#[must_use]
pub fn format_internal_telemetry_csv(samples: &[InternalFlowTelemetry]) -> String {
    use std::fmt::Write;
    let mut out = String::from(
        "step,flow_cfm,flow_m3h,flow_lpm,flow_pct_qmax,delta_p_pa,delta_p_mmh2o,mean_exit_vel_ms,peak_exit_vel_ms,channel_re,operating_u_lb,fan_rho_mean,ambient_rho_mean\n",
    );
    for t in samples {
        let _ = writeln!(
            out,
            "{},{:.4},{:.4},{:.3},{:.2},{:.3},{:.4},{:.4},{:.4},{:.1},{:.6},{:.6},{:.6}",
            t.step,
            t.flow_cfm,
            t.flow_m3h,
            t.flow_lpm,
            t.flow_pct_qmax,
            t.delta_p_pa,
            t.delta_p_mmh2o,
            t.mean_exit_vel_ms,
            t.peak_exit_vel_ms,
            t.channel_re,
            t.operating_u_lb,
            t.fan_rho_mean,
            t.ambient_rho_mean
        );
    }
    out
}

/// Writes internal-flow telemetry CSV to disk on native targets.
#[cfg(not(target_arch = "wasm32"))]
pub fn write_internal_telemetry_csv(
    path: &std::path::Path,
    samples: &[InternalFlowTelemetry],
) -> std::io::Result<()> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)?;
        }
    }
    std::fs::write(path, format_internal_telemetry_csv(samples))
}
