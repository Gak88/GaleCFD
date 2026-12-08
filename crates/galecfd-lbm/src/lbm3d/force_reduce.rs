#[cfg(not(target_arch = "wasm32"))]
use super::config::Lbm3dStats;
use super::config::{ForceSample, TotalReduceRaw};
use super::solver::Lbm3dSolver;
#[cfg(not(target_arch = "wasm32"))]
use super::solver::SolverBackend;
use crate::gpu::GpuError;
#[cfg(not(target_arch = "wasm32"))]
use galecfd_fans::InternalFlowTelemetry;
use galecfd_project::SimulationMode;
use std::sync::mpsc;
use web_time::Instant;

impl Lbm3dSolver {
    pub fn schedule_force_readback(&mut self) {
        if self.pending_force_rx.is_some() {
            return;
        }
        let slot = self.staging_slot;
        if self.staging_mapped[slot] {
            return;
        }
        self.staging_slot ^= 1;

        let mut encoder = self
            .gpu
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("force-copy"),
            });
        encoder.copy_buffer_to_buffer(
            &self.total_reduce_buffer,
            0,
            &self.force_staging[slot],
            0,
            std::mem::size_of::<TotalReduceRaw>() as u64,
        );
        self.gpu.queue.submit(Some(encoder.finish()));

        let slice = self.force_staging[slot].slice(..);
        let (tx, rx) = mpsc::channel();
        let step = self.step_count;
        self.staging_mapped[slot] = true;
        slice.map_async(wgpu::MapMode::Read, move |res| {
            let _ = tx.send(res);
        });
        self.pending_force_rx = Some((step, slot, rx));
    }

    pub fn poll_force_sample(&mut self) -> Option<ForceSample> {
        let _ = self.gpu.device.poll(wgpu::PollType::Poll);
        let (step, slot, rx) = self.pending_force_rx.take()?;
        match rx.try_recv() {
            Ok(Ok(())) => {
                let raw = {
                    let data = self.force_staging[slot].slice(..).get_mapped_range();
                    *bytemuck::from_bytes::<TotalReduceRaw>(&data)
                };
                self.force_staging[slot].unmap();
                self.staging_mapped[slot] = false;
                if self.config.simulation_mode == SimulationMode::InternalFlow {
                    self.apply_internal_flow_sample(step, raw);
                }
                Some(self.raw_to_force_sample(step, raw))
            }
            Ok(Err(_)) | Err(mpsc::TryRecvError::Disconnected) => {
                self.staging_mapped[slot] = false;
                None
            }
            Err(mpsc::TryRecvError::Empty) => {
                self.pending_force_rx = Some((step, slot, rx));
                None
            }
        }
    }

    #[cfg(not(target_arch = "wasm32"))]
    pub fn step_and_update_internal_flow(
        &mut self,
        steps: u32,
    ) -> Result<(ForceSample, InternalFlowTelemetry), GpuError> {
        self.flush_pending_readback();
        if steps == 0 {
            return Ok((
                ForceSample {
                    step: self.step_count,
                    reynolds: self.config.effective_reynolds(),
                    ..Default::default()
                },
                self.last_internal_telemetry.unwrap_or_default(),
            ));
        }
        let slot = self.staging_slot;
        self.staging_slot ^= 1;
        let mut enc = self
            .gpu
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("d3q19-internal-step"),
            });
        if steps <= 60 {
            self.step_in_encoder(&mut enc, steps, true);
        } else {
            self.step_batch(steps - 1, false)?;
            self.step_in_encoder(&mut enc, 1, true);
        }
        enc.copy_buffer_to_buffer(
            &self.total_reduce_buffer,
            0,
            &self.force_staging[slot],
            0,
            std::mem::size_of::<TotalReduceRaw>() as u64,
        );
        self.gpu.queue.submit(Some(enc.finish()));
        let raw: Vec<TotalReduceRaw> = self
            .gpu
            .read_buffer_blocking(&self.force_staging[slot], 1)?;
        let telem = self.apply_internal_flow_sample(self.step_count, raw[0]);
        let sample = self.raw_to_force_sample(self.step_count, raw[0]);
        Ok((sample, telem))
    }

    pub(super) fn raw_to_force_sample(&mut self, step: u64, raw: TotalReduceRaw) -> ForceSample {
        let fx_lb = f64::from(raw.fx);
        let fy_lb = f64::from(raw.fy);
        let fz_lb = f64::from(raw.fz);
        let mx_lb = f64::from(raw.mx);
        let my_lb = f64::from(raw.my);
        let mz_lb = f64::from(raw.mz);
        let a_ref = self.config.active_area_lb();
        let u_lb = f64::from(self.config.u_lb.max(1e-4));
        let q_dyn = 0.5 * u_lb * u_lb * a_ref;
        let l_char_lb = f64::from(self.config.char_length_lb.max(1.0));
        let q_mom = (q_dyn * l_char_lb).max(1.0e-18);

        let cd = fx_lb / q_dyn;
        let cl = fy_lb / q_dyn;
        let cs_side = fz_lb / q_dyn;
        let cm_x = mx_lb / q_mom;
        let cm_y = my_lb / q_mom;
        let cm_z = mz_lb / q_mom;
        let l_over_d = if cd.abs() > 1e-6 { cl / cd } else { 0.0 };

        let (dx_m, dt, force_scale_n) = self.config.physical_scales();
        let drag_n = fx_lb * force_scale_n;
        let lift_n = fy_lb * force_scale_n;
        let side_n = fz_lb * force_scale_n;
        let moment_scale_nm = force_scale_n * dx_m;
        let moment_x_nm = mx_lb * moment_scale_nm;
        let moment_y_nm = my_lb * moment_scale_nm;
        let moment_z_nm = mz_lb * moment_scale_nm;
        let center_x_lb = 0.5 * f64::from(self.config.nx);
        let x_cp_lb = (fy_lb.abs() > 1.0e-9).then(|| center_x_lb + mz_lb / fy_lb);
        let time_s = (step as f64) * dt;

        let mass = f64::from(raw.mass);
        let mass_drift_pct = if self.initial_mass > 0.0 {
            ((mass - self.initial_mass) / self.initial_mass).abs() * 100.0
        } else {
            0.0
        };

        if self.config.fluid.is_liquid
            && !self.warned_liquid_compressibility
            && mass_drift_pct > 5.0
        {
            log::warn!(
                "Liquid fluid `{}` domain mass drift {:.2}% exceeds +/-5% weakly-compressible LBM density bound; reduce u_lb/dP — cavitation and liquid compressibility are not modeled.",
                self.config.fluid.name,
                mass_drift_pct
            );
            self.warned_liquid_compressibility = true;
        }

        ForceSample {
            step,
            time_s,
            fx_lb,
            fy_lb,
            fz_lb,
            mx_lb,
            my_lb,
            mz_lb,
            drag_n,
            lift_n,
            side_n,
            moment_x_nm,
            moment_y_nm,
            moment_z_nm,
            cd,
            cl,
            cs_side,
            cm_x,
            cm_y,
            cm_z,
            x_cp_lb,
            l_over_d,
            reynolds: self.config.effective_reynolds(),
            mach: f64::from(self.config.u_phys.abs())
                / self.config.fluid.speed_of_sound_ms.max(1.0e-6),
            mass_drift_pct,
            bad_cells: raw.bad_count,
        }
    }

    #[cfg(not(target_arch = "wasm32"))]
    pub fn step_and_sample_force(&mut self, steps: u32) -> Result<ForceSample, GpuError> {
        self.flush_pending_readback();
        if steps == 0 {
            return Ok(ForceSample {
                step: self.step_count,
                reynolds: self.config.effective_reynolds(),
                ..Default::default()
            });
        }

        let slot = self.staging_slot;
        self.staging_slot ^= 1;
        let is_aa = matches!(self.backend, SolverBackend::Aa(_));
        if is_aa && steps <= 60 {
            let mut encoder =
                self.gpu
                    .device
                    .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                        label: Some("d3q19-step-sample-single"),
                    });
            self.step_in_encoder(&mut encoder, steps, true);
            encoder.copy_buffer_to_buffer(
                &self.total_reduce_buffer,
                0,
                &self.force_staging[slot],
                0,
                std::mem::size_of::<TotalReduceRaw>() as u64,
            );
            self.gpu.queue.submit(Some(encoder.finish()));
        } else if steps > 1 {
            self.step_batch(steps - 1, false)?;
            let mut enc2 =
                self.gpu
                    .device
                    .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                        label: Some("d3q19-step-sample-last"),
                    });
            self.step_in_encoder(&mut enc2, 1, true);
            enc2.copy_buffer_to_buffer(
                &self.total_reduce_buffer,
                0,
                &self.force_staging[slot],
                0,
                std::mem::size_of::<TotalReduceRaw>() as u64,
            );
            self.gpu.queue.submit(Some(enc2.finish()));
        } else {
            let mut encoder =
                self.gpu
                    .device
                    .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                        label: Some("d3q19-step-sample"),
                    });
            self.step_in_encoder(&mut encoder, 1, true);
            encoder.copy_buffer_to_buffer(
                &self.total_reduce_buffer,
                0,
                &self.force_staging[slot],
                0,
                std::mem::size_of::<TotalReduceRaw>() as u64,
            );
            self.gpu.queue.submit(Some(encoder.finish()));
        }

        let raw: Vec<TotalReduceRaw> = self
            .gpu
            .read_buffer_blocking(&self.force_staging[slot], 1)?;
        Ok(self.raw_to_force_sample(self.step_count, raw[0]))
    }

    #[cfg(not(target_arch = "wasm32"))]
    pub(crate) fn read_last_force_blocking(&mut self) -> Result<ForceSample, GpuError> {
        self.flush_pending_readback();
        let slot = self.staging_slot;
        self.staging_slot ^= 1;
        let mut encoder = self
            .gpu
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("d3q19-read-last-force"),
            });
        encoder.copy_buffer_to_buffer(
            &self.total_reduce_buffer,
            0,
            &self.force_staging[slot],
            0,
            std::mem::size_of::<TotalReduceRaw>() as u64,
        );
        self.gpu.queue.submit(Some(encoder.finish()));
        let raw: Vec<TotalReduceRaw> = self
            .gpu
            .read_buffer_blocking(&self.force_staging[slot], 1)?;
        Ok(self.raw_to_force_sample(self.step_count, raw[0]))
    }

    pub fn step_batch(&mut self, steps: u32, sync: bool) -> Result<(), GpuError> {
        if steps == 0 {
            return Ok(());
        }
        let t0 = Instant::now();
        let mut remaining = steps;
        while remaining > 0 {
            let ramping = (self.u_prev_lb - self.config.u_lb).abs() > 1e-6
                && self.step_count < self.ramp_start_step + u64::from(self.ramp_steps);
            let batch = if ramping {
                1
            } else {
                // Keep batches bounded per CommandEncoder while minimizing per-submit overhead
                remaining.min(64)
            };
            let mut encoder =
                self.gpu
                    .device
                    .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                        label: Some("d3q19-batch"),
                    });
            self.step_in_encoder(&mut encoder, batch, false);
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
                let cells = (self.config.nx as f64)
                    * (self.config.ny as f64)
                    * (self.config.nz as f64)
                    * (steps as f64);
                self.last_mlups = cells / (elapsed * 1e6);
            }
        }
        #[cfg(target_arch = "wasm32")]
        let _ = (t0, sync);

        Ok(())
    }

    #[cfg(not(target_arch = "wasm32"))]
    pub fn read_macro_field(&self) -> Result<Vec<[f32; 4]>, GpuError> {
        let n = (self.config.nx as usize) * (self.config.ny as usize) * (self.config.nz as usize);
        let bytes = (n * std::mem::size_of::<[f32; 4]>()) as u64;
        let staging_macro = self.gpu.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("d3q19-macro-staging"),
            size: bytes,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut encoder = self
            .gpu
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("d3q19-readback"),
            });
        encoder.copy_buffer_to_buffer(&self.macro_buffer, 0, &staging_macro, 0, bytes);
        self.gpu.queue.submit(Some(encoder.finish()));

        self.gpu.read_buffer_blocking(&staging_macro, n)
    }

    #[cfg(not(target_arch = "wasm32"))]
    pub fn read_fluid_density_extrema(&self, sdf: &[f32]) -> Result<Option<(f32, f32)>, GpuError> {
        let data = self.read_macro_field()?;
        Ok(fluid_density_extrema(&data, sdf))
    }

    #[cfg(not(target_arch = "wasm32"))]
    pub fn read_stats(&self, sdf: &[f32]) -> Result<Lbm3dStats, GpuError> {
        let data = self.read_macro_field()?;
        if sdf.len() != data.len() {
            return Err(GpuError::Validation(format!(
                "read_stats SDF length {} != macro length {}",
                sdf.len(),
                data.len()
            )));
        }
        let mut mass = 0.0_f64;
        let mut bad_cells = 0usize;
        for (idx, cell) in data.iter().enumerate() {
            let ux = cell[0];
            let uy = cell[1];
            let uz = cell[2];
            let rho = cell[3];
            if !ux.is_finite()
                || !uy.is_finite()
                || !uz.is_finite()
                || !rho.is_finite()
                || rho <= 0.0
            {
                bad_cells += 1;
            } else if sdf[idx] >= 0.0 {
                mass += rho as f64;
            }
        }
        let mass_drift_pct = if self.initial_mass > 0.0 {
            ((mass - self.initial_mass) / self.initial_mass).abs() * 100.0
        } else {
            0.0
        };
        Ok(Lbm3dStats {
            step: self.step_count,
            mlups: self.last_mlups,
            total_mass: mass,
            mass_drift_pct,
            bad_cells,
            vram_bytes: self.vram_bytes,
        })
    }

    #[must_use]
    pub fn num_partials(&self) -> u32 {
        self.num_partials
    }
}

/// Compute `(min_rho_lb, max_rho_lb)` across all valid fluid cells (`sdf[i] >= 0.0`)
/// from a downloaded macroscopic field `[ux, uy, uz, rho]`.
#[must_use]
pub fn fluid_density_extrema(macro_field: &[[f32; 4]], sdf: &[f32]) -> Option<(f32, f32)> {
    if macro_field.len() != sdf.len() {
        return None;
    }
    let mut min_rho = f32::INFINITY;
    let mut max_rho = f32::NEG_INFINITY;
    for (cell, &d) in macro_field.iter().zip(sdf.iter()) {
        let rho = cell[3];
        if d >= 0.0 && rho.is_finite() && rho > 0.0 {
            min_rho = min_rho.min(rho);
            max_rho = max_rho.max(rho);
        }
    }
    if min_rho.is_finite() && max_rho.is_finite() {
        Some((min_rho, max_rho))
    } else {
        None
    }
}
