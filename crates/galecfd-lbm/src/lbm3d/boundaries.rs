use super::config::{AaUniforms, BoundaryLinkRaw, FanPortGpu, FanPortsUniform, Lbm3dConfig};
use super::solver::Lbm3dSolver;
use crate::fans::{cfm_to_m3s, FanShape};
use crate::fluid::FluidSpec;
use crate::lattice::{D3Q19_E, D3Q19_OPP};
use crate::porous::{
    DuctBoundaryConfig, DuctInletMode, DuctOutletMode, MultiZoneUniform, PorousShape, PorousZone,
    PorousZoneGpu, MAX_POROUS_ZONES,
};
use bytemuck::Zeroable;
use galecfd_fans::{DomainWallMode, FanPort, FanPortRole, InternalFlowTelemetry, MAX_FAN_PORTS};
use galecfd_geo::SurfaceBoundaryHints;
use galecfd_project::{CollisionModel, GroundMode, SimulationMode, TurbulenceModel};
use std::collections::HashSet;

impl Lbm3dSolver {
    pub(super) fn build_active_tiles(config: &Lbm3dConfig, sdf: &[f32]) -> Vec<u32> {
        let (nx, ny, nz) = (config.nx, config.ny, config.nz);
        let nx_tiles = nx.div_ceil(64);
        let mut tiles = Vec::with_capacity((nx_tiles * ny * nz) as usize);

        let port_boxes: Vec<[f32; 6]> = if config.simulation_mode == SimulationMode::InternalFlow {
            config
                .internal_flow
                .ports
                .iter()
                .take(MAX_FAN_PORTS)
                .map(|port| {
                    let (c, ra, rb, _, shape_kind, plane, has_suc) =
                        Self::compute_port_geometry(config, port);
                    let r_pad = ra.max(rb) + 1.5;
                    let pad_n = if has_suc { 1.5 } else { 0.5 };
                    match port.axis.pair_index() {
                        0 => [
                            plane as f32 - pad_n,
                            plane as f32 + pad_n,
                            c[1] - r_pad,
                            c[1] + r_pad,
                            c[2] - r_pad,
                            c[2] + r_pad,
                        ],
                        1 => [
                            c[0] - r_pad,
                            c[0] + r_pad,
                            plane as f32 - pad_n,
                            plane as f32 + pad_n,
                            c[2] - r_pad,
                            c[2] + r_pad,
                        ],
                        _ => {
                            let _ = shape_kind;
                            [
                                c[0] - r_pad,
                                c[0] + r_pad,
                                c[1] - r_pad,
                                c[1] + r_pad,
                                plane as f32 - pad_n,
                                plane as f32 + pad_n,
                            ]
                        }
                    }
                })
                .collect()
        } else {
            Vec::new()
        };

        for z in 0..nz {
            let z_int = z >= 1 && z + 1 < nz;
            for y in 0..ny {
                let y_int = y >= 1 && y + 1 < ny;
                for tx in 0..nx_tiles {
                    let x0 = tx * 64;
                    let x1 = (x0 + 64).min(nx);
                    let x_int = x0 >= 1 && x0 + 64 < nx;
                    let row_base = (nx * (y + ny * z)) as usize;

                    let mut any_fluid = false;
                    let mut all_far_fluid = x_int && y_int && z_int;
                    for &d in &sdf[row_base + x0 as usize..row_base + x1 as usize] {
                        if d >= 0.0 {
                            any_fluid = true;
                        }
                        if d < 2.2 {
                            all_far_fluid = false;
                        }
                    }
                    if !any_fluid {
                        continue;
                    }
                    if all_far_fluid && !port_boxes.is_empty() {
                        let xf0 = x0 as f32;
                        let xf1 = (x1.saturating_sub(1)) as f32;
                        let yf = y as f32;
                        let zf = z as f32;
                        for b in &port_boxes {
                            if xf1 >= b[0]
                                && xf0 <= b[1]
                                && yf >= b[2]
                                && yf <= b[3]
                                && zf >= b[4]
                                && zf <= b[5]
                            {
                                all_far_fluid = false;
                                break;
                            }
                        }
                    }
                    let flag = u32::from(!all_far_fluid);
                    let packed =
                        (tx & 0xff) | ((y & 0x7ff) << 8) | ((z & 0x7ff) << 19) | (flag << 30);
                    tiles.push(packed);
                }
            }
        }
        tiles
    }

    pub(super) fn build_boundary_links_with_hints(
        config: &Lbm3dConfig,
        sdf: &[f32],
        body_ids: Option<&[u16]>,
        hints: Option<&SurfaceBoundaryHints>,
    ) -> (Vec<BoundaryLinkRaw>, u32, u32) {
        let (nx, ny, nz) = (config.nx, config.ny, config.nz);
        let nx_i = nx as i32;
        let ny_i = ny as i32;
        let nz_i = nz as i32;
        let idx3 = |x: i32, y: i32, z: i32| -> usize {
            (x as u32 + nx * (y as u32 + ny * z as u32)) as usize
        };
        let wrap = |c: i32, dim: i32, periodic: bool| -> Option<i32> {
            if periodic {
                Some(c.rem_euclid(dim))
            } else if c >= 0 && c < dim {
                Some(c)
            } else {
                None
            }
        };

        // Directed step `(cell_idx, step_dir_q)` that crosses a sub-voxel thin baffle
        // so Bouzidi `ff`/`fff` stencils never reach across a thin sheet/trailing edge.
        let mut baffle_steps: HashSet<(u32, u8)> = HashSet::new();
        if let Some(h) = hints {
            baffle_steps.reserve(h.thin_baffles.len() * 2);
            for b in &h.thin_baffles {
                let q = b.q as usize;
                if (1..19).contains(&q) {
                    let opp = D3Q19_OPP[q] as u8;
                    // Moving from fluid_idx along +c_{opp} hits other_idx across the baffle
                    baffle_steps.insert((b.fluid_idx, opp));
                    // Moving from other_idx along +c_q hits fluid_idx across the baffle
                    baffle_steps.insert((b.other_idx, b.q));
                }
            }
        }

        let mut links = Vec::new();
        let mut exact_normal_count = 0_u32;
        let mut thin_baffle_count = 0_u32;

        for z in 0..nz_i {
            for y in 0..ny_i {
                for x in 0..nx_i {
                    let idx = idx3(x, y, z);
                    let d_here = sdf[idx];
                    if d_here < 0.0 {
                        continue;
                    }
                    let exact_n = hints.and_then(|h| h.normal_for_cell(idx as u32));
                    for q in 1..19 {
                        let [ex, ey, ez] = D3Q19_E[q];
                        let Some(sx) = wrap(x - ex, nx_i, config.x_periodic) else {
                            continue;
                        };
                        let Some(sy) = wrap(y - ey, ny_i, config.y_periodic) else {
                            continue;
                        };
                        let Some(sz) = wrap(z - ez, nz_i, config.z_periodic) else {
                            continue;
                        };
                        let s_idx = idx3(sx, sy, sz);
                        let d_nb = sdf[s_idx];
                        if d_nb < 0.0 {
                            let qw = (d_here / (d_here - d_nb).max(1.0e-5)).clamp(0.02, 1.0);
                            let ff_idx = if baffle_steps.contains(&(idx as u32, q as u8)) {
                                u32::MAX
                            } else {
                                match (
                                    wrap(x + ex, nx_i, config.x_periodic),
                                    wrap(y + ey, ny_i, config.y_periodic),
                                    wrap(z + ez, nz_i, config.z_periodic),
                                ) {
                                    (Some(fx), Some(fy), Some(fz)) => {
                                        let id = idx3(fx, fy, fz);
                                        if sdf[id] >= 0.0 {
                                            id as u32
                                        } else {
                                            u32::MAX
                                        }
                                    }
                                    _ => u32::MAX,
                                }
                            };
                            let fff_idx = if ff_idx != u32::MAX
                                && !baffle_steps.contains(&(ff_idx, q as u8))
                            {
                                match (
                                    wrap(x + 2 * ex, nx_i, config.x_periodic),
                                    wrap(y + 2 * ey, ny_i, config.y_periodic),
                                    wrap(z + 2 * ez, nz_i, config.z_periodic),
                                ) {
                                    (Some(fx), Some(fy), Some(fz)) => {
                                        let id = idx3(fx, fy, fz);
                                        if sdf[id] >= 0.0 {
                                            id as u32
                                        } else {
                                            u32::MAX
                                        }
                                    }
                                    _ => u32::MAX,
                                }
                            } else {
                                u32::MAX
                            };

                            let bid = body_ids
                                .and_then(|b| b.get(s_idx).copied())
                                .filter(|&v| v > 0)
                                .unwrap_or(1) as u32;
                            let (nx_w, ny_w, nz_w, link_flags) = if let Some(n) = exact_n {
                                exact_normal_count += 1;
                                (n[0], n[1], n[2], 1_u32)
                            } else {
                                (0.0, 0.0, 0.0, 0_u32)
                            };
                            links.push(BoundaryLinkRaw {
                                fluid_idx: idx as u32,
                                solid_idx: s_idx as u32,
                                ff_idx,
                                fff_idx,
                                q: q as u32,
                                opp_q: D3Q19_OPP[q] as u32,
                                qw,
                                body_id: bid,
                                nx_w,
                                ny_w,
                                nz_w,
                                link_flags,
                            });
                        }
                    }
                }
            }
        }

        // Append double-sided sub-voxel thin baffle links (fluid-to-fluid edges cut by thin geometry)
        if let Some(h) = hints {
            let n_total = (nx as usize) * (ny as usize) * (nz as usize);
            for b in &h.thin_baffles {
                let q = b.q as usize;
                let fi = b.fluid_idx as usize;
                let oi = b.other_idx as usize;
                if !(1..19).contains(&q) || fi >= n_total || oi >= n_total {
                    continue;
                }
                if sdf[fi] < 0.0 || sdf[oi] < 0.0 {
                    continue;
                }
                let x = (b.fluid_idx % nx) as i32;
                let tmp = b.fluid_idx / nx;
                let y = (tmp % ny) as i32;
                let z = (tmp / ny) as i32;
                let [ex, ey, ez] = D3Q19_E[q];

                let ff_idx = if baffle_steps.contains(&(b.fluid_idx, b.q)) {
                    u32::MAX
                } else {
                    match (
                        wrap(x + ex, nx_i, config.x_periodic),
                        wrap(y + ey, ny_i, config.y_periodic),
                        wrap(z + ez, nz_i, config.z_periodic),
                    ) {
                        (Some(fx), Some(fy), Some(fz)) => {
                            let id = idx3(fx, fy, fz);
                            if sdf[id] >= 0.0 {
                                id as u32
                            } else {
                                u32::MAX
                            }
                        }
                        _ => u32::MAX,
                    }
                };
                let fff_idx = if ff_idx != u32::MAX && !baffle_steps.contains(&(ff_idx, b.q)) {
                    match (
                        wrap(x + 2 * ex, nx_i, config.x_periodic),
                        wrap(y + 2 * ey, ny_i, config.y_periodic),
                        wrap(z + 2 * ez, nz_i, config.z_periodic),
                    ) {
                        (Some(fx), Some(fy), Some(fz)) => {
                            let id = idx3(fx, fy, fz);
                            if sdf[id] >= 0.0 {
                                id as u32
                            } else {
                                u32::MAX
                            }
                        }
                        _ => u32::MAX,
                    }
                } else {
                    u32::MAX
                };

                exact_normal_count += 1;
                thin_baffle_count += 1;
                links.push(BoundaryLinkRaw {
                    fluid_idx: b.fluid_idx,
                    solid_idx: b.other_idx,
                    ff_idx,
                    fff_idx,
                    q: q as u32,
                    opp_q: D3Q19_OPP[q] as u32,
                    qw: b.qw.clamp(0.02, 0.98),
                    body_id: b.body_id.max(1) as u32,
                    nx_w: b.normal[0],
                    ny_w: b.normal[1],
                    nz_w: b.normal[2],
                    link_flags: 3, // bit0: exact normal | bit1: double-sided thin baffle
                });
            }
        }

        (links, exact_normal_count, thin_baffle_count)
    }

    pub(super) fn build_boundary_links_with_bodies(
        config: &Lbm3dConfig,
        sdf: &[f32],
        body_ids: Option<&[u16]>,
    ) -> Vec<BoundaryLinkRaw> {
        Self::build_boundary_links_with_hints(config, sdf, body_ids, None).0
    }

    pub(super) fn build_aa_uniform(
        &self,
        step_val: u64,
        parity: u32,
        write_macro: bool,
        collect_forces: bool,
    ) -> AaUniforms {
        let aa = &self.aa;
        let n = (self.config.nx * self.config.ny * self.config.nz).max(1);
        let turb_bits: u32 = match self.config.effective_turbulence() {
            TurbulenceModel::None => 0,
            TurbulenceModel::Smagorinsky => 1,
            TurbulenceModel::Wale => 2,
            TurbulenceModel::WaleWallModeled => 3,
            TurbulenceModel::Auto => 0,
        };
        let bottom_no_slip = !matches!(self.config.ground_mode, GroundMode::FreeSlip);
        let top_no_slip = self.config.top_wall_velocity.iter().any(|&v| v.abs() > 0.0);
        let bottom_u = match self.config.ground_mode {
            GroundMode::MovingBelt => [self.config.u_lb, 0.0, 0.0],
            _ => [0.0, 0.0, 0.0],
        };
        let top_u = self.config.top_wall_velocity;

        let mut flags = 0_u32;
        if self.config.z_periodic {
            flags |= 1 << 0;
        }
        if self.config.x_periodic {
            flags |= 1 << 1;
        }
        if self.config.y_periodic {
            flags |= 1 << 2;
        }
        if self.config.use_bouzidi {
            flags |= 1 << 3;
        }
        if self.config.use_quadratic_bouzidi {
            flags |= 1 << 4;
        }
        if matches!(self.config.collision, CollisionModel::Cumulant) {
            flags |= 1 << 5;
        }
        if write_macro {
            flags |= 1 << 6;
        }
        if collect_forces {
            flags |= 1 << 7;
        }
        if bottom_no_slip {
            flags |= 1 << 8;
        }
        if top_no_slip {
            flags |= 1 << 9;
        }
        if self.config.is_nested_patch {
            flags |= 1 << 10;
        }
        if self.config.disable_sponges {
            flags |= 1 << 11;
        }
        flags |= (turb_bits & 3) << 12;
        if aa.vel_buffers.is_some() {
            flags |= 1 << 14;
        }
        flags |= (parity & 1) << 15;
        if self.config.simulation_mode == SimulationMode::InternalFlow {
            flags |= 1 << 16;
        }
        if self.zones_uniform.num_porous > 0 {
            flags |= 1 << 17;
        }

        AaUniforms {
            nx: self.config.nx,
            ny: self.config.ny,
            nz: self.config.nz,
            n_cells: n,
            step: step_val.min(u32::MAX as u64) as u32,
            ramp_start_step: self.ramp_start_step.min(u32::MAX as u64) as u32,
            ramp_steps: self.ramp_steps,
            flags,
            num_active_tiles: aa.num_active_tiles,
            num_boundary_links: aa.num_boundary_links,
            num_boundary_wgs: aa.num_boundary_wgs,
            body_filter_id: 0,
            u_lb: self.config.u_lb,
            u_prev_lb: self.u_prev_lb,
            tau_0: self.config.tau_0(),
            smagorinsky_cs: self.config.smagorinsky_cs,
            force_x: self.config.body_force[0],
            force_y: self.config.body_force[1],
            force_z: self.config.body_force[2],
            _pad_f0: 0.0,
            bottom_ux: bottom_u[0],
            bottom_uy: bottom_u[1],
            bottom_uz: bottom_u[2],
            _pad_f1: 0.0,
            top_ux: top_u[0],
            top_uy: top_u[1],
            top_uz: top_u[2],
            _pad_f2: 0.0,
        }
    }

    pub(super) fn write_aa_uniform_slots(&self, steps: u32, collect_forces: bool) {
        let aa = &self.aa;
        const MAX_SLOTS: usize = 64;
        const DIRECT_SLOTS: u32 = 60;
        let u_sz = std::mem::size_of::<AaUniforms>();
        let per_step_count = steps.min(DIRECT_SLOTS);
        let used_slots = if steps > DIRECT_SLOTS {
            MAX_SLOTS
        } else {
            per_step_count as usize
        };
        let always_macro = self.config.passive_scalar.enabled || self.force_inject.is_some();
        let mut buf = vec![0_u8; used_slots * 256];
        for i in 0..per_step_count {
            let step_val = self.step_count + u64::from(i);
            let parity = (step_val & 1) as u32;
            let is_last = i + 1 == steps;
            let u = self.build_aa_uniform(
                step_val,
                parity,
                is_last || always_macro,
                collect_forces && is_last,
            );
            let off = (i as usize) * 256;
            buf[off..off + u_sz].copy_from_slice(bytemuck::bytes_of(&u));
        }
        if steps > DIRECT_SLOTS {
            let tail_step = self.step_count + u64::from(steps.saturating_sub(2));
            let last_step = self.step_count + u64::from(steps - 1);
            let extra = [
                self.build_aa_uniform(tail_step, 0, always_macro, false),
                self.build_aa_uniform(tail_step, 1, always_macro, false),
                self.build_aa_uniform(last_step, 0, true, collect_forces),
                self.build_aa_uniform(last_step, 1, true, collect_forces),
            ];
            for (k, u) in extra.iter().enumerate() {
                let off = (DIRECT_SLOTS as usize + k) * 256;
                buf[off..off + u_sz].copy_from_slice(bytemuck::bytes_of(u));
            }
        }
        self.gpu.queue.write_buffer(&aa.uniform_buffer, 0, &buf);
    }

    /// Uploads steady-state dynamic uniform slots `60` (`parity = 0`) and `61` (`parity = 1`)
    /// with `write_macro = true` so coupled Layer-2 physics modules (`galecfd-thermal`,
    /// `galecfd-rotors`, etc.) can encode hundreds of interleaved `(LBM + Module)` steps inside
    /// a single `wgpu::CommandEncoder` with zero CPU-GPU synchronization.
    pub fn prepare_coupled_uniforms(&self) {
        let aa = &self.aa;
        let u_sz = std::mem::size_of::<AaUniforms>();
        let mut buf = [0_u8; 512];
        let step_val = self
            .step_count
            .max(u64::from(self.ramp_steps) + self.ramp_start_step);
        let u0 = self.build_aa_uniform(step_val, 0, true, false);
        let u1 = self.build_aa_uniform(step_val + 1, 1, true, false);
        buf[0..u_sz].copy_from_slice(bytemuck::bytes_of(&u0));
        buf[256..256 + u_sz].copy_from_slice(bytemuck::bytes_of(&u1));
        self.gpu
            .queue
            .write_buffer(&aa.uniform_buffer, 60 * 256, &buf);
    }

    pub(super) fn passive_scalar_source_boxes(config: &Lbm3dConfig) -> Vec<([f32; 3], [f32; 3])> {
        let fx = config.nx.saturating_sub(1) as f32;
        let fy = config.ny.saturating_sub(1) as f32;
        let fz = config.nz.saturating_sub(1) as f32;
        let mut boxes = Vec::new();
        let mut any_enabled_port = false;
        for port in config
            .internal_flow
            .ports
            .iter()
            .filter(|p| p.enabled)
            .take(MAX_FAN_PORTS)
        {
            any_enabled_port = true;
            if port.role != FanPortRole::Intake {
                continue;
            }
            let (c, ra, rb, _, shape_kind, _, _) = Self::compute_port_geometry(config, port);
            let pair = port.axis.pair_index();
            let rad_b = if shape_kind == 0 { ra } else { rb };
            let (hx, hy, hz) = match pair {
                0 => (1.5, ra.max(2.0), rad_b.max(2.0)),
                1 => (ra.max(2.0), 1.5, rad_b.max(2.0)),
                _ => (ra.max(2.0), rad_b.max(2.0), 1.5),
            };
            boxes.push((
                [
                    (c[0] - hx).clamp(0.0, fx),
                    (c[1] - hy).clamp(0.0, fy),
                    (c[2] - hz).clamp(0.0, fz),
                ],
                [
                    (c[0] + hx).clamp(0.0, fx),
                    (c[1] + hy).clamp(0.0, fy),
                    (c[2] + hz).clamp(0.0, fz),
                ],
            ));
        }
        if !any_enabled_port {
            boxes.push((
                [1.0, 0.25 * fy, 0.25 * fz],
                [4.0_f32.min(fx), 0.75 * fy, 0.75 * fz],
            ));
        }
        boxes
    }

    pub(super) fn count_inlet_open_cells(config: &Lbm3dConfig, sdf: &[f32]) -> u32 {
        let (nx, ny, nz) = (config.nx, config.ny, config.nz);
        let patch = config.duct_bc.inlet_patch_bounds_lb;
        let mut cnt = 0_u32;
        for z in 0..nz {
            for y in 0..ny {
                if let Some((bmin, bmax)) = patch {
                    let fy = y as f32;
                    let fz = z as f32;
                    if fy < bmin[1] || fy > bmax[1] || fz < bmin[2] || fz > bmax[2] {
                        continue;
                    }
                }
                let idx = (nx * (y + ny * z)) as usize;
                if sdf.get(idx).copied().unwrap_or(-1.0) >= 0.0 {
                    cnt += 1;
                }
            }
        }
        cnt
    }

    pub(super) fn build_multi_zone_uniform_from_parts(
        config: &Lbm3dConfig,
        inlet_open_cells: u32,
    ) -> MultiZoneUniform {
        let dx_m = config.physical_scales().0.max(1.0e-6);
        let c_u = f64::from(config.u_phys.max(0.05)) / f64::from(config.u_lb.max(1.0e-5));
        let dt_s = dx_m / c_u;
        let rho_phys = config.fluid.density_kg_m3.max(1.0e-12);
        let c_p = rho_phys * c_u * c_u;
        let d_scale = config.fluid.kinematic_viscosity_m2_s() * dt_s;
        let f_scale = 0.5 * dx_m;

        let mut zones = [PorousZoneGpu::zeroed(); MAX_POROUS_ZONES];
        let mut num_porous = 0_u32;
        let fx = config.nx.saturating_sub(1) as f32;
        let fy = config.ny.saturating_sub(1) as f32;
        let fz = config.nz.saturating_sub(1) as f32;
        for zone in config
            .porous_zones
            .iter()
            .filter(|z| z.enabled)
            .take(MAX_POROUS_ZONES)
        {
            let c = zone.center_lb_override.unwrap_or([
                zone.center_norm[0].clamp(0.0, 1.0) * fx,
                zone.center_norm[1].clamp(0.0, 1.0) * fy,
                zone.center_norm[2].clamp(0.0, 1.0) * fz,
            ]);
            let he = zone.half_extents_lb_override.unwrap_or([
                zone.half_extents_norm[0].clamp(0.001, 0.5) * config.nx as f32,
                zone.half_extents_norm[1].clamp(0.001, 0.5) * config.ny as f32,
                zone.half_extents_norm[2].clamp(0.001, 0.5) * config.nz as f32,
            ]);
            let [e1, e2, e3] = zone.local_basis();
            let shape_f = match zone.shape {
                PorousShape::Box => 0.0_f32,
                PorousShape::Cylinder => 1.0_f32,
            };
            zones[num_porous as usize] = PorousZoneGpu {
                center_shape: [c[0], c[1], c[2], shape_f],
                half_extents: [he[0], he[1], he[2], 1.0],
                e1: [e1[0], e1[1], e1[2], 0.0],
                e2: [e2[0], e2[1], e2[2], 0.0],
                e3: [e3[0], e3[1], e3[2], 0.0],
                d_lb: [
                    (d_scale * zone.viscous_d[0].max(0.0)) as f32,
                    (d_scale * zone.viscous_d[1].max(0.0)) as f32,
                    (d_scale * zone.viscous_d[2].max(0.0)) as f32,
                    0.0,
                ],
                f_lb: [
                    (f_scale * zone.inertial_f[0].max(0.0)) as f32,
                    (f_scale * zone.inertial_f[1].max(0.0)) as f32,
                    (f_scale * zone.inertial_f[2].max(0.0)) as f32,
                    0.0,
                ],
            };
            num_porous += 1;
        }

        let (duct_inlet_mode, inlet_rho_lb, inlet_u_lb) = match config.duct_bc.inlet {
            DuctInletMode::DefaultVelocity => (0_u32, 1.0_f32, 0.0_f32),
            DuctInletMode::MassFlow { mass_flow_kg_s } => {
                let area_m2 = config
                    .duct_bc
                    .inlet_area_m2_override
                    .unwrap_or_else(|| f64::from(inlet_open_cells.max(1)) * dx_m * dx_m)
                    .max(1.0e-12);
                let u_phys = mass_flow_kg_s / (rho_phys * area_m2);
                let u_lb = (u_phys / c_u).clamp(-0.22, 0.22) as f32;
                (1_u32, 1.0_f32, u_lb)
            }
            DuctInletMode::Pressure { gauge_pressure_pa } => {
                let rho_lb = (1.0 + 3.0 * gauge_pressure_pa / c_p).clamp(0.65, 1.35) as f32;
                (2_u32, rho_lb, 0.0_f32)
            }
        };
        let (duct_outlet_mode, outlet_rho_lb) = match config.duct_bc.outlet {
            DuctOutletMode::DefaultAmbient => (0_u32, 1.0_f32),
            DuctOutletMode::Pressure { gauge_pressure_pa } => {
                let rho_lb = (1.0 + 3.0 * gauge_pressure_pa / c_p).clamp(0.65, 1.35) as f32;
                (1_u32, rho_lb)
            }
        };
        let (inlet_box_min, inlet_box_max) = config
            .duct_bc
            .inlet_patch_bounds_lb
            .map_or(([0.0; 4], [0.0; 4]), |(mn, mx)| {
                ([mn[0], mn[1], mn[2], 1.0], [mx[0], mx[1], mx[2], 1.0])
            });
        let (outlet_box_min, outlet_box_max) = config
            .duct_bc
            .outlet_patch_bounds_lb
            .map_or(([0.0; 4], [0.0; 4]), |(mn, mx)| {
                ([mn[0], mn[1], mn[2], 1.0], [mx[0], mx[1], mx[2], 1.0])
            });

        MultiZoneUniform {
            num_porous,
            duct_inlet_mode,
            duct_outlet_mode,
            _pad0: 0,
            inlet_rho_lb,
            outlet_rho_lb,
            inlet_u_lb,
            _pad1: 0.0,
            inlet_box_min,
            inlet_box_max,
            outlet_box_min,
            outlet_box_max,
            zones,
        }
    }

    pub(super) fn upload_zones_uniform(&mut self) {
        self.zones_uniform =
            Self::build_multi_zone_uniform_from_parts(&self.config, self.inlet_open_cells);
        if self.config.fluid.is_liquid
            && !self.warned_liquid_compressibility
            && ((self.zones_uniform.inlet_rho_lb - 1.0).abs() > 0.05
                || (self.zones_uniform.outlet_rho_lb - 1.0).abs() > 0.05)
        {
            log::warn!(
                "Liquid fluid `{}` exceeds +/-5% weakly-compressible LBM density bound (inlet_rho_lb={:.4}, outlet_rho_lb={:.4}); cavitation/two-phase compressibility is not modeled.",
                self.config.fluid.name,
                self.zones_uniform.inlet_rho_lb,
                self.zones_uniform.outlet_rho_lb
            );
            self.warned_liquid_compressibility = true;
        }
        self.gpu.queue.write_buffer(
            &self.aa.zones_buffer,
            0,
            bytemuck::bytes_of(&self.zones_uniform),
        );
    }

    /// Returns true if the active solver backend includes the `zones_buffer` binding
    /// required by porous media zones and duct inlet/outlet boundary conditions.
    #[must_use]
    pub fn supports_zones_and_duct_bc(&self) -> bool {
        true
    }

    pub fn set_porous_zones(&mut self, zones: Vec<PorousZone>) {
        self.config.porous_zones = zones;
        self.upload_zones_uniform();
    }

    pub fn set_duct_bc(&mut self, bc: DuctBoundaryConfig, sdf: Option<&[f32]>) {
        self.config.duct_bc = bc;
        if let Some(s) = sdf {
            self.inlet_open_cells = Self::count_inlet_open_cells(&self.config, s);
        }
        self.upload_zones_uniform();
    }

    pub(super) fn sync_transport_and_zones(&mut self) {
        self.upload_zones_uniform();
        self.upload_fan_ports();
        if let Some(ps) = &self.passive_scalar {
            let nu_lb = (self.config.tau_0() - 0.5).max(1.0e-5) / 3.0;
            let sboxes = Self::passive_scalar_source_boxes(&self.config);
            ps.update_uniforms(
                &self.gpu.queue,
                self.config.nx,
                self.config.ny,
                self.config.nz,
                &self.config.passive_scalar,
                &sboxes,
                nu_lb,
            );
        }
    }

    pub fn set_fluid(&mut self, fluid: FluidSpec) {
        self.config.fluid = fluid;
        self.sync_transport_and_zones();
    }

    /// Updates reference length scale `l_phys [m]` mid-run and refreshes dependent zone/scalar uniforms.
    pub fn set_l_phys(&mut self, l_phys: f32) {
        if !l_phys.is_finite() || l_phys <= 1.0e-4 {
            return;
        }
        self.config.l_phys = l_phys.clamp(1.0e-4, 500.0);
        self.sync_transport_and_zones();
    }

    pub(crate) fn aa_f_buffers(&self) -> (&wgpu::Buffer, &wgpu::Buffer) {
        (&self.aa.f_buf_a, &self.aa.f_buf_b)
    }

    #[must_use]
    pub fn reference_velocity_lb(&self) -> f32 {
        if self.config.simulation_mode == SimulationMode::InternalFlow {
            let max_u = self
                .config
                .internal_flow
                .ports
                .iter()
                .filter(|p| p.enabled)
                .map(|p| p.u_fan_lb)
                .fold(0.0_f32, f32::max);
            if max_u > 1.0e-4 {
                return max_u;
            }
        }
        self.config.u_lb
    }

    #[must_use]
    pub fn last_internal_telemetry(&self) -> Option<InternalFlowTelemetry> {
        self.last_internal_telemetry
    }

    pub(super) fn internal_dx_m_from_config(config: &Lbm3dConfig) -> f64 {
        config
            .internal_flow
            .dx_phys_override
            .unwrap_or_else(|| config.physical_scales().0)
            .max(1.0e-6)
    }

    pub(super) fn compute_port_geometry(
        config: &Lbm3dConfig,
        port: &FanPort,
    ) -> ([f32; 3], f32, f32, f32, u32, u32, bool) {
        let nx = config.nx.max(4);
        let ny = config.ny.max(4);
        let nz = config.nz.max(4);
        let cx = port.center_norm[0].clamp(0.0, 1.0) * (nx - 1) as f32;
        let cy = port.center_norm[1].clamp(0.0, 1.0) * (ny - 1) as f32;
        let cz = port.center_norm[2].clamp(0.0, 1.0) * (nz - 1) as f32;
        let pair = port.axis.pair_index();
        let (dim, c_n) = match pair {
            0 => (nx, cx),
            1 => (ny, cy),
            _ => (nz, cz),
        };
        let plane = (c_n.round() as i32).clamp(0, dim as i32 - 1) as u32;
        let can_suck = if port.axis.sign() > 0 {
            plane >= 2
        } else {
            plane + 2 < dim
        };
        let has_suction = port.has_suction && can_suck;
        let dx_m = Self::internal_dx_m_from_config(config);

        let (ra, rb, r_hub, shape_kind) = if let Some([a_lb, b_lb]) = port.size_lb_override {
            match port.fan.shape {
                FanShape::AxialCircle { hub_ratio, .. } => {
                    let r = (0.5 * a_lb).max(1.5);
                    let rh = r * hub_ratio.clamp(0.0, 0.70);
                    (r, r, rh, 0_u32)
                }
                FanShape::RadialBlower { .. } => {
                    ((0.5 * a_lb).max(1.0), (0.5 * b_lb).max(1.0), 0.0, 1_u32)
                }
            }
        } else {
            match port.fan.shape {
                FanShape::AxialCircle {
                    diameter_mm,
                    hub_ratio,
                } => {
                    let r = ((f64::from(diameter_mm) * 1.0e-3) / dx_m * 0.5).max(1.5) as f32;
                    let rh = r * hub_ratio.clamp(0.0, 0.70);
                    (r, r, rh, 0_u32)
                }
                FanShape::RadialBlower {
                    width_mm,
                    height_mm,
                } => {
                    let hw = ((f64::from(width_mm) * 1.0e-3) / dx_m * 0.5).max(1.0) as f32;
                    let hh = ((f64::from(height_mm) * 1.0e-3) / dx_m * 0.5).max(1.0) as f32;
                    if pair == 0 {
                        (hh, hw, 0.0, 1_u32)
                    } else {
                        (hw, hh, 0.0, 1_u32)
                    }
                }
            }
        };

        ([cx, cy, cz], ra, rb, r_hub, shape_kind, plane, has_suction)
    }

    pub(super) fn count_port_open_cells(config: &Lbm3dConfig, sdf: &[f32]) -> Vec<u32> {
        if config.simulation_mode != SimulationMode::InternalFlow {
            return Vec::new();
        }
        let (nx, ny, nz) = (config.nx, config.ny, config.nz);
        config
            .internal_flow
            .ports
            .iter()
            .take(MAX_FAN_PORTS)
            .map(|port| {
                if !port.enabled {
                    return 0_u32;
                }
                let (c, ra, rb, r_hub, shape_kind, plane, _) =
                    Self::compute_port_geometry(config, port);
                let mut count = 0_u32;
                let pair = port.axis.pair_index();
                match pair {
                    0 => {
                        let x = plane.min(nx - 1);
                        for z in 0..nz {
                            for y in 0..ny {
                                let da = y as f32 - c[1];
                                let db = z as f32 - c[2];
                                let in_ap = if shape_kind == 0 {
                                    let r = (da * da + db * db).sqrt();
                                    r <= ra && r >= r_hub
                                } else {
                                    da.abs() <= ra && db.abs() <= rb
                                };
                                if in_ap {
                                    let idx = (x + nx * (y + ny * z)) as usize;
                                    if sdf.get(idx).copied().unwrap_or(-1.0) >= 0.0 {
                                        count += 1;
                                    }
                                }
                            }
                        }
                    }
                    1 => {
                        let y = plane.min(ny - 1);
                        for z in 0..nz {
                            for x in 0..nx {
                                let da = x as f32 - c[0];
                                let db = z as f32 - c[2];
                                let in_ap = if shape_kind == 0 {
                                    let r = (da * da + db * db).sqrt();
                                    r <= ra && r >= r_hub
                                } else {
                                    da.abs() <= ra && db.abs() <= rb
                                };
                                if in_ap {
                                    let idx = (x + nx * (y + ny * z)) as usize;
                                    if sdf.get(idx).copied().unwrap_or(-1.0) >= 0.0 {
                                        count += 1;
                                    }
                                }
                            }
                        }
                    }
                    _ => {
                        let z = plane.min(nz - 1);
                        for y in 0..ny {
                            for x in 0..nx {
                                let da = x as f32 - c[0];
                                let db = y as f32 - c[1];
                                let in_ap = if shape_kind == 0 {
                                    let r = (da * da + db * db).sqrt();
                                    r <= ra && r >= r_hub
                                } else {
                                    da.abs() <= ra && db.abs() <= rb
                                };
                                if in_ap {
                                    let idx = (x + nx * (y + ny * z)) as usize;
                                    if sdf.get(idx).copied().unwrap_or(-1.0) >= 0.0 {
                                        count += 1;
                                    }
                                }
                            }
                        }
                    }
                }
                count
            })
            .collect()
    }

    pub(super) fn seed_internal_port_velocities(config: &mut Lbm3dConfig, port_counts: &[u32]) {
        if config.simulation_mode != SimulationMode::InternalFlow {
            return;
        }
        let dx_m = Self::internal_dx_m_from_config(config);
        let c_u = f64::from(config.u_phys.max(0.05)) / f64::from(config.u_lb.max(1.0e-4));
        for (port, &cnt) in config
            .internal_flow
            .ports
            .iter_mut()
            .zip(port_counts.iter())
        {
            if !port.enabled || cnt == 0 {
                port.u_fan_lb = 0.0;
                port.rho_op_lb = 1.0;
                continue;
            }
            // Start gently at ~15% of free delivery and accelerate dynamically via P-Q pressure surplus
            let q_seed = cfm_to_m3s(0.15 * port.fan.q_max_cfm_at_pwm(port.pwm_pct));
            let a_grid = f64::from(cnt) * dx_m * dx_m;
            port.u_fan_lb = (q_seed / (a_grid * c_u)).clamp(0.0005, 0.015) as f32;
            port.rho_op_lb = 1.0;
        }
    }

    pub(super) fn build_fan_ports_uniform_from_parts(
        config: &Lbm3dConfig,
        prev_u: &[f32],
        prev_rho: &[f32],
        ramp_start: u64,
        ramp_len: u32,
    ) -> FanPortsUniform {
        let mut ambient_mask = 0_u32;
        for (bit, mode) in config.internal_flow.face_modes.iter().enumerate() {
            if matches!(mode, DomainWallMode::AmbientOutlet) {
                ambient_mask |= 1 << bit;
            }
        }
        let mut gpu_ports = [FanPortGpu::zeroed(); MAX_FAN_PORTS];
        let mut active_count = 0_usize;
        if config.simulation_mode == SimulationMode::InternalFlow {
            let has_intake = config
                .internal_flow
                .ports
                .iter()
                .take(MAX_FAN_PORTS)
                .any(|p| p.enabled && p.role == FanPortRole::Intake);
            let has_exhaust = config
                .internal_flow
                .ports
                .iter()
                .take(MAX_FAN_PORTS)
                .any(|p| p.enabled && p.role == FanPortRole::Exhaust);
            for (idx, port) in config
                .internal_flow
                .ports
                .iter()
                .take(MAX_FAN_PORTS)
                .enumerate()
            {
                if !port.enabled {
                    continue;
                }
                let (c, ra, rb, r_hub, shape_kind, plane, has_suction) =
                    Self::compute_port_geometry(config, port);
                let u0 = prev_u.get(idx).copied().unwrap_or(0.0);
                let rho0 = prev_rho.get(idx).copied().unwrap_or(1.0);
                let exclude_flow = if has_intake && has_exhaust && port.role == FanPortRole::Exhaust
                {
                    2_u32
                } else {
                    0_u32
                };
                gpu_ports[active_count] = FanPortGpu {
                    center_ra: [c[0], c[1], c[2], ra],
                    rb_hub_u_swirl: [rb, r_hub, port.u_fan_lb, port.fan.swirl_ratio],
                    u_ramp: [u0, port.rho_op_lb, rho0, 0.0],
                    port_cfg: [
                        port.axis.index(),
                        shape_kind,
                        plane,
                        u32::from(has_suction) | exclude_flow,
                    ],
                };
                active_count += 1;
            }
        }
        FanPortsUniform {
            num_ports: active_count as u32,
            ambient_face_mask: ambient_mask,
            ramp_start: ramp_start.min(u32::MAX as u64) as u32,
            ramp_len: ramp_len.max(1),
            ports: gpu_ports,
        }
    }

    pub(super) fn upload_fan_ports(&self) {
        let uni = Self::build_fan_ports_uniform_from_parts(
            &self.config,
            &self.port_prev_u_lb,
            &self.port_prev_rho_op,
            self.fan_ramp_start,
            self.fan_ramp_len,
        );
        self.gpu
            .queue
            .write_buffer(&self.aa.fan_ports_buffer, 0, bytemuck::bytes_of(&uni));
    }

    pub(super) fn current_port_blended_u(&self, idx: usize) -> f32 {
        let Some(port) = self.config.internal_flow.ports.get(idx) else {
            return 0.0;
        };
        let u0 = self.port_prev_u_lb.get(idx).copied().unwrap_or(0.0);
        let t = (self.step_count.saturating_sub(self.fan_ramp_start) as f32
            / self.fan_ramp_len.max(1) as f32)
            .clamp(0.0, 1.0);
        let blend = 0.5 * (1.0 - (std::f32::consts::PI * t).cos());
        u0 + (port.u_fan_lb - u0) * blend
    }

    pub(super) fn current_port_blended_rho_op(&self, idx: usize) -> f32 {
        let Some(port) = self.config.internal_flow.ports.get(idx) else {
            return 1.0;
        };
        let r0 = self.port_prev_rho_op.get(idx).copied().unwrap_or(1.0);
        let t = (self.step_count.saturating_sub(self.fan_ramp_start) as f32
            / self.fan_ramp_len.max(1) as f32)
            .clamp(0.0, 1.0);
        let blend = 0.5 * (1.0 - (std::f32::consts::PI * t).cos());
        r0 + (port.rho_op_lb - r0) * blend
    }
}
