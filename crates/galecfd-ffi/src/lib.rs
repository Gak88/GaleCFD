//! Stable, panic-safe C99 ABI (`libgalecfd_ffi.so/.dll/.dylib`) for GaleCFD.
//!
//! All exported `extern "C"` functions catch Rust panics (`std::panic::catch_unwind`), validate
//! raw pointers for `NULL`, and return `0` on success or negative error codes on failure.

#![allow(clippy::not_unsafe_ptr_arg_deref)]

use galecfd_atmosphere::{earth_atmosphere, SolarActivity};
use galecfd_fluids::{FluidPreset, FluidSpec};
use galecfd_fsi::{compute_fanger_pmv_ppd, FangerInputs};
#[cfg(not(target_arch = "wasm32"))]
use galecfd_geo::{
    generate_cube, generate_cylinder, generate_naca_4digit, generate_sphere, voxelize_mesh,
    TransformConfig,
};
#[cfg(not(target_arch = "wasm32"))]
use galecfd_gpu::GpuContext;
#[cfg(not(target_arch = "wasm32"))]
use galecfd_lbm::{
    AreaMode, CollisionModel, Lbm3dConfig, Lbm3dSolver, StoragePrecision, TurbulenceModel,
};
use std::panic::{catch_unwind, AssertUnwindSafe};

pub const GALECFD_OK: i32 = 0;
pub const GALECFD_ERR_NULL_PTR: i32 = -1;
pub const GALECFD_ERR_INVALID_ARG: i32 = -2;
pub const GALECFD_ERR_GPU: i32 = -3;
pub const GALECFD_ERR_PANIC: i32 = -99;

/// C-ABI atmospheric state at altitude `0 .. 1500 km` (ISA / GOST 4401-81 / NRLMSISE-class).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct GaleAtmosphereC {
    pub altitude_km: f64,
    pub temperature_k: f64,
    pub pressure_pa: f64,
    pub density_kg_m3: f64,
    pub speed_of_sound_ms: f64,
    pub dynamic_viscosity_pa_s: f64,
    pub mean_free_path_m: f64,
    pub molar_mass_kg_kmol: f64,
    pub gamma: f64,
}

/// C-ABI real fluid thermophysical properties (`Air`, `Water`, `WaterGlycol50`, `DielectricOil`, `MarsCO2`, `Helium`).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct GaleFluidC {
    pub density_kg_m3: f64,
    pub dynamic_viscosity_pa_s: f64,
    pub kinematic_viscosity_m2_s: f64,
    pub speed_of_sound_ms: f64,
    pub gamma: f64,
    pub molar_mass_kg_kmol: f64,
    pub mean_free_path_m: f64,
}

/// C-ABI 6-DoF aerodynamic forces & dimensionless coefficients.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct GaleForcesC {
    pub step: u64,
    pub drag_n: f64,
    pub lift_n: f64,
    pub side_n: f64,
    pub moment_x_nm: f64,
    pub moment_y_nm: f64,
    pub moment_z_nm: f64,
    pub cd: f64,
    pub cl: f64,
    pub cs_side: f64,
    pub reynolds: f64,
    pub mach: f64,
    pub mass_drift_pct: f64,
    pub bad_cells: u32,
}

/// Opaque GPU 3D LBM simulation handle owned across the C ABI boundary.
pub struct GaleSimHandle {
    #[cfg(not(target_arch = "wasm32"))]
    solver: Lbm3dSolver,
    nx: u32,
    ny: u32,
    nz: u32,
}

#[no_mangle]
pub extern "C" fn galecfd_version_major() -> u32 {
    1
}

#[no_mangle]
pub extern "C" fn galecfd_version_minor() -> u32 {
    2
}

#[no_mangle]
pub extern "C" fn galecfd_version_patch() -> u32 {
    0
}

/// Evaluates Earth atmosphere at `altitude_km` (`0..1500`) and `solar_level` (`0=Low, 1=Nominal, 2=High`).
#[no_mangle]
pub extern "C" fn galecfd_atmosphere_eval(
    altitude_km: f64,
    solar_level: i32,
    out: *mut GaleAtmosphereC,
) -> i32 {
    if out.is_null() || !altitude_km.is_finite() {
        return if out.is_null() {
            GALECFD_ERR_NULL_PTR
        } else {
            GALECFD_ERR_INVALID_ARG
        };
    }
    catch_unwind(AssertUnwindSafe(|| {
        let solar = match solar_level {
            0 => SolarActivity::Low,
            2 => SolarActivity::High,
            _ => SolarActivity::Nominal,
        };
        let atm = earth_atmosphere(altitude_km.clamp(0.0, 1500.0), solar);
        let res = GaleAtmosphereC {
            altitude_km: atm.altitude_km,
            temperature_k: atm.temperature_k,
            pressure_pa: atm.pressure_pa,
            density_kg_m3: atm.density_kg_m3,
            speed_of_sound_ms: atm.speed_of_sound_ms,
            dynamic_viscosity_pa_s: atm.dynamic_viscosity_pa_s,
            mean_free_path_m: atm.mean_free_path_m,
            molar_mass_kg_kmol: atm.molar_mass_kg_kmol,
            gamma: atm.gamma,
        };
        unsafe { *out = res };
        GALECFD_OK
    }))
    .unwrap_or(GALECFD_ERR_PANIC)
}

/// Evaluates a real fluid preset (`0=Air, 1=Water, 2=WaterGlycol50, 3=DielectricOil, 4=MarsCO2, 5=Helium`).
#[no_mangle]
pub extern "C" fn galecfd_fluid_eval(
    preset_id: i32,
    temp_c: f64,
    pressure_pa: f64,
    out: *mut GaleFluidC,
) -> i32 {
    if out.is_null() || !temp_c.is_finite() || !pressure_pa.is_finite() {
        return if out.is_null() {
            GALECFD_ERR_NULL_PTR
        } else {
            GALECFD_ERR_INVALID_ARG
        };
    }
    catch_unwind(AssertUnwindSafe(|| {
        let preset = match preset_id {
            1 => FluidPreset::Water,
            2 => FluidPreset::WaterGlycol50,
            3 => FluidPreset::DielectricOil,
            4 => FluidPreset::MarsCo2,
            5 => FluidPreset::Helium,
            _ => FluidPreset::AirAtmosphere,
        };
        let f = FluidSpec::from_preset(preset, 0.0, SolarActivity::Nominal, temp_c);
        let res = GaleFluidC {
            density_kg_m3: f.density_kg_m3,
            dynamic_viscosity_pa_s: f.dynamic_viscosity_pa_s,
            kinematic_viscosity_m2_s: f.kinematic_viscosity_m2_s(),
            speed_of_sound_ms: f.speed_of_sound_ms,
            gamma: f.gamma,
            molar_mass_kg_kmol: f.molar_mass_kg_kmol,
            mean_free_path_m: f.mean_free_path_m,
        };
        unsafe { *out = res };
        GALECFD_OK
    }))
    .unwrap_or(GALECFD_ERR_PANIC)
}

/// Evaluates ISO 7730:2005 Fanger PMV and PPD thermal comfort indices.
#[no_mangle]
pub extern "C" fn galecfd_fanger_pmv_eval(
    met: f64,
    clo: f64,
    ta_c: f64,
    tr_c: f64,
    vel_ms: f64,
    rh_pct: f64,
    out_pmv: *mut f64,
    out_ppd: *mut f64,
) -> i32 {
    if out_pmv.is_null() || out_ppd.is_null() {
        return GALECFD_ERR_NULL_PTR;
    }
    catch_unwind(AssertUnwindSafe(|| {
        let r = compute_fanger_pmv_ppd(FangerInputs {
            met,
            wme: 0.0,
            clo,
            ta_c,
            tr_c,
            vel_ms,
            rh_pct,
        });
        unsafe {
            *out_pmv = r.pmv;
            *out_ppd = r.ppd_pct;
        }
        GALECFD_OK
    }))
    .unwrap_or(GALECFD_ERR_PANIC)
}

/// Creates a live 3D GPU LBM simulation handle for a built-in benchmark geometry:
/// `preset_id`: `0 = Sphere`, `1 = Cylinder`, `2 = Cube`, `3 = NACA 0012 (5 deg)`.
/// Returns `NULL` if GPU initialization or parameters fail.
#[cfg(not(target_arch = "wasm32"))]
#[no_mangle]
pub extern "C" fn galecfd_sim_create_preset(
    preset_id: i32,
    nx: u32,
    ny: u32,
    nz: u32,
    u_phys: f64,
    l_phys: f64,
    re_override: f64,
) -> *mut GaleSimHandle {
    if nx < 16 || ny < 16 || nz < 4 || !u_phys.is_finite() || u_phys <= 0.0 || l_phys <= 0.0 {
        return std::ptr::null_mut();
    }
    catch_unwind(AssertUnwindSafe(|| {
        let Ok(gpu) = GpuContext::new_headless_blocking() else {
            return std::ptr::null_mut();
        };
        let char_lb = (ny.min(nz) as f32 * 0.25).clamp(6.0, 48.0);
        let (mesh, full_z, area_mode) = match preset_id {
            1 => (
                generate_cylinder(0.5, 2.0, 64, false),
                true,
                AreaMode::Frontal,
            ),
            2 => (generate_cube(1.0), false, AreaMode::Frontal),
            3 => match generate_naca_4digit("0012", 1.0, 0.25, 48, 0, false) {
                Ok(m) => (m, true, AreaMode::Planform),
                Err(_) => return std::ptr::null_mut(),
            },
            _ => (generate_sphere(0.5, 24, 48), false, AreaMode::Frontal),
        };
        let pitch_aoa_deg = if preset_id == 3 { 5.0 } else { 0.0 };
        let voxel = voxelize_mesh(
            &mesh,
            nx,
            ny,
            nz,
            &TransformConfig {
                target_length_lb: Some(char_lb),
                center_lb: Some([0.33 * (nx as f32), 0.5 * (ny as f32), 0.5 * (nz as f32)]),
                pitch_aoa_deg,
                full_span_z: full_z,
                ..Default::default()
            },
        );
        let cfg = Lbm3dConfig {
            nx,
            ny,
            nz,
            u_phys: u_phys as f32,
            l_phys: l_phys as f32,
            u_lb: 0.06,
            re_override: (re_override > 0.0 && re_override.is_finite())
                .then_some(re_override as f32),
            char_length_lb: char_lb,
            frontal_area_lb: voxel.frontal_area_lb.max(1.0),
            planform_area_lb: voxel.planform_area_lb.max(1.0),
            z_periodic: full_z,
            turbulence: if re_override > 500.0 || re_override <= 0.0 {
                TurbulenceModel::Wale
            } else {
                TurbulenceModel::None
            },
            collision: CollisionModel::Cumulant,
            precision: StoragePrecision::F32,
            area_mode,
            ..Default::default()
        };
        match Lbm3dSolver::new(gpu, cfg, &voxel.sdf) {
            Ok(solver) => Box::into_raw(Box::new(GaleSimHandle { solver, nx, ny, nz })),
            Err(_) => std::ptr::null_mut(),
        }
    }))
    .unwrap_or(std::ptr::null_mut())
}

/// Advances the GPU 3D LBM simulation by `steps` iterations.
#[cfg(not(target_arch = "wasm32"))]
#[no_mangle]
pub extern "C" fn galecfd_sim_step(handle: *mut GaleSimHandle, steps: u32) -> i32 {
    if handle.is_null() {
        return GALECFD_ERR_NULL_PTR;
    }
    catch_unwind(AssertUnwindSafe(|| {
        let h = unsafe { &mut *handle };
        match h.solver.step_batch(steps, false) {
            Ok(()) => GALECFD_OK,
            Err(_) => GALECFD_ERR_GPU,
        }
    }))
    .unwrap_or(GALECFD_ERR_PANIC)
}

/// Samples exact 6-DoF aerodynamic forces & coefficients from the GPU LBM solver.
#[cfg(not(target_arch = "wasm32"))]
#[no_mangle]
pub extern "C" fn galecfd_sim_sample_forces(
    handle: *mut GaleSimHandle,
    out: *mut GaleForcesC,
) -> i32 {
    if handle.is_null() || out.is_null() {
        return GALECFD_ERR_NULL_PTR;
    }
    catch_unwind(AssertUnwindSafe(|| {
        let h = unsafe { &mut *handle };
        match h.solver.step_and_sample_force(1) {
            Ok(fs) => {
                let c = GaleForcesC {
                    step: fs.step,
                    drag_n: fs.drag_n,
                    lift_n: fs.lift_n,
                    side_n: fs.side_n,
                    moment_x_nm: fs.moment_x_nm,
                    moment_y_nm: fs.moment_y_nm,
                    moment_z_nm: fs.moment_z_nm,
                    cd: fs.cd,
                    cl: fs.cl,
                    cs_side: fs.cs_side,
                    reynolds: fs.reynolds,
                    mach: fs.mach,
                    mass_drift_pct: fs.mass_drift_pct,
                    bad_cells: fs.bad_cells,
                };
                unsafe { *out = c };
                GALECFD_OK
            }
            Err(_) => GALECFD_ERR_GPU,
        }
    }))
    .unwrap_or(GALECFD_ERR_PANIC)
}

/// Reads back the 3D macroscopic field `(ux, uy, uz, rho)` as tightly packed `f32` (`4 * nx * ny * nz` floats)
/// directly into a caller-allocated C/C++/NumPy/PyTorch/MATLAB/Julia/Fortran buffer.
#[cfg(not(target_arch = "wasm32"))]
#[no_mangle]
pub extern "C" fn galecfd_sim_read_macro(
    handle: *const GaleSimHandle,
    out_floats: *mut f32,
    max_floats: usize,
) -> i32 {
    if handle.is_null() || out_floats.is_null() {
        return GALECFD_ERR_NULL_PTR;
    }
    catch_unwind(AssertUnwindSafe(|| {
        let h = unsafe { &*handle };
        let needed = (h.nx as usize) * (h.ny as usize) * (h.nz as usize) * 4;
        if max_floats < needed {
            return GALECFD_ERR_INVALID_ARG;
        }
        match h.solver.read_macro_field() {
            Ok(mac) => {
                let dst = unsafe { std::slice::from_raw_parts_mut(out_floats, needed) };
                for (i, cell) in mac.iter().enumerate() {
                    let base = i * 4;
                    dst[base] = cell[0];
                    dst[base + 1] = cell[1];
                    dst[base + 2] = cell[2];
                    dst[base + 3] = cell[3];
                }
                GALECFD_OK
            }
            Err(_) => GALECFD_ERR_GPU,
        }
    }))
    .unwrap_or(GALECFD_ERR_PANIC)
}

/// Destroys a `GaleSimHandle` and releases all GPU VRAM cleanly. Safe on `NULL`.
#[no_mangle]
pub extern "C" fn galecfd_sim_destroy(handle: *mut GaleSimHandle) {
    if !handle.is_null() {
        let _ = catch_unwind(AssertUnwindSafe(|| unsafe {
            drop(Box::from_raw(handle));
        }));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn c_abi_null_guards_atmosphere_fluid_pmv_and_gpu_sim_work() {
        assert_eq!(galecfd_version_major(), 1);
        assert_eq!(galecfd_version_minor(), 2);
        assert_eq!(
            galecfd_atmosphere_eval(0.0, 1, std::ptr::null_mut()),
            GALECFD_ERR_NULL_PTR
        );
        assert_eq!(
            galecfd_fluid_eval(0, 20.0, 101325.0, std::ptr::null_mut()),
            GALECFD_ERR_NULL_PTR
        );

        let mut atm = GaleAtmosphereC::default();
        assert_eq!(galecfd_atmosphere_eval(0.0, 1, &mut atm), GALECFD_OK);
        assert!((atm.pressure_pa - 101_325.0).abs() < 5.0);
        assert!((atm.density_kg_m3 - 1.225).abs() < 0.005);

        let mut fl = GaleFluidC::default();
        assert_eq!(galecfd_fluid_eval(1, 20.0, 101_325.0, &mut fl), GALECFD_OK);
        assert!((fl.density_kg_m3 - 998.2).abs() < 1.0);

        let (mut pmv, mut ppd) = (0.0, 0.0);
        assert_eq!(
            galecfd_fanger_pmv_eval(1.2, 0.5, 22.0, 22.0, 0.1, 60.0, &mut pmv, &mut ppd),
            GALECFD_OK
        );
        assert!((pmv - (-0.753)).abs() < 0.02);

        #[cfg(not(target_arch = "wasm32"))]
        {
            let h = galecfd_sim_create_preset(0, 64, 48, 48, 10.0, 0.2, 100.0);
            assert!(!h.is_null());
            assert_eq!(galecfd_sim_step(h, 600), GALECFD_OK);
            let mut forces = GaleForcesC::default();
            assert_eq!(galecfd_sim_sample_forces(h, &mut forces), GALECFD_OK);
            assert!(
                forces.cd > 0.7 && forces.cd < 2.2 && forces.bad_cells == 0,
                "FFI sphere cd={:.4} bad={}",
                forces.cd,
                forces.bad_cells
            );
            let mut buf = vec![0.0_f32; 64 * 48 * 48 * 4];
            assert_eq!(
                galecfd_sim_read_macro(h, buf.as_mut_ptr(), buf.len()),
                GALECFD_OK
            );
            assert!(buf[3] > 0.5 && buf[3] < 1.5);
            galecfd_sim_destroy(h);
        }
    }
}
