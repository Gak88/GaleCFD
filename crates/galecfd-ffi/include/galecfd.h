#ifndef GALECFD_H
#define GALECFD_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define GALECFD_OK 0
#define GALECFD_ERR_NULL_PTR -1
#define GALECFD_ERR_INVALID_ARG -2
#define GALECFD_ERR_GPU -3
#define GALECFD_ERR_PANIC -99

typedef struct GaleAtmosphereC {
    double altitude_km;
    double temperature_k;
    double pressure_pa;
    double density_kg_m3;
    double speed_of_sound_ms;
    double dynamic_viscosity_pa_s;
    double mean_free_path_m;
    double molar_mass_kg_kmol;
    double gamma;
} GaleAtmosphereC;

typedef struct GaleFluidC {
    double density_kg_m3;
    double dynamic_viscosity_pa_s;
    double kinematic_viscosity_m2_s;
    double speed_of_sound_ms;
    double gamma;
    double molar_mass_kg_kmol;
    double mean_free_path_m;
} GaleFluidC;

typedef struct GaleForcesC {
    uint64_t step;
    double drag_n;
    double lift_n;
    double side_n;
    double moment_x_nm;
    double moment_y_nm;
    double moment_z_nm;
    double cd;
    double cl;
    double cs_side;
    double reynolds;
    double mach;
    double mass_drift_pct;
    uint32_t bad_cells;
} GaleForcesC;

typedef struct GaleSimHandle GaleSimHandle;

uint32_t galecfd_version_major(void);
uint32_t galecfd_version_minor(void);
uint32_t galecfd_version_patch(void);

int32_t galecfd_atmosphere_eval(double altitude_km, int32_t solar_level, GaleAtmosphereC* out);
int32_t galecfd_fluid_eval(int32_t preset_id, double temp_c, double pressure_pa, GaleFluidC* out);
int32_t galecfd_fanger_pmv_eval(
    double met,
    double clo,
    double ta_c,
    double tr_c,
    double vel_ms,
    double rh_pct,
    double* out_pmv,
    double* out_ppd
);

GaleSimHandle* galecfd_sim_create_preset(
    int32_t preset_id,
    uint32_t nx,
    uint32_t ny,
    uint32_t nz,
    double u_phys,
    double l_phys,
    double re_override
);
int32_t galecfd_sim_step(GaleSimHandle* handle, uint32_t steps);
int32_t galecfd_sim_sample_forces(GaleSimHandle* handle, GaleForcesC* out);
int32_t galecfd_sim_read_macro(const GaleSimHandle* handle, float* out_floats, size_t max_floats);
void galecfd_sim_destroy(GaleSimHandle* handle);

#ifdef __cplusplus
}
#endif

#endif /* GALECFD_H */
