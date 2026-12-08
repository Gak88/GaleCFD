#pragma once

#include "galecfd.h"
#include <stdexcept>
#include <utility>
#include <vector>

namespace galecfd {

enum class SolarActivity : int32_t { Low = 0, Nominal = 1, High = 2 };
enum class FluidPreset : int32_t {
    Air = 0,
    Water = 1,
    WaterGlycol50 = 2,
    DielectricOil = 3,
    MarsCO2 = 4,
    Helium = 5
};
enum class GeometryPreset : int32_t { Sphere = 0, Cylinder = 1, Cube = 2, Naca0012 = 3 };

inline GaleAtmosphereC atmosphere(double alt_km, SolarActivity solar = SolarActivity::Nominal) {
    GaleAtmosphereC out{};
    if (galecfd_atmosphere_eval(alt_km, static_cast<int32_t>(solar), &out) != GALECFD_OK) {
        throw std::runtime_error("galecfd_atmosphere_eval failed");
    }
    return out;
}

inline GaleFluidC fluid(FluidPreset preset, double temp_c, double pressure_pa = 101325.0) {
    GaleFluidC out{};
    if (galecfd_fluid_eval(static_cast<int32_t>(preset), temp_c, pressure_pa, &out) != GALECFD_OK) {
        throw std::runtime_error("galecfd_fluid_eval failed");
    }
    return out;
}

inline std::pair<double, double> fanger_pmv_ppd(
    double met, double clo, double ta_c, double tr_c, double vel_ms, double rh_pct
) {
    double pmv = 0.0, ppd = 0.0;
    if (galecfd_fanger_pmv_eval(met, clo, ta_c, tr_c, vel_ms, rh_pct, &pmv, &ppd) != GALECFD_OK) {
        throw std::runtime_error("galecfd_fanger_pmv_eval failed");
    }
    return {pmv, ppd};
}

/// RAII wrapper managing a GPU 3D LBM simulation handle across the GaleCFD C ABI.
class Simulation {
public:
    Simulation(
        GeometryPreset preset,
        uint32_t nx,
        uint32_t ny,
        uint32_t nz,
        double u_phys,
        double l_phys,
        double re_override = 0.0
    ) : nx_(nx), ny_(ny), nz_(nz) {
        handle_ = galecfd_sim_create_preset(
            static_cast<int32_t>(preset), nx, ny, nz, u_phys, l_phys, re_override
        );
        if (!handle_) {
            throw std::runtime_error("galecfd_sim_create_preset failed");
        }
    }

    ~Simulation() { reset(); }
    Simulation(const Simulation&) = delete;
    Simulation& operator=(const Simulation&) = delete;
    Simulation(Simulation&& other) noexcept
        : handle_(other.handle_), nx_(other.nx_), ny_(other.ny_), nz_(other.nz_) {
        other.handle_ = nullptr;
    }

    void step(uint32_t steps) {
        if (galecfd_sim_step(handle_, steps) != GALECFD_OK) {
            throw std::runtime_error("galecfd_sim_step failed");
        }
    }

    GaleForcesC sample_forces() {
        GaleForcesC out{};
        if (galecfd_sim_sample_forces(handle_, &out) != GALECFD_OK) {
            throw std::runtime_error("galecfd_sim_sample_forces failed");
        }
        return out;
    }

    std::vector<float> read_macro() const {
        std::vector<float> buf(static_cast<size_t>(nx_) * ny_ * nz_ * 4);
        if (galecfd_sim_read_macro(handle_, buf.data(), buf.size()) != GALECFD_OK) {
            throw std::runtime_error("galecfd_sim_read_macro failed");
        }
        return buf;
    }

private:
    void reset() noexcept {
        if (handle_) {
            galecfd_sim_destroy(handle_);
            handle_ = nullptr;
        }
    }
    GaleSimHandle* handle_ = nullptr;
    uint32_t nx_ = 0, ny_ = 0, nz_ = 0;
};

} // namespace galecfd
