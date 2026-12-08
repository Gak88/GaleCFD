#include "../include/galecfd.hpp"
#include <cmath>
#include <cstdio>
#include <cstdlib>

int main() {
    const uint32_t maj = galecfd_version_major();
    const uint32_t min = galecfd_version_minor();
    if (maj != 1 || min != 8) {
        std::fprintf(stderr, "unexpected version %u.%u\n", maj, min);
        return 1;
    }
    const auto atm0 = galecfd::atmosphere(0.0);
    const auto atm400 = galecfd::atmosphere(400.0);
    if (std::fabs(atm0.pressure_pa - 101325.0) > 5.0 || atm400.density_kg_m3 <= 0.0) {
        std::fprintf(stderr, "atmosphere check failed\n");
        return 2;
    }
    const auto water = galecfd::fluid(galecfd::FluidPreset::Water, 20.0);
    if (std::fabs(water.density_kg_m3 - 998.2) > 1.0) {
        std::fprintf(stderr, "fluid water density check failed\n");
        return 3;
    }
    const auto [pmv, ppd] = galecfd::fanger_pmv_ppd(1.2, 0.5, 22.0, 22.0, 0.1, 60.0);
    if (std::fabs(pmv - (-0.753)) > 0.02 || std::fabs(ppd - 16.9) > 1.0) {
        std::fprintf(stderr, "PMV check failed: pmv=%.3f ppd=%.2f\n", pmv, ppd);
        return 4;
    }
    galecfd::Simulation sim(galecfd::GeometryPreset::Sphere, 64, 48, 48, 10.0, 0.2, 100.0);
    sim.step(600);
    const auto f = sim.sample_forces();
    const auto mac = sim.read_macro();
    if (!(f.cd > 0.7 && f.cd < 2.2 && f.bad_cells == 0 && mac.size() == 64u * 48u * 48u * 4u)) {
        std::fprintf(stderr, "GPU sim check failed: cd=%.4f bad=%u\n", f.cd, f.bad_cells);
        return 5;
    }
    std::printf(
        "C++17 SDK PASS: v%u.%u, ISA_0km=%.1f Pa, LEO_400km=%.2e kg/m^3, PMV=%.3f, GPU Sphere Cd=%.4f\n",
        maj, min, atm0.pressure_pa, atm400.density_kg_m3, pmv, f.cd
    );
    return 0;
}
