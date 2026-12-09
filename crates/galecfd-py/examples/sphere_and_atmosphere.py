"""End-to-end GaleCFD Python SDK verification against native GPU `libgalecfd_ffi`."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from galecfd import GaleClient


def main() -> None:
    client = GaleClient()
    assert client.version[:2] == (1, 2), f"Unexpected version {client.version}"

    atm0 = client.atmosphere(0.0, solar_level=1)
    atm400 = client.atmosphere(400.0, solar_level=1)
    assert abs(atm0.pressure_pa - 101325.0) < 5.0
    assert atm400.density_kg_m3 > 0.0

    water = client.fluid(1, 20.0, 101325.0)
    assert abs(water.density_kg_m3 - 998.2) < 1.0

    pmv, ppd = client.fanger_pmv_ppd(1.2, 0.5, 22.0, 22.0, 0.1, 60.0)
    assert abs(pmv - (-0.753)) < 0.02 and abs(ppd - 16.9) < 1.0

    with client.create_simulation(0, 64, 48, 48, u_phys=10.0, l_phys=0.2, re_override=100.0) as sim:
        sim.step(600)
        f = sim.sample_forces()
        assert 0.7 < f.cd < 2.2 and f.bad_cells == 0
        mac = sim.read_macro()
        assert len(mac) > 0
        print(
            f"Python SDK PASS: v{client.version}, ISA_0km={atm0.pressure_pa:.1f} Pa, "
            f"LEO_400km={atm400.density_kg_m3:.2e} kg/m^3, PMV={pmv:.3f}, GPU Sphere Cd={f.cd:.4f}"
        )


if __name__ == "__main__":
    main()
