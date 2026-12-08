# GaleCFD Python SDK (`galecfd`)

Zero-copy `ctypes` / `NumPy` Python interface to the GaleCFD native GPU LBM engine (`libgalecfd_ffi`).

```python
from galecfd import GaleClient

client = GaleClient()
atm = client.atmosphere(400.0, solar_level=1)
print(f"400 km LEO: T={atm.temperature_k:.1f} K, rho={atm.density_kg_m3:.3e} kg/m^3")

with client.create_simulation(0, 64, 48, 48, u_phys=10.0, l_phys=0.2, re_override=100.0) as sim:
    sim.step(200)
    f = sim.sample_forces()
    print(f"Sphere Re=100: Cd={f.cd:.4f}, Cl={f.cl:.4f}, drift={f.mass_drift_pct:.4f}%")
    field = sim.read_macro()  # NumPy float32 array (nz, ny, nx, 4) if numpy is installed
```
