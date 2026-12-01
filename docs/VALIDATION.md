# GaleCFD Scientific Validation Report

Automated GPU validation results running In-Place AA-Pattern `D3Q19` **HRR-Cumulant (Geier et al. 2015 + Jacob et al. 2018)** + **TVD 2nd-order Quadratic Bouzidi SDF** + **WALE (Nicoud & Ducros 1999) & Spalding Wall-Modeled LES** + **Momentum Exchange Method (MEM)** force reduction.

- **GPU:** `NVIDIA GeForce RTX 4070 Ti SUPER` (`Vulkan`)
- **Overall Status:** **ALL 4 BENCHMARKS PASSED**

| Benchmark | Grid | Re | Measured | Literature Ref | Pass Band | Rel Error | Speed (MLUPS/s) | VRAM (MiB) | Status |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | ---: | ---: | :---: |
| 1. Cylinder (Z-periodic) | `320×192×4` | 100 | Cd=1.477, St=0.1768 | Cd=1.33, St=0.164 | Cd∈[1.15,1.55], St∈[0.145,0.185] | Cd 11.1%, St 7.8% | 3175.0 | 23.1 | **PASS** |
| 2. 3D Sphere | `192×96×96` | 100 | Cd=1.151, |Cl|=0.0000 | Cd=1.09, Cl=0.000 | Cd∈[0.95,1.25], |Cl|<0.03 | 5.6% | 2193.9 | 164.3 | **PASS** |
| 3. 3D Sphere (LES) | `256×128×128` | 1000 | Cd=0.475 | Cd=0.47 | Cd∈[0.38,0.58] | 1.0% | 2011.2 | 452.9 | **PASS** |
| 4. NACA 0012 (Z-periodic) | `576×256×4` | 50000 | Cl=-0.000 / 0.397 / 0.909 | Cl(0°)=0, Cl(5°)≈0.55, Cl(10°)>Cl(5°) | |Cl(0°)|<0.05, Cl(5°)>0.35, Cl(10°)>Cl(5°) | ΔCl(0°)=0.000 | 2373.4 | 64.1 | **PASS** |

## Time-Series Artifacts

- [cylinder_re100.csv](validation/cylinder_re100.csv)
- [sphere_re100.csv](validation/sphere_re100.csv)
- [sphere_re1000.csv](validation/sphere_re1000.csv)
- [naca0012_aoa_0.csv](validation/naca0012_aoa_0.csv), [naca0012_aoa_5.csv](validation/naca0012_aoa_5.csv), [naca0012_aoa_10.csv](validation/naca0012_aoa_10.csv)
