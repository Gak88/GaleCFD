# GaleCFD Scientific Validation Report

Automated GPU validation results running In-Place AA-Pattern `D3Q19` **HRR-Cumulant (Geier et al. 2015 + Jacob et al. 2018)** + **TVD 2nd-order Quadratic Bouzidi SDF** + **WALE (Nicoud & Ducros 1999) & Spalding Wall-Modeled LES** + **Momentum Exchange Method (MEM)** force reduction.

- **GPU:** `NVIDIA GeForce RTX 4070 Ti SUPER` (`Vulkan`)
- **Overall Status:** **ALL 13 BENCHMARKS PASSED**

| Benchmark | Grid | Re | Measured | Literature Ref | Pass Band | Rel Error | Speed (MLUPS/s) | VRAM (MiB) | Status |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | ---: | ---: | :---: |
| 1. Cylinder (Z-periodic) | `320×192×4` | 100 | Cd=1.477, St=0.1768 | Cd=1.33, St=0.164 | Cd∈[1.15,1.55], St∈[0.145,0.185] | Cd 11.1%, St 7.8% | 5333.1 | 23.1 | **PASS** |
| 2. 3D Sphere | `192×96×96` | 100 | Cd=1.151, |Cl|=0.0000 | Cd=1.09, Cl=0.000 | Cd∈[0.95,1.25], |Cl|<0.03 | 5.6% | 3083.7 | 164.3 | **PASS** |
| 3. 3D Sphere (LES) | `256×128×128` | 1000 | Cd=0.475 | Cd=0.47 | Cd∈[0.38,0.58] | 1.0% | 2844.2 | 452.9 | **PASS** |
| 4. NACA 0012 (Z-periodic) | `576×256×4` | 50000 | Cl=0.000 / 0.415 / 1.091 | Cl(0°)=0, Cl(5°)≈0.55, Cl(10°)>Cl(5°) | |Cl(0°)|<0.05, Cl(5°)>0.35, Cl(10°)>Cl(5°) | ΔCl(0°)=0.000 | 3512.6 | 64.1 | **PASS** |
| 5. Atmosphere 0–1500 km + Kn | `analytical` | Kn: 1e-7..1e6 | max_err=0.006%, M1500=3.14 | GOST 4401-81 / US76 | err<=0.5%, solar order, 4 Kn | 0.006% | 0.0 | 0.0 | **PASS** |
| 6. Porous Darcy-Forchheimer + 45° | `64x12x12` | Darcy+Quad+45deg+F16 | lin=0.02%, quad=0.28%, f16=0.10%, |uy/ux|=1.001 | ΔP=(μDu+½ρFu²)L, tan45°=1.0 | <1% F32, <1.5% F16, [0.85,1.15] | 0.280% | 1257.9 | 1.1 | **PASS** |
| 7. Water & Dual Intake/Exhaust Fans | `48x32x32` | ρ=998.2 kg/m³ | Q=5.59 CFM (2.632 kg/s) | ΔP_scale=814.9× | scale<0.1%, bad=0, Q>0 | 0.0000% | 1312.8 | 6.5 | **PASS** |
| 8. FluxPlane Mass Conservation | `64x24x24` | m_dot=0.05 kg/s (F32+F16) | m0=0.05002, m1=0.05003, m2=0.05004, f16_drift=0.011% | ∇·(ρu)=0 (m_dot=0.05000) | drift<0.5%, target<1% (F32/F16) | 0.030% | 2396.3 | 4.6 | **PASS** |
| 9. Scalar + 3MF + .galecfd | `64x24x24` | Sc=0.71 | c=[0.000,1.000], top=1.000, bot=0.000 | c∈[0,1], shear mix, 2 parts | top>0.75, bot<0.25, I/O ok | 0.00% | 1799.1 | 4.0 | **PASS** |
| [internal] Darcy Linear Porous Slab (F32) | `module` | owned | dP=5.39 Pa | dP=5.39 Pa | module gate | 0.02% | 0.0 | 0.0 | **PASS** |
| [internal] Water Dual Intake/Exhaust Density Scaling | `module` | owned | Q=3.69 CFM, scale=814.9x, bad=0 | scale=814.9x, Q>0, bad=0 | module gate | 0.00% | 0.0 | 0.0 | **PASS** |
| [transport] FluxPlane Mass Conservation (m_dot=0.05 kg/s) | `module` | owned | m0=0.05002, m1=0.05004 kg/s | target=0.05000 kg/s | module gate | 0.08% | 0.0 | 0.0 | **PASS** |
| [transport] TVD Passive Scalar Boundedness [0, 1] | `module` | owned | c=[0.000,1.000], top=0.980, bot=0.016 | c in [0,1], top>0.75, bot<0.25 | module gate | 0.00% | 0.0 | 0.0 | **PASS** |

## Time-Series Artifacts

- [cylinder_re100.csv](validation/cylinder_re100.csv)
- [sphere_re100.csv](validation/sphere_re100.csv)
- [sphere_re1000.csv](validation/sphere_re1000.csv)
- [naca0012_aoa_0.csv](validation/naca0012_aoa_0.csv), [naca0012_aoa_5.csv](validation/naca0012_aoa_5.csv), [naca0012_aoa_10.csv](validation/naca0012_aoa_10.csv)
