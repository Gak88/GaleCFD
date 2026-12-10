# GaleCFD Scientific Validation Report

Automated GPU validation results running In-Place AA-Pattern `D3Q19` **HRR-Cumulant (Geier et al. 2015 + Jacob et al. 2018)** + **TVD 2nd-order Quadratic Bouzidi SDF** + **WALE (Nicoud & Ducros 1999) & Spalding Wall-Modeled LES** + **Momentum Exchange Method (MEM)** force reduction.

- **GPU:** `NVIDIA GeForce RTX 4070 Ti SUPER` (`Vulkan`)
- **Overall Status:** **ALL 55 BENCHMARKS PASSED**

| Benchmark | Grid | Re | Measured | Literature Ref | Pass Band | Rel Error | Speed (MLUPS/s) | VRAM (MiB) | Status |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | ---: | ---: | :---: |
| 1. Cylinder (Z-periodic) | `320×192×4` | 100 | Cd=1.477, St=0.1768 | Cd=1.33, St=0.164 | Cd∈[1.15,1.55], St∈[0.145,0.185] | Cd 11.1%, St 7.8% | 5939.0 | 23.2 | **PASS** |
| 2. 3D Sphere | `192×96×96` | 100 | Cd=1.151, |Cl|=0.0000 | Cd=1.09, Cl=0.000 | Cd∈[0.95,1.25], |Cl|<0.03 | 5.6% | 3486.1 | 164.8 | **PASS** |
| 3. 3D Sphere (LES) | `256×128×128` | 1000 | Cd=0.475 | Cd=0.47 | Cd∈[0.38,0.58] | 1.0% | 2926.6 | 518.1 | **PASS** |
| 4. NACA 0012 (Z-periodic) | `576×256×4` | 50000 | Cl=-0.000 / 0.414 / 1.091 | Cl(0°)=0, Cl(5°)≈0.55, Cl(10°)>Cl(5°) | |Cl(0°)|<0.05, Cl(5°)>0.35, Cl(10°)>Cl(5°) | ΔCl(0°)=0.000 | 3187.0 | 73.3 | **PASS** |
| 5. Atmosphere 0–1500 km + Kn | `analytical` | Kn: 1e-7..1e6 | max_err=0.006%, M1500=3.14 | GOST 4401-81 / US76 | err<=0.5%, solar order, 4 Kn | 0.006% | 0.0 | 0.0 | **PASS** |
| 6. Porous Darcy-Forchheimer + 45° | `64x12x12` | Darcy+Quad+45deg | lin=0.02%, quad=0.28%, |uy/ux|=1.001 | ΔP=(μDu+½ρFu²)L, tan45°=1.0 | <1% F32, [0.85,1.15] | 0.280% | 1361.9 | 1.2 | **PASS** |
| 7. Water & Dual Intake/Exhaust Fans | `48x32x32` | ρ=998.2 kg/m³ | Q=5.59 CFM (2.633 kg/s) | ΔP_scale=814.9× | scale<0.1%, bad=0, Q>0 | 0.0000% | 1693.8 | 7.7 | **PASS** |
| 8. FluxPlane Mass Conservation | `64x24x24` | m_dot=0.05 kg/s (F32) | m0=0.05002, m1=0.05003, m2=0.05004, drift=0.030% | ∇·(ρu)=0 (m_dot=0.05000) | drift<0.5%, target<1% (F32) | 0.030% | 3677.9 | 5.1 | **PASS** |
| 9. Scalar + 3MF + .galecfd | `64x24x24` | Sc=0.71 | c=[0.000,1.000], top=1.000, bot=0.000 | c∈[0,1], shear mix, 2 parts | top>0.75, bot<0.25, I/O ok | 0.00% | 2362.3 | 4.0 | **PASS** |
| [internal] Darcy Linear Porous Slab (F32) | `module` | owned | dP=5.39 Pa | dP=5.39 Pa | module gate | 0.02% | 0.0 | 0.0 | **PASS** |
| [internal] Water Dual Intake/Exhaust Density Scaling | `module` | owned | Q=3.69 CFM, scale=814.9x, bad=0 | scale=814.9x, Q>0, bad=0 | module gate | 0.00% | 0.0 | 0.0 | **PASS** |
| [transport] FluxPlane Mass Conservation (m_dot=0.05 kg/s) | `module` | owned | m0=0.05002, m1=0.05004 kg/s | target=0.05000 kg/s | module gate | 0.08% | 0.0 | 0.0 | **PASS** |
| [transport] TVD Passive Scalar Boundedness [0, 1] | `module` | owned | c=[0.000,1.000], top=0.980, bot=0.016 | c in [0,1], top>0.75, bot<0.25 | module gate | 0.00% | 0.0 | 0.0 | **PASS** |
| [thermal] De Vahl Davis Cavity Ra=1e3 (F32) | `module` | owned | Nu_avg=1.1163 | Nu_avg=1.118 (<1.5%) | module gate | 0.16% | 0.0 | 0.0 | **PASS** |
| [thermal] De Vahl Davis Cavity Ra=1e4 (F32) | `module` | owned | Nu_avg=2.2463 | Nu_avg=2.243 (<1.5%) | module gate | 0.15% | 0.0 | 0.0 | **PASS** |
| [thermal] De Vahl Davis Cavity Ra=1e5 (F32) | `module` | owned | Nu_avg=4.4851 | Nu_avg=4.519 (<1.5%) | module gate | 0.75% | 0.0 | 0.0 | **PASS** |
| [thermal] De Vahl Davis Cavity Ra=1e6 (F32) | `module` | owned | Nu_avg=8.6720 | Nu_avg=8.800 (<1.5%) | module gate | 1.45% | 0.0 | 0.0 | **PASS** |
| [thermal] Mirror Gravity (+9.81 vs -9.81) & 0g Conduction | `module` | owned | Nu(+g)=2.2463, Nu(-g)=2.2463, dT_mir=0.00002, Nu(0g)=1.0000 | sym <0.1%, Nu(0g)=1.000 | module gate | 0.00% | 0.0 | 0.0 | **PASS** |
| [thermal] Circular Pipe Constant Heat Flux (qw=const) | `module` | owned | Nu=4.478 (Tw-Tb=20.433 K) | Nu=4.364 (48/11 exact) | module gate | 2.62% | 0.0 | 0.0 | **PASS** |
| [thermal] Composite CHT Wall (Cu + R_contact + Steel) | `module` | owned | dT_jump=79.07 K, substeps=60 | dT_jump=79.22 K (<1%) | module gate | 0.19% | 0.0 | 0.0 | **PASS** |
| [thermal] Low-Mach Heated Duct (300K -> 1200K, 4x expansion) | `module` | owned | T_out=1204.3 K, rho_rat=0.249, u_rat=3.932x | T=1200 K, rho=0.25x, u=4.00x | module gate | 2.05% | 0.0 | 0.0 | **PASS** |
| [thermal] Vacuum Plate Radiative Equilibrium (Stefan-Boltzmann) | `module` | owned | T_eq=411.71 K | T_eq=412.12 K (<0.5%) | module gate | 0.10% | 0.0 | 0.0 | **PASS** |
| [analytics] ASME V&V GCI (3D Taylor-Green, 3 grids) | `module` | owned | p=1.97, GCI=±0.2463% (err=0.976->0.439->0.198%, asym=1.00) | p=2.00 (O(dx^2)), GCI<0.5% | module gate | 1.49% | 0.0 | 0.0 | **PASS** |
| [analytics] NACA 0012 Cp(x/c) & 6-DoF x_cp | `module` | owned | x_cp/c=0.2546, Cl=0.527, Cl_Cp=0.487, Cp=[-1.12,0.86], m_res=0.47% | x_cp/c=0.250, Cl~0.53 (Abbott) | module gate | 1.86% | 0.0 | 0.0 | **PASS** |
| [analytics] Wall-Law u+(y+) & Welford TKE | `module` | owned | err=0.008%, <u_mid>=2.578 m/s, k=2.61e-8 | Spalding u+(y+) (<3%) | module gate | 0.01% | 0.0 | 0.0 | **PASS** |
| [analytics] FFT/PSD Strouhal (Cyl Re=100) | `module` | owned | St=0.1755 (SNR=87.2 dB) | St=0.165 (Williamson 1989) | module gate | 6.35% | 0.0 | 0.0 | **PASS** |
| [analytics] Warm-Start Sweep, A/B Diff & Reports | `module` | owned | err=1.32%, 1.67x (2320 vs 3880), dCl=+0.106, E2E=OK | Warm==Cold (<4%), >=1.5x | module gate | 1.32% | 0.0 | 0.0 | **PASS** |
| [multiphase] Cylinder beta(theta) MVD=20um (Langmuir-Blodgett) | `module` | owned | beta0=0.559, theta_max=48.0 deg | beta0=0.550, theta_max=48.8 deg (L&B ODE) | module gate | 1.51% | 0.0 | 0.0 | **PASS** |
| [multiphase] NACA 0012 beta(s/c) MVD=20um (NASA Glenn/LEWICE) | `module` | owned | beta_max=0.659, x_lim/c=0.101, Em=0.0326 | beta_max=0.670 (LEWICE / Papadakis) | module gate | 1.71% | 0.0 | 0.0 | **PASS** |
| [multiphase] NASA TM-105743 Glaze/Rime (Grp1 + 403/404) & Morph dCd | `module` | owned | Grp1 glaze n0=0.20 t=5.5mm, rime n0=1.00 t=9.7mm, 403/404 ok, dCd=+77.4% | Glaze 0<n<1+runback, Rime n=1, dCd>0 | module gate | 0.00% | 0.0 | 0.0 | **PASS** |
| [multiphase] Messinger GPU Parity & IPS (Running-Wet vs Evap) | `module` | owned | RW=0.24 kW/m (runback=2.5mm), Evap=6.31 kW/m (0mm), GPU_dn=0.0000 | Energy<0.05%, GPU==CPU, Evap>RW, 0 runback | module gate | 0.00% | 0.0 | 0.0 | **PASS** |
| [multiphase] NASA IRT Al-Khalil (1997) IPS Cases 22A/22B & 67A/67B | `module` | owned | 22B=4.6kW/m2, 67B=14.1kW/m2, 67A=42.7kW/m2, 22A=2.29kW/m (fwd=100%evap) | 22B=4.8, 67B=15.2, 67A=46.4 kW/m2, 22A=2.74 kW/m (NASA IRT) | module gate | 9.16% | 0.0 | 0.0 | **PASS** |
| [multiphase] Inertial Separator Grade Efficiency (1-50 um) | `module` | owned | eta(1.3um)=2.5%, d50=2.5um, eta(39.2um)=100.0% | Monotonic S-curve: fine<25%, coarse>85% | module gate | 0.00% | 0.0 | 0.0 | **PASS** |
| [multiphase] Stokes Limits (Stk->0 & Stk->inf) + SLD Splash | `module` | owned | tracer=1.0%, ballistic=100.0%, SLD_ret=0.31 | tracer<8%, ballistic>97%, SLD_ret<0.75 | module gate | 0.00% | 0.0 | 0.0 | **PASS** |
| [rotors] Froude / BEMT Actuator Disk & ALM Efficiency | `module` | owned | Uw=14.41 m/s (F=14.53), eta=0.77/0.90, swirl=1.14 m/s, ALM_T=5.5N | Froude Uw (<10%), 0.25<eta<=eta_F, swirl>0 | module gate | 0.78% | 0.0 | 0.0 | **PASS** |
| [rotors] Rotating Cylinder Magnus Effect (spin=0,1,2) | `module` | owned | Cl(0)=-0.000, Cl(1)=2.78, Cl(2)=6.20 | Cl(0)=0, Cl(1)~2.48, Cl(2)~4.8 (Kang/Mittal) | module gate | 12.08% | 0.0 | 0.0 | **PASS** |
| [rotors] MRF Centrifugal Radial Pressure Equilibrium | `module` | owned | dP_lb=0.003998 | dP_lb=0.004117 (0.5*rho*w^2*dr^2) | module gate | 2.91% | 0.0 | 0.0 | **PASS** |
| [rotors] 3D Axial Impeller GPU Sliding Mesh P-Q Curve | `module` | owned | Q: 13.10->10.13, dP_lb: -0.00019->+0.00088, m_err=0.44% | Q_free>Q_load, dP_load>dP_free, m_err<3% | module gate | 0.44% | 0.0 | 0.0 | **PASS** |
| [rotors] Oscillating NACA 0012 Dynamic Stall (k=0.15) | `module` | owned | loop_area=+0.0778, Cl=[-0.21,1.25], drift=0.016% | |loop|>0.015, Cl_max>0.70, drift<1.5% | module gate | 0.02% | 0.0 | 0.0 | **PASS** |
| [rarefied] Subsonic HRR-CLBM Prandtl-Glauert (Ma=0.20..0.55) & Ma>=0.90 Guard | `module` | owned | Cl/Cl0.2: 1.00->1.040(1.066)->1.101(1.158), Cp55=-0.75(KT=-0.87), guard=true/true | Prandtl-Glauert & Karman-Tsien (<14%), Ma>=0.90 guard=true | module gate | 4.88% | 0.0 | 0.0 | **PASS** |
| [rarefied] Subsonic Isentropic Nozzle (Ma~0.65) & +800 C Hot Duct (P0, T0) | `module` | owned | Noz Ma=0.32->0.61, dT0=1.18%, dP0=4.07%, Hot800C dT0=0.00% sigma=1.0000 | Ma_th~0.65, dT0<3%, dP0<6%, Hot800C sigma~1.00 | module gate | 4.07% | 0.0 | 0.0 | **PASS** |
| [rarefied] Transitional Turbulence: Eppler E387 gamma-Re_theta (Re=60k..200k) | `module` | owned | Re60k: Cl=0.66 g=0.91 ft=5%; 100k: Cl=0.71 g=0.90; 200k: Cl=0.68 g=0.88 ft=28% L/D=5.5->9.0 | Eppler E387 AoA=4deg: Cl>0.4, gamma>0.30 (Sigma/Vreman/DDES) | module gate | 1.17% | 0.0 | 0.0 | **PASS** |
| [rarefied] GPU Curle/FW-H Cylinder Dipole Acoustics (cos theta & SPL dB/dBA) | `module` | owned | R^2=0.9944, p90/p0=11.3x, SPL=69.5dB/55.0dBA, St=0.152, BF=true | Dipole R^2>0.90, p90/p0>3.5x, St~0.18, BF peak at cyl | module gate | 0.56% | 0.0 | 0.0 | **PASS** |
| [rarefied] Maxwell Slip Poiseuille (Kn=0.05) & GPU Bird DSMC (Kn=0.1, 1.0, 10) | `module` | owned | Slip Q/Q0=1.257(1.300), DSMC tau/tauFM: Kn0.1=0.34(0.16)->Kn1=0.73(0.66)->Kn10=0.95(0.95) | Slip=1.300 (<5%), DSMC Couette monotonic -> Lees-Liu kinetic theory | module gate | 3.34% | 0.0 | 0.0 | **PASS** |
| [rarefied] GPU BVH FMF Sentman Sphere, 400km LEO CubeSat & 0-1500km Cd(Kn) Bridge | `module` | owned | Sph Cd=2.300(2.316), 400km CS decay=346.5m/d T=275/213K shad=42%, DSMC Cyl Cd=1.27->1.48->1.76 | Sentman sph (<3%), 400km LEO decay/T/shadow, smooth DSMC->FMF Cd(Kn) | module gate | 0.65% | 0.0 | 0.0 | **PASS** |
| [fsi] Sparse 8^3 Brick LBM vs Dense Parity (<0.1%) & VRAM Savings (>=2x) | `module` | owned | active=32/128 bricks, VRAM savings=4.00x, L2 parity err=0.00064% | Sparse vs Dense L2 <0.1%, VRAM savings >=2.2x | module gate | 0.00% | 0.0 | 0.0 | **PASS** |
| [fsi] Dynamic 3-Level 2:1 GPU AMR Wake Conservation & Q/Grad-u Refinement | `module` | owned | 2:1=true, maxLv=3 (L3=16, L0=63), dm=0.00000%, dp=0.00000% | 2:1 balanced, 3 levels selective on wake, dm<0.01%, dp<0.05% | module gate | 0.00% | 0.0 | 0.0 | **PASS** |
| [fsi] Multi-GPU X-Axis Domain Decomposition Halo Parity (<0.05%) | `module` | owned | adapters=1, 4-rank parity=0.00000%, halo=31.2 MiB | 4-rank X-slab halo parity <0.05% vs monolithic | module gate | 0.00% | 0.0 | 0.0 | **PASS** |
| [fsi] 1-Way FSI Load Projection Force/Moment Conservation (<0.5%) & CalculiX/VTP | `module` | owned | Archimedes err=0.178%, GPU MEM->Mesh err=0.00000%, inp/fc/vtp=true | Direct hydro <0.5%, Conservative FSI <0.01%, CalculiX/FreeCAD/VTP valid | module gate | 0.18% | 0.0 | 0.0 | **PASS** |
| [fsi] Free 6-DoF RK4 Quaternions (Fall/Pendulum) & Coupled GPU Weathercock | `module` | owned | Pend60 err=0.0000%, Vane 22deg -> 7.1deg (restoring=true) | Pendulum err <0.05%, GPU weathercock restores 22deg -> <8deg | module gate | 0.00% | 0.0 | 0.0 | **PASS** |
| [fsi] Urban ABL Building Wake (CEDVAL/AIJ + Lawson), GPU Age of Air & ISO 7730 PMV | `module` | owned | CEDVAL xr/H=1.00 gam=1.41(Uncomfortable), Age=2.40s(ACE=98%), PMV=-0.75/0.15 | CEDVAL xr/H~1.5-3.5 gam>1.1, Age=2.40s(ACE~100%), ISO7730 PMV=-0.75/+0.16 | module gate | 0.00% | 0.0 | 0.0 | **PASS** |
| [opt] CST/FFD NSGA-II Pareto & Live GPU LBM Airfoil L/D Optimization | `module` | owned | ZDT1 err=0.0080 (N=36), GPU L/D: 3.15 -> 5.34 (+69.3%, Cl=0.43) | ZDT1 Pareto <0.02, GPU CST/FFD L/D gain >+15% | module gate | 0.80% | 0.0 | 0.0 | **PASS** |
| [opt] POD (SVD) & Exact DMD Vortex-Shedding Mode & Frequency Recovery (<1%) | `module` | owned | POD E2=96.6% rec_err=1.4e-15, DMD f=4.200Hz (ref 4.20Hz, err=0.000%) | POD E2>94%, rec<1e-5, DMD freq err <1% | module gate | 0.00% | 0.0 | 0.0 | **PASS** |
| [opt] RBF + Neural MLP Surrogate (R^2>0.98), Sobol Ishigami & FNO .npy | `module` | owned | RBF R^2=1.0000, MLP R^2=1.0000, Sobol err=0.010, npy=true | RBF/MLP R^2>0.98, Sobol err<0.04, valid .npy | module gate | 0.00% | 0.0 | 0.0 | **PASS** |
| [opt] Geometry Auto-Repair (Hole Cap/Winding/Baffle) & GPU Surface LIC | `module` | owned | repaired=watertight(holes=1, flip=true, vol_err=0.000%), LIC coh=6.3x, cam=true | watertight hole cap+flip (<0.1%), LIC coherence >3x, Director path valid | module gate | 0.00% | 0.0 | 0.0 | **PASS** |

## Time-Series Artifacts

- [cylinder_re100.csv](validation/cylinder_re100.csv)
- [sphere_re100.csv](validation/sphere_re100.csv)
- [sphere_re1000.csv](validation/sphere_re1000.csv)
- [naca0012_aoa_0.csv](validation/naca0012_aoa_0.csv), [naca0012_aoa_5.csv](validation/naca0012_aoa_5.csv), [naca0012_aoa_10.csv](validation/naca0012_aoa_10.csv)
