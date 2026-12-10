<div align="center">
  <img src="assets/icon.svg" alt="GaleCFD" width="108" />
  <h1>GaleCFD</h1>
  <p><strong>GPU-accelerated 3D Lattice Boltzmann CFD solver for external aerodynamics and internal cooling flows.</strong><br />
  Implemented in Rust and WGSL (<code>wgpu</code>) for Vulkan, Metal, DirectX 12, and browser WebGPU.</p>

  <p>
    <a href="https://github.com/Gak88/GaleCFD/releases/tag/v1.2.1"><img src="https://img.shields.io/badge/release-v1.2.1-2f81f7?style=flat-square" alt="Release v1.2.1" /></a>
    <a href="LICENSE-MIT"><img src="https://img.shields.io/badge/license-MIT%20%2F%20Apache--2.0-3fb950?style=flat-square" alt="License MIT OR Apache-2.0" /></a>
    <img src="https://img.shields.io/badge/platforms-Linux%20%C2%B7%20Windows%20%C2%B7%20macOS%20%C2%B7%20WebGPU-8957e5?style=flat-square" alt="Platforms" />
    <img src="https://img.shields.io/badge/stack-Rust%20%2B%20wgpu%20%2B%20WGSL-f0883e?style=flat-square" alt="Rust + wgpu" />
  </p>

  <p>
    <strong><a href="https://gak88.github.io/GaleCFD/">WebGPU Browser Demo</a></strong>
    &nbsp;&bull;&nbsp;
    <strong><a href="https://github.com/Gak88/GaleCFD/releases/tag/v1.2.1">Download v1.2.1</a></strong>
    &nbsp;&bull;&nbsp;
    <a href="docs/INSTALL.md">Installation Guide</a>
    &nbsp;&bull;&nbsp;
    <a href="#cad-plugins">CAD Integrations</a>
    &nbsp;&bull;&nbsp;
    <a href="#roadmap">Roadmap</a>
    &nbsp;&bull;&nbsp;
    <a href="#support-galecfd">Support</a>
  </p>

  <p>
    <strong>English</strong> &nbsp;|&nbsp; <a href="README.ru.md">Русский</a>
  </p>
</div>

<p align="center">
  <img src="docs/images/slotted_flap_high.gif" alt="GaleCFD 9.83M-cell GPU simulation of flow over a multi-element slotted flap with streamlines and Q-criterion vortex cores" width="100%" />
  <br />
  <em>9.83M-cell GPU simulation of a multi-element slotted flap: velocity streamlines, 3D Q-criterion vortex cores, and aerodynamic coefficients (Cl, Cd, L/D).</em>
</p>

---

## Applications

<table>
  <tr>
    <td width="50%" align="center" valign="top">
      <img src="docs/images/hero_5015_printer_duct.png" alt="5015 part-cooling duct internal flow simulation" width="100%" /><br />
      <strong>Additive Manufacturing &amp; Part-Cooling Ducts</strong><br />
      Simulate 5015 radial blowers, 4010/4020 axial fans, and CPAP turbines coupled with nonlinear fan P–Q resistance curves prior to fabrication.
    </td>
    <td width="50%" align="center" valign="top">
      <img src="docs/images/hero_2u_server_airflow.png" alt="2U server chassis 3x8038 internal airflow simulation" width="100%" /><br />
      <strong>Enclosures, NAS &amp; Server Cooling</strong><br />
      Evaluate ~50 built-in fan curves (80–200 mm PC, low-profile ITX, storage bays, 1U–4U chassis fans, or custom CFM/Pa specifications) and determine system operating points.
    </td>
  </tr>
  <tr>
    <td width="50%" align="center" valign="top">
      <img src="docs/images/hero_naca0012_showcase.png" alt="NACA 0012 wing surface pressure, streamlines, and 3D wingtip vortices" width="100%" /><br />
      <strong>Aerodynamics of Wings, UAVs &amp; High-Lift Devices</strong><br />
      Compute $C_l$, $C_d$, $L/D$, flow separation, and wingtip vortex structures across angles of attack — from flying wings to multi-element slotted flaps.
    </td>
    <td width="50%" align="center" valign="top">
      <img src="docs/images/audit_ahmed_body.png" alt="Ahmed reference body over moving ground boundary" width="100%" /><br />
      <strong>Vehicle Aerodynamics &amp; Ground Effect</strong><br />
      Model ground vehicles above a moving-belt boundary condition (<code>Moving Belt</code>), resolve near-wake vortical structures, and evaluate geometric revisions.
    </td>
  </tr>
  <tr>
    <td width="50%" align="center" valign="top">
      <img src="docs/images/demo_dxf_2d_airfoil.png" alt="Real-time 2D DXF airfoil simulation" width="100%" /><br />
      <strong>2D Planar Flow Laboratory (D2Q9)</strong><br />
      Import 2D <code>.dxf</code> or <code>.svg</code> contours directly into an interactive D2Q9 solver or define solid boundaries manually on the grid.
    </td>
    <td width="50%" align="center" valign="top">
      <img src="docs/images/demo_svg_3d_duct.png" alt="Extruded SVG nozzle 3D simulation" width="100%" /><br />
      <strong>Extruded 2D-to-3D Cross-Sections</strong><br />
      Extrude planar <code>.dxf</code> / <code>.svg</code> contours (preserving internal cutouts and mounting holes) into watertight 3D duct or wing meshes.
    </td>
  </tr>
</table>

---

## Technical Overview and Comparison

- **Automated BVH Voxelization, Auto-Octree AMR &amp; Multi-Body Assemblies:** Parallel Flat Linear BVH signed-distance voxelization processes `.stl`, `.obj`, `.3mf` (hierarchical components and Production Extension `p:path` external models), `.step`/`.iges`, `.dxf`, and `.svg` meshes with sub-cell exact normals, double-sided thin baffles, per-object transforms, role assignments (`Solid`, `FanZone`, `PorousZone`, `InletPatch`, `OutletPatch`), and `.galecfd` project files. Enabling **Nested 2:1 Refinement** (`--octree` / `--nested`) automatically builds a surface-conforming 3D `2:1` Sparse `8³` Brick Octree with live vorticity/Q-criterion Dynamic Wake AMR (`9.2–9.5×` VRAM savings) or a 2–4 level curvature-aware nested hierarchy.
- **Working Fluids, Atmosphere (`0–1500 km`) &amp; Porous Media:** Built-in properties for air (`0–1500 km`), helium, argon, Mars CO₂, methane, water, 50/50 water-glycol, dielectric immersion oil, and custom gases/liquids; 7-layer ISA / GOST 4401-81 (`0–86 km`) + US76/NRLMSISE-00-class (`86–1500 km`) profiles with Knudsen number (`Kn`) regime warnings; pure-FP32 isotropic and oriented orthotropic Darcy–Forchheimer zones (including nested grids); duct `MassFlow` / `Pressure` BCs; and passive scalar / RH% transport.
- **Pure-FP32 Vendor-Neutral GPU Execution &amp; 3D Probes:** Written in Rust and `wgpu` (pure-FP32 WGSL compute/render shaders with full `vec4<f32>` velocity/pressure storage and Duprat non-equilibrium WMLES), executing natively on NVIDIA, AMD, Intel, and Apple Silicon via Vulkan, Metal, and DirectX 12, as well as WebGPU in supported browsers, with GPU-side `PointProbe`, `LineRake`, `FluxPlane` mass-conservation monitors, and interactive 3D `ClipBox` clipping.
- **25-Language Interface (`🌐`):** Native desktop UI, WebGPU frontend, and `--lang <code>` CLI flag support 25 locales with compact CJK fallback glyphs.
- **Permissive Dual License (`MIT OR Apache-2.0`):** Suitable for academic coursework, open-source hardware engineering, and commercial workflows without runtime restrictions.

| Solver | License &amp; Cost | Grid Generation | Compute Backend | Browser Execution | Primary Scope |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **GaleCFD** | Open Source (`MIT / Apache-2.0`) | **Automated SDF + 2:1 Octree AMR (`< 0.15s`)** | Vulkan / Metal / DX12 / WebGPU | **Yes (WebGPU)** | Rapid 3D aero &amp; cooling iteration, CAD screening |
| **ANSYS Fluent / Star-CCM+** | Commercial license | Body-fitted polyhedral/hex | CPU / NVIDIA CUDA | No | Certified industrial &amp; compressible RANS/LES |
| **OpenFOAM** | Open Source (`GPLv3`) | `snappyHexMesh` / `blockMesh` | Primarily CPU | No | Custom PDE models and compressible/multiphase FVM |
| **SimScale** | Commercial SaaS / public tier | Cloud-side meshing | Remote servers | Web client | Cloud FVM/LBM engineering workflows |
| **FluidX3D** | Non-commercial / commercial | Automated Cartesian LBM | OpenCL | No | Batch multi-GPU LBM research |
| **XFOIL / XFLR5** | Open Source (`GPL`) | 2D viscous-inviscid panels | CPU | No | Low-Re 2D airfoil polars and lifting-line analysis |

*Scope note:* GaleCFD `v1.2.1` provides a pure-FP32 incompressible-limit 3D/2D Lattice Boltzmann core (`Ma < 0.3`) with automatic surface-conforming `2:1` Sparse Brick Octree + Dynamic Wake AMR together with modular GPU/CPU physics subsystems for thermal transport (`-100..+1000 °C`, CHT), R&D analytics, icing & anti-icing (`IPS`), rotating machinery, shock-free subsonic compressibility (`Ma ≤ 0.65`), rarefied/orbital flows (`70–1500 km`), Multi-GPU/6-DoF/1-way FSI, and shape optimization. It is designed for rapid GPU engineering estimation rather than certification-grade analysis: several modules are validated against experimental and analytical datasets, while broader experimental validation and deep 3D GUI wiring continue iteratively. Critical results should always be cross-checked experimentally or in dedicated reference solvers. Transonic and supersonic shock-capturing flows (`Ma > 0.65`) are planned for future work.

---

## Installation and Quick Start

### 1. Installation ([platform details](docs/INSTALL.md))

- **Browser (WebGPU):** Open **[https://gak88.github.io/GaleCFD/](https://gak88.github.io/GaleCFD/)** in Chrome/Edge 113+ or Safari 17.4+.
  - **Linux (Chrome / Chromium / Brave / Edge / YaBrowser):** Hardware WebGPU and Vulkan are frequently disabled by default on Linux. Enable `chrome://flags/#enable-unsafe-webgpu` and `chrome://flags/#enable-vulkan` (`edge://flags/`, `brave://flags/`, `browser://flags/` in YaBrowser; also verify `#ignore-gpu-blocklist` if `webgpu found no adapters` occurs), relaunch the browser, and reload **[https://gak88.github.io/GaleCFD/](https://gak88.github.io/GaleCFD/)**.
- **Linux (user-local script into `~/.local`):**
  ```bash
  curl -fsSL https://raw.githubusercontent.com/Gak88/GaleCFD/main/packaging/install.sh | bash
  ```
- **Ubuntu / Debian / Mint (`.deb`):** `sudo apt install ./galecfd_1.2.1_amd64.deb` ([Releases](https://github.com/Gak88/GaleCFD/releases))
- **Fedora / openSUSE (`.rpm`):** `sudo dnf install ./galecfd-1.2.1-1.x86_64.rpm` ([Releases](https://github.com/Gak88/GaleCFD/releases))
- **Arch / AppImage / Flatpak:** Packages and build manifests are documented in [docs/INSTALL.md](docs/INSTALL.md).
- **Windows 10/11:** Install `GaleCFD-1.2.1-x86_64.msi` or extract the portable `.zip` from [Releases](https://github.com/Gak88/GaleCFD/releases).
- **macOS (Apple Silicon &amp; Intel):** Mount `GaleCFD-1.2.1-arm64.dmg` (or `x86_64.dmg`) and move **GaleCFD.app** to `/Applications`.

### 2. Simulation Workflow

1. **Import geometry:** Load any `.stl`, `.obj`, `.3mf`, `.step`/`.iges`, `.galecfd`, `.dxf`, or `.svg` file via drag-and-drop, or select one of the 17 built-in geometries. For planar `.dxf` / `.svg` profiles, select **`→ 2D`** for 2D simulation or specify **`Extrude [m]`** → **`Extrude → 3D`**.
2. **Configure boundary conditions:**
   - **External Tunnel:** Specify **Angle of Attack**, **Wind Speed**, **`Moving Belt`** ground condition, **`Nested 2:1 Refinement`** (automatically activates surface-conforming `2:1` Sparse Brick Octree + Dynamic Wake AMR on desktop GPUs, or multi-level nested grids), and turbulence closure (`WALE` / `Duprat Slip WMLES`).
   - **Internal / Fan:** Select **`Internal / Fan`**, assign a fan preset (`5015`, `WS7040`, `120×25`, `80×38`, NAS, or **`Custom`** `CFM` / `Pa`), set `PWM %`, and track the operating point on the **$P\text{–}Q$ curve**.
3. **Post-processing and export:** Inspect surface $C_p$, 200k advected streamlines, X/Y/Z planar slices, and 3D Q-criterion vortex isosurfaces, then export **`Export CSV`**, **`Snapshot PNG`**, or **`Record GIF`**.

### Viewport Controls

| Input | 3D Wind Tunnel | 2D D2Q9 Domain |
| :--- | :--- | :--- |
| **Left-drag** | Orbit camera | Draw solid boundary |
| **Right-drag / Middle-drag** | Pan camera | Remove solid boundary |
| **Scroll wheel / Pinch** | Zoom | — |
| **Double-click** | Reset camera | — |

<details>
<summary><strong>Command-Line Interface Examples</strong></summary>

```bash
# Launch desktop GUI
galecfd

# Real-time 2D D2Q9 simulation from a DXF profile
galecfd --dxf assets/airfoil_profile.dxf --2d --aoa 12 --re 300 --steps 4500 --screenshot airfoil2d.png

# 3D extruded SVG duct profile in external flow
galecfd --svg assets/duct_section.svg --extrude 0.08 --steps 2000 --screenshot duct3d.png

# Internal 5015 cooling duct with coupled fan P-Q boundary
galecfd --preset printer-duct-5015 --mode internal --fan 5015 --fan-pwm 100 --steps 4500 --screenshot fan5015.png

# Headless PNG frame sequence and animated GIF capture
galecfd --preset slotted-flap --aoa 4 --steps 3600 --frame-every 36 --record-gif wake.gif --record-dir frames

# Multi-body 3MF assembly with explicit reference scale L, water coolant, and FluxPlane probes
galecfd --3mf assembly.3mf --l-phys 0.45 --fluid water --mass-flow 0.05 --flux-plane 0.25 --flux-plane 0.75 --steps 3500

# Custom STL enclosure with custom 92 mm cooling fan curve
galecfd --stl chassis.stl --mode internal --fan custom --fan-diameter-mm 92 --fan-cfm 55 --fan-pa 160 --steps 3500

# Surface-conforming 3-level 2:1 Sparse Brick Octree + Dynamic Wake AMR (virtual 512x256x256 in ~440 MiB VRAM)
galecfd --headless --preset fpv-wing --grid fast --octree --octree-levels 3 --aoa 6 --re 200000 --turbulence wmles --steps 800

# High-altitude aerodynamic run from a saved .galecfd project at 45 km
galecfd --headless --project mission.galecfd --altitude-km 45 --steps 2500 --screenshot strat.png

# Automated 55-benchmark pure-FP32 validation suite, extended physics audit, and GPU bandwidth benchmark
galecfd --headless --validate
galecfd --headless --physics-audit
galecfd --headless --bench
```

</details>

---

<h2 id="cad-plugins">CAD Integrations</h2>

Direct export scripts in `integrations/` launch GaleCFD from supported modeling tools:

- **FreeCAD ([guide](integrations/freecad/README.md)):** Workbench toolbar action and `GaleCFD.FCMacro` supporting external flow and internal fan modes.
- **Blender 4.2+ ([guide](integrations/blender/README.md)):** 3D Viewport sidebar (`N`-panel) extension with modifier evaluation and headless telemetry output.
- **CADCraft ([guide](integrations/cadcraft/README.md)):** Direct 2D (`--2d`), 3D extrusion (`--extrude`), and JSON-RPC `--mcp-stdio` integration.

---

## Verification and Validation

GaleCFD is verified against analytical Navier–Stokes solutions, wind-tunnel reference datasets, and fan P–Q orifice throttling measurements (executed on NVIDIA GeForce RTX 4070 Ti SUPER via Vulkan):

- **Analytical Navier–Stokes (`< 0.05%` error):** 3D circular Hagen–Poiseuille pipe (`0.045%` → `0.0056%` $L_2$ error, 2nd-order spatial convergence), plane Couette flow (`0.0037%`), and Taylor–Green vortex decay (`0.014%`).
- **Turbulent Cylinder Wake:** `Re = 3900` circular cylinder yields $C_d = 1.014$, Strouhal number $St = 0.216$, and base suction $-C_{p,b} = 0.935$ (cf. Parnaudeau et al. 2008).
- **Cambered Airfoils &amp; Multi-Element High-Lift:** 2:1 nested refinement reproduces `NACA 2412` / `NACA 4412` zero-AoA camber lift and high-AoA stall drop (`1.67 → 1.61`), `Eppler E387` low-Re trends, and slotted-flap high-lift increment ($C_l = 2.04$).
- **Ground-Vehicle Aerodynamics (`MovingBelt`):** 3-level nested ERCOFTAC Ahmed body obtains $C_d(25^\circ) = 0.324$ vs $C_d(35^\circ) = 0.312$, reproducing the critical rear-slant drag transition ($\Delta C_d = +0.012$).
- **Fan P–Q Coupling, Anti-Icing, Modular Suite &amp; Pure-FP32 Throughput:** Orifice throttling on a `4028` fan matches the reference P–Q curve within `1.3%–1.8%`. Anti-icing sizing (`galecfd-multiphase`) is validated against NASA Lewis/Glenn IRT experimental Cases 22B, 22A, 67B, and 67A (Al-Khalil 1997, `9.16%` mean error) and NASA TM-105743 glaze/rime tests with `0.00%` GPU↔CPU Messinger parity. The automated 55-benchmark pure-FP32 `galecfd --headless --validate` suite covers core aerodynamics, `0–1500 km` atmosphere (`0.006%` vs GOST 4401-81 / US76), Darcy–Forchheimer + `45°` anisotropic porous media, water dual intake/exhaust fans (`814.9× ΔP`), `FluxPlane` mass conservation (`0.030%` max error), and all modular physics crates. Pure-FP32 single-GPU update rates reach `3,415–6,011 MLUPS/s` (`3,644 MLUPS/s` at `512×256×256`, `554 GB/s` = `82.4%` peak DRAM bandwidth; `2,874–2,903 MLUPS/s` with pure `vec4<f32>` WALE buffers), while 3-level **Auto-Octree + Dynamic Wake AMR** resolves an equivalent `512×256×256` virtual boundary layer in `430–444 MiB` VRAM (**`9.2–9.5×`** VRAM savings).

Detailed tables, CSV outputs, and methodology are archived in [docs/VALIDATION.md](docs/VALIDATION.md) and [docs/PHYSICS_AUDIT.md](docs/PHYSICS_AUDIT.md).

<details>
<summary><strong>Solver and Software Architecture</strong></summary>

- **Layer 0 (pure CPU):** `galecfd-atmosphere` (`0–1500 km` ISA/US76/NRLMSISE-00 + Knudsen), `galecfd-fluids`, `galecfd-fans` (~50 P–Q models), `galecfd-geo` (`.stl`, `.obj`, `.3mf`, `.dxf`, `.svg`, `.step`/`.iges`, parallel Flat Linear BVH SDF with sub-cell exact normals and thin-baffle ray queries), and `galecfd-project` (`.galecfd` serialization with transparent v1.x FP16 upgrade).
- **Layer 1 (GPU Core &amp; Render):** `galecfd-gpu` (`SimulationWorld`, `PhysicsModule`, 6-phase scheduler, VRAM pre-flight), `galecfd-lbm` + `shaders/` (pure-FP32 in-place AA `D3Q19` HRR-Cumulant, Guo forcing, TVD 2nd-order Quadratic Bouzidi + thin baffles, WALE / Duprat non-equilibrium WMLES, automatic 2–4 level `NestedGridSolver`, production `Sparse 8³ Brick` solver, surface-conforming 3D `2:1` `SparseOctreeSolver` + Dynamic Wake AMR, `MEM`), and `galecfd-render` (3D viewport, $C_p$, slices, 200k streamlines, volumetric Q-criterion, PNG/GIF capture).
- **Layer 2 (Physics Modules &amp; Apps):** `galecfd-internal`, `galecfd-transport`, `galecfd-thermal`, `galecfd-analytics`, `galecfd-multiphase`, `galecfd-rotors`, `galecfd-rarefied`, `galecfd-fsi`, `galecfd-opt`, plus `galecfd-ffi` / `galecfd-py` / `galecfd-wasm-sdk`, `galecfd-cli`, and `galecfd-gui`.

</details>

---

<h2 id="roadmap">Roadmap</h2>

Subsystems are listed in rollout order together with their current implementation status:

| Order | Module / Subsystem | Implementation Status | Key Capabilities |
| :---: | :--- | :--- | :--- |
| **1** | **Core LBM, Auto-Octree AMR, Multi-Body Assemblies, Real Fluids &amp; Atmosphere (`0–1500 km`)** | **Implemented (GUI + CLI + validated)** | Pure-FP32 3D `D3Q19` HRR-Cumulant + WALE / Duprat WMLES + sub-cell BVH normals &amp; double-sided thin baffles + automatic 2–4 level nested refinement &amp; `2:1` Sparse Brick Octree with Dynamic Wake AMR + 2D `D2Q9`, multi-body `SceneTree` &amp; `.3mf` import, multi-fan $P\text{–}Q(\rho)$ (`Intake`/`Exhaust`), isotropic/anisotropic Darcy–Forchheimer porous media, `0–1500 km` atmosphere + Knudsen warnings, gases/liquids/coolants, duct `MassFlow`/`Pressure` BCs, TVD passive scalar + RH%, `FluxPlane`/`LineRake`/`PointProbe`, 3D `ClipBox`, `.galecfd` projects |
| **2** | **Thermal Transport (`-100..+1000 °C`), Buoyancy &amp; CHT** | **Implemented (GPU solver + GUI/CLI + benchmarks; multi-body CHT UI expanding)** | Pure-FP32 thermal `D3Q7` energy solver with arbitrary 3D gravity vector $\vec{g}$ (including `+g_y` and `0g`), temperature-dependent transport properties, Low-Mach variable-density thermal flows, solid `CHT`, Li–Mei–Klausner bounded curved Dirichlet BC, thermal contact resistance, surface radiation ($\varepsilon\sigma T^4$), headless `--thermal` CLI |
| **3** | **Post-Processing, Verification Metrics, CAD &amp; Parametric Sweeps** | **Implemented (Core + GUI telemetry + benchmarks; expanded plot studio in progress)** | 6-DoF per-body MEM moments, $C_p$ / $C_f$ / $y^+$ / $h$ / $Nu$ / $u^+(y^+)$ diagnostics, Hann FFT/Strouhal PSD, Richardson **GCI** discretization uncertainty, VTK / SVG / PDF / LaTeX export, A/B case diff, warm-started polar/parametric sweeps, `.step`/`.iges` CAD import |
| **4** | **Dispersed Multiphase, Ice Accretion &amp; Anti-Icing Systems (IPS)** | **Core solver &amp; NASA IRT validation implemented · deeper 3D GUI coupling in progress** | GPU Lagrangian/Eulerian droplet and particle tracking, local collection efficiency $\beta(s)$, strictly monotonic GPU/CPU Messinger glaze/rime icing with runback film, 1D implicit chordwise metallic skin conduction, 3D ice-morphing, and electro-thermal / bleed-air IPS sizing validated against NASA IRT (Al-Khalil 1997, TM-105743) |
| **5** | **Actuator Models, Rotating Frames (`MRF` / `Sliding Mesh`) &amp; Moving Boundaries** | **GPU kernels, benchmarks &amp; GUI panel implemented · live 3D scene wiring in progress** | Actuator Disk (`BEMT`) and Actuator Line (`ALM`) rotor models, rotating wheel BCs over `Moving Belt`, `MRF` and GPU `Sliding Mesh` for 3D fan/impeller/pump blades, Moving Solid IBM prescribed rigid-body motion |
| **6** | **Subsonic Compressibility (`Ma ≤ 0.65`), Aeroacoustics &amp; Rarefied Flows (`70–1500 km`)** | **Solvers, benchmarks &amp; GUI panel implemented · viewport integration &amp; field validation in progress** | Shock-free subsonic compressible HRR-CLBM up to `Ma = 0.65`, $\gamma\text{–}Re_\theta$ laminar-turbulent transition, FW-H aeroacoustics (`dB(A)` + beamforming), and `70–1500 km` rarefied flight (Maxwell Slip, GPU `DSMC`, BVH `FMF` orbital drag and heating) |
| **7** | **Sparse Block Grids (`8³`), Dynamic Octree AMR, Multi-GPU, 6-DoF &amp; One-Way FSI** | **Sparse `8³` Bricks &amp; Dynamic 3D Octree AMR integrated into main GUI/CLI/renderer · Multi-GPU/FSI viewport loop expanding** | Production `Sparse 8³` brick AA-HRR-Cumulant solver &amp; surface-conforming `2:1` Octree + live Dynamic Wake AMR (`9.2–9.5×` VRAM savings), Multi-GPU execution (Vulkan X-halo), `1-Way FSI` surface load export (`CalculiX`/FreeCAD FEM/VTK), coupled free `6-DoF` rigid-body flight dynamics, `ABL` urban wind &amp; ISO 7730 `PMV-PPD` thermal comfort |
| **8** | **Language SDKs, Shape Optimization &amp; Modal Analysis** | **Libraries, bindings, RPC/batch CLI &amp; benchmarks implemented · package publishing &amp; GUI workflows in progress** | **Rust**, **Python** (`ctypes`/`NumPy`), **C/C++ ABI** (**MATLAB**, **C#/.NET**, **Julia**, **Fortran**), **JS/TS WebGPU**, and HTTP JSON-RPC 2.0 SDKs; `CST`/`FFD` + `NSGA-II` Pareto optimization; `POD`/`DMD` modal analysis &amp; RBF/MLP surrogate; STL repair/baffles, GPU Surface LIC, keyframed camera trajectories |
| **9** | **Transonic &amp; Supersonic Compressible Flows (`Ma > 0.65`)** | **Planned** | Shock-capturing compressible solver for transonic and supersonic aerodynamics (`Ma > 0.65`) |

---

<h2 id="support-galecfd">Project Support</h2>

GaleCFD is distributed in full under dual permissive licensing (`MIT OR Apache-2.0`) — with no paid features, restricted builds, or donor-only tiers. Voluntary contributions supporting maintenance and ongoing development can be sent via:

- **[Boosty](https://boosty.to/galecfd)** — one-time and recurring voluntary contributions
- **[Lava.top](https://app.lava.top/galecfd)** — international Visa / Mastercard, Apple Pay, PayPal, and regional cards

---

## Contributing and License

Dual-licensed under **MIT** ([LICENSE-MIT](LICENSE-MIT)) or **Apache-2.0** ([LICENSE-APACHE](LICENSE-APACHE)), at your option. Contributions, issue reports, CAD plugin updates, and validation benchmarks are governed by [CONTRIBUTING.md](CONTRIBUTING.md).
