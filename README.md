<div align="center">
  <img src="assets/icon.svg" alt="GaleCFD" width="108" />
  <h1>GaleCFD</h1>
  <p><strong>Drop any 3D model into a real-time virtual wind tunnel on your GPU.</strong><br />
  Free, open-source airflow &amp; cooling simulator — no manual meshing, no cloud queues, no CUDA lock-in.</p>

  <p>
    <a href="https://github.com/Gak88/GaleCFD/releases"><img src="https://img.shields.io/badge/release-v1.0.2-2f81f7?style=flat-square" alt="Release v1.0.2" /></a>
    <a href="LICENSE-MIT"><img src="https://img.shields.io/badge/license-MIT%20%2F%20Apache--2.0-3fb950?style=flat-square" alt="License MIT OR Apache-2.0" /></a>
    <img src="https://img.shields.io/badge/platforms-Linux%20%C2%B7%20Windows%20%C2%B7%20macOS%20%C2%B7%20WebGPU-8957e5?style=flat-square" alt="Platforms" />
    <img src="https://img.shields.io/badge/stack-Rust%20%2B%20wgpu%20%2B%20WGSL-f0883e?style=flat-square" alt="Rust + wgpu" />
  </p>

  <p>
    <strong><a href="https://gak88.github.io/GaleCFD/">Try Live in Browser (WebGPU)</a></strong>
    &nbsp;&bull;&nbsp;
    <strong><a href="https://github.com/Gak88/GaleCFD/releases">Download v1.0.2</a></strong>
    &nbsp;&bull;&nbsp;
    <a href="docs/INSTALL.md">Install Guide</a>
    &nbsp;&bull;&nbsp;
    <a href="#cad-plugins">CAD Plugins</a>
    &nbsp;&bull;&nbsp;
    <a href="#support-galecfd">Support</a>
  </p>

  <p>
    <strong>English</strong> &nbsp;|&nbsp; <a href="README.ru.md">Русский</a>
  </p>
</div>

<p align="center">
  <img src="docs/images/slotted_flap_high.gif" alt="GaleCFD live 9.83M-cell GPU airflow over a multi-element slotted flap with streamlines and vortex cores" width="100%" />
  <br />
  <em>Live 9.83M-cell GPU airflow over a multi-element slotted flap: real-time streamlines, 3D Q-criterion vortex cores, and live Cl / Cd / L/D telemetry.</em>
</p>

---

## What Can You Simulate?

<table>
  <tr>
    <td width="50%" align="center" valign="top">
      <img src="docs/images/hero_5015_printer_duct.png" alt="5015 part-cooling duct internal simulation" width="100%" /><br />
      <strong>3D Printing &amp; Part-Cooling Ducts</strong><br />
      Test 5015 blowers, 4010/4020 fans, and CPAP turbines against realistic fan P–Q curves before sending a single gram of filament to the printer.
    </td>
    <td width="50%" align="center" valign="top">
      <img src="docs/images/hero_2u_server_airflow.png" alt="2U server chassis 3x8038 cooling simulation" width="100%" /><br />
      <strong>PC Cases, NAS &amp; Server Cooling</strong><br />
      Simulate ~50 built-in fan presets (80–200 mm PC, slim ITX, NAS drive cages, 1U–4U data-center fans, or custom datasheet CFM/Pa) with live P–Q operating points.
    </td>
  </tr>
  <tr>
    <td width="50%" align="center" valign="top">
      <img src="docs/images/hero_naca0012_showcase.png" alt="NACA 0012 wing surface pressure, streamlines, and 3D wingtip vortices" width="100%" /><br />
      <strong>Wings, Drones &amp; High-Lift Aero</strong><br />
      Inspect lift, drag, L/D ratio, stall behavior, and wingtip vortices across angles of attack — from FPV flying wings to slotted flaps.
    </td>
    <td width="50%" align="center" valign="top">
      <img src="docs/images/audit_ahmed_body.png" alt="Car aerodynamics over moving road" width="100%" /><br />
      <strong>Cars, Spoilers &amp; Moving Road</strong><br />
      Place vehicle bodies over a moving ground belt (<code>Moving Belt</code>), inspect wake turbulence, and compare body revisions in seconds.
    </td>
  </tr>
  <tr>
    <td width="50%" align="center" valign="top">
      <img src="docs/images/demo_dxf_2d_airfoil.png" alt="Real-time 2D DXF airfoil airflow" width="100%" /><br />
      <strong>Instant 2D CAD Sketch Tunnel</strong><br />
      Drop a <code>.dxf</code> or <code>.svg</code> drawing straight into the interactive 2D vortex lab or paint walls live with your mouse.
    </td>
    <td width="50%" align="center" valign="top">
      <img src="docs/images/demo_svg_3d_duct.png" alt="Extruded SVG nozzle 3D simulation" width="100%" /><br />
      <strong>2D Profiles Extruded to 3D</strong><br />
      Automatically extrude 2D <code>.dxf</code> / <code>.svg</code> cross-sections (with holes and bolt cutouts intact) into watertight 3D ducts or wings.
    </td>
  </tr>
</table>

---

## Why GaleCFD?

- **Zero meshing headaches:** Automatic GPU/BVH signed-distance voxelization handles imperfect `.stl`, `.obj`, `.dxf`, and `.svg` geometry in milliseconds — no `snappyHexMesh` cleanup required.
- **Runs on ANY modern GPU — even in your browser:** Built in pure Rust + `wgpu`, running natively on **NVIDIA, AMD, Intel, and Apple Silicon** via Vulkan, Metal, DirectX 12, or zero-install **WebGPU** in Chrome/Edge/Safari.
- **Interactive 3D cockpit:** Adjust wind speed, angle of attack, fan PWM%, cross-section cutaway slices, streamlines, and 3D vortex cores live while watching drag, lift, or fan pressure converge.
- **25-language interface (`🌐`):** Native Desktop GUI, WebGPU landing page, and `--lang <code>` CLI support across 25 languages with instant switching and compact CJK glyphs.
- **Permissive open source (`MIT OR Apache-2.0`):** Use it freely at home, in universities, in open-source hardware projects, or inside commercial R&amp;D pipelines.

| Simulator | License &amp; Cost | Setup / Meshing | GPU Support | Browser Mode | Best For |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **GaleCFD** | Free (`MIT / Apache-2.0`) | **Automatic (`< 0.15s`)** | Any (Vulkan / Metal / DX12) | **Yes (WebGPU)** | Fast 3D design iteration, ducts/fans, CAD workflows |
| **ANSYS Fluent / Star-CCM+** | Commercial (`$$$$`) | Manual volumetric meshing | NVIDIA CUDA / CPU | No | Certified aerospace / F1 production sign-off |
| **OpenFOAM** | Free (`GPLv3`) | `snappyHexMesh` + CLI configs | Mostly CPU | No | Custom research PDE setups |
| **SimScale** | Paid SaaS / public free tier | Cloud meshing &amp; queues | Cloud servers | Web UI | Cloud team collaboration |
| **FluidX3D** | Non-commercial / paid commercial | Automatic LBM | OpenCL | No | Batch LBM research |
| **XFOIL / XFLR5** | Free (`GPL`) | 2D panels only | CPU | No | Clean low-Re 2D wing polars only |

*Scope note:* GaleCFD `v1.0` solves subsonic airflow (`Ma < 0.3`) using an isothermal Lattice Boltzmann solver. High-temperature thermodynamics (`-100..+1000 °C`), icing/anti-icing, pure subsonic compressibility (`Ma ≤ 0.65`), and high-altitude rarefied/orbital aerodynamics (`0–1500 km`) are structured sequentially across the `1.x` roadmap below.

---

## Quick Start

### 1. Install in 10 Seconds ([full instructions for all OS](docs/INSTALL.md))

- **Browser (no install):** Open **[https://gak88.github.io/GaleCFD/](https://gak88.github.io/GaleCFD/)** in Chrome/Edge 113+ or Safari 17.4+.
  - **Linux (Chrome / Chromium / Brave / Edge / YaBrowser):** hardware WebGPU &amp; Vulkan are disabled by default on Linux — copy and open `chrome://flags/#enable-unsafe-webgpu` and `chrome://flags/#enable-vulkan` (`edge://flags/`, `brave://flags/`, `browser://flags/` in YaBrowser; also check `#ignore-gpu-blocklist` if `webgpu found no adapters` appears), set them to **Enabled**, click **Relaunch**, and reopen **[https://gak88.github.io/GaleCFD/](https://gak88.github.io/GaleCFD/)**.
- **Linux (one-line, rootless `~/.local`):**
  ```bash
  curl -fsSL https://raw.githubusercontent.com/Gak88/GaleCFD/main/packaging/install.sh | bash
  ```
- **Ubuntu / Debian / Mint (`.deb`):** `sudo apt install ./galecfd_1.0.2_amd64.deb` ([Releases](https://github.com/Gak88/GaleCFD/releases))
- **Fedora / openSUSE (`.rpm`):** `sudo dnf install ./galecfd-1.0.2-1.x86_64.rpm` ([Releases](https://github.com/Gak88/GaleCFD/releases))
- **Arch / AppImage / Flatpak:** Manifests and portable bundles in [docs/INSTALL.md](docs/INSTALL.md).
- **Windows 10/11:** Run `GaleCFD-1.0.2-x86_64.msi` or portable `.zip` from [Releases](https://github.com/Gak88/GaleCFD/releases).
- **macOS (Apple Silicon &amp; Intel):** Open `GaleCFD-1.0.2-arm64.dmg` (or `x86_64.dmg`) and drag **GaleCFD.app** to Applications.

### 2. Simulate Your Model in 3 Steps

1. **Load geometry:** Drag and drop any `.stl`, `.obj`, `.dxf`, or `.svg` file directly into the window, or pick one of the 17 built-in presets. For 2D `.dxf` / `.svg` profiles, click **`→ 2D`** for instant 2D airflow or adjust **`Extrude [m]`** → **`Extrude → 3D`**.
2. **Pick your airflow setup:**
   - **External Tunnel:** Adjust **Angle of Attack**, **Wind Speed**, **`Moving Belt`** ground for cars, **`Nested 2:1 Refinement`**, and turbulence (`WALE` / `Slip WMLES`).
   - **Internal / Fan:** Switch to **`Internal / Fan`**, select your cooler (`5015`, `WS7040`, `120×25`, `80×38`, NAS, or **`Custom`** `CFM` / `Pa`), set `PWM %`, and watch the live **$P\text{–}Q$ curve** settle onto the real duct resistance.
3. **Inspect &amp; export:** Toggle surface pressure $C_p$, 200k animated streamlines, X/Y/Z cutaway slices, and 3D Q-criterion vortex cores, then click **`Export CSV`**, **`Snapshot PNG`**, or **`Record GIF`**.

### Controls

| Input | 3D Wind Tunnel | 2D Kármán Lab |
| :--- | :--- | :--- |
| **Left-drag** | Orbit camera | Paint solid obstacle |
| **Right-drag / Middle-drag** | Pan camera | Erase obstacle |
| **Mouse wheel / Trackpad pinch** | Zoom in &amp; out | — |
| **Double-click** | Reset camera | — |

<details>
<summary><strong>Command-Line &amp; Batch Automation Examples</strong></summary>

```bash
# Launch desktop interactive GUI
galecfd

# 2D real-time tunnel on a CAD DXF airfoil profile
galecfd --dxf assets/airfoil_profile.dxf --2d --aoa 12 --re 300 --steps 4500 --screenshot airfoil2d.png

# 3D extruded SVG profile into the wind tunnel
galecfd --svg assets/duct_section.svg --extrude 0.08 --steps 2000 --screenshot duct3d.png

# Internal 5015 printer duct cooling fan simulation
galecfd --preset printer-duct-5015 --mode internal --fan 5015 --fan-pwm 100 --steps 4500 --screenshot fan5015.png

# Record an animated GIF or PNG frame sequence during headless 3D simulation
galecfd --preset slotted-flap --aoa 4 --steps 3600 --frame-every 36 --record-gif wake.gif --record-dir frames

# Built-in scientific validation, extended physics audit & GPU bandwidth benchmarks
galecfd --validate
galecfd --physics-audit
galecfd --bench
```

</details>

---

<h2 id="cad-plugins">One-Click CAD Plugins</h2>

Send your geometry straight from your CAD tool into GaleCFD without hunting for temporary files (`integrations/`):

- **FreeCAD ([guide](integrations/freecad/README.md)):** Workbench toolbar button &amp; `GaleCFD.FCMacro` with fan/aero launch options.
- **Blender 4.2+ ([guide](integrations/blender/README.md)):** N-Sidebar add-on with modifier-evaluated export and headless telemetry baking.
- **CADCraft ([guide](integrations/cadcraft/README.md)):** 2D (`--2d`), 3D extrusion (`--extrude`), and JSON-RPC `--mcp-stdio` automation bridge.

---

## Real Physics, Validated

GaleCFD is continuously checked against exact analytical Navier–Stokes solutions, classic wind-tunnel experiments, and internal orifice throttling benchmarks (measured on an RTX 4070 Ti SUPER via Vulkan):

- **Analytical Navier–Stokes (`< 0.05%` error):** 3D circular Poiseuille pipe (`0.045%` → `0.0056%` $L_2$ error, 2nd-order spatial convergence), plane Couette shear (`0.0037%`), and Taylor–Green vortex decay (`0.014%`).
- **3D Turbulent Wakes:** `Re = 3900` circular cylinder yields $C_d = 1.014$, Strouhal $St = 0.216$, and base suction $-C_{p,b} = 0.935$ (matching Parnaudeau et al. 2008).
- **Cambered Wings &amp; High-Lift:** 2:1 nested grids capture `NACA 2412` / `NACA 4412` cambered lift at `0°`, post-stall drop at high AoA, `Eppler E387` low-Re trends, and slotted-flap high-lift gain ($C_l = 2.05$).
- **Vehicle Aerodynamics (`MovingBelt`):** 3-level nested ERCOFTAC Ahmed body captures $C_d(25^\circ) = 0.282$ vs $C_d(35^\circ) = 0.278$, reproducing the critical slant drag transition.
- **Fan P–Q Physics &amp; GPU Speed:** Orifice-throttling a `4028` fan tracks its P–Q curve within `1.3%–1.8%`; single-GPU throughput scales up to `4,841–7,889 MLUPS/s` (`up to 736 GB/s`, `89%–109%` roofline) and `5,208 MLUPS/s` at **103.8M cells** (`768×384×352 F16`).

Full benchmark tables, CSV traces, and methodology live in [docs/VALIDATION.md](docs/VALIDATION.md) and [docs/PHYSICS_AUDIT.md](docs/PHYSICS_AUDIT.md).

<details>
<summary><strong>Under the Hood: Solver &amp; Engine Architecture</strong></summary>

- **`crates/aero-core` &amp; `shaders/`:** In-place AA-pattern `D3Q19` (`152 B/cell/step` F32, `76 B/cell/step` F16 split storage), Dynamic HRR-Cumulant collision + exact Guo forcing, TVD 2nd-order Quadratic Bouzidi curved walls, WALE + Exchange-Point Slip WMLES, conservative 2:1 `NestedGridSolver` with moving-ground continuity, Momentum Exchange Method (`MEM`), and ~50 P–Q fan presets (`fans.rs`).
- **`crates/aero-geo`:** Hardened `.stl` / `.obj` parsers, pure-Rust `.dxf` (R12–R2018) / `.svg` vector engine (`vector2d.rs`) with Eberly hole-bridging ear-clipping 3D extrusion, and parallel Flat Linear BVH SDF voxelization.
- **`crates/aero-render`:** Orbit/zoom/pan camera, $C_p$ surface shading with double-sided cutaway planes, X/Y/Z flow slices, 200k RK2 streamline ribbons, volumetric Q-criterion vortex raymarching, and headless PNG export.

</details>

---

## Roadmap (`1.x`)

Each `1.x` milestone delivers a major, self-contained engineering domain backed by automated `--validate` benchmarks:

| Milestone | Theme | Key Capabilities |
| :--- | :--- | :--- |
| **`v1.0.2`** | **Global UX** | Top-25 UI languages (with compact CJK/Vietnamese subset fonts), auto-locale detection, and expanded WebGPU/Vulkan diagnostics |
| **`v1.1`** | **Assemblies, Real Fluids &amp; Atmosphere (`0–1500 km`)** | Multi-body scenes + native `.3mf`, multi-fan $P\text{–}Q(\rho)$ scaling, isotropic/anisotropic porous media, `0–1500 km` atmosphere with Knudsen regime detection, water/coolants/gases, `Flux Plane` probes, and `.galecfd` project files |
| **`v1.2`** | **Thermodynamics (`-100..+1000 °C`), Gravity &amp; CHT** | `D3Q7` thermal convection with arbitrary 3D gravity vector $\vec{g}$ (including upward $+g_y$ and `0g`), temperature-dependent fluid properties, Low-Mach variable-density hot gas ducts, solid conjugate heat transfer (`CHT`), thermal contact resistance, and surface radiation ($\varepsilon\sigma T^4$) |
| **`v1.3`** | **R&amp;D Analytics &amp; Design Studio** | ASME V&amp;V plotting suite ($C_p$, $C_f$, $y^+$, $h$, $Nu$, $u^+(y^+)$, FFT/Strouhal, Richardson **GCI** error bands), ParaView VTK + publication SVG/PDF/LaTeX reports, A/B Design Diff, warm-start Polar/Sweep engine, 6-DoF per part, and native `.step`/`.iges` |
| **`v1.4`** | **Multiphase Droplets, Wing Icing &amp; Anti-Icing** | GPU Lagrangian/Eulerian droplet &amp; dust tracking, droplet collection efficiency $\beta(s)$, Messinger glaze/rime icing with runback film, 3D ice-accretion geometry, and electro-thermal / bleed-air anti-icing power design |
| **`v1.5`** | **Rotors, Turbomachinery &amp; Moving Bodies** | Propeller/ducted-fan Actuator Disk (`BEMT`) &amp; Actuator Line, rotating wheels (`Moving Belt`), `MRF` &amp; GPU `Sliding Mesh` for real 3D fan/impeller/pump blades, and dynamic moving solids |
| **`v1.6`** | **Subsonic Compressibility (`Ma ≤ 0.65`), Acoustics &amp; Space (`70–1500 km`)** | Hybrid compressible HRR-CLBM up to `Ma = 0.65` (strictly shock-free subsonic) for high-speed UAVs &amp; hot engine ducts, $\gamma\text{–}Re_\theta$ laminar transition, FW-H aeroacoustics (`dB(A)` + beamforming), and seamless `70–1500 km` rarefied flight (Maxwell Slip + GPU `DSMC` + BVH `FMF` orbital drag &amp; heating) |
| **`v1.7`** | **Supercomputing GPU Engine, 6-DoF, 1-Way FSI &amp; Urban/HVAC** | Sparse `8³` brick LBM (`2–4×` less VRAM), dynamic flow-tracking AMR, Multi-GPU (Vulkan), `1-Way FSI` load export (`CalculiX`/FreeCAD FEM/VTK), coupled `6-DoF` free-flight rigid bodies, and `ABL` urban wind / `PMV-PPD` HVAC |
| **`v1.8`** | **Multi-Language SDKs, Shape Auto-Optimization &amp; Master Polish** | **Rust**, **Python** (`NumPy`/`PyTorch`/`Optuna`), **C/C++ ABI** (opening **MATLAB**, **C#/.NET**, **Julia**, **Fortran**), **JS/TS WebGPU** &amp; JSON-RPC SDKs; `FFD/CST + NSGA-II` shape optimization; `POD/DMD` &amp; ML surrogates; built-in STL repair/baffles, surface LIC, director camera, and 50+ validation suite |

---

<h2 id="support-galecfd">Support GaleCFD</h2>

GaleCFD is 100% free and open source (`MIT OR Apache-2.0`) — **no paywalls, no exclusive builds, and no donor perks**. If the project saves you time or filament and you would like to say thanks, voluntary support helps fund continued development:

- **[Boosty](https://boosty.to/galecfd)** — one-time tips &amp; voluntary monthly thank-you tiers
- **[Lava.top](https://app.lava.top/galecfd)** — international Visa / Mastercard, Apple Pay, PayPal &amp; RU cards

---

## Contributing &amp; License

Dual-licensed under **MIT** ([LICENSE-MIT](LICENSE-MIT)) or **Apache-2.0** ([LICENSE-APACHE](LICENSE-APACHE)), at your option. Contributions, bug reports, CAD bridge improvements, and new validation benchmarks are always welcome — see [CONTRIBUTING.md](CONTRIBUTING.md).
