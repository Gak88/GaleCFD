# Changelog

All notable changes to **GaleCFD** are documented in this file.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [1.1.0-beta.2] - 2026-12-05

### Added
- **GUI, CLI & `.galecfd` scale/fan parity (`cli.rs`, `ui.rs`, `lbm3d.rs`, `nested.rs`):** Added `--l-phys` and `--fan-diameter-mm` flags, live non-destructive `set_l_phys` / `set_fluid` synchronization across single-grid and `NestedGridSolver` levels, GUI reference-length control (`Ref Length L [m]`), and an automatic >20% imported-mesh X-extent scale warning with one-click `Use Mesh X` matching.
- **Physics & numerical validity diagnostics:** Added CLI/GUI runtime checks for `Ma > 0.30` incompressible LBM limit, rarefied `Kn` / relaxation-limit (`tau_0 >= 4.99`) warnings, liquid compressibility density excursion (`> 5%` field/mass drift), and `F16` low-drag (`|Cd| < 0.05`) quantization risk.
- **Custom fluid & fan curve ergonomics:** Added incompressible-liquid selection for custom working fluids, scientific density formatting (`FluidSpec::format_density_kg_m3`) for high-altitude simulations, per-point removal (`×`) in the P–Q curve editor, passive-scalar nested-grid guard, and extended CAD plugin support (`--l-phys`, `--fluid`, `--altitude-km`) across FreeCAD, Blender, and CADCraft.
- **25-locale UI updates:** Added localized strings for all new controls and warnings across all 25 supported languages and rebuilt the compact OFL fallback font subset (`1,077` glyphs, `181.3 KiB`).

### Changed
- **Physical WMLES & thermophysics (`physics_audit.md`, `fluid.rs`, `atmosphere.rs`):** Added physical Exchange-Point wall-shear stress force contribution, aligned `Auto` WMLES activation thresholds, smoothed upper-atmosphere `He`/`H` log-spline tables (`86–1500 km`), harmonized `MarsCo2` and liquid thermophysical properties, and refreshed reference benchmark results in `docs/PHYSICS_AUDIT.md` (Slotted Flap `Cl = 2.04`, ERCOFTAC Ahmed `Cd(25°) = 0.324` vs `Cd(35°) = 0.312`).

### Fixed
- **Full `.galecfd` internal project & CLI startup sync:** Preserved `l_phys`, `u_lb`, `re_override`, `altitude_km`, `solar_activity`, and empty `ports: []` (fanless duct) configurations on project reload and CLI `--gui` startup without injecting phantom default fans or clobbering project fields.
- **Point Probe mixed RH% argument order:** Corrected `FluidSpec::mixed_rh_pct(scalar_c, ambient_rh_pct, source_rh_pct)` parameter ordering in the GUI probe readout and removed the non-functional temperature slider for canonical `MarsCo2`.

## [1.1.0-beta.1] - 2026-12-02

### Added
- **Atmospheric profile (`0–1500 km`) and Knudsen regime detection (`crates/aero-core/src/atmosphere.rs`):** 7-layer ISA / GOST 4401-81 geopotential model (`0–86 km`) paired with log-spline US76/NRLMSISE-00-class upper-atmosphere tables (`86–1500 km`) for `Low`, `Nominal`, and `High` solar activity (`F10.7`), automatically evaluating mean free path and continuum/slip/transition/free-molecular `Kn` warnings.
- **Library of real working fluids (`crates/aero-core/src/fluid.rs`):** Air/ISA atmosphere (`0–1500 km`), dry gases (`Helium`, `Argon`, `MarsCo2`, `Methane`), liquid coolants (`Water`, `WaterGlycol50`), dielectric immersion oil (`DielectricOil`), custom gas/liquid mixtures, moist-air humidity adjustment, and $P\text{–}Q(\rho)$ fan density scaling across `Intake` and `Exhaust` ports (`MAX_FAN_PORTS = 8`).
- **Multi-body assemblies and `.3mf` / `.galecfd` support (`crates/aero-geo/src/threemf.rs`, `scene_tree.rs`, `project.rs`):** Pure-Rust `.3mf` archive loader with recursive `<components>`, affine transforms, negative-determinant winding correction, and 3MF Production Extension external `.model` references (`p:path`), paired with per-object transforms, `BodyRole` assignments (`Solid`, `FanZone`, `PorousZone`, `InletPatch`, `OutletPatch`), and `.galecfd` JSON serialization.
- **Isotropic and anisotropic Darcy–Forchheimer porous zones & duct BCs (`crates/aero-core/src/porous.rs`, `shaders/lbm_d3q19_aa*.wgsl`):** Up to 8 oriented box/cylinder zones with built-in presets (`DustFilter`, `PerforatedPanel`, `Radiator240`, `Radiator360`, `Honeycomb`, `Custom`), duct `MassFlow` and `Pressure` boundary conditions, F16 storage parity, and exact 2:1 `NestedGridSolver` coordinate projection.
- **Passive scalar transport, GPU probes, and 3D ClipBox (`crates/aero-core/src/scalar.rs`, `probes.rs`, `crates/aero-render`):** Van Leer TVD scalar advection-diffusion with per-`Intake` fan injection boxes and RH% / dew-point visualization, GPU-side `PointProbe`, `LineRake`, and `FluxPlane` mass/volume-flow integrators, interactive 3D wireframe `ClipBox`, and a 9-benchmark `galecfd --validate` suite.

### Fixed
- Kept outlet and far-field sponge layers active when porous zones are present without explicit duct boundary conditions (`skip_sponges` in `lbm_d3q19_aa*.wgsl`).
- Replaced merged bounding boxes with per-port `Intake`-only injection AABBs in `passive_scalar.wgsl` (`num_fan_boxes`), excluding `Exhaust` ports from artificial scalar injection.
- Propagated `FanZone(idx)` aperture bounds and `PorousZone(idx)` bounds consistently across UI and CLI builds while clearing stale overrides whenever zone objects are hidden or removed, and synced `SceneTree::next_id` after `.galecfd` project loads.
- Fixed `ProbeEvaluator::ensure_capacity` staging state reset on dynamic resize, upgraded `PackedF16` solvers onto the AA backend when porous zones or duct BCs are enabled dynamically, and added `-` → `~` Debian version mapping (`DEB_VERSION`) plus pre-release flags in `release.yml`.

## [1.0.2] - 2026-12-02

### Added
- **25-language localization** across the Desktop GUI, WebGPU browser interface, `index.html`, and `--lang <code>` CLI flag (`en`, `zh-CN`, `zh-TW`, `es`, `ru`, `fr`, `de`, `pt`, `ja`, `ko`, `it`, `tr`, `pl`, `nl`, `id`, `vi`, `uk`, `cs`, `sv`, `ro`, `el`, `hu`, `fi`, `nb`, `da`) with autonym selector (`🌐`).
- **Compact OFL CJK fallback font subset** (`assets/fonts/galecfd_i18n_fallback.ttf`, `134.3 KiB`, 819 glyphs) plus unit tests verifying 100% glyph coverage and placeholder parity across all 25 locales.
- **Russian README** (`README.ru.md`) with language switcher and automated `CHANGELOG.md`-driven GitHub Release notes (`scripts/extract_release_notes.py`).

### Changed
- Improved WebGPU side-panel readability with wider default panel layout (`340 px`) and ellipsis-truncated combo boxes.
- Added voluntary project support links in documentation.

## [1.0.1] - 2026-12-01

### Added
- **Built-in streaming GIF export** in the GUI and headless CLI recording (`--record-gif`, `--record-dir`) for live simulation captures.
- **Automatic diagnostic logging** (`Save Log`, `galecfd.log`, and `crash-*.log`) with panic hooks for faster issue reporting.
- **Mouse-wheel and trackpad pinch zoom** for 3D camera navigation.

### Fixed
- **WebGPU browser initialization** reliability, HiDPI canvas sizing, and clear unsupported-browser error UI.
- **Wayland clean shutdown** handling on Linux desktops.

## [1.0.0] - 2026-12-01

### Added
- **Real-time 3D GPU LBM CFD engine** (`wgpu` + WGSL) with BVH triangle-mesh voxelizer, in-place AA streaming HRR-Cumulant collision, and Quadratic Bouzidi curved wall boundaries.
- **Exchange-Point Slip WMLES** and **2:1 nested grid refinement** (`NestedGridSolver`) up to `Ultra+` (`103.8M` cells in `F16` storage).
- **Internal cooling-fan P-Q curve solver** with swept volume flows, pressure monitors, and acoustic probe spectrum export.
- **CAD & 2D geometry importers** (binary/ASCII STL, OBJ, pure-Rust DXF/SVG 2D & 3D extrusion) plus **FreeCAD**, **Blender**, and **CADCraft** plugins.
- **Cross-platform installers & WebGPU GitHub Pages demo** (Linux `.deb`/`.rpm`/AppImage/Flatpak/AUR, macOS `.dmg`/Homebrew, Windows `.msi`/WinGet, and `wasm32` WebGPU).

[1.1.0-beta.2]: https://github.com/Gak88/GaleCFD/compare/v1.1.0-beta.1...v1.1.0-beta.2
[1.1.0-beta.1]: https://github.com/Gak88/GaleCFD/compare/v1.0.2...v1.1.0-beta.1
[1.0.2]: https://github.com/Gak88/GaleCFD/compare/v1.0.1...v1.0.2
[1.0.1]: https://github.com/Gak88/GaleCFD/compare/v1.0.0...v1.0.1
[1.0.0]: https://github.com/Gak88/GaleCFD/commits/v1.0.0
