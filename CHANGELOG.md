# Changelog

All notable changes to **GaleCFD** are documented in this file.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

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

[1.0.2]: https://github.com/Gak88/GaleCFD/compare/v1.0.1...v1.0.2
[1.0.1]: https://github.com/Gak88/GaleCFD/compare/v1.0.0...v1.0.1
[1.0.0]: https://github.com/Gak88/GaleCFD/commits/v1.0.0
