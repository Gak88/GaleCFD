# Contributing to GaleCFD

Thank you for helping improve **GaleCFD**!

## Development Prerequisites

- **Rust toolchain:** stable `rustc` + `cargo` with `rustfmt` and `clippy`
- **GPU runtime:** Vulkan (Linux/Windows), Metal (macOS), or DirectX 12 (Windows)
- **Linux desktop build packages (Debian/Ubuntu):** `libxkbcommon-dev`, `libwayland-dev`, `libgtk-3-dev` (for native file dialogs)
- **WebGPU browser target (optional):** `rustup target add wasm32-unknown-unknown` and `cargo install trunk`

## Before Opening a Pull Request

All pull requests must pass formatting, strict Clippy lints, CPU unit tests, and (when a GPU is available) the scientific validation suite:

```bash
cargo fmt --all --check
cargo clippy --workspace --all-targets -- -D warnings
cargo clippy --target wasm32-unknown-unknown -p aero-app -- -D warnings
cargo test -p aero-geo -p aero-core --release
cargo test --workspace --release
```

When modifying CFD kernels (`shaders/lbm_d3q19*.wgsl`, `shaders/boundary*.wgsl`, `shaders/grid_couple*.wgsl`), fan P–Q logic (`crates/aero-core/src/fans.rs`), or geometry/vector importers (`crates/aero-geo`), verify the automated physics benchmarks pass honestly without loosening tolerances:

```bash
cargo run --release --bin galecfd -- --validate
cargo run --release --bin galecfd -- --physics-audit
cargo run --release --bin galecfd -- --bench
```

## Architecture Overview

- `crates/aero-core` — Lattice constants, `D2Q9` and `D3Q19` in-place AA-pattern GPU solvers (`F32` / `F16` split storage, Dynamic HRR-Cumulant + exact Guo forcing, Quadratic Bouzidi walls, WALE + Exchange-Point Slip WMLES), 2:1 multi-level nested refinement (`NestedGridSolver`), internal fan P–Q solver & preset library (`fans.rs`), and MEM force reduction
- `crates/aero-geo` — Hardened STL/OBJ parsers, pure-Rust WASM-safe DXF (R12–R2018) & SVG 2D/3D-extrusion importer (`vector2d.rs`), procedural aerodynamic & internal duct/chassis geometries, parallel Flat Linear BVH SDF voxelizer
- `crates/aero-render` — 3D orbit camera, surface $C_p$ mesh pipeline with double-sided cutaway clipping, X/Y/Z slices, 200k RK2 streamline ribbons, Q-criterion volumetric vortex raymarcher, offscreen PNG target
- `crates/aero-app` — Desktop GUI (`egui` + `egui-wgpu`), headless CLI (`--validate`, `--physics-audit`, `--bench`, `--mode internal`, `--dxf`/`--svg`, `--screenshot`, `--csv`), and WebGPU WASM entrypoint
- `shaders/` — Pure WGSL compute and render shaders shared across Vulkan, Metal, DX12, and browser WebGPU
- `integrations/` — One-click CAD bridges for FreeCAD, Blender 4.2+, and CADCraft (`--mcp-stdio`)

## Licensing

By contributing to GaleCFD, you agree that your contributions are dual-licensed under **MIT OR Apache-2.0** (`LICENSE-MIT` and `LICENSE-APACHE`).
