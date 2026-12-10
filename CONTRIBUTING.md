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
cargo clippy -p galecfd-cli --no-default-features -- -D warnings
cargo clippy -p galecfd-gui --no-default-features -- -D warnings
cargo clippy --target wasm32-unknown-unknown -p galecfd-gui --lib -- -D warnings
cargo test -p galecfd-geo -p galecfd-project -p galecfd-lbm --release
cargo test --workspace --release
```

When modifying CFD kernels (`shaders/lbm_d3q19_aa.wgsl`, `shaders/boundary_aa.wgsl`, `shaders/grid_couple.wgsl`, `shaders/sparse_*.wgsl`), fan P–Q logic (`crates/galecfd-fans`), or geometry/vector importers (`crates/galecfd-geo`), verify that the automated physics benchmarks pass without loosening tolerances:

```bash
cargo run --release --bin galecfd -- --headless --validate
cargo run --release --bin galecfd -- --headless --physics-audit
cargo run --release --bin galecfd -- --headless --bench
```

## Architecture Overview

- **Layer 0 (pure CPU):** `galecfd-atmosphere` (`0–1500 km` ISA/GOST/US76/NRLMSISE-00 + Knudsen), `galecfd-fluids`, `galecfd-fans` (~50 P–Q models), `galecfd-geo` (STL/OBJ/3MF/STEP/IGES/DXF/SVG importers, parallel Flat Linear BVH SDF voxelizer with sub-cell exact normals and thin-baffle ray queries), and `galecfd-project` (`SceneTree` & `.galecfd` JSON serialization)
- **Layer 1 (GPU Core & Render):** `galecfd-gpu` (`SimulationWorld`, `PhysicsModule`, 6-phase scheduler, VRAM pre-flight), `galecfd-lbm` (pure FP32 `D2Q9` and `D3Q19` in-place AA HRR-Cumulant, exact Guo forcing, TVD Quadratic Bouzidi walls + thin baffles, WALE + Duprat 2011 non-equilibrium pressure-gradient WMLES, automatic 2–4 level `NestedGridSolver`, production `Sparse 8³ Brick` solver, surface-conforming 3D `2:1` `SparseOctreeSolver` + Dynamic Wake AMR, and MEM force reduction), and `galecfd-render` (3D orbit camera, surface $C_p$, slices, 200k streamlines, volumetric Q-criterion, PNG/GIF capture)
- **Layer 2 (Physics Modules & Apps):** `galecfd-internal`, `galecfd-transport`, `galecfd-thermal`, `galecfd-analytics`, `galecfd-multiphase`, `galecfd-rotors`, `galecfd-rarefied`, `galecfd-fsi`, `galecfd-opt`, plus `galecfd-ffi` / `galecfd-py` / `galecfd-wasm-sdk`, `galecfd-cli` (headless CLI + `--octree`, `--nested`, `--validate`, `--physics-audit`, `--bench`), and `galecfd-gui` (desktop `egui` + WebGPU WASM entrypoint)
- `shaders/` — Pure FP32 WGSL compute and render shaders shared across Vulkan, Metal, DX12, and browser WebGPU
- `integrations/` — CAD integration plugins for FreeCAD, Blender 4.2+, and CADCraft (`--mcp-stdio`)

## Licensing

By contributing to GaleCFD, you agree that your contributions are dual-licensed under **MIT OR Apache-2.0** (`LICENSE-MIT` and `LICENSE-APACHE`).
