# `galecfd-project`

Pure-CPU scene assembly (`SceneTree`), solver/module specifications (`spec`), and `.galecfd` JSON project format (`ProjectFile`) with zero GPU or GUI dependencies:

- Multi-body `SceneTree` with `BodyRole` (`Solid`, `FanZone`, `PorousZone`, `InletPatch`, `OutletPatch`) and 3D transforms.
- `.galecfd` JSON round-trip with `"modules": { ... }` namespace, verbatim preservation of unknown module blocks when opened/re-saved in `Lite` builds, transparent upgrade of legacy v1.x `"f16"` / `"ultra_plus"` project files to pure FP32 (`Ultra`), and `check_strict_modules()` for `--strict-modules`.
