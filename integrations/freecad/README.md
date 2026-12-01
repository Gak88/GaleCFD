# GaleCFD FreeCAD Integration

Export any FreeCAD Part, Body, or Mesh selection directly to GaleCFD for GPU Lattice Boltzmann simulation.

## Installation and Usage

1. **Install as Workbench OR Macro:**
   - **Workbench (recommended):** Copy or symlink `integrations/freecad/` into your FreeCAD `Mod/GaleCFD/` folder (`~/.local/share/FreeCAD/Mod/GaleCFD/` on Linux, `%APPDATA%\FreeCAD\Mod\GaleCFD\` on Windows, `~/Library/Application Support/FreeCAD/Mod/GaleCFD/` on macOS).
   - **Quick Macro:** Copy `GaleCFD.FCMacro` and `galecfd_freecad.py` into FreeCAD's Macro directory and run `GaleCFD.FCMacro` from **Macro → Macros...**.
2. **Select Geometry:** Select one or more solid parts, PartDesign Bodies, or meshes in FreeCAD.
3. **Simulate:** Open the **GaleCFD** workbench (or run `GaleCFD.FCMacro`), pick **External Tunnel** or **Internal / Fan** (e.g., `5015` blower, `8038` server fan), tune deflection/grid, and click **Launch Live in GaleCFD** or **Run Headless (CSV + PNG)**.
