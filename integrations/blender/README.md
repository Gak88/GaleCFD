# GaleCFD Blender Extension (Blender 4.0+ / 4.2+ Extensions)

Export selected Blender meshes (with Modifiers evaluated) directly to GaleCFD for GPU Lattice Boltzmann simulation from the **3D Viewport Sidebar (`N` → GaleCFD)**.

## Installation and Usage

1. **Install the Extension:** Zip `integrations/blender/` (containing `blender_manifest.toml` and `__init__.py`) and install it via **Edit → Preferences → Extensions → Install from Disk...** (or legacy **Add-ons → Install...**), then enable **GaleCFD Virtual Wind Tunnel**.
2. **Ensure `galecfd` is reachable:** Put `galecfd` on your system `PATH` or set the binary path in the extension's **Preferences** panel.
3. **Run CFD:** Select one or more objects, press **`N` → GaleCFD**, choose **External Wind Tunnel** or **Internal Cooling Fan**, and click **Simulate Live in GaleCFD** or **Bake Telemetry & Cp (Headless)** (results appear right in the sidebar and Image Editor).
