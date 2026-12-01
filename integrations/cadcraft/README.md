# GaleCFD CADCraft Integration

Export 2D CADCraft sketches (`.dxf` / `.svg` / JSON entities) directly to GaleCFD's **2D D2Q9 Solver** (`--2d`) or **3D Extruded Domain** (`--extrude`), via GUI/CLI or MCP stdio.

## Installation and Usage

1. **Install Add-on:** Copy `integrations/cadcraft/` (`manifest.json` + `galecfd_cadcraft.py`) into your CADCraft plugins folder (or register `python3 integrations/cadcraft/galecfd_cadcraft.py --mcp-stdio` as an MCP tool).
2. **Export / Select Sketch:** Save or export your 2D profile as `.dxf` or `.svg` (or CADCraft JSON entity export).
3. **Choose Workflow:**
   - **2D Real-Time Wind Tunnel:** `python3 galecfd_cadcraft.py --input drawing.dxf --workflow 2d --aoa 8 --live`
   - **3D Extruded Tunnel (External / Internal Fan):** `python3 galecfd_cadcraft.py --input drawing.svg --workflow 3d --extrude 0.08 --mode internal --fan 5015 --live`
