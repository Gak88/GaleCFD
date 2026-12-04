"""CADCraft add-on & CLI/MCP stdio bridge for GaleCFD 2D DXF/SVG & 3D extruded CFD."""

from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any


def find_galecfd_binary() -> str | None:
    """Locate galecfd binary via GALECFD_BIN, PATH, or standard install paths."""
    env_bin = os.environ.get("GALECFD_BIN", "").strip()
    if env_bin and Path(env_bin).is_file():
        return env_bin
    for exe in ("galecfd", "galecfd.exe"):
        found = shutil.which(exe)
        if found:
            return found
    for cand in (
        Path("/usr/local/bin/galecfd"),
        Path("/usr/bin/galecfd"),
        Path.home() / ".local" / "bin" / "galecfd",
        Path("/Applications/GaleCFD.app/Contents/MacOS/galecfd"),
        Path("C:/Program Files/GaleCFD/galecfd.exe"),
    ):
        if cand.is_file():
            return str(cand)
    return None


def export_entities_to_dxf(
    entities: list[dict[str, Any]],
    out_dxf: Path,
    units: str = "mm",
) -> Path:
    """Serialize CADCraft 2D vector entities (line/polyline/circle/arc) to ASCII DXF."""
    insunits = {"in": 1, "ft": 2, "mm": 4, "cm": 5, "m": 6}.get(units.lower(), 4)
    lines = [
        "0", "SECTION", "2", "HEADER",
        "9", "$INSUNITS", "70", str(insunits),
        "0", "ENDSEC",
        "0", "SECTION", "2", "ENTITIES",
    ]
    for ent in entities:
        kind = str(ent.get("type", "")).lower()
        if kind == "line":
            x0, y0 = ent["start"]
            x1, y1 = ent["end"]
            lines.extend(["0", "LINE", "10", f"{x0:.6f}", "20", f"{y0:.6f}", "11", f"{x1:.6f}", "21", f"{y1:.6f}"])
        elif kind in {"polyline", "lwpolyline", "polygon"}:
            pts = ent["points"]
            closed = 1 if (ent.get("closed") or kind == "polygon") else 0
            lines.extend(["0", "LWPOLYLINE", "70", str(closed), "90", str(len(pts))])
            for p in pts:
                lines.extend(["10", f"{p[0]:.6f}", "20", f"{p[1]:.6f}"])
        elif kind == "circle":
            cx, cy = ent["center"]
            r = ent["radius"]
            lines.extend(["0", "CIRCLE", "10", f"{cx:.6f}", "20", f"{cy:.6f}", "40", f"{r:.6f}"])
        elif kind == "arc":
            cx, cy = ent["center"]
            r = ent["radius"]
            a0 = ent["start_deg"]
            a1 = ent["end_deg"]
            lines.extend(["0", "ARC", "10", f"{cx:.6f}", "20", f"{cy:.6f}", "40", f"{r:.6f}", "50", f"{a0:.6f}", "51", f"{a1:.6f}"])
    lines.extend(["0", "ENDSEC", "0", "EOF", ""])
    out_dxf.parent.mkdir(parents=True, exist_ok=True)
    out_dxf.write_text("\n".join(lines), encoding="utf-8")
    return out_dxf


def build_cadcraft_command(
    bin_path: str,
    drawing_path: Path,
    *,
    workflow: str = "2d",
    live_gui: bool = True,
    extrude_m: float = 0.08,
    mode: str = "external",
    fan: str = "5015",
    fan_pwm: float = 100.0,
    aoa_deg: float = 0.0,
    speed_ms: float = 15.0,
    reynolds: float | None = None,
    l_phys: float | None = None,
    fluid: str | None = None,
    altitude_km: float | None = None,
    grid: str = "default",
    steps: int = 1200,
    csv_path: Path | None = None,
    screenshot_path: Path | None = None,
) -> list[str]:
    """Build explicit galecfd CLI invocation for 2D Real-Time Tunnel or 3D Extruded Tunnel."""
    ext = drawing_path.suffix.lower()
    src_flag = "--svg" if ext in {".svg", ".svgz"} else "--dxf"
    cmd = [bin_path, "--gui" if live_gui else "--headless", src_flag, str(drawing_path)]

    if workflow == "2d":
        cmd.extend(["--2d", "--aoa", f"{aoa_deg:.2f}"])
        if reynolds is not None:
            cmd.extend(["--re", f"{reynolds:.1f}"])
    else:
        cmd.extend(["--extrude", f"{extrude_m:.4f}", "--grid", grid, "--mode", mode])
        if l_phys is not None and 1.0e-4 < float(l_phys) <= 500.0:
            cmd.extend(["--l-phys", f"{float(l_phys):.4f}"])
        if fluid and fluid != "air":
            cmd.extend(["--fluid", fluid])
        if (fluid is None or fluid == "air") and altitude_km is not None and float(altitude_km) > 0.0:
            cmd.extend(["--altitude-km", f"{float(altitude_km):.2f}"])
        if mode == "internal":
            cmd.extend(["--fan", fan, "--fan-pwm", f"{fan_pwm:.1f}"])
        else:
            cmd.extend(["--aoa", f"{aoa_deg:.2f}", "--speed", f"{speed_ms:.2f}"])

    if not live_gui:
        cmd.extend(["--steps", str(max(1, int(steps)))])
        if csv_path is not None and workflow != "2d":
            cmd.extend(["--csv", str(csv_path)])
        if screenshot_path is not None:
            cmd.extend(["--screenshot", str(screenshot_path)])
    return cmd


def run_galecfd(
    drawing_path: Path,
    *,
    workflow: str = "2d",
    live_gui: bool = False,
    **kwargs: Any,
) -> dict[str, Any]:
    """Execute GaleCFD in live GUI or headless mode and return structured status/telemetry."""
    bin_path = find_galecfd_binary()
    if not bin_path:
        raise FileNotFoundError("galecfd executable not found on PATH or GALECFD_BIN")
    cmd = build_cadcraft_command(bin_path, drawing_path, workflow=workflow, live_gui=live_gui, **kwargs)
    if live_gui:
        proc = subprocess.Popen(cmd)  # noqa: S603
        return {"status": "launched", "pid": proc.pid, "command": cmd}

    res = subprocess.run(cmd, check=True, capture_output=True, text=True)  # noqa: S603
    out: dict[str, Any] = {"status": "ok", "stdout": res.stdout.strip(), "command": cmd}
    csv_path = kwargs.get("csv_path")
    if isinstance(csv_path, Path) and csv_path.is_file():
        with csv_path.open("r", encoding="utf-8", newline="") as fh:
            rows = list(csv.DictReader(fh))
        if rows:
            out["telemetry"] = rows[-1]
    return out


def serve_mcp_stdio() -> None:
    """Minimal JSON-RPC 2.0 MCP stdio bridge exposing 2D and 3D CADCraft CFD tools."""
    manifest = json.loads((Path(__file__).resolve().parent / "manifest.json").read_text(encoding="utf-8"))
    for raw in sys.stdin:
        raw = raw.strip()
        if not raw:
            continue
        req = json.loads(raw)
        req_id = req.get("id")
        method = req.get("method", "")
        params = req.get("params") or {}
        if method == "initialize":
            result: Any = {"serverInfo": {"name": manifest["id"], "version": manifest["version"]}, "capabilities": {"tools": {}}}
        elif method == "tools/list":
            result = {"tools": manifest["mcp_tools"]}
        elif method == "tools/call":
            tool_name = params.get("name", "")
            args = params.get("arguments") or {}
            path = Path(args["input_path"])
            if tool_name == "simulate_2d_wind_tunnel":
                res = run_galecfd(
                    path,
                    workflow="2d",
                    live_gui=bool(args.get("live_gui", False)),
                    aoa_deg=float(args.get("aoa_deg", 0.0)),
                    reynolds=float(args["reynolds"]) if "reynolds" in args else None,
                    steps=int(args.get("steps", 1200)),
                    screenshot_path=Path(args["screenshot_path"]) if "screenshot_path" in args else None,
                )
            else:
                res = run_galecfd(
                    path,
                    workflow="3d",
                    live_gui=bool(args.get("live_gui", False)),
                    extrude_m=float(args.get("extrude_m", 0.08)),
                    mode=str(args.get("mode", "external")),
                    fan=str(args.get("fan", "5015")),
                    fan_pwm=float(args.get("fan_pwm", 100.0)),
                    aoa_deg=float(args.get("aoa_deg", 0.0)),
                    speed_ms=float(args.get("speed_ms", 15.0)),
                    l_phys=float(args["l_phys"]) if "l_phys" in args else None,
                    fluid=str(args["fluid"]) if "fluid" in args else None,
                    altitude_km=float(args["altitude_km"]) if "altitude_km" in args else None,
                    grid=str(args.get("grid", "default")),
                    steps=int(args.get("steps", 1200)),
                    csv_path=Path(args["csv_path"]) if "csv_path" in args else None,
                    screenshot_path=Path(args["screenshot_path"]) if "screenshot_path" in args else None,
                )
            result = {"content": [{"type": "text", "text": json.dumps(res)}]}
        else:
            result = {}
        sys.stdout.write(json.dumps({"jsonrpc": "2.0", "id": req_id, "result": result}) + "\n")
        sys.stdout.flush()


def main() -> None:
    parser = argparse.ArgumentParser(description="CADCraft <-> GaleCFD 2D/3D CFD bridge")
    parser.add_argument("--mcp-stdio", action="store_true", help="Serve JSON-RPC 2.0 MCP tools on stdin/stdout")
    parser.add_argument("--input", type=Path, help="Input .dxf or .svg file (or .json CADCraft entity dump)")
    parser.add_argument("--workflow", choices=["2d", "3d"], default="2d")
    parser.add_argument("--extrude", type=float, default=0.08)
    parser.add_argument("--mode", choices=["external", "internal"], default="external")
    parser.add_argument("--fan", default="5015")
    parser.add_argument("--fan-pwm", type=float, default=100.0)
    parser.add_argument("--aoa", type=float, default=0.0)
    parser.add_argument("--speed", type=float, default=15.0)
    parser.add_argument("--re", type=float, default=None)
    parser.add_argument("--l-phys", type=float, default=None)
    parser.add_argument("--fluid", default="air")
    parser.add_argument("--altitude-km", type=float, default=0.0)
    parser.add_argument("--grid", default="default")
    parser.add_argument("--steps", type=int, default=1200)
    parser.add_argument("--live", action="store_true")
    parser.add_argument("--csv", type=Path, default=None)
    parser.add_argument("--screenshot", type=Path, default=None)
    ns = parser.parse_args()

    if ns.mcp_stdio:
        serve_mcp_stdio()
        return
    if ns.input is None:
        parser.error("--input is required unless --mcp-stdio is specified")

    drawing = ns.input
    if drawing.suffix.lower() == ".json":
        payload = json.loads(drawing.read_text(encoding="utf-8"))
        dxf_out = drawing.with_suffix(".dxf")
        drawing = export_entities_to_dxf(payload.get("entities", []), dxf_out, payload.get("units", "mm"))

    res = run_galecfd(
        drawing,
        workflow=ns.workflow,
        live_gui=ns.live,
        extrude_m=ns.extrude,
        mode=ns.mode,
        fan=ns.fan,
        fan_pwm=ns.fan_pwm,
        aoa_deg=ns.aoa,
        speed_ms=ns.speed,
        reynolds=ns.re,
        l_phys=ns.l_phys,
        fluid=ns.fluid,
        altitude_km=ns.altitude_km,
        grid=ns.grid,
        steps=ns.steps,
        csv_path=ns.csv,
        screenshot_path=ns.screenshot,
    )
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
