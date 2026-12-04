"""Blender 4.2+ Extension (and legacy add-on) bridge for GaleCFD GPU LBM wind tunnel."""

from __future__ import annotations

import csv
import os
import shutil
import struct
import subprocess
import tempfile
from pathlib import Path

bl_info = {
    "name": "GaleCFD Virtual Wind Tunnel",
    "author": "GaleCFD Contributors",
    "version": (1, 0, 0),
    "blender": (4, 0, 0),
    "location": "View3D > Sidebar (N) > GaleCFD",
    "description": "Export selected meshes to GaleCFD for live GPU wind tunnel or headless telemetry baking",
    "category": "Physics",
}

try:
    import bpy  # type: ignore
    from bpy.props import (  # type: ignore
        BoolProperty,
        EnumProperty,
        FloatProperty,
        IntProperty,
        StringProperty,
    )
except ImportError:  # Allow syntax validation outside Blender
    bpy = None  # type: ignore


def find_galecfd_binary(context: object | None = None) -> str | None:
    """Resolve GaleCFD binary from add-on preferences, GALECFD_BIN, PATH, or OS defaults."""
    if bpy is not None and context is not None:
        prefs_wrap = bpy.context.preferences.addons.get(__package__ or __name__)
        if prefs_wrap is not None:
            custom = getattr(prefs_wrap.preferences, "executable_path", "").strip()
            if custom and Path(custom).is_file():
                return custom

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
        Path.home() / "Applications" / "GaleCFD.AppImage",
        Path("/Applications/GaleCFD.app/Contents/MacOS/galecfd"),
        Path("C:/Program Files/GaleCFD/galecfd.exe"),
    ):
        if cand.is_file():
            return str(cand)
    return None


def _blender_to_cfd_vec(v: tuple[float, float, float], convert_z_up: bool) -> tuple[float, float, float]:
    # Right-handed rotation (-90 deg around X): Blender (X right, Y depth, Z up) -> CFD (X flow, Y up, Z span)
    if convert_z_up:
        return (v[0], v[2], -v[1])
    return v


def export_selected_with_extent(
    context,
    out_stl: Path,
    convert_z_up: bool = True,
) -> tuple[int, float | None]:
    """Export evaluated selected Blender objects to binary STL and return `(tri_count, extent_x_m)`."""
    depsgraph = context.evaluated_depsgraph_get()
    selected = [obj for obj in context.selected_objects if obj.type in {"MESH", "CURVE", "SURFACE", "META"}]
    if not selected:
        raise ValueError("Select at least one Mesh/Curve/Surface object to export.")

    tris: list[tuple[tuple[float, float, float], tuple[float, float, float], tuple[float, float, float], tuple[float, float, float]]] = []
    min_x = float("inf")
    max_x = float("-inf")
    for obj in selected:
        eval_obj = obj.evaluated_get(depsgraph)
        mesh = eval_obj.to_mesh()
        if mesh is None:
            continue
        try:
            mesh.calc_loop_triangles()
            mw = obj.matrix_world
            verts = [
                _blender_to_cfd_vec(tuple(mw @ v.co), convert_z_up)
                for v in mesh.vertices
            ]
            for vx, _vy, _vz in verts:
                if vx < min_x:
                    min_x = vx
                if vx > max_x:
                    max_x = vx
            for lt in mesh.loop_triangles:
                v0 = verts[lt.vertices[0]]
                v1 = verts[lt.vertices[1]]
                v2 = verts[lt.vertices[2]]
                e1 = (v1[0] - v0[0], v1[1] - v0[1], v1[2] - v0[2])
                e2 = (v2[0] - v0[0], v2[1] - v0[1], v2[2] - v0[2])
                nx = e1[1] * e2[2] - e1[2] * e2[1]
                ny = e1[2] * e2[0] - e1[0] * e2[2]
                nz = e1[0] * e2[1] - e1[1] * e2[0]
                nlen = (nx * nx + ny * ny + nz * nz) ** 0.5
                if nlen > 1e-12:
                    n = (nx / nlen, ny / nlen, nz / nlen)
                else:
                    n = (0.0, 1.0, 0.0)
                tris.append((n, v0, v1, v2))
        finally:
            eval_obj.to_mesh_clear()

    if not tris:
        raise ValueError("Selected objects produced zero triangles after modifier evaluation.")

    out_stl.parent.mkdir(parents=True, exist_ok=True)
    header = b"GaleCFD Blender Bridge Binary STL".ljust(80, b"\x00")[:80]
    with out_stl.open("wb") as fh:
        fh.write(header)
        fh.write(struct.pack("<I", len(tris)))
        for n, v0, v1, v2 in tris:
            fh.write(struct.pack("<12fH", *n, *v0, *v1, *v2, 0))
    extent_x_m: float | None = None
    if max_x > min_x:
        extent_x_m = max(1.0e-4, min(500.0, max_x - min_x))
    return len(tris), extent_x_m


def export_selected_to_binary_stl(context, out_stl: Path, convert_z_up: bool = True) -> int:
    """Export evaluated selected Blender objects (with modifiers applied) to a binary STL file."""
    tri_cnt, _ = export_selected_with_extent(context, out_stl, convert_z_up)
    return tri_cnt


def build_blender_cli_args(
    bin_path: str,
    stl_path: Path,
    props,
    *,
    live_gui: bool,
    extent_x_m: float | None = None,
    csv_path: Path | None = None,
    png_path: Path | None = None,
) -> list[str]:
    """Assemble subprocess argv list cleanly without shell=True."""
    cmd = [
        bin_path,
        "--gui" if live_gui else "--headless",
        "--stl",
        str(stl_path),
        "--grid",
        props.grid_preset,
        "--mode",
        props.sim_mode,
    ]
    user_l_phys = float(getattr(props, "l_phys_m", 0.0))
    resolved_l_phys = user_l_phys if user_l_phys > 1.0e-4 else extent_x_m
    if resolved_l_phys is not None and 1.0e-4 < resolved_l_phys <= 500.0:
        cmd.extend(["--l-phys", f"{resolved_l_phys:.4f}"])
    fluid_code = str(getattr(props, "fluid_preset", "air"))
    if fluid_code != "air":
        cmd.extend(["--fluid", fluid_code])
    altitude_km = float(getattr(props, "altitude_km", 0.0))
    if fluid_code == "air" and altitude_km > 0.0:
        cmd.extend(["--altitude-km", f"{altitude_km:.2f}"])
    if props.sim_mode == "internal":
        cmd.extend([
            "--fan",
            props.fan_preset,
            "--fan-pwm",
            f"{props.fan_pwm:.1f}",
            "--fan-axis",
            props.fan_axis,
        ])
    else:
        cmd.extend([
            "--aoa",
            f"{props.aoa_deg:.2f}",
            "--speed",
            f"{props.speed_ms:.2f}",
            "--ground",
            "moving-belt" if props.moving_belt else "free-slip",
        ])
        if props.nested and props.grid_preset != "ultra-plus":
            cmd.append("--nested")

    if not live_gui:
        cmd.extend(["--steps", str(max(1, int(props.steps)))])
        if csv_path is not None:
            cmd.extend(["--csv", str(csv_path)])
        if png_path is not None:
            cmd.extend(["--screenshot", str(png_path)])
    return cmd


if bpy is not None:

    class GaleCFDPreferences(bpy.types.AddonPreferences):
        bl_idname = __package__ or __name__

        executable_path: StringProperty(  # type: ignore[valid-type]
            name="GaleCFD Executable",
            description="Path to galecfd binary (leave empty to auto-detect on PATH)",
            subtype="FILE_PATH",
            default="",
        )

        def draw(self, _context) -> None:
            layout = self.layout
            layout.prop(self, "executable_path")

    class GaleCFDSceneProps(bpy.types.PropertyGroup):
        sim_mode: EnumProperty(  # type: ignore[valid-type]
            name="Mode",
            items=[
                ("external", "External Wind Tunnel", "Aerodynamic forces (Cd, Cl, L/D)"),
                ("internal", "Internal Cooling Fan", "Fan P-Q curve & pressure drop"),
            ],
            default="external",
        )
        fan_preset: EnumProperty(  # type: ignore[valid-type]
            name="Fan Preset",
            items=[
                ("5015", "5015 Blower (5.8 CFM, 240 Pa)", ""),
                ("4020", "4020 Axial (7.7 CFM, 52 Pa)", ""),
                ("ws7040", "WS7040 CPAP (16.5 CFM, 6500 Pa)", ""),
                ("12025-sp", "120x25 SP (55 CFM, 31 Pa)", ""),
                ("12038", "120x38 Server (150 CFM, 195 Pa)", ""),
                ("8038", "80x38 2U Server (96 CFM, 260 Pa)", ""),
                ("4028", "40x28 1U High-SP (24 CFM, 380 Pa)", ""),
                ("custom", "Custom", ""),
            ],
            default="5015",
        )
        fan_pwm: FloatProperty(name="Fan PWM [%]", min=20.0, max=100.0, default=100.0)  # type: ignore[valid-type]
        fan_axis: EnumProperty(  # type: ignore[valid-type]
            name="Fan Axis",
            items=[
                ("pos-x", "+X", ""),
                ("neg-x", "-X", ""),
                ("pos-y", "+Y", ""),
                ("neg-y", "-Y", ""),
                ("pos-z", "+Z", ""),
                ("neg-z", "-Z", ""),
            ],
            default="pos-x",
        )
        aoa_deg: FloatProperty(name="AoA [deg]", min=-45.0, max=45.0, default=0.0)  # type: ignore[valid-type]
        speed_ms: FloatProperty(name="Speed [m/s]", min=0.5, max=150.0, default=15.0)  # type: ignore[valid-type]
        grid_preset: EnumProperty(  # type: ignore[valid-type]
            name="Grid",
            items=[
                ("fast", "Fast (128x64x64)", ""),
                ("default", "Default (256x128x128)", ""),
                ("high", "High (384x192x192)", ""),
                ("ultra", "Ultra (512x256x256)", ""),
                ("ultra-plus", "Ultra+ F16 (768x384x352)", ""),
            ],
            default="default",
        )
        nested: BoolProperty(name="2:1 Nested Refinement", default=False)  # type: ignore[valid-type]
        moving_belt: BoolProperty(name="Moving Belt Floor", default=False)  # type: ignore[valid-type]
        convert_z_up: BoolProperty(name="Convert Z-up -> CFD Y-up", default=True)  # type: ignore[valid-type]
        l_phys_m: FloatProperty(  # type: ignore[valid-type]
            name="Ref Length L [m] (0 = Auto)",
            description="Reference length L_phys in meters (0 uses exported X extent)",
            min=0.0,
            max=500.0,
            default=0.0,
            precision=4,
        )
        fluid_preset: EnumProperty(  # type: ignore[valid-type]
            name="Fluid",
            items=[
                ("air", "Air (ISA Atmosphere)", ""),
                ("water", "Water", ""),
                ("water-glycol", "Water-Glycol 50%", ""),
                ("dielectric-oil", "Dielectric Oil", ""),
                ("helium", "Helium", ""),
                ("argon", "Argon", ""),
                ("mars-co2", "Mars CO2", ""),
                ("methane", "Methane", ""),
            ],
            default="air",
        )
        altitude_km: FloatProperty(name="Altitude [km]", min=0.0, max=1500.0, default=0.0)  # type: ignore[valid-type]
        steps: IntProperty(name="Headless Steps", min=50, max=50000, default=1200)  # type: ignore[valid-type]
        render_png: BoolProperty(name="Render & Load PNG", default=True)  # type: ignore[valid-type]
        last_summary: StringProperty(name="Result", default="No run yet.")  # type: ignore[valid-type]
        last_csv_path: StringProperty(name="CSV Path", default="")  # type: ignore[valid-type]
        last_png_path: StringProperty(name="PNG Path", default="")  # type: ignore[valid-type]

    class GALECFD_OT_simulate_live(bpy.types.Operator):
        bl_idname = "galecfd.simulate_live"
        bl_label = "Simulate Live in GaleCFD"
        bl_description = "Export selected meshes with modifiers to STL and launch GaleCFD GUI"

        def execute(self, context):
            props = context.scene.galecfd
            bin_path = find_galecfd_binary(context)
            if not bin_path:
                self.report({"ERROR"}, "galecfd binary not found; configure in Add-on Preferences or PATH")
                return {"CANCELLED"}
            work_dir = Path(tempfile.gettempdir()) / "galecfd_blender"
            stl_path = work_dir / "blender_selection.stl"
            try:
                tri_cnt, extent_x_m = export_selected_with_extent(context, stl_path, props.convert_z_up)
            except Exception as exc:  # noqa: BLE001
                self.report({"ERROR"}, str(exc))
                return {"CANCELLED"}
            cmd = build_blender_cli_args(
                bin_path,
                stl_path,
                props,
                live_gui=True,
                extent_x_m=extent_x_m,
            )
            try:
                subprocess.Popen(cmd)  # noqa: S603
            except OSError as exc:
                self.report({"ERROR"}, f"Failed to launch GaleCFD: {exc}")
                return {"CANCELLED"}
            props.last_summary = f"Launched live ({tri_cnt} tris)."
            self.report({"INFO"}, f"Launched GaleCFD with {tri_cnt} triangles")
            return {"FINISHED"}

    class GALECFD_OT_bake_headless(bpy.types.Operator):
        bl_idname = "galecfd.bake_headless"
        bl_label = "Bake Telemetry & Cp (Headless)"
        bl_description = "Run headless GPU LBM simulation, read CSV telemetry, and optionally load render PNG"

        def execute(self, context):
            props = context.scene.galecfd
            bin_path = find_galecfd_binary(context)
            if not bin_path:
                self.report({"ERROR"}, "galecfd binary not found; configure in Add-on Preferences or PATH")
                return {"CANCELLED"}
            work_dir = Path(tempfile.gettempdir()) / "galecfd_blender"
            stl_path = work_dir / "blender_selection.stl"
            csv_path = work_dir / "blender_telemetry.csv"
            png_path = (work_dir / "blender_render.png") if props.render_png else None
            try:
                tri_cnt, extent_x_m = export_selected_with_extent(context, stl_path, props.convert_z_up)
            except Exception as exc:  # noqa: BLE001
                self.report({"ERROR"}, str(exc))
                return {"CANCELLED"}
            cmd = build_blender_cli_args(
                bin_path,
                stl_path,
                props,
                live_gui=False,
                extent_x_m=extent_x_m,
                csv_path=csv_path,
                png_path=png_path,
            )
            try:
                subprocess.run(cmd, check=True, capture_output=True, text=True)  # noqa: S603
            except subprocess.CalledProcessError as exc:
                self.report({"ERROR"}, f"GaleCFD exited {exc.returncode}: {exc.stderr or exc.stdout}")
                return {"CANCELLED"}
            except OSError as exc:
                self.report({"ERROR"}, f"Failed to invoke GaleCFD: {exc}")
                return {"CANCELLED"}

            summary = f"Done ({tri_cnt} tris)"
            if csv_path.is_file():
                with csv_path.open("r", encoding="utf-8", newline="") as fh:
                    rows = list(csv.DictReader(fh))
                if rows:
                    last = rows[-1]
                    if "flow_cfm" in last:
                        summary = (
                            f"Q={float(last.get('flow_cfm', 0)):.2f} CFM | "
                            f"dP={float(last.get('delta_p_pa', 0)):.1f} Pa | "
                            f"v={float(last.get('mean_exit_vel_ms', 0)):.2f} m/s"
                        )
                    else:
                        summary = (
                            f"Cd={float(last.get('cd', 0)):.4f} | "
                            f"Cl={float(last.get('cl', 0)):.4f} | "
                            f"L/D={float(last.get('l_over_d', 0)):.2f}"
                        )
            props.last_summary = summary
            props.last_csv_path = str(csv_path)
            if png_path is not None and png_path.is_file():
                props.last_png_path = str(png_path)
                img = bpy.data.images.load(str(png_path), check_existing=True)
                img.reload()
            self.report({"INFO"}, summary)
            return {"FINISHED"}

    class GALECFD_PT_sidebar(bpy.types.Panel):
        bl_label = "GaleCFD Virtual Wind Tunnel"
        bl_idname = "GALECFD_PT_sidebar"
        bl_space_type = "VIEW_3D"
        bl_region_type = "UI"
        bl_category = "GaleCFD"

        def draw(self, context) -> None:
            layout = self.layout
            props = context.scene.galecfd
            layout.prop(props, "sim_mode")
            layout.prop(props, "grid_preset")
            layout.prop(props, "convert_z_up")
            layout.prop(props, "fluid_preset")
            if props.fluid_preset == "air":
                layout.prop(props, "altitude_km")
            layout.prop(props, "l_phys_m")
            if props.sim_mode == "internal":
                layout.prop(props, "fan_preset")
                layout.prop(props, "fan_pwm")
                layout.prop(props, "fan_axis")
            else:
                layout.prop(props, "aoa_deg")
                layout.prop(props, "speed_ms")
                layout.prop(props, "nested")
                layout.prop(props, "moving_belt")
            layout.separator()
            layout.operator("galecfd.simulate_live", icon="PLAY")
            box = layout.box()
            box.prop(props, "steps")
            box.prop(props, "render_png")
            box.operator("galecfd.bake_headless", icon="RENDER_STILL")
            box.label(text=props.last_summary)

    _CLASSES = (
        GaleCFDPreferences,
        GaleCFDSceneProps,
        GALECFD_OT_simulate_live,
        GALECFD_OT_bake_headless,
        GALECFD_PT_sidebar,
    )

    def register() -> None:
        for cls in _CLASSES:
            bpy.utils.register_class(cls)
        bpy.types.Scene.galecfd = bpy.props.PointerProperty(type=GaleCFDSceneProps)

    def unregister() -> None:
        if hasattr(bpy.types.Scene, "galecfd"):
            del bpy.types.Scene.galecfd
        for cls in reversed(_CLASSES):
            bpy.utils.unregister_class(cls)
