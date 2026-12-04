"""FreeCAD workbench/macro bridge for GaleCFD virtual wind tunnel & fan CFD."""

from __future__ import annotations

import csv
import os
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any

try:
    import FreeCAD  # type: ignore
    import FreeCADGui  # type: ignore
    import Mesh  # type: ignore
    import MeshPart  # type: ignore
except ImportError:  # Allows syntax check & external documentation linting outside FreeCAD
    FreeCAD = None
    FreeCADGui = None
    Mesh = None
    MeshPart = None

try:
    from PySide6 import QtWidgets  # type: ignore
except ImportError:
    try:
        from PySide2 import QtWidgets  # type: ignore
    except ImportError:
        QtWidgets = None


PARAM_GROUP = "User parameter:BaseApp/Preferences/Mod/GaleCFD"


def find_galecfd_binary() -> str | None:
    """Locate the GaleCFD executable via FreeCAD prefs, env, PATH, or standard install paths."""
    if FreeCAD is not None:
        saved = FreeCAD.ParamGet(PARAM_GROUP).GetString("BinaryPath", "").strip()
        if saved and Path(saved).is_file():
            return saved

    env_path = os.environ.get("GALECFD_BIN", "").strip()
    if env_path and Path(env_path).is_file():
        return env_path

    for name in ("galecfd", "galecfd.exe"):
        found = shutil.which(name)
        if found:
            return found

    candidates = [
        Path("/usr/local/bin/galecfd"),
        Path("/usr/bin/galecfd"),
        Path.home() / ".local" / "bin" / "galecfd",
        Path.home() / "Applications" / "GaleCFD.AppImage",
        Path("/Applications/GaleCFD.app/Contents/MacOS/galecfd"),
        Path("C:/Program Files/GaleCFD/galecfd.exe"),
    ]
    for cand in candidates:
        if cand.is_file():
            return str(cand)
    return None


def save_galecfd_binary(path: str) -> None:
    if FreeCAD is not None and path.strip():
        FreeCAD.ParamGet(PARAM_GROUP).SetString("BinaryPath", path.strip())


def export_selection_with_extent(
    out_stl: Path,
    linear_deflection_mm: float = 0.05,
    angular_deflection_deg: float = 5.0,
) -> tuple[Path, float | None]:
    """Tessellate selected FreeCAD solids/meshes into binary STL and return `(path, extent_x_m)`."""
    if FreeCADGui is None or Mesh is None:
        raise RuntimeError("This helper must be run inside FreeCAD GUI.")

    sel = FreeCADGui.Selection.getSelection()
    if not sel:
        raise ValueError("Select at least one Part/Body/Mesh object in FreeCAD before simulating.")

    combined = Mesh.Mesh()
    exported_count = 0
    ang_rad = max(0.01, float(angular_deflection_deg) * 3.141592653589793 / 180.0)
    lin_def = max(0.002, float(linear_deflection_mm))

    for obj in sel:
        if hasattr(obj, "Mesh") and obj.Mesh is not None:
            combined.addMesh(obj.Mesh)
            exported_count += 1
        elif hasattr(obj, "Shape") and obj.Shape is not None and not obj.Shape.isNull():
            if MeshPart is not None:
                m = MeshPart.meshFromShape(
                    Shape=obj.Shape,
                    LinearDeflection=lin_def,
                    AngularDeflection=ang_rad,
                    Relative=False,
                )
            else:
                pts, tris = obj.Shape.tessellate(lin_def)
                m = Mesh.Mesh([[pts[i], pts[j], pts[k]] for (i, j, k) in tris])
            combined.addMesh(m)
            exported_count += 1

    if exported_count == 0 or combined.CountFacets == 0:
        raise ValueError("Selected FreeCAD objects contain no non-empty geometry to export.")

    out_stl.parent.mkdir(parents=True, exist_ok=True)
    combined.write(str(out_stl))
    extent_x_m: float | None = None
    bbox = getattr(combined, "BoundBox", None)
    if bbox is not None:
        x_len_mm = float(getattr(bbox, "XLength", 0.0))
        if x_len_mm > 0.1:
            extent_x_m = max(1.0e-4, min(500.0, x_len_mm / 1000.0))
    return out_stl, extent_x_m


def export_selection_to_stl(
    out_stl: Path,
    linear_deflection_mm: float = 0.05,
    angular_deflection_deg: float = 5.0,
) -> Path:
    """Tessellate selected FreeCAD solids/meshes into a single binary STL file."""
    path, _ = export_selection_with_extent(out_stl, linear_deflection_mm, angular_deflection_deg)
    return path


def build_cli_command(
    bin_path: str,
    stl_path: Path,
    *,
    live_gui: bool,
    mode: str,
    fan_preset: str,
    fan_pwm: float,
    fan_axis: str,
    aoa_deg: float,
    speed_ms: float,
    grid_preset: str,
    nested: bool,
    moving_belt: bool,
    l_phys: float | None = None,
    fluid: str | None = None,
    altitude_km: float | None = None,
    steps: int = 1200,
    csv_path: Path | None = None,
    png_path: Path | None = None,
) -> list[str]:
    """Assemble explicit subprocess argv list (no shell interpolation)."""
    cmd = [
        bin_path,
        "--gui" if live_gui else "--headless",
        "--stl",
        str(stl_path),
        "--grid",
        grid_preset,
        "--mode",
        mode,
    ]
    if l_phys is not None and 1.0e-4 < float(l_phys) <= 500.0:
        cmd.extend(["--l-phys", f"{float(l_phys):.4f}"])
    if fluid and fluid != "air":
        cmd.extend(["--fluid", fluid])
    if (fluid is None or fluid == "air") and altitude_km is not None and float(altitude_km) > 0.0:
        cmd.extend(["--altitude-km", f"{float(altitude_km):.2f}"])
    if mode == "internal":
        cmd.extend([
            "--fan",
            fan_preset,
            "--fan-pwm",
            f"{fan_pwm:.1f}",
            "--fan-axis",
            fan_axis,
        ])
    else:
        cmd.extend([
            "--aoa",
            f"{aoa_deg:.2f}",
            "--speed",
            f"{speed_ms:.2f}",
            "--ground",
            "moving-belt" if moving_belt else "free-slip",
        ])
        if nested and grid_preset != "ultra-plus":
            cmd.append("--nested")

    if not live_gui:
        cmd.extend(["--steps", str(max(1, int(steps)))])
        if csv_path is not None:
            cmd.extend(["--csv", str(csv_path)])
        if png_path is not None:
            cmd.extend(["--screenshot", str(png_path)])
    return cmd


def _format_csv_summary(csv_path: Path) -> str:
    if not csv_path.is_file():
        return "Completed (no CSV output found)."
    rows: list[dict[str, str]] = []
    with csv_path.open("r", encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh):
            rows.append(row)
    if not rows:
        return f"CSV written ({csv_path}), 0 samples recorded."
    last = rows[-1]
    if "flow_cfm" in last:
        return (
            f"Internal Flow ({len(rows)} samples): "
            f"Q={float(last.get('flow_cfm', 0)):.2f} CFM "
            f"({float(last.get('flow_pct_qmax', 0)):.1f}%), "
            f"dP={float(last.get('delta_p_pa', 0)):.1f} Pa, "
            f"v_exit={float(last.get('mean_exit_vel_ms', 0)):.2f} m/s"
        )
    return (
        f"External Tunnel ({len(rows)} samples): "
        f"Cd={float(last.get('cd', 0)):.4f}, "
        f"Cl={float(last.get('cl', 0)):.4f}, "
        f"L/D={float(last.get('l_over_d', 0)):.2f}"
    )


def open_dialog() -> None:
    """Open the interactive GaleCFD FreeCAD dialog."""
    if QtWidgets is None:
        raise RuntimeError("PySide6/PySide2 is required to display the GaleCFD FreeCAD dialog.")

    parent = FreeCADGui.getMainWindow() if FreeCADGui is not None else None
    dlg = QtWidgets.QDialog(parent)
    dlg.setWindowTitle("GaleCFD — GPU Wind Tunnel & Cooling Fan CFD")
    dlg.setMinimumWidth(420)
    layout = QtWidgets.QVBoxLayout(dlg)
    form = QtWidgets.QFormLayout()

    bin_edit = QtWidgets.QLineEdit(find_galecfd_binary() or "galecfd")
    browse_btn = QtWidgets.QPushButton("Browse...")

    def _pick_bin() -> None:
        chosen, _ = QtWidgets.QFileDialog.getOpenFileName(dlg, "Locate galecfd binary")
        if chosen:
            bin_edit.setText(chosen)
            save_galecfd_binary(chosen)

    browse_btn.clicked.connect(_pick_bin)
    bin_row = QtWidgets.QHBoxLayout()
    bin_row.addWidget(bin_edit)
    bin_row.addWidget(browse_btn)
    form.addRow("GaleCFD binary:", bin_row)

    mode_combo = QtWidgets.QComboBox()
    mode_combo.addItems(["external", "internal"])
    form.addRow("Flow mode:", mode_combo)

    fan_combo = QtWidgets.QComboBox()
    fan_combo.addItems(["5015", "4020", "ws7040", "12025-sp", "12038", "8038", "4028", "custom"])
    form.addRow("Fan preset:", fan_combo)

    pwm_spin = QtWidgets.QDoubleSpinBox()
    pwm_spin.setRange(20.0, 100.0)
    pwm_spin.setValue(100.0)
    form.addRow("Fan PWM [%]:", pwm_spin)

    axis_combo = QtWidgets.QComboBox()
    axis_combo.addItems(["pos-x", "neg-x", "pos-y", "neg-y", "pos-z", "neg-z"])
    form.addRow("Fan axis:", axis_combo)

    aoa_spin = QtWidgets.QDoubleSpinBox()
    aoa_spin.setRange(-45.0, 45.0)
    aoa_spin.setValue(0.0)
    form.addRow("AoA [deg]:", aoa_spin)

    speed_spin = QtWidgets.QDoubleSpinBox()
    speed_spin.setRange(0.5, 150.0)
    speed_spin.setValue(15.0)
    form.addRow("Wind speed [m/s]:", speed_spin)

    grid_combo = QtWidgets.QComboBox()
    grid_combo.addItems(["fast", "default", "high", "ultra", "ultra-plus"])
    grid_combo.setCurrentText("default")
    form.addRow("Grid resolution:", grid_combo)

    fluid_combo = QtWidgets.QComboBox()
    fluid_combo.addItems(["air", "water", "water-glycol", "dielectric-oil", "helium", "argon", "mars-co2", "methane"])
    form.addRow("Working fluid:", fluid_combo)

    alt_spin = QtWidgets.QDoubleSpinBox()
    alt_spin.setRange(0.0, 1500.0)
    alt_spin.setDecimals(1)
    alt_spin.setValue(0.0)
    form.addRow("Altitude [km] (air):", alt_spin)

    l_phys_spin = QtWidgets.QDoubleSpinBox()
    l_phys_spin.setRange(0.0, 500.0)
    l_phys_spin.setDecimals(4)
    l_phys_spin.setSpecialValueText("Auto (mesh X)")
    l_phys_spin.setValue(0.0)
    form.addRow("Ref length L [m]:", l_phys_spin)

    defl_spin = QtWidgets.QDoubleSpinBox()
    defl_spin.setRange(0.005, 5.0)
    defl_spin.setDecimals(3)
    defl_spin.setValue(0.05)
    form.addRow("Mesh linear deflection [mm]:", defl_spin)

    ang_spin = QtWidgets.QDoubleSpinBox()
    ang_spin.setRange(0.5, 30.0)
    ang_spin.setValue(5.0)
    form.addRow("Angular deflection [deg]:", ang_spin)

    nested_chk = QtWidgets.QCheckBox("Enable 2:1 Nested Refinement")
    belt_chk = QtWidgets.QCheckBox("Moving Belt Ground (Automotive / Downforce)")
    steps_spin = QtWidgets.QSpinBox()
    steps_spin.setRange(100, 50000)
    steps_spin.setValue(1200)
    form.addRow("Headless steps:", steps_spin)

    layout.addLayout(form)
    layout.addWidget(nested_chk)
    layout.addWidget(belt_chk)

    btn_row = QtWidgets.QHBoxLayout()
    launch_btn = QtWidgets.QPushButton("Launch Live in GaleCFD")
    headless_btn = QtWidgets.QPushButton("Run Headless (CSV + PNG)")
    btn_row.addWidget(launch_btn)
    btn_row.addWidget(headless_btn)
    layout.addLayout(btn_row)

    def _toggle_fields() -> None:
        is_int = mode_combo.currentText() == "internal"
        fan_combo.setEnabled(is_int)
        pwm_spin.setEnabled(is_int)
        axis_combo.setEnabled(is_int)
        aoa_spin.setEnabled(not is_int)
        speed_spin.setEnabled(not is_int)
        nested_chk.setEnabled(not is_int)
        belt_chk.setEnabled(not is_int)
        alt_spin.setEnabled(fluid_combo.currentText() == "air")

    mode_combo.currentTextChanged.connect(lambda _: _toggle_fields())
    fluid_combo.currentTextChanged.connect(lambda _: _toggle_fields())
    _toggle_fields()

    def _run(live: bool) -> None:
        bin_path = bin_edit.text().strip()
        save_galecfd_binary(bin_path)
        work_dir = Path(tempfile.gettempdir()) / "galecfd_freecad"
        stl_path = work_dir / "freecad_selection.stl"
        try:
            _, extent_x_m = export_selection_with_extent(stl_path, defl_spin.value(), ang_spin.value())
        except Exception as exc:  # noqa: BLE001
            QtWidgets.QMessageBox.critical(dlg, "GaleCFD Export Error", str(exc))
            return

        l_phys_val = l_phys_spin.value()
        resolved_l_phys = l_phys_val if l_phys_val > 1.0e-4 else extent_x_m
        csv_path = work_dir / "freecad_telemetry.csv"
        png_path = work_dir / "freecad_render.png"
        cmd = build_cli_command(
            bin_path,
            stl_path,
            live_gui=live,
            mode=mode_combo.currentText(),
            fan_preset=fan_combo.currentText(),
            fan_pwm=pwm_spin.value(),
            fan_axis=axis_combo.currentText(),
            aoa_deg=aoa_spin.value(),
            speed_ms=speed_spin.value(),
            grid_preset=grid_combo.currentText(),
            nested=nested_chk.isChecked(),
            moving_belt=belt_chk.isChecked(),
            l_phys=resolved_l_phys,
            fluid=fluid_combo.currentText(),
            altitude_km=alt_spin.value(),
            steps=steps_spin.value(),
            csv_path=csv_path,
            png_path=png_path,
        )
        try:
            if live:
                subprocess.Popen(cmd)  # noqa: S603
                dlg.accept()
            else:
                res = subprocess.run(cmd, check=True, capture_output=True, text=True)  # noqa: S603
                summary = _format_csv_summary(csv_path)
                if FreeCAD is not None:
                    FreeCAD.Console.PrintMessage(f"[GaleCFD] {summary}\n{res.stdout}\n")
                QtWidgets.QMessageBox.information(
                    dlg,
                    "GaleCFD Completed",
                    f"{summary}\n\nCSV: {csv_path}\nPNG: {png_path}",
                )
        except FileNotFoundError:
            QtWidgets.QMessageBox.critical(
                dlg,
                "GaleCFD Not Found",
                f"Could not execute '{bin_path}'. Browse to your galecfd binary or set GALECFD_BIN.",
            )
        except subprocess.CalledProcessError as exc:
            QtWidgets.QMessageBox.critical(
                dlg,
                "GaleCFD Failed",
                f"Exit code {exc.returncode}:\n{exc.stderr or exc.stdout}",
            )

    launch_btn.clicked.connect(lambda: _run(True))
    headless_btn.clicked.connect(lambda: _run(False))
    dlg.exec()


def _main() -> Any:
    open_dialog()
    return None
