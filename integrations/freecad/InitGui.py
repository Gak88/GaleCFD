"""FreeCAD workbench registration for GaleCFD."""

from __future__ import annotations

import os
import sys
from pathlib import Path

try:
    import FreeCADGui  # type: ignore
except ImportError:
    FreeCADGui = None


class _GaleCFDOpenCommand:
    """FreeCAD toolbar/menu command opening the GaleCFD bridge dialog."""

    def GetResources(self) -> dict[str, str]:
        return {
            "MenuText": "Simulate in GaleCFD",
            "ToolTip": "Export selected solids/meshes as STL and launch GaleCFD GPU CFD",
        }

    def Activated(self) -> None:
        mod_dir = str(Path(__file__).resolve().parent)
        if mod_dir not in sys.path:
            sys.path.insert(0, mod_dir)
        env_dir = os.environ.get("GALECFD_FREECAD_DIR", "").strip()
        if env_dir and env_dir not in sys.path:
            sys.path.insert(0, env_dir)
        import galecfd_freecad

        galecfd_freecad.open_dialog()

    def IsActive(self) -> bool:
        return FreeCADGui is not None and FreeCADGui.ActiveDocument is not None


if FreeCADGui is not None:

    class GaleCFDWorkbench(FreeCADGui.Workbench):  # type: ignore[misc]
        """FreeCAD GaleCFD Workbench."""

        MenuText = "GaleCFD"
        ToolTip = "GPU LBM Virtual Wind Tunnel & Cooling Fan Simulator"

        def Initialize(self) -> None:
            cmd_name = "GaleCFD_Simulate"
            FreeCADGui.addCommand(cmd_name, _GaleCFDOpenCommand())
            self.appendToolbar("GaleCFD", [cmd_name])
            self.appendMenu("GaleCFD", [cmd_name])

        def GetClassName(self) -> str:
            return "Gui::PythonWorkbench"

    FreeCADGui.addWorkbench(GaleCFDWorkbench())
