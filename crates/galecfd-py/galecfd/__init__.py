"""GaleCFD Python SDK — ctypes + optional NumPy zero-copy bridge to `libgalecfd_ffi`."""

from __future__ import annotations

import ctypes
import os
import platform
from pathlib import Path
from typing import Optional, Tuple

__version__ = "1.2.1"


class GaleAtmosphere(ctypes.Structure):
    _fields_ = [
        ("altitude_km", ctypes.c_double),
        ("temperature_k", ctypes.c_double),
        ("pressure_pa", ctypes.c_double),
        ("density_kg_m3", ctypes.c_double),
        ("speed_of_sound_ms", ctypes.c_double),
        ("dynamic_viscosity_pa_s", ctypes.c_double),
        ("mean_free_path_m", ctypes.c_double),
        ("molar_mass_kg_kmol", ctypes.c_double),
        ("gamma", ctypes.c_double),
    ]


class GaleFluid(ctypes.Structure):
    _fields_ = [
        ("density_kg_m3", ctypes.c_double),
        ("dynamic_viscosity_pa_s", ctypes.c_double),
        ("kinematic_viscosity_m2_s", ctypes.c_double),
        ("speed_of_sound_ms", ctypes.c_double),
        ("gamma", ctypes.c_double),
        ("molar_mass_kg_kmol", ctypes.c_double),
        ("mean_free_path_m", ctypes.c_double),
    ]


class GaleForces(ctypes.Structure):
    _fields_ = [
        ("step", ctypes.c_uint64),
        ("drag_n", ctypes.c_double),
        ("lift_n", ctypes.c_double),
        ("side_n", ctypes.c_double),
        ("moment_x_nm", ctypes.c_double),
        ("moment_y_nm", ctypes.c_double),
        ("moment_z_nm", ctypes.c_double),
        ("cd", ctypes.c_double),
        ("cl", ctypes.c_double),
        ("cs_side", ctypes.c_double),
        ("reynolds", ctypes.c_double),
        ("mach", ctypes.c_double),
        ("mass_drift_pct", ctypes.c_double),
        ("bad_cells", ctypes.c_uint32),
    ]


def _default_lib_name() -> str:
    sys_name = platform.system()
    if sys_name == "Windows":
        return "galecfd_ffi.dll"
    if sys_name == "Darwin":
        return "libgalecfd_ffi.dylib"
    return "libgalecfd_ffi.so"


def load_library(lib_path: Optional[str] = None) -> ctypes.CDLL:
    candidates = []
    if lib_path:
        candidates.append(Path(lib_path))
    env_p = os.environ.get("GALECFD_LIB")
    if env_p:
        candidates.append(Path(env_p))
    name = _default_lib_name()
    repo_root = Path(__file__).resolve().parents[3]
    candidates.extend([
        repo_root / "target" / "release" / name,
        repo_root / "target" / "debug" / name,
        Path(name),
    ])
    last_err = None
    for cand in candidates:
        try:
            lib = ctypes.CDLL(str(cand))
            _configure_prototypes(lib)
            return lib
        except OSError as exc:
            last_err = exc
    raise RuntimeError(f"Could not load GaleCFD FFI library ({name}): {last_err}")


def _configure_prototypes(lib: ctypes.CDLL) -> None:
    lib.galecfd_version_major.restype = ctypes.c_uint32
    lib.galecfd_version_minor.restype = ctypes.c_uint32
    lib.galecfd_version_patch.restype = ctypes.c_uint32
    lib.galecfd_atmosphere_eval.argtypes = [ctypes.c_double, ctypes.c_int32, ctypes.POINTER(GaleAtmosphere)]
    lib.galecfd_atmosphere_eval.restype = ctypes.c_int32
    lib.galecfd_fluid_eval.argtypes = [ctypes.c_int32, ctypes.c_double, ctypes.c_double, ctypes.POINTER(GaleFluid)]
    lib.galecfd_fluid_eval.restype = ctypes.c_int32
    lib.galecfd_fanger_pmv_eval.argtypes = [
        ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double,
        ctypes.c_double, ctypes.c_double, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
    ]
    lib.galecfd_fanger_pmv_eval.restype = ctypes.c_int32
    lib.galecfd_sim_create_preset.argtypes = [
        ctypes.c_int32, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32,
        ctypes.c_double, ctypes.c_double, ctypes.c_double,
    ]
    lib.galecfd_sim_create_preset.restype = ctypes.c_void_p
    lib.galecfd_sim_step.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
    lib.galecfd_sim_step.restype = ctypes.c_int32
    lib.galecfd_sim_sample_forces.argtypes = [ctypes.c_void_p, ctypes.POINTER(GaleForces)]
    lib.galecfd_sim_sample_forces.restype = ctypes.c_int32
    lib.galecfd_sim_read_macro.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_float), ctypes.c_size_t]
    lib.galecfd_sim_read_macro.restype = ctypes.c_int32
    lib.galecfd_sim_destroy.argtypes = [ctypes.c_void_p]
    lib.galecfd_sim_destroy.restype = None


class GaleClient:
    """High-level Python interface to GaleCFD native GPU & physics kernels."""

    def __init__(self, lib_path: Optional[str] = None) -> None:
        self._lib = load_library(lib_path)

    @property
    def version(self) -> Tuple[int, int, int]:
        return (
            int(self._lib.galecfd_version_major()),
            int(self._lib.galecfd_version_minor()),
            int(self._lib.galecfd_version_patch()),
        )

    def atmosphere(self, altitude_km: float, solar_level: int = 1) -> GaleAtmosphere:
        out = GaleAtmosphere()
        rc = self._lib.galecfd_atmosphere_eval(float(altitude_km), int(solar_level), ctypes.byref(out))
        if rc != 0:
            raise RuntimeError(f"galecfd_atmosphere_eval failed ({rc})")
        return out

    def fluid(self, preset_id: int, temp_c: float, pressure_pa: float = 101325.0) -> GaleFluid:
        out = GaleFluid()
        rc = self._lib.galecfd_fluid_eval(int(preset_id), float(temp_c), float(pressure_pa), ctypes.byref(out))
        if rc != 0:
            raise RuntimeError(f"galecfd_fluid_eval failed ({rc})")
        return out

    def fanger_pmv_ppd(
        self, met: float, clo: float, ta_c: float, tr_c: float, vel_ms: float, rh_pct: float
    ) -> Tuple[float, float]:
        pmv = ctypes.c_double(0.0)
        ppd = ctypes.c_double(0.0)
        rc = self._lib.galecfd_fanger_pmv_eval(
            float(met), float(clo), float(ta_c), float(tr_c), float(vel_ms), float(rh_pct),
            ctypes.byref(pmv), ctypes.byref(ppd),
        )
        if rc != 0:
            raise RuntimeError(f"galecfd_fanger_pmv_eval failed ({rc})")
        return (pmv.value, ppd.value)

    def create_simulation(
        self,
        preset_id: int,
        nx: int,
        ny: int,
        nz: int,
        u_phys: float,
        l_phys: float,
        re_override: float = 0.0,
    ) -> "GaleSimulation":
        handle = self._lib.galecfd_sim_create_preset(
            int(preset_id), int(nx), int(ny), int(nz), float(u_phys), float(l_phys), float(re_override)
        )
        if not handle:
            raise RuntimeError("galecfd_sim_create_preset returned NULL")
        return GaleSimulation(self._lib, handle, nx, ny, nz)


class GaleSimulation:
    """Context-managed GPU 3D LBM simulation with optional zero-copy NumPy field readback."""

    def __init__(self, lib: ctypes.CDLL, handle: int, nx: int, ny: int, nz: int) -> None:
        self._lib = lib
        self._handle = handle
        self.shape = (nz, ny, nx, 4)

    def step(self, steps: int) -> None:
        rc = self._lib.galecfd_sim_step(self._handle, int(steps))
        if rc != 0:
            raise RuntimeError(f"galecfd_sim_step failed ({rc})")

    def sample_forces(self) -> GaleForces:
        out = GaleForces()
        rc = self._lib.galecfd_sim_sample_forces(self._handle, ctypes.byref(out))
        if rc != 0:
            raise RuntimeError(f"galecfd_sim_sample_forces failed ({rc})")
        return out

    def read_macro(self):
        nz, ny, nx, _ = self.shape
        n_floats = nx * ny * nz * 4
        try:
            import numpy as np  # type: ignore

            arr = np.empty((nz, ny, nx, 4), dtype=np.float32)
            rc = self._lib.galecfd_sim_read_macro(
                self._handle, arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), n_floats
            )
            if rc != 0:
                raise RuntimeError(f"galecfd_sim_read_macro failed ({rc})")
            return arr
        except ImportError:
            buf = (ctypes.c_float * n_floats)()
            rc = self._lib.galecfd_sim_read_macro(self._handle, buf, n_floats)
            if rc != 0:
                raise RuntimeError(f"galecfd_sim_read_macro failed ({rc})")
            return list(buf)

    def close(self) -> None:
        if self._handle:
            self._lib.galecfd_sim_destroy(self._handle)
            self._handle = 0

    def __enter__(self) -> "GaleSimulation":
        return self

    def __exit__(self, *_exc) -> None:
        self.close()

    def __del__(self) -> None:
        self.close()
