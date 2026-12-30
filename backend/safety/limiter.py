"""
limiter.py -- Python binding for the native C++20 safety limiter (native/).

The same compiled limiter runs here in the headless simulation and, later, on
hardware: every thrust command passes SafetyLimiter.evaluate() before it reaches
the physics. See native/include/exosuit/safety_limiter.hpp for the interlocks.

The shared library is found from EXOSUIT_NATIVE_LIB, or else the newest
non-sanitizer build under native/build/ (a sanitizer build needs its runtime
preloaded, which a plain Python process does not have). Loading refuses a
library whose ABI major version or any struct size differs from this binding.

Step 3 (docs/specs/step3_limiter_pipeline.md): the limiter is armed with the thrusters, the
flight-control settings, its control period and the thruster geometry, and allocates every
tick. Telemetry carries the thrusters (health and measured thrust); a flight model with no
thruster plant reports, through ThrusterEcho, that each made what it was last told.
"""
from __future__ import annotations

import ctypes
import os
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

import numpy as np

from .abi import ENUMS, REPO_ROOT, STRUCTS, Barrier, Limit, Mode, Verdict, c_name, field_name
from .envelope import EnvelopeError, validate_envelope

BUILD_ROOT = REPO_ROOT / "native" / "build"
LIBRARY_ENV = "EXOSUIT_NATIVE_LIB"
ABI_MAJOR = 12  # the native ABI this binding speaks: must equal EXOSUIT_FFI_ABI_MAJOR in native/include/exosuit/ffi.h
_LIBRARY_NAMES = {"darwin": "libexosuit_ffi.dylib", "win32": "exosuit_ffi.dll"}
_SANITIZER_LINE = re.compile(r"^EXOSUIT_SANITIZER:\w+=(.*)$", re.MULTILINE)

STATUS_OK, STATUS_REFUSED = 0, 3
FAULT_ENVELOPE, FAULT_VEHICLE, FAULT_GEOMETRY = 1, 2, 6
Geometry = ENUMS["ThrusterGeometry"]


class NativeLibraryError(RuntimeError):
    """The native limiter library is missing, or does not match this binding."""


class EnvelopeFault(ctypes.Structure):
    _fields_ = [("message", ctypes.c_int32), ("field", ctypes.c_int32)]


def _library_name() -> str:
    return _LIBRARY_NAMES.get(sys.platform, "libexosuit_ffi.so")


def _plain_build(build_dir: Path) -> bool:
    """True when the build directory's CMake cache says it has no sanitizer."""
    cache = build_dir / "CMakeCache.txt"
    match = _SANITIZER_LINE.search(cache.read_text()) if cache.is_file() else None
    return match is not None and match.group(1).strip() == "none"


def find_library() -> Path:
    if os.environ.get(LIBRARY_ENV):
        return Path(os.environ[LIBRARY_ENV])
    candidates = [d / _library_name() for d in BUILD_ROOT.glob("*") if _plain_build(d)]
    built = [path for path in candidates if path.is_file()]
    if not built:
        raise NativeLibraryError(f"no native limiter built under {BUILD_ROOT}: run "
                                 "`cmake --preset release && cmake --build --preset release` in native/, "
                                 f"or set {LIBRARY_ENV}")
    return max(built, key=lambda path: path.stat().st_mtime)


def _declare(lib: ctypes.CDLL) -> None:
    p = ctypes.POINTER
    handle = ctypes.c_void_p
    signatures = {
        "exosuit_ffi_abi_version": [p(ctypes.c_uint32), p(ctypes.c_uint32)],
        "exosuit_abi_struct_size": [ctypes.c_char_p, p(ctypes.c_size_t)],
        "exosuit_limiter_create": [p(STRUCTS["SafetyEnvelope"]), p(STRUCTS["VehicleParams"]),
                                   p(STRUCTS["FlightControlConfig"]), p(STRUCTS["Thrusters"]), ctypes.c_double,
                                   ctypes.c_int32, p(handle), p(EnvelopeFault)],
        "exosuit_limiter_evaluate": [handle, p(STRUCTS["SuitState"]), p(STRUCTS["ThrustCommand"]),
                                     ctypes.c_uint64, p(STRUCTS["SafetyStatus"])],
        "exosuit_limiter_request_estop": [handle],
        "exosuit_limiter_reset_estop": [handle, p(STRUCTS["SuitState"])],
        # ABI 2.1: the thrust allocator (backend/safety/allocator.py)
        "exosuit_flight_control_check": [p(STRUCTS["FlightControlConfig"]), p(STRUCTS["Thrusters"]),
                                         ctypes.c_double, p(EnvelopeFault)],
        "exosuit_allocator_create": [p(STRUCTS["FlightControlConfig"]), p(STRUCTS["Thrusters"]), ctypes.c_double,
                                     p(handle), p(EnvelopeFault)],
        "exosuit_allocator_allocate": [handle, p(STRUCTS["AllocationRequest"]), p(STRUCTS["AllocationResult"])],
        "exosuit_allocator_authority": [handle, p(STRUCTS["AuthorityRequest"]), p(STRUCTS["AuthorityResult"])],
        # ABI 12: the standing balance (backend/safety/stance.py)
        "exosuit_stance_create": [p(STRUCTS["SafetyEnvelope"]), p(STRUCTS["VehicleParams"]), p(STRUCTS["StanceParams"]),
                                  ctypes.c_double, p(handle), p(EnvelopeFault)],
        "exosuit_stance_step": [handle, p(STRUCTS["SuitState"]), p(STRUCTS["SafetyStatus"]), p(STRUCTS["StanceState"]),
                                ctypes.c_uint64, p(STRUCTS["StanceCommand"])],
        "exosuit_allocator_exact_authority": [handle, p(STRUCTS["AuthorityRequest"]), p(STRUCTS["AuthorityResult"])],
    }
    for name, argtypes in signatures.items():
        getattr(lib, name).argtypes = argtypes
        getattr(lib, name).restype = ctypes.c_int32
    for name in ("exosuit_limiter_destroy", "exosuit_allocator_destroy", "exosuit_stance_destroy"):
        getattr(lib, name).argtypes = [handle]
        getattr(lib, name).restype = None


def _check_abi(lib: ctypes.CDLL, path: Path) -> None:
    major, minor = ctypes.c_uint32(), ctypes.c_uint32()
    if lib.exosuit_ffi_abi_version(ctypes.byref(major), ctypes.byref(minor)) != STATUS_OK or major.value != ABI_MAJOR:
        raise NativeLibraryError(f"{path}: ABI {major.value}.{minor.value}, binding needs {ABI_MAJOR}.x")
    for message, struct in STRUCTS.items():
        size = ctypes.c_size_t()
        status = lib.exosuit_abi_struct_size(c_name(message).encode(), ctypes.byref(size))
        if status != STATUS_OK or size.value != ctypes.sizeof(struct):
            raise NativeLibraryError(f"{path}: {c_name(message)} is {size.value} bytes in the library, "
                                     f"{ctypes.sizeof(struct)} here (regenerate with protocol/codegen.py)")


def load_library(path: Optional[Path] = None) -> ctypes.CDLL:
    source = Path(path) if path is not None else find_library()
    lib = ctypes.CDLL(str(source))
    _declare(lib)
    _check_abi(lib, source)
    return lib


def _vector(values: Sequence[float]) -> ctypes.Structure:
    x, y, z = (float(v) for v in values)
    return STRUCTS["Vector3"](x, y, z)


@dataclass(frozen=True)
class Telemetry:
    """Health inputs the flight model does not produce; the caller states them."""

    battery_soc: float
    max_temp_c: float
    attitude: Sequence[float] = (1.0, 0.0, 0.0, 0.0)          # point-mass model: always upright
    angular_velocity_rps: Sequence[float] = (0.0, 0.0, 0.0)   # point-mass model: never rotates


@dataclass(frozen=True)
class SafetyStatus:
    thrust_n: np.ndarray
    verdict: Verdict
    limits: frozenset
    command_sequence: int
    mode: Mode
    # The limiter's braking horizon (suit.proto SafetyStatus 6-8), never recomputed here.
    braking_toward: Barrier     # UNSPECIFIED: no horizon (thrust off)
    stopping_altitude_m: float
    braking_margin_m: float
    clamped_thrust_delta_n: float  # |this tick's command - applied thrust|; 0 with no command
    # Step 3 (suit.proto SafetyStatus 10-13): what each thruster was told, the torque that makes, the latched
    # thruster faults (bit i = slot i) and the vertical authority the barrier planned with.
    applied: ctypes.Structure       # ThrusterSetpoints
    torque_nm: np.ndarray
    thruster_fault_mask: int
    vertical_authority_n: float
    authority_deadband_used_nm: float   # step 4c: epsilon against the authority's certificate; 0 on an exact solve
    thruster_residual_n: float   # step 5b: the most any unmasked thruster's reading was off what it could be making
    native: ctypes.Structure     # the SafetyStatus as the limiter wrote it: the standing balance reads that


_SLOTS = tuple(name for name, _ in STRUCTS["Thrusters"]._fields_)  # boot_l, boot_r, palm_l, palm_r


class ThrusterEcho:
    """Thruster telemetry for a flight model with no thruster plant: every slot made, in the world frame,
    exactly what it was last told (an ideal actuator), and stays healthy unless `failed` names it."""

    def __init__(self, armed: ctypes.Structure):
        self._armed = armed
        self._applied: Optional[ctypes.Structure] = None
        self.failed: set[str] = set()

    def observe(self, status: SafetyStatus) -> None:
        self._applied = status.applied

    def telemetry(self) -> ctypes.Structure:
        out = STRUCTS["Thrusters"]()
        ctypes.pointer(out)[0] = self._armed
        for name in _SLOTS:
            slot = getattr(out, name)
            slot.healthy = name not in self.failed
            if self._applied is not None:
                told = getattr(self._applied, name)
                d = told.direction
                slot.measured_thrust_n = _vector((d.x * told.thrust_n, d.y * told.thrust_n, d.z * told.thrust_n))
        return out


def suit_state(state: np.ndarray, on_ground: bool, telemetry: Telemetry, sim_time_s: float,
               thrusters: ctypes.Structure) -> ctypes.Structure:
    """A SuitState from a flight-model state [x, y, z, vx, vy, vz] and this tick's thruster telemetry."""
    return STRUCTS["SuitState"](
        sim_time_s=float(sim_time_s), position_m=_vector(state[:3]), velocity_mps=_vector(state[3:6]),
        on_ground=bool(on_ground), attitude=STRUCTS["Quaternion"](*(float(q) for q in telemetry.attitude)),
        angular_velocity_rps=_vector(telemetry.angular_velocity_rps), battery_soc=float(telemetry.battery_soc),
        max_temp_c=float(telemetry.max_temp_c), thrusters=thrusters)


def _status(raw: ctypes.Structure) -> SafetyStatus:
    thrust = np.array([raw.thrust_n.x, raw.thrust_n.y, raw.thrust_n.z])
    limits = frozenset(limit for limit in Limit if limit.value and raw.limits_hit_mask >> limit.value & 1)
    return SafetyStatus(thrust, Verdict(raw.verdict), limits, int(raw.command_sequence), Mode(raw.mode),
                        Barrier(raw.braking_toward), float(raw.stopping_altitude_m), float(raw.braking_margin_m),
                        float(raw.clamped_thrust_delta_n), raw.applied,
                        np.array([raw.torque_nm.x, raw.torque_nm.y, raw.torque_nm.z]), int(raw.thruster_fault_mask),
                        float(raw.vertical_authority_n), float(raw.authority_deadband_used_nm),
                        float(raw.thruster_residual_n), raw)


def _refusal(fault: EnvelopeFault) -> Exception:
    """The error naming why the limiter refused to arm."""
    if fault.message in (FAULT_ENVELOPE, FAULT_VEHICLE):
        message = "VehicleParams" if fault.message == FAULT_VEHICLE else "SafetyEnvelope"
        return EnvelopeError(f"limiter refused to arm: {message}.{field_name(message, fault.field)} "
                             "is out of range or inconsistent with the other bounds")
    from backend.flight_control import FlightControlError  # the allocator's settings and thrusters
    if fault.message == FAULT_GEOMETRY:
        return FlightControlError("limiter refused to arm: the thruster geometry must be LIVE or POINT_MASS, "
                                  "and a point-mass suit's levers zero")
    from .allocator import refusal
    return refusal(fault)


class SafetyLimiter:
    """One armed limiter. Arming fails closed with EnvelopeError naming the field."""

    def __init__(self, envelope: Mapping[str, float], vehicle: Mapping[str, float], thrusters: ctypes.Structure,
                 control_dt_s: float, *, flight_control: Optional[Mapping[str, Any]] = None,
                 geometry: int = Geometry.THRUSTER_GEOMETRY_POINT_MASS, library: Optional[ctypes.CDLL] = None):
        """Armed with `thrusters` (allocator.point_mass_thrusters, or live geometry), the allocator's
        settings (default config/flight_control.yaml) and the period evaluate() is called at."""
        from backend.flight_control import load_flight_control
        from .allocator import config_struct
        self._lib = library if library is not None else load_library()
        self.thrusters = thrusters  # the armed ratings: every tick's telemetry repeats them (ThrusterEcho)
        bounds = validate_envelope(envelope)
        self.envelope, self.vehicle = bounds, dict(vehicle)   # what it was armed with: the standing balance is armed with the same
        settings = config_struct(flight_control if flight_control is not None else load_flight_control())
        self._handle = ctypes.c_void_p()
        fault = EnvelopeFault()
        status = self._lib.exosuit_limiter_create(
            ctypes.byref(STRUCTS["SafetyEnvelope"](**bounds)),
            ctypes.byref(STRUCTS["VehicleParams"](**{k: float(v) for k, v in vehicle.items()})),
            ctypes.byref(settings), ctypes.byref(thrusters), float(control_dt_s), int(geometry),
            ctypes.byref(self._handle), ctypes.byref(fault))
        if status == STATUS_REFUSED:
            raise _refusal(fault)
        if status != STATUS_OK:
            raise NativeLibraryError(f"exosuit_limiter_create failed with status {status}")

    def evaluate(self, state: ctypes.Structure, command: Optional[tuple], now_ns: int) -> SafetyStatus:
        """One control tick. `command` is (sequence, thrust_n) or (sequence, thrust_n, heading_rad), or None
        when nothing new arrived."""
        raw = STRUCTS["SafetyStatus"]()
        native_command = None
        if command is not None:
            sequence, thrust, *heading = command
            native_command = ctypes.byref(STRUCTS["ThrustCommand"](int(sequence), _vector(thrust),
                                                                   float(heading[0]) if heading else 0.0))
        status = self._lib.exosuit_limiter_evaluate(self._live(), ctypes.byref(state), native_command,
                                                    int(now_ns), ctypes.byref(raw))
        if status != STATUS_OK:
            raise NativeLibraryError(f"exosuit_limiter_evaluate failed with status {status}")
        return _status(raw)

    @property
    def library(self) -> ctypes.CDLL:
        """The native library it runs in, for the standing balance beside it."""
        return self._lib

    def request_estop(self) -> None:
        """Latch the E-stop at the next evaluate(). Safe from any thread."""
        self._lib.exosuit_limiter_request_estop(self._live())

    def reset_estop(self, state: ctypes.Structure) -> bool:
        """Clear a latch; False (refused) unless `state` is finite and nominal."""
        return self._lib.exosuit_limiter_reset_estop(self._live(), ctypes.byref(state)) == STATUS_OK

    def close(self) -> None:
        if self._handle:
            self._lib.exosuit_limiter_destroy(self._handle)
            self._handle = ctypes.c_void_p()

    def _live(self) -> ctypes.c_void_p:
        if not self._handle:
            raise NativeLibraryError("the limiter is closed")
        return self._handle

    def __enter__(self) -> "SafetyLimiter":
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def __del__(self) -> None:
        if getattr(self, "_handle", None) and getattr(self, "_lib", None) is not None:
            self.close()
