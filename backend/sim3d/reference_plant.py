"""
reference_plant.py -- the native test-only rigid-body plant (native/tests/reference_plant.*), loaded with ctypes
for the locked-joint parity gate (docs/specs/step4_mujoco_flight.md §5.2): MuJoCo is compared with the very code
step 3's closed-loop gate flew, not with a Python copy of it.

The plant's inputs are measured on a locked MuJoCo world (measure()): mass, the composite inertia about the
centre of mass, levers and axes, so the gate compares dynamics, not parameters. Its state is the centre of mass
(world, Y-up), velocity, attitude and body rates, and each thruster's thrust and nozzle.
"""
from __future__ import annotations

import ctypes
import sys
from pathlib import Path
from typing import Any, Optional

import numpy as np

from ..safety.abi import STRUCTS
from ..safety.allocator import SLOTS, thruster_state, thrusters
from ..safety.limiter import BUILD_ROOT, NativeLibraryError, _plain_build
from .world import BodyState, SuitWorld

_NAMES = {"darwin": "libexosuit_reference_plant.dylib", "win32": "exosuit_reference_plant.dll"}


def find_plant_library() -> Path:
    """The newest non-sanitizer build's test-only plant library."""
    name = _NAMES.get(sys.platform, "libexosuit_reference_plant.so")
    built = [d / "tests" / name for d in BUILD_ROOT.glob("*") if _plain_build(d) and (d / "tests" / name).is_file()]
    if not built:
        raise NativeLibraryError(f"no reference plant built under {BUILD_ROOT}: build the native release preset")
    return max(built, key=lambda path: path.stat().st_mtime)


def _load(path: Optional[Path]) -> ctypes.CDLL:
    lib = ctypes.CDLL(str(path or find_plant_library()))
    p, handle = ctypes.POINTER, ctypes.c_void_p
    lib.exosuit_reference_plant_create.argtypes = [p(STRUCTS["ReferencePlantParams"])]
    lib.exosuit_reference_plant_create.restype = handle
    lib.exosuit_reference_plant_destroy.argtypes = [handle]
    lib.exosuit_reference_plant_reset.argtypes = [handle, p(STRUCTS["SuitState"])]
    lib.exosuit_reference_plant_step.argtypes = [handle, p(STRUCTS["ThrusterSetpoints"])]
    lib.exosuit_reference_plant_state.argtypes = [handle, p(STRUCTS["SuitState"])]
    for name in ("destroy", "reset", "step", "state"):
        getattr(lib, f"exosuit_reference_plant_{name}").restype = None
    return lib


def _vector(v: Any) -> Any:
    return STRUCTS["Vector3"](*(float(x) for x in v))


def _xyz(v: Any) -> np.ndarray:
    return np.array([v.x, v.y, v.z])


def _rotation(q: np.ndarray) -> np.ndarray:
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def _inertia(j: np.ndarray) -> Any:
    return STRUCTS["Inertia"](xx=j[0, 0], yy=j[1, 1], zz=j[2, 2], xy=j[0, 1], xz=j[0, 2], yz=j[1, 2])


def measure(world: SuitWorld, ideal: bool) -> Any:
    """ReferencePlantParams from `world` as it stands upright (attitude identity: world = body frame)."""
    rest = world.live_thrusters()
    body = [getattr(rest, n) for n in SLOTS]
    plant = thrusters([thruster_state((t.lever_m.x, t.lever_m.y, t.lever_m.z),
                                      (t.neutral_axis.x, t.neutral_axis.y, t.neutral_axis.z),
                                      cone_half_angle_rad=t.cone_half_angle_rad, max_thrust_n=t.max_thrust_n,
                                      min_thrust_n=t.min_thrust_n, max_thrust_slew_n_per_s=t.max_thrust_slew_n_per_s,
                                      gimbal_rate_rad_s=t.gimbal_rate_rad_s, time_constant_s=t.time_constant_s)
                       for t in body])
    return STRUCTS["ReferencePlantParams"](
        mass_kg=float(world.model.body_subtreemass[world.body_id]), body_inertia_kgm2=_inertia(world.composite_inertia()),
        thrusters=plant, gravity_m_s2=float(-world.model.opt.gravity[2]), control_dt_s=world.control_dt_s,
        substeps=world.physics_steps, ideal_actuators=ideal)


class ReferencePlant:
    """One native plant; closed when garbage collected."""

    def __init__(self, params: Any, library: Optional[Path] = None):
        self._lib = _load(library)
        self._handle = self._lib.exosuit_reference_plant_create(ctypes.byref(params))
        if not self._handle:
            raise NativeLibraryError("exosuit_reference_plant_create refused its parameters")

    def __del__(self) -> None:
        if getattr(self, "_handle", None):
            self._lib.exosuit_reference_plant_destroy(self._handle)

    def reset(self, centre_m: Any, velocity_mps: Any, attitude: Any, body_rates: Any, made_world: list) -> None:
        state = STRUCTS["SuitState"](position_m=_vector(centre_m), velocity_mps=_vector(velocity_mps),
                                     attitude=STRUCTS["Quaternion"](*(float(q) for q in attitude)),
                                     angular_velocity_rps=_vector(body_rates))
        for name, made in zip(SLOTS, made_world):
            getattr(state.thrusters, name).measured_thrust_n = _vector(made)
        self._lib.exosuit_reference_plant_reset(self._handle, ctypes.byref(state))

    def step(self, applied: Any) -> None:
        self._lib.exosuit_reference_plant_step(self._handle, ctypes.byref(applied))

    def state(self) -> Any:
        out = STRUCTS["SuitState"]()
        self._lib.exosuit_reference_plant_state(self._handle, ctypes.byref(out))
        return out


class PlantBody:
    """The reference plant as a LiveLoop body (loop.LiveBody): its state reported at the same ground point the
    world reports (the soles' centre, a fixed body point `ground_m` from the CoM), never on the floor."""

    def __init__(self, plant: ReferencePlant, ground_m: np.ndarray, control_dt_s: float):
        self.plant, self.ground_m, self.control_dt_s = plant, np.asarray(ground_m, float), control_dt_s
        self.ticks = 0

    def _raw(self) -> Any:
        return self.plant.state()

    def state(self) -> BodyState:
        s = self._raw()
        q = np.array([s.attitude.w, s.attitude.x, s.attitude.y, s.attitude.z])
        rot, rates = _rotation(q), _xyz(s.angular_velocity_rps)
        arm = rot @ self.ground_m
        return BodyState(self.ticks * self.control_dt_s, _xyz(s.position_m) + arm,
                         _xyz(s.velocity_mps) + np.cross(rot @ rates, arm), q, rates, False, float("inf"))

    def centre_of_mass(self) -> np.ndarray:
        return _xyz(self._raw().position_m)

    def centre_velocity(self) -> np.ndarray:
        return _xyz(self._raw().velocity_mps)

    def live_thrusters(self, failed: frozenset = frozenset()) -> Any:
        out = self._raw().thrusters
        for name in SLOTS:
            getattr(out, name).healthy = name not in failed
        return out

    def composite_inertia(self) -> np.ndarray:
        j = self._raw().inertia_kgm2
        return np.array([[j.xx, j.xy, j.xz], [j.xy, j.yy, j.yz], [j.xz, j.yz, j.zz]])

    def thrust_torque(self) -> np.ndarray:
        s = self._raw()
        return sum((np.cross(_xyz(getattr(s.thrusters, n).lever_m), _xyz(getattr(s.thrusters, n).measured_thrust_n))
                    for n in SLOTS), np.zeros(3))

    def stance_params(self) -> None:
        """One rigid body: no ankles to stand on."""

    def step_thrusters(self, applied: Any, fault_mask: int = 0) -> BodyState:
        """Its thrusters never break, and a masked slot's setpoint is zero: closing its valve would change nothing."""
        self.plant.step(applied)
        self.ticks += 1
        return self.state()
