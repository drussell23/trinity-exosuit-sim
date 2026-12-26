"""
allocator.py -- Python binding for the native thrust allocator (native/include/exosuit/allocator.hpp).

The same compiled allocator the suit flies: three prioritized stages per call (attitude
torque, then vertical force, then horizontal force) over N-120's four gimballed thrusters,
and the seven authority LP pairs of docs/specs/multi_thruster_flight.md §6. Creation fails
closed with FlightControlError naming the broken setting or thruster (rule F1 included),
from native/src/envelope.cpp: no rule is repeated here.

Requests and results are the ctypes structs of backend/safety/abi.py; thruster_state() and
setpoint() build the pieces from plain numbers.
"""
from __future__ import annotations

import ctypes
from typing import Any, Mapping, Optional, Sequence

import numpy as np

from backend import skeleton
from backend.flight_control import FlightControlError, sectioned, validate_flight_control

from .abi import ENUMS, STRUCTS, field_name
from .limiter import STATUS_OK, STATUS_REFUSED, EnvelopeFault, NativeLibraryError, load_library

AllocationFlag = ENUMS["AllocationFlag"]
SLOTS = ("boot_l", "boot_r", "palm_l", "palm_r")  # Thrusters / ThrusterSetpoints field order
FAULT_FLIGHT_CONTROL, FAULT_THRUSTER, FAULT_CONTROL_PERIOD = 3, 4, 5


def vector3(values: Sequence[float]) -> ctypes.Structure:
    x, y, z = (float(v) for v in values)
    return STRUCTS["Vector3"](x, y, z)


def thruster_state(lever_m: Sequence[float], neutral_axis: Sequence[float], *, cone_half_angle_rad: float,
                   max_thrust_n: float, min_thrust_n: float, max_thrust_slew_n_per_s: float,
                   gimbal_rate_rad_s: float, time_constant_s: float, healthy: bool = True,
                   measured_thrust_n: Sequence[float] = (0.0, 0.0, 0.0)) -> ctypes.Structure:
    return STRUCTS["ThrusterState"](
        lever_m=vector3(lever_m), neutral_axis=vector3(neutral_axis), cone_half_angle_rad=float(cone_half_angle_rad),
        max_thrust_n=float(max_thrust_n), min_thrust_n=float(min_thrust_n),
        max_thrust_slew_n_per_s=float(max_thrust_slew_n_per_s), gimbal_rate_rad_s=float(gimbal_rate_rad_s),
        time_constant_s=float(time_constant_s), measured_thrust_n=vector3(measured_thrust_n), healthy=bool(healthy))


def thrusters(states: Sequence[ctypes.Structure]) -> ctypes.Structure:
    """Four ThrusterStates in slot order (boot_l, boot_r, palm_l, palm_r)."""
    return STRUCTS["Thrusters"](**dict(zip(SLOTS, states, strict=True)))


def point_mass_thrusters(spec: Mapping[str, Any]) -> ctypes.Structure:
    """N-120's thrusters as a point-mass limiter is armed with them (step 3 S1): the spec's ratings, its axes in the
    body frame, every lever zero."""
    rows = {t.name: t for t in skeleton.thrusters(spec)}
    states = []
    for name in SLOTS:
        t = rows[name]
        axis = np.asarray(t.axis, dtype=float)
        states.append(thruster_state((0.0, 0.0, 0.0), axis / np.linalg.norm(axis), cone_half_angle_rad=t.cone_half_angle_rad,
                                     max_thrust_n=t.max_thrust_n, min_thrust_n=t.min_thrust_n,
                                     max_thrust_slew_n_per_s=t.max_thrust_slew_n_per_s,
                                     gimbal_rate_rad_s=t.gimbal_rate_rad_s, time_constant_s=t.thrust_time_constant_s))
    return thrusters(states)


def setpoint(thrust_n: float, direction: Sequence[float]) -> ctypes.Structure:
    return STRUCTS["ThrusterSetpoint"](thrust_n=float(thrust_n), direction=vector3(direction))


def setpoints(values: Sequence[ctypes.Structure]) -> ctypes.Structure:
    return STRUCTS["ThrusterSetpoints"](**dict(zip(SLOTS, values, strict=True)))


def flags(mask: int) -> frozenset:
    """The AllocationFlags set in a flags_mask."""
    return frozenset(flag for flag in AllocationFlag if flag.value and mask >> flag.value & 1)


def config_struct(settings: Mapping[str, Any]) -> ctypes.Structure:
    """A FlightControlConfig from validated settings (backend.flight_control)."""
    values = validate_flight_control(sectioned(settings))
    return STRUCTS["FlightControlConfig"](**{k: vector3(v) if isinstance(v, list) else v for k, v in values.items()})


def refusal(fault: EnvelopeFault) -> FlightControlError:
    if fault.message == FAULT_THRUSTER:
        return FlightControlError(f"allocator refused: Thrusters.{SLOTS[fault.field - 1]} is not a physical thruster")
    if fault.message == FAULT_CONTROL_PERIOD:
        return FlightControlError("allocator refused: the control period must be finite and positive")
    return FlightControlError(f"allocator refused: FlightControlConfig.{field_name('FlightControlConfig', fault.field)} "
                              "is out of range, or breaks rule F1 for a thruster")


class Allocator:
    """One allocator for one control loop (a single thread). Close it, or use it as a context manager."""

    def __init__(self, settings: Mapping[str, Any], thruster_states: ctypes.Structure, control_dt_s: float,
                 library: Optional[ctypes.CDLL] = None):
        self._lib = library if library is not None else load_library()
        self._handle = ctypes.c_void_p()
        fault = EnvelopeFault()
        status = self._lib.exosuit_allocator_create(ctypes.byref(config_struct(settings)),
                                                    ctypes.byref(thruster_states), float(control_dt_s),
                                                    ctypes.byref(self._handle), ctypes.byref(fault))
        if status == STATUS_REFUSED:
            raise refusal(fault)
        if status != STATUS_OK:
            raise NativeLibraryError(f"exosuit_allocator_create failed with status {status}")

    def allocate(self, request: ctypes.Structure) -> ctypes.Structure:
        result = STRUCTS["AllocationResult"]()
        self._call("exosuit_allocator_allocate", request, result)
        return result

    def authority(self, request: ctypes.Structure) -> ctypes.Structure:
        result = STRUCTS["AuthorityResult"]()
        self._call("exosuit_allocator_authority", request, result)
        return result

    def exact_authority(self, request: ctypes.Structure) -> ctypes.Structure:
        """The authority LPs solved exactly at this pose: no certificate, no deadband (step4 §4.1)."""
        result = STRUCTS["AuthorityResult"]()
        self._call("exosuit_allocator_exact_authority", request, result)
        return result

    def _call(self, name: str, request: ctypes.Structure, result: ctypes.Structure) -> None:
        if not self._handle:
            raise NativeLibraryError("allocator used after close()")
        status = getattr(self._lib, name)(self._handle, ctypes.byref(request), ctypes.byref(result))
        if status != STATUS_OK:
            raise NativeLibraryError(f"{name} failed with status {status}")

    def close(self) -> None:
        handle = getattr(self, "_handle", None)  # None when __init__ failed before the handle existed
        if handle:
            self._lib.exosuit_allocator_destroy(handle)
            self._handle = ctypes.c_void_p()

    def __enter__(self) -> "Allocator":
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def __del__(self) -> None:
        self.close()


def check_flight_control(settings: Mapping[str, Any], thruster_states: ctypes.Structure, control_dt_s: float,
                         library: Optional[ctypes.CDLL] = None) -> None:
    """Raise FlightControlError unless an allocator could be created from these."""
    lib = library if library is not None else load_library()
    fault = EnvelopeFault()
    status = lib.exosuit_flight_control_check(ctypes.byref(config_struct(settings)), ctypes.byref(thruster_states),
                                              float(control_dt_s), ctypes.byref(fault))
    if status == STATUS_REFUSED:
        raise refusal(fault)
    if status != STATUS_OK:
        raise NativeLibraryError(f"exosuit_flight_control_check failed with status {status}")
