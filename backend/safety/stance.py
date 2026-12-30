"""
stance.py -- Python binding for the native standing balance (native/include/exosuit/stance_balance.hpp).

It runs in the same control tick as the limiter, after evaluate(): given the state, the limiter's answer and the stance
measured with them, it says whether the ankles are locked at an angle or released with a torque. It is armed with the very
envelope and vehicle the limiter was (docs/specs/standing_balance.md).
"""
from __future__ import annotations

import ctypes
from typing import Any, Mapping

from .abi import STRUCTS, field_name
from .envelope import EnvelopeError
from .limiter import STATUS_OK, STATUS_REFUSED, EnvelopeFault, NativeLibraryError, SafetyLimiter, SafetyStatus, _refusal

FAULT_STANCE = 7


def _stance_refusal(fault: EnvelopeFault) -> Exception:
    if fault.message == FAULT_STANCE:
        return EnvelopeError(f"the standing balance refused to arm: StanceParams.{field_name('StanceParams', fault.field)} "
                             "leaves the suit nothing to stand on")
    return _refusal(fault)


class StanceBalance:
    """One armed balance. Arming fails closed with EnvelopeError naming the field."""

    def __init__(self, limiter: SafetyLimiter, params: Mapping[str, float], control_dt_s: float):
        self._lib, self._handle, fault = limiter.library, ctypes.c_void_p(), EnvelopeFault()
        status = self._lib.exosuit_stance_create(
            ctypes.byref(STRUCTS["SafetyEnvelope"](**limiter.envelope)),
            ctypes.byref(STRUCTS["VehicleParams"](**{k: float(v) for k, v in limiter.vehicle.items()})),
            ctypes.byref(STRUCTS["StanceParams"](**{k: float(v) for k, v in params.items()})), float(control_dt_s),
            ctypes.byref(self._handle), ctypes.byref(fault))
        if status == STATUS_REFUSED:
            raise _stance_refusal(fault)
        if status != STATUS_OK:
            raise NativeLibraryError(f"exosuit_stance_create failed with status {status}")

    def step(self, state: ctypes.Structure, status: SafetyStatus, measured: ctypes.Structure, now_ns: int) -> Any:
        """This tick's StanceCommand."""
        out = STRUCTS["StanceCommand"]()
        code = self._lib.exosuit_stance_step(self._handle, ctypes.byref(state), ctypes.byref(status.native),
                                             ctypes.byref(measured), int(now_ns), ctypes.byref(out))
        if code != STATUS_OK:
            raise NativeLibraryError(f"exosuit_stance_step failed with status {code}")
        return out

    def __del__(self) -> None:
        if getattr(self, "_handle", None):
            self._lib.exosuit_stance_destroy(self._handle)
            self._handle = ctypes.c_void_p()
