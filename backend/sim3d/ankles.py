"""
ankles.py -- the ankles the suit holds and drives itself (docs/specs/standing_balance.md): what the balance reads of them, and
its command flown by each ankle's own actuator.

Locked, the actuator is the compiled model's: a stiff hold at an angle, and that is also what no command at all gives.
Released, it makes the torque it is told less its gear's drag, the two together within the drive's most (or, while the lock
hands its torque over, within what the lock still carries).
"""
from __future__ import annotations

from typing import Any, Mapping, Optional

import mujoco
import numpy as np

from .. import skeleton
from ..safety.abi import STRUCTS
from ..safety.allocator import vector3
from .frames import from_mujoco
from .model import SUIT_BODY, body_name

SIDES = {"ankle_l": "boot_l", "ankle_r": "boot_r"}     # StanceState's and StanceCommand's fields: the segment each one turns
FORE = 2                                               # the suit frame's front, z


class Ankles:
    def __init__(self, model: mujoco.MjModel, spec: Mapping[str, Any]):
        """`fitted` is False where there is nothing to drive: the parity gate's locked model, or a spec without a drive."""
        self._model, self._found = model, {s.name: s for s in skeleton.segments(spec)}
        self._servo = {side: mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, f"{name}_x") for side, name in SIDES.items()}
        self.fitted = all(a >= 0 for a in self._servo.values()) and all(self._found[n].drive for n in SIDES.values())
        self._root = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, SUIT_BODY)
        self.released = False
        self.target = {a: 0.0 for a in self._servo.values()} if self.fitted else {}   # by actuator, at the tick's end: rad or N m
        self.lock()                     # another world may have left this model's ankles released

    def params(self, centre_ahead_m: float) -> dict[str, float]:
        """StanceParams: the drive as the spec has it, the centre as weighed."""
        segment = self._found[SIDES["ankle_l"]]
        low, high = segment.limits_rad[0]
        return {"centre_ahead_m": centre_ahead_m, "max_torque_nm": segment.drive.max_torque_nm, "max_lock_torque_nm": segment.hold.max_torque_nm,
                "min_angle_rad": low, "max_angle_rad": high}

    def rest_centre_ahead_m(self) -> float:
        """The compiled body's centre of mass ahead of its ankles, at the rest pose."""
        rest = mujoco.MjData(self._model)
        mujoco.mj_forward(self._model, rest)
        return float(from_mujoco(rest.subtree_com[self._root] - rest.xpos[self._body("ankle_l")])[FORE])

    def measured(self, data: mujoco.MjData, centre_m: np.ndarray, velocity_mps: np.ndarray) -> Any:
        """This tick's StanceState, with the centre of mass where the weigh-in places it."""
        return STRUCTS["StanceState"](centre_of_mass_m=vector3(centre_m), centre_velocity_mps=vector3(velocity_mps),
                                      **{side: self._ankle(data, side) for side in SIDES})

    def command(self, data: mujoco.MjData, told: Optional[Any]) -> None:
        """Fly this StanceCommand over the next tick; None (no power, no computer) locks each ankle where it is."""
        released = told is not None and bool(told.released)
        for side, servo in self._servo.items():
            if told is None:
                self.target[servo] = self._angle(data, side)
            else:
                self.target[servo] = getattr(told, side).torque_nm if released else getattr(told, side).angle_rad
            if released != self.released:   # the target means something else now: start from where the drive stands
                data.ctrl[servo] = float(data.actuator_force[servo]) if released else self._angle(data, side)
            self._set(side, released)
        self.released = released

    def lock(self) -> None:
        """As compiled: held at rest."""
        self.released, self.target = False, dict.fromkeys(self.target, 0.0)
        for side in SIDES if self.fitted else ():
            self._set(side, False)

    def _set(self, side: str, released: bool) -> None:
        m, a, segment = self._model, self._servo[side], self._found[SIDES[side]]
        hold, drive = segment.hold, segment.drive
        most = max(drive.max_torque_nm, abs(self.target[a])) if released else hold.max_torque_nm
        m.actuator_gainprm[a, 0] = 1.0 if released else hold.stiffness_nm_per_rad
        m.actuator_biasprm[a, 1] = 0.0 if released else -hold.stiffness_nm_per_rad
        m.actuator_biasprm[a, 2] = -(drive.damping_nms_per_rad if released else hold.damping_nms_per_rad)
        m.actuator_forcerange[a] = (-most, most)

    def _body(self, side: str) -> int:
        return mujoco.mj_name2id(self._model, mujoco.mjtObj.mjOBJ_BODY, body_name(self._found[SIDES[side]]))

    def _angle(self, data: mujoco.MjData, side: str) -> float:
        return float(data.joint(f"{SIDES[side]}_x").qpos[0])

    def _ankle(self, data: mujoco.MjData, side: str) -> Any:
        body = self._body(side)
        fore = data.xmat[body].reshape(3, 3) @ np.array([0.0, 1.0, 0.0])   # MuJoCo's y is the suit's back: it rises as the toes drop
        return STRUCTS["AnkleState"](position_m=vector3(from_mujoco(data.xpos[body])), angle_rad=self._angle(data, side),
                                     sole_pitch_rad=float(np.arcsin(np.clip(fore[2], -1.0, 1.0))),
                                     torque_nm=float(data.actuator_force[self._servo[side]]))
