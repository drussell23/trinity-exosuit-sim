"""
feedforward.py -- the torque the pilot's planned limb movement needs (docs/specs/step4_mujoco_flight.md §6.1).

Strictly open loop: the rate of change of the limbs' angular momentum about the whole body's centre of mass, from
the planned movement alone (poses.Reference: angle, rate, acceleration) with the torso held still. It keeps its
own model and data and never sees the flying ones, so neither a limb bending under thrust nor the thrust itself
can reach it. The first design did read them, and fed the limbs' flex back at a loop gain of one (§6.1).
"""
from __future__ import annotations

import copy
from typing import Any, Mapping

import mujoco
import numpy as np

from .frames import from_mujoco
from .model import SUIT_BODY
from .poses import Reference, Schedule, schedule


class PlannedLimbTorque:
    """Planned hinge motion in, the torque it takes out: body frame, Y-up, N m."""

    def __init__(self, model: mujoco.MjModel, spec: Mapping[str, Any]):
        self._model = copy.copy(model)
        self._model.opt.disableflags |= mujoco.mjtDisableBit.mjDSBL_CONSTRAINT   # the plan alone: no floor, no stops
        self._data = mujoco.MjData(self._model)
        self._root = mujoco.mj_name2id(self._model, mujoco.mjtObj.mjOBJ_BODY, SUIT_BODY)
        servo = spec["skeleton"]["servo"]
        # A hinge servo's own first-order lag behind its target: the limb makes the planned motion this much later.
        self.lag_s = servo["damping_nms_per_rad"] / servo["stiffness_nm_per_rad"]

    def __call__(self, planned: Mapping[str, Reference]) -> np.ndarray:
        """Inverse dynamics at the torso's rest pose: the root's force F and torque T about its origin. About the
        centre of mass that is T - r x F, where gravity and the root's own acceleration drop out."""
        m, d = self._model, self._data
        d.qpos[:], d.qvel[:], d.qacc[:] = m.qpos0, 0.0, 0.0
        for joint, reference in planned.items():
            hinge = m.joint(joint)
            d.qpos[hinge.qposadr[0]], d.qvel[hinge.dofadr[0]], d.qacc[hinge.dofadr[0]] = reference
        mujoco.mj_inverse(m, d)
        lever = d.subtree_com[self._root] - d.xpos[self._root]
        return from_mujoco(d.qfrc_inverse[3:6] - np.cross(lever, d.qfrc_inverse[:3]))


class LimbMovement:
    """One pose (config/telemetry.yaml pilot.poses) for LiveLoop to fly: where the servos point, and the torque the
    limbs then take. Both are functions of the time since it began, and of nothing else."""

    def __init__(self, model: mujoco.MjModel, spec: Mapping[str, Any], pose: Mapping[str, Any]):
        self._planned: Schedule = schedule(pose, spec)
        self._limb_torque = PlannedLimbTorque(model, spec)

    def targets(self, time_s: float) -> dict[str, float]:
        return {joint: planned.angle_rad for joint, planned in self._planned(time_s).items()}

    def torque(self, time_s: float) -> np.ndarray:
        """Body frame, Y-up: what the limbs take now, their servos' lag behind the plan."""
        return self._limb_torque(self._planned(time_s - self._limb_torque.lag_s))


def to_world(attitude: np.ndarray, body: np.ndarray) -> np.ndarray:
    """A body-frame vector in the world, by the torso's attitude (w, x, y, z)."""
    turned = np.zeros(3)
    mujoco.mju_rotVecQuat(turned, np.asarray(body, float), np.asarray(attitude, float))
    return turned
