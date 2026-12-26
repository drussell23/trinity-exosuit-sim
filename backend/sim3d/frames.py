"""
frames.py -- the one boundary between this repo's Y-up world and MuJoCo's Z-up world.

The change of frame is the proper rotation R, +90 degrees about x: it takes this
repo's up axis (y) to MuJoCo's (z), and z to -y. Vectors map by R; attitudes by
conjugation, q_mj = r q r*, which also maps the body frame by R, so body rates
map like any other vector. Nothing else in the repo converts frames.
"""
from __future__ import annotations

import math
from typing import Sequence

import numpy as np

_HALF = math.sqrt(0.5)
_R = np.array([_HALF, _HALF, 0.0, 0.0])         # +90 degrees about x, (w, x, y, z)
_R_INVERSE = np.array([_HALF, -_HALF, 0.0, 0.0])


def to_mujoco(vector: Sequence[float]) -> np.ndarray:
    x, y, z = (float(v) for v in vector)
    return np.array([x, -z, y])


def from_mujoco(vector: Sequence[float]) -> np.ndarray:
    x, y, z = (float(v) for v in vector)
    return np.array([x, z, -y])


# The way the suit faces. The drawn suit is modelled facing -Y in its Z-up frame
# (assets/exosuit/geometry.py: angle 0 is the front), and the MuJoCo body carries
# that frame unrotated, so in this repo's Y-up body frame the suit faces +Z.
MODEL_FRONT = (0.0, -1.0, 0.0)
BODY_FRONT = tuple(float(v) for v in from_mujoco(MODEL_FRONT))


def _multiply(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Hamilton product of quaternions (w, x, y, z)."""
    aw, ax, ay, az = a
    bw, bx, by, bz = b
    return np.array([aw * bw - ax * bx - ay * by - az * bz,
                     aw * bx + ax * bw + ay * bz - az * by,
                     aw * by - ax * bz + ay * bw + az * bx,
                     aw * bz + ax * by - ay * bx + az * bw])


def quaternion_to_mujoco(q: Sequence[float]) -> np.ndarray:
    return _multiply(_multiply(_R, np.asarray(q, float)), _R_INVERSE)


def quaternion_from_mujoco(q: Sequence[float]) -> np.ndarray:
    return _multiply(_multiply(_R_INVERSE, np.asarray(q, float)), _R)
