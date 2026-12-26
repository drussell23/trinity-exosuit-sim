"""The Y-up <-> Z-up boundary: a proper rotation, applied the same way to vectors, attitudes and body rates."""
import mujoco
import numpy as np
import pytest

from assets.exosuit.geometry import section_point
from backend.sim3d.frames import (BODY_FRONT, MODEL_FRONT, from_mujoco, quaternion_from_mujoco,
                                  quaternion_to_mujoco, to_mujoco)

RNG = np.random.default_rng(7)


def _rotate(q: np.ndarray, v: np.ndarray) -> np.ndarray:
    out = np.zeros(3)
    mujoco.mju_rotVecQuat(out, np.asarray(v, float), np.asarray(q, float))
    return out


def test_up_is_up_and_the_change_is_a_proper_rotation():
    assert np.allclose(to_mujoco([0, 1, 0]), [0, 0, 1])
    matrix = np.column_stack([to_mujoco(e) for e in np.eye(3)])
    assert np.isclose(np.linalg.det(matrix), 1.0) and np.allclose(matrix @ matrix.T, np.eye(3))


@pytest.mark.parametrize("trial", range(20))
def test_round_trips_and_rotations_agree(trial):
    v = RNG.normal(size=3)
    q = RNG.normal(size=4)
    q /= np.linalg.norm(q)
    assert np.allclose(from_mujoco(to_mujoco(v)), v)
    assert np.allclose(quaternion_from_mujoco(quaternion_to_mujoco(q)), q)
    # Rotating in this repo's frame, then converting, equals converting, then rotating in MuJoCo's.
    assert np.allclose(to_mujoco(_rotate(q, v)), _rotate(quaternion_to_mujoco(q), to_mujoco(v)))


def test_the_suit_faces_where_its_geometry_is_drawn():
    """Angle 0 of every drawn section is MODEL_FRONT; in the Y-up body frame that is level, at right angles to up."""
    x, y = section_point((0.2, 0.1, 0.1, 0.0, 0.0, 2.0), 0.0)
    assert np.allclose(np.array([x, y]) / np.hypot(x, y), MODEL_FRONT[:2]) and MODEL_FRONT[2] == 0.0
    assert np.allclose(BODY_FRONT, [0.0, 0.0, 1.0]) and np.isclose(np.dot(BODY_FRONT, [0, 1, 0]), 0.0)
