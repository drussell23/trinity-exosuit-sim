"""The open-loop limb feedforward (docs/specs/step4_mujoco_flight.md §6.1): zero at rest, right in sign and frame
against MuJoCo's own angular momentum, continuous where a movement starts and stops growing, and blind to what the
flying suit's limbs and thrusters really do."""
from __future__ import annotations

import mujoco
import numpy as np
import pytest

from backend.sim3d.feedforward import LimbMovement, PlannedLimbTorque, to_world
from backend.sim3d.frames import from_mujoco, quaternion_to_mujoco
from backend.sim3d.loop import LiveLoop, arm_live
from backend.sim3d.poses import schedule
from backend.sim3d.world import SuitWorld
from backend.stream.config import POSES, load_stream_config

SHIPPED = load_stream_config()["pilot"]["poses"]
LEANING = np.array([0.88, 0.17, 0.36, -0.21]) / np.linalg.norm([0.88, 0.17, 0.36, -0.21])   # pitched, rolled, turned


def _momentum(world: SuitWorld, attitude: np.ndarray, planned: dict) -> np.ndarray:
    """MuJoCo's angular momentum about the whole suit's centre of mass, world, Y-up: torso still at `attitude`."""
    m, d = world.model, world.data
    d.qpos[:], d.qvel[:] = m.qpos0, 0.0
    d.qpos[3:7] = quaternion_to_mujoco(attitude)
    for joint, p in planned.items():
        d.joint(joint).qpos[0], d.joint(joint).qvel[0] = p.angle_rad, p.rate_rad_s
    mujoco.mj_forward(m, d)
    mujoco.mj_subtreeVel(m, d)
    return from_mujoco(d.subtree_angmom[world.body_id])


def test_at_rest_it_is_zero(world, spec):
    torque = PlannedLimbTorque(world.model, spec)
    assert np.abs(torque({})).max() < 1e-12
    movement = LimbMovement(world.model, spec, SHIPPED["legs_tucked"])
    assert np.abs(movement.torque(0.0)).max() < 1e-12
    assert np.abs(movement.torque(SHIPPED["legs_tucked"]["ramp_in_s"] + 5.0)).max() < 1e-12   # tucked and still


@pytest.mark.parametrize("attitude", [np.array([1.0, 0.0, 0.0, 0.0]), LEANING], ids=["upright", "leaning"])
@pytest.mark.parametrize("name", POSES)
def test_it_is_the_rate_of_change_of_mujocos_angular_momentum(world, spec, name, attitude):
    at, torque, h = schedule(SHIPPED[name], spec), PlannedLimbTorque(world.model, spec), 1e-4
    for t in (0.6, 1.3, 2.4):
        rate = (_momentum(world, attitude, at(t + h)) - _momentum(world, attitude, at(t - h))) / (2.0 * h)
        assert np.allclose(to_world(attitude, torque(at(t))), rate, atol=1e-5)


@pytest.mark.parametrize("name", POSES)
def test_it_does_not_jump_where_the_movement_starts_or_stops_growing(world, spec, name):
    movement = LimbMovement(world.model, spec, SHIPPED[name])
    lag = PlannedLimbTorque(world.model, spec).lag_s
    for edge in (lag, SHIPPED[name]["ramp_in_s"] + lag):
        assert np.abs(movement.torque(edge + 1e-6) - movement.torque(edge - 1e-6)).max() < 1e-4


def test_the_flying_limbs_and_thrust_cannot_reach_it(world, spec, envelope):
    """The same time and attitude give the same bits whatever the limbs and thrusters are doing."""
    world.reset([0.0, 10.0, 0.0])
    loop = LiveLoop(world, arm_live(world, envelope))
    loop.move(LimbMovement(world.model, spec, SHIPPED["arm_swing_opposed"]))
    loop.ticks = 250
    sent = []
    for bend, thrust in ((0.0, 0.0), (0.15, 300.0)):
        world.data.qpos[7:], world.data.qvel[6:] = bend, 3.0 * bend
        mujoco.mj_forward(world.model, world.data)
        world.thrusters.reset(world.data, np.tile([0.0, thrust, 0.0], (4, 1)))
        f = loop._native_state(world.state(), 2.5).limb_torque_feedforward_nm
        sent.append((f.x, f.y, f.z))
    assert sent[0] == sent[1] and abs(sent[0][1]) > 0.1


def test_with_no_movement_none_is_sent(world, envelope):
    world.reset([0.0, 10.0, 0.0])
    f = LiveLoop(world, arm_live(world, envelope))._native_state(world.state(), 0.0).limb_torque_feedforward_nm
    assert (f.x, f.y, f.z) == (0.0, 0.0, 0.0)
