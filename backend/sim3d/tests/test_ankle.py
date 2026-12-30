"""The ankle, held at rest by the suit itself (docs/specs/standing_balance.md B1, B2): in the air and through a landing it
stays as good as rigid, both sides alike, and past its largest torque it gives."""
from __future__ import annotations

import copy

import mujoco
import numpy as np
import pytest

from backend import skeleton
from backend.flight_tests import load_flight_tests
from backend.sim3d.loop import ClosedLoop, LiveLoop, arm, arm_live, land
from backend.sim3d.world import SuitWorld

ANKLES = ("boot_l_x", "boot_r_x")
GATE = load_flight_tests()["ankle_hold"]
LAST_TICKS = 100     # the end of a landing: one second


def _hold(spec: dict) -> skeleton.Hold:
    return next(s.hold for s in skeleton.segments(spec) if s.name == "boot_l")


def _torque(world: SuitWorld) -> float:
    return max(abs(float(world.data.actuator(j).force[0])) for j in ANKLES)


def _bend(world: SuitWorld) -> float:
    return max(abs(world.hinge_angles()[j]) for j in ANKLES)


def test_the_ankles_stay_as_good_as_rigid_from_the_air_to_the_floor(spec, envelope, capsys):
    """A silent landing on the thrusters: every tick's bend and holding torque, the balance left out (test_standing_balance flies that)."""
    world = SuitWorld(spec)
    world.reset([0.0, GATE["altitude_m"], 0.0])
    loop, bend, torque, landed = LiveLoop(world, arm_live(world, envelope)), 0.0, 0.0, False
    loop.balance = None
    for _ in range(round(GATE["seconds"] / world.control_dt_s)):
        landed = loop.tick(None).state.on_ground or landed
        bend, torque = max(bend, _bend(world)), max(torque, _torque(world))
    with capsys.disabled():
        print(f"\nankle through a silent landing: bend {bend:.5f} rad, holding torque {torque:.0f} N m")
    assert landed and torque < _hold(spec).max_torque_nm
    assert bend <= GATE["max_bend_rad"]


@pytest.mark.parametrize("damping", [1.0, GATE["damping_margin"]], ids=["as set", "with margin"])
def test_a_held_ankle_does_not_buzz_on_the_floor(spec, envelope, damping):
    """A hold too stiff for its damping shakes the boot off the floor by a tenth of a millimetre, for ever."""
    softer = copy.deepcopy(spec)
    boot = next(r for r in softer["skeleton"]["segments"] if r["name"] == "boot_l")
    boot["hold"]["damping_nms_per_rad"] *= damping
    world = SuitWorld(softer)
    world.reset([0.0, GATE["altitude_m"], 0.0])
    ticks = land(ClosedLoop(world, arm(world, envelope)), lambda *_: None, GATE["seconds"], GATE["settle_s"])
    ground = [t.state.on_ground for t in ticks]
    assert all(ground[ground.index(True):])
    assert max(float(np.linalg.norm(t.state.velocity_mps)) for t in ticks[-LAST_TICKS:]) <= GATE["rest_speed_m_s"]


def test_both_ankles_hold_alike(spec):
    found = {s.name: s for s in skeleton.segments(spec)}
    assert found["boot_l"].hold == found["boot_r"].hold and found["boot_l"].limits_rad == found["boot_r"].limits_rad


def test_the_hold_gives_past_its_largest_torque(spec):
    """Turned to its stop against its hold, the ankle takes the largest torque and no more: a brake that slips."""
    world, boot = SuitWorld(spec), next(s for s in skeleton.segments(spec) if s.name == "boot_l")
    world.reset([0.0, GATE["altitude_m"], 0.0])
    world.data.joint("boot_l_x").qpos[0] = boot.limits_rad[0][1]
    mujoco.mj_forward(world.model, world.data)
    assert _torque(world) == pytest.approx(boot.hold.max_torque_nm)
