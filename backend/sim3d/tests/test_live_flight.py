"""Step 4b (docs/specs/step4_mujoco_flight.md §5.1): the articulated, servoed suit flies the LIVE path, the limiter
reading its live levers, axes, measured thrust and inertia, the thrusters lagged and gimballed (or ideal) at their
exits. Bounds from config/flight_tests.yaml."""
from __future__ import annotations

import math

import numpy as np
import pytest

from backend.flight_tests import load_flight_tests
from backend.safety.limiter import Limit, Mode
from backend.sim3d.loop import LiveLoop, arm_live
from backend.sim3d.parity import vehicle_params
from backend.sim3d.world import SuitWorld

HOVER = load_flight_tests()["live_hover"]


@pytest.mark.parametrize("ideal", [True, False], ids=["ideal", "lagged"])
def test_the_articulated_suit_hovers_on_the_live_path(spec, envelope, ideal):
    world = SuitWorld(spec, ideal_actuators=ideal)
    world.reset([0.0, HOVER["altitude_m"], 0.0])
    loop, vehicle = LiveLoop(world, arm_live(world, envelope)), vehicle_params(world.model)
    for _ in range(round(HOVER["seconds"] / world.control_dt_s)):
        s = world.state()
        p, v = s.position_m, s.velocity_mps
        across = [float(np.clip(-0.5 * p[i] - 1.2 * v[i], -2.0, 2.0)) for i in (0, 2)]
        up = vehicle["gravity_m_s2"] + (HOVER["altitude_m"] - p[1]) - 2.0 * v[1]
        tick = loop.tick(np.array([across[0], up, across[1]]) * vehicle["mass_kg"])
        assert tick.status.mode == Mode.MODE_NOMINAL
    final = world.state()
    tilt = 2.0 * math.acos(min(1.0, abs(float(final.attitude[0]))))
    assert abs(final.position_m[1] - HOVER["altitude_m"]) < HOVER["altitude_tolerance_m"] and tilt < HOVER["tilt_rad"]


def test_an_inertia_no_body_can_have_refuses_thrust(spec, envelope, monkeypatch):
    """§8, group 3: not positive definite, in flight, with every thruster burning."""
    world = SuitWorld(spec)
    world.reset([0.0, HOVER["altitude_m"], 0.0])
    loop, weight = LiveLoop(world, arm_live(world, envelope)), spec["mass_kg"] * spec["gravity_m_s2"]
    up = np.array([0.0, weight, 0.0])
    flying = [loop.tick(up) for _ in range(round(1.0 / world.control_dt_s))][-1].status
    assert flying.mode == Mode.MODE_NOMINAL and flying.thrust_n[1] > 0.5 * weight
    good = world.composite_inertia()
    monkeypatch.setattr(world, "composite_inertia", lambda: good - 2.0 * np.linalg.eigvalsh(good)[0] * np.eye(3))
    refused = loop.tick(up).status
    assert refused.mode == Mode.MODE_STOPPED and Limit.LIMIT_STATE_INVALID in refused.limits
    assert np.all(np.asarray(refused.thrust_n) == 0.0)
    monkeypatch.undo()
    assert loop.tick(up).status.mode == Mode.MODE_STOPPED     # latched: a good reading does not restart it
