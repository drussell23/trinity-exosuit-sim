"""Step 5c (docs/specs/step5_thruster_faults.md §11): on the floor, balancing adds no lift, so a landing near hover thrust does
not hop; leaning and faulted touchdowns still settle upright, and a takeoff is not held down. Bounds:
config/flight_tests.yaml touchdowns."""
from __future__ import annotations

import math
from typing import Optional

import mujoco
import numpy as np
import pytest

from backend.flight_tests import load_flight_tests
from backend.safety.envelope import load_envelope
from backend.safety.limiter import Mode
from backend.sim3d.actuators import Fault, FaultKind
from backend.sim3d.frames import quaternion_to_mujoco
from backend.sim3d.loop import LiveLoop, Tick, arm_live
from backend.sim3d.world import BodyState, SuitWorld
from backend.suit_spec import load_suit_spec

GATE, SPEC = load_flight_tests()["touchdowns"], load_suit_spec()
HOP, WEIGHT = GATE["hop"], SPEC["mass_kg"] * SPEC["gravity_m_s2"]
FORE_AFT, SIDE = GATE["fore_aft_lean_rad"], GATE["side_lean_rad"]
LEANS = {"forward": (FORE_AFT, 0.0), "back": (-FORE_AFT, 0.0), "left": (0.0, SIDE), "right": (0.0, -SIDE)}  # about x, z
UPRIGHT_RAD, STILL_M_S = math.radians(1.0), 0.02


def lean_of(state: BodyState) -> float:
    _, x, _, z = state.attitude
    return math.acos(max(-1.0, min(1.0, 1.0 - 2.0 * (x * x + z * z))))


class Lander:
    """A suit hovering with its thrusters warm, then set down close over the floor."""

    def __init__(self, failed: Optional[str] = None, **envelope):
        self.world = SuitWorld(SPEC)
        self.world.reset([0.0, GATE["hover_altitude_m"], 0.0])
        self.loop = LiveLoop(self.world, arm_live(self.world, {**load_envelope(), **envelope}))
        if failed:
            self.world.thrusters.break_thruster(failed, Fault(FaultKind.DEAD))
        self.fly(1.0, GATE["settle_s"])

    def fly(self, fraction: float, seconds: float) -> list[Tick]:
        return [self.loop.tick(np.array([0.0, fraction * WEIGHT, 0.0])) for _ in range(round(seconds / self.world.control_dt_s))]

    def place(self, sink_m_s: float, gap_m: Optional[float] = None, altitude_m: Optional[float] = None,
              lean: tuple[float, float] = (0.0, 0.0)) -> None:
        """Leaning about (x, z), either its nearest geom `gap_m` over the floor or its soles at `altitude_m`."""
        data, angle = self.world.data, math.hypot(*lean)
        turn = math.sin(angle / 2.0) / angle if angle else 0.0
        data.qpos[3:7] = quaternion_to_mujoco([math.cos(angle / 2.0), lean[0] * turn, 0.0, lean[1] * turn])
        data.qvel[:] = 0.0
        data.qvel[2] = -sink_m_s
        mujoco.mj_forward(self.world.model, data)
        state = self.world.state()
        data.qpos[2] += gap_m - state.floor_gap_m if gap_m is not None else altitude_m - state.position_m[1]
        mujoco.mj_forward(self.world.model, data)


def after_contact(ticks: list[Tick]) -> list[Tick]:
    return ticks[[t.state.on_ground for t in ticks].index(True):]


@pytest.mark.parametrize("failed", [None, "boot_l", "palm_l"])
@pytest.mark.parametrize("fraction", GATE["hover_fractions"])
@pytest.mark.parametrize("lean", LEANS)
def test_a_leaning_touchdown_settles_upright(lean, fraction, failed):
    lander = Lander(failed)
    lander.place(GATE["sink_m_s"], gap_m=GATE["gap_m"], lean=LEANS[lean])
    landed = after_contact(lander.fly(fraction, GATE["after_s"]))
    end = landed[-1].state
    assert lean_of(end) <= UPRIGHT_RAD and np.abs(end.velocity_mps).max() <= STILL_M_S and end.on_ground
    clear = [t.state.floor_gap_m for t in landed if not t.state.on_ground]
    assert len(clear) <= GATE["max_rock_ticks"] and max(clear, default=0.0) <= GATE["max_rock_gap_m"]


@pytest.mark.parametrize("fraction", HOP["hover_fractions"])
@pytest.mark.parametrize("start_m", HOP["starts_m"])
def test_a_landing_near_hover_thrust_does_not_hop(start_m, fraction):
    """Without the lift limit one of these eight buys balance with 400 N of lift on contact, and leaves the floor. The healthy
    floor plan alone, so each touches down as fast as it was set to."""
    lander = Lander(max_thrust_slew_n_per_s=HOP["slew_n_per_s"], floor_barrier_single_fault_tolerant=False)
    lander.place(HOP["sink_m_s"], altitude_m=start_m)
    landed = after_contact(lander.fly(fraction, GATE["after_s"]))
    assert all(t.state.on_ground for t in landed)


def check_takeoff(lander: Lander, fraction: float) -> None:
    start = lander.world.state().position_m[1]
    ticks = lander.fly(fraction, GATE["takeoff_s"])
    assert ticks[-1].state.position_m[1] - start >= GATE["min_climb_m"] and not ticks[-1].state.on_ground
    assert max(lean_of(t.state) for t in ticks) <= GATE["max_takeoff_lean_rad"]
    assert all(t.status.mode == Mode.MODE_NOMINAL for t in ticks)


@pytest.mark.parametrize("fraction", GATE["takeoff_fractions"])
def test_a_takeoff_leaves_the_floor(fraction):
    lander = Lander()
    lander.place(GATE["sink_m_s"], gap_m=GATE["gap_m"])
    lander.fly(0.0, GATE["after_s"])
    assert lander.world.state().on_ground
    check_takeoff(lander, fraction)


@pytest.mark.parametrize("fraction", GATE["takeoff_fractions"])
def test_a_touch_and_go_leaves_the_floor(fraction):
    """Climbing again from the tick after contact, before ground idle has taken over."""
    lander = Lander()
    lander.place(GATE["sink_m_s"], gap_m=GATE["gap_m"])
    while not lander.world.state().on_ground:
        lander.fly(0.995, lander.world.control_dt_s)
    check_takeoff(lander, fraction)
