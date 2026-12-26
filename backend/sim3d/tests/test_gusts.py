"""Step 4e (docs/specs/step4_mujoco_flight.md §7.4, group 4): the articulated suit holds a hover through gusts on the
LIVE path, thrusters lagged. One flight per centre of pressure and drag coefficient takes every direction and profile in
turn, each from its own settled hover: the altitude hold's integral remembers a disturbance for about 10 s (its slow
pole), so a new pilot takes over in between. Bounds: config/flight_tests.yaml gust."""
from __future__ import annotations

import copy
import math
from dataclasses import dataclass

import numpy as np
import pytest

from backend.flight_tests import load_flight_tests
from backend.safety.limiter import Limit, Mode
from backend.sim3d.loop import LiveLoop, arm_live
from backend.sim3d.pilot import GoalKind, GoalRequest, Pilot
from backend.sim3d.wind import Gust
from backend.sim3d.world import SuitWorld
from backend.stream.config import load_stream_config

GATE = load_flight_tests()["gust"]
QUARTER = math.sqrt(0.5)
DIRECTIONS = {"front": (0.0, 0.0, 1.0), "side": (1.0, 0.0, 0.0), "quartering": (QUARTER, 0.0, QUARTER)}
PROFILES = {"step": 0.0, "1-cosine": GATE["rise_s"]}


@dataclass
class Worst:
    tilt_rad: float = 0.0
    drift_m: float = 0.0
    left_m: float = 0.0        # the furthest from the hover point once recover_s has run
    limits: frozenset = frozenset()


def variant(spec: dict, moved: float, high_drag: bool) -> dict:
    """The spec with its centre of pressure moved up by `moved` times its uncertainty, and perhaps the higher drag
    coefficient."""
    changed = copy.deepcopy(spec)
    block = changed["aerodynamics"]["bluff_body"]
    for view in ("front", "side"):     # from above, height is not seen
        across, height = block["centre_of_pressure_m"][view]
        block["centre_of_pressure_m"][view] = [across, height + moved * block["cop_uncertainty_m"]]
    if high_drag:
        block["drag_coefficient"] = GATE["high_drag_coefficient"]
    return changed


class Hover:
    def __init__(self, spec: dict, envelope: dict):
        self.world = SuitWorld(spec)
        start = self.world.reset([0.0, GATE["altitude_m"], 0.0])
        self.loop = LiveLoop(self.world, arm_live(self.world, envelope))
        self.pilot, self._new_pilot = None, lambda: Pilot(spec, envelope, load_stream_config()["pilot"])
        self.home = start.position_m
        self.settle()     # catches the fall from a thrust-off start
        self.settle()

    def settle(self) -> None:
        """A new pilot, told to hold the hover point, given settle_s to do it."""
        self.pilot = self._new_pilot()
        self.pilot.set_goal(GoalRequest(GoalKind.WAYPOINT, position_m=tuple(self.home)), self.world.state())
        self.fly(GATE["settle_s"])

    def off_m(self) -> float:
        return float(np.linalg.norm(self.world.state().position_m - self.home))

    def fly(self, seconds: float, worst: Worst | None = None) -> None:
        for _ in range(round(seconds / self.world.control_dt_s)):
            tick = self.loop.tick(self.pilot.thrust(self.world.state(), self.world.control_dt_s))
            if worst is not None:
                worst.tilt_rad = max(worst.tilt_rad, 2.0 * math.acos(min(1.0, abs(tick.state.attitude[0]))))
                worst.drift_m = max(worst.drift_m, float(np.linalg.norm(tick.state.position_m - self.home)))
                worst.limits |= frozenset(tick.status.limits)
                assert tick.status.mode == Mode.MODE_NOMINAL and not tick.state.on_ground

    def gust(self, direction: tuple, rise_s: float) -> Worst:
        self.settle()
        assert self.off_m() <= GATE["start_within_m"]
        worst = Worst()
        self.world.wind = Gust(GATE["peak_mps"] * np.array(direction), float(self.world.data.time), rise_s, GATE["hold_s"])
        self.fly(2.0 * rise_s + GATE["hold_s"] + GATE["recover_s"], worst)
        worst.left_m = self.off_m()
        return worst


@pytest.mark.parametrize("high_drag", [False, True], ids=["nominal drag", "high drag"])
# The measured centre lies below the centre of mass, so lowering it is what lengthens the gust's lever.
@pytest.mark.parametrize("moved", [0.0, 1.0, -1.0], ids=["nominal CoP", "raised CoP", "lowered CoP"])
def test_the_hover_holds_through_every_gust(spec, envelope, moved, high_drag):
    hover, wrong = Hover(variant(spec, moved, high_drag), envelope), []
    for profile, rise_s in PROFILES.items():
        for name, axis in DIRECTIONS.items():
            for sign in (1.0, -1.0):
                worst = hover.gust(tuple(sign * a for a in axis), rise_s)
                line = (f"{profile:8s} {name:10s} {sign:+.0f}: tilt {worst.tilt_rad:.4f} rad, drift {worst.drift_m:.3f} m, "
                        f"left {worst.left_m:.4f} m, limits {[x.name for x in worst.limits]}")
                print(line)     # pytest -rP shows the table
                if not (worst.tilt_rad <= GATE["max_attitude_error_rad"] and worst.drift_m <= GATE["max_drift_m"]
                        and worst.left_m <= GATE["recovered_m"]
                        and not worst.limits & {Limit.LIMIT_STATE_INVALID, Limit.LIMIT_ALLOCATION}):
                    wrong.append(line)
    assert not wrong, "\n".join(wrong)
