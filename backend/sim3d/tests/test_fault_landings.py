"""Step 5c (docs/specs/step5_thruster_faults.md §11): until a thruster fails, the floor barrier brakes early enough that losing a
boot at any height is still a landing. Falls asked for no thrust, noise on, at each mass and with the arms still or
swinging. Bounds: config/flight_tests.yaml fault_landings."""
from __future__ import annotations

import copy
from typing import Optional

import numpy as np
import pytest

from backend.flight_tests import load_flight_tests
from backend.safety.envelope import load_envelope
from backend.sim3d.actuators import Fault, FaultKind, Imperfections
from backend.sim3d.feedforward import LimbMovement
from backend.sim3d.loop import LiveLoop, arm_live
from backend.sim3d.pilot import GoalKind, GoalRequest, Pilot
from backend.sim3d.world import SuitWorld
from backend.stream.config import load_stream_config
from backend.suit_spec import load_suit_spec

GATE, NOISE = load_flight_tests()["fault_landings"], load_flight_tests()["thruster_faults"]
PILOT = load_stream_config()["pilot"]
MASSES, HEIGHTS = GATE["masses_kg"], GATE["heights_m"]
POSES = [None, "arm_swing", "arm_swing_opposed"]


def _scaled(node, share: float) -> None:
    for key, value in node.items() if isinstance(node, dict) else enumerate(node) if isinstance(node, list) else ():
        if key == "mass_kg":
            node[key] = value * share
        else:
            _scaled(value, share)


def suit_of(mass_kg: float) -> dict:
    """The suit with every part's mass scaled to make `mass_kg`."""
    spec = copy.deepcopy(load_suit_spec())
    _scaled(spec, mass_kg / spec["mass_kg"])
    return spec


class Descent:
    def __init__(self, mass_kg: float, start_m: float, **envelope):
        spec, bounds = suit_of(mass_kg), {**load_envelope(), **envelope}
        self.world = SuitWorld(spec, imperfections=Imperfections(NOISE["noise_n"], int(NOISE["seed"]), 1.0))
        self.world.reset([0.0, start_m, 0.0])
        self.loop, self.dt = LiveLoop(self.world, arm_live(self.world, bounds)), self.world.control_dt_s
        self.pilot = Pilot(spec, bounds, PILOT)
        self.pilot.start(self.world.state())
        self.mask = 0

    def swing(self, pose: Optional[str]) -> None:
        if pose:
            self.loop.move(LimbMovement(self.world.model, self.world.spec, PILOT["poses"][pose]))

    def tick(self, wanted: Optional[np.ndarray]) -> None:
        self.mask |= self.loop.tick(wanted, self.pilot.heading(self.dt)).status.thruster_fault_mask

    def touchdown_m_s(self, breaks_at_m: Optional[float], piloted: bool = False) -> float:
        """Down to first contact, boot_l dying at that height. The sink rate it meets the floor with."""
        sink, limit = 0.0, round(GATE["time_limit_s"] / self.dt)
        for _ in range(limit):
            state = self.world.state()
            if state.on_ground:
                return sink
            if breaks_at_m is not None and state.position_m[1] < breaks_at_m and not self.world.thrusters.faults:
                self.world.thrusters.break_thruster("boot_l", Fault(FaultKind.DEAD))
            sink = -float(state.velocity_mps[1])
            self.tick(self.pilot.thrust(state, self.dt) if piloted else np.zeros(3))
        raise AssertionError("never came down")


@pytest.mark.parametrize("pose", POSES)
@pytest.mark.parametrize("mass_kg", MASSES)
@pytest.mark.parametrize("height_m", HEIGHTS)
def test_a_boot_lost_on_the_way_down_is_still_a_landing(mass_kg, pose, height_m):
    descent = Descent(mass_kg, NOISE["drop_altitude_m"])
    descent.swing(pose)
    touchdown = descent.touchdown_m_s(height_m)
    print(f"{mass_kg:.0f} kg {pose or 'still':18s} boot lost at {height_m} m: {touchdown:.2f} m/s")
    assert descent.mask in (0, 1) and touchdown <= GATE["max_touchdown_m_s"]


def test_a_faulted_suit_does_not_count_on_the_front_of_a_swing():
    """The boot is lost and flown without; then the arms take away the lift the faulted suit was planning with."""
    case = GATE["swing_back"]
    descent = Descent(case["mass_kg"], case["start_m"])
    descent.swing("arm_swing")
    assert descent.touchdown_m_s(case["height_m"]) <= GATE["max_touchdown_m_s"] and descent.mask == 1


@pytest.mark.parametrize("mass_kg", MASSES)
def test_without_it_the_same_loss_is_a_crash(mass_kg):
    """The gate can fail: braking as late as a healthy suit may, the same boot lost lands at well over the bound."""
    descent = Descent(mass_kg, NOISE["drop_altitude_m"], floor_barrier_single_fault_tolerant=False)
    assert descent.touchdown_m_s(GATE["unprotected_height_m"]) >= GATE["min_unprotected_m_s"]


@pytest.mark.parametrize("pose", POSES)
@pytest.mark.parametrize("mass_kg", MASSES)
def test_a_healthy_fall_still_lands_softly(mass_kg, pose):
    descent = Descent(mass_kg, NOISE["drop_altitude_m"])
    descent.swing(pose)
    assert descent.touchdown_m_s(None) <= load_envelope()["max_touchdown_speed_m_s"] and descent.mask == 0


@pytest.mark.parametrize("mass_kg", MASSES)
@pytest.mark.parametrize("height_m", [None, *GATE["pilot_heights_m"]])
def test_the_pilots_own_landing(mass_kg, height_m):
    """Landing as the pilot does, not falling. Healthy: under its own, lower bound."""
    descent = Descent(mass_kg, NOISE["altitude_m"])
    for _ in range(round(NOISE["settle_s"] / descent.dt)):
        descent.tick(descent.pilot.thrust(descent.world.state(), descent.dt))
    descent.pilot.set_goal(GoalRequest(GoalKind.LAND), descent.world.state())
    touchdown = descent.touchdown_m_s(height_m, piloted=True)
    print(f"{mass_kg:.0f} kg pilot, boot lost at {height_m} m: {touchdown:.3f} m/s")
    bound = GATE["max_healthy_pilot_touchdown_m_s" if height_m is None else "max_faulted_pilot_touchdown_m_s"]
    assert touchdown <= bound
