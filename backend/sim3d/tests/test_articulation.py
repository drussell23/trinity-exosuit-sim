"""Step 4d (docs/specs/step4_mujoco_flight.md §6, group 2): the articulated suit hovers on the LIVE path while its
limbs move, flown by the suit's own pilot. Bounds: config/flight_tests.yaml; movements: config/telemetry.yaml."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pytest

from backend.flight_tests import load_flight_tests
from backend.safety.limiter import Mode
from backend.sim3d.feedforward import LimbMovement
from backend.sim3d.loop import LiveLoop, Tick, arm_live
from backend.sim3d.pilot import Pilot
from backend.sim3d.poses import joint_limits
from backend.sim3d.world import SuitWorld
from backend.stream.config import POSES, load_stream_config

GATE, THRUSTER_OUT = load_flight_tests()["articulation"], load_flight_tests()["thruster_out"]
PILOT = load_stream_config()["pilot"]
PALMS = (2, 3)                                    # slots, as the allocator numbers them
FREE_TO_BEND_BOTH_WAYS = ("upper_arm", "thigh")   # shoulders and hips; knees and elbows rest at a stop


@dataclass
class Record:
    """What one movement did, tick by tick."""

    ticks: list[Tick] = field(default_factory=list)
    tilt_rad: list[float] = field(default_factory=list)
    drift_m: list[float] = field(default_factory=list)
    sag_rad: list[float] = field(default_factory=list)     # shoulders and hips against their servos' targets
    room_rad: list[float] = field(default_factory=list)    # ... and to their nearest stop
    press_rad: list[float] = field(default_factory=list)   # knees and elbows past the stop they rest at
    push_n: list[float] = field(default_factory=list)      # the palms against each other, sideways

    def exact_share(self) -> float:
        return float(np.mean([t.status.authority_deadband_used_nm == 0.0 for t in self.ticks]))


class Flight:
    def __init__(self, spec, envelope, ideal: bool):
        self.world, self.spec = SuitWorld(spec, ideal_actuators=ideal), spec
        start = self.world.reset([0.0, GATE["altitude_m"], 0.0])
        self.loop, self.pilot = LiveLoop(self.world, arm_live(self.world, envelope)), Pilot(spec, envelope, PILOT)
        self.pilot.start(start)
        for _ in range(round(GATE["settle_s"] / self.world.control_dt_s)):
            self.tick()

    def tick(self) -> Tick:
        return self.loop.tick(self.pilot.thrust(self.world.state(), self.world.control_dt_s))

    def move(self, name: str) -> Record:
        movement, dt = LimbMovement(self.world.model, self.spec, PILOT["poses"][name]), self.world.control_dt_s
        start, record = self.world.centre_of_mass(), Record()
        self.loop.move(movement)
        for k in range(round(GATE["seconds"][name] / dt)):
            record.ticks.append(self.tick())
            self._measure(record, movement.targets((k + 1) * dt), start)
        return record

    def _measure(self, record: Record, targets: dict[str, float], start: np.ndarray) -> None:
        w = record.ticks[-1].state.attitude[0]
        record.tilt_rad.append(2.0 * float(np.arccos(min(1.0, abs(w)))))
        record.drift_m.append(float(np.linalg.norm(self.world.centre_of_mass() - start)))
        left, right = (self.world.thrusters.thrust[k] * self.world.thrusters.direction[k][0] for k in PALMS)
        record.push_n.append(abs(left - right) / 2.0)
        limits, angles = joint_limits(self.spec), self.world.hinge_angles()
        room = {j: min(a - limits[j][0], limits[j][1] - a) for j, a in angles.items()}
        free = [j for j in angles if j.startswith(FREE_TO_BEND_BOTH_WAYS)]
        record.sag_rad.append(max(abs(angles[j] - targets.get(j, 0.0)) for j in free))
        record.room_rad.append(min(room[j] for j in free))
        record.press_rad.append(max(0.0, -min(room[j] for j in angles if j not in free)))


@pytest.mark.parametrize("ideal", [False, True], ids=["lagged", "ideal"])
@pytest.mark.parametrize("name", POSES)
def test_the_suit_holds_its_hover_while_its_limbs_move(spec, envelope, name, ideal, capsys):
    record = Flight(spec, envelope, ideal).move(name)
    with capsys.disabled():
        print(f"\n{name} {'ideal' if ideal else 'lagged'}: tilt {max(record.tilt_rad):.4f} rad, drift "
              f"{max(record.drift_m):.3f} m, shoulder/hip sag {max(record.sag_rad):.3f} rad, room "
              f"{min(record.room_rad):.3f} rad, knee/elbow press {max(record.press_rad):.4f} rad, palm push {max(record.push_n):.1f} N, exact solves {record.exact_share():.1%}")
    assert max(record.tilt_rad) <= GATE["max_attitude_error_rad"]
    assert max(record.drift_m) <= GATE["max_position_drift_m"]
    assert min(record.room_rad) >= GATE["min_joint_room_rad"]
    assert max(record.press_rad) <= GATE["max_rest_stop_press_rad"]
    assert max(record.push_n) <= GATE["max_palm_push_n"]
    # No limit of any kind: no refused state, reserve landing, shaped or held allocation, or masked thruster.
    assert all(t.status.mode == Mode.MODE_NOMINAL and not t.status.limits and not t.status.thruster_fault_mask
               for t in record.ticks)
    assert ideal or record.exact_share() <= GATE["max_exact_authority_share"]


@pytest.mark.parametrize("ideal", [False, True], ids=["lagged", "ideal"])
@pytest.mark.parametrize("slot", ["boot_l", "palm_l"])
def test_a_lost_thruster_costs_little_height(spec, envelope, slot, ideal, capsys):
    """step4_palm_push.md §4: the boots carry most of the hover, so a lost boot is the dear one."""
    flight = Flight(spec, envelope, ideal)
    start, lowest, tilt = flight.world.state().position_m[1], np.inf, 0.0
    flight.loop.failed = frozenset([slot])
    for _ in range(round(THRUSTER_OUT["seconds"] / flight.world.control_dt_s)):
        tick = flight.tick()
        assert tick.status.mode == Mode.MODE_NOMINAL and tick.status.thruster_fault_mask
        lowest = min(lowest, tick.state.position_m[1])
        tilt = max(tilt, 2.0 * float(np.arccos(min(1.0, abs(tick.state.attitude[0])))))
    with capsys.disabled():
        print(f"\n{slot} out {'ideal' if ideal else 'lagged'}: height lost {start - lowest:.3f} m, tilt {tilt:.4f} rad")
    assert start - lowest <= THRUSTER_OUT["max_height_lost_m"] and tilt <= GATE["max_attitude_error_rad"]
