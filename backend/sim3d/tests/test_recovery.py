"""Step 4f, group 3 (docs/specs/step4_mujoco_flight.md §8): the articulated suit, in air, recovers from every attitude about
as fast and as high as step 3's rigid reference plant from the same starts. The attitude loop has no integral, so drag at
the centre of pressure holds a drifting suit at a lean of K_R^-1 tau_air: "settled" is measured from there
(docs/specs/step4_lag_aware_landing.md §6). Bounds: config/flight_tests.yaml recovery."""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Optional

import numpy as np
import pytest

from backend.flight_control import load_flight_control
from backend.flight_tests import load_flight_tests
from backend.safety.limiter import Mode
from backend.sim3d.loop import LiveLoop, live_limiter
from backend.sim3d.parity import vehicle_params
from backend.sim3d.tests.test_locked_parity import _pair
from backend.sim3d.world import SuitWorld

GATE = load_flight_tests()["recovery"]
HALF = math.sqrt(0.5)
NEAR_PI = [math.pi + off for off in GATE["start_offsets_rad"]]
STARTS = {"bank": ((0.0, 0.0, 1.0), [0.9]), "yaw_3.09": ((0.0, 1.0, 0.0), [3.09]), "yaw": ((0.0, 1.0, 0.0), NEAR_PI),
          "roll": ((0.0, 0.0, 1.0), NEAR_PI), "pitch": ((1.0, 0.0, 0.0), NEAR_PI),
          "skew": ((0.48, 0.6, 0.64), NEAR_PI), "pitch_roll": ((HALF, 0.0, HALF), NEAR_PI)}


@dataclass
class Recovery:
    settled_s: float = math.inf
    lost_m: float = 0.0
    overshoot_rad: float = 0.0
    final_rad: float = 0.0


def rotation_vector(q: np.ndarray) -> np.ndarray:
    q = q if q[0] >= 0.0 else -q
    size = float(np.linalg.norm(q[1:]))
    return 2.0 * math.atan2(size, q[0]) * q[1:] / size if size > 0.0 else np.zeros(3)


def lean_the_air_holds(world: SuitWorld) -> np.ndarray:
    """K_R^-1 tau_air as a world rotation vector, K_R = omega_n^2 J: where the attitude loop balances the drag's torque."""
    stiffness = load_flight_control()["attitude_natural_frequency_rad_s"] ** 2 * world.composite_inertia()
    return np.linalg.solve(stiffness, world.air_torque())


def settled_at(earlier_s: float, error_rad: float, now_s: float) -> float:
    """Since when the error has stayed inside the band: a drift back out starts the count again."""
    return min(earlier_s, now_s) if error_rad < GATE["settled_rad"] else math.inf


def recover(body: Any, vehicle: dict, envelope: dict, air: Optional[SuitWorld]) -> Recovery:
    """Hold the altitude, straight up, from the body's attitude; settle toward the lean of `air` (none: upright)."""
    loop, out = LiveLoop(body, live_limiter(body, envelope, vehicle)), Recovery()
    start, nominal, least = body.centre_of_mass()[1], False, math.inf
    for i in range(round(GATE["seconds"] / body.control_dt_s)):
        up = vehicle["gravity_m_s2"] + (start - body.centre_of_mass()[1]) - 2.0 * body.centre_velocity()[1]
        tick = loop.tick(np.array([0.0, up * vehicle["mass_kg"], 0.0]))
        nominal = nominal or tick.status.mode == Mode.MODE_NOMINAL
        out.lost_m = max(out.lost_m, start - body.centre_of_mass()[1])
        out.final_rad = float(np.linalg.norm(rotation_vector(tick.state.attitude) -
                                             (np.zeros(3) if air is None else lean_the_air_holds(air))))
        if nominal:
            least = min(least, out.final_rad)
            out.overshoot_rad = max(out.overshoot_rad, out.final_rad - least)
            out.settled_s = settled_at(out.settled_s, out.final_rad, (i + 1) * body.control_dt_s)
    assert tick.status.mode == Mode.MODE_NOMINAL
    return out


def from_attitude(spec: dict, envelope: dict, axis, angle: float, ideal: bool) -> tuple[Recovery, Recovery]:
    """The suit in air and the reference plant, from `angle` about `axis`, at rest."""
    q = np.array([math.cos(angle / 2.0), *(math.sin(angle / 2.0) * np.array(axis))])
    centre, still = [0.0, GATE["altitude_m"], 0.0], np.zeros(3)
    suit = SuitWorld(spec, ideal_actuators=ideal)
    suit.reset_centre(centre, still, q, still)
    locked, plant = _pair(spec, ideal)
    plant.plant.reset(centre, still, q, still, [still] * 4)
    return (recover(suit, vehicle_params(suit.model), envelope, suit),
            recover(plant, vehicle_params(locked.model), envelope, None))


def test_settled_means_it_stays():
    near, far = 0.5 * GATE["settled_rad"], 2.0 * GATE["settled_rad"]
    since = math.inf
    for now_s, error in [(1.0, far), (2.0, near), (3.0, near), (4.0, far), (5.0, near), (6.0, near)]:
        since = settled_at(since, error, now_s)
    assert since == 5.0 and settled_at(since, far, 7.0) == math.inf


@pytest.mark.parametrize("ideal", [True, False], ids=["ideal", "lagged"])
@pytest.mark.parametrize("name", STARTS)
def test_recovers_like_the_reference_plant(spec, envelope, name, ideal):
    axis, angles = STARTS[name]
    pairs = [from_attitude(spec, envelope, axis, angle, ideal) for angle in angles]
    suit, plant = [p[0] for p in pairs], [p[1] for p in pairs]
    print(name, "settled", [r.settled_s for r in suit], "plant", [r.settled_s for r in plant],
          "lost", [round(r.lost_m, 2) for r in suit], "plant", [round(r.lost_m, 2) for r in plant],
          "overshoot", round(max(r.overshoot_rad for r in suit), 4), "final", round(max(r.final_rad for r in suit), 5))
    assert max(r.settled_s for r in suit) <= GATE["max_time_ratio"] * max(r.settled_s for r in plant) < math.inf
    assert max(r.lost_m for r in suit) <= GATE["max_height_ratio"] * max(r.lost_m for r in plant)
    assert max(r.overshoot_rad for r in suit) <= GATE["max_overshoot_rad"]
    assert max(r.final_rad for r in suit) <= GATE["final_lean_rad"]
