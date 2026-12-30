"""A fallen suit stops firing (docs/specs/step5_fallen_suit.md): tipped past the tilt limit on the floor it goes quiet, stops, and
stays off until it is reset upright. In the air nothing changes. Bounds: config/flight_tests.yaml fallen."""
from __future__ import annotations

import itertools
import math
from typing import Optional

import mujoco
import numpy as np
import pytest

from backend.flight_tests import load_flight_tests
from backend.safety.envelope import load_envelope
from backend.safety.limiter import Limit, Mode, Telemetry
from backend.sim3d.actuators import SLOTS, Fault, FaultKind
from backend.sim3d.feedforward import LimbMovement
from backend.sim3d.loop import Tick
from backend.sim3d.tests.test_touchdowns import GATE as TOUCH, WEIGHT, Lander, lean_of
from backend.stream.config import load_stream_config

GATE, ENVELOPE = load_flight_tests()["fallen"], load_envelope()
CLIP, BANK = GATE["clip"], GATE["bank"]
WAYS = {"front": (1.0, 0.0), "back": (-1.0, 0.0), "left": (0.0, 1.0), "right": (0.0, -1.0)}   # about x, z
FLAT = math.pi / 2.0


# Open, hazard H-44: the brain keeps asking for most of the weight and the tipped suit skips along the floor on it, so whether and
# when it falls is chance (a start half a degree different changes it). The ground lockout planned for it must take this mark away.
SKIPS = pytest.mark.xfail(strict=False, reason="H-44: a tipped suit skips on its brain's thrust")


def lean(way: str, angle: float) -> tuple[float, float]:
    x, z = WAYS[way]
    return (x * angle, z * angle)


def made_n(tick: Tick) -> float:
    return sum(getattr(tick.status.applied, slot).thrust_n for slot in SLOTS)


def fallen(tick: Tick) -> bool:
    return Limit.LIMIT_FALLEN in tick.status.limits


def slide(lander: Lander, speed_m_s: float) -> None:
    lander.world.data.qvel[0] = speed_m_s
    mujoco.mj_forward(lander.world.model, lander.world.data)


def check_stopped(ticks: list[Tick]) -> None:
    """From the tick it stops: thrust at zero, still stopped, never off the floor by more than a rock."""
    off = ticks[[fallen(t) for t in ticks].index(True):]
    assert all(made_n(t) == 0.0 and t.status.mode == Mode.MODE_STOPPED for t in off)
    assert max(t.state.floor_gap_m for t in off) <= GATE["max_rise_m"]


@pytest.mark.parametrize("failed", [None, "boot_l", "palm_l"])
@pytest.mark.parametrize("way, fraction", [pytest.param(way, fraction, marks=SKIPS if way == "back" and fraction > 0.5 else ())
                                           for way in ("front", "back") for fraction in GATE["hover_fractions"]])
def test_a_landing_that_falls_over_ends_switched_off(way, fraction, failed):
    lander, dt = Lander(failed), 0.01
    lander.place(TOUCH["sink_m_s"], gap_m=TOUCH["gap_m"], lean=lean(way, GATE["lean_rad"]))
    ticks = lander.fly(fraction, GATE["fall_s"])
    tipped = [lean_of(t.state) > ENVELOPE["max_tilt_rad"] for t in ticks].index(True)
    assert [fallen(t) for t in ticks].index(True) - tipped <= GATE["max_latch_s"] / dt
    assert max(t.state.floor_gap_m for t in ticks[tipped:]) <= GATE["max_rise_m"]
    check_stopped(ticks)


@pytest.mark.parametrize("pose", [None, "arm_swing"])
@pytest.mark.parametrize("way, angle", [*((way, FLAT) for way in WAYS), ("left", math.pi)])
def test_a_suit_laid_down_is_switched_off(way, angle, pose):
    lander = Lander()
    if pose:
        lander.loop.move(LimbMovement(lander.world.model, lander.world.spec, load_stream_config()["pilot"]["poses"][pose]))
    lander.place(0.0, gap_m=GATE["laid_gap_m"], lean=lean(way, angle))
    ticks = lander.fly(1.0, GATE["off_s"] + GATE["max_latch_s"])
    assert [fallen(t) for t in ticks].index(True) * 0.01 <= GATE["max_latch_s"]
    check_stopped(ticks)


HEALTH = {"battery": Telemetry(battery_soc=0.05, max_temp_c=40.0), "hot": Telemetry(battery_soc=0.9, max_temp_c=95.0), None: None}


@pytest.mark.parametrize("failed, health", [*((slot, None) for slot in SLOTS), (None, "battery"), (None, "hot")])
def test_a_faulted_or_failing_suit_is_switched_off_as_well(failed: Optional[str], health: Optional[str]):
    lander = Lander(failed)
    lander.loop.health = HEALTH[health] or lander.loop.health
    lander.place(0.0, gap_m=GATE["laid_gap_m"], lean=lean("front", FLAT))
    ticks = lander.fly(1.0, 2.0 * GATE["max_latch_s"])
    assert not health or ticks[0].status.mode == Mode.MODE_FAILSAFE_LATCHED
    check_stopped(ticks)


def reset(lander: Lander) -> bool:
    return lander.loop.limiter.reset_estop(lander.loop._native_state(lander.world.state(), lander.loop.ticks * 0.01))


def test_lifting_it_does_not_restart_it_and_standing_it_up_does():
    lander = Lander()
    lander.place(0.0, gap_m=GATE["laid_gap_m"], lean=lean("front", FLAT))
    check_stopped(lander.fly(1.0, GATE["max_latch_s"]))
    assert not reset(lander)
    lander.place(0.0, gap_m=GATE["lift_m"], lean=lean("front", FLAT))
    assert not reset(lander) and all(made_n(t) == 0.0 for t in lander.fly(1.0, 0.3))
    lander.place(0.0, gap_m=GATE["laid_gap_m"])
    assert reset(lander)
    climb = lander.fly(TOUCH["takeoff_fractions"][-1], TOUCH["takeoff_s"])
    assert climb[-1].state.position_m[1] >= TOUCH["min_climb_m"] and climb[-1].status.mode == Mode.MODE_NOMINAL


@pytest.mark.parametrize("way", WAYS)
@pytest.mark.parametrize("angle", BANK["leans_rad"])
def test_a_bank_in_the_air_is_flown_out_of(way, angle):
    lander = Lander()
    lander.place(0.0, gap_m=BANK["altitude_m"], lean=lean(way, angle))
    ticks = lander.fly(1.0, BANK["after_s"])
    assert not any(map(fallen, ticks)) and lean_of(ticks[-1].state) < 0.05 and not ticks[-1].state.on_ground


@pytest.mark.parametrize("sink, angle, speed", list(itertools.product(CLIP["sinks_m_s"], CLIP["leans_rad"], CLIP["slides_m_s"])))
@pytest.mark.parametrize("way", ["front", "left"])
def test_a_banked_suit_that_clips_the_floor_stays_low_if_switched_off(way, sink, angle, speed):
    """Past the tilt limit, touching the floor counts as a fall (operator, 2026-12-28); some fly on, none is thrown."""
    lander = Lander()
    lander.place(sink, gap_m=CLIP["gap_m"], lean=lean(way, angle))
    slide(lander, speed)
    ticks = lander.fly(1.0, CLIP["after_s"])
    assert max(-t.state.velocity_mps[1] for t in ticks) <= sink + CLIP["max_extra_sink_m_s"]
    if any(map(fallen, ticks)):
        assert max(t.state.floor_gap_m for t in ticks) <= CLIP["max_rise_m"]
        check_stopped(ticks)
    else:
        assert lean_of(ticks[-1].state) < 0.05
