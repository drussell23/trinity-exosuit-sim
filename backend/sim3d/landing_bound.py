"""
landing_bound.py -- the slowest touchdown physics allows from a standing start with the thrusters off
(docs/specs/step4_lag_aware_landing.md D-2).

Open loop, nothing held back: one tick of free fall (the limiter's first evaluation has no elapsed time to slew
over), then the net setpoint climbs at the envelope's slew to its largest thrust, straight up, every thruster closing on
its setpoint with its own time constant. The thrust is shared in proportion to the ratings, near what the allocator does.
(Filling the quicker palms first would gain more: 0.94 against 1.13 m/s from 2 m at 2,000 N/s. The tighter bound is the
better gate.) A landing this bound puts over the touchdown limit is judged against the bound. The air is left out: at
these speeds it is a few newtons.
"""
from __future__ import annotations

import math
from typing import Any, Mapping

from ..skeleton import thrusters


def best_touchdown_m_s(spec: Mapping[str, Any], envelope: Mapping[str, float], height_m: float) -> float:
    """The sink rate on the last control tick before contact, as the sweep reads it; 0.0 when full braking stops the
    suit above the floor."""
    sim = spec["simulation_3d"]
    tick_s, step_s = sim["control_dt_s"], sim["physics_dt_s"]
    ratings = thrusters(spec)
    total = sum(t.max_thrust_n for t in ratings)
    keep = [math.exp(-step_s / t.thrust_time_constant_s) for t in ratings]
    made, asked = [0.0] * len(ratings), 0.0
    height, sink = height_m, spec["gravity_m_s2"] * tick_s
    height -= 0.5 * sink * tick_s
    while True:
        at_tick = sink
        asked = min(envelope["max_thrust_n"], asked + envelope["max_thrust_slew_n_per_s"] * tick_s)
        wanted = [asked * t.max_thrust_n / total for t in ratings]
        for _ in range(round(tick_s / step_s)):
            made = [w + (m - w) * k for m, w, k in zip(made, wanted, keep)]
            sink += (spec["gravity_m_s2"] - sum(made) / spec["mass_kg"]) * step_s
            height -= sink * step_s
            if sink <= 0.0:
                return 0.0
            if height <= 0.0:
                return at_tick
