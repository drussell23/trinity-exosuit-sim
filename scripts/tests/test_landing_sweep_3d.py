"""The landing sweep's config and verdict (config/landing_sweep.yaml), on synthetic flights: after touchdown a
geom stays on the floor on every tick, at any thrust (the near-weightless allowance is retired in step 4a)."""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Optional

import numpy as np
import pytest
import yaml

import landing_sweep_3d as sweep
from backend.safety.envelope import load_envelope
from backend.sim3d.landing_bound import best_touchdown_m_s
from backend.suit_spec import load_suit_spec

SPEC = {"mass_kg": 100.0, "gravity_m_s2": 9.80665}
ENVELOPE = {"max_thrust_slew_n_per_s": 6000.0, "max_touchdown_speed_m_s": 0.5}
DT = 0.01
WEIGHT_N = SPEC["mass_kg"] * SPEC["gravity_m_s2"]


def tick(time_s: float, height_m: float, climb_m_s: float, on_ground: bool, requested: Optional[float]):
    state = SimpleNamespace(time_s=time_s, position_m=np.array([0.0, height_m, 0.0]), floor_gap_m=height_m,
                            velocity_mps=np.array([0.0, climb_m_s, 0.0]), on_ground=on_ground,
                            attitude=np.array([1.0, 0.0, 0.0, 0.0]))
    return SimpleNamespace(state=state, requested_n=None if requested is None else np.array([0.0, requested, 0.0]))


def flight(lift_m: float = 0.0006, recoil_m_s: float = 0.007, fraction: float = 0.995, silent: bool = False) -> list:
    """Falls at 0.4 m/s, touches down, recoils at `recoil_m_s`, floats `lift_m` up for three ticks, comes to rest."""
    asked = None if silent else fraction * WEIGHT_N
    ticks = [tick(i * DT, 0.01 - 0.004 * i, -0.4, False, asked) for i in range(3)]
    ticks += [tick(0.03, -0.001, recoil_m_s, True, asked), tick(0.04, -0.0005, 0.002, True, asked)]
    ticks += [tick(0.05 + i * DT, lift_m, 0.0005, lift_m <= 0.0, asked) for i in range(3)]
    return ticks + [tick(0.08 + i * DT, 0.0, 0.0, True, asked) for i in range(5)]


def problems(ticks: list) -> list[str]:
    return sweep._verdict(ticks, SPEC, ENVELOPE, DT)


def bouncing(first_m_s: float, second_m_s: float) -> list:
    down = [tick(0.0, 0.02, -first_m_s, False, 0.0), tick(0.01, 0.0, 0.0, True, 0.0)]
    again = [tick(0.02, 0.5, 0.0, False, 0.0), tick(0.03, 0.02, -second_m_s, False, 0.0)]
    return down + again + [tick(0.04 + i * DT, 0.0, 0.0, True, 0.0) for i in range(3)]


def test_a_start_no_thrust_can_land_from_is_judged_against_the_best_there_is():
    margin = sweep.CONFIG["verdict"]["bound_margin_m_s"]
    judge = lambda ticks, bound: sweep._verdict(ticks, SPEC, ENVELOPE, DT, bound)
    assert judge(bouncing(1.2 + 0.9 * margin, 0.4), 1.2) == []
    assert judge(bouncing(1.2 + 1.1 * margin, 0.4), 1.2) == [f"touched down at {1.2 + 1.1 * margin:.3f} m/s, best possible 1.200"]
    assert judge(bouncing(1.2, 0.6), 1.2) == ["came back down at 0.600 m/s"]
    assert len(judge(bouncing(0.4, 0.4), 0.45)) == 1      # a landable start: no bounce, whatever the bound


def test_the_bound_singles_out_the_24_cases_no_thrust_can_land():
    base, envelope = load_suit_spec(), load_envelope()
    over = []
    for case in sweep.grid():
        spec = {**base, "simulation_3d": {**base["simulation_3d"], "control_dt_s": case[1]}}
        bound = best_touchdown_m_s(spec, {**envelope, "max_thrust_slew_n_per_s": case[4]}, case[0])
        over += [case] if bound > envelope["max_touchdown_speed_m_s"] else []
    assert len(over) == 24 and all(c[0] == 2.0 and c[4] == 2000.0 for c in over)
    assert envelope["max_thrust_slew_n_per_s"] not in {c[4] for c in over}   # none at the shipped slew


def test_a_case_much_faster_than_its_earlier_run_is_named():
    def row(slew, speed, bound=0.0):
        return {"case": (30.0, 0.01, 0.5, "silent", slew), "touchdown_m_s": speed, "bound_m_s": bound, "problems": []}
    now = [row(1.0, 0.44), row(2.0, 0.46), row(3.0, 1.2, bound=1.1)]
    sweep._slower_before(now, [row(1.0, 0.40), row(2.0, 0.40), row(3.0, 0.4)])
    assert [len(r["problems"]) for r in now] == [0, 1, 0]


def test_the_config_loads_and_names_every_grid_axis():
    assert len(sweep.grid()) == 432
    assert "near_weightless_settling" not in sweep.CONFIG["verdict"]  # retired with ground idle (step 4a)


def test_a_landing_that_stays_down_passes_at_any_thrust():
    for fraction in (0.5, 0.995):
        assert problems(flight(lift_m=0.0, fraction=fraction)) == []


@pytest.mark.parametrize("change", [
    {},                           # a 0.6 mm near-hover recoil: the carve-out that once passed it is retired
    {"fraction": 0.97},
    {"silent": True},             # the failsafe descent: the brain asks nothing
    {"lift_m": 0.0015},
])
def test_any_lift_off_after_touchdown_fails(change):
    found = problems(flight(**change))
    assert len(found) == 1 and found[0].startswith("left the ground at 0.05 s"), found


@pytest.mark.parametrize("key, value", [("rest_speed_m_s", 0.0), ("bound_margin_m_s", 0.0), ("upright_tolerance_deg", 90.0),
                                        ("touchdown_speed_margin", 1.0)])
def test_the_config_fails_closed(tmp_path: Path, key: str, value: float):
    raw = yaml.safe_load(sweep.CONFIG_PATH.read_text())
    raw["verdict"][key] = value
    path = tmp_path / "landing_sweep.yaml"
    path.write_text(yaml.safe_dump(raw))
    with pytest.raises(sweep.SweepConfigError, match=f"verdict.{key}"):
        sweep.load_sweep_config(path)


def test_an_unknown_key_is_refused(tmp_path: Path):
    raw = yaml.safe_load(sweep.CONFIG_PATH.read_text())
    raw["verdict"]["bounce_allowed"] = True
    path = tmp_path / "landing_sweep.yaml"
    path.write_text(yaml.safe_dump(raw))
    with pytest.raises(sweep.SweepConfigError, match="unknown"):
        sweep.load_sweep_config(path)
