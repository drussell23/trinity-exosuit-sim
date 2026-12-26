#!/usr/bin/env python3
"""
The 3D landing sweep: 432 landings flown through the compiled limiter in MuJoCo, the gate for any change to
the suit's body or its contact (docs/specs/multi_thruster_flight.md section 11, step 1).

  .venv/bin/python scripts/landing_sweep_3d.py [--live] [--against point_mass.json] [--settle S] [--workers N] [--json out.json]

The grid and the pass criteria live in config/landing_sweep.yaml. The grid is the one that set
config/suit_spec.yaml's contact (commit 687b44d), less its 4 ms tick (rule F1 is single-tick:
docs/specs/step3_limiter_pipeline.md §12 decision 3): three start heights, two control ticks, a brain asking
0 to 99.5 % of hover, constantly or for one second and then silent (the watchdog's failsafe descent), and six
envelope slew limits.

Each landing passes when, as in backend/sim3d/tests/test_landing_3d.py: it touches down no faster than
max_touchdown_speed_m_s (with the config's numerical margin); it does not climb before contact beyond one slew
quantum; it keeps a geom on the floor every tick after touchdown, except for the near-weightless settling the
config allows; it is at rest on the ground at the end. The articulated body adds one more: it ends upright,
within the config's tolerance.

--live flies the four lagged, gimballed thrusters and the air (docs/specs/step4_lag_aware_landing.md) instead of the
point mass. There, a start no thrust can land from softly is judged against the best touchdown physics allows
(backend/sim3d/landing_bound.py), and everything after its first contact as an ordinary landing. Exit status 1 names every landing that failed.
"""
from __future__ import annotations

import argparse
import itertools
import json
import math
import sys
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path
from typing import Any, Optional

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

import yaml  # noqa: E402

from backend.config_schema import FRACTION, POSITIVE, choice, list_of, number, validate  # noqa: E402
from backend.safety.envelope import load_envelope  # noqa: E402
from backend.sim3d.landing_bound import best_touchdown_m_s  # noqa: E402
from backend.sim3d.loop import ClosedLoop, LiveLoop, arm, arm_live, land  # noqa: E402
from backend.sim3d.world import SuitWorld  # noqa: E402
from backend.suit_spec import load_suit_spec, validate_suit_spec  # noqa: E402

CONFIG_PATH = REPO_ROOT / "config" / "landing_sweep.yaml"
OPEN_FRACTION = number("in (0, 1)", lambda v: 0.0 < v < 1.0)
SCHEMA = {
    "grid": {"heights_m": list_of(POSITIVE, 1), "ticks_s": list_of(POSITIVE, 1), "hover_fractions": list_of(FRACTION, 1),
             "brains": list_of(choice(["constant", "silent"]), 1), "slews_n_per_s": list_of(POSITIVE, 1),
             "silent_after_s": POSITIVE, "fall_limit_s": POSITIVE, "settle_s": POSITIVE},
    "verdict": {"touchdown_speed_margin": OPEN_FRACTION, "bound_margin_m_s": POSITIVE,
                "revalidation_max_touchdown_increase_m_s": POSITIVE,
                "upright_tolerance_deg": number("in (0, 90)", lambda v: 0.0 < v < 90.0), "rest_speed_m_s": POSITIVE},
}


class SweepConfigError(ValueError):
    """config/landing_sweep.yaml is missing a key, has an unknown one, or a value fails its check."""


def load_sweep_config(path: Optional[Path] = None) -> dict[str, Any]:
    with open(path or CONFIG_PATH, encoding="utf-8") as handle:
        return validate(yaml.safe_load(handle), SCHEMA, SweepConfigError, what=str(path or CONFIG_PATH))


CONFIG = load_sweep_config()


def grid() -> list[tuple[float, float, float, str, float]]:
    g = CONFIG["grid"]
    return list(itertools.product(g["heights_m"], g["ticks_s"], g["hover_fractions"], g["brains"], g["slews_n_per_s"]))


def _tilt(attitude: np.ndarray) -> float:
    """Angle between the body's up axis and the world's (Y-up quaternion w, x, y, z)."""
    _, x, _, z = attitude
    up_y = 1.0 - 2.0 * (x * x + z * z)
    return math.acos(max(-1.0, min(1.0, up_y)))


def _brain(thrust: np.ndarray, mode: str):
    def brain(_tick: int, time_s: float, _state: Any) -> Optional[np.ndarray]:
        return thrust if mode == "constant" or time_s < CONFIG["grid"]["silent_after_s"] else None
    return brain


def _left_the_ground(after: list) -> list[str]:
    """A geom on the floor every tick after touchdown (BodyState.on_ground, the contact itself): ground idle
    (docs/specs/step4_mujoco_flight.md §3.2) puts the weight on the boots, so no landing may leave the floor."""
    off = [t for t in after if not t.state.on_ground]
    if not off:
        return []
    lift = max(t.state.floor_gap_m for t in off)
    return [f"left the ground at {off[0].state.time_s:.2f} s (lift {lift * 1e3:.3f} mm, {len(off)} ticks off)"]


def _touchdowns(climb: np.ndarray, ground: np.ndarray) -> list[float]:
    """The sink rate of each touchdown, on the last tick before its contact."""
    return [-float(climb[i - 1]) for i in range(1, len(ground)) if ground[i] and not ground[i - 1]]


def _bounded_contact(speeds: list[float], bound_m_s: float, limit: float, margin_m_s: float) -> list[str]:
    """A start no thrust can land from: the first touchdown within the margin of the best there is. It arrives at full
    braking thrust, which takes a while to shed, so it bounces; every touchdown after it is an ordinary one."""
    found = [] if speeds[0] <= bound_m_s + margin_m_s else [f"touched down at {speeds[0]:.3f} m/s, best possible {bound_m_s:.3f}"]
    return found + [f"came back down at {v:.3f} m/s" for v in speeds[1:] if v > limit]


def _verdict(ticks: list, spec: dict, envelope: dict, control_dt_s: float, bound_m_s: float = 0.0) -> list[str]:
    """`bound_m_s`: the best touchdown this start allows (landing_bound.py); under the limit, the limit judges."""
    rules = CONFIG["verdict"]
    climb = np.array([t.state.velocity_mps[1] for t in ticks])
    ground = np.array([t.state.on_ground for t in ticks])
    if not ground.any():
        return ["never touched down"]
    down = int(np.argmax(ground))
    quantum = envelope["max_thrust_slew_n_per_s"] * control_dt_s ** 2 / spec["mass_kg"]
    limit = envelope["max_touchdown_speed_m_s"] * (1.0 + rules["touchdown_speed_margin"])
    if bound_m_s > limit:
        found = _bounded_contact(_touchdowns(climb, ground), bound_m_s, limit, rules["bound_margin_m_s"])
    else:
        found = [] if down == 0 or -climb[down - 1] <= limit else [f"touched down at {-climb[down - 1]:.3f} m/s"]
        found += _left_the_ground(ticks[down:])
    found += [] if climb[:down].max(initial=0.0) <= quantum else [f"climbed {climb[:down].max():.4f} m/s before contact"]
    found += [] if ground[-1] and abs(climb[-1]) < rules["rest_speed_m_s"] else ["not at rest at the end"]
    tilt = _tilt(ticks[-1].state.attitude)
    upright = math.radians(rules["upright_tolerance_deg"])
    return found + ([] if tilt <= upright else [f"ended tilted {math.degrees(tilt):.2f} deg"])


Case = tuple[float, float, float, str, float]


def one_landing(case: Case, live: bool = False, settle_s: Optional[float] = None) -> dict[str, Any]:
    height_m, tick_s, fraction, mode, slew = case
    base = load_suit_spec()
    spec = validate_suit_spec({**base, "simulation_3d": {**base["simulation_3d"], "control_dt_s": tick_s}})
    envelope = {**load_envelope(), "max_thrust_slew_n_per_s": slew}
    world = SuitWorld(spec)
    world.reset([0.0, height_m, 0.0])
    thrust = np.array([0.0, fraction * spec["mass_kg"] * spec["gravity_m_s2"], 0.0])
    g = CONFIG["grid"]
    loop = LiveLoop(world, arm_live(world, envelope)) if live else ClosedLoop(world, arm(world, envelope))
    ticks = land(loop, _brain(thrust, mode), g["fall_limit_s"], g["settle_s"] if settle_s is None else settle_s)
    ground = [t.state.on_ground for t in ticks]
    down = ground.index(True) if True in ground else None
    speed = -ticks[down - 1].state.velocity_mps[1] if down else None
    bound = best_touchdown_m_s(spec, envelope, height_m) if live else 0.0
    return {"case": case, "problems": _verdict(ticks, spec, envelope, world.control_dt_s, bound), "touchdown_m_s": speed,
            "bound_m_s": bound,
            "final_tilt_deg": math.degrees(_tilt(ticks[-1].state.attitude))}


def _slower_before(results: list[dict[str, Any]], before: list[dict[str, Any]]) -> None:
    """Adds a problem to every landable case that touches down faster than its run in `before` by more than allowed."""
    allowed = CONFIG["verdict"]["revalidation_max_touchdown_increase_m_s"]
    was = {tuple(r["case"]): r["touchdown_m_s"] for r in before}
    limit = load_envelope()["max_touchdown_speed_m_s"]
    for r in results:
        old, new = was[tuple(r["case"])], r["touchdown_m_s"]
        if r["bound_m_s"] <= limit and None not in (old, new) and new - old > allowed:
            r["problems"].append(f"touched down at {new:.3f} m/s, {new - old:.3f} faster than before")


def _report_speeds(results: list[dict[str, Any]]) -> None:
    limit = load_envelope()["max_touchdown_speed_m_s"]
    for name, over in (("landable", False), ("no thrust can land softly", True)):
        rows = [r for r in results if (r["bound_m_s"] > limit) == over and r["touchdown_m_s"] is not None]
        if rows:
            fastest = max(rows, key=lambda r: r["touchdown_m_s"])
            print(f"  {len(rows)} {name}: fastest touchdown {fastest['touchdown_m_s']:.3f} m/s "
                  f"(best possible {fastest['bound_m_s']:.3f}) {fastest['case']}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--json", type=Path)
    parser.add_argument("--live", action="store_true", help="the four lagged, gimballed thrusters and the air")
    parser.add_argument("--settle", type=float, help="seconds after touchdown (a probe; the gate uses the config's)")
    parser.add_argument("--against", type=Path, help="an earlier --json, case by case: no landable one much faster")
    args = parser.parse_args()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        results = list(pool.map(partial(one_landing, live=args.live, settle_s=args.settle), grid(), chunksize=2))
    if args.against:
        _slower_before(results, json.loads(args.against.read_text()))
    failed = [r for r in results if r["problems"]]
    print(f"{len(results)} landings, {len(failed)} failed; largest final tilt "
          f"{max(r['final_tilt_deg'] for r in results):.3f} deg")
    _report_speeds(results)
    for result in failed:
        print("FAILED", result["case"], "; ".join(result["problems"]))
    if args.json:
        args.json.write_text(json.dumps(results, indent=1))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
