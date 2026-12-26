#!/usr/bin/env python3
"""
Watch the suit fly in MuJoCo's 3D viewer: take off, hold an altitude, then land,
with every thrust command passing the compiled safety limiter.

  .venv/bin/python   scripts/view_suit_3d.py              # any OS (on macOS it relaunches under mjpython)
  .venv/bin/python   scripts/view_suit_3d.py --headless   # same flight, no window, prints a summary
  .venv/bin/python   scripts/view_suit_3d.py --export-xml # write build/exosuit.xml for file-based viewers

The exported MJCF is generated from config/suit_spec.yaml (never edit it): it is
checked to compile back to a model that passes parity before it is written.

The brain holds --altitude for --hold-s seconds, then asks for 90% of hover
thrust and leaves the landing to the limiter's floor. The physics is the
headless world (backend/sim3d); the viewer only draws it.

The suit is drawn from the Blender model (scripts/build_suit_model.py) when it
has been built for the spec's height; otherwise the physics shapes are drawn and the
reason is printed. The meshes never change the physics (no collisions, no mass).
Gizmos (backend/sim3d/gizmos.py, keys and colours in config/suit_visual_profile.yaml):
the braking halo (the limiter's own stopping altitude and margin), thrust arrows
(applied and requested) and the limiter's verdict as the seams' colour, and N-120's proposed
electrical harness (config/suit_electrical.yaml; key 6, or --wiring to show it from the start).

On macOS MuJoCo's viewer must run under its mjpython launcher. The script
relaunches itself through it, starting the launcher with this interpreter rather
than through the launcher's own #! line, which breaks when the path has a space.
"""
from __future__ import annotations

import argparse
import os
import sys
import sysconfig
import time
from pathlib import Path
from typing import Any, Optional, Sequence

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from backend.aerodynamics.control.altitude_hold import AltitudeHold  # noqa: E402
from backend.electrical.layout import wiring_layout  # noqa: E402
from backend.electrical.spec import ElectricalError, load_electrical  # noqa: E402
from backend.aerodynamics.simulations.run_simulation import DEFAULT_CONFIG  # noqa: E402
from backend.safety.envelope import load_envelope  # noqa: E402
from backend.sim3d.export import DEFAULT_EXPORT_PATH, export_xml  # noqa: E402
from backend.sim3d.loop import Brain, ClosedLoop, Tick, arm, fly  # noqa: E402
from backend.sim3d.gizmos import Gizmos  # noqa: E402
from backend.sim3d.model import build_model  # noqa: E402
from backend.sim3d.parity import ParityError  # noqa: E402
from backend.sim3d.visuals import MODEL_BUILD_DIR, VisualsError, load_visuals  # noqa: E402
from backend.visual_profile import VisualProfileError, load_visual_profile  # noqa: E402
from backend.sim3d.world import SuitWorld  # noqa: E402
from backend.suit_spec import load_suit_spec  # noqa: E402

UP = np.array([0.0, 1.0, 0.0])
# Chase camera: distance (m), azimuth and elevation (degrees), looking at the suit's middle.
CAMERA_DISTANCE_M, CAMERA_AZIMUTH_DEG, CAMERA_ELEVATION_DEG = 7.0, 135.0, -12.0
LANDING_THRUST_FRACTION = 0.9  # of hover: a steady sink the limiter's floor must turn into a landing


def demo_brain(world: SuitWorld, altitude_m: float, hold_s: float) -> Brain:
    spec = world.spec
    mass, gravity = spec["mass_kg"], spec["gravity_m_s2"]
    hold = AltitudeHold.from_config({**DEFAULT_CONFIG["control"], "target_altitude": altitude_m})
    hold.reset()

    def brain(tick: int, time_s: float, state) -> np.ndarray:
        if time_s < hold_s:
            return UP * hold.thrust(state.as_array(), mass, gravity, world.control_dt_s)
        return UP * LANDING_THRUST_FRACTION * mass * gravity
    return brain


def summary(ticks: Sequence[Tick]) -> str:
    heights = np.array([t.state.position_m[1] for t in ticks])
    ground = np.array([t.state.on_ground for t in ticks])
    airborne = np.flatnonzero(~ground)
    landed = airborne.size > 0 and ground[airborne[-1] + 1:].any()
    touchdown = -ticks[airborne[-1]].state.velocity_mps[1] if landed else float("nan")
    limits = sorted({limit.name for t in ticks for limit in t.status.limits})
    return (f"peak {heights.max():.2f} m, landed {landed}, touchdown {touchdown:.3f} m/s, "
            f"limits that acted: {', '.join(limits) or 'none'}")


def harness_for(world: SuitWorld) -> Optional[dict]:
    """N-120's proposed harness laid out on the suit, or None with the reason when it cannot be read."""
    try:
        return wiring_layout(load_electrical(world.spec), world.spec)
    except ElectricalError as error:
        print(f"no wiring: {error}", file=sys.stderr)
        return None


def gizmos_for(world: SuitWorld, show_wiring: bool = False) -> Optional[Gizmos]:
    """The profile's gizmos, or None with the reason when the profile cannot be read."""
    try:
        shown = {"wiring": True} if show_wiring else {}
        return Gizmos(load_visual_profile()["viewer"], world.model, shown=shown, wiring=harness_for(world))
    except VisualProfileError as error:
        print(f"no gizmos: {error}", file=sys.stderr)
        return None


def show(viewer: Any, gizmos: Optional[Gizmos], world: SuitWorld, tick: Tick) -> None:
    if gizmos is not None:
        with viewer.lock():
            gizmos.tint(tick)
            gizmos.draw(viewer.user_scn, world, tick)
    viewer.sync()


def watch(loop: ClosedLoop, brain: Brain, seconds: float, show_wiring: bool = False) -> list[Tick]:
    """Fly in real time in MuJoCo's passive viewer, camera following the suit, gizmos toggled by key."""
    import mujoco
    import mujoco.viewer  # imported only here: the simulation itself never needs a window

    world, ticks = loop.world, []
    gizmos = gizmos_for(world, show_wiring)
    keys = gizmos.key if gizmos is not None else None
    with mujoco.viewer.launch_passive(world.model, world.data, key_callback=keys) as viewer:
        viewer.cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
        viewer.cam.trackbodyid, viewer.cam.distance = world.body_id, CAMERA_DISTANCE_M
        viewer.cam.azimuth, viewer.cam.elevation = CAMERA_AZIMUTH_DEG, CAMERA_ELEVATION_DEG
        start = time.perf_counter()
        while viewer.is_running() and len(ticks) * world.control_dt_s < seconds:
            ticks += fly(loop, brain, world.control_dt_s)
            show(viewer, gizmos, world, ticks[-1])
            ahead = len(ticks) * world.control_dt_s - (time.perf_counter() - start)
            if ahead > 0.0:
                time.sleep(ahead)  # pace to the wall clock
    return ticks


# Set by MuJoCo's mjpython launcher for the process it starts: present means we already run under it.
MJPYTHON_MARKER = "MJPYTHON_BIN"


def needs_mjpython(args: argparse.Namespace) -> bool:
    wants_window = not args.headless and args.export_xml is None
    return wants_window and sys.platform == "darwin" and MJPYTHON_MARKER not in os.environ


def mjpython_command(argv: Sequence[str]) -> Optional[list[str]]:
    """This script under the venv's mjpython launcher, or None when it is not installed."""
    launcher = Path(sysconfig.get_path("scripts")) / "mjpython"
    if not launcher.is_file():
        return None
    return [sys.executable, str(launcher), str(Path(__file__).resolve()), *argv]


def relaunch_under_mjpython(argv: Sequence[str]) -> int:
    command = mjpython_command(argv)
    if command is None:
        print("MuJoCo's mjpython launcher is missing: reinstall requirements.txt into this venv", file=sys.stderr)
        return 2
    sys.stdout.flush()
    os.execv(command[0], command)  # replaces this process; returns only by raising
    return 2


def parse(argv: Optional[Sequence[str]]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Watch the suit fly in MuJoCo's 3D viewer, through the safety limiter.")
    parser.add_argument("--altitude", type=float, default=10.0, help="altitude to hold, m")
    parser.add_argument("--hold-s", type=float, default=12.0, help="seconds of altitude hold before landing")
    parser.add_argument("--seconds", type=float, default=30.0, help="length of the flight")
    parser.add_argument("--headless", action="store_true", help="no window: fly and print a summary")
    parser.add_argument("--no-visuals", action="store_true", help="draw the physics shapes, not the suit model")
    parser.add_argument("--visuals-dir", type=Path, default=MODEL_BUILD_DIR,
                        help="built suit model (asset_manifest.json, mujoco/)")
    parser.add_argument("--wiring", action="store_true", help="show N-120's proposed harness from the start (key 6)")
    parser.add_argument("--export-xml", nargs="?", const=DEFAULT_EXPORT_PATH, type=Path, metavar="PATH",
                        help=f"write the model as MJCF and exit (default {DEFAULT_EXPORT_PATH.relative_to(REPO_ROOT)})")
    return parser.parse_args(argv)


def suit_world(args: argparse.Namespace) -> SuitWorld:
    """The world, drawing the Blender suit when it matches the spec (headless runs never load meshes)."""
    spec = load_suit_spec()
    if args.headless or args.no_visuals:
        return SuitWorld(spec)
    try:
        return SuitWorld(spec, build_model(spec, load_visuals(spec, args.visuals_dir)))
    except VisualsError as error:
        print(f"drawing the physics shapes: {error}", file=sys.stderr)
        return SuitWorld(spec)


def export(path: Path) -> int:
    """Write the MJCF file; exit status 0, or 1 with the reason when it cannot be written safely."""
    try:
        changed = export_xml(load_suit_spec(), load_envelope(), path)
    except (OSError, ParityError) as error:
        print(f"not exported: {error}", file=sys.stderr)
        return 1
    print(f"{'wrote' if changed else 'unchanged'} {Path(path).expanduser().resolve()}")
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    args = parse(argv)
    if args.export_xml is not None:
        return export(args.export_xml)
    if needs_mjpython(args):
        return relaunch_under_mjpython(argv)
    world = suit_world(args)
    world.reset([0.0, 0.0, 0.0])
    loop = ClosedLoop(world, arm(world, load_envelope()))
    brain = demo_brain(world, args.altitude, args.hold_s)
    try:
        ticks = fly(loop, brain, args.seconds) if args.headless else watch(loop, brain, args.seconds, args.wiring)
    except RuntimeError as error:  # the viewer could not open a window here
        print(f"viewer unavailable: {error}\nFly without it: --headless", file=sys.stderr)
        return 2
    print(summary(ticks))
    return 0


if __name__ == "__main__":
    sys.exit(main())
