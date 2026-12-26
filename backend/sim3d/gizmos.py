"""
gizmos.py -- what the limiter is doing, drawn over the suit in MuJoCo's viewer; never part of the physics.

The braking halo is the limiter's own horizon (SafetyStatus.stopping_altitude_m and
braking_margin_m, computed in native/): a disc where full braking would end, never
recomputed here. Arrows and the halo are added to the viewer's own scene each frame (viewer.user_scn), not to the
model, so they have no mass, no contacts and no effect on a flight. The verdict tint
recolours the glowing materials (emission > 0); a material's colour is display-only.
Everything drawn (keys, sizes, colours) comes from the visual profile's `viewer` section. The wiring gizmo
draws N-120's proposed harness from a layout it is handed (backend/electrical/layout.py): each part and
cable point rides its segment's body, so the harness moves with the suit; it is drawn, never simulated.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping, Optional

import mujoco
import numpy as np

from ..safety.abi import Barrier
from .frames import to_mujoco
from .. import skeleton
from .loop import Tick
from .model import body_name, origins
from .world import SuitWorld


@dataclass
class Gizmos:
    settings: Mapping[str, Any]          # the profile's `viewer` section
    model: mujoco.MjModel
    shown: dict[str, bool] = field(default_factory=dict)
    wiring: Optional[Mapping[str, Any]] = None   # backend.electrical.layout.wiring_layout(), or None: no harness
    _glow: dict[int, np.ndarray] = field(default_factory=dict)  # material -> its own colour

    def __post_init__(self) -> None:
        start = {name: True for name in self.settings["keys"]} | {"wiring": self.settings["wiring"]["shown_at_start"]}
        self.shown = start | self.shown
        self._glow = {m: self.model.mat_rgba[m].copy() for m in range(self.model.nmat) if self.model.mat_emission[m] > 0}

    def key(self, keycode: int) -> None:
        """Toggle a gizmo when its key is pressed (the viewer passes key codes; letters/digits are ASCII)."""
        for name, key in self.settings["keys"].items():
            if keycode == ord(key):
                self.shown[name] = not self.shown[name]

    def tint(self, tick: Optional[Tick]) -> None:
        """Glowing materials in the verdict's colour, or their own when the tint is off."""
        colour = None
        if self.shown["verdict_tint"] and tick is not None:
            colour = np.array(self.settings["verdict_tint"][tick.status.verdict.name])
        for material, own in self._glow.items():
            self.model.mat_rgba[material] = own if colour is None else colour

    def draw(self, scene: mujoco.MjvScene, world: SuitWorld, tick: Optional[Tick]) -> None:
        """Replace the scene's gizmo geoms with this tick's halo and arrows."""
        scene.ngeom = 0
        if tick is None:
            return
        if self.shown["braking_halo"]:
            self._halo(scene, tick)
        if self.shown["thrust"]:
            self._arrows(scene, world, tick)
        if self.shown["wiring"] and self.wiring is not None:
            self._wiring(scene, world)

    def _wiring(self, scene: mujoco.MjvScene, world: SuitWorld) -> None:
        """The harness's parts as boxes and its cables as capsules, each riding its segment's body."""
        style, place = self.settings["wiring"], _placer(world)
        for part in self.wiring["parts"]:
            if scene.ngeom < scene.maxgeom:
                centre, frame = place(part["segment"], part["at"])
                size = np.abs(to_mujoco(np.asarray(part["size_m"], float))) / 2.0
                geom = scene.geoms[scene.ngeom]
                mujoco.mjv_initGeom(geom, mujoco.mjtGeom.mjGEOM_BOX, size, centre, frame.ravel(),
                                    np.asarray(style["part_color"][part["kind"]], np.float32))
                scene.ngeom += 1
        for cable in self.wiring["cables"]:
            points = [place(segment, point)[0] for segment, point in cable["points"]]
            for start, end in zip(points, points[1:]):
                if scene.ngeom < scene.maxgeom:
                    _capsule(scene, start, end, style["cable_width_m"], style["cable_color"][cable["class"]])

    def _halo(self, scene: mujoco.MjvScene, tick: Tick) -> None:
        """A disc at the limiter's stopping altitude, under the suit, coloured by its margin."""
        status, halo = tick.status, self.settings["braking_halo"]
        if status.braking_toward == Barrier.BARRIER_UNSPECIFIED or scene.ngeom >= scene.maxgeom:
            return
        position = np.array(tick.state.position_m, dtype=float)
        position[1] = _halo_altitude(status, 0.5 * halo["thickness_m"])  # Y up: the suit's position is its soles
        share = min(max(status.braking_margin_m / halo["warn_margin_m"], 0.0), 1.0)  # 1 safe .. 0 must brake
        colour = np.add(np.multiply(halo["safe_color"], share), np.multiply(halo["alert_color"], 1.0 - share))
        geom = scene.geoms[scene.ngeom]
        size = np.array([halo["radius_m"], 0.5 * halo["thickness_m"], 0.0])  # model-style: radius, half-height
        mujoco.mjv_initGeom(geom, mujoco.mjtGeom.mjGEOM_CYLINDER, size, to_mujoco(position), np.eye(3).ravel(),
                            colour.astype(np.float32))
        scene.ngeom += 1

    def _arrows(self, scene: mujoco.MjvScene, world: SuitWorld, tick: Tick) -> None:
        arrows = self.settings["thrust_arrows"]
        origin = world.data.xipos[world.body_id].copy()
        weight = world.spec["mass_kg"] * world.spec["gravity_m_s2"]
        for force, colour in ((tick.requested_n, arrows["requested_color"]), (tick.status.thrust_n, arrows["applied_color"])):
            if force is not None and np.linalg.norm(force) > 0.0 and scene.ngeom < scene.maxgeom:
                tip = origin + to_mujoco(force) / weight * arrows["metres_per_weight"]
                _arrow(scene, origin, tip, arrows["width_m"], colour)


def _halo_altitude(status: Any, half_thickness: float) -> float:
    """The disc's centre: at the stopping altitude, but never past the boundary it is measured
    against (the status gives both: boundary = stop -/+ margin), resting on the suit's side of it.
    A stop beyond the floor so draws on the floor, in alert colour, rather than hidden under it."""
    floor = status.braking_toward == Barrier.BARRIER_FLOOR
    boundary = status.stopping_altitude_m - status.braking_margin_m if floor else status.stopping_altitude_m + status.braking_margin_m
    if floor:
        return max(status.stopping_altitude_m, boundary) + half_thickness
    return min(status.stopping_altitude_m, boundary) - half_thickness


def _arrow(scene: mujoco.MjvScene, start: np.ndarray, end: np.ndarray, width: float, rgba) -> None:
    geom = scene.geoms[scene.ngeom]
    mujoco.mjv_initGeom(geom, mujoco.mjtGeom.mjGEOM_ARROW, np.zeros(3), np.zeros(3), np.zeros(9),
                        np.asarray(rgba, dtype=np.float32))
    mujoco.mjv_connector(geom, mujoco.mjtGeom.mjGEOM_ARROW, width, start, end)
    scene.ngeom += 1


def _placer(world: SuitWorld) -> Any:
    """place(segment, rest point) -> (world point, body rotation) on this frame's pose of that segment."""
    found = {s.name: s for s in skeleton.segments(world.spec)}
    rest = origins(world.spec)

    def place(segment: str, point: Any) -> tuple[np.ndarray, np.ndarray]:
        body = world.model.body(body_name(found[segment])).id
        frame = world.data.xmat[body].reshape(3, 3)
        local = to_mujoco(np.asarray(point, float) - rest[segment])
        return world.data.xpos[body] + frame @ local, frame
    return place


def _capsule(scene: mujoco.MjvScene, start: np.ndarray, end: np.ndarray, width: float, rgba) -> None:
    geom = scene.geoms[scene.ngeom]
    mujoco.mjv_initGeom(geom, mujoco.mjtGeom.mjGEOM_CAPSULE, np.zeros(3), np.zeros(3), np.zeros(9),
                        np.asarray(rgba, dtype=np.float32))
    mujoco.mjv_connector(geom, mujoco.mjtGeom.mjGEOM_CAPSULE, width, start, end)
    scene.ngeom += 1
