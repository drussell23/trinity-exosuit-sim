"""
design.py -- the Trinity Exosuit generated from its visual profile, in pure Python (no Blender).

generate(profile, skeleton) turns config/suit_visual_profile.yaml (already
checked by backend/visual_profile.py) into finished parts, every vertex in suit
coordinates (metres, Z up, facing -Y, origin at the centre of the soles), and
the armature that moves them. `skeleton` is backend.skeleton.rig(suit spec): the
suit's height and its bones, which the physics flies (decision D1):

- Layer 1: each body chain lofted through its anatomical sections, cut at its
  joints into body segments;
- Layer 2: armour plates floating off a chain's surface; hairline light seams
  recessed between the layers; the stepped Delta at the sternum; machined details;
- hands: each digit a chain of armoured bones curled joint by joint, a joint ball
  (glove) between bones, placed in its arm chain's frame;
- rig: one bone per body segment, the skeleton's, each proven to meet its chain's
  centres at its two joints within rig_fit_m, so the joints where the body is cut
  are the joints where it bends, in the look and in the physics.

Right-side parts are mirrored to the left (segment *_r becomes *_l). Every name
the profile cross-references (chains, joints, segments, materials, bones) is
resolved here: a dangling one raises DesignError naming it. Lengths in the
profile are for nominal_height_m and are scaled to the skeleton's height.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import Any, Iterator, Mapping, Optional, Sequence

import numpy as np

import collar
import dome_chart as dc
import geometry as g
import polygon_plate as pp

RIGHT, LEFT = "_r", "_l"


class DesignError(ValueError):
    """The profile names something it does not define, or leaves a segment without a bone."""


@dataclass(frozen=True)
class Part:
    name: str
    segment: str
    material: str
    mesh: g.Mesh
    feature_m: Optional[float] = None  # its smallest feature, when copies are merged (a bolt ring): caps its chamfer
    origin: str = ""                   # what made it, "family:name[:kind]": the build's triangle report groups by it
    extent_m: Optional[float] = None   # the largest size of one of its pieces (a bolt, not its ring): sets its bevel's segments
    creases: Optional[tuple[tuple[int, int], ...]] = None   # the only edges (vertex pairs) that may be chamfered and
                                                            # shaded sharp past smooth_angle_deg; None: any edge
    uv: Optional[tuple] = None         # per face, per corner: its place in the part's own flat map (m); None: projected


@dataclass(frozen=True)
class Bone:
    name: str
    head: g.Vec
    tail: g.Vec
    parent: Optional[str]


@dataclass(frozen=True)
class Suit:
    parts: list[Part]
    bones: list[Bone]

    @property
    def segments(self) -> set[str]:
        return {part.segment for part in self.parts}


class Chain:
    """A body chain: its anatomy profile, joints, and the frame (origin, pose) it is placed in."""

    def __init__(self, spec: Mapping[str, Any]):
        self.spec, self.name = spec, spec["name"]
        self.profile = g.Profile1D(spec["sections"])
        self.joints = spec["joints"]
        self.matrix = g.euler(0.0, spec["pose_deg"], 0.0)
        self.origin = tuple(spec["origin"])

    def joint(self, name: str) -> float:
        if name not in self.joints:
            raise DesignError(f"chain {self.name} has no joint {name!r} (it has {sorted(self.joints)})")
        return self.joints[name]

    def place(self, mesh: g.Mesh) -> g.Mesh:
        return g.transform(mesh, self.matrix, self.origin)  # type: ignore[arg-type]

    def centre(self, joint: str) -> g.Vec:
        """The chain's centre line at a joint, in suit coordinates."""
        z = self.joint(joint)
        section = self.profile(z)
        return g.translate_point(g.apply(self.matrix, (section[3], section[4], z)), self.origin)


def mirrored_name(name: str) -> str:
    return name[: -len(RIGHT)] + LEFT if name.endswith(RIGHT) else name


def side_free(name: str) -> str:
    """A name without its side: thigh_r and thigh_l are both thigh."""
    for side in (RIGHT, LEFT):
        if name.endswith(side):
            return name[: -len(side)]
    return name


def _sides(part: Part, mirror: bool) -> Iterator[Part]:
    """The part, and when mirrored its left twin (named and segmented for that side)."""
    if not mirror:
        yield part
        return
    yield replace(part, name=part.name + RIGHT)
    yield replace(part, name=part.name + LEFT, segment=mirrored_name(part.segment), mesh=g.mirror_x(part.mesh),
                  uv=None if part.uv is None else tuple(tuple((-u, v) for u, v in reversed(f)) for f in part.uv))


def _chain(chains: Mapping[str, Chain], name: str) -> Chain:
    if name not in chains:
        raise DesignError(f"unknown chain {name!r} (chains: {sorted(chains)})")
    return chains[name]


def body_parts(chains: Mapping[str, Chain], geometry: Mapping[str, float]) -> Iterator[Part]:
    """Layer 1: each chain lofted between the joints of each of its segments."""
    for chain in chains.values():
        low, high = chain.profile.span
        facets = chain.spec["facets"] or geometry["body_facets"]
        for cut in chain.spec["segments"]:
            z0, z1 = sorted((chain.joint(cut["from"]), chain.joint(cut["to"])))
            z0, z1 = max(z0, low), min(z1, high)
            if z1 <= z0:
                raise DesignError(f"chain {chain.name}: segment {cut['segment']} lies outside its sections")
            mesh = chain.place(g.chain_loft(chain.profile, z0, z1, geometry["station_spacing_m"], facets, geometry["loft_tolerance_m"]))
            part = Part(f"{chain.name}_{cut['segment'].removesuffix(RIGHT)}", cut["segment"], chain.spec["material"], mesh,
                        origin=f"body:{chain.name}")
            yield from _sides(part, chain.spec["mirror"])


def _plate(spec: Mapping[str, Any], gap: float, geometry: Mapping[str, Any], gap_top: Optional[float] = None) -> g.Plate:
    """The geometry engine's plate for a profile plate (gap already resolved); edge_m and edge_ratio, the
    thickness taper from crown to rim, fall back to the geometry section's."""
    top, edge = spec.get("deg_top"), spec.get("edge_m")
    ratio = spec.get("edge_ratio")
    return g.Plate((min(spec["z"]), max(spec["z"])), tuple(spec["deg"]), gap, spec["thickness"],  # type: ignore[arg-type]
                   geometry["plate_edge_m"] if edge is None else edge, geometry["plate_edge_ratio"] if ratio is None else ratio,
                   tuple(top) if top else None, spec.get("chevron") or 0.0, spec.get("skew") or 0.0,
                   spec.get("outline_n") or geometry.get("plate_outline_n"), spec.get("crown") or 0.0, spec.get("facets"),
                   spec.get("facet_softness") or 0.0, gap_top)


def _plate_mesh(chain: Chain, plate: g.Plate, geometry: Mapping[str, Any]) -> g.Mesh:
    return chain.place(g.shell(chain.profile, plate, geometry["plate_row_spacing_m"], geometry["plate_column_spacing_m"]))


def _standoff(plate: Mapping[str, Any], plates: Mapping[str, Mapping[str, Any]], geometry: Mapping[str, Any]) -> float:
    """A plate's gap off the body, or with `rests_on`, its gap off that plate's outer face at the trim's own
    height (a trim lying on a leaning lame follows its lean)."""
    base = plate["rests_on"]
    if base is None:
        return plate["gap"]
    if base not in plates or plates[base]["chain"] != plate["chain"]:
        raise DesignError(f"plate {plate['name']}: rests on {base!r}, which is no plate on chain {plate['chain']!r}")
    under = plates[base]
    low, high = min(under["z"]), max(under["z"])
    v = min(max((0.5 * sum(plate["z"]) - low) / (high - low), 0.0), 1.0)
    shell = _plate(under, _standoff(under, plates, geometry), geometry, under["gap_top"])
    return g.standoff(shell, v) + under["thickness"] + plate["gap"]


def plate_parts(profile: Mapping[str, Any], chains: Mapping[str, Chain]) -> Iterator[Part]:
    """Layer 2: armour off the body, razor-edged: a shell offset from the chain's (sculpted) surface along
    its normals, so every muscle under it reads through it."""
    geometry, plates = profile["geometry"], {p["name"]: p for p in profile["plates"]}
    for plate in profile["plates"]:
        shell = _plate(plate, _standoff(plate, plates, geometry), geometry, plate["gap_top"])
        mesh = _plate_mesh(_chain(chains, plate["chain"]), shell, geometry)
        yield from _sides(Part(plate["name"], plate["segment"], plate["material"], mesh, origin=f"plate:{plate['name']}"),
                          plate["mirror"])


def panel_parts(profile: Mapping[str, Any], chains: Mapping[str, Chain]) -> Iterator[Part]:
    """Layer 2b: panels drawn on an orthographic view of a chain (as the reference sheets draw
    them) and projected onto it: curved plate breaks and bands over a dome that angle spans cannot follow."""
    geometry = profile["geometry"]
    for spec in profile["panels"]:
        chain = _chain(chains, spec["chain"])
        panel = g.Panel(spec["view"], tuple(spec["u"]), tuple(spec["v"]), spec["gap"], spec["thickness"],  # type: ignore[arg-type]
                        tuple(spec["taper"]), spec["chevron"], spec["arch"], spec["skew"], spec["crown"],  # type: ignore[arg-type]
                        spec.get("outline_n") or geometry.get("plate_outline_n"), spec["lean"])
        mesh = chain.place(g.projected(chain.profile, panel, geometry["plate_row_spacing_m"], geometry["plate_column_spacing_m"]))
        yield from _sides(Part(spec["name"], spec["segment"], spec["material"], mesh, origin=f"panel:{spec['name']}"),
                          spec["mirror"])


def _tuning(geometry: Mapping[str, Any], spec: Mapping[str, Any]) -> pp.Tuning:
    """The engine's settings, with the plate's own spacings over the geometry section's."""
    base, own = geometry["polygon_plate"], spec["spacing"] or {}
    pick = lambda key, default: default if own.get(key) is None else own[key]  # noqa: E731
    return pp.Tuning(pick("interior_m", base["interior_spacing_m"]), pick("boundary_m", base["boundary_spacing_m"]),
                     pick("groove_m", base["groove_spacing_m"]), base["min_wall_ratio"], base["max_offset_to_radius"],
                     base["max_span_deg"], base["conform_passes"], base["lift_passes"], base["sliver_area_ratio"],
                     base["ring_first_m"], base["ring_growth"], base["max_chord_error_m"], base["max_straight_step_m"],
                     base["max_surface_gap_m"], _dome(base["tangent"]))


def _dome(tangent: Mapping[str, Any]) -> dc.DomeTuning:
    return dc.DomeTuning(tangent["table_step_m"], tangent["reach_m"], tangent["march_step_m"], tangent["bisect"],
                         tangent["stencil_m"], tangent["max_tilt_deg"])


def _polygon_host(spec: Mapping[str, Any], made: Mapping[str, "PlateBuilt"], chain: str) -> "PlateBuilt":
    """The built plate a polygon plate rests on: named before it in the list, on the same chain."""
    host = made.get(spec["rests_on"])
    if host is None or host.chain != chain:
        raise DesignError(f"polygon plate {spec['name']}: rests on {spec['rests_on']!r}, no polygon plate before it on its chain")
    return host


def _check_polygon(spec: Mapping[str, Any]) -> None:
    if (spec["standoff_m"] is None) == (spec["rests_on"] is None):
        raise DesignError(f"polygon plate {spec['name']}: give exactly one of standoff_m and rests_on")
    if (spec["contour"] is None) == (spec["along"] is None) or (spec["along"] is not None and spec["rests_on"] is None):
        raise DesignError(f"polygon plate {spec['name']}: give exactly one of contour and along (along the plate it rests_on)")


@dataclass(frozen=True)
class PlateBuilt:
    """A polygon plate made: its chain's name, its shape, the settings it was built with and the solid."""
    chain: str
    plate: pp.PolygonPlate
    tuning: pp.Tuning
    solid: pp.Solid


def polygon_plate(spec: Mapping[str, Any], made: Mapping[str, PlateBuilt], geometry: Mapping[str, Any],
                  chain: Chain) -> pp.PolygonPlate:
    """A plate's shape: standing standoff_m off the body, or gap_m off the face, under its own contour, of the
    plate it rests on; the contour drawn (cut to pocket_z's heights, if given), or run `along` that plate's edge
    (a hairline)."""
    _check_polygon(spec)
    base, contour, standoff, host = geometry["polygon_plate"], spec["contour"], spec["standoff_m"], 0.0
    tangent = None if spec["tangent"] is None else dc.Tangent(chain.joint(spec["tangent"]["from"]), tuple(spec["tangent"]["towards"]),
                                                                   spec["tangent"]["shape"], spec["tangent"].get("axis_deg"))
    pick = lambda key: base[key] if spec[key] is None else spec[key]  # noqa: E731
    if spec["rests_on"] is not None:
        under, line = _polygon_host(spec, made, spec["chain"]), spec["along"]
        if line is not None:
            contour = pp.ribbon(under.solid, line["from"], line["to"], line["inset_m"], line["width_m"])
        host = pp.face_under(under.plate, under.solid, contour, under.tuning)
        standoff = host + spec["gap_m"]
    if spec["pocket_z"] is not None:
        contour = pp.pocketed(contour, spec["pocket_z"])
    grooves = tuple(pp.Groove(tuple(map(tuple, gr["path"])), gr["width_m"], gr["depth_m"]) for gr in spec["grooves"])
    return pp.PolygonPlate(tuple(map(tuple, contour)), standoff, spec["thickness_m"], spec["crown_m"],  # type: ignore[arg-type]
                           pick("crown_reach_m"), pick("edge_m"), pick("edge_ratio"), grooves, host,
                           spec["undercut_m"], base["undercut_reach_m"] if spec["undercut_m"] else 0.0, tangent)


def _check_recess(spec: Mapping[str, Any], specs: Mapping[str, Mapping[str, Any]]) -> None:
    """A plate recessed under others (`recessed_under`): its outer face (standoff + thickness + crown off its chain's
    body) at least clearance_m under each named plate's underside (its standoff off the same body, along the same
    normals): the gap is radial and exact, and the plate never touches the edges over it."""
    recess = spec.get("recessed_under")
    if not recess:
        return
    outer = spec["standoff_m"] + spec["thickness_m"] + spec["crown_m"]
    for name in recess["plates"]:
        over = specs.get(name)
        if over is None or over["chain"] != spec["chain"] or over["rests_on"] or over["standoff_m"] is None:
            raise DesignError(f"polygon plate {spec['name']}: recessed under {name!r}, no plate standing off chain {spec['chain']}")
        if over["standoff_m"] - outer < recess["clearance_m"] - 1e-12:
            raise DesignError(f"polygon plate {spec['name']}: its face is {(over['standoff_m'] - outer) * 1000:.2f} mm under "
                              f"{name}'s underside, less than clearance_m {recess['clearance_m'] * 1000:.2f}")


def polygon_plates_built(profile: Mapping[str, Any], chains: Mapping[str, Chain]) -> dict[str, PlateBuilt]:
    """Every polygon plate by name, in order: one resting on another comes after it."""
    geometry, made, specs = profile["geometry"], {}, {s["name"]: s for s in profile["polygon_plates"]}
    for spec in profile["polygon_plates"]:
        _check_recess(spec, specs)
        tuning = _tuning(geometry, spec)
        try:
            plate = polygon_plate(spec, made, geometry, _chain(chains, spec["chain"]))
            made[spec["name"]] = PlateBuilt(spec["chain"], plate, tuning, pp.solid(_chain(chains, spec["chain"]).profile, plate, tuning))
        except pp.PlateError as error:
            raise DesignError(f"polygon plate {spec['name']}: {error}") from error
    return made


def polygon_plate_parts(profile: Mapping[str, Any], chains: Mapping[str, Chain]) -> Iterator[Part]:
    """Layer 2c: plates traced as polygons in a chain's (theta, z), grooves cut in (polygon_plate.py)."""
    made = polygon_plates_built(profile, chains)
    for spec in profile["polygon_plates"]:
        built = made[spec["name"]].solid
        part = Part(spec["name"], spec["segment"], spec["material"], _chain(chains, spec["chain"]).place(built.mesh),
                    origin=f"polyplate:{spec['name']}", creases=built.creases, uv=built.uv)
        yield from _sides(part, spec["mirror"])


def seam_parts(profile: Mapping[str, Any], chains: Mapping[str, Chain]) -> Iterator[Part]:
    """Hairlines just above the undersuit, under the plates: seen only through the gaps.

    A line is seams.material (the light) unless it names its own (an accent hairline)."""
    seams, geometry = profile["seams"], profile["geometry"]
    for index, line in enumerate(seams["lines"]):
        shell = _plate({**line, "thickness": seams["thickness"], "edge_m": 0.0}, seams["gap"], geometry)
        mesh = _plate_mesh(_chain(chains, line["chain"]), shell, geometry)
        material = line.get("material") or seams["material"]
        yield from _sides(Part(f"seam_{index}", line["segment"], material, mesh, origin=f"seam:{material}"), line["mirror"])


# Local +z (the extrusion) points out of the chest (-Y); local +y points up.
_FACING_FORWARD = g.euler(90.0, 0.0, 0.0)


def _rim_points(delta: Mapping[str, Any]) -> list[tuple[float, float]]:
    """(x, z) along the Delta's outer rim (step 0's outer outline), flush_with.rim_samples per side."""
    (cx, cz), count = delta["centre"], delta["flush_with"]["rim_samples"]
    corners = g.polygon(delta["steps"][0][0], delta["sides"], delta["phase_deg"])
    out = []
    for (ax, ay), (bx, by) in zip(corners, corners[1:] + corners[:1]):
        out += [(cx + ax + (bx - ax) * k / count, cz + ay + (by - ay) * k / count) for k in range(count)]
    return out


@dataclass(frozen=True)
class DeltaPlane:
    """The Delta's front plane, y = y0 + slope * (z - centre z) (x free: the chest is mirrored): the chest
    face's least-squares plane behind the Delta's rim, through the median rim point (a rim point landing on
    the plate's rolled inner edge, 12 mm behind its face, may not carry the whole Delta back with it)."""
    y0: float
    slope: float

    def at(self, z: float, cz: float) -> float:
        return self.y0 + self.slope * (z - cz)


def _rim_hits(delta: Mapping[str, Any], made: Mapping[str, Part]) -> list[tuple[float, float]]:
    """(z, y) of the named part's face (both twins), seen from the front, behind each rim point."""
    spec = delta["flush_with"]
    faces = [made[name] for name in (spec["part"], spec["part"] + RIGHT, spec["part"] + LEFT) if name in made]
    if not faces:
        raise DesignError(f"delta: no part {spec['part']!r} to sit flush with")
    casters = [g.Caster(part.mesh) for part in faces]
    hits = [(z, hit - CAST_FROM_M) for x, z in _rim_points(delta) for caster in casters
            if (hit := caster.first_hit((x, -CAST_FROM_M, z), (0.0, 1.0, 0.0))) is not None]
    if len({round(z, 9) for z, _ in hits}) < 2:
        raise DesignError(f"delta: {spec['part']} has too little face behind the Delta's rim to sit flush with")
    return hits


def _flush(delta: Mapping[str, Any], made: Mapping[str, Part]) -> DeltaPlane:
    """The Delta's front plane. Read at one point, an upright Delta in a chest leaning back 28 degrees stood
    out of the side outline at its top; tilted to the face's plane, it sits in the chest all round, as the
    sheets draw it."""
    cz = delta["centre"][1]
    z, y = (np.array(v) for v in zip(*_rim_hits(delta, made)))
    slope, y0 = np.polyfit(z - cz, y, 1)
    return DeltaPlane(float(y0 + np.median(y - (y0 + slope * (z - cz)))), float(slope))


def _delta_pose(delta: Mapping[str, Any], plane: DeltaPlane, back: float, depth: float) -> tuple[g.Matrix, g.Vec]:
    """Rotation and offset placing a solid extruded along local +z (out of the chest, local +y up) so its
    front face lies `back` behind the plane along the plane's normal and its body runs `depth` further in."""
    (cx, cz), tilt = delta["centre"], math.atan(plane.slope)
    inward = back + depth
    return (g.compose(g.euler(-math.degrees(tilt), 0.0, 0.0), _FACING_FORWARD),
            (cx, plane.y0 + math.cos(tilt) * inward, cz - math.sin(tilt) * inward))


def delta_parts(delta: Mapping[str, Any], made: Mapping[str, Part]) -> Iterator[Part]:
    """Stepped frames sinking into the chest, each smaller and deeper; a light at the bottom. Its front
    plane is the chest plate's face behind its rim (_flush), wherever that plate's fit puts it: each step's
    front face lies `back` behind that plane (a negative `back` stands proud of it) and its body runs
    `depth` further in."""
    plane = _flush(delta, made)
    for index, (outer, inner, back, depth, material) in enumerate(delta["steps"]):
        mesh = g.frame(g.polygon(outer, delta["sides"], delta["phase_deg"]),
                       g.polygon(inner, delta["sides"], delta["phase_deg"]), depth)
        yield Part(f"delta_step_{index}", delta["segment"], material,
                   g.transform(mesh, *_delta_pose(delta, plane, back, depth)), origin="delta:step")
    radius, back, depth, material = delta["core"]
    outline = g.polygon(radius, delta["sides"], delta["phase_deg"])
    pose = _delta_pose(delta, plane, back, depth)
    face = g.transform(g.Mesh([(x, y, depth) for x, y in outline], []), *pose).vertices
    _check_core_clear(face, delta, made)
    yield Part("delta_core", delta["segment"], material, g.transform(g.prism(outline, depth), *pose), origin="delta:core")


def _check_core_clear(face: Sequence[g.Vec], delta: Mapping[str, Any], made: Mapping[str, Part]) -> None:
    """The light at the Delta's bottom must stand core_clearance_m clear of the body behind it at every
    corner of its face and every edge's middle (seen from the front): buried in a body the chest's fit
    pushed forward, the body shows through it (and its bake takes the body's colour)."""
    corners = list(face)
    probes = corners + [tuple((a[k] + b[k]) / 2 for k in range(3)) for a, b in zip(corners, corners[1:] + corners[:1])]
    bodies = [g.Caster(p.mesh) for p in made.values() if p.origin.startswith("body:") and p.segment == delta["segment"]]
    for x, y, z in probes:
        for body in bodies:
            hit = body.first_hit((x, -CAST_FROM_M, z), (0.0, 1.0, 0.0))
            if hit is not None and hit - CAST_FROM_M < y + delta["core_clearance_m"]:
                raise DesignError(f"delta: its core's face is {1000 * (hit - CAST_FROM_M - y):.1f} mm clear of the body at "
                                  f"x {x:.3f}, z {z:.3f} (negative: inside it); wants {1000 * delta['core_clearance_m']:.1f} mm: less core back")


def _transpose(matrix: g.Matrix) -> g.Matrix:
    return tuple(tuple(matrix[r][c] for r in range(3)) for c in range(3))  # type: ignore[return-value]


SEAT_HEIGHTS = 9   # where a seat reads the surface across its reach: the centre and evenly either side


def seated(at: Sequence[float], seat: Optional[Mapping[str, Any]], chains: Mapping[str, Chain], frame: Optional[str]) -> g.Vec:
    """`at` seated on a body chain: moved along the chain's outward surface normal (at its own height, round
    the outline at seat.deg) until it is seat.lift out from the outermost surface within seat.reach above or
    below it (a drum's footprint: it clears the body across its face, not only at its centre), so whatever
    sits there follows the body's shape. `at` is in chain `frame`'s coordinates when one is named (it must be
    the seat's chain), else in suit coordinates. No seat: `at` unchanged."""
    if seat is None:
        return tuple(at)  # type: ignore[return-value]
    chain = _chain(chains, seat["chain"])
    if frame is not None and frame != chain.name:
        raise DesignError(f"a seat on chain {chain.name} for a part placed in chain {frame}'s frame")
    local = tuple(at) if frame else g.apply(_transpose(chain.matrix), tuple(a - o for a, o in zip(at, chain.origin)))
    nx, ny = g.outward_normal(chain.profile(local[2]), seat["deg"])
    reach = [local[2] + seat["reach"] * (2.0 * k / (SEAT_HEIGHTS - 1) - 1.0) for k in range(SEAT_HEIGHTS)]
    surface = max((px - local[0]) * nx + (py - local[1]) * ny
                  for px, py in (g.section_point(chain.profile(z), seat["deg"]) for z in reach))
    step = surface + seat["lift"]
    moved = (local[0] + step * nx, local[1] + step * ny, local[2])
    return moved if frame else g.translate_point(g.apply(chain.matrix, moved), chain.origin)  # type: ignore[arg-type]


def piece_parts(profile: Mapping[str, Any], chains: Mapping[str, Chain]) -> Iterator[Part]:
    """Machined details: lofts through rings, tilted, moved (seated on a chain's surface if a seat is
    given), and placed in a chain's frame if named."""
    for piece in profile["pieces"]:
        rings = [g.ring((hx, hy, hy, cx, cy, piece["n"]), z, piece["facets"]) for z, hx, hy, cx, cy in piece["rings"]]
        mesh = g.loft(sorted(rings, key=lambda r: r[0][2]))
        if piece["tilt"] is not None:
            mesh = g.transform(mesh, g.euler(*piece["tilt"]))
        if piece["seat"] is not None and piece["at"] is None:
            raise DesignError(f"piece {piece['name']}: a seat needs an at")
        if piece["at"] is not None:
            mesh = g.translate(mesh, seated(piece["at"], piece["seat"], chains, piece["chain"]))
        if piece["chain"] is not None:
            mesh = _chain(chains, piece["chain"]).place(mesh)
        yield from _sides(Part(piece["name"], piece["segment"], piece["material"], mesh, origin=f"piece:{piece['name']}"),
                          piece["mirror"])


def _kind(kinds: Mapping[str, Any], name: str) -> g.Mesh:
    if name not in kinds:
        raise DesignError(f"unknown hardware kind {name!r} (kinds: {sorted(kinds)})")
    return g.stack(kinds[name])


CAST_FROM_M = 2.0   # a snapping ray starts this far out: outside any part of the suit

# Each view's (right, up, into): the directions a reader of the view sees as right and up, and the
# direction a cast travels into the suit. A side view looks at the suit's right side (from -x).
VIEW_AXES = {"front": ((1, 0, 0), (0, 0, 1), (0, 1, 0)), "back": ((-1, 0, 0), (0, 0, 1), (0, -1, 0)),
             "side": ((0, -1, 0), (0, 0, 1), (1, 0, 0)), "top": ((1, 0, 0), (0, 1, 0), (0, 0, -1))}
# Where [u, v] of a view sits in the suit's frame (the panels' convention), as (u axis, v axis).
VIEW_PLANE = {"front": ((1, 0, 0), (0, 0, 1)), "back": ((1, 0, 0), (0, 0, 1)),
              "side": ((0, 1, 0), (0, 0, 1)), "top": ((1, 0, 0), (0, 1, 0))}


def grid(box: Sequence[float], counts: Sequence[int]) -> np.ndarray:
    """counts[0] x counts[1] points evenly over a box (x0, x1, y0, y1), its edges included."""
    xs, ys = np.linspace(box[0], box[1], int(counts[0])), np.linspace(box[2], box[3], int(counts[1]))
    return np.array([(x, y) for x in xs for y in ys])


def calm(target: g.Caster, starts: np.ndarray, into: Sequence[float], spots: np.ndarray, tol: float, what: str) -> None:
    """A calm face under a footprint: every ray (from starts, along into) lands on the target, and where they land
    fits a smooth patch (a quadric over the footprint's spots) to within tol. A rolled rim, a chamfer or a groove
    under it breaks the fit; a plate's curve does not."""
    hits = [target.hit(tuple(start), tuple(into)) for start in starts]
    if any(h is None for h in hits):
        raise DesignError(f"{what} hangs off the part it is on")
    depth, a, b = np.array([h[0] for h in hits]), spots[:, 0], spots[:, 1]   # type: ignore[index]
    fit = np.column_stack([np.ones(len(a)), a, b, a * a, a * b, b * b])
    coef = np.linalg.lstsq(fit, depth, rcond=None)[0]
    worst = float(np.abs(fit @ coef - depth).max())
    if worst > tol:
        raise DesignError(f"{what} straddles a rim, chamfer or groove: the face under it departs {worst * 1000:.2f} mm "
                          f"from a smooth patch (calm_faces.max_relief_m {tol * 1000:.2f})")


def _calm_seat(chain: Chain, point: g.Vec, frame: g.Matrix, kind: g.Mesh, target: g.Caster, faces: Mapping[str, Any],
               name: str) -> None:
    """A seated copy's footprint (its kind's extent across its face, as spun) on a calm face of the part it sits on."""
    low, high = g.bounds(kind)
    spots = grid((low[0], high[0], low[1], high[1]), faces["grid"])
    axes = np.array(frame, float).T
    local = [tuple(np.asarray(point) + axes[0] * a + axes[1] * b + axes[2] * CAST_FROM_M) for a, b in spots]
    starts = np.array(chain.place(g.Mesh(local + [tuple(point)], [])).vertices)
    into = starts[-1] - chain.place(g.Mesh([tuple(np.asarray(point) + axes[2])], [])).vertices[0]
    calm(target, starts[:-1], into / np.linalg.norm(into), spots, faces["max_relief_m"], f"hardware {name}")


def _on_surface(chain: Chain, spec: Mapping[str, Any], kind: g.Mesh, target: Optional[g.Caster],
                faces: Mapping[str, Any]) -> g.Mesh:
    """One copy of `kind` at each [u, v] of a view, flat on the chain's surface and raised by `lift`; with a
    target part (`sits_on`), raised by `lift` above that part's outer surface where the copy's normal meets it,
    and, if the placement asks (`calm`), on a calm face of it."""
    floor, mesh = g.widest(chain.profile), g.Mesh([], [])
    spin = g.euler(0.0, 0.0, spec["spin_deg"])
    for u, v in spec["at"]:
        point, frame = g.surface_frame(chain.profile, spec["view"], u, v, floor)
        if target is not None:
            point, frame = _seat(chain, point, frame, target, spec["name"])
        if target is not None and spec["calm"]:
            _calm_seat(chain, point, frame, g.transform(kind, spin), target, faces, spec["name"])
        mesh = mesh + g.transform(g.transform(g.translate(kind, (0.0, 0.0, spec["lift"])), spin), frame, point)
    return mesh


def _seat(chain: Chain, point: g.Vec, frame: g.Matrix, target: g.Caster, name: str) -> tuple[g.Vec, g.Matrix]:
    """Where the frame's normal from `point` meets the target's outer surface, and a frame flat on that face
    (its normal the face's, its x the old x laid onto it), in the chain's own coordinates."""
    normal = tuple(row[2] for row in frame)
    outside = tuple(p + CAST_FROM_M * n for p, n in zip(point, normal))
    start, end = chain.place(g.Mesh([outside, point], [])).vertices   # type: ignore[list-item]
    direction = tuple((e - s) / CAST_FROM_M for s, e in zip(start, end))
    found = target.hit(start, direction)   # type: ignore[arg-type]
    if found is None:
        raise DesignError(f"hardware {name}: a copy is not over the part it is on")
    distance, face = found
    seat = tuple(p + (CAST_FROM_M - distance) * n for p, n in zip(point, normal))
    local = g.apply(tuple(zip(*chain.matrix)), face)   # type: ignore[arg-type]   # the chain's rotation undone
    return seat, g.frame_on(local, tuple(row[0] for row in frame))  # type: ignore[arg-type,return-value]


def _on_ring(spec: Mapping[str, Any], kind: g.Mesh, chains: Mapping[str, Chain]) -> g.Mesh:
    """`count` copies of `kind` round a circle (a pivot disc's bolt ring), its plane turned by `tilt`, its
    centre seated on a chain's surface if the ring names a seat."""
    ring, mesh = spec["ring"], g.Mesh([], [])
    turn, centre = g.euler(*ring["tilt"]), seated(ring["at"], ring["seat"], chains, spec["chain"])
    for k in range(ring["count"]):
        angle = math.radians(ring["phase_deg"] + 360.0 * k / ring["count"])
        local = (ring["radius"] * math.cos(angle), ring["radius"] * math.sin(angle), spec["lift"])
        placed = g.translate(g.transform(kind, g.euler(0.0, 0.0, spec["spin_deg"])), local)
        mesh = mesh + g.translate(g.transform(placed, turn), centre)
    return mesh


def _on_spots(spec: Mapping[str, Any], kind: g.Mesh) -> g.Mesh:
    """One copy of `kind` at each fixed point, all turned by one tilt (tread bars, knuckle guards)."""
    turn, mesh = g.euler(*spec["spots"]["tilt"]), g.Mesh([], [])
    spun = g.transform(g.translate(kind, (0.0, 0.0, spec["lift"])), g.euler(0.0, 0.0, spec["spin_deg"]))
    for point in spec["spots"]["at"]:
        mesh = mesh + g.transform(spun, turn, tuple(point))  # type: ignore[arg-type]
    return mesh


def _placed(spec: Mapping[str, Any], kind: g.Mesh, chains: Mapping[str, Chain], target: Optional[g.Caster],
            faces: Mapping[str, Any]) -> g.Mesh:
    """The copies of `kind` one placement asks for: exactly one of view + at, ring, or spots."""
    modes = [spec["at"] is not None, spec["ring"] is not None, spec["spots"] is not None]
    if sum(modes) != 1:
        raise DesignError(f"hardware {spec['name']}: give exactly one of view and at, ring, or spots")
    if spec["at"] is not None:
        if spec["chain"] is None or spec["view"] is None:
            raise DesignError(f"hardware {spec['name']}: a surface placement needs a chain and a view")
        chain = _chain(chains, spec["chain"])
        return chain.place(_on_surface(chain, spec, kind, target, faces))
    mesh = _on_ring(spec, kind, chains) if spec["ring"] is not None else _on_spots(spec, kind)
    return _chain(chains, spec["chain"]).place(mesh) if spec["chain"] else mesh


def _target(spec: Mapping[str, Any], made: Mapping[str, Part]) -> Optional[g.Caster]:
    """The part a surface placement sits on (`sits_on`, its right twin when mirrored), or None."""
    if spec["sits_on"] is None:
        return None
    for name in (spec["sits_on"] + RIGHT, spec["sits_on"]):
        if name in made:
            return g.Caster(made[name].mesh)
    raise DesignError(f"hardware {spec['name']}: no part {spec['sits_on']!r} to sit on")


def hardware_parts(profile: Mapping[str, Any], chains: Mapping[str, Chain], made: Mapping[str, Part]) -> Iterator[Part]:
    """Layer 4: bolts, washers, grilles and tread from hardware.kinds, set flat on a chain's surface
    at points of an orthographic view (like the panels) and snapped onto the part they sit on, round a
    ring (a pivot disc's bolts), or at fixed points. Visual only, like every part here: the physics never sees them."""
    hardware = profile["hardware"]
    for spec in hardware["placements"]:
        kind = _kind(hardware["kinds"], spec["kind"])
        target = _target(spec, made)
        if target is not None:
            must_be_calm(spec, spec["segment"], profile["calm_faces"])
        mesh = _placed(spec, kind, chains, target, profile["calm_faces"])
        low, high = g.bounds(kind)
        sizes = [b - a for a, b in zip(low, high)]
        part = Part(spec["name"], spec["segment"], spec["material"], mesh, min(sizes), f"hardware:{spec['name']}:{spec['kind']}",
                    max(sizes))
        yield from _sides(part, spec["mirror"])


def tube_parts(profile: Mapping[str, Any], chains: Mapping[str, Chain]) -> Iterator[Part]:
    """Pistons, rods and cables: tubes swept through points (in a chain's frame if named). A piston
    across a joint is two tubes, the body on one segment and the rod on the other, so it telescopes."""
    for spec in profile["hardware"]["tubes"]:
        mesh = g.tube([tuple(p) for p in spec["points"]], spec["radius"], spec["facets"])  # type: ignore[misc]
        if spec["chain"] is not None:
            mesh = _chain(chains, spec["chain"]).place(mesh)
        part = Part(spec["name"], spec["segment"], spec["material"], mesh, 2.0 * spec["radius"], f"tube:{spec['name']}")
        yield from _sides(part, spec["mirror"])


def _bone_plate(plate: Mapping[str, Any], length: float, half_width: float, half_thickness: float) -> g.Mesh:
    """An armour plate on a bone's back (-x, away from the palm), over the middle of its length."""
    margin = 0.5 * (1.0 - plate["length_share"]) * length
    inner = -half_thickness + plate["embed"]
    return g.stack([[4, 0.5 * plate["thickness"], plate["width_scale"] * half_width,
                     inner - 0.5 * plate["thickness"], 0.0, -length + margin, -margin]])


def _digit(hand: Mapping[str, Any], digit: Mapping[str, Any]) -> Iterator[tuple[str, str, g.Mesh]]:
    """One digit in its chain's frame, as (name, material, mesh): a joint ball, then the bone from it.

    The digit leaves its base down the arm (-z), splayed about x; each bone curls about its
    own y toward the palm (+x) by its curl, so the joints compound into a relaxed hand."""
    turn, at = g.euler(digit["splay_deg"], 0.0, 0.0), tuple(digit["base"])
    for index, (length, half_width, half_thickness, curl) in enumerate(digit["bones"]):
        turn = g.compose(turn, g.euler(0.0, -curl, 0.0))
        ball = g.knob(hand["joint_scale"] * min(half_width, half_thickness), hand["facets"])
        yield f"{digit['name']}_joint_{index}", hand["joint_material"], g.translate(ball, at)  # type: ignore[arg-type]
        bone = g.phalanx(length, half_width, half_thickness, hand["n"], hand["facets"], hand["end_share"],
                         hand["end_scale"])
        yield f"{digit['name']}_{index}", digit["material"], g.transform(bone, turn, at)  # type: ignore[arg-type]
        if hand["plate"] is not None:
            plate = _bone_plate(hand["plate"], length, half_width, half_thickness)
            yield f"{digit['name']}_plate_{index}", hand["plate"]["material"], g.transform(plate, turn, at)  # type: ignore[arg-type]
        at = g.translate_point(g.apply(turn, (0.0, 0.0, -length)), at)  # type: ignore[arg-type]


def hand_parts(profile: Mapping[str, Any], chains: Mapping[str, Chain]) -> Iterator[Part]:
    """Every hand's digits, in their arm chain's frame, on the hand's segment."""
    for hand in profile["hands"]:
        chain = _chain(chains, hand["chain"])
        for digit in hand["digits"]:
            for name, material, mesh in _digit(hand, digit):
                part = Part(f"{hand['name']}_{name}", hand["segment"], material, chain.place(mesh),
                            origin=f"hand:{hand['name']}")
                yield from _sides(part, hand["mirror"])


def _pinned(chain: Chain, joint: str) -> None:
    """A bone's end inside its chain must have a station of its own: the spline holds a station's values
    exactly, so the S-curve and harmonics between stations can never move a bone (or the MuJoCo frames)."""
    z = chain.joint(joint)
    low, high = chain.profile.span
    if low < z < high and not any(abs(z - station) < 1e-9 for station in chain.profile.z):
        raise DesignError(f"chain {chain.name}: joint {joint!r} at z {z} has no station of its own")


def chain_ends(profile: Mapping[str, Any], chains: Mapping[str, Chain]) -> dict[str, tuple[g.Vec, g.Vec]]:
    """Each rig bone's chain centres at its head and tail joints (nominal height), mirrored bones included."""
    found: dict[str, tuple[g.Vec, g.Vec]] = {}
    flip = lambda p: (-p[0], p[1], p[2])  # noqa: E731
    for entry in profile["rig"]:
        chain = _chain(chains, entry["chain"])
        _pinned(chain, entry["head"])
        _pinned(chain, entry["tail"])
        if entry["bone"] in found:
            raise DesignError("a bone is defined twice")
        found[entry["bone"]] = (chain.centre(entry["head"]), chain.centre(entry["tail"]))
        if entry["mirror"]:
            found[mirrored_name(entry["bone"])] = tuple(flip(p) for p in found[entry["bone"]])  # type: ignore[assignment]
    return found


def rig(profile: Mapping[str, Any], chains: Mapping[str, Chain], skeleton: Mapping[str, Any]) -> list[Bone]:
    """The skeleton's bones at the nominal height, once every one meets its chain within rig_fit_m."""
    ends, shrink = chain_ends(profile, chains), profile["nominal_height_m"] / skeleton["height_m"]
    names = [bone["name"] for bone in skeleton["bones"]]
    if sorted(ends) != sorted(names):
        raise DesignError(f"the rig's bones {sorted(ends)} are not the skeleton's segments {sorted(names)}")
    bones = []
    for entry in skeleton["bones"]:
        head, tail = (tuple(c * shrink for c in entry[k]) for k in ("head", "tail"))
        for joint, at, chain in (("head", head, ends[entry["name"]][0]), ("tail", tail, ends[entry["name"]][1])):
            if math.dist(at, chain) > profile["rig_fit_m"]:
                raise DesignError(f"bone {entry['name']}: its chain's {joint} is {math.dist(at, chain):.5f} m from the "
                                  f"skeleton's joint (rig_fit_m {profile['rig_fit_m']})")
        bones.append(Bone(entry["name"], head, tail, entry["parent"]))  # type: ignore[arg-type]
    return bones


def bones_below(bones: Sequence[Bone], bone: str) -> set[str]:
    """The bone and every bone hanging off it."""
    found, grown = {bone}, True
    while grown:
        grown = False
        for b in bones:
            if b.parent in found and b.name not in found:
                found.add(b.name)
                grown = True
    return found


def hard_parts(parts: Sequence[Part], fit: Mapping[str, Any]) -> list[Part]:
    """The parts the fit check holds apart: of its hard_materials, less those it ignores."""
    return [p for p in parts if p.material in fit["hard_materials"] and not any(p.name.startswith(name) for name in fit["ignore"])]


def _collar(spec: Mapping[str, Any], parts: Sequence[Part], bones: Sequence[Bone], profile: Mapping[str, Any],
            chains: Mapping[str, Chain]) -> g.Mesh:
    """A plate with a `collar`: its top cut clear of the hard parts its bone turns (collar.py)."""
    fit, cut = profile["fit"] or {}, spec["collar"]
    boxes = [box for box in fit.get("pose_boxes", []) if box["bone"] == cut["bone"]]
    if not boxes:
        raise DesignError(f"plate {spec['name']}: its collar names bone {cut['bone']!r}, which no fit pose box turns")
    moving = bones_below(bones, cut["bone"])
    meshes = [p.mesh for p in hard_parts(parts, fit) if p.segment in moving]
    pivot = next(b.head for b in bones if b.name == cut["bone"])
    plates = {p["name"]: p for p in profile["plates"]}
    shell, chain = _plate(spec, _standoff(spec, plates, profile["geometry"]), profile["geometry"], spec["gap_top"]), _chain(chains, spec["chain"])
    try:
        shell = replace(shell, top_curve=collar.rim(meshes, pivot, boxes, chain, shell, cut))
    except collar.CollarError as error:
        raise DesignError(f"plate {spec['name']}: {error}") from error
    return _plate_mesh(chain, shell, profile["geometry"])


def _symmetric(boxes: Sequence[Mapping[str, Any]]) -> bool:
    """Whether every box turns as far each way about y and z: its sweep is its own mirror across x = 0."""
    return all(low == -high for box in boxes for low, high in box["deg"][1:])


def collared(profile: Mapping[str, Any], chains: Mapping[str, Chain], parts: list[Part], bones: Sequence[Bone]) -> list[Part]:
    """The parts, with every plate that has a `collar` rebuilt cut clear of what its bone turns; a mirrored one is
    cut on its right side and mirrored, which is exact only for a sweep that is its own mirror."""
    for spec in (p for p in profile["plates"] if p.get("collar")):
        boxes = [box for box in (profile["fit"] or {}).get("pose_boxes", []) if box["bone"] == spec["collar"]["bone"]]
        if spec["mirror"] and not _symmetric(boxes):
            raise DesignError(f"plate {spec['name']}: a mirrored collar needs pose boxes as wide each way about y and z")
        made = {p.name: p for p in _sides(Part(spec["name"], spec["segment"], spec["material"], _collar(spec, parts, bones, profile, chains),
                                                origin=f"plate:{spec['name']}"), spec["mirror"])}
        parts = [made.get(p.name, p) for p in parts]
    return parts


def _check(suit: Suit, materials: Mapping[str, Any]) -> None:
    names = [bone.name for bone in suit.bones]
    if len(set(names)) != len(names):
        raise DesignError("a bone is defined twice")
    orphans = [b.name for b in suit.bones if b.parent is not None and b.parent not in names]
    unknown = sorted({p.material for p in suit.parts} - set(materials))
    unboned, boneless = sorted(suit.segments - set(names)), sorted(set(names) - suit.segments)
    duplicate_parts = len({p.name for p in suit.parts}) != len(suit.parts)
    if orphans or unknown or unboned or boneless or duplicate_parts:
        raise DesignError(f"bones without parents {orphans}, unknown materials {unknown}, segments without bones "
                          f"{unboned}, bones without parts {boneless}, duplicate part names {duplicate_parts}")


def _check_nozzles(zones: Optional[Mapping[str, Any]], parts: Sequence[Part], skeleton: Mapping[str, Any]) -> None:
    """Each named thruster's keep-out zone stays clear: no vertex of a part on its segment, other than its housing
    (names starting with a `housing` entry), within its keep-out radius of its axis between its exit and the floor
    (where the nozzle will hang). The exits, axes and radii are the suit spec's (backend.skeleton.rig)."""
    if zones is None:
        return
    rigged = {t["name"]: t for t in skeleton.get("thrusters", [])}
    for name in zones["thrusters"]:
        if name not in rigged:
            raise DesignError(f"nozzle_zones: no thruster {name!r} in the suit spec")
        t = rigged[name]
        exit_, axis = np.asarray(t["exit"], float), np.asarray(t["axis"], float)
        if axis[2] <= 0.0:
            raise DesignError(f"nozzle_zones: thruster {name} does not fire down onto the floor")
        for part in parts:
            if part.segment != t["segment"] or part.name.startswith(tuple(zones["housing"])):
                continue
            rel = np.asarray(part.mesh.vertices, float) - exit_
            along = rel @ axis
            inside = (along <= 0.0) & (along >= -exit_[2] / axis[2]) & (np.linalg.norm(rel - np.outer(along, axis), axis=1) < t["radius_m"])
            if inside.any():
                raise DesignError(f"part {part.name} lies in thruster {name}'s nozzle zone ({int(inside.sum())} vertices "
                                  f"within {t['radius_m'] * 1000:.0f} mm of its axis below the exit)")


# --- decals: ink in a decal's own plane; the Blender build sets text and lays every decal on its target ---

def _needs(element: Mapping[str, Any], key: str) -> Any:
    if element[key] is None:
        raise DesignError(f"a {element['shape']} decal element needs {key}")
    return element[key]


def _warning(size: Any, stroke: float, at: tuple[float, float]) -> tuple[list, list]:
    """A warning triangle's outline and its hole: the outline shrunk about its incentre by `stroke`."""
    outer = g.triangle(size[0], size[1], at)
    side = math.hypot(0.5 * size[0], size[1])
    inradius = 0.5 * size[0] * size[1] / (0.5 * size[0] + side)
    centre = (at[0], at[1] - 0.5 * size[1] + inradius)
    k = max(0.0, inradius - stroke) / inradius
    return outer, [(centre[0] + k * (x - centre[0]), centre[1] + k * (y - centre[1])) for x, y in outer]


def _outlines(element: Mapping[str, Any]) -> list:
    """The filled outlines of a shape element (stripes, chevrons, a triangle, bars, a rect)."""
    shape, size, at = element["shape"], _needs(element, "size"), tuple(element["at"])
    if shape == "stripes":
        return g.hazard_stripes(size[0], size[1], _needs(element, "count"), element["angle_deg"], at)
    if shape == "chevrons":
        pointing = 1.0 if element["pointing"] == "right" else -1.0
        return g.chevrons(size[0], size[1], _needs(element, "count"), _needs(element, "stroke"), at, pointing)
    if shape == "triangle":
        return [g.triangle(size[0], size[1], at)]
    if shape == "bars":
        return g.barcode(_needs(element, "text"), size[0], size[1], at)
    return [g.chamfered_rect(size[0], size[1], element["chamfer"], at)]


def decal_ink(element: Mapping[str, Any], ink_m: float) -> Optional[g.Mesh]:
    """A decal element as ink in the decal's plane (x right, y up), its depth stacked by layer; None for text,
    which the Blender build sets in the profile's font."""
    shape, z0 = element["shape"], element["layer"] * ink_m
    if shape == "text":
        _needs(element, "text"), _needs(element, "height")
        return None
    if shape in ("frame", "warning"):
        size, stroke, at = _needs(element, "size"), _needs(element, "stroke"), tuple(element["at"])
        if shape == "warning":
            return g.ink_frame(*_warning(size, stroke, at), z0, ink_m)
        inner = g.chamfered_rect(size[0] - 2 * stroke, size[1] - 2 * stroke, max(0.0, element["chamfer"] - 0.6 * stroke), at)
        return g.ink_frame(g.chamfered_rect(size[0], size[1], element["chamfer"], at), inner, z0, ink_m)
    mesh = g.Mesh([], [])
    for outline in _outlines(element):
        mesh = mesh + g.ink(outline, z0, ink_m)
    return mesh


def decal_target(names: set, placement: Mapping[str, Any], side: str) -> tuple[str, bool]:
    """The part a decal is laid on for one side, and whether the copy is mirrored to the left: a mirrored
    part's left copy is laid on its right twin with the design flipped, then mirrored, so text reads."""
    twin = placement["target"] + RIGHT
    if twin in names:
        return twin, side == "left"
    if side == "left" or placement["target"] not in names:
        raise DesignError(f"decal {placement['name']}: no {side} part {placement['target']!r} to lay it on")
    return placement["target"], False


def footprint(elements: Sequence[Mapping[str, Any]], text_em: float) -> tuple[float, float, float, float]:
    """A decal design's extent (x0, x1, y0, y1) in its own plane: each shape by its size, each line of text by its
    height and text_em of it per character (the build font's advance)."""
    boxes = []
    for element in elements:
        x, y = element["at"]
        if element["shape"] == "text":
            w, h = len(element["text"]) * element["height"] * text_em * element["spacing"], element["height"]
            left = {"left": x, "center": x - w / 2.0, "right": x - w}[element["align"]]
            boxes.append((left, left + w, y - h / 2.0, y + h / 2.0))
        else:
            sx, sy = element["size"]
            boxes.append((x - sx / 2.0, x + sx / 2.0, y - sy / 2.0, y + sy / 2.0))
    b = np.array(boxes)
    return float(b[:, 0].min()), float(b[:, 1].max()), float(b[:, 2].min()), float(b[:, 3].max())


def must_be_calm(spec: Mapping[str, Any], segment: str, faces: Mapping[str, Any]) -> None:
    """A decal or fastener on a part of a segment in calm_faces.required_segments asks for a calm face (`calm`):
    refused otherwise, so no new placement there skips the check."""
    if side_free(segment) in faces["required_segments"] and not spec["calm"]:
        raise DesignError(f"{spec['name']} lies on a part of {segment}: every placement there must ask for a calm face "
                          f"(calm: true; calm_faces.required_segments {faces['required_segments']})")


def _check_decal_faces(decals: Mapping[str, Any], faces: Mapping[str, Any], made: Mapping[str, Part]) -> None:
    """Every decal that asks (`calm`, which calm_faces.required_segments makes every decal there ask) lies on a calm
    face of its part: cast along its view over its footprint, as the build lays it (blender_decals.lay), the left
    copy flipped on the right twin."""
    for placement in decals["placements"]:
        for side in placement["sides"]:
            must_be_calm(placement, made[decal_target(set(made), placement, side)[0]].segment, faces)
    for placement in (p for p in decals["placements"] if p["calm"]):
        spots = grid(footprint(decals["designs"][placement["design"]], faces["text_em"]), faces["grid"])
        right, up, into = (np.array(a, float) for a in VIEW_AXES[placement["view"]])
        u_axis, v_axis = (np.array(a, float) for a in VIEW_PLANE[placement["view"]])
        turn, (u, v) = math.radians(placement["spin_deg"]), placement["at"]
        for side in placement["sides"]:
            name, flip = decal_target(set(made), placement, side)
            x, y = (-spots[:, 0] if flip else spots[:, 0]), spots[:, 1]
            sx, sy = x * math.cos(turn) - y * math.sin(turn), x * math.sin(turn) + y * math.cos(turn)
            plane = u * u_axis + v * v_axis + (np.outer(sx, right) + np.outer(sy, up)) * placement["scale"]
            calm(g.Caster(made[name].mesh), plane - into * CAST_FROM_M, into, spots, faces["max_relief_m"],
                 f"decal {placement['name']} ({side})")


def _check_decals(profile: Mapping[str, Any], parts: list[Part]) -> None:
    """Every decal names a design, a part on each of its sides, and materials that exist; every element is whole."""
    decals, names = profile["decals"], {p.name for p in parts}
    for placement in decals["placements"]:
        if placement["design"] not in decals["designs"]:
            raise DesignError(f"decal {placement['name']}: unknown design {placement['design']!r}")
        for side in placement["sides"]:
            decal_target(names, placement, side)
    for name, elements in decals["designs"].items():
        for element in elements:
            if element["material"] not in profile["materials"]:
                raise DesignError(f"decal design {name}: unknown material {element['material']!r}")
            decal_ink(element, decals["ink_m"])


def generate(profile: Mapping[str, Any], skeleton: Mapping[str, Any]) -> Suit:
    """The whole suit on `skeleton` (backend.skeleton.rig), scaled from the profile's nominal height to the
    skeleton's."""
    chains = {spec["name"]: Chain(spec) for spec in profile["chains"]}
    if len(chains) != len(profile["chains"]):
        raise DesignError("two chains share a name")
    parts = [*body_parts(chains, profile["geometry"]), *plate_parts(profile, chains), *panel_parts(profile, chains),
             *polygon_plate_parts(profile, chains), *seam_parts(profile, chains), *piece_parts(profile, chains),
             *hand_parts(profile, chains)]
    made = {p.name: p for p in parts}
    parts += [*delta_parts(profile["delta"], made), *hardware_parts(profile, chains, made), *tube_parts(profile, chains)]
    bones = rig(profile, chains, skeleton)
    suit = Suit(collared(profile, chains, parts, bones), bones)
    _check(suit, profile["materials"])
    _check_decals(profile, parts)
    _check_decal_faces(profile["decals"], profile["calm_faces"], {p.name: p for p in parts})
    _check_texel_weights(profile["export"]["uv_texel_weights"], parts, profile["materials"])
    factor = skeleton["height_m"] / profile["nominal_height_m"]
    scale = lambda p: tuple(c * factor for c in p)  # noqa: E731
    scaled = lambda size: None if size is None else size * factor  # noqa: E731
    final = [replace(p, mesh=g.scale(p.mesh, factor), feature_m=scaled(p.feature_m), extent_m=scaled(p.extent_m)) for p in suit.parts]
    _check_nozzles(profile.get("nozzle_zones"), final, skeleton)
    return Suit(final, [Bone(b.name, scale(b.head), scale(b.tail), b.parent) for b in suit.bones])  # type: ignore[arg-type]


def suit_to_json(suit: Suit) -> dict[str, Any]:
    """The generated suit as plain JSON: Blender builds from it instead of generating (its Python lacks
    scipy, which polygon plates mesh with)."""
    return {"parts": [{"name": p.name, "segment": p.segment, "material": p.material, "origin": p.origin,
                       "feature_m": p.feature_m, "extent_m": p.extent_m,
                       "creases": None if p.creases is None else [list(e) for e in p.creases], "uv": p.uv,
                       "vertices": [list(v) for v in p.mesh.vertices], "faces": [list(f) for f in p.mesh.faces]}
                      for p in suit.parts],
            "bones": [{"name": b.name, "head": list(b.head), "tail": list(b.tail), "parent": b.parent} for b in suit.bones]}


def suit_from_json(data: Mapping[str, Any]) -> Suit:
    """suit_to_json read back."""
    parts = [Part(p["name"], p["segment"], p["material"],
                  g.Mesh([tuple(v) for v in p["vertices"]], [tuple(f) for f in p["faces"]]),  # type: ignore[misc]
                  p["feature_m"], p["origin"], p["extent_m"],
                  None if p["creases"] is None else tuple(tuple(e) for e in p["creases"]),
                  None if p["uv"] is None else tuple(tuple(map(tuple, f)) for f in p["uv"])) for p in data["parts"]]
    bones = [Bone(b["name"], tuple(b["head"]), tuple(b["tail"]), b["parent"]) for b in data["bones"]]  # type: ignore[arg-type]
    return Suit(parts, bones)


def _check_texel_weights(weights: Mapping[str, Any], parts: list[Part], materials: Mapping[str, Any]) -> None:
    """export.uv_texel_weights may name only materials and (side-free) segments the suit has: a typo would
    silently weigh nothing."""
    segments = {side_free(part.segment) for part in parts}
    for group, known in (("materials", set(materials)), ("segments", segments)):
        unknown = sorted(set(weights[group]) - known)
        if unknown:
            raise DesignError(f"export.uv_texel_weights.{group} names {unknown}, not among {sorted(known)}")
    unknown = sorted(set(weights["floor"]["materials"]) - set(materials))
    if unknown:
        raise DesignError(f"export.uv_texel_weights.floor.materials names {unknown}, not among {sorted(materials)}")


def glow_ceiling(materials: Mapping[str, Mapping[str, Any]]) -> float:
    """The brightest emission strength of any material (0 when nothing glows)."""
    return max((spec["emission"]["strength"] for spec in materials.values() if spec.get("emission")), default=0.0)


def glow(spec: Mapping[str, Any], ceiling: float) -> tuple[tuple[float, float, float], float]:
    """A material's emission as (colour, strength) under one shared strength, the ceiling.

    Every glowing material emits at the ceiling with its colour scaled by its own strength's
    share of it, so it looks the same, and one baked emissive map with one strength (what glTF
    carries) reproduces every material's brightness. Black and 0 when it does not glow."""
    emission = spec.get("emission")
    if not emission or ceiling <= 0.0:
        return (0.0, 0.0, 0.0), 0.0
    share = emission["strength"] / ceiling
    return tuple(c * share for c in emission["color"]), ceiling  # type: ignore[return-value]

