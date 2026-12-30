"""
parity.py -- refuse to arm a 3D simulation that disagrees with the suit spec or the envelope.

The compiled MuJoCo model is what actually flies, so it is checked against
config/suit_spec.yaml and the envelope (the floor is the ground). Every segment
body's mass, centre of mass and inertia tensor are derived here from the spec's
shapes by exact formulas (capsule, box, sphere; parallel axes), not read back from
MuJoCo, so a drawn mesh that weighed anything, or a shape that drifted, shows. So
are each body's origin, each collision shape, each hinge (axis, range, body, drive inertia), each
servo's gains and torque limit, each thruster's site, the contact settings, gravity and the step.
The limiter's VehicleParams are read from the compiled model, and a point-mass model
flown alongside must match too. Every disagreement is listed; any one raises
ParityError before arming.
"""
from __future__ import annotations

import math
from typing import Any, Iterator, Mapping, Optional, cast

import mujoco
import numpy as np

from .. import skeleton
from .frames import from_mujoco, to_mujoco
from .bluff_body import VIEW_AXES
from .world import composite_inertia
from .model import BODY_AXES, FLOOR_CONTACT, FLOOR_GEOM, HINGE_AXES, INTEGRATORS, SUIT_BODY, SUIT_CONTACT, body_name, ground_site, origins, thruster_site

Facts = dict[str, Any]
EXACT = (1e-12, 1e-12)   # (relative, absolute): the model that flies is the spec to rounding error


class ParityError(ValueError):
    """The models of the suit disagree: the limiter must not arm."""


def _find(model: mujoco.MjModel, kind: mujoco.mjtObj, name: str) -> int:
    index = mujoco.mj_name2id(model, kind, name)
    if index < 0:
        raise ParityError(f"compiled model has no {name!r}")
    return index


def _sole_edges(model: mujoco.MjModel) -> dict[str, float]:
    """How far the soles reach at the rest pose from the suit's position, its ground sites' middle (only the boots are boxes)."""
    rest = mujoco.MjData(model)
    mujoco.mj_forward(model, rest)
    boxes = [g for g in range(model.ngeom) if model.geom_type[g] == mujoco.mjtGeom.mjGEOM_BOX
             and int(model.geom_contype[g]) == SUIT_CONTACT["contype"] and int(model.geom_conaffinity[g]) == SUIT_CONTACT["conaffinity"]]
    if not boxes:
        raise ParityError("compiled model has no boot to stand on")
    middle = np.mean([rest.site_xpos[s] for s in range(model.nsite) if model.site(s).name.startswith(ground_site(""))], axis=0)

    def reach(way: tuple[float, float, float]) -> float:
        along = to_mujoco(way)
        return float(max(along @ (rest.geom_xpos[g] - middle) + np.abs(along @ rest.geom_xmat[g].reshape(3, 3)) @ model.geom_size[g] for g in boxes))
    return {"sole_heel_m": reach((0.0, 0.0, -1.0)), "sole_toe_m": reach((0.0, 0.0, 1.0)), "sole_side_m": reach((1.0, 0.0, 0.0))}


def vehicle_params(model: mujoco.MjModel) -> dict[str, float]:
    """The limiter's VehicleParams, from the model that flies."""
    body = _find(model, mujoco.mjtObj.mjOBJ_BODY, SUIT_BODY)
    return {"mass_kg": float(model.body_subtreemass[body]), "gravity_m_s2": float(-model.opt.gravity[2]),
            **_sole_edges(model)}


def _same(a: Any, b: Any, tolerance: tuple[float, float] = EXACT) -> bool:
    if isinstance(a, str) or isinstance(b, str):
        return a == b
    return bool(np.allclose(np.asarray(a, float), np.asarray(b, float), rtol=tolerance[0], atol=tolerance[1]))


def _matrix(quat: np.ndarray) -> np.ndarray:
    out = np.empty(9)
    mujoco.mju_quat2Mat(out, np.asarray(quat, float))
    return out.reshape(3, 3)


# ---------------------------------------------------------------------------
# Expected: each body's mass properties from the spec's shapes, exactly
# ---------------------------------------------------------------------------

def _mj(point: Any, origin: np.ndarray) -> np.ndarray:
    return to_mujoco(np.asarray(point, float) - origin)


def _capsule(mass: float, radius: float, a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Centre and inertia tensor about it of a uniform capsule from a to b (cylinder plus two hemispheres)."""
    length, axis = float(np.linalg.norm(b - a)), (b - a) / np.linalg.norm(b - a)
    cylinder, ball = math.pi * radius ** 2 * length, 4.0 / 3.0 * math.pi * radius ** 3
    m_cyl, m_ball = mass * cylinder / (cylinder + ball), mass * ball / (cylinder + ball)
    along = m_cyl * radius ** 2 / 2.0 + m_ball * 2.0 * radius ** 2 / 5.0
    across = (m_cyl * (length ** 2 / 12.0 + radius ** 2 / 4.0)
              + m_ball * (83.0 / 320.0 * radius ** 2 + (length / 2.0 + 3.0 * radius / 8.0) ** 2))
    outer = np.outer(axis, axis)
    return (a + b) / 2.0, along * outer + across * (np.eye(3) - outer)


def _box(mass: float, half: np.ndarray, centre: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    x, y, z = 2.0 * half
    return centre, np.diag([mass * (y * y + z * z), mass * (x * x + z * z), mass * (x * x + y * y)]) / 12.0


def _sphere(mass: float, radius: float, centre: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    return centre, np.eye(3) * 0.4 * mass * radius ** 2


def _pieces(segment: skeleton.Segment, spec: Mapping[str, Any], origin: np.ndarray) -> Iterator[tuple[float, tuple]]:
    """(mass, (centre, inertia)) of everything that weighs on the segment's body, in its MuJoCo frame."""
    if segment.box is None:
        joints = skeleton.joints(spec)
        yield segment.mass_kg, _capsule(segment.mass_kg, cast(float, segment.capsule_radius_m), _mj(joints[segment.head], origin),
                                        _mj(joints[segment.tail], origin))
    else:
        half = np.abs(to_mujoco(segment.box.size)) / 2.0
        yield segment.mass_kg, _box(segment.mass_kg, half, _mj(segment.box.centre, origin))
    for thruster in (t for t in skeleton.thrusters(spec) if t.segment == segment.name):
        yield thruster.mass_kg, _sphere(thruster.mass_kg, thruster.exit_diameter_m / 2.0, _mj(thruster.exit_m, origin))


def _composite(pieces: list[tuple[float, tuple]]) -> tuple[float, np.ndarray, np.ndarray]:
    """Total mass, centre of mass, and inertia tensor about it (parallel axis theorem)."""
    mass = math.fsum(m for m, _ in pieces)
    centre = sum(m * c for m, (c, _) in pieces) / mass
    tensor = np.zeros((3, 3))
    for m, (c, own) in pieces:
        d = c - centre
        tensor += own + m * (d @ d * np.eye(3) - np.outer(d, d))
    return mass, centre, tensor


# ---------------------------------------------------------------------------
# The facts, from each side
# ---------------------------------------------------------------------------

def _spec_body(segment: skeleton.Segment, spec: Mapping[str, Any], origin: Mapping[str, np.ndarray]) -> Facts:
    mass, centre, tensor = _composite(list(_pieces(segment, spec, origin[segment.name])))
    parent = origin[segment.parent] if segment.parent else np.zeros(3)
    return {f"body {segment.name} mass": mass, f"body {segment.name} centre of mass": centre,
            f"body {segment.name} inertia": tensor,
            f"body {segment.name} origin": to_mujoco(origin[segment.name] - parent)}


def _model_body(model: mujoco.MjModel, segment: skeleton.Segment) -> Facts:
    body = _find(model, mujoco.mjtObj.mjOBJ_BODY, body_name(segment))
    turn = _matrix(model.body_iquat[body])
    return {f"body {segment.name} mass": model.body_mass[body], f"body {segment.name} centre of mass": model.body_ipos[body],
            f"body {segment.name} inertia": turn @ np.diag(model.body_inertia[body]) @ turn.T,
            f"body {segment.name} origin": model.body_pos[body]}


def _spec_shape(segment: skeleton.Segment, spec: Mapping[str, Any], origin: np.ndarray) -> Facts:
    name = f"shape {segment.name}"
    if segment.box is not None:
        return {f"{name} size": np.abs(to_mujoco(segment.box.size)) / 2.0, f"{name} position": _mj(segment.box.centre, origin)}
    joints = skeleton.joints(spec)
    a, b = _mj(joints[segment.head], origin), _mj(joints[segment.tail], origin)
    axis = (b - a) / np.linalg.norm(b - a)
    return {f"{name} size": [segment.capsule_radius_m, np.linalg.norm(b - a) / 2.0], f"{name} position": (a + b) / 2.0,
            f"{name} axis": np.outer(axis, axis)}   # a capsule's axis has no sign


def _model_shape(model: mujoco.MjModel, segment: skeleton.Segment) -> Facts:
    geom, name = _find(model, mujoco.mjtObj.mjOBJ_GEOM, segment.name), f"shape {segment.name}"
    if segment.box is not None:
        return {f"{name} size": model.geom_size[geom], f"{name} position": model.geom_pos[geom]}
    axis = _matrix(model.geom_quat[geom])[:, 2]
    return {f"{name} size": model.geom_size[geom][:2], f"{name} position": model.geom_pos[geom],
            f"{name} axis": np.outer(axis, axis)}


def _contact_facts(model: mujoco.MjModel, geom: int, name: str) -> Facts:
    return {f"{name} friction": model.geom_friction[geom][0], f"{name} solref": model.geom_solref[geom],
            f"{name} contact": [model.geom_contype[geom], model.geom_conaffinity[geom]]}


def _spec_contact(spec: Mapping[str, Any], name: str, contact: tuple[int, int]) -> Facts:
    return {f"{name} friction": spec["ground"]["friction"], f"{name} contact": list(contact),
            f"{name} solref": [spec["contact"]["time_constant_s"], spec["contact"]["damping_ratio"]]}


def _hinges(segment: skeleton.Segment) -> Iterator[tuple[str, str, tuple[float, float]]]:
    for axis, limits in zip(HINGE_AXES, segment.limits_rad):
        yield f"{segment.name}_{axis}", axis, limits


def _spec_joint(segment: skeleton.Segment, spec: Mapping[str, Any]) -> Facts:
    servo, hold, facts = spec["skeleton"]["servo"], segment.hold, {}
    gains = [servo["stiffness_nm_per_rad"], servo["damping_nms_per_rad"]]
    if hold is not None:
        gains = [hold.stiffness_nm_per_rad, hold.damping_nms_per_rad]
    limit = [0.0] * 3 if hold is None else [1.0, -hold.max_torque_nm, hold.max_torque_nm]   # limited, low, high
    for name, axis, limits in _hinges(segment):
        facts |= {f"joint {name} axis": to_mujoco(BODY_AXES[axis]), f"joint {name} range": list(limits),
                  f"joint {name} body": body_name(segment),
                  f"joint {name} drive inertia": 0.0 if hold is None else hold.inertia_kg_m2,
                  f"servo {name} gains": gains, f"servo {name} torque limit": limit}
    return facts


def _model_joint(model: mujoco.MjModel, segment: skeleton.Segment) -> Facts:
    facts = {}
    for name, _, _ in _hinges(segment):
        joint, servo = _find(model, mujoco.mjtObj.mjOBJ_JOINT, name), _find(model, mujoco.mjtObj.mjOBJ_ACTUATOR, name)
        gains = [model.actuator_gainprm[servo][0], -model.actuator_biasprm[servo][2]]
        facts |= {f"joint {name} axis": model.jnt_axis[joint], f"joint {name} range": model.jnt_range[joint],
                  f"joint {name} body": mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, model.jnt_bodyid[joint]),
                  f"joint {name} drive inertia": model.dof_armature[model.jnt_dofadr[joint]],
                  f"servo {name} torque limit": [model.actuator_forcelimited[servo], *model.actuator_forcerange[servo]],
                  f"servo {name} gains": gains if model.actuator_trnid[servo][0] == joint else "another joint's"}
    return facts


def _spec_sites(spec: Mapping[str, Any], origin: Mapping[str, np.ndarray]) -> Facts:
    return {f"thruster {t.name} site": np.concatenate([_mj(t.exit_m, origin[t.segment]), to_mujoco(t.axis)])
            for t in skeleton.thrusters(spec)}


def _model_sites(model: mujoco.MjModel, spec: Mapping[str, Any]) -> Facts:
    facts = {}
    for thruster in skeleton.thrusters(spec):
        site = _find(model, mujoco.mjtObj.mjOBJ_SITE, thruster_site(thruster.name))
        facts[f"thruster {thruster.name} site"] = np.concatenate([model.site_pos[site], _matrix(model.site_quat[site])[:, 2]])
    return facts


def _model_facts(model: mujoco.MjModel, spec: Mapping[str, Any]) -> Facts:
    floor = _find(model, mujoco.mjtObj.mjOBJ_GEOM, FLOOR_GEOM)
    facts: Facts = {"mass": vehicle_params(model)["mass_kg"], "gravity": model.opt.gravity, "timestep": model.opt.timestep,
                    "integrator": int(model.opt.integrator),
                    "floor height": model.geom_pos[floor][2], "hinge count": model.njnt - 1, **_contact_facts(model, floor, "floor")}
    for segment in skeleton.segments(spec):
        geom = _find(model, mujoco.mjtObj.mjOBJ_GEOM, segment.name)
        facts |= {**_model_body(model, segment), **_model_shape(model, segment), **_model_joint(model, segment),
                  **_contact_facts(model, geom, f"shape {segment.name}")}
    return facts | _model_sites(model, spec)


def _spec_facts(spec: Mapping[str, Any]) -> Facts:
    origin, found = origins(spec), skeleton.segments(spec)
    facts: Facts = {"mass": spec["mass_kg"], "gravity": [0.0, 0.0, -spec["gravity_m_s2"]],
                    "timestep": spec["simulation_3d"]["physics_dt_s"], "floor height": spec["ground"]["altitude_m"],
                    "integrator": int(INTEGRATORS[spec["simulation_3d"]["integrator"]]),
                    "hinge count": sum(len(s.limits_rad) for s in found),
                    **_spec_contact(spec, "floor", (FLOOR_CONTACT["contype"], FLOOR_CONTACT["conaffinity"]))}
    for segment in found:
        facts |= {**_spec_body(segment, spec, origin), **_spec_shape(segment, spec, origin[segment.name]),
                  **_spec_joint(segment, spec),
                  **_spec_contact(spec, f"shape {segment.name}", (SUIT_CONTACT["contype"], SUIT_CONTACT["conaffinity"]))}
    return facts | _spec_sites(spec, origin)


def _point_mass_errors(point_mass: Any, spec: Mapping[str, Any]) -> list[str]:
    pairs = {"mass": (point_mass.mass, spec["mass_kg"]), "gravity": (point_mass.g, spec["gravity_m_s2"]),
             "ground altitude": (point_mass.ground.altitude, spec["ground"]["altitude_m"]),
             "ground friction": (point_mass.ground.friction, spec["ground"]["friction"])}
    return [f"point-mass {name} {have!r} != suit spec {want!r}" for name, (have, want) in pairs.items()
            if not _same(have, want)]


def _cross2(u: Any, v: Any) -> float:
    return float(u[0] * v[1] - u[1] * v[0])


def _hull(points: np.ndarray) -> np.ndarray:
    """The convex hull of 2D points, counter-clockwise (Andrew's monotone chain)."""
    ordered = sorted({(float(x), float(y)) for x, y in points})
    def half(run: list) -> list:
        chain: list = []
        for p in run:
            while len(chain) >= 2 and _cross2(np.subtract(chain[-1], chain[-2]), np.subtract(p, chain[-2])) <= 0.0:
                chain.pop()
            chain.append(p)
        return chain[:-1]
    return np.array(half(ordered) + half(ordered[::-1]))


def _depth_inside(point: np.ndarray, hull: np.ndarray) -> float:
    """How far `point` lies inside the counter-clockwise convex `hull` (negative: outside), to its nearest edge."""
    edges = zip(hull, np.roll(hull, -1, axis=0))
    return min(_cross2(b - a, point - a) / float(np.linalg.norm(b - a)) for a, b in edges)


def _support_polygon(spec: Mapping[str, Any]) -> np.ndarray:
    """The boots' support polygon on the floor (suit frame x, z): the hull of the bottom faces of the boxes on the
    segments that end at a ground point, at the rest pose."""
    corners = []
    for _, segment in skeleton.ground_points(spec):
        if segment.box is not None:
            (cx, _, cz), (sx, _, sz) = segment.box.centre, segment.box.size
            corners += [(cx + i * sx / 2.0, cz + k * sz / 2.0) for i in (-1, 1) for k in (-1, 1)]
    return _hull(np.array(corners))


def _stance_errors(model: mujoco.MjModel, spec: Mapping[str, Any]) -> list[str]:
    """The rest centre of mass must stand stance.min_tipping_margin_m inside the boots' support polygon."""
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    com = from_mujoco(data.subtree_com[_find(model, mujoco.mjtObj.mjOBJ_BODY, SUIT_BODY)])
    depth = _depth_inside(np.array([com[0], com[2]]), _support_polygon(spec))
    need = spec["stance"]["min_tipping_margin_m"]
    return [] if depth >= need else [f"rest centre of mass {depth:.4f} m inside the boots' support polygon, "
                                     f"under stance.min_tipping_margin_m {need!r}"]


def _rest_bounds(spec: Mapping[str, Any]) -> np.ndarray:
    """The skeleton's bounding box at rest (suit frame): its lowest and highest corner over every segment's shape."""
    joints, corners = skeleton.joints(spec), []
    for segment in skeleton.segments(spec):
        ends = [segment.box.centre] if segment.box is not None else [joints[segment.head], joints[segment.tail]]
        reach = np.asarray(segment.box.size) / 2.0 if segment.box is not None else np.full(3, segment.capsule_radius_m)
        corners += [np.asarray(end, float) + side * reach for end in ends for side in (-1.0, 1.0)]
    return np.array([np.min(corners, axis=0), np.max(corners, axis=0)])


def _bluff_body_errors(spec: Mapping[str, Any]) -> list[str]:
    """The drag block is there, finite and positive, and each view's centroid lies on the suit."""
    block = spec["aerodynamics"].get("bluff_body")
    if block is None:
        return ["suit spec has no aerodynamics.bluff_body"]
    sizes = [block["drag_coefficient"], block["cop_uncertainty_m"], *(block["projected_area_m2"][view] for view in VIEW_AXES)]
    errors = [] if all(math.isfinite(s) and s > 0.0 for s in sizes) else [f"bluff_body sizes must be finite and positive: {sizes!r}"]
    low, high = _rest_bounds(spec)
    for view, (_, seen) in VIEW_AXES.items():
        at = np.asarray(block["centre_of_pressure_m"][view], float)
        if not np.all((at >= low[list(seen)]) & (at <= high[list(seen)])):   # written so that a NaN is refused too
            errors.append(f"bluff_body {view} centre of pressure {at.tolist()!r} lies outside the skeleton's bounding box")
    return errors


def _rest_inertia(model: mujoco.MjModel) -> np.ndarray:
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    return composite_inertia(model, data, _find(model, mujoco.mjtObj.mjOBJ_BODY, SUIT_BODY))


def _locked_errors(model: mujoco.MjModel, spec: Mapping[str, Any], tolerance: tuple[float, float]) -> list[str]:
    """The locked parity model (docs/specs/step4_mujoco_flight.md §5.2) is this model with its hinges welded: the
    same composite inertia about the CoM at rest, within `tolerance` (EXACT for anything that flies)."""
    from .model import build_model
    have, want = _rest_inertia(build_model(spec, locked=True)), _rest_inertia(model)
    return [] if _same(have, want, tolerance) else [f"locked model's rest inertia {have.tolist()!r} != the model's {want.tolist()!r}"]


def parity_errors(model: mujoco.MjModel, spec: Mapping[str, Any], envelope: Mapping[str, float],
                  point_mass: Optional[Any] = None, tolerance: tuple[float, float] = EXACT) -> list[str]:
    """Every way the compiled model, spec, envelope and point-mass model disagree (model against spec within
    `tolerance`: EXACT for anything that flies)."""
    try:
        have = _model_facts(model, spec)
    except ParityError as missing:
        return [str(missing)]
    want = _spec_facts(spec)
    errors = [f"model {name} {have[name]!r} != suit spec {want[name]!r}" for name in want
              if not _same(have[name], want[name], tolerance)]
    floor = envelope["min_altitude_m"]
    if not math.isclose(floor, spec["ground"]["altitude_m"], rel_tol=0.0, abs_tol=1e-12):
        errors.append(f"envelope min_altitude_m {floor!r} != ground altitude {spec['ground']['altitude_m']!r}")
    if point_mass is not None:
        errors += _point_mass_errors(point_mass, spec)
    return errors + _bluff_body_errors(spec) + _stance_errors(model, spec) + _locked_errors(model, spec, tolerance)


def check_parity(model: mujoco.MjModel, spec: Mapping[str, Any], envelope: Mapping[str, float],
                 point_mass: Optional[Any] = None, tolerance: tuple[float, float] = EXACT) -> None:
    errors = parity_errors(model, spec, envelope, point_mass, tolerance)
    if errors:
        raise ParityError("the suit's models disagree; not arming:\n  " + "\n  ".join(errors))
