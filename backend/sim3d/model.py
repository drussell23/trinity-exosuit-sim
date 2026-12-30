"""
model.py -- the MuJoCo model of the suit, built in code from config/suit_spec.yaml.

There is no hand-written model file: every number comes from the spec, so the 3D
model cannot drift from it (parity.py still checks the compiled result). to_xml()
exports the same model as MJCF for tools that want a file.

The body is articulated (backend/skeleton.py): one MuJoCo body per segment, the
torso the free root (named SUIT_BODY, its origin the soles' centre at rest), each
hinge held at the rest pose by a position servo, each thruster's mass at its exit
with a site there. Suit geoms collide with the floor only, never with each other.

The suit's look (visuals.py) is optional: meshes from the Blender model, each on its
segment's body, drawn with no collisions and no mass, so the physics is the same
with or without them. When they are drawn, the collision shapes move to a hidden
display group.
"""
from __future__ import annotations

from typing import Any, Mapping, Optional, Sequence

import mujoco
import numpy as np

from .. import skeleton
from ..suit_spec import SuitSpecError
from .frames import to_mujoco
from .visuals import VisualPart

SUIT_BODY = "suit"
TORSO_GEOM = "torso"
FLOOR_GEOM = "floor"
HINGE_AXES = ("x", "y", "z")          # a hinge3 joint turns about these body axes, in this order
INTEGRATORS = {"euler": mujoco.mjtIntegrator.mjINT_EULER, "implicitfast": mujoco.mjtIntegrator.mjINT_IMPLICITFAST,
               "implicit": mujoco.mjtIntegrator.mjINT_IMPLICIT, "rk4": mujoco.mjtIntegrator.mjINT_RK4}
SUIT_CONTACT = {"contype": 1, "conaffinity": 0}    # suit geoms touch the floor (below), never each other
FLOOR_CONTACT = {"contype": 0, "conaffinity": 1}
BODY_AXES = {"x": (1.0, 0.0, 0.0), "y": (0.0, 1.0, 0.0), "z": (0.0, 0.0, 1.0)}   # body frame, Y-up
THRUST_AXES = ("x", "y", "z")         # each thruster's three general actuators: force along its site's own axes
# MuJoCo's default rolling and torsional friction; the spec sets sliding friction.
_ROLLING_FRICTION = (0.005, 0.0001)
# Display groups: MuJoCo's viewer shows 0-2 and hides 3-5 (toggle with the number keys).
VISUAL_GROUP, HIDDEN_GROUP = 2, 3
# Scenery: a checkered floor (one square per metre) and a sky, so motion and height read on screen.
FLOOR_SQUARES_PER_M = 1.0
_CHECKER = ([0.20, 0.22, 0.25], [0.13, 0.14, 0.16])
_SKY = ([0.28, 0.36, 0.48], [0.02, 0.03, 0.05])
_TEXTURE_PX = 512
# Studio lights that follow the suit (key, rim, fill), like the Blender previews:
# (offset from the suit in suit heights, x across / y back / z up; diffuse strength). Display only.
_STUDIO = [((-1.2, -1.5, 1.6), 0.75), ((1.4, 1.3, 1.4), 0.45), ((1.5, -1.0, 0.6), 0.25)]
_SUN = ((0.0, 0.0, 30.0), 0.35)  # overhead, fixed: lights the floor wherever the suit flies


def _contact(spec: Mapping[str, Any]) -> dict[str, Any]:
    """Contact settings both geoms share, so the pair uses exactly these values."""
    contact = spec["contact"]
    return {"friction": [spec["ground"]["friction"], *_ROLLING_FRICTION],
            "solref": [contact["time_constant_s"], contact["damping_ratio"]]}


def _texture_roles(rgb_texture: str) -> list[str]:
    roles = [""] * int(mujoco.mjtTextureRole.mjNTEXROLE)
    roles[int(mujoco.mjtTextureRole.mjTEXROLE_RGB)] = rgb_texture
    return roles


def _scenery(model: mujoco.MjSpec) -> None:
    """Checkered floor material and a gradient sky: display only."""
    model.add_texture(name="sky", type=mujoco.mjtTexture.mjTEXTURE_SKYBOX, builtin=mujoco.mjtBuiltin.mjBUILTIN_GRADIENT,
                      rgb1=_SKY[0], rgb2=_SKY[1], width=_TEXTURE_PX, height=_TEXTURE_PX * 6)
    model.add_texture(name="checker", type=mujoco.mjtTexture.mjTEXTURE_2D, builtin=mujoco.mjtBuiltin.mjBUILTIN_CHECKER,
                      rgb1=_CHECKER[0], rgb2=_CHECKER[1], width=_TEXTURE_PX, height=_TEXTURE_PX)
    floor = model.add_material(name="floor_checker", texuniform=True, reflectance=0.08,
                               texrepeat=[FLOOR_SQUARES_PER_M, FLOOR_SQUARES_PER_M])
    floor.textures = _texture_roles("checker")


def body_name(segment: skeleton.Segment) -> str:
    """The MuJoCo body that carries a segment: the root is SUIT_BODY, every other its own name."""
    return SUIT_BODY if segment.parent is None else segment.name


def origins(spec: Mapping[str, Any]) -> dict[str, np.ndarray]:
    """Each segment body's origin at rest (Y-up body frame): its head joint; the root's is the soles' centre."""
    joints = skeleton.joints(spec)
    return {s.name: np.zeros(3) if s.parent is None else joints[s.head] for s in skeleton.segments(spec)}


def _local(point: Any, origin: np.ndarray) -> list[float]:
    """A rest-pose body-frame point in a body's own MuJoCo frame."""
    return [float(v) for v in to_mujoco(np.asarray(point, float) - origin)]


def _shape(body: Any, segment: skeleton.Segment, spec: Mapping[str, Any], origin: np.ndarray, group: int) -> None:
    """The segment's collision shape, carrying its mass: a capsule joint to joint, or its box."""
    common = {"name": segment.name, "mass": segment.mass_kg, "rgba": [0.55, 0.12, 0.10, 1.0], "group": group,
              **SUIT_CONTACT, **_contact(spec)}
    if segment.box is None:
        joints = skeleton.joints(spec)
        body.add_geom(type=mujoco.mjtGeom.mjGEOM_CAPSULE, size=[segment.capsule_radius_m, 0.0, 0.0],
                      fromto=_local(joints[segment.head], origin) + _local(joints[segment.tail], origin), **common)
        return
    sx, sy, sz = segment.box.size
    body.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=[sx / 2.0, sz / 2.0, sy / 2.0],
                  pos=_local(segment.box.centre, origin), **common)


def _hold_at_rest(joint: Any, actuator: Any, hold: Optional[skeleton.Hold], servo: Mapping[str, float]) -> None:
    """The servo's gains: the pilot's muscles, or the suit's own hold, which gives past its largest torque and adds its
    drive's inertia to the joint, so that the floor contact, solved in the same step, feels a joint that resists."""
    if hold is None:
        actuator.set_to_position(kp=servo["stiffness_nm_per_rad"], kv=servo["damping_nms_per_rad"])
        return
    actuator.set_to_position(kp=hold.stiffness_nm_per_rad, kv=hold.damping_nms_per_rad)
    joint.armature = hold.inertia_kg_m2
    actuator.forcelimited = mujoco.mjtLimited.mjLIMITED_TRUE
    actuator.forcerange = [-hold.max_torque_nm, hold.max_torque_nm]


def _joints(model: mujoco.MjSpec, body: Any, segment: skeleton.Segment, servo: Mapping[str, float],
            locked: bool) -> None:
    """The segment's joint: free for the root; each hinge axis limited and held at rest by a position servo.
    Locked (the parity gate's model, docs/specs/step4_mujoco_flight.md §5.2): no hinges, every segment welded to
    its parent at rest, the same bodies, masses and geoms."""
    if segment.joint == "free":
        body.add_freejoint(name="suit_free")
        return
    if locked:
        return
    for axis, (low, high) in zip(HINGE_AXES, segment.limits_rad):
        name = f"{segment.name}_{axis}"
        joint = body.add_joint(name=name, type=mujoco.mjtJoint.mjJNT_HINGE, axis=_local(BODY_AXES[axis], np.zeros(3)),
                               range=[low, high], limited=mujoco.mjtLimited.mjLIMITED_TRUE)
        servo_act = model.add_actuator(name=name, target=name, trntype=mujoco.mjtTrn.mjTRN_JOINT)
        _hold_at_rest(joint, servo_act, segment.hold, servo)


def thruster_site(name: str) -> str:
    return f"thruster_{name}"


def thrust_actuator(name: str, axis: str) -> str:
    return f"thrust_{name}_{axis}"


def _thrust_actuators(model: mujoco.MjSpec, name: str) -> None:
    """Three general actuators on the thruster's site, gear along the site's x, y and z: ctrl is the force in the
    site frame (N), applied at the exit (backend/sim3d/actuators.py). Unlimited: the limiter bounds the thrust."""
    for k, axis in enumerate(THRUST_AXES):
        gear = [0.0] * 6
        gear[k] = 1.0
        model.add_actuator(name=thrust_actuator(name, axis), target=thruster_site(name),
                           trntype=mujoco.mjtTrn.mjTRN_SITE, gear=gear, ctrllimited=mujoco.mjtLimited.mjLIMITED_FALSE)


def _thrusters(model: mujoco.MjSpec, bodies: Mapping[str, Any], spec: Mapping[str, Any],
               origin: Mapping[str, np.ndarray]) -> None:
    """Each thruster's mass, a sphere of its exit's diameter at the exit (no contact), a site there whose
    z axis is the thrust axis, and the site's actuators."""
    for thruster in skeleton.thrusters(spec):
        body, at = bodies[thruster.segment], origin[thruster.segment]
        body.add_geom(name=f"thruster_{thruster.name}", type=mujoco.mjtGeom.mjGEOM_SPHERE, mass=thruster.mass_kg,
                      size=[thruster.exit_diameter_m / 2.0, 0.0, 0.0], pos=_local(thruster.exit_m, at),
                      group=HIDDEN_GROUP, contype=0, conaffinity=0)
        body.add_site(name=thruster_site(thruster.name), pos=_local(thruster.exit_m, at),
                      zaxis=_local(thruster.axis, np.zeros(3)), group=HIDDEN_GROUP)
        _thrust_actuators(model, thruster.name)


def ground_site(joint: str) -> str:
    return f"ground_{joint}"


def _ground_sites(bodies: Mapping[str, Any], spec: Mapping[str, Any], origin: Mapping[str, np.ndarray]) -> None:
    """A site at each ground point (skeleton.ground_points), on the segment that ends there."""
    joints = skeleton.joints(spec)
    for joint, segment in skeleton.ground_points(spec):
        bodies[segment.name].add_site(name=ground_site(joint), pos=_local(joints[joint], origin[segment.name]),
                                      group=HIDDEN_GROUP)


def _suit_body(model: mujoco.MjSpec, spec: Mapping[str, Any], drawn: bool, locked: bool) -> dict[str, Any]:
    """Every segment's body, by segment name, parents first; collision shapes hidden when the suit is drawn."""
    origin, bodies = origins(spec), {}
    for segment in skeleton.segments(spec):
        parent = model.worldbody if segment.parent is None else bodies[segment.parent]
        offset = origin[segment.name] - (origin[segment.parent] if segment.parent else np.zeros(3))
        bodies[segment.name] = parent.add_body(name=body_name(segment), pos=_local(offset, np.zeros(3)))
        _joints(model, bodies[segment.name], segment, spec["skeleton"]["servo"], locked)
        _shape(bodies[segment.name], segment, spec, origin[segment.name], HIDDEN_GROUP if drawn else 0)
    _thrusters(model, bodies, spec, origin)
    _ground_sites(bodies, spec, origin)
    return bodies


def _studio_lights(suit: Any, height_m: float) -> None:
    """Lights carried by the suit body, aimed at its middle, so it is lit the same at any altitude."""
    middle = [0.0, 0.0, height_m / 2.0]
    for (x, y, z), strength in _STUDIO:
        pos = [x * height_m, y * height_m, z * height_m]
        aim = [m - p for m, p in zip(middle, pos)]
        suit.add_light(pos=pos, dir=aim, diffuse=[strength] * 3, specular=[strength * 0.4] * 3, castshadow=False)


def _visual_parts(model: mujoco.MjSpec, bodies: Mapping[str, Any], origin: Mapping[str, np.ndarray],
                  parts: Sequence[VisualPart]) -> None:
    """Each part: a mesh asset, its material, and a geom on its segment's body that is drawn but never collides
    or weighs. The meshes are modelled at the rest pose in the suit's frame, so each sits at minus its body's
    origin."""
    for part in parts:
        if part.segment not in bodies:
            raise SuitSpecError(f"visual part {part.name}: segment {part.segment!r} is not in the skeleton")
        model.add_mesh(name=part.name, file=str(part.mesh_file))
        model.add_material(name=part.name, rgba=list(part.rgba), emission=part.emission,
                           specular=part.specular, shininess=part.shininess)
        bodies[part.segment].add_geom(name=f"visual_{part.name}", type=mujoco.mjtGeom.mjGEOM_MESH, meshname=part.name,
                                      material=part.name, group=VISUAL_GROUP, contype=0, conaffinity=0, density=0.0,
                                      pos=_local(np.zeros(3), origin[part.segment]))


def _root_at_centre(model: mujoco.MjSpec) -> None:
    """Move the free root's frame onto the whole body's rest centre of mass, everything on it staying put in the
    world: the locked parity model only (docs/specs/step4_mujoco_flight.md §5.2). MuJoCo integrates a free body at
    its frame's origin; at the soles, 0.976 m under the CoM, semi-implicit Euler there leaves -h²/2 ω×(ω×r) per
    step against the reference plant, which integrates at the CoM."""
    compiled = model.compile()
    data = mujoco.MjData(compiled)
    mujoco.mj_forward(compiled, data)
    root = mujoco.mj_name2id(compiled, mujoco.mjtObj.mjOBJ_BODY, SUIT_BODY)
    centre = data.subtree_com[root] - data.xpos[root]   # the root's frame is the world's at rest
    body = model.body(SUIT_BODY)
    for child in [*body.bodies, *body.sites, *body.lights]:
        child.pos = np.asarray(child.pos) - centre
    for geom in body.geoms:
        if np.isnan(geom.fromto[0]):
            geom.pos = np.asarray(geom.pos) - centre
        else:
            geom.fromto = np.asarray(geom.fromto) - np.concatenate([centre, centre])


def build_spec(spec: Mapping[str, Any], visuals: Sequence[VisualPart] = (), locked: bool = False) -> mujoco.MjSpec:
    """The suit's model. `locked` builds the parity gate's model: every hinge welded at rest and the free root's
    frame at the rest centre of mass (_root_at_centre); never flown outside that gate."""
    if spec["ground"]["restitution"] != 0.0:
        raise SuitSpecError("ground.restitution must be 0 for the 3D model: its contact is critically damped, "
                            "it cannot bounce by a chosen fraction")
    model = mujoco.MjSpec()
    model.modelname = "trinity_exosuit"
    model.compiler.degree = False   # every angle in the spec is in radians
    model.option.timestep = spec["simulation_3d"]["physics_dt_s"]
    model.option.integrator = INTEGRATORS[spec["simulation_3d"]["integrator"]]
    model.option.gravity = [0.0, 0.0, -spec["gravity_m_s2"]]
    _scenery(model)
    model.worldbody.add_geom(name=FLOOR_GEOM, type=mujoco.mjtGeom.mjGEOM_PLANE, size=[0.0, 0.0, 1.0],
                             pos=[0.0, 0.0, spec["ground"]["altitude_m"]], material="floor_checker",
                             **FLOOR_CONTACT, **_contact(spec))
    model.worldbody.add_light(pos=list(_SUN[0]), dir=[0.0, 0.0, -1.0], diffuse=[_SUN[1]] * 3)
    bodies = _suit_body(model, spec, drawn=bool(visuals), locked=locked)
    root = next(s.name for s in skeleton.segments(spec) if s.parent is None)
    _studio_lights(bodies[root], spec["body"]["height_m"])
    _visual_parts(model, bodies, origins(spec), visuals)
    if locked:
        _root_at_centre(model)
    return model


def build_model(spec: Mapping[str, Any], visuals: Sequence[VisualPart] = (), locked: bool = False) -> mujoco.MjModel:
    return build_spec(spec, visuals, locked).compile()


def to_xml(spec: Mapping[str, Any]) -> str:
    """The model as MJCF text, for tools that load files."""
    built = build_spec(spec)
    built.compile()
    return built.to_xml()
