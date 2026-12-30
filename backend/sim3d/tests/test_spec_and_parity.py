"""One physical truth: the spec fails closed, and a compiled model that drifts from it never arms."""
import copy

import mujoco
import numpy as np
import pytest

from backend.aerodynamics.simulations.run_simulation import DEFAULT_CONFIG, SuitSimulation
from backend.sim3d.loop import arm
from backend import skeleton
from backend.sim3d.model import build_model, to_xml
from backend.sim3d.parity import ParityError, check_parity, parity_errors, vehicle_params
from backend.sim3d.world import SuitWorld
from backend.suit_spec import SuitSpecError, validate_suit_spec


def _broken(spec: dict, path: str, value) -> dict:
    broken = copy.deepcopy(spec)
    *parents, key = path.split(".")
    target = broken
    for name in parents:
        target = target[name]
    if value is KeyError:
        del target[key]
    else:
        target[key] = value
    return broken


@pytest.mark.parametrize("path, value", [
    ("mass_kg", KeyError), ("mass_kg", 0.0), ("mass_kg", float("nan")), ("mass_kg", True), ("mass_kg", "100"),
    ("body.height_m", -1.0), ("ground.restitution", 1.5), ("ground.friction", -0.1),
    ("contact", KeyError), ("aerodynamics.surprise", 1.0), ("aerodynamics.bluff_body", KeyError),
    ("aerodynamics.bluff_body.projected_area_m2.side", 0.0), ("aerodynamics.bluff_body.cop_uncertainty_m", float("nan")),
    ("aerodynamics.bluff_body.centre_of_pressure_m.top", [0.0]),
    ("simulation_3d.control_dt_s", 0.005),    # 2.5 physics steps
    ("simulation_3d.control_dt_s", 0.001),    # under one physics step
    ("contact.time_constant_s", 0.003),       # under 2 physics steps: MuJoCo would silently stiffen it
])
def test_a_bad_spec_is_refused(spec, path, value):
    with pytest.raises(SuitSpecError):
        validate_suit_spec(_broken(spec, path, value))


def test_the_3d_model_refuses_a_bouncing_ground(spec):
    with pytest.raises(SuitSpecError, match="restitution"):
        build_model(_broken(spec, "ground.restitution", 0.3))


def test_the_point_mass_model_reads_the_same_spec(spec):
    assert DEFAULT_CONFIG["suit"]["mass"] == spec["mass_kg"]
    assert DEFAULT_CONFIG["suit"]["gravity"] == spec["gravity_m_s2"]
    assert DEFAULT_CONFIG["ground"]["altitude"] == spec["ground"]["altitude_m"]


def test_the_shipped_models_agree(spec, envelope, world):
    point_mass = SuitSimulation(config=copy.deepcopy(DEFAULT_CONFIG)).flight_dynamics
    assert parity_errors(world.model, spec, envelope, point_mass) == []
    # The compiled body's mass is the segments' sum in floating point (99.99999999999999 for 100.0).
    assert vehicle_params(world.model) == {"mass_kg": pytest.approx(spec["mass_kg"], rel=1e-12),
                                           "gravity_m_s2": spec["gravity_m_s2"],
                                           "sole_heel_m": pytest.approx(0.081), "sole_toe_m": pytest.approx(0.247), "sole_side_m": pytest.approx(0.2855)}
    assert "<mujoco" in to_xml(spec)


@pytest.mark.parametrize("path, value, named", [
    ("aerodynamics.bluff_body", KeyError, "no aerodynamics.bluff_body"),
    ("aerodynamics.bluff_body.projected_area_m2.top", -0.1, "sizes must be finite and positive"),
    ("aerodynamics.bluff_body.drag_coefficient", float("inf"), "sizes must be finite and positive"),
    ("aerodynamics.bluff_body.centre_of_pressure_m.front", [0.0, 2.5], "front centre of pressure"),
    ("aerodynamics.bluff_body.centre_of_pressure_m.side", [float("nan"), 0.9], "side centre of pressure"),
])
def test_a_drag_block_off_the_suit_never_arms(spec, envelope, world, path, value, named):
    errors = parity_errors(world.model, _broken(spec, path, value), envelope)
    assert len(errors) == 1 and named in errors[0]


OBJ = mujoco.mjtObj
# (compiled-model array, object kind, object name, index within its row, the fact the error names)
DRIFTS = [
    ("body_subtreemass", OBJ.mjOBJ_BODY, "suit", None, "model mass"),
    ("body_mass", OBJ.mjOBJ_BODY, "thigh_l", None, "body thigh_l mass"),
    ("body_ipos", OBJ.mjOBJ_BODY, "forearm_r", 0, "body forearm_r centre of mass"),
    ("body_inertia", OBJ.mjOBJ_BODY, "suit", 1, "body torso inertia"),
    ("body_pos", OBJ.mjOBJ_BODY, "shin_l", 2, "body shin_l origin"),
    ("geom_size", OBJ.mjOBJ_GEOM, "thigh_l", 0, "shape thigh_l size"),
    ("geom_pos", OBJ.mjOBJ_GEOM, "boot_r", 2, "shape boot_r position"),
    ("geom_quat", OBJ.mjOBJ_GEOM, "upper_arm_l", 1, "shape upper_arm_l axis"),
    ("geom_friction", OBJ.mjOBJ_GEOM, "torso", 0, "shape torso friction"),
    ("geom_solref", OBJ.mjOBJ_GEOM, "head", 1, "shape head solref"),
    ("geom_contype", OBJ.mjOBJ_GEOM, "boot_l", None, "shape boot_l contact"),
    ("geom_pos", OBJ.mjOBJ_GEOM, "floor", 2, "floor height"),
    ("geom_friction", OBJ.mjOBJ_GEOM, "floor", 0, "floor friction"),
    ("geom_solref", OBJ.mjOBJ_GEOM, "floor", 0, "floor solref"),
    ("jnt_range", OBJ.mjOBJ_JOINT, "upper_arm_l_z", 1, "joint upper_arm_l_z range"),
    ("jnt_axis", OBJ.mjOBJ_JOINT, "shin_r_x", 1, "joint shin_r_x axis"),
    ("actuator_gainprm", OBJ.mjOBJ_ACTUATOR, "thigh_l_x", 0, "servo thigh_l_x gains"),
    ("actuator_biasprm", OBJ.mjOBJ_ACTUATOR, "forearm_r_x", 2, "servo forearm_r_x gains"),
    ("jnt_range", OBJ.mjOBJ_JOINT, "boot_l_x", 0, "joint boot_l_x range"),
    ("actuator_gainprm", OBJ.mjOBJ_ACTUATOR, "boot_r_x", 0, "servo boot_r_x gains"),
    ("dof_armature", OBJ.mjOBJ_JOINT, "boot_l_x", None, "joint boot_l_x drive inertia"),
    ("dof_armature", OBJ.mjOBJ_JOINT, "shin_r_x", None, "joint shin_r_x drive inertia"),
    ("actuator_forcerange", OBJ.mjOBJ_ACTUATOR, "boot_l_x", 1, "servo boot_l_x torque limit"),
    ("actuator_forcelimited", OBJ.mjOBJ_ACTUATOR, "boot_r_x", None, "servo boot_r_x torque limit"),
    ("actuator_forcelimited", OBJ.mjOBJ_ACTUATOR, "shin_l_x", None, "servo shin_l_x torque limit"),
    ("site_pos", OBJ.mjOBJ_SITE, "thruster_palm_l", 2, "thruster palm_l site"),
    ("site_quat", OBJ.mjOBJ_SITE, "thruster_boot_r", 1, "thruster boot_r site"),
]


@pytest.mark.parametrize("array, kind, name, column, fact", DRIFTS)
def test_every_drift_in_the_compiled_model_is_named(spec, envelope, array, kind, name, column, fact):
    model = build_model(spec)
    row = mujoco.mj_name2id(model, kind, name)
    if array == "dof_armature":
        row = model.jnt_dofadr[row]
    values = getattr(model, array)
    step = 1 if np.issubdtype(values.dtype, np.integer) else 0.01
    if values.dtype == bool:
        values[row] = not values[row]
    elif column is None:
        values[row] += step
    else:
        values[row, column] += step
    with pytest.raises(ParityError, match=fact):
        check_parity(model, spec, envelope)


def _segment(spec, name):
    return next(row for row in spec["skeleton"]["segments"] if row["name"] == name)


@pytest.mark.parametrize("change, problem", [
    (lambda s: _segment(s, "thigh_l").__setitem__("mass_kg", 9.0), "not mass_kg"),
    (lambda s: _segment(s, "shin_l").__setitem__("parent", "knee"), "unknown parent"),
    (lambda s: _segment(s, "forearm_l").__setitem__("limits_rad", [[0.0, 1.0], [0.0, 1.0]]), "takes 1 limit"),
    (lambda s: _segment(s, "shin_l").__setitem__("limits_rad", [[1.0, 0.0]]), "low < high"),
    (lambda s: _segment(s, "head").__setitem__("box_m", {"size": [0.1, 0.1, 0.1], "centre": [0.0, 1.6, 0.0]}),
     "exactly one shape"),
    (lambda s: _segment(s, "head").__setitem__("hold", dict(_segment(s, "boot_l")["hold"])), "nothing to hold"),
    (lambda s: _segment(s, "boot_l")["hold"].pop("max_torque_nm"), "max_torque_nm"),
    (lambda s: _segment(s, "boot_l")["hold"].__setitem__("max_torque_nm", 0.0), "max_torque_nm"),
    (lambda s: _segment(s, "head").__setitem__("parent", None), "free joint"),
    (lambda s: _segment(s, "boot_l").__setitem__("to", "toe_l"), "unknown joint"),
    (lambda s: s["thrusters"][0].__setitem__("axis", [0.0, 2.0, 0.0]), "unit vector"),
    (lambda s: s["thrusters"][1].__setitem__("segment", "hand_l"), "unknown segment"),
    (lambda s: s["skeleton"]["segments"].reverse(), "before its parent"),
    (lambda s: s["skeleton"]["joints"].append({"name": "knee_r", "at": [0.0, 0.5, 0.0]}), "defined twice"),
])
def test_a_contradictory_skeleton_is_refused(spec, change, problem):
    broken = copy.deepcopy(spec)
    change(broken)
    with pytest.raises(SuitSpecError, match=problem):
        validate_suit_spec(broken)


def test_the_right_side_mirrors_the_left(spec):
    """x negated for points and thrust axes; a hinge's y and z ranges reversed (rotations in the mirror plane)."""
    joints, found = skeleton.joints(spec), {s.name: s for s in skeleton.segments(spec)}
    assert np.array_equal(joints["knee_r"], joints["knee_l"] * [-1, 1, 1])
    left, right = found["upper_arm_l"], found["upper_arm_r"]
    assert right.parent == "torso" and right.head == "shoulder_r" and right.tail == "elbow_r"
    assert right.limits_rad[0] == left.limits_rad[0]
    assert right.limits_rad[2] == (-left.limits_rad[2][1], -left.limits_rad[2][0])
    assert found["boot_r"].box.centre[0] == -found["boot_l"].box.centre[0]
    palms = {t.name: t for t in skeleton.thrusters(spec)}
    assert palms["palm_r"].segment == "forearm_r" and palms["palm_r"].exit_m[0] == -palms["palm_l"].exit_m[0]


def test_an_unknown_segment_on_a_drawn_part_is_refused(spec, tmp_path):
    from backend.sim3d.visuals import VisualPart
    part = VisualPart("tail", "armor", tmp_path / "x.obj", (1.0, 1.0, 1.0, 1.0), 0.0, 0.5, 0.5)
    with pytest.raises(SuitSpecError, match="not in the skeleton"):
        build_model(spec, [part])


def test_gravity_and_step_drift_are_named(spec, envelope):
    model = build_model(spec)
    model.opt.gravity[2] *= 1.01
    model.opt.timestep *= 2.0
    model.opt.integrator = mujoco.mjtIntegrator.mjINT_EULER
    errors = "\n".join(parity_errors(model, spec, envelope))
    assert "gravity" in errors and "timestep" in errors and "integrator" in errors


def test_a_floor_off_the_ground_or_a_drifted_point_mass_refuses_to_arm(spec, envelope, world):
    with pytest.raises(ParityError, match="min_altitude_m"):
        arm(world, {**envelope, "min_altitude_m": 1.0})
    config = copy.deepcopy(DEFAULT_CONFIG)
    config["suit"]["mass"] = 90.0
    with pytest.raises(ParityError, match="point-mass mass"):
        arm(world, envelope, SuitSimulation(config=config).flight_dynamics)


def test_the_world_steps_whole_physics_steps_per_control_tick(spec):
    world = SuitWorld(spec)
    assert world.physics_steps * world.model.opt.timestep == pytest.approx(spec["simulation_3d"]["control_dt_s"])
    assert np.isclose(world.control_dt_s, spec["simulation_3d"]["control_dt_s"])


def test_the_rest_centre_of_mass_stands_inside_the_boots_by_the_stance_margin(spec, envelope, world):
    """Parity's stance check (docs/specs/step4_mujoco_flight.md §3.2): 8.35 cm inside the boots' support polygon
    (to the heel) arms; a margin asked past that is refused, naming the stance value."""
    from backend.sim3d.parity import _depth_inside, _support_polygon
    hull = _support_polygon(spec)
    assert _depth_inside(np.zeros(2), hull) == pytest.approx(0.085)        # the heel edge, from the suit's origin
    assert _depth_inside(np.array([0.0, -0.1]), hull) < 0.0                  # behind the heel: outside
    assert parity_errors(world.model, spec, envelope) == []
    strict = validate_suit_spec({**spec, "stance": {"min_tipping_margin_m": 0.09}})
    errors = parity_errors(world.model, strict, envelope)
    assert len(errors) == 1 and "stance.min_tipping_margin_m" in errors[0] and "0.0835" in errors[0]
