"""The drawn suit: loaded only when every file is what the build measured, for this spec, and never felt."""
import copy
import json

import mujoco
import numpy as np
import pytest

from backend.asset_manifest import FORMAT, MANIFEST_NAME, obj_facts, provenance, union_aabb
from backend.sim3d.loop import ClosedLoop, arm, fly
from backend.sim3d.model import HIDDEN_GROUP, TORSO_GEOM, VISUAL_GROUP, build_model
from backend.sim3d.parity import parity_errors
from backend.sim3d.visuals import VisualsError, load_visuals
from backend.sim3d.world import SuitWorld

# A closed box: 8 corners, 12 triangles (a stand-in for one exported Blender part), under the 1.8 m body.
FACES = [(1, 3, 4, 2), (5, 6, 8, 7), (1, 2, 6, 5), (3, 7, 8, 4), (1, 5, 7, 3), (2, 4, 8, 6)]


def _obj_text(top: float = 1.7) -> str:
    corners = [(x, y, z) for x in (-0.2, 0.2) for y in (-0.1, 0.1) for z in (0.0, top)]
    vertices = "".join(f"v {x} {y} {z}\n" for x, y, z in corners)
    triangles = "".join(f"f {a} {b} {c}\nf {a} {c} {d}\n" for a, b, c, d in FACES)
    return "o part\n" + vertices + triangles


def _look(file: str, material: str = "armor") -> dict:
    return {"segment": "torso", "material": material, "file": file, "rgba": [0.4, 0.42, 0.45, 1.0],
            "emission": 0.0, "specular": 0.8, "shininess": 0.7}


def _manifest(root, spec, looks) -> dict:
    """What the build writes: each part's look plus the facts measured from its file."""
    measured = lambda look: "file" in look and (root / look["file"]).is_file()  # noqa: E731
    parts = [{**look, **obj_facts(root / look["file"])} if measured(look) else look for look in looks]
    boxes = [part["aabb"] for part in parts if "aabb" in part]
    return {**provenance(spec, {}), "suit_aabb": union_aabb(boxes) if boxes else None, "parts": parts, "files": []}


def _write(root, spec, looks=None, change=lambda manifest: None):
    (root / "mujoco" / "torso").mkdir(parents=True, exist_ok=True)
    for name in ("armor", "seam"):
        (root / "mujoco" / "torso" / f"{name}.obj").write_text(_obj_text())
    looks = looks if looks is not None else [_look("mujoco/torso/armor.obj"), _look("mujoco/torso/seam.obj", "seam")]
    manifest = _manifest(root, spec, looks)
    change(manifest)
    (root / MANIFEST_NAME).write_text(json.dumps(manifest))
    return root


@pytest.fixture
def visuals_dir(tmp_path, spec):
    return _write(tmp_path, spec)


def test_a_matching_model_loads(spec, visuals_dir):
    parts = load_visuals(spec, visuals_dir)
    assert [p.name for p in parts] == ["torso__armor", "torso__seam"]
    assert all(p.mesh_file.is_file() for p in parts)


def _set(key, value):
    return lambda manifest: manifest.__setitem__(key, value)


def _set_part(key, value):
    return lambda manifest: manifest["parts"][0].__setitem__(key, value)


@pytest.mark.parametrize("looks, change, reason", [
    (None, _set("format", FORMAT + 1), "not a format"),
    (None, _set("body_sha256", "0" * 64), "built for"),
    (None, _set("parts", []), "lists no parts"),
    ([_look("mujoco/torso/missing.obj")], lambda m: None, "missing mesh"),
    ([_look("mujoco/torso/armor.obj")] * 2, lambda m: None, "twice"),
    (None, _set_part("rgba", [2.0, 0.0, 0.0, 1.0]), "rgba"),
    (None, _set_part("rgba", [0.5, 0.5, 0.5]), "4 values"),
    (None, lambda m: m["parts"][0].pop("emission"), "incomplete"),
    ([{"segment": "torso"}], lambda m: None, "no file"),
    (None, _set_part("triangle_count", 11), "disagree"),
    (None, _set_part("single_object", False), "disagree"),
    (None, _set_part("sha256", "0" * 64), "changed since"),
])
def test_a_model_that_does_not_match_is_refused_with_the_reason(spec, tmp_path, looks, change, reason):
    _write(tmp_path, spec, looks, change)
    with pytest.raises(VisualsError, match=reason):
        load_visuals(spec, tmp_path)


def test_meshes_built_for_another_body_are_refused(spec, visuals_dir):
    other = copy.deepcopy(spec)
    other["body"]["height_m"] += 0.1
    with pytest.raises(VisualsError, match="built for"):
        load_visuals(other, visuals_dir)


def test_a_mesh_edited_after_the_build_is_refused(spec, visuals_dir):
    (visuals_dir / "mujoco" / "torso" / "seam.obj").write_text(_obj_text(1.6))
    with pytest.raises(VisualsError, match="changed since"):
        load_visuals(spec, visuals_dir)


def test_a_suit_taller_than_the_body_is_refused(spec, tmp_path):
    root = _write(tmp_path, spec)
    (root / "mujoco" / "torso" / "seam.obj").write_text(_obj_text(spec["body"]["height_m"] + 0.01))
    # measured honestly, so every fact matches its file: the suit is simply taller than the body
    manifest = _manifest(root, spec, [_look("mujoco/torso/armor.obj"), _look("mujoco/torso/seam.obj", "seam")])
    (root / MANIFEST_NAME).write_text(json.dumps(manifest))
    with pytest.raises(VisualsError, match="outside the"):
        load_visuals(spec, root)


def test_a_mesh_outside_the_model_folder_is_refused_even_if_it_exists(spec, tmp_path):
    root = tmp_path / "model"
    (tmp_path / "outside.obj").write_text(_obj_text())
    _write(root, spec, [_look("../outside.obj")])
    with pytest.raises(VisualsError, match="missing mesh"):
        load_visuals(spec, root)


def test_a_mesh_of_several_objects_is_refused(spec, tmp_path):
    """MuJoCo would load every vertex but only the first object's faces: half a suit, silently."""
    root = tmp_path
    (root / "mujoco" / "torso").mkdir(parents=True)
    (root / "mujoco" / "torso" / "armor.obj").write_text(_obj_text() + _obj_text())
    manifest = _manifest(root, spec, [_look("mujoco/torso/armor.obj")])
    (root / MANIFEST_NAME).write_text(json.dumps(manifest))
    with pytest.raises(VisualsError, match="several objects"):
        load_visuals(spec, root)


def test_facts_count_every_polygon_as_triangles_and_measure_bounds(tmp_path):
    """MuJoCo triangulates an n-cornered face into n - 2 triangles; the count must agree for any file."""
    mesh = tmp_path / "shape.obj"
    mesh.write_text("o shape\nv 0 0 0\nv 1 0 0\nv 1 1 0\nv 0 1 0\nv 0.5 1.5 0.25\nf 1 2 3 4\nf 3 5 4\nf 1 2 3 4 5\n")
    facts = obj_facts(mesh)
    assert facts["triangle_count"] == 2 + 1 + 3 and facts["single_object"]
    assert facts["aabb"] == {"min": [0.0, 0.0, 0.0], "max": [1.0, 1.5, 0.25]}


def test_a_missing_or_garbled_manifest_is_refused(spec, tmp_path):
    with pytest.raises(VisualsError, match="no suit model"):
        load_visuals(spec, tmp_path)
    (tmp_path / MANIFEST_NAME).write_text("{not json")
    with pytest.raises(VisualsError, match="cannot read"):
        load_visuals(spec, tmp_path)


def test_drawn_parts_never_collide_or_weigh(spec, envelope, visuals_dir):
    model = build_model(spec, load_visuals(spec, visuals_dir))
    assert parity_errors(model, spec, envelope) == []  # mass, inertia and centre of mass are the box's
    visual = [g for g in range(model.ngeom) if model.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH]
    assert visual and all(model.geom_contype[g] == 0 and model.geom_conaffinity[g] == 0 for g in visual)
    assert all(model.geom_group[g] == VISUAL_GROUP for g in visual)
    torso = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, TORSO_GEOM)
    assert model.geom_group[torso] == HIDDEN_GROUP


def _landing(world: SuitWorld, envelope) -> np.ndarray:
    world.reset([0.0, 3.0, 0.0])
    ticks = fly(ClosedLoop(world, arm(world, envelope)), lambda *_: np.zeros(3), 4.0)
    return np.array([np.concatenate([t.state.as_array(), t.state.attitude, [t.state.on_ground]]) for t in ticks])


def test_the_flight_is_identical_with_and_without_the_drawn_suit(spec, envelope, visuals_dir):
    plain = _landing(SuitWorld(spec), envelope)
    drawn = _landing(SuitWorld(spec, build_model(spec, load_visuals(spec, visuals_dir))), envelope)
    assert np.array_equal(plain, drawn)
