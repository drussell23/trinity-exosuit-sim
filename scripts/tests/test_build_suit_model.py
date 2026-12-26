"""Building the suit model: the runner (without Blender) and, when Blender is installed, what it builds."""
import copy
import json
import subprocess
import sys
import struct
from pathlib import Path

import pytest

import build_suit_model as runner
from backend.asset_manifest import MANIFEST_NAME, file_sha256, verify
from backend.visual_profile import load_visual_profile

SEGMENTS = {"torso", "head", "upper_arm_r", "upper_arm_l", "forearm_r", "forearm_l",
            "thigh_r", "thigh_l", "shin_r", "shin_l", "boot_r", "boot_l"}


def test_blender_comes_from_the_environment_first(monkeypatch, tmp_path):
    fake = tmp_path / "blender"
    fake.write_text("")
    monkeypatch.setenv(runner.BLENDER_ENV, str(fake))
    assert runner.find_blender() == fake
    monkeypatch.setenv(runner.BLENDER_ENV, str(tmp_path / "missing"))
    with pytest.raises(runner.BuildError, match="not a file"):
        runner.find_blender()


def test_a_missing_blender_is_named(monkeypatch):
    monkeypatch.delenv(runner.BLENDER_ENV, raising=False)
    monkeypatch.setattr(runner.shutil, "which", lambda name: None)
    monkeypatch.setattr(runner, "INSTALL_GLOBS", {})
    with pytest.raises(runner.BuildError, match="Blender not found"):
        runner.find_blender()


def test_the_command_fails_on_script_errors_and_carries_the_profile_rig_and_generated_suit(tmp_path):
    command = runner.blender_command(Path("blender"), tmp_path, tmp_path / "out", 0)
    assert command[command.index("--python-exit-code") + 1] == "1"
    for flag, name in (("--rig-json", runner.RIG_JSON), ("--profile-json", runner.PROFILE_JSON), ("--suit-json", runner.SUIT_JSON)):
        assert command[command.index(flag) + 1] == str(tmp_path / name)


def test_the_suit_is_generated_outside_blender_and_survives_json(tmp_path):
    """Blender's Python has no scipy: the suit (polygon plates included) is generated here and read back
    there exactly."""
    look, spec = load_visual_profile(), runner.load_suit_spec()
    runner.write_inputs(tmp_path, look, spec)
    read = runner.design.suit_from_json(json.loads((tmp_path / runner.SUIT_JSON).read_text()))
    made = runner.design.generate(look, runner.skeleton.rig(spec))
    assert read == made


def test_a_bad_profile_override_is_refused_before_blender_runs(monkeypatch, tmp_path):
    monkeypatch.setattr(runner, "run_blender", lambda command: pytest.fail("Blender ran"))
    broken = copy.deepcopy(load_visual_profile())
    broken["export"]["texture_px"] = 0
    with pytest.raises(runner.VisualProfileError, match="texture_px"):
        runner.build(tmp_path / "model", 0, blender=Path("blender"), profile=broken)


def test_a_build_that_would_not_verify_is_never_swapped_in(monkeypatch, tmp_path):
    """Blender 'succeeds' but writes a mesh of two objects: the old build stays, nothing half-done remains."""
    out = tmp_path / "model"
    out.mkdir()
    (out / "kept.txt").write_text("previous build")

    def fake_blender(command):
        scratch = Path(command[command.index("--out-dir") + 1])
        mesh = scratch / "mujoco" / "torso" / "armor.obj"
        mesh.parent.mkdir(parents=True)
        mesh.write_text("o a\nv 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\no b\nf 1 3 2\n")
        draft = scratch / "mujoco" / "parts.json"
        draft.write_text(json.dumps({"parts": [{"segment": "torso", "material": "armor", "file": "torso/armor.obj",
                                                "rgba": [0, 0, 0, 1], "emission": 0, "specular": 0, "shininess": 0}]}))
        return [mesh, draft]
    monkeypatch.setattr(runner, "run_blender", fake_blender)
    with pytest.raises(runner.BuildError, match="several objects"):
        runner.build(out, 0, blender=Path("blender"))
    assert (out / "kept.txt").read_text() == "previous build"
    assert sorted(p.name for p in tmp_path.iterdir()) == ["model"]


def test_a_failed_build_keeps_the_previous_output(monkeypatch, tmp_path):
    out = tmp_path / "model"
    out.mkdir()
    (out / "kept.txt").write_text("previous build")

    def fail(command):
        raise runner.BuildError("Blender failed")
    monkeypatch.setattr(runner, "run_blender", fail)
    with pytest.raises(runner.BuildError):
        runner.build(out, 0, blender=Path("blender"))
    assert (out / "kept.txt").read_text() == "previous build"
    assert sorted(p.name for p in tmp_path.iterdir()) == ["model"]


def test_the_build_reports_each_stages_time(tmp_path, capsys):
    """Blender prints each stage's seconds (blender_unity.stage_done); the runner passes them on."""
    made = tmp_path / "made.txt"
    made.write_text("x")
    script = f"print({runner.STAGE_MARK + 'bake ao 12.50'!r}); print({runner.OUTPUT_MARK + str(made)!r})"
    assert runner.run_blender([sys.executable, "-c", script]) == [made]
    assert "stage bake ao: 12.50 s" in capsys.readouterr().err


def _blender_or_skip() -> Path:
    try:
        return runner.find_blender()
    except runner.BuildError:
        pytest.skip("Blender is not installed here")


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    """The real build, baked at the shipped 4K, shared by the tests below: (folder, files written). Not a smaller
    map: at 1K the decal glyphs and bevel strips fall under a texel and the bake rightly refuses its holes."""
    blender = _blender_or_skip()
    out = tmp_path_factory.mktemp("build") / "model"
    return out, runner.build(out, 0, blender=blender, profile=load_visual_profile())


def test_the_build_writes_every_output_and_a_manifest_that_verifies(built):
    out, written = built
    names = {p.relative_to(out).as_posix() for p in written}
    assert {"trinity_exosuit.blend", "unity/trinity_exosuit.glb", MANIFEST_NAME} <= names
    assert {f"unity/textures/{m}.png" for m in ("albedo", "normal", "orm", "emissive")} <= names
    assert not any(p.name == "parts.json" for p in out.rglob("*")), "the draft parts list was left behind"
    manifest = verify(out, runner.load_suit_spec())
    assert {part["segment"] for part in manifest["parts"]} == SEGMENTS
    assert all(entry["sha256"] == file_sha256(out / entry["file"]) for entry in manifest["files"])
    assert manifest["suit_aabb"]["min"][2] == pytest.approx(0.0, abs=1e-6), "the soles are not at the origin"


def _glb(path: Path) -> dict:
    data = path.read_bytes()
    assert data[:4] == b"glTF"
    length = struct.unpack("<I", data[12:16])[0]
    return json.loads(data[20:20 + length])


def test_the_unity_asset_is_one_rig_with_lods_and_a_baked_pbr_material(built):
    out, _ = built
    gltf = _glb(out / "unity" / "trinity_exosuit.glb")
    lods = sorted(mesh["name"] for mesh in gltf["meshes"])
    assert lods == [f"trinity_exosuit_{lod['name']}" for lod in load_visual_profile()["export"]["lods"]]
    assert len(gltf["skins"]) == 1 and {gltf["nodes"][j]["name"] for j in gltf["skins"][0]["joints"]} == SEGMENTS
    triangles = [gltf["accessors"][m["primitives"][0]["indices"]]["count"] // 3 for m in sorted(
        gltf["meshes"], key=lambda m: m["name"])]
    assert triangles == sorted(triangles, reverse=True) and len(set(triangles)) == len(triangles), "each LOD lighter"
    budgets = [lod["max_triangles"] for lod in load_visual_profile()["export"]["lods"]]
    assert all(count <= budget for count, budget in zip(triangles, budgets)), (triangles, budgets)
    for mesh in gltf["meshes"]:
        assert {"TEXCOORD_0", "JOINTS_0", "WEIGHTS_0"} <= set(mesh["primitives"][0]["attributes"])
    (material,) = gltf["materials"]
    pbr = material["pbrMetallicRoughness"]
    assert {"baseColorTexture", "metallicRoughnessTexture"} <= set(pbr)
    assert {"normalTexture", "occlusionTexture", "emissiveTexture"} <= set(material)
    assert material["occlusionTexture"]["index"] == pbr["metallicRoughnessTexture"]["index"], "ORM is not one map"


AO_PROBE = """
import bpy, json, random
import numpy as np
from mathutils.bvhtree import BVHTree
obj = bpy.data.objects["trinity_exosuit_LOD0"]
mesh = obj.data
image = bpy.data.images["trinity_exosuit_orm"]
size = image.size[0]
pixels = np.empty(size * size * 4, dtype=np.float32)
image.pixels.foreach_get(pixels)
red = pixels.reshape(size, size, 4)[..., 0]
uv = mesh.uv_layers.active.data
points = [v.co for v in mesh.vertices]
bone = [v.groups[0].group for v in mesh.vertices]
faces = {}
for p in mesh.polygons:
    faces.setdefault(bone[p.vertices[0]], []).append(p.vertices[:])
own = {b: BVHTree.FromPolygons(points, f) for b, f in faces.items()}
every = BVHTree.FromPolygons(points, [p.vertices[:] for p in mesh.polygons])
random.seed(7)
found = {"open": [], "covered": [], "by_another_bone": []}
for face in random.sample(list(mesh.polygons), 6000):
    u, v = (sum(uv[l].uv[k] for l in face.loop_indices) / face.loop_total for k in (0, 1))
    start = face.center + face.normal * 1e-4
    if own[bone[face.vertices[0]]].ray_cast(start, face.normal, REACH)[0] is not None:
        kind = "covered"
    elif every.ray_cast(start, face.normal, REACH)[0] is not None:
        kind = "by_another_bone"
    else:
        kind = "open"
    found[kind].append(float(red[min(size - 1, int(v * size)), min(size - 1, int(u * size))]))
print("AO " + json.dumps({k: [float(np.median(v)), len(v)] for k, v in found.items()}))
"""


def test_the_baked_occlusion_lights_open_armour_and_darkens_what_it_covers(built):
    """ORM red is ambient occlusion. A face with nothing of the suit within ao_distance_m along its normal bakes
    near 1; a face under a plate of its own bone (its underside, the undersuit beneath) near 0. The bake once saw
    the original objects, the other LODs and the floor sitting where the baked mesh is, and every texel came out
    black: open faces must stay lit. A face covered only by another bone's parts (the chest under the hanging arm)
    must bake as lit as an open one: that shadow moves with the pose, and baked in it would be a scar."""
    out, _ = built
    profile = load_visual_profile()
    reach = profile["export"]["ao_distance_m"] * runner.load_suit_spec()["body"]["height_m"] / profile["nominal_height_m"]
    result = subprocess.run([str(_blender_or_skip()), "--background", str(out / "trinity_exosuit.blend"), "--python-exit-code",
                             "1", "--python-expr", f"REACH = {reach!r}\n" + AO_PROBE], capture_output=True, text=True)
    found = json.loads(next(l for l in result.stdout.splitlines() if l.startswith("AO "))[3:])
    print("AO medians and face counts:", found)
    medians = {kind: median for kind, (median, _) in found.items()}
    assert medians["open"] > 0.75 and medians["covered"] < 0.25 and medians["by_another_bone"] > 0.75, found


OPENING_STATE = """
import bpy, json
scene = bpy.context.scene
suit = bpy.data.collections["Trinity Exosuit"]
print("STATE " + json.dumps({
    "segments": sorted(c.name for c in suit.children),
    "loose": [o.name for o in scene.collection.objects],
    "selected": [o.name for o in bpy.context.view_layer.objects if o.select_get()],
    "shading": sorted({a.spaces.active.shading.type for s in bpy.data.screens for a in s.areas if a.type == "VIEW_3D"}),
    "studio_lit": sorted({(a.spaces.active.shading.use_scene_lights, a.spaces.active.shading.use_scene_world)
                          for s in bpy.data.screens for a in s.areas if a.type == "VIEW_3D"}),
    "engine": scene.render.engine,
    "bevels": [(o.name, o["origin"], o["extent_m"], o.modifiers["bevel"].segments) for c in suit.children
               for o in c.objects if "bevel" in o.modifiers],
}))
"""


def test_the_blend_opens_ready_to_look_at(built):
    """Grouped by segment, nothing selected, materials lit by the studio: not a grey, all-selected flat list."""
    out, _ = built
    result = subprocess.run([str(_blender_or_skip()), "--background", str(out / "trinity_exosuit.blend"),
                             "--python-exit-code", "1", "--python-expr", OPENING_STATE], capture_output=True, text=True)
    line = next(l for l in result.stdout.splitlines() if l.startswith("STATE "))
    state = json.loads(line[len("STATE "):])
    assert set(state["segments"]) == SEGMENTS and state["loose"] == [] and state["selected"] == []
    assert state["shading"] == ["MATERIAL"]
    assert state["studio_lit"] == [[True, True]] and state["engine"] == "BLENDER_EEVEE", "lit by the studio, not a stock HDRI"
    geometry = load_visual_profile()["geometry"]
    wrong = [(name, extent, segments) for name, _, extent, segments in state["bevels"]
             if segments != geometry["small_part_bevel_segments" if extent < geometry["small_part_m"] else "bevel_segments"]]
    assert wrong == [], "a part's bevel segments do not follow its largest size"
    small = {origin.rsplit(":", 1)[-1] for _, origin, extent, _ in state["bevels"] if extent < geometry["small_part_m"]}
    assert {"small_bolt", "hex_bolt", "tick"} <= small, small
    plates = {s for name, origin, _, s in state["bevels"] if origin.startswith("plate:")}
    assert plates == {geometry["bevel_segments"]}, "every plate, thin ones too (vambrace_accent, 4.9 mm), keeps its segments"


def test_the_build_report_accounts_for_every_triangle_and_measures_the_texels(built):
    """build_report.json: triangles by origin add up to each LOD the .glb carries; texel density follows
    export.uv_texel_weights (skin and inward faces coarser than outer armour, the helmet finest)."""
    out, written = built
    assert out / "build_report.json" in written
    found = json.loads((out / "build_report.json").read_text())
    triangles, texels = found["triangles"], found["texels"]
    gltf = _glb(out / "unity" / "trinity_exosuit.glb")
    shipped = {m["name"]: gltf["accessors"][m["primitives"][0]["indices"]]["count"] // 3 for m in gltf["meshes"]}
    assert triangles["total"] == triangles["lods"]["trinity_exosuit_LOD0"]
    assert triangles["lods"] == shipped, "every LOD ships exactly the triangles the report counts"
    assert sum(triangles["by_family"].values()) == triangles["total"]
    assert triangles["paint_total"] == sum(n for m, n in triangles["by_material"].items() if m.startswith("paint_")) > 0
    assert {"small_bolt", "hex_bolt"} <= set(triangles["hardware_by_kind"]) and triangles["decals_by_placement"]
    material = texels["by_material"]
    assert material["undersuit/outward"] > material["armor/outward"] < material["armor/inward"]
    assert texels["by_segment"]["head"] < texels["by_segment"]["thigh"]
    assert 0.3 < texels["uv_fill"] <= 1.0 and "thigh_front_r" in texels["by_part"]   # a margin per island once left 0.14
    bake = found["bake"]   # the projected bake: buckets, every pass timed, identity, coverage and bleed all passed
    assert bake["buckets"] == len(bake["parts_per_bucket"]) >= 2 and sum(bake["parts_per_bucket"]) >= len(texels["by_part"])
    identity = bake["identity"]
    assert identity["crossed"] == 0 < identity["interior_texels"]
    assert identity["missed"] <= load_visual_profile()["floaters"]["identity_missed_share"] * identity["interior_texels"]
    assert set(bake["pass_seconds"]) == {"identity", "albedo", "roughness", "metallic", "emissive", "normal", "ao"}
    assert all(fact["over"] == 0 for fact in bake["bleed"].values())


UV_PROBE = """
import bpy, bmesh, json, sys
import numpy as np
sys.path.insert(0, ASSETS)
import blender_unity as u, blender_uv
from design import Bone
from report import texel_report
bpy.ops.wm.read_factory_settings(use_empty=True)
def box(name, material, size, inward):
    mesh = bpy.data.meshes.new(name); obj = bpy.data.objects.new(name, mesh)
    bpy.context.scene.collection.objects.link(obj)
    made = bmesh.new(); bmesh.ops.create_cube(made, size=size)
    if inward:
        bmesh.ops.reverse_faces(made, faces=made.faces)
    made.to_mesh(mesh)
    obj["segment"], obj["material"] = "a", material
    return obj
parts = [box("skin", "undersuit", 0.2, False), box("plate", "armor", PLATE_M, False), box("liner", "armor", 0.25, True),
         box("ink", "paint_white", 0.04, False)]
sliver = bpy.data.meshes.new("sliver")   # a zero-width face (a bevel's or glyph's): no measurable density
sliver.from_pydata([(0.4, 0, 0), (0.5, 0, 0), (0.6, 0, 0), (0.45, 0, 0)], [], [(0, 1, 2, 3)])
parts.append(bpy.data.objects.new("sliver", sliver)); bpy.context.scene.collection.objects.link(parts[-1])
parts[-1]["segment"], parts[-1]["material"] = "a", "armor"
weights = {"materials": {"undersuit": 0.5}, "segments": {}, "inward": 0.4,
           "floor": {"materials": ["paint_white"], "max_mm_per_texel": FLOOR_MM, "min_island_width_px": 1.0, "aim": 0.97, "passes": 3}}
into = bpy.data.collections.new("u"); bpy.context.scene.collection.children.link(into)
joined = u.joined_mesh(parts, "joined", into, WELD_M, weights)
too_wide = None
try:
    blender_uv.unwrap_weighted(u.joined_mesh(parts, "wide", into, WELD_M, weights), {"uv_island_gap_px": 200, "texture_px": 512,
                               "uv_min_fill": 0.4, "uv_texel_weights": weights}, {"a": Bone("a", (0, 0, -0.05), (0, 0, 0.05), None)})
except ValueError as error:
    too_wide = str(error)
found = blender_uv.unwrap_weighted(joined, {"uv_island_gap_px": 4, "texture_px": 512, "uv_min_fill": 0.3, "uv_texel_weights": weights},
                                   {"a": Bone("a", (0, 0, -0.05), (0, 0, 0.05), None)})   # shorter than the boxes: every cap faces off its end
named = [{**f, "part": parts[f["part"]].name, "material": parts[f["part"]]["material"], "segment": "a"} for f in found]
report = texel_report(named, 1024)
uv = np.array([l.uv[:] for l in joined.data.uv_layers.active.data])
grid = np.zeros((512, 512), int)
for poly in joined.data.polygons:
    corners = uv[list(poly.loop_indices)] * 512
    low, high = np.floor(corners.min(0)).astype(int), np.ceil(corners.max(0)).astype(int)
    ys, xs = np.mgrid[low[1]:high[1], low[0]:high[0]] + 0.5
    inside = np.ones(xs.shape, bool)
    for i in range(len(corners)):
        a, b = corners[i], corners[(i + 1) % len(corners)]
        inside &= (b[0] - a[0]) * (ys - a[1]) - (b[1] - a[1]) * (xs - a[0]) >= 0
    grid[low[1]:high[1], low[0]:high[0]] += inside
print("UV " + json.dumps({"fill": report["uv_fill"], "material": report["by_material"], "inward": sorted({f["inward"] for f in named if f["part"] == "liner"}),
                          "overlap": int((grid > 1).sum()), "within": bool(uv.min() >= 0 and uv.max() <= 1), "too_wide": too_wide}))
"""


def _uv_probe(plate_m: float, floor_mm: float) -> dict:
    """UV_PROBE run in Blender with an armour box plate_m wide and the ink held to floor_mm per texel."""
    assets = Path(runner.__file__).resolve().parent.parent / "assets" / "exosuit"
    # WELD_M 0: nothing mended, so the zero-width sliver part reaches the unwrap (its density is what is held)
    head = f"ASSETS = {str(assets)!r}\nPLATE_M = {plate_m!r}\nFLOOR_MM = {floor_mm!r}\nWELD_M = 0.0\n"
    result = subprocess.run([str(_blender_or_skip()), "--background", "--factory-startup", "--python-exit-code", "1",
                             "--python-expr", head + UV_PROBE], capture_output=True, text=True)
    line = next((l for l in result.stdout.splitlines() if l.startswith("UV ")), None)
    assert line is not None, result.stderr[-3000:]
    return json.loads(line[3:])


def test_uv_islands_are_packed_by_weight_without_overlap():
    """Skin weighted 0.5 gets half the armour's texel density; a box whose faces turn in toward the bone
    (a plate's lining) is found inward and gets 0.4 of it; every island inside the map, none over another.
    A zero-width sliver must not shrink the rest (unheld, its density correction is in the ten thousands).
    The ink's floor is set out of reach of the weights here (1 m per texel): it changes nothing."""
    found = _uv_probe(0.3, 1000.0)
    density = found["material"]
    assert density["undersuit/outward"] / density["armor/outward"] == pytest.approx(2.0, rel=0.02)
    assert density["armor/inward"] / density["armor/outward"] == pytest.approx(2.5, rel=0.02)
    assert found["inward"] == [True] and found["overlap"] == 0 and found["within"], found
    assert found["fill"] > 0.3, found
    assert found["too_wide"] and "uv_min_fill" in found["too_wide"], "gaps too wide for the map must fail the build"


def test_more_armour_never_starves_the_ink_below_its_texel_floor():
    """Weights are shares of the map: grow the armour and, held by its weight alone, the ink's texels grow
    coarser with it (the Block 4A failure: glyph strokes too thin for hole_fill_px). Held to its floor, the
    ink stays no coarser than the floor however much armour is added, and nothing overlaps."""
    loose = [_uv_probe(size, 1000.0)["material"]["paint_white/outward"] for size in (0.3, 0.9)]
    assert loose[1] > 1.5 * loose[0], loose
    floor = 0.8 * loose[0]
    for size in (0.3, 0.9):
        found = _uv_probe(size, floor)
        assert found["material"]["paint_white/outward"] <= floor * 1.0001, (size, found)
        assert found["overlap"] == 0 and found["within"], found


def test_what_blender_builds_loads_into_mujoco_without_changing_the_physics(built):
    from backend.safety.envelope import load_envelope
    from backend.sim3d.model import build_model
    from backend.sim3d.parity import parity_errors
    from backend.sim3d.visuals import load_visuals
    out, _ = built
    spec = runner.load_suit_spec()
    parts = load_visuals(spec, out)
    assert {part.segment for part in parts} == SEGMENTS and any(part.emission > 0 for part in parts)
    model = build_model(spec, parts)
    assert parity_errors(model, spec, load_envelope()) == []
    bare = build_model(spec)
    for name in (part.name for part in parts):  # hardware, decals and all: drawn, never felt, weightless
        geom = model.geom(f"visual_{name}")
        assert (geom.contype[0], geom.conaffinity[0]) == (0, 0), name
    assert model.body_mass.tolist() == bare.body_mass.tolist()
    assert model.body_inertia.tolist() == bare.body_inertia.tolist()
    assert model.body_ipos.tolist() == bare.body_ipos.tolist()
    for part in parts:  # every triangle Blender wrote is drawn: none dropped by the loader
        triangles = sum(line.startswith("f ") for line in part.mesh_file.open())
        assert model.mesh(part.name).facenum[0] == triangles, part.name


DECAL_STATE = """
import bpy, json
from mathutils.bvhtree import BVHTree
depsgraph = bpy.context.evaluated_depsgraph_get()
suit = [o for o in bpy.data.objects if o.type == "MESH" and "segment" in o.keys()]
def own_part(decal):   # the part a decal object was laid on, on its own side (TARGETS: placement -> part)
    placement = max((p for p in TARGETS if decal.startswith(p + "_")), key=len)
    side = decal[-2:] if decal.endswith(("_l", "_r")) else ""
    return bpy.data.objects.get(TARGETS[placement] + side) or bpy.data.objects[TARGETS[placement]]
def height(tree, point):   # above (+) or under (-) the part's surface
    location, normal, _, _ = tree.find_nearest(point)
    return (point - location).dot(normal)
decals = {}
for decal in (o for o in suit if o.name.startswith("decal_")):
    tree = BVHTree.FromObject(own_part(decal.name), depsgraph)
    points = [decal.matrix_world @ v.co for v in decal.data.vertices]
    heights = [height(tree, p) for p in points]
    decals[decal.name] = {"low": min(heights), "high": max(heights), "xy": [(p.x, p.y) for p in points]}
print("DECALS " + json.dumps(decals))
"""


def _decals(out: Path) -> dict:
    targets = {p["name"]: p["target"] for p in load_visual_profile()["decals"]["placements"]}
    result = subprocess.run([str(_blender_or_skip()), "--background", str(out / "trinity_exosuit.blend"),
                             "--python-exit-code", "1", "--python-expr", f"TARGETS = {targets!r}\n" + DECAL_STATE],
                            capture_output=True, text=True)
    return json.loads(next(l for l in result.stdout.splitlines() if l.startswith("DECALS "))[len("DECALS "):])


def test_every_decal_is_laid_on_the_suit_on_each_of_its_sides(built):
    """Each placement's ink is on every side it names, standing on its own part (measured against that part
    alone, every vertex): never under it or floating off it, lifted by lift_m and as thick as its stacked ink.
    A left copy is laid on its right twin and mirrored; the twins' bevels differ by up to half a millimetre,
    so the mirrored ink must be settled on the left part, or it sinks into it or floats."""
    out, _ = built
    made, decals = _decals(out), load_visual_profile()["decals"]
    for placement in decals["placements"]:
        names = [name for name in made if name.startswith(placement["name"] + "_")]
        for side in placement["sides"]:
            assert any(name.endswith("_l") == (side == "left") for name in names), (placement["name"], side)
    factor = runner.load_suit_spec()["body"]["height_m"] / load_visual_profile()["nominal_height_m"]
    layers = max(e["layer"] for elements in decals["designs"].values() for e in elements) + 1
    lift, ink, step = decals["lift_m"] * factor, decals["ink_m"] * factor, 2e-4   # step: the cast across a bevel
    for name, facts in made.items():
        assert facts["low"] >= -step and facts["high"] <= lift + layers * ink + step, (name, facts)
    assert all(facts["high"] >= lift + 0.9 * ink for facts in made.values()), "ink has no thickness"


READING = {"front": (1.0, 0.0), "back": (-1.0, 0.0), "side": (0.0, -1.0), "top": (1.0, 0.0)}  # the right copy's text runs
# along these (x, y); a reader of the left side sees that direction mirrored across x and turned round: (x, -y)


def test_a_left_decal_reads_as_its_right_one_does(built):
    """Both copies of a two-sided decal read the same way to whoever faces them: along each side's reading
    direction the left one is laid out as the right one, not as its mirror image (which reads backwards)."""
    import numpy as np
    out, _ = built
    made = _decals(out)
    quantiles = np.linspace(0, 1, 201)
    for placement in load_visual_profile()["decals"]["placements"]:
        if sorted(placement["sides"]) != ["left", "right"]:
            continue
        rx, ry = READING[placement["view"]]
        layouts = []
        for end, axis in (("_r", (rx, ry)), ("_l", (rx, -ry))):
            points = np.concatenate([made[n]["xy"] for n in made if n.startswith(placement["name"] + "_") and n.endswith(end)])
            along = np.quantile(points @ np.array(axis), quantiles)
            layouts.append(along - along.mean())
        right, left = layouts
        assert np.abs(left - right).mean() < np.abs(left + right[::-1]).mean(), placement["name"]


BAKE_PROBE = """
import sys, bpy
sys.path.insert(0, ASSETS)
import blender_bake as u, blender_unity
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.mesh.primitive_plane_add(size=1.0)
plane = bpy.context.object
bpy.ops.object.mode_set(mode="EDIT"); bpy.ops.mesh.subdivide(number_cuts=3); bpy.ops.object.mode_set(mode="OBJECT")
made = bpy.data.materials.new("tilt"); made.use_nodes = True
tree = made.node_tree
tilt = tree.nodes.new("ShaderNodeNormalMap")
tilt.inputs["Color"].default_value = (0.5, 0.85, 0.85, 1.0)   # leans towards +V: the map's up
tree.links.new(tilt.outputs["Normal"], tree.nodes["Principled BSDF"].inputs["Normal"])
plane.data.materials.append(made)
image = u.new_map("normal", 32)
u.use_cycles(1)
u.bake(plane, image, "NORMAL", 16, normal_space="TANGENT", **u.GLTF_NORMAL_AXES)
pixels = list(image.pixels)
print("GREEN", sum(pixels[1::4]) / (len(pixels) // 4))
try:
    blender_unity.lod_copy(plane, {"name": "probe", "ratio": 1.0, "max_triangles": blender_unity.triangle_count(plane) - 1})
except ValueError as error:
    print("REFUSED", error)
"""


def test_normals_bake_in_gltfs_up_convention_and_a_lod_over_budget_is_refused():
    """A surface leaning towards the texture's up bakes green above grey (OpenGL +Y, what glTF and Unity read);
    a LOD heavier than its max_triangles stops the build."""
    assets = Path(runner.__file__).resolve().parent.parent / "assets" / "exosuit"
    script = f"ASSETS = {str(assets)!r}\n" + BAKE_PROBE
    result = subprocess.run([str(_blender_or_skip()), "--background", "--factory-startup", "--python-exit-code", "1",
                             "--python-expr", script], capture_output=True, text=True)
    lines = {l.split(" ", 1)[0]: l.split(" ", 1)[1] for l in result.stdout.splitlines() if l.startswith(("GREEN", "REFUSED"))}
    assert float(lines["GREEN"]) > 0.7, result.stderr[-2000:]
    assert "over its budget" in lines["REFUSED"]


LOOK_PROBE = """
import sys, json, bpy
sys.path.insert(0, ASSETS)
import blender_materials as m, build_exosuit as b
bpy.ops.wm.read_factory_settings(use_empty=True)
profile = json.loads(PROFILE)
def upstream(socket):
    found, todo = [], [link.from_node for link in socket.links]
    while todo:
        node = todo.pop()
        if node not in found:
            found.append(node)
            todo += [link.from_node for put in node.inputs for link in put.links]
    return found
def value(node, name):
    return round(float(node.inputs[name].default_value), 6)
facts = {}
for name in ("armor", "paint_amber", "glow_cyan"):
    bsdf = m.material(name, profile).node_tree.nodes["Principled BSDF"]
    rough = upstream(bsdf.inputs["Roughness"])
    facts[name] = {
        "anisotropic": value(bsdf, "Anisotropic"),
        "ranges": [[value(n, k) for k in ("From Min", "From Max", "To Min", "To Max")] for n in rough if n.type == "MAP_RANGE"],
        "noise_scales": sorted(round(float(n.inputs["Scale"].default_value[0]), 4) for n in rough if n.type == "MAPPING"),
        "mixes": [value(n, "Factor") for n in rough if n.type == "MIX"],
        "grooves": [[n.invert, value(n, "Strength")] for n in upstream(bsdf.inputs["Normal"]) if n.type == "BUMP"],
        "edge_ao": sorted({value(n, "Distance") for n in rough if n.type == "AMBIENT_OCCLUSION"}),
        "glow": [[n.type for n in upstream(bsdf.inputs["Emission Color"])],
                 [[value(n, "To Min"), value(n, "To Max")] for n in upstream(bsdf.inputs["Emission Color"]) if n.type == "MAP_RANGE"]],
    }
b.optics(profile["studio"]["render"]["glare"])
lens = next(n for n in bpy.context.scene.compositing_node_group.nodes if n.type == "GLARE")
facts["glare"] = [lens.inputs["Type"].default_value] + [value(lens, k) for k in ("Threshold", "Strength", "Size", "Saturation")]
print("LOOK " + json.dumps(facts))
"""


def _probe(script, prefix):
    result = subprocess.run([str(_blender_or_skip()), "--background", "--factory-startup", "--python-exit-code", "1",
                             "--python-expr", script], capture_output=True, text=True)
    line = next((l for l in result.stdout.splitlines() if l.startswith(prefix + " ")), None)
    assert line is not None, result.stderr.split("Error: script failed")[0][-3000:]
    return json.loads(line[len(prefix) + 1:])


def test_the_profiles_look_values_reach_the_material_graphs_and_the_lens():
    """Roughness breaks up between roughness_range over breakup_band from two noises (broad and fine, mixed at
    breakup_fine_share); scratches cut grooves of scratch_bump; a decal's ink wears on its own narrow edge_m; an
    emitter falls from its core to edge_share at grazing angles; renders bloom through a fog glow."""
    profile = load_visual_profile()
    assets = Path(runner.__file__).resolve().parent.parent / "assets" / "exosuit"
    facts = _probe(f"ASSETS = {str(assets)!r}\nPROFILE = {json.dumps(profile)!r}\n" + LOOK_PROBE, "LOOK")
    surface, mats = profile["surface"], profile["materials"]
    for name in ("armor", "paint_amber"):
        spec, got = mats[name], facts[name]
        assert got["anisotropic"] == pytest.approx(spec["anisotropic"])
        assert [*surface["breakup_band"], *spec["roughness_range"]] in [pytest.approx(r) for r in got["ranges"]], got
        assert pytest.approx(surface["breakup_fine_share"]) in got["mixes"]
        scales = [round(1 / surface["breakup_broad_m"], 4), round(1 / surface["breakup_fine_m"], 4)]
        assert all(any(s == pytest.approx(x) for x in got["noise_scales"]) for s in scales), got["noise_scales"]
        assert [True, pytest.approx(spec["wear"]["scratch_bump"])] in got["grooves"], got["grooves"]
    assert facts["paint_amber"]["edge_ao"] == [pytest.approx(mats["paint_amber"]["wear"]["edge_m"])]
    assert facts["armor"]["edge_ao"] == [pytest.approx(surface["edge_wear_width_m"])]
    kinds, ranges = facts["glow_cyan"]["glow"]
    assert {"LAYER_WEIGHT", "MAP_RANGE", "VECT_MATH"} <= set(kinds)
    assert ranges == [[1.0, pytest.approx(mats["glow_cyan"]["emission"]["edge_share"])]]
    glare = profile["studio"]["render"]["glare"]
    assert facts["glare"] == ["Fog Glow", *(pytest.approx(glare[k]) for k in ("threshold", "strength", "size", "saturation"))]


GEOMETRY_PROBE = """
import bmesh, json, sys
import numpy as np
sys.path.insert(0, ASSETS)
import blender_mend, blender_projection as bp
def tris(faces):
    return np.array(faces, float)
# a plate 0.2 m square at z 0 (two triangles, corners far from the rod) and a rod 1 m long through its middle,
# its four long faces' corners 0.5 m above and below: no vertex of either within 1 mm of the other
plate = tris([[(-0.1, -0.1, 0), (0.1, -0.1, 0), (0.1, 0.1, 0)], [(-0.1, -0.1, 0), (0.1, 0.1, 0), (-0.1, 0.1, 0)]])
r = 0.005
ring = [(r, 0), (0, r), (-r, 0), (0, -r)]
rod = tris([t for k in range(4) for t in (
    [(*ring[k], -0.5), (*ring[(k + 1) % 4], -0.5), (*ring[(k + 1) % 4], 0.5)],
    [(*ring[k], -0.5), (*ring[(k + 1) % 4], 0.5), (*ring[k], 0.5)])])
beside = rod + np.array([0.5, 0, 0])
crossing = bp.proximity({0: plate, 1: rod}, ["suit", "suit"], 0.001)
apart = bp.proximity({0: plate, 1: beside}, ["suit", "suit"], 0.001)
# a needle: a quad whose far corner stands 0.02 mm over the base's line, 50 mm long, beside a fat triangle
def needle():
    made = bmesh.new()
    v = [made.verts.new(c) for c in ((0, 0, 0), (0.05, 0, 0), (0.025, 0.00002, 0), (0.025, -0.02, 0))]
    made.faces.new([v[0], v[2], v[1]]); made.faces.new([v[0], v[1], v[3]])
    return made
def slivered():   # the needle, and a triangle with a 0.1 micron edge the mend dissolves
    made = needle()
    made.faces.new([made.verts.new(c) for c in ((0.1, 0, 0), (0.1000001, 0, 0), (0.1, 0.01, 0))])
    return made
# three lone texels of part 1 on the map, each 1 mm from its landed texel on the body: the fallback, held to its ceiling
import texture_ops as ops
own = np.zeros((40, 40), int); own[::10, ::10] = 1; own[0, 1] = 1
landed = np.zeros((40, 40)); landed[0, 1] = 1.0
left = np.zeros((40, 40), bool); left[10, 10] = left[20, 20] = left[30, 30] = True
spots = [(0, 1, 0.0), (10, 10, 0.001), (20, 20, -0.001), (30, 30, 0.001)]   # row, column, metres from the landed one
corner = np.array([[0.4, 0.4], [0.6, 0.4], [0.5, 0.6]])
surface = ops.Surface(np.array([corner + [c, r] for r, c, _ in spots]),
                      np.array([[(x, 0, 0), (x, 0, 0), (x, 0, 0)] for *_, x in spots], float), np.ones(4, int))
from types import SimpleNamespace
def donors(most):
    try:
        return len(bp.surface_donors(left, own, landed, surface, 0.002, most, SimpleNamespace(names=["trim"])))
    except ValueError as error:
        return str(error)
bm = needle()
before = len(bm.faces)
# joined and mended as the export does: each part's LOD0 triangles counted on the joined mesh
import bpy, blender_unity as u
bpy.ops.wm.read_factory_settings(use_empty=True)
into = bpy.data.collections.new("u"); bpy.context.scene.collection.children.link(into)
parts = []
for k in range(2):
    mesh = bpy.data.meshes.new(f"n{k}"); slivered().to_mesh(mesh)
    obj = bpy.data.objects.new(f"n{k}", mesh); bpy.context.scene.collection.objects.link(obj)
    obj["origin"], obj["material"], obj["segment"] = f"o{k}", "armor", "a"
    parts.append(obj)
unmended = sum(u.triangle_count(o) for o in parts)
weights = {"materials": {}, "segments": {}, "inward": 0.4,
           "floor": {"materials": [], "max_mm_per_texel": 1000.0, "min_island_width_px": 1.5, "aim": 0.97, "passes": 3}}
joined = u.joined_mesh(parts, "joined", into, 0.00005, weights)
rows = u.triangle_rows(parts, joined)
blender_mend.tidy(bm, 0.00005, every=False)
thin = sum(1 for f in bm.faces if 2 * f.calc_area() < 0.00005 * max(e.calc_length() for e in f.edges))
area = sum(f.calc_area() for f in bm.faces)
print("GEOM " + json.dumps({"crossing": sorted(crossing[0]), "apart": sorted(apart[0]), "before": before,
                            "after": len(bm.faces), "thin": thin, "area": area, "unmended": unmended,
                            "rows": [r[2] for r in rows], "donors": [donors(3), donors(2)], "lod0": u.triangle_count(joined)}))
"""


@pytest.fixture(scope="module")
def geometry_probe():
    assets = Path(runner.__file__).resolve().parent.parent / "assets" / "exosuit"
    result = subprocess.run([str(_blender_or_skip()), "--background", "--factory-startup", "--python-exit-code", "1",
                             "--python-expr", f"ASSETS = {str(assets)!r}\n" + GEOMETRY_PROBE], capture_output=True, text=True)
    line = next((l for l in result.stdout.splitlines() if l.startswith("GEOM ")), None)
    assert line is not None, result.stderr[-3000:]
    return json.loads(line[5:])


def test_parts_whose_surfaces_cross_bake_apart_though_no_vertex_is_near(geometry_probe):
    """A rod through a plate, every vertex of each far from the other's surface: still neighbours (the elbow
    piston's rod through its body's end cap baked into the body's texels); the same rod beside it is not."""
    assert geometry_probe["crossing"] == [1] and geometry_probe["apart"] == [], geometry_probe


def test_the_body_surface_fallback_is_for_strays_only(geometry_probe):
    """Three texels with a donor near on the body: filled under a ceiling of 3, refused by name under 2."""
    filled, refused = geometry_probe["donors"]
    assert filled == 3 and "max_surface_fallback_texels 2" in refused and "trim" in refused, geometry_probe["donors"]


def test_a_needle_face_is_mended_and_the_surface_keeps_its_area(geometry_probe):
    """A face standing 0.02 mm over a 50 mm edge (under weld_m 0.05 mm) is closed into its neighbour: no thin
    face is left, and the fat triangle's area is unchanged (0.05 x 0.02 / 2)."""
    assert geometry_probe["thin"] == 0 and geometry_probe["after"] < geometry_probe["before"] + 2, geometry_probe
    assert geometry_probe["area"] == pytest.approx(0.0005, rel=1e-3), geometry_probe


def test_each_part_s_triangles_are_counted_after_the_mend_and_add_up_to_lod0(geometry_probe):
    """The mend changes how many triangles a part has, so the report counts them on the joined mesh: counted
    on the parts the sum missed LOD0 by 60,124 triangles and the build refused its own report."""
    assert geometry_probe["unmended"] != geometry_probe["lod0"], geometry_probe   # the mend did change the count
    assert sum(geometry_probe["rows"]) == geometry_probe["lod0"] and geometry_probe["rows"][0] == geometry_probe["rows"][1]


INK_PROBE = """
import bpy, bmesh, json, sys
import numpy as np
from mathutils.bvhtree import BVHTree
sys.path.insert(0, ASSETS)
import blender_unity as u, blender_uv, blender_decals
from design import Bone
bpy.ops.wm.read_factory_settings(use_empty=True)
def slab(name, material, size, z0, depth):
    mesh = bpy.data.meshes.new(name); obj = bpy.data.objects.new(name, mesh)
    bpy.context.scene.collection.objects.link(obj)
    made = bmesh.new(); bmesh.ops.create_cube(made, size=1.0)
    bmesh.ops.scale(made, vec=(size, size, depth), verts=made.verts)
    bmesh.ops.translate(made, vec=(0, 0, z0 + depth / 2), verts=made.verts)
    made.to_mesh(mesh)
    obj["segment"], obj["material"] = "a", material
    return obj
plate = slab("plate", "armor", 0.2, -0.01, 0.01)
ink = slab("ink", "paint_white", 0.03, 0.0002, 0.0003)   # ink_m tall walls
tiny = slab("tiny", "paint_white", 0.0005, 0.0002, 0.0003)   # a cap about a texel wide at 512 px
tiny.location.x = 0.06
split = bmesh.new(); split.from_mesh(tiny.data)
bmesh.ops.split_edges(split, edges=split.edges[:])   # as in the joined suit: caps share no vertex with walls
split.to_mesh(tiny.data); split.free()
under = BVHTree.FromPolygons([(-1, -1, 0), (1, -1, 0), (1, 1, 0), (-1, 1, 0)], [(0, 1, 2, 3)])
blender_decals.mark_roles(ink, under, 0.5)
blender_decals.mark_roles(tiny, under, 0.5)
roles = [a.value for a in ink.data.attributes["ink_role"].data]
weights = {"materials": {}, "segments": {}, "inward": 0.4,
           "floor": {"materials": ["paint_white"], "max_mm_per_texel": 1000.0, "min_island_width_px": 1.5, "aim": 0.97, "passes": 3}}
into = bpy.data.collections.new("u"); bpy.context.scene.collection.children.link(into)
joined = u.joined_mesh([plate, ink, tiny], "joined", into, 0.0, weights)
part = np.array([a.value for a in joined.data.attributes["texel_part"].data])
blender_uv.unwrap_weighted(joined, {"uv_island_gap_px": 4, "texture_px": 512, "uv_min_fill": 0.05, "uv_texel_weights": weights},
                           {"a": Bone("a", (0, 0, -0.05), (0, 0, 0.05), None)})
uv = np.array([l.uv[:] for l in joined.data.uv_layers.active.data])
def area(poly):
    c = uv[list(poly.loop_indices)]
    return 0.5 * abs(sum(c[k][0] * c[(k + 1) % len(c)][1] - c[(k + 1) % len(c)][0] * c[k][1] for k in range(len(c))))
ink_faces = [p for p in joined.data.polygons if part[p.index] == 1]
normals = [round(p.normal.z) for p in ink_faces]
tiny_cap = next(p for p in joined.data.polygons if part[p.index] == 2 and round(p.normal.z) == 1)
corners = uv[list(tiny_cap.loop_indices)] * 512
rim = sum(np.hypot(*(corners[(k + 1) % len(corners)] - corners[k])) for k in range(len(corners)))
print("INK " + json.dumps({"roles": sorted(set(roles)), "counts": [roles.count(k) for k in (1, 2, 3)],
                           "wall_area": max(area(p) for p, n in zip(ink_faces, normals) if n == 0),
                           "cap_area": sum(area(p) for p, n in zip(ink_faces, normals) if n == 1),
                           "tiny_cap_width_px": 4 * area(tiny_cap) * 512 ** 2 / rim,
                           "split_wall_area": max(area(p) for p in joined.data.polygons if part[p.index] == 2 and round(p.normal.z) == 0),
                           "left": "ink_role" in joined.data.attributes}))
"""


def test_decal_walls_are_laid_onto_their_caps_and_own_no_texels():
    """An ink slab ink_m tall: its cap faces its part's surface, its underside away, four walls between; after
    the unwrap every wall has no UV area (it would be a strip under a texel, a bake hole), the cap keeps its own,
    and the role attribute is gone. A cap about a texel wide is held to floor.min_island_width_px though its
    island's first face is a wall; and a slab split along its edges (caps sharing no vertex with walls, as in
    the joined suit, where 14,312 of 20,315 walls did) still has walls of no UV area (they were 22 bake holes)."""
    assets = Path(runner.__file__).resolve().parent.parent / "assets" / "exosuit"
    result = subprocess.run([str(_blender_or_skip()), "--background", "--factory-startup", "--python-exit-code", "1",
                             "--python-expr", f"ASSETS = {str(assets)!r}\n" + INK_PROBE], capture_output=True, text=True)
    line = next((l for l in result.stdout.splitlines() if l.startswith("INK ")), None)
    assert line is not None, result.stderr[-3000:]
    found = json.loads(line[4:])
    assert found["roles"] == [1, 2, 3] and found["counts"] == [1, 4, 1], found
    assert found["wall_area"] < 1e-12 and found["cap_area"] > 1e-5 and not found["left"], found
    assert found["split_wall_area"] < 1e-12 and found["tiny_cap_width_px"] >= 1.5 * 0.97 - 1e-6, found
