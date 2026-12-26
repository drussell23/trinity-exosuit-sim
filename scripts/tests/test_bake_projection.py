"""The projected bake (assets/exosuit/blender_projection.py) on a few small parts, run in Blender by bake_probe.py.

Each case's facts come back as one "CASE <name> <json>" line."""
import copy
import json
import struct
import subprocess
from pathlib import Path

import pytest

import build_suit_model as runner
from backend.visual_profile import load_visual_profile

PROBE = Path(__file__).resolve().parent / "bake_probe.py"
ASSETS = Path(runner.__file__).resolve().parent.parent / "assets" / "exosuit"


@pytest.fixture(scope="module")
def cases(tmp_path_factory):
    try:
        blender = runner.find_blender()
    except runner.BuildError:
        pytest.skip("Blender is not installed here")
    folder = tmp_path_factory.mktemp("bake")
    (folder / "profile.json").write_text(json.dumps(copy.deepcopy(load_visual_profile())))
    result = subprocess.run([str(blender), "--background", "--factory-startup", "--python-exit-code", "1",
                             "--python", str(PROBE), "--", str(ASSETS), str(folder / "profile.json"), str(folder / "out")],
                            capture_output=True, text=True)
    found = {line.split(" ", 2)[1]: json.loads(line.split(" ", 2)[2])
             for line in result.stdout.splitlines() if line.startswith("CASE ")}
    assert result.returncode == 0 and len(found) == 7, (result.returncode, sorted(found), result.stderr[-3000:])
    return found, folder / "out"


def test_with_no_floaters_the_projected_bake_matches_baking_lod0_on_itself(cases):
    """The zero-floater parity gate: over interior texels, surface maps by their 99th percentile, AO (noisy)
    by each part's mean, within floaters.parity_tolerance; the shingle over the floor and the rivet sunk in it
    needed their own buckets. The rivet's under-head crevice fails AO parity under a floater-tall cage."""
    found, tolerance = cases[0]["parity"], load_visual_profile()["floaters"]["parity_tolerance"]
    assert found["buckets"] == 3 and found["interior"] > 0
    assert found["off_integer"] < 1e-4, "an identity baked under a coat came out dimmed, not exact"
    for name in ("albedo", "roughness", "metallic", "emissive", "normal"):
        assert found["maps"][name]["p99"] <= tolerance["surface_p99"], (name, found["maps"][name])
    assert found["maps"]["ao"][1] <= tolerance["ao_part_mean"], found["maps"]["ao"]


def test_a_floater_lands_on_its_host_and_leaves_nothing_behind(cases):
    found = cases[0]["floater"]
    assert found["parts_per_bucket"] == [2, 1, 1], "the bolt's host bakes alone, with the floater cage"
    assert found["cages_m"][2] > found["cages_m"][0] and found["identity"]["crossed"] == found["identity"]["missed"] == 0
    assert found["coverage"]["texels"]["bolt"] >= load_visual_profile()["floaters"]["min_texels"]
    assert all(fact["over"] == 0 for fact in found["bleed"].values()), found["bleed"]
    assert found["left"] == [] and found["lod0_unchanged"] and found["tags_left"] == [], found
    assert found["timed"] == sorted(["identity", "albedo", "roughness", "metallic", "emissive", "normal", "ao"])


def test_identity_refuses_a_ray_that_lands_on_another_part_and_names_both(cases):
    """The neighbour graph forced to miss the shingle: the floor's texels under it bake the shingle."""
    refused = cases[0]["overlap"]["refused"]
    assert refused.startswith("identity:") and "floor -> shingle" in refused, refused


@pytest.mark.parametrize("case", ["tiny", "sunk"])
def test_coverage_refuses_a_floater_too_small_or_sunk_under_its_host(cases, case):
    refused = cases[0][case]["refused"]
    assert refused.startswith("coverage:") and "bolt (0 texels)" in refused, refused


def test_ao_is_shaded_by_its_own_bone_within_reach_and_every_vertex_comes_back(cases):
    """A lid 2 cm over the floor darkens it on the floor's bone; on another bone (an arm hanging over the chest)
    or beyond export.ao_distance_m it must not."""
    found = cases[0]["ao"]
    assert found["same_bone"] < 0.5 < min(found["other_bone"], found["out_of_reach"]), found
    assert all(found[k] for k in found if k.endswith("_restored")), found


def _shipped_triangles(path: Path) -> dict[str, int]:
    data = path.read_bytes()
    gltf = json.loads(data[20:20 + struct.unpack("<I", data[12:16])[0]])
    return {m["name"]: gltf["accessors"][m["primitives"][0]["indices"]]["count"] // 3 for m in gltf["meshes"]}


def test_floaters_are_baked_and_never_shipped(cases):
    """Through the whole export: the report has the bake's facts; the glb's LOD0 is the parts alone."""
    found, out = cases
    export = found["export"]
    assert export["bake"]["floaters"] == 1 and export["bake"]["coverage"]["texels"]["bolt"] > 0
    assert set(export["bake"]["pass_seconds"]) >= {"identity", "albedo", "normal", "ao"}
    assert export["meshes"] == ["trinity_exosuit_LOD0", "trinity_exosuit_LOD1", "trinity_exosuit_LOD2"]
    assert export["attributes"] == []
    shipped = _shipped_triangles(out / "unity" / "trinity_exosuit.glb")
    assert shipped["trinity_exosuit_LOD0"] == export["parts"] == export["lod0"]["trinity_exosuit_LOD0"], shipped
