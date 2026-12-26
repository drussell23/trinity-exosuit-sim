"""
asset_manifest.py -- what the suit model build produced, as facts measured from the files themselves.

scripts/build_suit_model.py writes build/exosuit_model/asset_manifest.json; the
MuJoCo loader (backend/sim3d/visuals.py) reads it back and re-measures every file
it draws with the same functions, so a stale, edited or truncated file is refused
rather than drawn. The manifest records
- format: this module's FORMAT; any other value is refused;
- suit_spec_sha256 (provenance) and body_sha256 (enforced: the meshes are shaped by the body),
  visual_profile_sha256 and height_m;
- per MuJoCo part: sha256, triangle_count, metric aabb, single_object, and how to draw it;
- every other output (Unity .glb and maps, .blend, previews) with its sha256.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Iterable, Mapping

from .atomic_file import write_text_atomically
from .config_schema import values_sha256

FORMAT = 1
MANIFEST_NAME = "asset_manifest.json"
PARTS_DRAFT = "parts.json"  # Blender's list of MuJoCo parts and looks; folded into the manifest, then removed
OBJ_DECIMALS = 6            # coordinates are written to this many decimals (micrometres)
REBUILD_HINT = "run: .venv/bin/python scripts/build_suit_model.py"
_CHUNK = 1 << 20
_FACTS = ("sha256", "triangle_count", "aabb", "single_object")


class ManifestError(ValueError):
    """The built model is missing, malformed, changed since its build, or built for a different suit."""


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(_CHUNK), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _obj_lines(text: str) -> tuple[int, int, list[tuple[float, ...]]]:
    """(objects, triangles, vertices) of OBJ text; a face of n corners is n - 2 triangles."""
    objects = triangles = 0
    vertices: list[tuple[float, ...]] = []
    for line in text.splitlines():
        kind, _, rest = line.partition(" ")
        if kind == "o":
            objects += 1
        elif kind == "v":
            vertices.append(tuple(float(value) for value in rest.split()[:3]))
        elif kind == "f":
            triangles += max(0, len(rest.split()) - 2)
    return objects, triangles, vertices


def obj_facts(path: Path) -> dict[str, Any]:
    """sha256, triangle count, axis-aligned bounds (metres) and whether it holds one object."""
    data = Path(path).read_bytes()
    objects, triangles, vertices = _obj_lines(data.decode())
    if not vertices:
        raise ValueError(f"{path} has no vertices")
    return {"sha256": hashlib.sha256(data).hexdigest(), "triangle_count": triangles,
            "aabb": {"min": [min(v[i] for v in vertices) for i in range(3)],
                     "max": [max(v[i] for v in vertices) for i in range(3)]},
            "single_object": objects <= 1}


def union_aabb(boxes: Iterable[Mapping[str, list[float]]]) -> dict[str, list[float]]:
    boxes = list(boxes)
    return {"min": [min(box["min"][i] for box in boxes) for i in range(3)],
            "max": [max(box["max"][i] for box in boxes) for i in range(3)]}


def provenance(spec: Mapping[str, Any], profile: Mapping[str, Any]) -> dict[str, Any]:
    return {"format": FORMAT, "suit_spec_sha256": values_sha256(spec), "body_sha256": values_sha256(spec["body"]),
            "visual_profile_sha256": values_sha256(profile), "height_m": spec["body"]["height_m"]}


def write_manifest(path: Path, values: Mapping[str, Any]) -> None:
    write_text_atomically(path, json.dumps(values, indent=2, allow_nan=False) + "\n")


def read_manifest(root: Path) -> dict[str, Any]:
    path = Path(root) / MANIFEST_NAME
    try:
        manifest = json.loads(path.read_text())
    except FileNotFoundError as error:
        raise ManifestError(f"no suit model at {root}; {REBUILD_HINT}") from error
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ManifestError(f"cannot read {path}: {error}") from error
    if not isinstance(manifest, dict) or manifest.get("format") != FORMAT:
        raise ManifestError(f"{path} is not a format {FORMAT} manifest; {REBUILD_HINT}")
    if not isinstance(manifest.get("parts"), list) or not manifest["parts"]:
        raise ManifestError(f"{path} lists no parts; {REBUILD_HINT}")
    return manifest


def part_file(root: Path, entry: Any) -> Path:
    """The part's mesh, which must lie inside `root`."""
    if not isinstance(entry, Mapping) or not isinstance(entry.get("file"), str):
        raise ManifestError(f"manifest part {entry!r} is incomplete: no file")
    path = (Path(root) / entry["file"]).resolve()
    if not path.is_relative_to(Path(root).resolve()) or not path.is_file():
        raise ManifestError(f"manifest part {entry['file']}: missing mesh {path}; {REBUILD_HINT}")
    return path


def check_part(root: Path, entry: Any) -> Path:
    """Re-measure the part's file: it must be what the build recorded, and drawable whole by MuJoCo."""
    path = part_file(root, entry)
    try:
        facts = obj_facts(path)
    except (OSError, UnicodeDecodeError, ValueError) as error:
        raise ManifestError(f"cannot read mesh {path}: {error}") from error
    if not facts["single_object"]:
        raise ManifestError(f"{path} holds several objects; MuJoCo would draw only the first; {REBUILD_HINT}")
    if facts["sha256"] != entry.get("sha256"):
        raise ManifestError(f"{path} changed since it was built (sha256 differs); {REBUILD_HINT}")
    recorded = {key: entry.get(key) for key in _FACTS}
    if recorded != facts:
        raise ManifestError(f"manifest facts for {entry['file']} disagree with the file: {recorded} != {facts}")
    return path


def check_fit(manifest: Mapping[str, Any], height_m: float) -> None:
    """The drawn suit stands on the ground and is no taller than the spec's body."""
    box, resolution = union_aabb(part["aabb"] for part in manifest["parts"]), 10.0 ** -OBJ_DECIMALS
    if box["min"][2] < -resolution or box["max"][2] > height_m + resolution:
        raise ManifestError(f"the meshes span z {box['min'][2]}..{box['max'][2]} m, outside the "
                            f"{height_m} m body; {REBUILD_HINT}")


def verify(root: Path, spec: Mapping[str, Any]) -> dict[str, Any]:
    """The manifest, once it and every part file it lists are proven to match `spec`."""
    manifest = read_manifest(root)
    if manifest.get("body_sha256") != values_sha256(spec["body"]):
        raise ManifestError(f"the meshes were built for a {manifest.get('height_m')!r} m suit body that differs from "
                            f"the spec's ({spec['body']['height_m']} m); {REBUILD_HINT}")
    for entry in manifest["parts"]:
        check_part(root, entry)
    keys = [(entry.get("segment"), entry.get("material")) for entry in manifest["parts"]]
    if len(set(keys)) != len(keys):
        raise ManifestError(f"{Path(root) / MANIFEST_NAME} lists a part twice")
    check_fit(manifest, spec["body"]["height_m"])
    return manifest
