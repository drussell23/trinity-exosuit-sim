"""
visuals.py -- the suit's Blender model as MuJoCo visual meshes: drawn, never felt.

scripts/build_suit_model.py writes build/exosuit_model/: asset_manifest.json and,
under mujoco/, one single-object OBJ per (body segment, material). This loader
draws them only once backend/asset_manifest.verify has re-measured every file and
matched it to the manifest, and the manifest to the spec's body; anything stale,
edited, truncated or built for another suit raises VisualsError naming the reason,
and the caller draws the physics shapes instead. Visual parts are decoration: model.py
gives them no collisions and no mass, and the parity check proves the body's mass,
inertia and centre of mass did not change.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

from ..asset_manifest import ManifestError, part_file, verify
from ..safety.abi import REPO_ROOT

MODEL_BUILD_DIR = REPO_ROOT / "build" / "exosuit_model"  # where scripts/build_suit_model.py writes
VisualsError = ManifestError  # the one error for a model that cannot be drawn


@dataclass(frozen=True)
class VisualPart:
    segment: str
    material: str
    mesh_file: Path
    rgba: tuple[float, float, float, float]
    emission: float
    specular: float
    shininess: float

    @property
    def name(self) -> str:
        return f"{self.segment}__{self.material}"


def _unit_interval(name: str, value: Any) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not 0.0 <= value <= 1.0:
        raise VisualsError(f"{name} must be a number in [0, 1], got {value!r}")
    return float(value)


def _part(entry: Mapping[str, Any], root: Path) -> VisualPart:
    mesh_file = part_file(root, entry)  # verify() has already re-measured it
    try:
        rgba = tuple(_unit_interval("rgba", c) for c in entry["rgba"])
        part = VisualPart(str(entry["segment"]), str(entry["material"]), mesh_file, rgba,  # type: ignore[arg-type]
                          _unit_interval("emission", entry["emission"]), _unit_interval("specular", entry["specular"]),
                          _unit_interval("shininess", entry["shininess"]))
    except (KeyError, TypeError) as error:
        raise VisualsError(f"manifest part {entry!r} is incomplete: {error}") from error
    if len(rgba) != 4:
        raise VisualsError(f"manifest part {part.name}: rgba needs 4 values, got {len(rgba)}")
    return part


def load_visuals(spec: Mapping[str, Any], root: Path = MODEL_BUILD_DIR) -> tuple[VisualPart, ...]:
    """The visual parts, proven to be the files the build measured, for this spec's body."""
    manifest = verify(root, spec)
    return tuple(_part(entry, root) for entry in manifest["parts"])
