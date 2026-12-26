#!/usr/bin/env python3
"""
Build the Trinity Exosuit's 3D model in Blender, sized from config/suit_spec.yaml.

  .venv/bin/python scripts/build_suit_model.py                  # model + exports into build/exosuit_model/
  .venv/bin/python scripts/build_suit_model.py --preview-px 900 # also render preview images
  BLENDER=/path/to/blender .venv/bin/python scripts/build_suit_model.py

The look comes from config/suit_visual_profile.yaml (checked here, handed to Blender
as JSON). Blender runs headless (assets/exosuit/build_exosuit.py inside it) and writes:
the .blend to open and refine by hand; unity/ (a rigged LOD0/LOD1 .glb with baked
albedo, normal, ORM and emissive maps, also as PNGs); mujoco/ (one single-object OBJ
per body segment and material); and previews. This script then measures every file
into asset_manifest.json and runs the MuJoCo loader's own check on it. The build goes
to a scratch folder and replaces the output folder only once that check passes, so a
failed or unverifiable build never replaces a good one.
"""
from __future__ import annotations

import argparse
import json
import glob
import os
import shutil
import subprocess
import tempfile
import sys
from pathlib import Path
from typing import Optional, Sequence

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "assets" / "exosuit"))

from backend.asset_manifest import (MANIFEST_NAME, PARTS_DRAFT, ManifestError, file_sha256, obj_facts,  # noqa: E402
                                    provenance, union_aabb, verify, write_manifest)
from backend.sim3d.visuals import MODEL_BUILD_DIR  # noqa: E402
from backend import skeleton  # noqa: E402
from backend.suit_spec import load_suit_spec  # noqa: E402
from backend.visual_profile import VisualProfileError, load_visual_profile, validate_visual_profile  # noqa: E402
import design  # noqa: E402  (assets/exosuit: the generator, run here, where scipy is)

BUILDER = REPO_ROOT / "assets" / "exosuit" / "build_exosuit.py"
DEFAULT_OUT = MODEL_BUILD_DIR  # build/ is git-ignored; MuJoCo reads its mujoco/ folder
BLENDER_ENV = "BLENDER"
OUTPUT_MARK = "EXOSUIT_OUTPUT "
PROFILE_JSON, RIG_JSON, SUIT_JSON = "visual_profile.json", "rig.json", "suit.json"   # Blender's inputs
STAGE_MARK = "EXOSUIT_STAGE "    # blender_unity.stage_done: "<mark><stage name> <seconds>"
# Where Blender installs by default, per OS; PATH is searched too.
INSTALL_GLOBS = {
    "darwin": ["/Applications/Blender.app/Contents/MacOS/Blender", "~/Applications/Blender.app/Contents/MacOS/Blender"],
    "win32": [r"C:\Program Files\Blender Foundation\Blender*\blender.exe"],
    "linux": ["/snap/bin/blender", "/usr/bin/blender", "/usr/local/bin/blender"],
}


class BuildError(RuntimeError):
    """Blender is missing, or the build did not produce every expected file."""


def find_blender() -> Path:
    """$BLENDER, else Blender on PATH, else the newest default install for this OS."""
    if os.environ.get(BLENDER_ENV):
        chosen = Path(os.environ[BLENDER_ENV]).expanduser()
        if not chosen.is_file():
            raise BuildError(f"${BLENDER_ENV} is {chosen}, which is not a file")
        return chosen
    on_path = shutil.which("blender")
    if on_path:
        return Path(on_path)
    patterns = INSTALL_GLOBS.get("linux" if sys.platform.startswith("linux") else sys.platform, [])
    found = sorted(match for pattern in patterns for match in glob.glob(os.path.expanduser(pattern)))
    if not found:
        raise BuildError(f"Blender not found: install it (blender.org) or set ${BLENDER_ENV} to its executable")
    return Path(found[-1])


def blender_command(blender: Path, inputs: Path, out_dir: Path, preview_px: int) -> list[str]:
    """Blender's build of the inputs written by write_inputs. --python-exit-code: without it Blender exits 0
    even when the script raised."""
    return [str(blender), "--background", "--factory-startup", "--python-exit-code", "1", "--python", str(BUILDER),
            "--", "--profile-json", str(inputs / PROFILE_JSON), "--rig-json", str(inputs / RIG_JSON),
            "--suit-json", str(inputs / SUIT_JSON), "--out-dir", str(out_dir), "--preview-px", str(preview_px)]


def write_inputs(inputs: Path, look: dict, spec: dict) -> None:
    """The checked profile, the spec's rig, and the suit generated from them (here: Blender's Python has
    no scipy, which polygon plates mesh with), as JSON for Blender."""
    rig = skeleton.rig(spec)
    (inputs / PROFILE_JSON).write_text(json.dumps(look))
    (inputs / RIG_JSON).write_text(json.dumps(rig))
    (inputs / SUIT_JSON).write_text(json.dumps(design.suit_to_json(design.generate(look, rig))))


def run_blender(command: list[str]) -> list[Path]:
    """Run the build; the files it reports writing, or BuildError with Blender's last words."""
    result = subprocess.run(command, capture_output=True, text=True)
    if result.returncode != 0:
        tail = "\n".join((result.stdout + result.stderr).strip().splitlines()[-15:])
        raise BuildError(f"Blender failed (exit {result.returncode}):\n{tail}")
    for line in result.stdout.splitlines():
        if line.startswith(STAGE_MARK):
            name, seconds = line[len(STAGE_MARK):].rsplit(" ", 1)
            print(f"stage {name}: {seconds} s", file=sys.stderr)
    written = [Path(line[len(OUTPUT_MARK):]) for line in result.stdout.splitlines() if line.startswith(OUTPUT_MARK)]
    missing = [path for path in written if not path.is_file()]
    if not written or missing:
        raise BuildError(f"Blender reported no outputs or missing files: {missing or 'none reported'}")
    return written


def write_asset_manifest(root: Path, spec: dict, profile: dict, written: list[Path]) -> list[Path]:
    """Fold Blender's parts list into asset_manifest.json with every file's measured facts, then prove it."""
    draft = next((path for path in written if path.name == PARTS_DRAFT), None)
    if draft is None:
        raise BuildError(f"Blender wrote no {PARTS_DRAFT}")
    parts = []
    for part in json.loads(draft.read_text())["parts"]:
        relative = (draft.parent / part["file"]).relative_to(root).as_posix()
        parts.append({**part, "file": relative, **obj_facts(root / relative)})
    draft.unlink()
    files = [path for path in written if path != draft]
    others = [{"file": path.relative_to(root).as_posix(), "sha256": file_sha256(path)}
              for path in files if path.suffix != ".obj"]
    manifest = {**provenance(spec, profile), "suit_aabb": union_aabb(part["aabb"] for part in parts),
                "parts": parts, "files": others}
    write_manifest(root / MANIFEST_NAME, manifest)
    try:
        verify(root, spec)  # the same check the MuJoCo loader runs: a build it would refuse fails here
    except ManifestError as error:
        raise BuildError(f"the build does not verify: {error}") from error
    return [*files, root / MANIFEST_NAME]


def replace_folder(scratch: Path, target: Path) -> None:
    """Swap the finished build in: the old output stays until the new one is complete."""
    retired = target.with_name(target.name + ".old")
    shutil.rmtree(retired, ignore_errors=True)
    if target.exists():
        target.rename(retired)
    scratch.rename(target)
    shutil.rmtree(retired, ignore_errors=True)


def build(out_dir: Path, preview_px: int, blender: Optional[Path] = None, profile: Optional[dict] = None) -> list[Path]:
    """Build into a scratch folder and swap it in only when complete. `profile` overrides the checked file."""
    spec = load_suit_spec()
    look = validate_visual_profile(profile) if profile is not None else load_visual_profile()
    scratch = out_dir.with_name(out_dir.name + ".partial")
    shutil.rmtree(scratch, ignore_errors=True)
    scratch.parent.mkdir(parents=True, exist_ok=True)
    try:
        with tempfile.TemporaryDirectory() as inputs:
            write_inputs(Path(inputs), look, spec)
            command = blender_command(blender or find_blender(), Path(inputs), scratch, preview_px)
            written = run_blender(command)
        written = write_asset_manifest(scratch, spec, look, written)
    except BaseException:
        shutil.rmtree(scratch, ignore_errors=True)
        raise
    replace_folder(scratch, out_dir)
    return [out_dir / path.relative_to(scratch) for path in written]


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Build the Trinity Exosuit model in Blender.")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--preview-px", type=int, default=0, help="preview width in pixels; 0 skips renders")
    args = parser.parse_args(argv)
    try:
        written = build(args.out_dir.expanduser().resolve(), args.preview_px)
    except (BuildError, VisualProfileError) as error:
        print(f"not built: {error}", file=sys.stderr)
        return 1
    for path in written:
        print(path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
