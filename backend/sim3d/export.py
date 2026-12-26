"""
export.py -- the suit model as an MJCF file, for tools that load files (viewers, editors).

The file is generated, never a source: config/suit_spec.yaml stays the one truth.
So the export
- names the spec it came from, with the hash of its validated values, so a stale
  copy is recognisable (the same digest identifies the model in telemetry later);
- compiles its own text back and runs the parity check on the result before
  writing, because MJCF omits defaults and a lossy export must never reach disk.
  MuJoCo's writer keeps 6 significant digits, so the file is checked to that
  precision (XML_PRECISION); the model that flies is built from the spec in code
  and checked exactly;
- replaces the file atomically, so a viewer watching it never reads half a file,
  and leaves an unchanged file alone, so watchers do not reload for nothing.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping, Optional

import mujoco

from ..atomic_file import write_text_atomically
from ..config_schema import values_sha256
from ..safety.abi import REPO_ROOT
from ..suit_spec import SPEC_PATH
from .model import to_xml
from .parity import check_parity

DEFAULT_EXPORT_PATH = REPO_ROOT / "build" / "exosuit.xml"  # build/ is git-ignored
# (relative, absolute): MuJoCo writes 6 significant digits (half a unit in the 6th: 5e-7 relative); inertias
# derived from rounded shape ends carry a few times that.
XML_PRECISION = (1e-5, 1e-6)


def spec_digest(spec: Mapping[str, Any]) -> str:
    """SHA-256 of the validated spec values: independent of comments and layout in the file."""
    return values_sha256(spec)


def render(spec: Mapping[str, Any], envelope: Mapping[str, float]) -> str:
    """The MJCF text, proven to compile back to a model that passes parity."""
    body = to_xml(spec)
    check_parity(mujoco.MjModel.from_xml_string(body), spec, envelope, tolerance=XML_PRECISION)
    source = SPEC_PATH.relative_to(REPO_ROOT).as_posix()
    header = (f"<!-- Generated from {source} (values sha256 {spec_digest(spec)}).\n"
              f"     Do not edit: change the spec and export again. -->\n")
    return header + body


def export_xml(spec: Mapping[str, Any], envelope: Mapping[str, float], path: Optional[Path] = None) -> bool:
    """Write the model to `path` (default build/exosuit.xml). True if the file changed."""
    target = Path(path).expanduser() if path is not None else DEFAULT_EXPORT_PATH
    if target.is_dir():
        raise IsADirectoryError(f"{target} is a directory; give a file path such as {target / 'exosuit.xml'}")
    text = render(spec, envelope)
    if _holds(target, text):
        return False
    write_text_atomically(target, text)
    return True


def _holds(path: Path, text: str) -> bool:
    """True if the file already holds exactly this text; anything unreadable is replaced."""
    try:
        return path.is_file() and path.read_text(encoding="utf-8") == text
    except (OSError, UnicodeDecodeError):
        return False
