"""config/protected_zones.yaml: well formed, and every entry still names something in the repo."""
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[2]
ZONES = REPO / "config" / "protected_zones.yaml"


def _entries() -> list[dict]:
    return yaml.safe_load(ZONES.read_text())["protected"]


def test_every_entry_has_a_path_and_a_reason():
    for entry in _entries():
        assert set(entry) == {"path", "why"} and entry["path"] and entry["why"], entry


def test_every_entry_names_something_that_exists():
    for entry in _entries():
        path = entry["path"]
        if path.endswith("/**"):
            folder = REPO / path[:-3]
            assert folder.is_dir() and any(p.is_file() for p in folder.rglob("*")), f"{path}: no files under it"
        else:
            assert "*" not in path, f"{path}: only whole files or folder/** are allowed"
            assert (REPO / path).is_file(), f"{path}: no such file"


def test_the_list_protects_itself():
    assert "config/protected_zones.yaml" in {entry["path"] for entry in _entries()}
