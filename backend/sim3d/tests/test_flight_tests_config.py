"""config/flight_tests.yaml loads, and refuses a missing, unknown or out-of-range value."""
from pathlib import Path

import pytest
import yaml

from backend.flight_tests import CONFIG_PATH, FlightTestsError, load_flight_tests


def _written(tmp_path: Path, raw: dict) -> Path:
    path = tmp_path / "flight_tests.yaml"
    path.write_text(yaml.safe_dump(raw))
    return path


def test_the_committed_gates_load():
    assert load_flight_tests()["boot_box"]["tolerance_m"] > 0.0


@pytest.mark.parametrize("key", ["floor_band_m", "tolerance_m"])
def test_a_non_positive_bound_is_refused(tmp_path: Path, key: str):
    raw = yaml.safe_load(CONFIG_PATH.read_text())
    raw["boot_box"][key] = 0.0
    with pytest.raises(FlightTestsError, match=f"boot_box.{key}"):
        load_flight_tests(_written(tmp_path, raw))


def test_missing_and_unknown_keys_are_refused(tmp_path: Path):
    raw = yaml.safe_load(CONFIG_PATH.read_text())
    del raw["boot_box"]["floor_band_m"]
    with pytest.raises(FlightTestsError, match="floor_band_m"):
        load_flight_tests(_written(tmp_path, raw))
    raw = yaml.safe_load(CONFIG_PATH.read_text())
    raw["boot_box"]["slack_m"] = 1.0
    with pytest.raises(FlightTestsError, match="unknown"):
        load_flight_tests(_written(tmp_path, raw))
