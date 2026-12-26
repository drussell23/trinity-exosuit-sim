"""The one flight runner: config loading and layering, a full default flight, plotting."""
import copy

import numpy as np
import pytest
import yaml

from backend.aerodynamics.simulations.run_simulation import DEFAULT_CONFIG, SuitSimulation, load_config


def test_default_config_without_a_file():
    assert load_config() == DEFAULT_CONFIG
    assert load_config() is not DEFAULT_CONFIG  # a copy: callers cannot change the defaults


def test_file_sections_override_only_what_they_name(tmp_path):
    path = tmp_path / "flight.yaml"
    path.write_text(yaml.safe_dump({"control": {"target_altitude": 42.0}, "ground": {"friction": 0.2}}))
    config = load_config(str(path))
    assert config["control"]["target_altitude"] == 42.0
    assert config["control"]["max_thrust"] == DEFAULT_CONFIG["control"]["max_thrust"]
    assert config["ground"] == {**DEFAULT_CONFIG["ground"], "friction": 0.2}
    assert config["suit"] == DEFAULT_CONFIG["suit"]


def test_missing_config_file_is_an_error(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_config(str(tmp_path / "absent.yaml"))


def test_config_that_is_not_a_mapping_is_an_error(tmp_path):
    path = tmp_path / "list.yaml"
    path.write_text("- 1\n- 2\n")
    with pytest.raises(ValueError, match="mapping"):
        load_config(str(path))


def test_default_flight_climbs_to_target_and_never_touches_ground():
    config = copy.deepcopy(DEFAULT_CONFIG)
    config["simulation"]["duration"] = 20.0
    results = SuitSimulation(config=config).run_simulation()
    altitudes = results["states"][:, 1]
    assert altitudes.min() >= 99.0  # starts at 100 m and only climbs from there
    assert altitudes[-1] == pytest.approx(config["control"]["target_altitude"], abs=0.1)
    assert len(results["times"]) == len(results["states"]) == len(results["thrusts"]) == 2001


def test_suit_that_cannot_hover_lands_and_stays_on_the_ground():
    config = copy.deepcopy(DEFAULT_CONFIG)
    config["control"]["max_thrust"] = 0.5 * config["suit"]["mass"] * 9.80665
    results = SuitSimulation(config=config).run_simulation()
    assert results["states"][:, 1].min() >= 0.0
    assert results["states"][-1, 1] == 0.0 and np.allclose(results["states"][-1, 3:], 0.0)


def test_plot_is_written(tmp_path):
    pytest.importorskip("matplotlib")
    import matplotlib
    matplotlib.use("Agg")
    sim = SuitSimulation()
    out = sim.plot_results(sim.run_simulation(), output_path=str(tmp_path / "flight.png"), show=False)
    assert out is not None and out.stat().st_size > 0
