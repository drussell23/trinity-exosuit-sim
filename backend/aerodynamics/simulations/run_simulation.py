#!/usr/bin/env python3
"""
Main simulation runner for exosuit flight dynamics: the one flight loop.
Integrates the flight model, the ground and altitude hold, and plots the result.

Run from the repo root:  python -m backend.aerodynamics.simulations.run_simulation [--config FILE] [--plot]
"""

import argparse
import copy
import logging
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
import yaml

from ...suit_spec import load_suit_spec, point_mass_sections
from ..control.altitude_hold import AltitudeHold
from ..environmental_effects.ground import Ground
from ..flight_models.flight_dynamics import FlightDynamics

logger = logging.getLogger(__name__)

# Used when no config file is given. Every value can be overridden by a YAML file
# with the same sections; a section left out of the file keeps these values.
# The suit and ground come from config/suit_spec.yaml, the one physical
# description every model of the suit reads.
DEFAULT_CONFIG: Dict[str, Any] = {
    **point_mass_sections(load_suit_spec()),
    "simulation": {"dt": 0.01, "duration": 10.0, "initial_state": [0.0, 100.0, 0.0, 0.0, 0.0, 0.0]},
    # Altitude response: settle without overshoot (damping 1) in about 4/w seconds.
    "control": {"target_altitude": 150.0, "max_thrust": 2000.0, "natural_frequency": 1.0,
                "damping_ratio": 1.0, "integral_ratio": 0.1},
}


def load_config(config_path: Optional[str] = None) -> Dict[str, Any]:
    """DEFAULT_CONFIG, with each section from the YAML file (if given) laid over it."""
    config = copy.deepcopy(DEFAULT_CONFIG)
    if config_path is None:
        return config
    path = Path(config_path)
    if not path.is_file():
        raise FileNotFoundError(f"config file not found: {path}")
    loaded = yaml.safe_load(path.read_text()) or {}
    if not isinstance(loaded, dict):
        raise ValueError(f"config file {path} must hold a mapping of sections")
    for section, values in loaded.items():
        config.setdefault(section, {}).update(copy.deepcopy(values) or {})
    return config


class SuitSimulation:
    def __init__(self, config_path: Optional[str] = None, config: Optional[Dict[str, Any]] = None):
        """Initialize from a config dict, else a YAML file, else DEFAULT_CONFIG."""
        self.config = config if config is not None else load_config(config_path)
        suit = self.config["suit"]
        self.flight_dynamics = FlightDynamics(**suit, ground=Ground(**self.config.get("ground", {})))
        self.altitude_hold = AltitudeHold.from_config(self.config["control"])
        self.dt = float(self.config["simulation"]["dt"])
        self.time = 0.0

    def run_simulation(self) -> Dict[str, np.ndarray]:
        """Fly for the configured duration; returns times, states and thrusts."""
        sim = self.config["simulation"]
        steps = int(round(float(sim["duration"]) / self.dt))
        state = np.asarray(sim["initial_state"], dtype=float)
        times, states, thrusts = [0.0], [state], []
        logger.info("Starting exosuit simulation: %d steps of %.4f s", steps, self.dt)
        for i in range(1, steps + 1):
            thrust = self.altitude_hold.thrust(state, self.flight_dynamics.mass, self.flight_dynamics.g, self.dt)
            state = self.flight_dynamics.step(state, {"thrust": thrust, "alpha": 0.0}, self.dt)
            self.time = i * self.dt
            times.append(self.time)
            states.append(state)
            thrusts.append(thrust)
            if i % max(1, int(round(1.0 / self.dt))) == 0:
                logger.info("Time: %.1fs, Altitude: %.1fm, Velocity: %.1f m/s",
                            self.time, state[1], np.linalg.norm(state[3:6]))
        thrusts.append(thrusts[-1] if thrusts else 0.0)
        return {"times": np.array(times), "states": np.array(states), "thrusts": np.array(thrusts)}

    def plot_results(self, results: Dict[str, np.ndarray], output_path: str = "simulation_results.png",
                     show: bool = True) -> Optional[Path]:
        """Plot altitude, speed, thrust and the 3D path; returns the saved image path."""
        try:
            import matplotlib.pyplot as plt
        except ImportError:
            logger.warning("matplotlib not available. Skipping plotting.")
            return None
        times, states = results["times"], results["states"]
        fig = plt.figure(figsize=(12, 8))
        panels = [("Altitude (m)", states[:, 1]), ("Speed (m/s)", np.linalg.norm(states[:, 3:6], axis=1)),
                  ("Thrust (N)", results["thrusts"])]
        for index, (label, values) in enumerate(panels, start=1):
            axis = fig.add_subplot(2, 2, index)
            axis.plot(times, values)
            axis.set(xlabel="Time (s)", ylabel=label)
            axis.grid(True)
        fig.axes[0].axhline(self.altitude_hold.target_altitude, color="r", linestyle="--", label="Target")
        fig.axes[0].legend()
        path3d = fig.add_subplot(2, 2, 4, projection="3d")
        path3d.plot(states[:, 0], states[:, 2], states[:, 1])
        path3d.set(xlabel="X (m)", ylabel="Z (m)", zlabel="Altitude (m)")
        fig.tight_layout()
        fig.savefig(output_path, dpi=150, bbox_inches="tight")
        if show:
            plt.show()
        return Path(output_path)


def main():
    logging.basicConfig(level=logging.INFO)
    parser = argparse.ArgumentParser(description="Trinity Exosuit simulation")
    parser.add_argument("--config", type=str, help="Configuration file path")
    parser.add_argument("--plot", action="store_true", help="Plot results")
    args = parser.parse_args()
    sim = SuitSimulation(args.config)
    results = sim.run_simulation()
    if args.plot:
        sim.plot_results(results)
    logger.info("Simulation completed!")


if __name__ == "__main__":
    main()
