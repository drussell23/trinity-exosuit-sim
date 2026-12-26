#!/usr/bin/env python3
"""
Bare minimum startup script for exosuit simulation.
This gets the essential components running for basic flight simulation.
"""

import sys
import os
import time
import logging
from pathlib import Path

# Setup logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# Put the repo root on the path: every module imports as backend.*
REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

def check_requirements():
    """Check if essential Python packages are installed."""
    required_packages = ["numpy", "scipy", "yaml", "matplotlib"]
    missing = []
    
    for package in required_packages:
        try:
            __import__(package)
        except ImportError:
            missing.append(package)
    
    if missing:
        logger.error(f"Missing required packages: {', '.join(missing)}")
        logger.info("Install with: pip install numpy scipy pyyaml matplotlib")
        return False
    
    return True

def create_default_config():
    """Create a default configuration file for the simulation."""
    config_path = REPO_ROOT / "simulation_config.yaml"
    
    if config_path.exists():
        logger.info(f"Using existing config: {config_path}")
        return str(config_path)
    
    config_content = """# Trinity Exosuit simulation Configuration
suit:
  mass: 100.0          # kg - Total suit + pilot mass
  wing_area: 2.0       # m^2 - Effective aerodynamic area
  Cl0: 0.1             # Base lift coefficient
  Cld_alpha: 5.0       # Lift curve slope
  Cd0: 0.02            # Base drag coefficient
  k: 0.1               # Induced drag factor

simulation:
  dt: 0.01             # seconds - Time step
  duration: 30.0       # seconds - Total simulation time
  initial_state:       # [x, y, z, vx, vy, vz]
    - 0.0              # x position (m)
    - 100.0            # y position/altitude (m)
    - 0.0              # z position (m)
    - 0.0              # x velocity (m/s)
    - 0.0              # y velocity (m/s)
    - 0.0              # z velocity (m/s)

ground:
  altitude: 0.0        # m - height of the ground plane
  restitution: 0.0     # 0 = landing stops the suit, 1 = perfectly elastic bounce
  friction: 0.6        # Coulomb coefficient for sliding on the ground

control:
  target_altitude: 150.0  # meters
  max_thrust: 2000.0      # Newtons - all thrusters together
  # Altitude response (or give kp/ki/kd directly, in m/s^2 per m, per m*s, per m/s)
  natural_frequency: 1.0  # rad/s - higher responds faster
  damping_ratio: 1.0      # 1 = fastest response without overshoot
  integral_ratio: 0.1     # slow trim against steady disturbances

thrusters:
  main:
    location: [0, 0, 0]
    max_force: 1000.0
  left_hand:
    location: [-0.5, 0, 0]
    max_force: 500.0
  right_hand:
    location: [0.5, 0, 0]
    max_force: 500.0
  left_foot:
    location: [-0.3, -1, 0]
    max_force: 500.0
  right_foot:
    location: [0.3, -1, 0]
    max_force: 500.0
"""
    
    logger.info("Creating default configuration file...")
    config_path.write_text(config_content)
    logger.info(f"Configuration saved to: {config_path}")
    
    return str(config_path)

def run_basic_simulation():
    """Run the shared flight simulation from the config file, then plot it."""
    logger.info("\n=== Starting Trinity Exosuit simulation ===\n")
    try:
        from backend.aerodynamics.simulations.run_simulation import SuitSimulation
    except ImportError as e:
        logger.error(f"Failed to import core modules: {e}")
        return False
    sim = SuitSimulation(create_default_config())
    results = sim.run_simulation()
    final = results["states"][-1]
    logger.info(f"\n✓ Simulation completed: altitude {final[1]:.2f} m "
                f"(target {sim.altitude_hold.target_altitude:.2f} m) after {results['times'][-1]:.1f} s")
    saved = sim.plot_results(results, output_path=str(REPO_ROOT / "simulation_results.png"))
    if saved:
        logger.info(f"\n✓ Results saved to: {saved}")
    return True


def main():
    """Main entry point."""
    logger.info("Trinity Exosuit simulation - Minimal Startup")
    logger.info("=" * 50)
    
    # Check requirements
    if not check_requirements():
        logger.error("Please install missing requirements and try again")
        return 1
    
    # Run simulation
    if run_basic_simulation():
        logger.info("\n✓ All systems operational!")
        return 0
    else:
        logger.error("\n✗ Simulation failed")
        return 1

if __name__ == "__main__":
    sys.exit(main())