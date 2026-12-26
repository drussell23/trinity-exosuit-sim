"""
actuator.py

Provides Thruster and Actuator allocation models for drone/suit control.
"""
import math
import logging

import numpy as np
from scipy.optimize import lsq_linear

logger = logging.getLogger(__name__)


def _finite_3vector(vector: np.ndarray) -> bool:
    return vector.shape == (3,) and bool(np.all(np.isfinite(vector)))


class Thruster:
    def __init__(self, position, direction, max_thrust, time_constant=0.1):
        """
        :param position: 3D vector of thruster location relative to CG
        :param direction: 3D vector of thrust direction (normalized here)
        :param max_thrust: maximum thrust (N), positive
        :param time_constant: first-order lag time constant (s); 0 means instant response
        """
        self.position = np.array(position, float)
        direction = np.array(direction, float)
        norm = np.linalg.norm(direction)
        if not (_finite_3vector(self.position) and _finite_3vector(direction)) or norm == 0.0:
            raise ValueError("position and direction must be finite 3-vectors, direction non-zero")
        if not (math.isfinite(max_thrust) and max_thrust > 0.0):
            raise ValueError(f"max_thrust must be positive and finite, got {max_thrust!r}")
        if not (math.isfinite(time_constant) and time_constant >= 0.0):
            raise ValueError(f"time_constant must be non-negative and finite, got {time_constant!r}")
        self.direction = direction / norm
        self.max_thrust = max_thrust
        self.time_constant = time_constant
        self.command = 0.0
        self.current_thrust = 0.0

    def set_command(self, cmd):
        """Set throttle command, clipped to [0,1]; a non-finite command is rejected."""
        cmd = float(cmd)
        if not math.isfinite(cmd):
            raise ValueError(f"thruster command must be finite, got {cmd!r}")
        self.command = min(max(cmd, 0.0), 1.0)
        logger.debug("Thruster cmd set to %.3f", self.command)

    def update(self, dt):
        """
        Advance the first-order lag dT/dt = (target - T)/tau by its exact solution,
        T(t+dt) = target + (T - target) e^(-dt/tau): stable and overshoot-free for any dt.
        """
        if not (math.isfinite(dt) and dt >= 0.0):
            raise ValueError(f"dt must be non-negative and finite, got {dt!r}")
        target = self.command * self.max_thrust
        decay = 0.0 if self.time_constant == 0.0 else math.exp(-dt / self.time_constant)
        self.current_thrust = target + (self.current_thrust - target) * decay
        logger.debug("Thruster thrust: %.2f N at pos %s", self.current_thrust, self.position)

    def force(self):
        """Return force vector (3,)"""
        return self.current_thrust * self.direction

    def moment(self):
        """Return moment vector r × F"""
        return np.cross(self.position, self.force())


class Actuator:
    def __init__(self, thrusters: list[Thruster]):
        """:param thrusters: list of Thruster objects (at least one)"""
        if not thrusters:
            raise ValueError("an Actuator needs at least one thruster")
        self.thrusters = thrusters
        # Allocation matrix A (6xN): column i is thruster i's [force; moment] per newton
        self.allocation = np.array([np.concatenate([t.direction, np.cross(t.position, t.direction)])
                                    for t in thrusters]).T
        self._max_thrusts = np.array([t.max_thrust for t in thrusters])

    def allocate(self, force_cmd, moment_cmd):
        """
        Choose thrusts that best produce the commanded force and moment. Thrusters
        can only push, up to their maximum, so this is the bounded least-squares
        problem  min |A T - [F; M]|  with 0 <= T_i <= max_i; when the command is out
        of reach it returns the closest achievable wrench rather than an infeasible one.
        :param force_cmd: (3,) array
        :param moment_cmd: (3,) array
        :returns: the allocated thrusts (N)
        """
        force_cmd, moment_cmd = np.asarray(force_cmd, float), np.asarray(moment_cmd, float)
        if not (_finite_3vector(force_cmd) and _finite_3vector(moment_cmd)):
            raise ValueError("force_cmd and moment_cmd must be finite 3-vectors (each of length 3)")
        wrench = np.concatenate([force_cmd, moment_cmd])
        thrusts = lsq_linear(self.allocation, wrench, bounds=(0.0, self._max_thrusts)).x
        for thr, T in zip(self.thrusters, thrusts):
            thr.set_command(T / thr.max_thrust)
        return thrusts

    def apply(self, commands: dict):
        """Autopilot contract: allocate the controller's {'force_cmd', 'moment_cmd'}."""
        return self.allocate(commands["force_cmd"], commands["moment_cmd"])

    def update(self, dt):
        """Update all thrusters dynamics."""
        for t in self.thrusters:
            t.update(dt)

    def get_total_force_and_moment(self):
        """Sum forces and moments from all thrusters."""
        F = np.zeros(3)
        M = np.zeros(3)
        for t in self.thrusters:
            F += t.force()
            M += t.moment()
        return F, M
