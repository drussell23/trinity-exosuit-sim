# File: backend/aerodynamics/environmental_effects/ground.py

"""
Rigid ground plane: the lower boundary of the flight simulation.

The plane is normal to the world up axis. It does four things:
- reports clearance (how far above the plane a position is),
- supports a body resting on it with exactly the force that would push it in,
- applies Coulomb friction along the plane: mu * N against a sliding body, and
  up to mu * N holding a stopped one (it never pushes a body along),
- resolves a touchdown: places the body on the plane and applies the impact
  to the velocity component into the plane (restitution 0 stops it, 1 bounces).
"""
import math
from dataclasses import dataclass

import numpy as np

from ..utils.constants import UP_AXIS


def along_plane(vector: np.ndarray) -> np.ndarray:
    """Component of a vector parallel to the ground plane (perpendicular to the up axis)."""
    return vector - float(np.dot(vector, UP_AXIS)) * UP_AXIS


@dataclass(frozen=True)
class Ground:
    """
    :param altitude: height of the plane along the up axis (m)
    :param restitution: fraction of the impact speed returned, 0 (inelastic) to 1 (elastic)
    :param friction: Coulomb coefficient mu (>= 0); the default is a dry, hard contact
        (dry rubber or metal on concrete falls roughly in 0.4-0.8); 0 is frictionless
    """

    altitude: float = 0.0
    restitution: float = 0.0
    friction: float = 0.6

    def __post_init__(self):
        if not math.isfinite(self.altitude):
            raise ValueError(f"ground altitude must be finite, got {self.altitude!r}")
        if not 0.0 <= self.restitution <= 1.0:
            raise ValueError(f"restitution must be within [0, 1], got {self.restitution!r}")
        if not (math.isfinite(self.friction) and self.friction >= 0.0):
            raise ValueError(f"friction must be non-negative and finite, got {self.friction!r}")

    def clearance(self, position: np.ndarray) -> float:
        """Height of a position above the plane (m); negative means below it."""
        return float(np.dot(position, UP_AXIS)) - self.altitude

    def supports(self, position: np.ndarray, velocity: np.ndarray) -> bool:
        """True when a body is on the plane and not moving away from it."""
        return self.clearance(position) <= 0.0 and float(np.dot(velocity, UP_AXIS)) <= 0.0

    def reaction(self, position: np.ndarray, velocity: np.ndarray, applied_force: np.ndarray) -> np.ndarray:
        """
        Force from the plane on a supported body: the normal force cancels any applied
        force pushing it into the plane and never pulls; friction is added on top.
        """
        if not self.supports(position, velocity):
            return np.zeros(3)
        normal = max(-float(np.dot(applied_force, UP_AXIS)), 0.0)
        return normal * UP_AXIS + self.friction_force(velocity, applied_force, normal)

    def friction_force(self, velocity: np.ndarray, applied_force: np.ndarray, normal: float) -> np.ndarray:
        """
        Coulomb friction for normal force `normal`: kinetic (mu N, against the sliding
        direction) while sliding; static (cancels the in-plane push, up to mu N) at rest.
        """
        limit = self.friction * normal
        slide = along_plane(velocity)
        speed = float(np.linalg.norm(slide))
        if speed > 0.0:
            return -limit * slide / speed
        push = along_plane(applied_force)
        push_size = float(np.linalg.norm(push))
        return -push * min(1.0, limit / push_size) if push_size > 0.0 else np.zeros(3)

    def touchdown(self, position: np.ndarray, velocity: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Place a body on the plane and apply the impact to its velocity into the plane."""
        landed = position - self.clearance(position) * UP_AXIS
        normal_speed = float(np.dot(velocity, UP_AXIS))
        if normal_speed < 0.0:
            velocity = velocity - (1.0 + self.restitution) * normal_speed * UP_AXIS
        return landed, velocity
