"""
Lift and drag for the exosuit: the one aerodynamic model every flight path uses.

Lift is perpendicular to the airflow, in the plane of the airflow and the lift axis
(the direction the wing's lift points: world up for a level suit, the body's up axis
once attitude is simulated). It scales with the airflow's cross-component to that
axis, so it is full in level flight, zero for flow straight along the axis (a flat
plate there gives pure drag), and continuous in between.
"""
import math
import logging

import numpy as np

from ..environmental_effects.atmospheric_density import density_at_altitude
from ..environmental_effects.thermal_effects import temperature_at_altitude
from ..utils.constants import R as GAS_CONSTANT, UP_AXIS, gamma as GAMMA

logger = logging.getLogger(__name__)

# Angle of attack beyond which lift stops growing (rad).
DEFAULT_STALL_ANGLE = np.deg2rad(15)


def compute_lift_coefficient(Cl0: float, Cld_alpha: float, alpha: float, stall_angle: float = DEFAULT_STALL_ANGLE) -> float:
    """
    Compute lift coefficient for a given angle of attack with stall saturation.

    :param Cl0: lift coefficient at zero AoA
    :param Cld_alpha: lift slope per rad
    :param alpha: angle of attack (rad)
    :param stall_angle: stall angle (rad) beyond which lift saturates
    :return: lift coefficient Cl
    """
    eff_alpha = float(np.clip(alpha, -stall_angle, stall_angle))
    Cl_linear = Cl0 + Cld_alpha * eff_alpha
    logger.debug("Cl (alpha=%.3f rad) -> %.3f", alpha, Cl_linear)
    return Cl_linear


def compute_drag_coefficient(Cd0: float, k: float, Cl: float) -> float:
    """
    Compute drag coefficient given lift coefficient.

    :param Cd0: zero-lift drag coefficient
    :param k: induced drag factor
    :param Cl: lift coefficient
    :return: drag coefficient Cd
    """
    Cd_val = Cd0 + k * Cl ** 2
    logger.debug("Cd (Cl=%.3f) -> %.3f", Cl, Cd_val)
    return Cd_val


def lift_direction(flow_direction: np.ndarray, lift_axis: np.ndarray = UP_AXIS) -> np.ndarray:
    """
    Part of the lift axis perpendicular to the airflow: the direction lift acts in,
    with length sin(angle between flow and axis), so lift fades smoothly to zero
    as the flow turns onto the axis instead of jumping.

    :param flow_direction: unit vector of the airflow (direction of travel through the air)
    :param lift_axis: unit vector the wing's lift points along
    """
    return lift_axis - float(np.dot(lift_axis, flow_direction)) * flow_direction


def _compressibility_factor(speed: float, altitude: float) -> float:
    """Prandtl-Glauert factor 1/sqrt(1 - M^2) for subsonic flow; 1 at or above Mach 1."""
    mach = speed / math.sqrt(GAMMA * GAS_CONSTANT * temperature_at_altitude(altitude))
    if mach >= 1.0:
        logger.warning("Mach %.3f >= 1.0, skipping compressibility correction", mach)
        return 1.0
    return 1.0 / math.sqrt(1.0 - mach ** 2)


def _checked_inputs(velocity, lift_axis, **scalars) -> tuple[np.ndarray, np.ndarray]:
    """Validate the inputs; return velocity and the lift axis as unit-length float vectors."""
    velocity = np.asarray(velocity, dtype=float)
    axis = np.asarray(lift_axis, dtype=float)
    for name, vector in (("velocity", velocity), ("lift_axis", axis)):
        if vector.shape != (3,) or not np.all(np.isfinite(vector)):
            raise ValueError(f"{name} must be a finite 3-element vector")
    for name, value in scalars.items():
        if isinstance(value, bool) or not isinstance(value, (int, float, np.number)):
            raise TypeError(f"{name} must be a numeric type")
        if not math.isfinite(value):
            raise ValueError(f"{name} must be finite")
    if scalars["wing_area"] <= 0:
        raise ValueError("wing_area must be positive")
    axis_length = np.linalg.norm(axis)
    if axis_length == 0.0:
        raise ValueError("lift_axis must be non-zero")
    return velocity, axis / axis_length


def aerodynamic_forces(
    velocity: np.ndarray,
    alpha: float,
    altitude: float,
    wing_area: float,
    Cl0: float,
    Cld_alpha: float,
    Cd0: float,
    k: float,
    stall_angle: float = DEFAULT_STALL_ANGLE,
    compressibility: bool = False,
    lift_axis: np.ndarray = UP_AXIS,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Compute lift and drag forces in world frame.

    :param velocity: velocity through the air [vx, vy, vz] in m/s
    :param alpha: angle of attack in radians
    :param altitude: height above sea level in meters (density uses max(0, altitude))
    :param wing_area: reference area for lift/drag in m^2
    :param Cl0, Cld_alpha, Cd0, k: lift and drag polar coefficients
    :param stall_angle: stall angle (rad)
    :param compressibility: apply Prandtl-Glauert correction if True
    :param lift_axis: direction the wing's lift points (world up for a level suit)
    :return: (lift_vector, drag_vector) as numpy arrays
    """
    velocity, axis = _checked_inputs(velocity, lift_axis, alpha=alpha, altitude=altitude,
                                     wing_area=wing_area, Cl0=Cl0, Cld_alpha=Cld_alpha, Cd0=Cd0, k=k)
    altitude = max(0.0, float(altitude))
    V = float(np.linalg.norm(velocity))
    if V == 0.0:
        return np.zeros(3), np.zeros(3)
    Cl = compute_lift_coefficient(Cl0, Cld_alpha, alpha, stall_angle)
    if compressibility:
        Cl *= _compressibility_factor(V, altitude)
    Cd = compute_drag_coefficient(Cd0, k, Cl)
    flow = velocity / V
    q = 0.5 * density_at_altitude(altitude) * V ** 2
    lift = q * wing_area * Cl * lift_direction(flow, axis)
    drag = -q * wing_area * Cd * flow
    logger.debug("aerodynamic_forces: V=%.2f alt=%.1f Cl=%.3f Cd=%.3f lift=%s drag=%s", V, altitude, Cl, Cd, lift, drag)
    return lift, drag
