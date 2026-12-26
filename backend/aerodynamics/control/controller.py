import numpy as np
import logging
from typing import Any, Dict, Optional

from .errors import ControllerError

logger = logging.getLogger(__name__)

class Controller:
    """
    PD controller for 6-DOF vehicle:
      - translation: force = m*(Kp*vel_error + Kd*acc_error)
      - rotation:  moment = I*(Kp*omega_error + Kd*alpha_error)

    Args:
        mass: vehicle mass
        inertia: 3×3 inertia matrix
        kp_trans: proportional gain for translation
        kd_trans: derivative gain for translation
        kp_rot: proportional gain for rotation
        kd_rot: derivative gain for rotation
        gravity: gravitational acceleration vector to compensate (None: no compensation)
    """
    def __init__(
        self,
        mass: float = 1.0,
        inertia: Optional[np.ndarray] = None,
        kp_trans: float = 1.0,
        kd_trans: float = 0.0,
        kp_rot: float = 1.0,
        kd_rot: float = 0.0,
        gravity: Optional[np.ndarray] = None,
    ):
        self.mass = mass
        # Gravitational acceleration vector (m/s^2); when given, force_cmd also carries
        # its weight compensation -m*g, so zero velocity error commands a hover.
        self.gravity = None if gravity is None else np.asarray(gravity, float)
        if self.gravity is not None and (self.gravity.shape != (3,) or not np.all(np.isfinite(self.gravity))):
            raise ValueError("gravity must be a finite 3-vector (m/s^2)")
        self.inertia = inertia if inertia is not None else np.eye(3)
        self.kp_trans = kp_trans
        self.kd_trans = kd_trans
        self.kp_rot = kp_rot
        self.kd_rot = kd_rot
        self.reset()

    def reset(self) -> None:
        """Forget the previous errors: the next call starts a fresh derivative."""
        self._prev_vel_error: Optional[np.ndarray] = None
        self._prev_omega_error: Optional[np.ndarray] = None

    @staticmethod
    def _pd(error: np.ndarray, previous: Optional[np.ndarray], kp: float, kd: float, dt: float) -> np.ndarray:
        """
        Proportional-derivative term. With no previous error (first call, or after
        reset) or no elapsed time the derivative is zero, so the output never spikes.
        """
        if previous is None or dt <= 0:
            return kp * error
        return kp * error + kd * (error - previous) / dt

    def compute_control(
        self,
        state: Dict[str, Any],
        reference: Dict[str, Any],
        dt: float
    ) -> Dict[str, np.ndarray]:
        """
        Compute force and moment commands.

        state expects keys 'velocity' and 'angular_velocity', each (3,).
        reference expects keys 'velocity_cmd' and 'angular_velocity_cmd', each (3,).
        Returns {'force_cmd': (3,), 'moment_cmd': (3,)}.

        Raises:
            ControllerError on missing keys or malformed data.
        """
        try:
            vel_error = np.array(reference['velocity_cmd'], float) - np.array(state['velocity'], float)
            omega_error = (np.array(reference['angular_velocity_cmd'], float)
                           - np.array(state['angular_velocity'], float))
        except Exception as e:
            raise ControllerError(
                message=f"Controller missing state/reference data: {e}",
                state=state,
                reference=reference,
                dt=dt
            )

        force_cmd = self.mass * self._pd(vel_error, self._prev_vel_error, self.kp_trans, self.kd_trans, dt)
        if self.gravity is not None:
            force_cmd = force_cmd - self.mass * self.gravity
        moment_cmd = self.inertia.dot(self._pd(omega_error, self._prev_omega_error, self.kp_rot, self.kd_rot, dt))
        self._prev_vel_error, self._prev_omega_error = vel_error, omega_error

        logger.debug(f"compute_control dt={dt:.6f}, force_cmd={force_cmd}, moment_cmd={moment_cmd}")
        return {'force_cmd': force_cmd, 'moment_cmd': moment_cmd}
