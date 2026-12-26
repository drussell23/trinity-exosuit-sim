"""
Closed-loop integration: the real autopilot stack flies the real flight model.

Sensor (reads the flight state) -> Guidance (waypoints) -> Controller (velocity PD
with weight compensation) -> Actuator (bounded thrust allocation + thruster lag)
-> FlightDynamics (aerodynamics, gravity, ground). Nothing is mocked.
"""
import numpy as np
import pytest

from backend.aerodynamics.control.actuator import Actuator, Thruster
from backend.aerodynamics.control.autopilot import Autopilot
from backend.aerodynamics.control.controller import Controller
from backend.aerodynamics.control.guidance import Guidance
from backend.aerodynamics.control.sensor import Sensor
from backend.aerodynamics.flight_models.flight_dynamics import FlightDynamics
from backend.aerodynamics.utils.constants import UP_AXIS, g0

SUIT = dict(mass=100.0, wing_area=2.0, Cl0=0.1, Cld_alpha=5.0, Cd0=0.02, k=0.1)
DT = 0.01
KP = 2.0  # velocity loop: 1/s


class FlightLoop:
    """Wires the autopilot to the flight model and advances both on simulation time."""

    def __init__(self, waypoints, speed, start, max_thrust=2000.0, lag=0.05):
        self.model = FlightDynamics(**SUIT)
        self.state = np.asarray(start, float)
        axes = [UP_AXIS, -UP_AXIS, np.array([1.0, 0, 0]), np.array([-1.0, 0, 0]),
                np.array([0, 0, 1.0]), np.array([0, 0, -1.0])]
        self.actuator = Actuator([Thruster([0, 0, 0], a, max_thrust, lag) for a in axes])
        controller = Controller(mass=self.model.mass, kp_trans=KP, gravity=-self.model.g * UP_AXIS)
        sensor = Sensor("flight", state_provider=self._read)
        self.guidance = Guidance(waypoints, speed=speed, acceptance_radius=1.0)
        self.autopilot = Autopilot(sensor, self.guidance, controller, self.actuator, enable_logging=False)

    def _read(self):
        return {"position": self.state[:3], "velocity": self.state[3:], "angular_velocity": np.zeros(3)}

    def fly(self, seconds):
        trace = [self.state]
        for i in range(round(seconds / DT)):
            self.autopilot.step(current_time=i * DT)
            self.actuator.update(DT)
            force, _ = self.actuator.get_total_force_and_moment()
            self.state = self.model.step(self.state, {"thrust": force, "alpha": 0.0}, DT)
            trace.append(self.state)
        return np.array(trace)


def test_hovers_in_place_with_no_waypoints_left():
    """
    The thrusters start idle and spool up with lag tau, so the suit first sinks:
    it loses about g*tau of climb rate, which the velocity loop (gain kp) recovers,
    for a sag of about g*tau*(tau + 1/kp). With no position command it then holds there.
    """
    lag = 0.05
    loop = FlightLoop(waypoints=[], speed=5.0, start=[0, 50, 0, 0, 0, 0], lag=lag)
    trace = loop.fly(5.0)
    assert 50.0 - trace[:, 1].min() < g0 * lag * (lag + 1.0 / KP)
    assert np.allclose(trace[-1, 3:], 0.0, atol=1e-3)


def test_takes_off_flies_the_route_and_holds_at_the_end():
    route = [[0, 20, 0], [30, 20, 0], [30, 20, 30]]
    loop = FlightLoop(route, speed=5.0, start=[0, 0, 0, 0, 0, 0])
    trace = loop.fly(25.0)
    assert loop.guidance.planner.is_done()
    assert trace[:, 1].min() >= 0.0
    overshoot = 5.0 / KP + 1.0  # braking distance of the velocity loop + acceptance radius
    assert np.linalg.norm(trace[-1, :3] - route[-1]) < overshoot
    assert np.linalg.norm(trace[-1, 3:]) < 0.05


def test_cruise_speed_tracks_the_guidance_command():
    loop = FlightLoop([[200, 40, 0]], speed=8.0, start=[0, 40, 0, 0, 0, 0])
    trace = loop.fly(10.0)
    speeds = np.linalg.norm(trace[-200:, 3:], axis=1)  # last 2 s, well into the leg
    # The velocity PD has a steady lag against drag: F_drag / (m kp) of speed.
    assert speeds == pytest.approx(8.0, abs=0.1)


def test_thrust_ceiling_too_low_to_hover_lands_safely():
    loop = FlightLoop([[0, 50, 0]], speed=5.0, start=[0, 30, 0, 0, 0, 0], max_thrust=0.8 * 100.0 * g0)
    trace = loop.fly(8.0)
    assert trace[:, 1].min() >= 0.0
    assert trace[-1, 1] == 0.0
