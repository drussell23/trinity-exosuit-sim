"""
Unit tests for the Controller module (PD on velocity and angular velocity).

Contract shared with Guidance, Sensor and Autopilot:
  state:     {'velocity', 'angular_velocity'}
  reference: {'velocity_cmd', 'angular_velocity_cmd'}
  output:    {'force_cmd', 'moment_cmd'}
"""

import numpy as np
import pytest

from backend.aerodynamics.control.controller import Controller, ControllerError

DT = 0.01


def state(velocity=(0.0, 0.0, 0.0), angular_velocity=(0.0, 0.0, 0.0)):
    return {"velocity": np.array(velocity, float), "angular_velocity": np.array(angular_velocity, float)}


def reference(velocity_cmd=(0.0, 0.0, 0.0), angular_velocity_cmd=(0.0, 0.0, 0.0)):
    return {"velocity_cmd": np.array(velocity_cmd, float), "angular_velocity_cmd": np.array(angular_velocity_cmd, float)}


@pytest.fixture
def controller():
    return Controller(mass=100.0, inertia=np.diag([10.0, 10.0, 10.0]),
                      kp_trans=2.0, kd_trans=0.5, kp_rot=1.5, kd_rot=0.3)


def test_default_initialization():
    c = Controller()
    assert c.mass == 1.0
    assert np.array_equal(c.inertia, np.eye(3))
    assert (c.kp_trans, c.kd_trans, c.kp_rot, c.kd_rot) == (1.0, 0.0, 1.0, 0.0)


def test_custom_initialization():
    inertia = np.diag([20.0, 25.0, 30.0])
    c = Controller(mass=150.0, inertia=inertia, kp_trans=3.0, kd_trans=1.0, kp_rot=2.0, kd_rot=0.5)
    assert c.mass == 150.0 and np.array_equal(c.inertia, inertia)
    assert (c.kp_trans, c.kd_trans, c.kp_rot, c.kd_rot) == (3.0, 1.0, 2.0, 0.5)


def test_first_call_is_pure_proportional(controller):
    """No previous error yet, so no derivative spike on the first sample."""
    s, r = state(velocity=(10, 5, 0), angular_velocity=(0.1, -0.05, 0)), reference((15, 5, 2), (0, 0, 0.1))
    out = controller.compute_control(s, r, DT)
    vel_error = r["velocity_cmd"] - s["velocity"]
    omega_error = r["angular_velocity_cmd"] - s["angular_velocity"]
    np.testing.assert_allclose(out["force_cmd"], controller.mass * controller.kp_trans * vel_error)
    np.testing.assert_allclose(out["moment_cmd"], controller.inertia @ (controller.kp_rot * omega_error))


def test_second_call_adds_the_derivative_of_the_error(controller):
    r = reference((20, 0, 0), (0, 0, 0.1))
    controller.compute_control(state(velocity=(10, 0, 0)), r, DT)
    out = controller.compute_control(state(velocity=(12, 0, 0), angular_velocity=(0, 0, 0.02)), r, DT)
    vel_error, prev_vel_error = np.array([8.0, 0, 0]), np.array([10.0, 0, 0])
    expected = controller.mass * (controller.kp_trans * vel_error + controller.kd_trans * (vel_error - prev_vel_error) / DT)
    np.testing.assert_allclose(out["force_cmd"], expected)
    omega_error, prev_omega_error = np.array([0, 0, 0.08]), np.array([0, 0, 0.1])
    expected_m = controller.inertia @ (controller.kp_rot * omega_error + controller.kd_rot * (omega_error - prev_omega_error) / DT)
    np.testing.assert_allclose(out["moment_cmd"], expected_m)


@pytest.mark.parametrize("dt", [0.0, -0.01])
def test_non_positive_dt_has_no_derivative(controller, dt):
    controller.compute_control(state(velocity=(10, 0, 0)), reference((15, 0, 0)), DT)
    out = controller.compute_control(state(velocity=(11, 0, 0)), reference((15, 0, 0)), dt)
    assert np.all(np.isfinite(out["force_cmd"])) and np.all(np.isfinite(out["moment_cmd"]))
    np.testing.assert_allclose(out["force_cmd"], controller.mass * controller.kp_trans * np.array([4.0, 0, 0]))


def test_reset_forgets_the_previous_error(controller):
    r = reference((15, 5, 0))
    first = controller.compute_control(state(velocity=(10, 5, 0)), r, DT)
    controller.compute_control(state(velocity=(14, 5, 0)), r, DT)
    controller.reset()
    after_reset = controller.compute_control(state(velocity=(10, 5, 0)), r, DT)
    np.testing.assert_allclose(after_reset["force_cmd"], first["force_cmd"])


def test_gravity_compensation_commands_the_weight_at_zero_error():
    c = Controller(mass=80.0, kp_trans=2.0, gravity=np.array([0.0, -9.8, 0.0]))
    out = c.compute_control(state(velocity=(3, 0, 0)), reference((3, 0, 0)), DT)
    np.testing.assert_allclose(out["force_cmd"], [0.0, 80.0 * 9.8, 0.0])


def test_gravity_compensation_adds_to_the_pd_force():
    c = Controller(mass=80.0, kp_trans=2.0, gravity=np.array([0.0, -9.8, 0.0]))
    out = c.compute_control(state(velocity=(0, 0, 0)), reference((1, 0, 0)), DT)
    np.testing.assert_allclose(out["force_cmd"], [160.0, 80.0 * 9.8, 0.0])


@pytest.mark.parametrize("gravity", [[0.0, -9.8], [0.0, float("nan"), 0.0]])
def test_malformed_gravity_is_rejected(gravity):
    with pytest.raises(ValueError, match="gravity"):
        Controller(gravity=np.array(gravity))


@pytest.mark.parametrize("missing", ["velocity", "angular_velocity"])
def test_missing_state_key_raises_controller_error(controller, missing):
    s = state()
    del s[missing]
    with pytest.raises(ControllerError, match=missing):
        controller.compute_control(s, reference(), DT)


@pytest.mark.parametrize("missing", ["velocity_cmd", "angular_velocity_cmd"])
def test_missing_reference_key_raises_controller_error(controller, missing):
    r = reference()
    del r[missing]
    with pytest.raises(ControllerError, match=missing):
        controller.compute_control(state(), r, DT)


def test_failed_call_does_not_change_the_stored_error(controller):
    r = reference((15, 0, 0))
    controller.compute_control(state(velocity=(10, 0, 0)), r, DT)  # error 5
    with pytest.raises(ControllerError):
        controller.compute_control({"velocity": [1, 2, 3]}, r, DT)
    out = controller.compute_control(state(velocity=(12, 0, 0)), r, DT)  # error 3; derivative from 5
    expected = controller.mass * (controller.kp_trans * 3.0 + controller.kd_trans * (3.0 - 5.0) / DT)
    assert out["force_cmd"][0] == pytest.approx(expected)
