"""
Unit tests for backend.aerodynamics.control.actuator: Thruster and Actuator.

Thruster: first-order lag towards command * max_thrust, advanced by its exact
solution T = target + (T - target) * exp(-dt / tau) (tau = 0 is instant).
Actuator: bounded least-squares allocation of a [force; moment] wrench onto
push-only thrusters (0 <= T_i <= max_i).
"""

import math

import numpy as np
import pytest

from backend.aerodynamics.control.actuator import Actuator, Thruster

E = np.eye(3)


def twelve_thruster_cube(max_thrust=100.0, time_constant=0.0):
    """Two thrusters per signed axis, offset along the next axis: positively spans R^6."""
    thrusters = []
    for i in range(3):
        for sign_d in (1.0, -1.0):
            for sign_p in (1.0, -1.0):
                thrusters.append(Thruster(sign_p * E[(i + 1) % 3], sign_d * E[i], max_thrust, time_constant))
    return thrusters


def six_thrusters(max_thrust=50.0):
    """One thruster per signed axis, offset so each also makes a moment."""
    return [Thruster(E[(i + 1) % 3] * s, E[i] * s, max_thrust, 0.0) for i in range(3) for s in (1.0, -1.0)]


def wrench(actuator, thrusts):
    return actuator.allocation @ thrusts


# ----------------------------------------------------------------------
# Thruster construction and commands
# ----------------------------------------------------------------------

class TestThrusterValidation:
    def test_normalises_direction_and_keeps_fields(self):
        t = Thruster([1, 2, 3], [0, 0, 5], 40.0, 0.25)
        np.testing.assert_array_equal(t.position, [1.0, 2.0, 3.0])
        np.testing.assert_array_equal(t.direction, [0.0, 0.0, 1.0])
        assert (t.max_thrust, t.time_constant, t.command, t.current_thrust) == (40.0, 0.25, 0.0, 0.0)

    def test_default_time_constant(self):
        assert Thruster([0, 0, 0], [1, 0, 0], 1.0).time_constant == 0.1

    @pytest.mark.parametrize("position, direction", [
        ([0, 0], [1, 0, 0]),
        ([0, 0, 0, 0], [1, 0, 0]),
        ([0, 0, 0], [1, 0]),
        ([0, 0, 0], [[1, 0, 0]]),
        ([0, 0, 0], [0, 0, 0]),
    ])
    def test_rejects_bad_vectors(self, position, direction):
        with pytest.raises(ValueError, match="3-vectors"):
            Thruster(position, direction, 1.0)

    @pytest.mark.parametrize("max_thrust", [0.0, -1.0, math.inf, math.nan])
    def test_rejects_bad_max_thrust(self, max_thrust):
        with pytest.raises(ValueError, match="max_thrust"):
            Thruster([0, 0, 0], [1, 0, 0], max_thrust)

    @pytest.mark.parametrize("tau", [-0.1, math.inf, math.nan])
    def test_rejects_bad_time_constant(self, tau):
        with pytest.raises(ValueError, match="time_constant"):
            Thruster([0, 0, 0], [1, 0, 0], 1.0, tau)

    @pytest.mark.filterwarnings("ignore:invalid value encountered:RuntimeWarning")
    @pytest.mark.parametrize("position, direction", [
        ([0, 0, 0], [math.nan, 0, 0]),
        ([0, 0, 0], [math.inf, 0, 0]),
        ([math.nan, 0, 0], [1, 0, 0]),
    ])
    def test_rejects_non_finite_vectors(self, position, direction):
        with pytest.raises(ValueError):
            Thruster(position, direction, 1.0)


class TestThrusterCommand:
    @pytest.mark.parametrize("cmd, expected", [(-0.5, 0.0), (0.0, 0.0), (0.3, 0.3), (1.0, 1.0), (7.0, 1.0)])
    def test_command_clipped_to_unit_interval(self, cmd, expected):
        t = Thruster([0, 0, 0], [1, 0, 0], 10.0)
        t.set_command(cmd)
        assert t.command == expected
        assert isinstance(t.command, float)

    @pytest.mark.parametrize("bad", [math.nan, math.inf, -math.inf])
    def test_non_finite_command_is_rejected_and_keeps_the_last_command(self, bad):
        t = Thruster([0, 0, 0], [1, 0, 0], 10.0, 0.0)
        t.set_command(0.4)
        with pytest.raises(ValueError, match="finite"):
            t.set_command(bad)
        t.update(0.01)
        assert t.command == 0.4 and t.current_thrust == pytest.approx(4.0)


# ----------------------------------------------------------------------
# Thruster lag dynamics
# ----------------------------------------------------------------------

class TestThrusterLag:
    def test_one_step_equals_closed_form(self):
        t = Thruster([0, 0, 0], [1, 0, 0], 10.0, 0.2)
        t.set_command(0.5)
        t.update(0.05)
        assert t.current_thrust == pytest.approx(5.0 * (1.0 - math.exp(-0.25)), rel=1e-12)

    def test_from_nonzero_start_closed_form(self):
        t = Thruster([0, 0, 0], [1, 0, 0], 10.0, 0.1)
        t.current_thrust = 8.0
        t.set_command(0.2)
        t.update(0.03)
        assert t.current_thrust == pytest.approx(2.0 + 6.0 * math.exp(-0.3), rel=1e-12)

    def test_steps_compose_exactly(self):
        a, b = (Thruster([0, 0, 0], [1, 0, 0], 10.0, 0.1) for _ in range(2))
        for t in (a, b):
            t.set_command(1.0)
        for _ in range(10):
            a.update(0.01)
        b.update(0.1)
        assert a.current_thrust == pytest.approx(b.current_thrust, rel=1e-12)
        assert b.current_thrust == pytest.approx(10.0 * (1.0 - math.exp(-1.0)), rel=1e-12)

    @pytest.mark.parametrize("dt", [1e-4, 0.05, 0.1, 1.0, 100.0, 1e6])
    def test_never_overshoots_rising_or_falling(self, dt):
        up = Thruster([0, 0, 0], [1, 0, 0], 10.0, 0.05)
        up.set_command(0.7)
        down = Thruster([0, 0, 0], [1, 0, 0], 10.0, 0.05)
        down.current_thrust = 10.0
        down.set_command(0.3)
        for _ in range(5):
            up.update(dt)
            down.update(dt)
            assert 0.0 <= up.current_thrust <= 7.0
            assert 3.0 <= down.current_thrust <= 10.0

    def test_huge_dt_lands_on_target(self):
        t = Thruster([0, 0, 0], [1, 0, 0], 10.0, 0.05)
        t.set_command(0.7)
        t.update(1e3)
        assert t.current_thrust == pytest.approx(7.0, abs=1e-12)

    def test_zero_time_constant_is_instant(self):
        t = Thruster([0, 0, 0], [1, 0, 0], 10.0, 0.0)
        t.set_command(0.4)
        t.update(1e-9)
        assert t.current_thrust == 4.0
        t.set_command(0.0)
        t.update(0.0)
        assert t.current_thrust == 0.0

    def test_zero_dt_holds_thrust(self):
        t = Thruster([0, 0, 0], [1, 0, 0], 10.0, 0.1)
        t.current_thrust = 3.0
        t.set_command(1.0)
        t.update(0.0)
        assert t.current_thrust == 3.0

    def test_negative_dt_does_not_diverge(self):
        t = Thruster([0, 0, 0], [1, 0, 0], 10.0, 0.1)
        t.set_command(0.5)
        try:
            t.update(-1.0)
        except ValueError:
            return
        assert 0.0 <= t.current_thrust <= 5.0


class TestThrusterForceMoment:
    def test_force_is_thrust_along_direction(self):
        t = Thruster([0, 0, 0], [0, 3, 4], 10.0, 0.0)
        t.set_command(0.5)
        t.update(0.01)
        np.testing.assert_allclose(t.force(), [0.0, 3.0, 4.0])

    def test_moment_is_r_cross_f(self):
        t = Thruster([2, 0, 0], [0, 1, 0], 10.0, 0.0)
        t.set_command(0.3)
        t.update(0.01)
        np.testing.assert_allclose(t.moment(), [0.0, 0.0, 6.0])
        np.testing.assert_allclose(t.moment(), np.cross(t.position, t.force()))

    def test_idle_thruster_produces_nothing(self):
        t = Thruster([1, 1, 1], [1, 0, 0], 10.0)
        np.testing.assert_array_equal(t.force(), np.zeros(3))
        np.testing.assert_array_equal(t.moment(), np.zeros(3))


# ----------------------------------------------------------------------
# Actuator allocation
# ----------------------------------------------------------------------

class TestActuatorConstruction:
    def test_requires_a_thruster(self):
        with pytest.raises(ValueError, match="at least one"):
            Actuator([])

    def test_allocation_matrix_columns(self):
        a = Actuator([Thruster([1, 0, 0], [0, 2, 0], 5.0), Thruster([0, 0, 1], [1, 0, 0], 7.0)])
        assert a.allocation.shape == (6, 2)
        np.testing.assert_allclose(a.allocation[:, 0], [0, 1, 0, 0, 0, 1])
        np.testing.assert_allclose(a.allocation[:, 1], [1, 0, 0, 0, 1, 0])
        np.testing.assert_array_equal(a._max_thrusts, [5.0, 7.0])


class TestActuatorAllocate:
    def test_reproduces_feasible_wrench_six_thrusters(self):
        a = Actuator(six_thrusters())
        true_thrusts = np.random.default_rng(0).uniform(1.0, 49.0, 6)
        target = wrench(a, true_thrusts)
        thrusts = a.allocate(target[:3], target[3:])
        np.testing.assert_allclose(wrench(a, thrusts), target, atol=1e-6)

    @pytest.mark.parametrize("seed", range(5))
    def test_reproduces_feasible_wrench_twelve_thrusters(self, seed):
        a = Actuator(twelve_thruster_cube())
        true_thrusts = np.random.default_rng(seed).uniform(0.0, 100.0, 12)
        target = wrench(a, true_thrusts)
        thrusts = a.allocate(target[:3], target[3:])
        np.testing.assert_allclose(wrench(a, thrusts), target, atol=1e-6)

    def test_arbitrary_small_wrench_is_exact(self):
        a = Actuator(twelve_thruster_cube())
        force, moment = np.array([9.0, -4.0, 12.0]), np.array([-1.0, 2.5, -3.0])
        thrusts = a.allocate(force, moment)
        np.testing.assert_allclose(wrench(a, thrusts), np.concatenate([force, moment]), atol=1e-6)

    @pytest.mark.parametrize("seed", range(5))
    def test_thrusts_within_bounds(self, seed):
        a = Actuator(twelve_thruster_cube(max_thrust=10.0))
        cmd = np.random.default_rng(seed).normal(0.0, 200.0, 6)
        thrusts = a.allocate(cmd[:3], cmd[3:])
        assert np.all(thrusts >= 0.0) and np.all(thrusts <= 10.0)

    def test_sets_thruster_commands_from_thrusts(self):
        thrusters = twelve_thruster_cube(max_thrust=40.0)
        thrusts = Actuator(thrusters).allocate([5.0, 0.0, -3.0], [0.0, 1.0, 0.0])
        np.testing.assert_allclose([t.command for t in thrusters], thrusts / 40.0)

    def test_pull_only_command_gives_zero_thrust(self):
        a = Actuator([Thruster([1, 0, 0], [0, 0, 1], 10.0), Thruster([-1, 0, 0], [0, 0, 1], 10.0)])
        thrusts = a.allocate([0.0, 0.0, -50.0], [0.0, 0.0, 0.0])
        np.testing.assert_allclose(thrusts, [0.0, 0.0], atol=1e-9)

    def test_over_max_saturates_at_closest(self):
        a = Actuator([Thruster([0, 0, 0], [1, 0, 0], 10.0)])
        np.testing.assert_allclose(a.allocate([25.0, 0.0, 0.0], [0.0, 0.0, 0.0]), [10.0])

    def test_partly_infeasible_keeps_achievable_part(self):
        # +z lift from two thrusters at +-x; asking also for -x force (impossible)
        a = Actuator([Thruster([1, 0, 0], [0, 0, 1], 10.0), Thruster([-1, 0, 0], [0, 0, 1], 10.0)])
        thrusts = a.allocate([-5.0, 0.0, 8.0], [0.0, 0.0, 0.0])
        np.testing.assert_allclose(thrusts, [4.0, 4.0], atol=1e-6)

    def test_closest_beats_any_feasible_alternative(self):
        a = Actuator(six_thrusters(max_thrust=5.0))
        target = np.array([30.0, -30.0, 10.0, 4.0, -8.0, 2.0])
        best = np.linalg.norm(wrench(a, a.allocate(target[:3], target[3:])) - target)
        rng = np.random.default_rng(1)
        for _ in range(200):
            trial = rng.uniform(0.0, 5.0, 6)
            assert best <= np.linalg.norm(wrench(a, trial) - target) + 1e-9

    @pytest.mark.parametrize("force, moment", [
        ([1, 2, 3], [0, 0]),
        ([1, 2, 3], [0, 0, 0, 0]),
        ([math.nan, 0, 0], [0, 0, 0]),
        ([0, 0, 0], [0, math.inf, 0]),
    ])
    def test_rejects_bad_commands(self, force, moment):
        with pytest.raises(ValueError, match="finite 3-vectors"):
            Actuator(twelve_thruster_cube()).allocate(force, moment)

    def test_rejects_mis_split_commands(self):
        with pytest.raises(ValueError):
            Actuator(twelve_thruster_cube()).allocate([1.0, 2.0], [3.0, 4.0, 5.0, 6.0])


class TestActuatorApplyAndUpdate:
    def test_apply_equals_allocate(self):
        force, moment = np.array([3.0, 1.0, -2.0]), np.array([0.5, 0.0, -1.0])
        via_apply = Actuator(twelve_thruster_cube()).apply({"force_cmd": force, "moment_cmd": moment})
        via_allocate = Actuator(twelve_thruster_cube()).allocate(force, moment)
        np.testing.assert_allclose(via_apply, via_allocate, atol=1e-12)

    @pytest.mark.parametrize("commands", [
        {"force_cmd": np.zeros(3)},
        {"moment_cmd": np.zeros(3)},
        {"force": np.zeros(3), "moment": np.zeros(3)},
    ])
    def test_apply_missing_key_raises_key_error(self, commands):
        with pytest.raises(KeyError):
            Actuator(twelve_thruster_cube()).apply(commands)

    def test_total_is_zero_before_update(self):
        a = Actuator(twelve_thruster_cube())
        a.apply({"force_cmd": [10.0, 0, 0], "moment_cmd": [0, 0, 0]})
        force, moment = a.get_total_force_and_moment()
        np.testing.assert_array_equal(force, np.zeros(3))
        np.testing.assert_array_equal(moment, np.zeros(3))

    def test_instant_update_delivers_commanded_wrench(self):
        a = Actuator(twelve_thruster_cube(time_constant=0.0))
        force_cmd, moment_cmd = np.array([9.0, 0.0, 12.0]), np.array([0.0, 0.0, -3.0])
        a.apply({"force_cmd": force_cmd, "moment_cmd": moment_cmd})
        a.update(0.01)
        force, moment = a.get_total_force_and_moment()
        np.testing.assert_allclose(force, force_cmd, atol=1e-6)
        np.testing.assert_allclose(moment, moment_cmd, atol=1e-6)

    def test_lagged_update_scales_wrench_exactly(self):
        a = Actuator(twelve_thruster_cube(time_constant=0.1))
        force_cmd, moment_cmd = np.array([4.0, -2.0, 6.0]), np.array([1.0, 0.0, 0.5])
        a.apply({"force_cmd": force_cmd, "moment_cmd": moment_cmd})
        a.update(0.05)
        fraction = 1.0 - math.exp(-0.5)
        force, moment = a.get_total_force_and_moment()
        np.testing.assert_allclose(force, fraction * force_cmd, atol=1e-6)
        np.testing.assert_allclose(moment, fraction * moment_cmd, atol=1e-6)

    def test_total_is_sum_of_thrusters(self):
        thrusters = twelve_thruster_cube(time_constant=0.05)
        a = Actuator(thrusters)
        a.apply({"force_cmd": [1.0, 2.0, 3.0], "moment_cmd": [-1.0, 0.5, 0.0]})
        a.update(0.02)
        force, moment = a.get_total_force_and_moment()
        np.testing.assert_allclose(force, sum(t.force() for t in thrusters))
        np.testing.assert_allclose(moment, sum(t.moment() for t in thrusters))
