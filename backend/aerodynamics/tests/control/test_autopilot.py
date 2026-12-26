"""
Unit tests for backend.aerodynamics.control.autopilot.Autopilot, wired to the real
Sensor, Guidance, Controller and Actuator.

Data contract: sensor state {'position', 'velocity', 'angular_velocity', ...};
guidance reference {'velocity_cmd', 'angular_velocity_cmd'}; controller output
{'force_cmd', 'moment_cmd'}.

Run-loop tests synchronise on threading.Events set from on_step_callback and use
short timeouts; nothing waits a fixed time except the brief "no further step"
checks while paused.
"""

import asyncio
import logging
import math
import threading
import time

import numpy as np
import pytest

from backend.aerodynamics.control.actuator import Actuator, Thruster
from backend.aerodynamics.control.autopilot import Autopilot
from backend.aerodynamics.control.controller import Controller
from backend.aerodynamics.control.errors import (
    ActuatorError, ControllerError, GuidanceError, SensorError,
)
from backend.aerodynamics.control.guidance import Guidance
from backend.aerodynamics.control.sensor import Sensor

E = np.eye(3)
WAIT = 2.0  # upper bound for event waits; a passing test never gets near it


@pytest.fixture(autouse=True)
def restore_autopilot_logger():
    """Autopilot configures the shared 'Autopilot' logger; keep tests independent."""
    log = logging.getLogger("Autopilot")
    saved = (log.disabled, list(log.handlers), log.level)
    yield
    log.disabled, log.level = saved[0], saved[2]
    log.handlers[:] = saved[1]


def cube_actuator(max_thrust=100.0, time_constant=0.0):
    return Actuator([Thruster(sp * E[(i + 1) % 3], sd * E[i], max_thrust, time_constant)
                     for i in range(3) for sd in (1.0, -1.0) for sp in (1.0, -1.0)])


def fixed_state(position=(0, 0, 0), velocity=(0, 0, 0), angular_velocity=(0, 0, 0)):
    return lambda: {"position": list(position), "velocity": list(velocity),
                    "angular_velocity": list(angular_velocity)}


def make_autopilot(provider=None, history=False, controller=None, actuator=None):
    return Autopilot(
        Sensor("imu", provider or fixed_state()),
        Guidance([[3.0, 0.0, 4.0]], speed=5.0, acceptance_radius=0.1),
        controller or Controller(mass=2.0, inertia=np.diag([1.0, 2.0, 3.0]), kp_trans=1.5, kp_rot=2.0),
        actuator or cube_actuator(),
        enable_logging=False, enable_history=history,
    )


def run_in_thread(ap, **kwargs):
    worker = threading.Thread(target=ap.run, kwargs=kwargs, daemon=True)
    worker.start()
    return worker


class StepCounter:
    """on_step_callback that counts steps and signals when a given count is reached."""

    def __init__(self, ap=None, pause_at=None):
        self.count, self.ap, self.pause_at = 0, ap, pause_at
        self.reached = {}
        self.lock = threading.Lock()

    def event(self, n):
        with self.lock:
            ev = self.reached.setdefault(n, threading.Event())
            if self.count >= n:
                ev.set()
        return ev

    def __call__(self, step_data, i):
        if self.pause_at is not None and i + 1 == self.pause_at:
            self.ap.pause()
        with self.lock:
            self.count += 1
            for n, ev in self.reached.items():
                if self.count >= n:
                    ev.set()


# ----------------------------------------------------------------------
# Construction
# ----------------------------------------------------------------------

class TestConstruction:
    @pytest.mark.parametrize("slot", ["sensor", "guidance", "controller", "actuator"])
    def test_rejects_wrong_subsystem_type(self, slot):
        parts = {"sensor": Sensor(state_provider=fixed_state()), "guidance": Guidance([[1, 0, 0]]),
                 "controller": Controller(), "actuator": cube_actuator()}
        parts[slot] = object()
        with pytest.raises(TypeError, match=f"Expected {slot.capitalize()} instance"):
            Autopilot(enable_logging=False, **parts)

    def test_exposes_subsystems(self):
        ap = make_autopilot()
        assert isinstance(ap.sensor, Sensor) and isinstance(ap.guidance, Guidance)
        assert isinstance(ap.controller, Controller) and isinstance(ap.actuator, Actuator)
        assert ap.get_history() == [] and not ap.is_paused

    @pytest.mark.parametrize("slot", ["sensor", "guidance", "controller", "actuator"])
    def test_setters_type_check(self, slot):
        ap = make_autopilot()
        with pytest.raises(TypeError):
            setattr(ap, slot, "not a subsystem")

    def test_setter_swaps_subsystem(self):
        ap = make_autopilot()
        new_actuator = cube_actuator(max_thrust=5.0)
        ap.actuator = new_actuator
        assert ap.actuator is new_actuator

    def test_logging_disabled(self):
        assert make_autopilot().logger.disabled

    def test_logging_flag_is_per_instance(self):
        make_autopilot()
        ap = Autopilot(Sensor(state_provider=fixed_state()), Guidance([[1, 0, 0]]),
                       Controller(), cube_actuator(), enable_logging=True)
        assert not ap.logger.disabled


# ----------------------------------------------------------------------
# step(): the real pipeline
# ----------------------------------------------------------------------

class TestStepPipeline:
    def test_full_step_commands(self):
        ap = make_autopilot(fixed_state(angular_velocity=(0.0, 0.0, 0.5)))
        data = ap.step(current_time=10.0)
        np.testing.assert_allclose(data["reference"]["velocity_cmd"], [3.0, 0.0, 4.0])
        np.testing.assert_array_equal(data["reference"]["angular_velocity_cmd"], np.zeros(3))
        np.testing.assert_allclose(data["control"]["force_cmd"], [9.0, 0.0, 12.0])
        np.testing.assert_allclose(data["control"]["moment_cmd"], [0.0, 0.0, -3.0])
        assert data["timestamp"] == 10.0 and data["dt"] == 0.0

    def test_step_drives_actuator_to_controller_wrench(self):
        ap = make_autopilot(fixed_state(velocity=(1.0, 0.0, 0.0), angular_velocity=(0.2, 0.0, 0.0)))
        data = ap.step(current_time=0.0)
        ap.actuator.update(0.01)
        force, moment = ap.actuator.get_total_force_and_moment()
        np.testing.assert_allclose(force, data["control"]["force_cmd"], atol=1e-6)
        np.testing.assert_allclose(moment, data["control"]["moment_cmd"], atol=1e-6)
        np.testing.assert_allclose(force, [6.0, 0.0, 12.0], atol=1e-6)
        np.testing.assert_allclose(moment, [-0.4, 0.0, 0.0], atol=1e-6)

    def test_state_is_sensor_output(self):
        ap = make_autopilot(fixed_state(position=(1, 2, 3), velocity=(4, 5, 6)))
        state = ap.step(current_time=0.0)["state"]
        assert set(state) == {"position", "velocity", "angular_velocity", "acceleration", "angular_acceleration"}
        np.testing.assert_array_equal(state["position"], [1.0, 2.0, 3.0])
        np.testing.assert_array_equal(state["velocity"], [4.0, 5.0, 6.0])

    def test_dt_sequence_from_current_time(self):
        ap = make_autopilot()
        times = [5.0, 5.25, 5.75, 5.5, 6.0]
        dts = [ap.step(current_time=t)["dt"] for t in times]
        assert dts == [0.0, 0.25, 0.5, 0.0, 0.5]

    def test_controller_receives_step_dt(self):
        seen = []

        class SpyController(Controller):
            def compute_control(self, state, reference, dt):
                seen.append(dt)
                return super().compute_control(state, reference, dt)

        ap = make_autopilot(controller=SpyController())
        for t in (1.0, 1.1, 1.3):
            ap.step(current_time=t)
        assert seen == pytest.approx([0.0, 0.1, 0.2])

    def test_derivative_uses_step_dt(self):
        velocities = iter([(0.0, 0.0, 0.0), (1.0, 0.0, 0.0)])
        provider = lambda: fixed_state(velocity=next(velocities))()  # noqa: E731
        ctrl = Controller(mass=1.0, kp_trans=0.0, kd_trans=1.0, kp_rot=0.0)
        ap = make_autopilot(provider, controller=ctrl)
        ap.step(current_time=0.0)
        force = ap.step(current_time=0.5)["control"]["force_cmd"]
        np.testing.assert_allclose(force, [-2.0, 0.0, 0.0])

    def test_default_time_is_wall_clock(self):
        ap = make_autopilot()
        before = time.time()
        stamp = ap.step()["timestamp"]
        assert before <= stamp <= time.time()


# ----------------------------------------------------------------------
# step(): stage error mapping
# ----------------------------------------------------------------------

def raising(exc):
    def call(*args, **kwargs):
        raise exc
    return call


class TestStageErrors:
    @pytest.mark.parametrize("slot, method, error_type", [
        ("sensor", "read_state", SensorError),
        ("guidance", "get_reference", GuidanceError),
        ("controller", "compute_control", ControllerError),
        ("actuator", "apply", ActuatorError),
    ])
    def test_foreign_failure_wrapped_and_chained(self, slot, method, error_type):
        ap = make_autopilot()
        cause = RuntimeError("boom")
        setattr(getattr(ap, slot), method, raising(cause))
        with pytest.raises(error_type, match="boom") as info:
            ap.step(current_time=0.0)
        assert type(info.value) is error_type
        assert info.value.__cause__ is cause

    def test_own_sensor_error_passes_through(self):
        ap = Autopilot(Sensor("imu"), Guidance([[1, 0, 0]]), Controller(), cube_actuator(), enable_logging=False)
        with pytest.raises(SensorError, match="No state_provider") as info:
            ap.step(current_time=0.0)
        assert info.value.sensor_name == "imu" and info.value.__cause__ is None

    def test_sensor_missing_key_is_sensor_error(self):
        ap = make_autopilot(lambda: {"position": [0, 0, 0], "velocity": [0, 0, 0]})
        with pytest.raises(SensorError, match="angular_velocity"):
            ap.step(current_time=0.0)

    def test_own_guidance_error_passes_through(self):
        ap = make_autopilot()
        own = GuidanceError("no route")
        ap.guidance.get_reference = raising(own)
        with pytest.raises(GuidanceError) as info:
            ap.step(current_time=0.0)
        assert info.value is own

    def test_other_subsystem_error_is_rewrapped(self):
        ap = make_autopilot()
        ap.controller.compute_control = raising(SensorError("wrong layer"))
        with pytest.raises(ControllerError) as info:
            ap.step(current_time=0.0)
        assert isinstance(info.value.__cause__, SensorError)

    def test_bad_reference_is_controller_error(self):
        ap = make_autopilot()
        ap.guidance.get_reference = lambda state, dt: {"velocity_cmd": np.zeros(3)}
        with pytest.raises(ControllerError, match="missing"):
            ap.step(current_time=0.0)

    def test_missing_control_key_is_actuator_error(self):
        ap = make_autopilot()
        ap.controller.compute_control = lambda state, reference, dt: {"force_cmd": np.zeros(3)}
        with pytest.raises(ActuatorError, match="moment_cmd") as info:
            ap.step(current_time=0.0)
        assert isinstance(info.value.__cause__, KeyError)

    @pytest.mark.parametrize("slot, method, error_type", [
        ("sensor", "read_state", SensorError),
        ("guidance", "get_reference", GuidanceError),
        ("controller", "compute_control", ControllerError),
    ])
    def test_non_dict_result_rejected(self, slot, method, error_type):
        ap = make_autopilot()
        setattr(getattr(ap, slot), method, lambda *a, **k: [1, 2, 3])
        with pytest.raises(error_type, match="returned list, expected a dict"):
            ap.step(current_time=0.0)

    def test_actuator_result_need_not_be_dict(self):
        ap = make_autopilot()
        assert not isinstance(ap.actuator.apply({"force_cmd": np.zeros(3), "moment_cmd": np.zeros(3)}), dict)
        ap.step(current_time=0.0)

    def test_failed_step_not_recorded(self):
        ap = make_autopilot(history=True)
        ap.sensor.read_state = raising(RuntimeError("x"))
        with pytest.raises(SensorError):
            ap.step(current_time=0.0)
        assert ap.get_history() == []


# ----------------------------------------------------------------------
# History, reset, context manager
# ----------------------------------------------------------------------

class TestHistory:
    def test_off_by_default(self):
        ap = make_autopilot()
        ap.step(current_time=0.0)
        assert ap.get_history() == []

    def test_records_each_step(self):
        ap = make_autopilot(history=True)
        first, second = ap.step(current_time=1.0), ap.step(current_time=1.5)
        history = ap.get_history()
        assert history == [first, second]
        assert [h["dt"] for h in history] == [0.0, 0.5]
        assert set(history[0]) == {"timestamp", "dt", "state", "reference", "control"}

    def test_get_history_returns_copy(self):
        ap = make_autopilot(history=True)
        ap.step(current_time=0.0)
        ap.get_history().clear()
        assert len(ap.get_history()) == 1

    def test_clear_and_toggle(self):
        ap = make_autopilot(history=True)
        ap.step(current_time=0.0)
        ap.clear_history()
        assert ap.get_history() == []
        ap.step(current_time=1.0)
        ap.enable_history(False)
        assert ap.get_history() == []
        ap.step(current_time=2.0)
        assert ap.get_history() == []
        ap.enable_history()
        ap.step(current_time=3.0)
        assert [h["timestamp"] for h in ap.get_history()] == [3.0]


class TestResetAndContext:
    def test_reset_restarts_dt_and_clears_history(self):
        ap = make_autopilot(history=True)
        ap.step(current_time=1.0)
        ap.reset()
        assert ap.get_history() == []
        assert ap.step(current_time=4.0)["dt"] == 0.0

    def test_context_manager_resets_timing(self):
        ap = make_autopilot(history=True)
        ap.step(current_time=1.0)
        with ap as entered:
            assert entered is ap
            assert ap.get_history() == []
            assert ap.step(current_time=9.0)["dt"] == 0.0
            assert ap.step(current_time=9.5)["dt"] == 0.5

    def test_context_manager_clears_pause_and_stop(self):
        ap = make_autopilot()
        ap.pause()
        ap.stop()
        ap.pause()
        with ap:
            assert not ap.is_paused
            assert not ap._stop_event.is_set()

    def test_context_manager_propagates_exceptions(self):
        with pytest.raises(ZeroDivisionError):
            with make_autopilot():
                1 / 0


# ----------------------------------------------------------------------
# run(): argument checks, stop, pause, failures, callbacks
# ----------------------------------------------------------------------

class TestRun:
    @pytest.mark.parametrize("duration, rate_hz", [
        (1.0, 0.0), (1.0, -5.0), (1.0, math.nan), (0.0, 10.0), (-1.0, 10.0), (math.nan, 10.0),
    ])
    def test_rejects_bad_arguments(self, duration, rate_hz):
        ap = make_autopilot(history=True)
        with pytest.raises(ValueError):
            ap.run(duration=duration, rate_hz=rate_hz)
        assert ap.get_history() == []

    @pytest.mark.parametrize("duration, rate_hz", [(math.inf, 10.0), (1.0, math.inf)])
    def test_rejects_infinite_arguments(self, duration, rate_hz):
        with pytest.raises(ValueError):
            make_autopilot().run(duration=duration, rate_hz=rate_hz)

    def test_runs_duration_times_rate_steps(self):
        ap = make_autopilot(history=True)
        ap.run(duration=0.05, rate_hz=200)
        history = ap.get_history()
        assert len(history) == 10
        assert history[0]["dt"] == 0.0 and all(h["dt"] > 0.0 for h in history[1:])

    def test_step_count_not_lost_to_float_truncation(self):
        ap = make_autopilot(history=True)
        ap.run(duration=0.145, rate_hz=200)
        assert len(ap.get_history()) == 29

    def test_stop_from_other_thread_returns_promptly(self):
        ap = make_autopilot()
        counter = StepCounter()
        started = time.monotonic()
        worker = run_in_thread(ap, duration=30.0, rate_hz=2.0, on_step_callback=counter)
        assert counter.event(1).wait(WAIT)
        ap.stop()
        worker.join(WAIT)
        assert not worker.is_alive()
        assert time.monotonic() - started < 1.0
        assert counter.count == 1

    def test_pause_blocks_and_resume_continues(self):
        ap = make_autopilot()
        counter = StepCounter(ap, pause_at=3)
        worker = run_in_thread(ap, duration=30.0, rate_hz=200.0, on_step_callback=counter)
        assert counter.event(3).wait(WAIT)
        assert ap.is_paused
        assert not counter.event(4).wait(0.05)
        assert counter.count == 3
        ap.resume()
        assert counter.event(6).wait(WAIT)
        ap.stop()
        worker.join(WAIT)
        assert not worker.is_alive()

    def test_stop_wakes_paused_loop(self):
        ap = make_autopilot()
        counter = StepCounter(ap, pause_at=1)
        worker = run_in_thread(ap, duration=30.0, rate_hz=200.0, on_step_callback=counter)
        assert counter.event(1).wait(WAIT)
        assert ap.is_paused
        ap.stop()
        worker.join(WAIT)
        assert not worker.is_alive()
        assert counter.count == 1 and not ap.is_paused

    def test_run_clears_earlier_stop_and_pause(self):
        ap = make_autopilot(history=True)
        ap.stop()
        ap.pause()
        ap.run(duration=0.02, rate_hz=200)
        assert len(ap.get_history()) == 4

    def test_failing_step_ends_run(self):
        calls = {"n": 0}

        def provider():
            calls["n"] += 1
            if calls["n"] == 3:
                raise RuntimeError("sensor died")
            return fixed_state()()

        ap = make_autopilot(provider, history=True)
        started = time.monotonic()
        ap.run(duration=30.0, rate_hz=500.0)
        assert time.monotonic() - started < 1.0
        assert len(ap.get_history()) == 2 and calls["n"] == 3

    def test_callback_receives_step_data_and_index(self):
        ap = make_autopilot(history=True)
        seen = []
        ap.run(duration=0.02, rate_hz=200, on_step_callback=lambda data, i: seen.append((data, i)))
        assert [i for _, i in seen] == [0, 1, 2, 3]
        assert [d for d, _ in seen] == ap.get_history()

    def test_callback_exceptions_swallowed(self):
        ap = make_autopilot(history=True)
        calls = []

        def bad_callback(data, i):
            calls.append(i)
            raise RuntimeError("callback bug")

        ap.run(duration=0.02, rate_hz=200, log_every_n=1, on_step_callback=bad_callback)
        assert calls == [0, 1, 2, 3]
        assert len(ap.get_history()) == 4


# ----------------------------------------------------------------------
# run_async()
# ----------------------------------------------------------------------

class TestRunAsync:
    def test_runs_under_asyncio_run(self):
        ap = make_autopilot(history=True)
        asyncio.run(ap.run_async(duration=0.05, rate_hz=200))
        assert len(ap.get_history()) == 10

    def test_event_loop_stays_free(self):
        ap = make_autopilot(history=True)
        ticks_during_run = []

        async def main():
            task = asyncio.create_task(ap.run_async(duration=0.05, rate_hz=200))
            while not task.done():
                ticks_during_run.append(len(ap.get_history()))
                await asyncio.sleep(0.005)
            await task

        asyncio.run(main())
        assert len(ticks_during_run) > 2
        assert len(ap.get_history()) == 10

    def test_stop_ends_run_async(self):
        ap = make_autopilot()
        counter = StepCounter()

        async def main():
            task = asyncio.create_task(ap.run_async(30.0, 2.0, on_step_callback=counter))
            while counter.count < 1:
                await asyncio.sleep(0.001)
            ap.stop()
            await asyncio.wait_for(task, WAIT)

        started = time.monotonic()
        asyncio.run(main())
        assert time.monotonic() - started < 1.0

    def test_cancel_stops_run(self):
        ap = make_autopilot()
        counter = StepCounter()

        async def main():
            task = asyncio.create_task(ap.run_async(30.0, 200.0, on_step_callback=counter))
            await asyncio.to_thread(counter.event(1).wait, WAIT)
            task.cancel()
            await asyncio.sleep(0.05)
            settled = counter.count
            stepped_after = await asyncio.to_thread(counter.event(settled + 1).wait, 0.05)
            ap.stop()  # cleanup so asyncio.run can shut its executor down
            assert not stepped_after

        asyncio.run(main())
