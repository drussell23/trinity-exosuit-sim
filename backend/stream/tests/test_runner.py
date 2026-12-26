"""The simulation thread: newest goal wins, exact clocks, pacing that never races, crashes reported."""
import numpy as np
import pytest

from backend.sim3d.loop import ClosedLoop, arm
from backend.sim3d.pilot import GoalKind, GoalRequest, Pilot
from backend.sim3d.world import SuitWorld
from backend.stream.hub import Hub
from backend.stream.runner import SuitRunner


def make_runner(spec, envelope, config, factor=0.0, clock=None, sleep=None, start=(0.0, 0.0, 0.0)):
    world = SuitWorld(spec)
    world.reset(list(start))
    loop = ClosedLoop(world, arm(world, envelope))
    extra = {k: v for k, v in (("clock", clock), ("sleep", sleep)) if v is not None}
    return SuitRunner(loop, Pilot(spec, envelope, config["pilot"]), Hub(), factor, **extra)


def test_frames_carry_an_exact_nanosecond_clock(spec, envelope, config):
    runner = make_runner(spec, envelope, config)
    frames = [runner.step() for _ in range(250)]
    period = round(spec["simulation_3d"]["control_dt_s"] * 1e9)
    assert [f.number for f in frames] == list(range(1, 251))
    assert [f.sim_time_ns for f in frames] == [n * period for n in range(1, 251)]
    assert runner.latest is frames[-1]


def test_only_the_newest_pending_goal_is_flown(spec, envelope, config):
    runner = make_runner(spec, envelope, config)
    runner.submit(GoalRequest(GoalKind.HOVER, 1, altitude_m=5.0))
    runner.submit(GoalRequest(GoalKind.HOVER, 2, altitude_m=9.0))
    frame = runner.step()
    assert frame.goal.sequence == 2 and frame.goal.target_m[1] == 9.0
    assert runner.step().goal.sequence == 2       # taken once, flown until replaced


def test_every_thrust_is_the_limiters_output(spec, envelope, config):
    """The pilot's request goes through ClosedLoop: what reaches the world is the limiter's status."""
    runner = make_runner(spec, envelope, config)
    runner.submit(GoalRequest(GoalKind.HOVER, 1, altitude_m=50.0))
    ticks = [runner.step().tick for _ in range(100)]
    slew_step = envelope["max_thrust_slew_n_per_s"] * spec["simulation_3d"]["control_dt_s"]
    applied = np.array([t.status.thrust_n for t in ticks])
    assert np.all(np.linalg.norm(np.diff(applied, axis=0), axis=1) <= slew_step + 1e-6)
    assert any(t.requested_n is not None and t.clamped_n > 0 for t in ticks)


class SimulatedTime:
    def __init__(self):
        self.now, self.slept = 0.0, []

    def clock(self):
        return self.now

    def sleep(self, seconds):
        self.slept.append(seconds)
        self.now += seconds


def test_pacing_sleeps_out_each_tick_at_the_realtime_factor(spec, envelope, config):
    time = SimulatedTime()
    runner = make_runner(spec, envelope, config, factor=2.0, clock=time.clock, sleep=time.sleep)
    runner.run(ticks=100)
    assert time.now == pytest.approx(100 * spec["simulation_3d"]["control_dt_s"] / 2.0)


def test_after_a_stall_pacing_reanchors_instead_of_racing_to_catch_up(spec, envelope, config):
    time = SimulatedTime()
    runner = make_runner(spec, envelope, config, factor=1.0, clock=time.clock, sleep=time.sleep)
    original = runner.step

    def stalling_step():
        if runner.loop.ticks == 10:
            time.now += 3.0                       # the process was suspended for three seconds
        return original()
    runner.step = stalling_step
    runner.run(ticks=60)
    dt = spec["simulation_3d"]["control_dt_s"]
    assert sum(1 for s in time.slept if s > 0) >= 60 - 12      # paced again right after the stall
    assert time.now == pytest.approx(3.0 + 60 * dt, abs=2 * dt)


def test_a_crash_on_the_simulation_thread_closes_every_stream_with_the_reason(spec, envelope, config):
    runner = make_runner(spec, envelope, config)
    subscription = runner.hub.subscribe(4, 100.0, wake=lambda: None)

    def broken():
        raise FloatingPointError("physics diverged")
    runner.step = broken
    runner.start()
    runner._thread.join(5.0)
    assert isinstance(runner.error, FloatingPointError)
    assert "physics diverged" in subscription.close_reason
