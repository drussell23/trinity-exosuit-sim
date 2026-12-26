"""Landing in 3D, through the compiled limiter: soft touchdown, and the suit stays down."""
import numpy as np
import pytest

from backend.sim3d.loop import ClosedLoop, arm, land

FALL_LIMIT_S = 60.0
# Measured: at 0.995 of hover thrust (5 N on the boots) the rocking dies out ~100 s after touchdown.
SETTLE_S = 150.0

# The suit has left the ground when no geom of it touches the floor. Its reported
# position (the soles' midpoint) is no test: a boot resting on its edge, with the
# body a fraction of a degree off level, holds that point a millimetre up while
# the suit stands on the floor the whole time.

LANDINGS = [(fraction, slew_scale, 30.0) for slew_scale in (1.0, 0.5) for fraction in (0.0, 0.5, 0.9, 0.97, 0.99, 0.995)]
LANDINGS.append((0.5, 0.5, 120.0))  # long fall, slow slew


@pytest.mark.parametrize("hover_fraction, slew_scale, height", LANDINGS)
def test_landing_touches_down_softly_and_stays_down(spec, envelope, world, hover_fraction, slew_scale, height):
    envelope = {**envelope, "max_thrust_slew_n_per_s": envelope["max_thrust_slew_n_per_s"] * slew_scale}
    world.reset([0.0, height, 0.0])
    thrust = np.array([0.0, hover_fraction * spec["mass_kg"] * spec["gravity_m_s2"], 0.0])
    ticks = land(ClosedLoop(world, arm(world, envelope)), lambda *_: thrust, FALL_LIMIT_S, SETTLE_S)
    climb = np.array([t.state.velocity_mps[1] for t in ticks])
    ground = np.array([t.state.on_ground for t in ticks])
    assert ground.any(), "the suit never touched down"
    touchdown = int(np.argmax(ground))
    assert -climb[touchdown - 1] <= envelope["max_touchdown_speed_m_s"] * 1.01
    # Before contact the limiter may leave at most one slew step for one tick (as in 2D).
    quantum = envelope["max_thrust_slew_n_per_s"] * world.control_dt_s ** 2 / spec["mass_kg"]
    assert climb[:touchdown].max() <= quantum, "the suit climbed before touching down"
    assert ground[touchdown:].all(), f"it left the ground at tick {touchdown + int(np.argmin(ground[touchdown:]))}"
    assert ground[-1] and abs(climb[-1]) < 1e-3, "it did not come to rest on the ground"
