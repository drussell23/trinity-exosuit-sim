"""The suit stands by itself with its thrusters off (docs/specs/standing_balance.md B-2): it holds its feet through a shove, falls
and switches off past what they can hold, never balances in the air, and takes off again. Bounds: config/flight_tests.yaml
standing_balance."""
from __future__ import annotations

from collections import deque
from dataclasses import replace

import mujoco
import numpy as np
import pytest

from backend.flight_tests import load_flight_tests
from backend.safety.envelope import EnvelopeError, load_envelope
from backend.safety.limiter import Limit
from backend.safety.stance import StanceBalance
from backend.sim3d.frames import to_mujoco
from backend.sim3d.loop import LiveLoop, Tick, arm_live, live_limiter
from backend.sim3d.model import SUIT_BODY, build_model
from backend.sim3d.parity import vehicle_params
from backend.sim3d.pilot import GoalKind, GoalRequest, Pilot
from backend.sim3d.tests.test_fallen_suit import check_stopped, fallen, lean
from backend.sim3d.tests.test_touchdowns import Lander, lean_of
from backend.sim3d.world import SuitWorld
from backend.stream.config import load_stream_config
from backend.suit_spec import load_suit_spec

GATE, ENVELOPE, SPEC = load_flight_tests()["standing_balance"], load_envelope(), load_suit_spec()
PILOT, TIPPED, NOISE = load_stream_config()["pilot"], GATE["tipped"], GATE["noise"]
WAYS = {"forward": (0.0, 0.0, 1.0), "back": (0.0, 0.0, -1.0), "left": (1.0, 0.0, 0.0)}      # Y-up


class LateWorld(SuitWorld):
    """What the balance reads is late and noisy; what the suit does is not."""

    def __init__(self, model: mujoco.MjModel):
        super().__init__(SPEC, model)
        self.random, self.read = np.random.default_rng(7), deque(maxlen=GATE["late_ticks"] + 1)

    def stance(self):
        now = super().stance()
        for vector, scale in ((now.centre_of_mass_m, NOISE["centre_m"]), (now.centre_velocity_mps, NOISE["speed_m_s"])):
            for axis in "xyz":
                setattr(vector, axis, getattr(vector, axis) + scale * self.random.normal())
        for ankle in (now.ankle_l, now.ankle_r):
            ankle.angle_rad += NOISE["ankle_rad"] * self.random.normal()
        self.read.append(now)
        return self.read[0]


class Stander(Lander):
    """A suit whose pilot's centre is `centre_back_m` behind, set down silent and left to stand."""

    def __init__(self, centre_back_m: float = 0.0, late: bool = True):
        model = build_model(SPEC)
        root = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, SUIT_BODY)
        model.body_ipos[root] += to_mujoco((0.0, 0.0, -centre_back_m)) * model.body_subtreemass[root] / model.body_mass[root]
        mujoco.mj_setConst(model, mujoco.MjData(model))
        self.world = LateWorld(model) if late else SuitWorld(SPEC, model)
        self.world.reset([0.0, 0.0, 0.0])
        self.loop = LiveLoop(self.world, live_limiter(self.world, ENVELOPE, vehicle_params(model)))
        self.place(GATE["sink_m_s"], gap_m=GATE["gap_m"])
        self.stood = self.silent(GATE["settle_s"])

    def silent(self, seconds: float) -> list[Tick]:
        return [self.loop.tick(None) for _ in range(round(seconds / self.world.control_dt_s))]

    def shove(self, way: str, speed_m_s: float) -> None:
        self.world.data.qvel[:3] += to_mujoco(WAYS[way]) * speed_m_s
        mujoco.mj_forward(self.world.model, self.world.data)


def check_stands(tick: Tick) -> None:
    state = tick.state
    assert tick.stance.released and state.on_ground and Limit.LIMIT_GROUND_IDLE in tick.status.limits
    assert lean_of(state) <= GATE["max_lean_rad"]


@pytest.mark.parametrize("shove", GATE["shoves"], ids=lambda s: f"{s['way']} {s['speed_m_s']} centre {-s['centre_back_m']}")
def test_a_shoved_suit_stands_or_falls_and_switches_off(shove):
    stander = Stander(shove["centre_back_m"])
    check_stands(stander.stood[-1])
    stander.shove(shove["way"], shove["speed_m_s"])
    ticks = stander.silent(GATE["after_s"])
    if shove["stands"]:
        assert not any(map(fallen, ticks))
        check_stands(ticks[-1])
    else:
        check_stopped(ticks)
        assert not any(t.stance.released for t in ticks[[fallen(t) for t in ticks].index(True):])


def test_it_stands_still_once_it_has_settled():
    stander = Stander(late=False)
    end = stander.silent(GATE["after_s"])[-1]
    check_stands(end)
    assert np.linalg.norm(end.state.velocity_mps) < GATE["rest_speed_m_s"]
    assert abs(lean_of(end.state) - ENVELOPE["balance_target_lean_rad"]) < 0.1 * ENVELOPE["balance_target_lean_rad"]


def test_the_lock_opens_without_a_jerk():
    """The torque the ankle's drive makes never jumps from one tick to the next by more than the handover's share of it."""
    stander, made = Stander(late=False), []
    stander.place(GATE["sink_m_s"], gap_m=GATE["gap_m"])
    servos = list(stander.world.ankles.target)
    for _ in range(round(GATE["settle_s"] / stander.world.control_dt_s)):
        made.append((stander.loop.tick(None).stance.released, stander.world.data.actuator_force[servos].copy()))
    opened = [now for (before, _), (now, _) in zip(made, made[1:])].index(True)
    step = np.abs(made[opened + 1][1] - made[opened][1]).max()
    assert step <= max(1.0, np.abs(made[opened][1]).max()) * 0.3


@pytest.mark.parametrize("angle", TIPPED["leans_rad"])
@pytest.mark.parametrize("piloted", [False, True], ids=["silent", "piloted"])
def test_a_tipped_landing_falls_or_stands_and_never_skips(piloted, angle):
    """H-43, falling over chosen over skipping: with the brain silent, the suit used to hop along on one edge at up to 8 m/s."""
    lander = Lander()
    lander.place(GATE["sink_m_s"], gap_m=GATE["gap_m"], lean=lean("back", angle))
    pilot = Pilot(SPEC, ENVELOPE, PILOT)
    pilot.start(lander.world.state())
    pilot.set_goal(GoalRequest(GoalKind.LAND), lander.world.state())
    ticks, dt = [], lander.world.control_dt_s
    for _ in range(round((TIPPED["pilot_s"] if piloted else 2.0 * TIPPED["max_latch_s"]) / dt)):
        ticks.append(lander.loop.tick(pilot.thrust(lander.world.state(), dt) if piloted else None))
        pilot.observe(ticks[-1].status)
    assert max(t.state.floor_gap_m for t in ticks) <= TIPPED["max_hop_m" if piloted else "max_rise_m"]
    if piloted:
        assert not any(map(fallen, ticks)) and lean_of(ticks[-1].state) <= GATE["max_lean_rad"]
    else:
        down = [t.state.on_ground for t in ticks].index(True)
        assert ([fallen(t) for t in ticks].index(True) - down) * dt <= TIPPED["max_latch_s"]
        check_stopped(ticks)


def test_a_contact_sensor_stuck_on_at_20_m_changes_nothing_until_the_floor():
    """The failsafe descent flies as if it were sound, no tick idles, and the ankles stay locked."""
    stuck, bounds = SuitWorld(SPEC), GATE["stuck_contact"]
    stuck.reset([0.0, bounds["altitude_m"], 0.0])
    loop, sound = LiveLoop(stuck, arm_live(stuck, ENVELOPE)), stuck.state
    stuck.state = lambda: replace(sound(), on_ground=True)
    sink = 0.0
    while sound().position_m[1] > bounds["sound_below_m"]:
        tick = loop.tick(None)
        assert Limit.LIMIT_GROUND_IDLE not in tick.status.limits and not tick.stance.released
        assert loop.ticks < 60.0 / stuck.control_dt_s
    while not sound().on_ground:
        sink = -float(sound().velocity_mps[1])
        loop.tick(None)
    assert 0.0 < sink <= bounds["max_sink_m_s"]


def climbs_in_s(idle_s: float) -> float:
    """Landed by the pilot, idled this long, then told to climb: how long until it is there. The ankles lock before it leaves."""
    lander, bounds = Lander(), GATE["retakeoff"]
    lander.place(GATE["sink_m_s"], gap_m=GATE["gap_m"])
    pilot, dt = Pilot(SPEC, ENVELOPE, PILOT), lander.world.control_dt_s
    pilot.start(lander.world.state())
    pilot.set_goal(GoalRequest(GoalKind.LAND), lander.world.state())

    def tick() -> Tick:
        done = lander.loop.tick(pilot.thrust(lander.world.state(), dt), pilot.heading(dt))
        pilot.observe(done.status)
        return done

    landed = [tick() for _ in range(round(idle_s / dt))]
    check_stands(landed[-1])
    pilot.set_goal(GoalRequest(GoalKind.HOVER, altitude_m=bounds["altitude_m"]), lander.world.state())
    for n in range(round(2.0 * bounds["within_s"] / dt)):
        before, done = lander.world.state(), tick()
        assert before.on_ground or not done.stance.released
        if done.state.position_m[1] >= 0.9 * bounds["altitude_m"]:
            assert done.stance.trim_m == 0.0
            return n * dt
    raise AssertionError("never climbed")


def test_a_landed_suit_takes_off_again_and_waiting_does_not_slow_it():
    bounds = GATE["retakeoff"]
    soon, late = climbs_in_s(2.0), climbs_in_s(bounds["idle_s"])
    print(f"climb after 2 s landed {soon:.2f} s, after {bounds['idle_s']:.0f} s {late:.2f} s")
    assert late <= bounds["within_s"] and abs(late - soon) <= bounds["max_later_s"]


def test_without_power_the_ankles_lock_where_they_are():
    stander = Stander(late=False)
    stander.shove("back", 0.2)
    stander.silent(0.3)
    ankles, data = stander.world.ankles, stander.world.data
    angle = float(data.joint("boot_l_x").qpos[0])
    stander.world.stand(None)
    assert not ankles.released and all(target == pytest.approx(angle, abs=1e-3) for target in ankles.target.values())
    model, hold = stander.world.model, next(row for row in SPEC["skeleton"]["segments"] if row["name"] == "boot_l")["hold"]
    for servo in ankles.target:
        assert model.actuator_gainprm[servo, 0] == hold["stiffness_nm_per_rad"]
        assert list(model.actuator_forcerange[servo]) == [-hold["max_torque_nm"], hold["max_torque_nm"]]


def test_a_reset_gives_back_the_model_as_it_was_built():
    stander, fresh = Stander(late=False), build_model(SPEC)
    assert stander.world.ankles.released
    stander.world.reset([0.0, 0.0, 0.0])
    for name in ("actuator_gainprm", "actuator_biasprm", "actuator_forcerange"):
        assert np.array_equal(getattr(stander.world.model, name), getattr(fresh, name))


def test_two_flights_are_the_same_flight():
    paths = [np.array([t.state.attitude for t in Stander().silent(1.0)]) for _ in range(2)]
    assert np.array_equal(*paths)


def test_the_feet_come_from_the_spec_and_bad_ones_do_not_arm():
    world = SuitWorld(SPEC)
    world.reset([0.0, 0.0, 0.0])
    limiter, params = arm_live(world, ENVELOPE), world.stance_params()
    feet, ankle = limiter.vehicle, next(joint["at"] for joint in SPEC["skeleton"]["joints"] if joint["name"] == "ankle_l")
    row = next(row for row in SPEC["skeleton"]["segments"] if row["name"] == "boot_l")
    (width, _, length), (x, _, z) = row["box_m"]["size"], row["box_m"]["centre"]
    assert feet["sole_toe_m"] == pytest.approx(z + length / 2.0 - ankle[2]) and feet["sole_heel_m"] == pytest.approx(length / 2.0 - z + ankle[2])
    assert feet["sole_side_m"] == pytest.approx(x + width / 2.0) and params["max_torque_nm"] == row["drive"]["max_torque_nm"]
    with pytest.raises(EnvelopeError, match="StanceParams.max_torque_nm"):
        StanceBalance(limiter, {**params, "max_torque_nm": 0.0}, world.control_dt_s)
    assert SuitWorld(SPEC, build_model(SPEC, locked=True)).stance_params() is None
