"""
loop.py -- the 3D closed loop: brain -> compiled safety limiter -> MuJoCo, once per control tick.

arm() checks parity before the limiter exists, so a drifted model never flies.
Each Tick keeps what the brain asked for next to what the limiter applied, so
training code can see how far a policy pushed against the envelope.

Step 4b (docs/specs/step4_mujoco_flight.md §5.1): LiveLoop flies the LIVE limiter through
the four thrusters of any LiveBody (the MuJoCo world, or the native reference plant for
the locked parity gate): levers, axes, measured thrust and inertia come from the body
every tick, and the applied setpoints go back to its thrusters.
"""
from __future__ import annotations

import dataclasses
from dataclasses import dataclass
from typing import Any, Callable, Mapping, Optional, Protocol, Union

import numpy as np

from ..safety.allocator import point_mass_thrusters, vector3
from ..safety.abi import STRUCTS
from ..safety.limiter import Geometry, SafetyLimiter, SafetyStatus, Telemetry, ThrusterEcho, suit_state
from ..safety.stance import StanceBalance
from .feedforward import LimbMovement, to_world
from .parity import check_parity, vehicle_params
from .world import BodyState, SuitWorld

NOMINAL = Telemetry(battery_soc=0.9, max_temp_c=40.0)

# brain(tick, time_s, state) -> thrust vector (world frame, N), or None to stay silent this tick
Brain = Callable[[int, float, BodyState], Optional[np.ndarray]]


@dataclass(frozen=True)
class Tick:
    state: BodyState                 # after the tick
    status: SafetyStatus             # what the limiter did
    requested_n: Optional[np.ndarray]  # what the brain asked for; None when it was silent
    stance: Optional[Any] = None     # what the ankles were told (StanceCommand); None: this body has none to drive

    @property
    def clamped_n(self) -> float:
        """How far the limiter moved the brain's request (0 when silent or passed), as the limiter measured it."""
        return self.status.clamped_thrust_delta_n


def arm(world: SuitWorld, envelope: Mapping[str, float], point_mass: Optional[Any] = None) -> SafetyLimiter:
    """A limiter for this world, after the parity check passes: point-mass geometry until step 4 gives the world
    live levers and actuators that apply the torque (docs/specs/step3_limiter_pipeline.md S2)."""
    check_parity(world.model, world.spec, envelope, point_mass)
    return SafetyLimiter(envelope, vehicle_params(world.model), point_mass_thrusters(world.spec), world.control_dt_s)


class ClosedLoop:
    def __init__(self, world: SuitWorld, limiter: SafetyLimiter, health: Telemetry = NOMINAL):
        self.world, self.body, self.limiter, self.health = world, world, limiter, health
        self.thrusters = ThrusterEcho(limiter.thrusters)  # MuJoCo applies the net force: each thruster made its share
        self.ticks, self._sequence = 0, 0

    def tick(self, wanted: Optional[np.ndarray]) -> Tick:
        state = self.world.state()
        self.ticks += 1
        now_s = self.ticks * self.world.control_dt_s
        command = None
        if wanted is not None:
            self._sequence += 1
            command = (self._sequence, np.asarray(wanted, float))
        status = self.limiter.evaluate(self._native_state(state, now_s), command, round(now_s * 1e9))
        self.thrusters.observe(status)
        return Tick(self.world.step(status.thrust_n), status, None if command is None else command[1])

    def _native_state(self, state: BodyState, now_s: float) -> Any:
        health = dataclasses.replace(self.health, attitude=tuple(state.attitude),
                                     angular_velocity_rps=tuple(state.angular_velocity_rps))
        return suit_state(state.as_array(), state.on_ground, health, now_s, self.thrusters.telemetry())


def fly(loop: Union[ClosedLoop, LiveLoop], brain: Brain, seconds: float) -> list[Tick]:
    """Run the loop for `seconds`, asking the brain once per control tick."""
    ticks = []
    for _ in range(round(seconds / loop.body.control_dt_s)):
        state = loop.body.state()
        ticks.append(loop.tick(brain(loop.ticks + 1, (loop.ticks + 1) * loop.body.control_dt_s, state)))
    return ticks


def land(loop: Union[ClosedLoop, LiveLoop], brain: Brain, limit_s: float, settle_s: float) -> list[Tick]:
    """Fly until the suit touches the floor (at most `limit_s`), then `settle_s` more on the floor. A landing is
    judged that long after its touchdown, not at a fixed clock time: a suit holding all but a few newtons of its
    weight in thrust rocks on its boots for a minute or more before it comes to rest."""
    ticks: list[Tick] = []
    while len(ticks) * loop.body.control_dt_s < limit_s and not (ticks and ticks[-1].state.on_ground):
        ticks += fly(loop, brain, loop.body.control_dt_s)
    return ticks + fly(loop, brain, settle_s)


class LiveBody(Protocol):
    """What LiveLoop flies: SuitWorld, or reference_plant.PlantBody."""

    control_dt_s: float

    def state(self) -> BodyState: ...
    def live_thrusters(self, failed: frozenset = frozenset()) -> Any: ...
    def composite_inertia(self) -> np.ndarray: ...
    def step_thrusters(self, applied: Any, fault_mask: int = 0) -> BodyState: ...
    def pose(self, targets: Mapping[str, float]) -> None: ...   # only a body with hinges is given a movement
    def stance_params(self) -> Optional[Mapping[str, float]]: ...   # None: no ankles, and neither of the next two is called
    def stance(self) -> Any: ...
    def stand(self, told: Optional[Any]) -> None: ...


def live_limiter(body: LiveBody, envelope: Mapping[str, float], vehicle: Mapping[str, float]) -> SafetyLimiter:
    """A LIVE limiter armed with the body's thrusters as they stand (no parity check: arm_live() has it)."""
    return SafetyLimiter(envelope, vehicle, body.live_thrusters(), body.control_dt_s,
                         geometry=Geometry.THRUSTER_GEOMETRY_LIVE)


def arm_live(world: SuitWorld, envelope: Mapping[str, float]) -> SafetyLimiter:
    """The LIVE limiter for this world, after the parity check passes."""
    check_parity(world.model, world.spec, envelope)
    return live_limiter(world, envelope, vehicle_params(world.model))


def inertia_struct(j: np.ndarray) -> Any:
    return STRUCTS["Inertia"](xx=j[0, 0], yy=j[1, 1], zz=j[2, 2], xy=j[0, 1], xz=j[0, 2], yz=j[1, 2])


class LiveLoop:
    """The LIVE closed loop: the body's thruster telemetry and inertia in, the applied setpoints out. While the limbs
    move (move()), the torque their plan takes goes in as the feedforward, open loop (feedforward.py). A body with ankles to
    drive stands on them: the balance follows the limiter in the same tick (docs/specs/standing_balance.md)."""

    def __init__(self, body: LiveBody, limiter: SafetyLimiter, health: Telemetry = NOMINAL):
        self.body, self.limiter, self.health = body, limiter, health
        self.failed: frozenset = frozenset()   # slots whose health flag reads false (the limiter masks them)
        self.ticks, self._sequence = 0, 0
        self._movement: Optional[LimbMovement] = None
        feet = body.stance_params()
        self.balance = StanceBalance(limiter, feet, body.control_dt_s) if feet is not None else None
        self._began = 0

    def move(self, movement: LimbMovement) -> None:
        """Start this limb movement on the next tick; its last targets hold until another one."""
        self._movement, self._began = movement, self.ticks

    def tick(self, wanted: Optional[np.ndarray], heading_rad: float = 0.0) -> Tick:
        state = self.body.state()
        self.ticks += 1
        now_s = self.ticks * self.body.control_dt_s
        command = None
        if wanted is not None:
            self._sequence += 1
            command = (self._sequence, np.asarray(wanted, float), float(heading_rad))
        native, now_ns = self._native_state(state, now_s), round(now_s * 1e9)
        status, told = self.limiter.evaluate(native, command, now_ns), None
        if self.balance is not None:
            told = self.balance.step(native, status, self.body.stance(), now_ns)
            self.body.stand(told)
        if self._movement is not None:
            self.body.pose(self._movement.targets((self.ticks - self._began) * self.body.control_dt_s))
        return Tick(self.body.step_thrusters(status.applied, status.thruster_fault_mask), status,
                    None if command is None else command[1], told)

    def _native_state(self, state: BodyState, now_s: float) -> Any:
        health = dataclasses.replace(self.health, attitude=tuple(state.attitude),
                                     angular_velocity_rps=tuple(state.angular_velocity_rps))
        native = suit_state(state.as_array(), state.on_ground, health, now_s, self.body.live_thrusters(self.failed))
        native.inertia_kgm2 = inertia_struct(self.body.composite_inertia())
        if self._movement is not None:
            moving_s = (self.ticks - 1 - self._began) * self.body.control_dt_s   # as the tick starts
            native.limb_torque_feedforward_nm = vector3(to_world(state.attitude, self._movement.torque(moving_s)))
        return native
