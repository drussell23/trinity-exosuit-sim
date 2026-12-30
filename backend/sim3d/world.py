"""
world.py -- one suit in a headless MuJoCo world, in this repo's Y-up frame.

No window, no renderer: tests, sweeps and parallel training rollouts each own a
SuitWorld. Inputs and outputs are Y-up (frames.py converts at this boundary).
Thrust is held for a control tick while MuJoCo takes its physics steps; lift
and drag are recomputed every physics step from the current velocity, with the
same aerodynamic model the point-mass simulation uses. step() has no attitude
control, so there both act at the whole body's centre of mass and neither turns
the suit: MuJoCo applies a body's force at that body's own centre of mass, so
the root carries the force plus the torque that moves it there.

Step 4b (docs/specs/step4_mujoco_flight.md §5.1): step_thrusters() flies the limiter's
applied setpoints through the four thrusters instead (actuators.ThrusterPlant: lag,
gimbal, force at each exit), and live_thrusters() / composite_inertia() read back
the levers, axes, measured thrust and inertia the LIVE limiter needs. There the
air (`wind`, reset() stills it) also drags on the suit as a bluff body, and the
whole aerodynamic force acts at the centre of pressure, from that point's own
speed through the air (§7.2).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Optional, Sequence

import mujoco
import numpy as np

from ..aerodynamics.environmental_effects.atmospheric_density import density_at_altitude
from ..aerodynamics.flight_models.aerodynamic_forces import aerodynamic_forces
from ..safety.allocator import SLOTS, thruster_state, thrusters
from .actuators import AS_RATED, Imperfections, ThrusterPlant
from .ankles import Ankles
from .bluff_body import BluffBody
from .frames import from_mujoco, quaternion_from_mujoco, quaternion_to_mujoco, to_mujoco
from .. import skeleton
from .model import FLOOR_GEOM, SUIT_BODY, SUIT_CONTACT, build_model, ground_site
from .wind import Wind, still

FROM_MUJOCO = np.column_stack([from_mujoco(e) for e in np.eye(3)])   # Y-up = FROM_MUJOCO @ MuJoCo

UPRIGHT = (1.0, 0.0, 0.0, 0.0)


@dataclass(frozen=True)
class BodyState:
    """The suit's state, Y-up: position of the sole's centre, its velocity, attitude, body rates."""

    time_s: float
    position_m: np.ndarray
    velocity_mps: np.ndarray
    attitude: np.ndarray            # body to world, (w, x, y, z)
    angular_velocity_rps: np.ndarray
    on_ground: bool
    floor_gap_m: float              # nearest suit geom to the floor along its normal; negative: pressed into it

    def as_array(self) -> np.ndarray:
        """[x, y, z, vx, vy, vz], the point-mass state layout."""
        return np.concatenate([self.position_m, self.velocity_mps])


class SuitWorld:
    def __init__(self, spec: Mapping[str, Any], model: Optional[mujoco.MjModel] = None, *,
                 ideal_actuators: bool = False, aerodynamics: bool = True,
                 imperfections: Imperfections = AS_RATED):
        """`aerodynamics` False leaves lift and drag out (the locked parity gate's rigid body has none);
        `imperfections` are the thrusters' own: noise on what live_thrusters reports, never on what they make, and a true
        lag off its rating."""
        self.spec = spec
        self.aerodynamics = aerodynamics
        self.model = model if model is not None else build_model(spec)
        self.data = mujoco.MjData(self.model)
        self.body_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, SUIT_BODY)
        self._floor = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, FLOOR_GEOM)
        self._ground = [mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, ground_site(joint))
                        for joint, _ in skeleton.ground_points(spec)]
        self._colliders = self._suit_colliders()
        self.physics_steps = round(spec["simulation_3d"]["control_dt_s"] / self.model.opt.timestep)
        self.control_dt_s = self.physics_steps * self.model.opt.timestep
        self.thrusters = ThrusterPlant(self.model, spec, ideal_actuators, imperfections)
        self.wind: Wind = still
        self.bluff_body = BluffBody(spec["aerodynamics"]["bluff_body"])
        self._suit_origin = self._rest_origin()
        self._servos = {self.model.actuator(a).name: a for a in range(self.model.nu)
                        if self.model.actuator_trntype[a] == mujoco.mjtTrn.mjTRN_JOINT}
        self._pose = np.zeros(self.model.nu)      # where the servos point at the tick's end (rad), by actuator
        self.ankles = Ankles(self.model, spec)

    def reset(self, position_m: Sequence[float], velocity_mps: Sequence[float] = (0.0, 0.0, 0.0),
              attitude: Sequence[float] = UPRIGHT) -> BodyState:
        """At rest pose, with the ground point (the soles' midpoint) at `position_m`."""
        self._to_rest(attitude)
        self.data.qpos[:3] = to_mujoco(position_m) - self._point()[0]
        self.data.qvel[:3] = to_mujoco(velocity_mps)
        mujoco.mj_forward(self.model, self.data)
        self.thrusters.reset(self.data, np.zeros((len(SLOTS), 3)))   # an earlier flight's thrust does not carry over
        return self.state()

    def reset_centre(self, centre_m: Sequence[float], velocity_mps: Sequence[float], attitude: Sequence[float],
                     body_rates: Sequence[float], made_world: Optional[Sequence[Sequence[float]]] = None) -> BodyState:
        """At rest pose with the whole body's centre of mass at `centre_m`, moving at `velocity_mps`, turning at
        `body_rates`, each thruster already making `made_world` (world, Y-up): the reference plant's state."""
        self._to_rest(attitude)
        offset = self.data.subtree_com[self.body_id] - self.data.xpos[self.body_id]
        self.data.qpos[:3] = to_mujoco(centre_m) - offset
        self.data.qvel[3:6] = to_mujoco(body_rates)
        turning = self.data.xmat[self.body_id].reshape(3, 3) @ self.data.qvel[3:6]
        self.data.qvel[:3] = to_mujoco(velocity_mps) - np.cross(turning, offset)
        mujoco.mj_forward(self.model, self.data)
        self.thrusters.reset(self.data, made_world if made_world is not None else np.zeros((len(SLOTS), 3)))
        return self.state()

    def _to_rest(self, attitude: Sequence[float]) -> None:
        """Every hinge at 0, nothing moving, still air, the root turned to `attitude`."""
        mujoco.mj_resetData(self.model, self.data)
        self._pose[:], self.wind = 0.0, still
        self.ankles.lock()
        self.data.qpos[3:7] = quaternion_to_mujoco(attitude)
        mujoco.mj_forward(self.model, self.data)

    def _rest_origin(self) -> np.ndarray:
        """The suit frame's origin in the root body's frame (MuJoCo axes; the two are parallel): from a ground site,
        whose place the spec gives, since the locked model's root sits elsewhere than the articulated one's."""
        rest = mujoco.MjData(self.model)
        mujoco.mj_forward(self.model, rest)
        joint, _ = skeleton.ground_points(self.spec)[0]
        return rest.site_xpos[self._ground[0]] - to_mujoco(skeleton.joints(self.spec)[joint]) - rest.xpos[self.body_id]

    def _point(self) -> tuple[np.ndarray, np.ndarray]:
        """The ground point's position and velocity (MuJoCo frame): the mean of the ground sites'."""
        velocity = np.zeros(6)
        speeds = []
        for site in self._ground:
            mujoco.mj_objectVelocity(self.model, self.data, mujoco.mjtObj.mjOBJ_SITE, site, velocity, 0)
            speeds.append(velocity[3:].copy())
        return self.data.site_xpos[self._ground].mean(axis=0), np.mean(speeds, axis=0)

    def state(self) -> BodyState:
        """The suit's state: its ground point (skeleton.ground_points) and the torso's attitude and rates."""
        d = self.data
        position, velocity = self._point()
        return BodyState(float(d.time), from_mujoco(position), from_mujoco(velocity),
                         quaternion_from_mujoco(d.qpos[3:7]), from_mujoco(d.qvel[3:6]), self._touching(),
                         self._floor_gap())

    def step(self, thrust_n: Sequence[float]) -> BodyState:
        """Hold this thrust (world frame, N) for one control tick."""
        thrust = np.asarray(thrust_n, float)
        for _ in range(self.physics_steps):
            self._push(to_mujoco(thrust + self._aerodynamics()))
            mujoco.mj_step(self.model, self.data)
        mujoco.mj_forward(self.model, self.data)  # contacts for the state just reached
        return self.state()

    def pose(self, targets: Mapping[str, float]) -> None:
        """Where the pilot's hinge servos point at the end of the next tick (rad, by joint; the rest at 0). The ankles are
        the suit's own (stand())."""
        self._pose[:] = 0.0
        for joint, angle in targets.items():
            self._pose[self._servos[joint]] = angle

    def weighed_centre(self) -> np.ndarray:
        """The centre of mass where the suit takes it to be, world, Y-up."""
        return self.centre_of_mass()

    def weighed_velocity(self) -> np.ndarray:
        """That point's velocity, world, Y-up, limbs and all."""
        mujoco.mj_subtreeVel(self.model, self.data)
        return from_mujoco(self.data.subtree_linvel[self.body_id])

    def stance_params(self) -> Optional[dict[str, float]]:
        """What the standing balance is armed with; None where there are no ankles to drive."""
        return self.ankles.params(self.ankles.rest_centre_ahead_m()) if self.ankles.fitted else None

    def stance(self) -> Any:
        """The ankles and the weighed centre as measured now (StanceState, world, Y-up)."""
        return self.ankles.measured(self.data, self.weighed_centre(), self.weighed_velocity())

    def stand(self, told: Optional[Any]) -> None:
        """The balance's command for the next tick; None is no power: locked where they are."""
        self.ankles.command(self.data, told)

    def hinge_angles(self) -> dict[str, float]:
        """Every hinge's angle now (rad), by joint."""
        return {joint: float(self.data.joint(joint).qpos[0]) for joint in self._servos}

    def step_thrusters(self, applied: Any, fault_mask: int = 0) -> BodyState:
        """Fly the limiter's applied setpoints (a ThrusterSetpoints struct) for one control tick through the
        thrusters and the air (_airflow), the cut-off valve of every slot in `fault_mask` closed."""
        self.thrusters.shut = frozenset(i for i in range(len(SLOTS)) if fault_mask >> i & 1)
        self.thrusters.command(self.data, [(getattr(applied, n).thrust_n, _xyz(getattr(applied, n).direction))
                                           for n in SLOTS])
        servos = list(self._servos.values())
        for actuator, target in self.ankles.target.items():
            self._pose[actuator] = target
        start = self.data.ctrl[servos].copy()    # the servos' targets move evenly over the tick, not in one jump
        for k in range(self.physics_steps):
            self.data.ctrl[servos] = start + (self._pose[servos] - start) * ((k + 1) / self.physics_steps)
            self.thrusters.substep(self.data, self.model.opt.timestep)
            self._push(*self._airflow())
            mujoco.mj_step(self.model, self.data)
        mujoco.mj_forward(self.model, self.data)
        return self.state()

    def centre_of_mass(self) -> np.ndarray:
        """The whole suit's centre of mass, world, Y-up."""
        return from_mujoco(self.data.subtree_com[self.body_id])

    def centre_velocity(self) -> np.ndarray:
        """The whole suit's centre-of-mass velocity, world, Y-up (rigid: the locked model's)."""
        d = self.data
        turning = d.xmat[self.body_id].reshape(3, 3) @ d.qvel[3:6]
        return from_mujoco(d.qvel[:3] + np.cross(turning, d.subtree_com[self.body_id] - d.xpos[self.body_id]))

    def composite_inertia(self) -> np.ndarray:
        """The whole suit's inertia about its centre of mass, world frame, Y-up (3x3)."""
        return composite_inertia(self.model, self.data, self.body_id)

    def live_thrusters(self, failed: frozenset = frozenset()) -> Any:
        """The LIVE limiter's thruster telemetry (Thrusters struct, world, Y-up): levers from the centre of mass,
        neutral axes (each site's z), the spec's ratings, what each one's sensor says it makes, and health."""
        centre, made = self.data.subtree_com[self.body_id], self.thrusters.reported_world(self.data)
        states = []
        for i, (site, rating) in enumerate(zip(self.thrusters.sites, self.thrusters.ratings)):
            states.append(thruster_state(
                from_mujoco(self.data.site_xpos[site] - centre), from_mujoco(self.data.site_xmat[site].reshape(3, 3)[:, 2]),
                cone_half_angle_rad=rating.cone_half_angle_rad, max_thrust_n=rating.max_thrust_n,
                min_thrust_n=rating.min_thrust_n, max_thrust_slew_n_per_s=rating.max_thrust_slew_n_per_s,
                gimbal_rate_rad_s=rating.gimbal_rate_rad_s, time_constant_s=0.0 if self.thrusters.ideal else rating.thrust_time_constant_s,
                healthy=SLOTS[i] not in failed, measured_thrust_n=made[i]))
        return thrusters(states)

    def thrust_torque(self) -> np.ndarray:
        """Σ (p_i - c) x f_i of what the thrusters make now, about the whole-body CoM, world, Y-up; the
        air's own torque is not in it."""
        centre, made = self.data.subtree_com[self.body_id], self.thrusters.measured_world(self.data)
        return sum((np.cross(from_mujoco(self.data.site_xpos[s] - centre), f) for s, f in zip(self.thrusters.sites, made)),
                   np.zeros(3))

    def air_torque(self) -> np.ndarray:
        """The air's torque about the whole-body CoM now (its force through the centre of pressure), world, Y-up."""
        force, at = self._airflow()
        if at is None:
            return np.zeros(3)
        return np.cross(from_mujoco(at - self.data.subtree_com[self.body_id]), from_mujoco(force))

    def _push(self, force: np.ndarray, point: Optional[np.ndarray] = None) -> None:
        """`force` through `point` (MuJoCo frame, world; the whole body's centre of mass if None), applied on the root."""
        at = self.data.subtree_com[self.body_id] if point is None else point
        lever = at - self.data.xipos[self.body_id]
        self.data.xfrc_applied[self.body_id, :3] = force
        self.data.xfrc_applied[self.body_id, 3:] = np.cross(lever, force)

    def _aerodynamics(self) -> np.ndarray:
        if not self.aerodynamics:
            return np.zeros(3)
        position, velocity = self._point()
        return self._wing(from_mujoco(velocity), float(position[2]))

    def point_velocity(self, suit_m: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """A point fixed on the torso, given in the suit frame: where it is and how it moves (MuJoCo frame, world)."""
        d, motion = self.data, np.zeros(6)
        lever = d.xmat[self.body_id].reshape(3, 3) @ (self._suit_origin + to_mujoco(suit_m))
        mujoco.mj_objectVelocity(self.model, d, mujoco.mjtObj.mjOBJ_XBODY, self.body_id, motion, 0)
        return d.xpos[self.body_id] + lever, motion[3:] + np.cross(motion[:3], lever)

    def _airflow(self) -> tuple[np.ndarray, Optional[np.ndarray]]:
        """What the air does to the suit now: a force and the centre of pressure it acts at (MuJoCo frame, world). The
        flow's direction is the middle of the suit's; the force is of the centre of pressure's own airspeed."""
        if not self.aerodynamics:
            return np.zeros(3), None
        wind = to_mujoco(self.wind(float(self.data.time)))
        flow = self.data.xmat[self.body_id].reshape(3, 3).T @ (self.point_velocity(self.bluff_body.middle_m)[1] - wind)
        speed = float(np.linalg.norm(flow))
        if speed == 0.0:
            return np.zeros(3), None
        along = from_mujoco(flow / speed)
        centre, velocity = self.point_velocity(self.bluff_body.centre_m(along))
        airspeed, altitude = from_mujoco(velocity - wind), float(self._point()[0][2])
        drag = self.bluff_body.drag_n(airspeed, along, density_at_altitude(max(0.0, altitude)))
        return to_mujoco(self._wing(airspeed, altitude) + drag), centre

    def _wing(self, velocity: np.ndarray, altitude: float) -> np.ndarray:
        """Lift plus drag of the wing model, at this velocity through the air (world, Y-up)."""
        aero = self.spec["aerodynamics"]
        lift, drag = aerodynamic_forces(velocity, 0.0, altitude, aero["wing_area_m2"], aero["Cl0"],
                                        aero["Cld_alpha"], aero["Cd0"], aero["k"])
        return lift + drag

    def _suit_colliders(self) -> list[int]:
        """The suit's collision geoms (model.SUIT_CONTACT), each a capsule or a box: _floor_gap has their exact
        lowest point. Any other shape is refused rather than measured approximately."""
        m = self.model
        found = [g for g in range(m.ngeom) if g != self._floor and int(m.geom_contype[g]) == SUIT_CONTACT["contype"]
                 and int(m.geom_conaffinity[g]) == SUIT_CONTACT["conaffinity"]]
        shapes = {int(mujoco.mjtGeom.mjGEOM_CAPSULE), int(mujoco.mjtGeom.mjGEOM_BOX)}
        other = [g for g in found if int(m.geom_type[g]) not in shapes]
        if other or not found:
            raise ValueError(f"suit collision geoms must be capsules or boxes; refused geoms {other or 'none found'}")
        return found

    def _floor_gap(self) -> float:
        """The nearest suit geom's distance to the floor plane along its normal (negative: pressed in): a capsule's
        lowest point is its centre less |axis·n| of its half-length and its radius, a box's its centre less
        Σ|axis_i·n| of its half-sizes."""
        d, m = self.data, self.model
        normal = d.geom_xmat[self._floor].reshape(3, 3)[:, 2]
        floor = float(d.geom_xpos[self._floor] @ normal)
        lows = []
        for g in self._colliders:
            reach = np.abs(normal @ d.geom_xmat[g].reshape(3, 3))
            size = m.geom_size[g]
            extent = reach[2] * size[1] + size[0] if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_CAPSULE else reach @ size
            lows.append(float(d.geom_xpos[g] @ normal) - extent)
        return min(lows) - floor

    def _touching(self) -> bool:
        """Any suit geom on the floor (suit geoms touch nothing else, model.SUIT_CONTACT)."""
        return any(self._floor in (int(c.geom1), int(c.geom2)) for c in self.data.contact[:self.data.ncon])


def _xyz(v: Any) -> tuple[float, float, float]:
    return (float(v.x), float(v.y), float(v.z))


def composite_inertia(model: mujoco.MjModel, data: mujoco.MjData, root: int) -> np.ndarray:
    """The inertia of every body under `root` about their centre of mass, world frame, Y-up (3x3): each body's
    own inertia turned into the world plus its mass at its offset (parallel axes)."""
    centre, total = data.subtree_com[root], np.zeros((3, 3))
    for b in range(model.nbody):
        if int(model.body_rootid[b]) != root:
            continue
        r, frame = data.xipos[b] - centre, data.ximat[b].reshape(3, 3)
        total += frame @ np.diag(model.body_inertia[b]) @ frame.T + model.body_mass[b] * (r @ r * np.eye(3) - np.outer(r, r))
    return FROM_MUJOCO @ total @ FROM_MUJOCO.T
