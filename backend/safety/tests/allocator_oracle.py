"""
allocator_oracle.py -- an independent statement of the allocator's problems, solved by scipy.

N-120's thrusters come from the built MuJoCo model (sites, their z axes, the root subtree
centre of mass at the rest pose), never from the native fixture. Every constraint of
docs/specs/multi_thruster_flight.md §4 and §6 is written out here in numpy from the spec,
in world units (forces in N), and solved by HiGHS (the authority LPs) and SLSQP (the three
stage QPs) for the native results to be checked against (docs/specs/step2_allocator.md §7).
"""
from __future__ import annotations

import ctypes
import math
from dataclasses import dataclass, replace
from typing import Any, Mapping, Optional, Sequence

import mujoco
import numpy as np
from scipy.optimize import linprog, minimize, nnls

from backend import skeleton
from backend.safety import allocator as native
from backend.sim3d import frames
from backend.sim3d.model import build_model

UP = np.array([0.0, 1.0, 0.0])
BODY_AXES = {"roll": np.array([0.0, 0.0, 1.0]), "pitch": np.array([1.0, 0.0, 0.0]), "yaw": np.array([0.0, 1.0, 0.0])}
TARGETS = [("zero_torque", None, 0.0), ("roll_pos", "roll", 1.0), ("roll_neg", "roll", -1.0),
           ("pitch_pos", "pitch", 1.0), ("pitch_neg", "pitch", -1.0), ("yaw_pos", "yaw", 1.0),
           ("yaw_neg", "yaw", -1.0)]


@dataclass(frozen=True)
class Thruster:
    name: str
    lever: np.ndarray        # exit minus the centre of mass, world (Y up)
    axis: np.ndarray
    cone: float
    max_n: float
    min_n: float
    slew_n_per_s: float
    gimbal_rad_s: float
    tau_s: float
    healthy: bool = True


@dataclass(frozen=True)
class Plant:
    thrusters: tuple[Thruster, ...]  # slot order: boot_l, boot_r, palm_l, palm_r
    mass_kg: float
    com_m: np.ndarray


def built_plant(spec: Mapping[str, Any]) -> Plant:
    """N-120 at the rest pose of the built 3D model: levers about the root subtree's centre of mass."""
    model = build_model(spec)
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    root = next(b for b in range(model.nbody) if model.body_parentid[b] == 0 and b != 0)
    com = frames.from_mujoco(data.subtree_com[root])
    rows = {t.name: t for t in skeleton.thrusters(spec)}
    made = []
    for name in native.SLOTS:
        site = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, f"thruster_{name}")
        t = rows[name]
        made.append(Thruster(name, frames.from_mujoco(data.site_xpos[site]) - com,
                             frames.from_mujoco(data.site_xmat[site].reshape(3, 3)[:, 2]), t.cone_half_angle_rad,
                             t.max_thrust_n, t.min_thrust_n, t.max_thrust_slew_n_per_s, t.gimbal_rate_rad_s,
                             t.thrust_time_constant_s))
    return Plant(tuple(made), float(model.body_subtreemass[root]), com)


def offset_plant(plant: Plant, mass_kg: float, com_shift_m: Sequence[float]) -> Plant:
    """The same suit carrying `mass_kg` with its centre of mass moved by `com_shift_m` (levers shrink by it)."""
    shift = np.asarray(com_shift_m, dtype=float)
    return Plant(tuple(replace(t, lever=t.lever - shift) for t in plant.thrusters), mass_kg, plant.com_m + shift)


def masked(plant: Plant, mask: int) -> Plant:
    return replace(plant, thrusters=tuple(replace(t, healthy=t.healthy and not mask >> i & 1)
                                          for i, t in enumerate(plant.thrusters)))


# ---- the native structs from a plant ------------------------------------------------------------

def native_thrusters(plant: Plant) -> ctypes.Structure:
    return native.thrusters([native.thruster_state(t.lever, t.axis, cone_half_angle_rad=t.cone, max_thrust_n=t.max_n,
                                                   min_thrust_n=t.min_n, max_thrust_slew_n_per_s=t.slew_n_per_s,
                                                   gimbal_rate_rad_s=t.gimbal_rad_s, time_constant_s=t.tau_s,
                                                   healthy=t.healthy) for t in plant.thrusters])


def authority_request(plant: Plant, reserve_nm: float, attitude: Sequence[float] = (1.0, 0.0, 0.0, 0.0),
                      up: Sequence[float] = UP, mask: int = 0) -> ctypes.Structure:
    return native.STRUCTS["AuthorityRequest"](thrusters=native_thrusters(plant),
                                              attitude=native.STRUCTS["Quaternion"](*attitude), up=native.vector3(up),
                                              moment_reserve_nm=float(reserve_nm), mask=int(mask))


# ---- geometry, as the spec states it ------------------------------------------------------------

def tangent_basis(a: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """b1 = normalize(k x a), b2 = a x b1; k the world axis least aligned with a (ties x, y, z)."""
    k = np.eye(3)[int(np.argmin(np.abs(a)))]
    b1 = np.cross(k, a)
    b1 /= np.linalg.norm(b1)
    return b1, np.cross(a, b1)


def rotate(q: Sequence[float], v: np.ndarray) -> np.ndarray:
    w, x, y, z = q
    u = np.array([x, y, z])
    return v + 2.0 * np.cross(u, np.cross(u, v) + w * v)


def healthy(plant: Plant) -> list[Thruster]:
    return [t for t in plant.thrusters if t.healthy]


def cap_plane(t: Thruster, b1: np.ndarray, b2: np.ndarray, facets: int, f: int) -> tuple[np.ndarray, float]:
    """The umbrella cap plane over facet f, built from points: the apex T a and the facet's two rim
    vertices T (cos(theta) a + sin(theta) e) on the true sphere (independent of the native slope formula)."""
    half = math.pi / facets
    centre = 2.0 * math.pi * f / facets

    def rim(angle: float) -> np.ndarray:
        e = math.cos(angle) * b1 + math.sin(angle) * b2
        return t.max_n * (math.cos(t.cone) * t.axis + math.sin(t.cone) * e)

    apex = t.max_n * t.axis
    normal = np.cross(rim(centre - half) - apex, rim(centre + half) - apex)
    normal = normal if normal @ t.axis > 0.0 else -normal
    normal = normal / np.linalg.norm(normal)  # unit, as every other row, so the tolerances mean the same
    return normal, float(normal @ apex)


def base_rows(thrusters: Sequence[Thruster], facets: int) -> tuple[np.ndarray, np.ndarray]:
    """Inscribed cone facets, the umbrella cap (|f| <= T_max) and T_min, A f <= b in newtons."""
    n = 3 * len(thrusters)
    rows, rhs = [], []

    def add(k: int, row3: np.ndarray, bound: float) -> None:
        row = np.zeros(n)
        row[3 * k:3 * k + 3] = row3
        rows.append(row)
        rhs.append(bound)

    for k, t in enumerate(thrusters):
        b1, b2 = tangent_basis(t.axis)
        reach = math.tan(t.cone) * math.cos(math.pi / facets)
        for f in range(facets):
            angle = 2.0 * math.pi * f / facets
            add(k, math.cos(angle) * b1 + math.sin(angle) * b2 - reach * t.axis, 0.0)
            add(k, *cap_plane(t, b1, b2, facets, f))
        add(k, -t.axis, -t.min_n)
    return np.array(rows).reshape(-1, n), np.array(rhs)


def wrench_matrices(thrusters: Sequence[Thruster]) -> tuple[np.ndarray, np.ndarray]:
    """B_F (3 x n) and B_tau (3 x n): F = B_F f, tau = B_tau f about the centre of mass."""
    bf = np.hstack([np.eye(3) for _ in thrusters]) if thrusters else np.zeros((3, 0))
    bt = np.hstack([np.array([[0, -t.lever[2], t.lever[1]], [t.lever[2], 0, -t.lever[0]],
                              [-t.lever[1], t.lever[0], 0]]) for t in thrusters]) if thrusters else np.zeros((3, 0))
    return bf, bt


# ---- the authority LPs ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Interval:
    lower: float
    upper: float
    feasible: bool


def authority_lp(plant: Plant, facets: int, reserve_nm: float, target: Optional[str], sign: float,
                 attitude: Sequence[float] = (1.0, 0.0, 0.0, 0.0), up: np.ndarray = UP) -> Interval:
    """HiGHS: the attainable vertical force with no horizontal force and torque r s about the CoM."""
    ts = healthy(plant)
    torque = np.zeros(3) if target is None else rotate(attitude, BODY_AXES[target]) * sign * reserve_nm
    if not ts:  # no thrusters: only the zero wrench, which meets a zero torque target alone
        return Interval(0.0, 0.0, bool(np.allclose(torque, 0.0)))
    a_ub, b_ub = base_rows(ts, facets)
    bf, bt = wrench_matrices(ts)
    b1, b2 = tangent_basis(np.asarray(up))
    a_eq = np.vstack([b1 @ bf, b2 @ bf, bt])
    b_eq = np.concatenate([[0.0, 0.0], torque])
    c = np.asarray(up) @ bf
    solve = lambda sense: linprog(sense * c, A_ub=a_ub, b_ub=b_ub, A_eq=a_eq, b_eq=b_eq, bounds=(None, None),
                                  method="highs")
    high, low = solve(-1.0), solve(1.0)
    if high.status != 0 or low.status != 0:
        return Interval(0.0, 0.0, False)
    return Interval(float(c @ low.x), float(c @ high.x), True)


def c5_bound(plant: Plant, epsilon: float) -> float:
    """C5: how far below the LP's optimum the regularized solve may read, in newtons."""
    ts = healthy(plant)  # the umbrella cap keeps each |u_i| <= 1, so |u|^2 <= the healthy count
    return 0.5 * epsilon * len(ts) * math.sqrt(sum(t.max_n ** 2 for t in ts))


def verdict(intervals: Mapping[str, Interval], weight_n: float) -> str:
    """§7: fly iff every target is feasible and max L_s <= W <= A_v."""
    if not all(i.feasible for i in intervals.values()):
        return "land now"
    a_v = min(i.upper for i in intervals.values())
    floor = max(i.lower for i in intervals.values())
    return "fly" if floor <= weight_n <= a_v else "land now"


def max_moment(plant: Plant, facets: int, weight_n: float, axis: str, sign: float) -> float:
    """§7's table: the largest signed moment about a body axis while holding exactly the weight, the other
    two moments zero and no horizontal force (HiGHS)."""
    ts = healthy(plant)
    a_ub, b_ub = base_rows(ts, facets)
    bf, bt = wrench_matrices(ts)
    others = [BODY_AXES[name] for name in BODY_AXES if name != axis]
    a_eq = np.vstack([bf[0], bf[2], bf[1], others[0] @ bt, others[1] @ bt])
    b_eq = np.array([0.0, 0.0, weight_n, 0.0, 0.0])
    result = linprog(-sign * (BODY_AXES[axis] @ bt), A_ub=a_ub, b_ub=b_ub, A_eq=a_eq, b_eq=b_eq,
                     bounds=(None, None), method="highs")
    return float(sign * (BODY_AXES[axis] @ bt) @ result.x) if result.status == 0 else float("nan")


# ---- the three stages ----------------------------------------------------------------------------

@dataclass(frozen=True)
class StageRequest:
    force_n: np.ndarray
    torque_nm: np.ndarray
    actual: Sequence[tuple[float, np.ndarray]]    # (thrust, unit direction) per slot
    previous: Sequence[tuple[float, np.ndarray]]
    attitude: Sequence[float] = (1.0, 0.0, 0.0, 0.0)
    up: tuple[float, float, float] = (0.0, 1.0, 0.0)
    mask: int = 0
    lift_limit_n: Optional[float] = None          # on the floor: no stage makes more lift than this


def slew_rows(plant: Plant, request: StageRequest, settings: Mapping[str, Any], dt: float) -> tuple[np.ndarray, np.ndarray]:
    """Lock 1, in newtons: the setpoint within its window of the actual thrust (one tick of slew over the share the lag
    lets through), and across it inside the square cone one tick of gimbal turn reaches, its apex slew_thrust_floor_n behind zero."""
    slots = [i for i, t in enumerate(plant.thrusters) if t.healthy]
    n = 3 * len(slots)
    rows, rhs = [], []
    for k, i in enumerate(slots):
        t = plant.thrusters[i]
        thrust, d = request.actual[i]
        made_share = 1.0 - math.exp(-dt / t.tau_s) if t.tau_s > 0.0 else 1.0
        window = t.slew_n_per_s * dt / made_share
        slope = math.tan(t.gimbal_rad_s * dt) / math.sqrt(2.0)
        reach, apex = slope * np.asarray(d), slope * settings["slew_thrust_floor_n"]
        b1, b2 = tangent_basis(np.asarray(d))
        for vector, bound in ((d, thrust + window), (-np.asarray(d), -(thrust - window)), (b1 - reach, apex),
                              (-b1 - reach, apex), (b2 - reach, apex), (-b2 - reach, apex)):
            row = np.zeros(n)
            row[3 * k:3 * k + 3] = vector
            rows.append(row)
            rhs.append(bound)
    return np.array(rows).reshape(-1, n), np.array(rhs)


def least_force(t: Thruster, actual: tuple[float, np.ndarray], facets: int, dt: float) -> np.ndarray:
    """As little as one thruster can surely be told this tick (step5_thruster_faults.md §11), by angles: along its nozzle,
    turned toward its axis until it is on the circular cone the facets hold, with (thrust - window) left along the nozzle."""
    thrust, d = actual[0], np.asarray(actual[1])
    window = t.slew_n_per_s * dt / (1.0 - math.exp(-dt / t.tau_s) if t.tau_s > 0.0 else 1.0)
    held = math.acos(min(1.0, float(t.axis @ d)))
    angle = min(held, math.atan(math.tan(t.cone) * math.cos(math.pi / facets)))
    side = d - (t.axis @ d) * t.axis
    lean = side / np.linalg.norm(side) if np.linalg.norm(side) > 0.0 else np.zeros(3)
    direction = math.cos(angle) * t.axis + math.sin(angle) * lean
    return max(max(thrust - window, 0.0) / math.cos(held - angle), t.min_n / math.cos(angle)) * direction


def reachable_lift_limit(plant: Plant, request: StageRequest, settings: Mapping[str, Any], dt: float) -> float:
    up = np.asarray(request.up)
    least = sum(up @ least_force(t, a, settings["cone_facets"], dt)
                for t, a in zip(plant.thrusters, request.actual) if t.healthy)
    return max(request.lift_limit_n, least + settings["vertical_tolerance_n"])


@dataclass(frozen=True)
class StageProblem:
    hessian: np.ndarray
    gradient: np.ndarray
    a_ub: np.ndarray
    b_ub: np.ndarray


def _objective_rows(plant: Plant, request: StageRequest, settings: Mapping[str, Any], stage: int):
    ts = healthy(plant)
    bf, bt = wrench_matrices(ts)
    force_scale = math.sqrt(sum(t.max_n ** 2 for t in ts)) or 1.0
    lever_sum = sum(t.max_n * np.linalg.norm(t.lever) for t in ts)
    torque_scale = lever_sum if lever_sum > 1e-9 * force_scale else 1.0
    if stage == 0:
        w = settings["torque_weights"]  # roll (body z), pitch (body x), yaw (body y)
        pairs = [(w[1], "pitch"), (w[2], "yaw"), (w[0], "roll")]
        rows = [weight / torque_scale * (rotate(request.attitude, BODY_AXES[name]) @ bt) for weight, name in pairs]
        targets = [weight / torque_scale * (rotate(request.attitude, BODY_AXES[name]) @ request.torque_nm)
                   for weight, name in pairs]
    elif stage == 1:
        up = np.asarray(request.up)
        rows, targets = [up @ bf / force_scale], [up @ request.force_n / force_scale]
    else:
        b1, b2 = tangent_basis(np.asarray(request.up))
        rows = [b @ bf / force_scale for b in (b1, b2)]
        targets = [b @ request.force_n / force_scale for b in (b1, b2)]
    return np.array(rows), np.array(targets)


def pin_band(full: float, relative: float, floor: float, progress, unattained: bool) -> np.ndarray:
    """A stage pin (step 3 §12, decision 1): `full` where the earlier stage attained its target and moved by
    `full` or more; else at most `relative` of what it moved, never under `floor`. Elementwise."""
    moved = np.abs(np.asarray(progress, float))
    return np.where(np.logical_and(not unattained, moved >= full), full,
                    np.minimum(full, np.maximum(floor, relative * moved)))


def torque_band(settings: Mapping[str, Any], progress: np.ndarray, unattained: bool) -> np.ndarray:
    """Stages 2 and 3 on stage 1's torque, per world axis."""
    return pin_band(settings["torque_tolerance_nm"], settings["relative_torque_tolerance"],
                    settings["torque_pin_floor_nm"], progress, unattained)


def vertical_band(settings: Mapping[str, Any], progress: float, unattained: bool) -> float:
    """Stage 3 on stage 2's vertical force."""
    return float(pin_band(settings["vertical_tolerance_n"], settings["relative_vertical_tolerance"],
                          settings["vertical_pin_floor_n"], progress, unattained))


RANK_RELATIVE = 1e-9   # a singular value this far under the largest is no direction of the wrench map


def null_space_anchor(plant: Plant, previous: np.ndarray, settings: Mapping[str, Any], dt: float) -> np.ndarray:
    """Stage 1's anchor (step4_palm_push.md §2): `previous` (scaled) with the thrust that cancels out decayed by
    exp(-dt / tau). The null space is the wrench map's right singular vectors of no singular value: the native
    code gets it by Gram-Schmidt instead."""
    ts = healthy(plant)
    if not ts:
        return previous
    scale = np.repeat([t.max_n for t in ts], 3)
    bf, bt = wrench_matrices(ts)
    _, s, vt = np.linalg.svd(np.vstack([bf, bt]) * scale, full_matrices=True)
    null = vt[int(np.sum(s > RANK_RELATIVE * s[0])):]
    return previous - (1.0 - math.exp(-dt / settings["null_space_decay_s"])) * null.T @ (null @ previous)


def stage_problem(plant: Plant, request: StageRequest, settings: Mapping[str, Any], dt: float, stage: int,
                  pinned_torque: np.ndarray, pinned_force: np.ndarray,
                  anchor: Optional[np.ndarray] = None, band: Optional[np.ndarray] = None,
                  vertical: float = 0.0) -> StageProblem:
    """Stage `stage` in scaled variables v_k = f_k / T_max,k (C6), so the objective is the native one. The
    regularization pulls toward `anchor`, the stage before's point (None: stage 1, null_space_anchor); `band`
    is the torque pin per axis (torque_band) for stages 2 and 3, `vertical` stage 3's vertical pin (vertical_band)."""
    ts = healthy(plant)
    scale = np.repeat([t.max_n for t in ts], 3)
    rows, targets = _objective_rows(plant, request, settings, stage)
    rows = rows * scale
    a1, b1 = base_rows(ts, settings["cone_facets"])
    a2, b2 = slew_rows(plant, request, settings, dt)
    a_ub, b_ub = [a1 * scale, a2 * scale], [b1, b2]
    bf, bt = wrench_matrices(ts)
    if request.lift_limit_n is not None:
        a_ub += [((np.asarray(request.up) @ bf) * scale)[None, :]]
        b_ub += [[reachable_lift_limit(plant, request, settings, dt)]]
    if stage >= 1:
        a_ub += [bt * scale, -bt * scale]
        b_ub += [band + pinned_torque, band - pinned_torque]
    if stage == 2:
        up = np.asarray(request.up)
        v = (up @ bf) * scale
        a_ub += [v[None, :], -v[None, :]]
        b_ub += [[vertical + up @ pinned_force], [vertical - up @ pinned_force]]
    previous = np.concatenate([p[0] * np.asarray(p[1]) / t.max_n
                               for p, t in zip(request.previous, plant.thrusters) if t.healthy]) if ts else np.zeros(0)
    eps = settings["regularization"]
    pull = null_space_anchor(plant, previous, settings, dt) if anchor is None else np.asarray(anchor)
    hessian = rows.T @ rows + eps * np.eye(len(scale))
    gradient = -rows.T @ targets - eps * pull
    return StageProblem(hessian, gradient, np.vstack(a_ub), np.concatenate(b_ub))


STAGE_KKT_ACCEPT = 1e-10   # a stage point is accepted only at this KKT residual
REFINE_STEPS = 200


def solve_stage(problem: StageProblem, start: np.ndarray) -> Optional[np.ndarray]:
    """The stage QP's minimum, proven by its KKT residual: SLSQP for a feasible point near the optimum,
    then an exact primal active-set refinement from it (refine). SLSQP alone is not trusted: on a
    saturated stage, whose objective is nearly flat along the constraints, it stops at KKT ~1e-8 a few
    1e-4 N m from the minimum, which then moves the next stage's pins."""
    if problem.hessian.size == 0:
        return np.zeros(0)
    result = minimize(lambda x: 0.5 * x @ problem.hessian @ x + problem.gradient @ x, start,
                      jac=lambda x: problem.hessian @ x + problem.gradient, method="SLSQP",
                      constraints=[{"type": "ineq", "fun": lambda x: problem.b_ub - problem.a_ub @ x,
                                    "jac": lambda x: -problem.a_ub}],
                      options={"ftol": 1e-15, "maxiter": 2000})
    x = polish(problem, result.x)
    for feasible in (x, np.asarray(start, dtype=float)):  # the second only where SLSQP's active set misled the first
        if np.all(problem.a_ub @ feasible <= problem.b_ub + 1e-9):
            best = refine(problem, feasible)
            if kkt_residual(problem, best) <= STAGE_KKT_ACCEPT:
                return best
    return None


def working_point(problem: StageProblem, rows: list[int]) -> tuple[np.ndarray, np.ndarray]:
    """The minimum with `rows` held as equalities, and their multipliers (the KKT system, least squares)."""
    a, b = problem.a_ub[rows], problem.b_ub[rows]
    n, m = len(problem.gradient), len(rows)
    kkt = np.block([[problem.hessian, a.T], [a, np.zeros((m, m))]])
    solution = np.linalg.lstsq(kkt, np.concatenate([-problem.gradient, b]), rcond=None)[0]
    return solution[:n], solution[n:]


def refine(problem: StageProblem, x: np.ndarray) -> np.ndarray:
    """Primal active set from a feasible x (Nocedal & Wright, Algorithm 16.3): move to the working set's
    minimum, stopping at the first row it would cross (that row joins); at a working-set minimum, drop the
    most negative multiplier; stop when none is negative."""
    a, b = problem.a_ub, problem.b_ub
    rows = [int(i) for i in np.flatnonzero(b - a @ x <= 1e-9 * (1.0 + np.abs(b)))]
    for _ in range(REFINE_STEPS):
        target, multipliers = working_point(problem, rows)
        step = target - x
        rate = a @ step
        room = b - a @ x
        blocking = [i for i in range(len(b)) if i not in rows and rate[i] > 1e-15]
        alpha, join = 1.0, None
        for i in blocking:
            if max(room[i], 0.0) / rate[i] < alpha:
                alpha, join = max(room[i], 0.0) / rate[i], i
        x = x + alpha * step
        if join is not None:
            rows.append(join)
        elif len(rows) == 0 or multipliers.min() >= -1e-12:
            return x
        else:
            rows.pop(int(np.argmin(multipliers)))
    return x


def polish(problem: StageProblem, x: np.ndarray, active_tol: float = 1e-7) -> np.ndarray:
    """The exact minimum on SLSQP's active set (the KKT linear system, least squares for dependent rows);
    kept only when it is feasible and no worse, else SLSQP's point as it was."""
    slack = problem.b_ub - problem.a_ub @ x
    active = slack <= active_tol * (1.0 + np.abs(problem.b_ub))
    a, b = problem.a_ub[active], problem.b_ub[active]
    n, m = len(x), len(b)
    kkt = np.block([[problem.hessian, a.T], [a, np.zeros((m, m))]])
    solution = np.linalg.lstsq(kkt, np.concatenate([-problem.gradient, b]), rcond=None)[0]
    exact = solution[:n]
    if np.all(problem.a_ub @ exact <= problem.b_ub + 1e-12 * (1.0 + np.abs(problem.b_ub))) and \
            objective(problem, exact) <= objective(problem, x):
        return exact
    return x


def kkt_residual(problem: StageProblem, x: np.ndarray, active_tol: float = 1e-7) -> float:
    """|grad + A_active' lambda| with lambda >= 0 (NNLS), relative to |grad|: zero at an optimum."""
    grad = problem.hessian @ x + problem.gradient
    slack = problem.b_ub - problem.a_ub @ x
    active = problem.a_ub[slack <= active_tol * (1.0 + np.abs(problem.b_ub))]
    if active.size == 0:
        return float(np.linalg.norm(grad))
    _, residual = nnls(active.T, -grad)
    return float(residual / max(1.0, np.linalg.norm(grad)))


def objective(problem: StageProblem, x: np.ndarray) -> float:
    return float(0.5 * x @ problem.hessian @ x + problem.gradient @ x)


def scaled_vars(plant: Plant, setpoints: Sequence[tuple[float, np.ndarray]]) -> np.ndarray:
    return np.concatenate([s[0] * np.asarray(s[1]) / t.max_n
                           for s, t in zip(setpoints, plant.thrusters) if t.healthy]) if healthy(plant) else np.zeros(0)


def snap_allowance(plant: Plant, problem: StageProblem, x: np.ndarray, settings: Mapping[str, Any]) -> tuple[np.ndarray, float]:
    """How far each row, and the objective (convex: at most its slope at x times the move), may move because the allocator writes a force under direction_epsilon_n as zero thrust
    (allocator.cpp write_setpoints): nothing for a thruster that is making some."""
    rows, value, slope = np.zeros(len(problem.b_ub)), 0.0, problem.hessian @ x + problem.gradient
    for k, t in enumerate(healthy(plant)):
        if not np.any(x[3 * k:3 * k + 3]):
            snapped = settings["direction_epsilon_n"] / t.max_n
            rows += np.linalg.norm(problem.a_ub[:, 3 * k:3 * k + 3], axis=1) * snapped
            value += float(np.linalg.norm(slope[3 * k:3 * k + 3])) * snapped
    return rows, value


def stage_wrench(plant: Plant, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    ts = healthy(plant)
    bf, bt = wrench_matrices(ts)
    f = x * np.repeat([t.max_n for t in ts], 3)
    return bf @ f, bt @ f


# ---- native requests -----------------------------------------------------------------------------

def allocation_request(plant: Plant, request: StageRequest, dt: float) -> ctypes.Structure:
    S = native.STRUCTS
    return S["AllocationRequest"](
        thrusters=native_thrusters(plant), actual=native.setpoints([native.setpoint(*s) for s in request.actual]),
        previous=native.setpoints([native.setpoint(*s) for s in request.previous]),
        force_n=native.vector3(request.force_n), torque_nm=native.vector3(request.torque_nm),
        attitude=S["Quaternion"](*request.attitude), up=native.vector3(request.up), dt_s=float(dt),
        mask=int(request.mask), lift_limited=request.lift_limit_n is not None, lift_limit_n=float(request.lift_limit_n or 0.0))


def setpoints_of(result: ctypes.Structure) -> list[tuple[float, np.ndarray]]:
    out = []
    for slot in native.SLOTS:
        s = getattr(result.setpoints, slot)
        out.append((float(s.thrust_n), np.array([s.direction.x, s.direction.y, s.direction.z])))
    return out
