# Multi-thruster flight: physics spec (for operator approval)

Status: **proposal, 2026-12-17.** No code, and no change to a protected path, until the operator approves.
Implementation also waits for the 4K Phase B bake report on `6059881` to be reviewed.

Approving this spec covers changes to these protected paths (`config/protected_zones.yaml`):
`config/suit_spec.yaml`, `config/safety_envelope.yaml`, `protocol/**` (suit.proto, the generated ABI),
`native/**` (limiter and allocator) and `backend/sim3d/parity.py`. Section 9 lists every proposed diff.
It also adds one new protected file: `config/flight_control.yaml`.

## 1. What exists today (measured from the code)

| Piece | Today | Consequence for this spec |
|---|---|---|
| MuJoCo body (`sim3d/model.py`) | one uniform box (0.5 x 0.3 x 1.8 m, 100 kg) on a free joint; the drawn suit weighs nothing | there are no joints, so no live $B(q)$ is possible until the body is articulated (§3) |
| Thrust (`sim3d/world.py`) | one world-frame force at the centre of mass (`xfrc_applied`) | no torque: attitude is never controlled, only watched |
| Limiter (`native/src/safety_limiter.cpp`) | screens one net thrust vector: E-stop, health, watchdog/attitude failsafe, ceiling/floor braking barrier, magnitude, tilt, slew | its interlocks stay; they act on the net force before allocation (§6) |
| Pilot (`sim3d/pilot.py`) | asks for a net world-frame thrust vector | still does: the brain never sees thrusters (§2) |
| Parity (`sim3d/parity.py`) | the compiled box against the spec: mass, inertia, centre of mass, contact | generalised to the articulated model (§3) |
| Skeleton | lives only in the look (`suit_visual_profile.yaml` chains, `design.py` bones) | must move to the physics spec, the one source both read (§8, decision D1) |

## 2. Architecture and ownership

```
brain/pilot --(ThrustCommand: net force, world; heading)--> native limiter
  native, per 10 ms tick, allocation-free, deterministic:
    1 screen (E-stop, NaN shield, health, watchdog)       existing
    2 fault mask from thruster telemetry                   new (§7)
    3 vertical authority A_v(q, mask) with moment reserve  new (§6, §7)
    4 braking barrier + net magnitude + tilt on the force  existing, planning with A_v
    5 SO(3) attitude controller -> body torque             new (§5)
    6 prioritized conic allocation -> 4 thruster setpoints new (§4)
    7 exact setpoint verification (true cones, bounds, slew) new (§6)
  -> SafetyStatus (applied setpoints, realized wrench, masks) -> MuJoCo actuators (lag, gimbal slew)
```

- **Attitude belongs to the native side, not the brain.** The failsafe descent must keep the suit upright
  without a brain, so the attitude controller and the allocator live where the failsafe lives. The brain asks
  for a net force and a heading, as today plus one field. A brain can never command an individual thruster.
- **One allocator** (C++, `native/`) serves the limiter, the failsafe and the point-mass model. The point-mass
  model flies the same code with four thrusters at its centre of mass: zero lever arms, so the torque rows
  vanish. There is no second code path.
- **One geometry source.** Thruster mounts, nozzles, cones and the skeleton live in `suit_spec.yaml`. MuJoCo,
  the limiter (through the ABI), Blender (keep-out zones, attachment nodes), Unity and the HUD all read them
  from there (§8).

## 3. Requirement 1: live articulated $B(q)$

**Articulated body.** The box becomes a kinematic tree built in code from a new `skeleton` section:
torso (root, free joint), head, upper arm, forearm (hand included), thigh, shin and boot. The joints:
- shoulder and hip: 3 hinges each;
- elbow and knee: 1 hinge each;
- wrist, ankle, neck and spine: fixed, because the nozzle gimbals do that steering.

That is 16 joint DOF, plus 6 for the free joint and 8 gimbal hinges. The limbs are posed by position servos,
the pilot's muscles, tracking a flight-pose schedule (`telemetry.yaml` `pilot.poses`). Tests perturb that
schedule at random. Segment masses and shapes come from the spec, and MuJoCo computes their inertias from the
geoms. The drawn suit stays massless and collision-free, exactly as today.

**Effectiveness matrix, every tick.** Each thruster's force $f_i\in\mathbb{R}^3$ is a decision variable
(world frame), so the map is linear and exact:

$$
w=\begin{bmatrix}F\\ \tau\end{bmatrix}=B(q)\,M\,u,\qquad
B(q)=\begin{bmatrix} I_3 & I_3 & I_3 & I_3\\ [r_1(q)]_\times & [r_2(q)]_\times & [r_3(q)]_\times & [r_4(q)]_\times\end{bmatrix},\quad
u=\begin{bmatrix}f_1\\ \vdots\\ f_4\end{bmatrix}
$$

- $r_i(q)=p_i(q)-c(q)$, where $p_i$ is nozzle exit site $i$'s live world position and $c$ is the
  whole-body centre of mass. Both are read from MuJoCo after each step (`site_xpos`, `subtree_com` of the root).
- $M=\operatorname{diag}(m_i I_3)$ is the fault mask (§7).
- The nozzle's neutral axis $a_i(q)$ (gimbal centred) also comes from the live pose. The cone constraints of
  §4 are built around it, so a raised arm moves its cone with it.

**Limb motion is internal momentum, so it is fed forward, not left to feedback.** Moving a limb shifts $c$
and $J$ (handled by $B(q)$ and the live inertia $J_c(q)$ about $c$). It also trades angular momentum between
limbs and torso. Writing the centroidal momentum as $L = J_c(q)\,\omega + L_{\text{limb}}(q,\dot q)$, the
torque the allocator must produce for a desired torso response is

$$\tau_d = J_c\,\dot\omega_d + \omega\times J_c\,\omega + \dot J_c\,\omega + \dot L_{\text{limb}} .$$

$\dot L_{\text{limb}}$ and $\dot J_c$ come from the pose schedule, which is known one tick ahead, so they are
fed forward, and feedback absorbs the residual. The state carries $c$, $J_c$ and that feedforward to the
limiter each tick (`SuitState`, §9.3). A test swings the arms at the schedule's largest amplitude in hover and
holds the attitude error under a YAML bound.

## 4. Requirement 2: prioritized constrained conic allocator

**Constraints $\mathcal C(u)$** for each healthy thruster $i$ (a failed one is pinned to $f_i=0$):
- **Polyhedral cone, inscribed.** $N$ facet planes ($N$ = `allocation.cone_facets`) with
  $n_{ik}^\top f_i\le 0$, inscribed so that every feasible point lies inside the true cone of half-angle
  $\theta_i$ (facets sit at $\tan\theta_i\cos(\pi/N)$).
- **Thrust bounds.** $T_{\min,i}\le a_i^\top f_i$, with $T_{\min,i}\ge 0$ (unilateral), and the true magnitude
  bound $\lVert f_i\rVert\le T_{\max,i}$ as an inscribed umbrella cap (operator, 2026-12-23): over each facet
  $k$, with $c_k$ its unit transverse normal,
  $a_i^\top f_i+\kappa_i\,c_k^\top f_i\le T_{\max,i}$, $\kappa_i=\tan(\theta_i/2)/\cos(\pi/N)$,
  the plane through the apex $T_{\max,i}a_i$ and the facet's two rim vertices on the sphere. Every vertex
  of the capped polytope lies on or in the ball, so every feasible force does: no loss straight up or at
  the rim vertices, 0.86 % (boot) and 2.37 % (palm) at mid-gimbal. (The axial bound
  $a_i^\top f_i\le T_{\max,i}$ first approved allowed $T_{\max,i}/\cos\theta_i$ at the cone's edge, which
  step 7's exact check and step 4's `ctrlrange` would both refuse.) `step2_allocator.md` §5 adds the cap's
  re-entry rule to F1.
- *Step 4f-0 rereads this as a limit on the thrust made: `step4_lag_aware_landing.md` §7, L-1.*
- **Slew per tick (lock 1), in the thruster's local frame**, around its actual (lagged) thrust
  $f_i^{a}=T_i^{a}d_i^{a}$. Here $d_i^{a}$ is the actual unit direction, and $e_{i1},e_{i2}$ complete it to an
  orthonormal frame. Axial and lateral slew are bounded separately:
  - axial: $\lvert d_i^{a\top}(f_i-f_i^{a})\rvert\le\dot T_i\Delta t$;
  - lateral: $\lvert e_{ik}^\top f_i\rvert\le L_i/\sqrt2$ for $k=1,2$ (the square inscribed in the circle), with
    $L_i=\max\big(T_i^{a}-\dot T_i\Delta t,\ T_{\text{floor}}\big)\tan(\dot\theta_i\Delta t)$.
  - The lateral bound scales with the actual thrust, never with $T_{\max,i}$. A thruster at 50 N therefore
    cannot be told to swing 20° in one tick.
  - $T_i^{a}$ is lowered by one tick of axial slew, so the new thrust is never below it. The swing is then at
    most $\dot\theta_i\Delta t$ whenever the new thrust is at least $T_{\text{floor}}$
    (`allocation.slew_thrust_floor_n`).
  - Below the floor, the force error the gimbal's lag can cause is at most $T_{\text{floor}}$ per thruster, so
    the floor is chosen small (§9.4). The step 7 checker (§6) verifies the true angle.
  - **Zero thrust has no direction.**
    - When $T_i^{a}$ is under `allocation.direction_epsilon_n`, $d_i^{a}$ is the last valid unit direction,
      or `neutral_axis` before any.
    - A setpoint with `thrust_n == 0` carries that held direction.
    - No $0/0$ is formed, so no NaN can appear.

**Lexicographic stages.** Each stage is a strictly convex QP, regularized by $\varepsilon\lVert u-u_{\text{prev}}\rVert^2$,
and pins the stages before it:

1. **Attitude:** $\min \lVert W_\tau(B_\tau u-\tau_d)\rVert^2$ s.t. $\mathcal C$, giving $\tau^*=B_\tau u_1$.
2. **Vertical:** $\min (e_{\text{up}}^\top B_F u-F_{d,\text{up}})^2$ s.t. $\mathcal C$ and
   $\lVert B_\tau u-\tau^*\rVert_\infty\le\delta_\tau$, giving $F^*_{\text{up}}$.
3. **Horizontal:** $\min \lVert P_h(B_F u-F_d)\rVert^2$ s.t. $\mathcal C$, the torque pin and
   $\lvert e_{\text{up}}^\top B_Fu-F^*_{\text{up}}\rvert\le\delta_F$.

No stage can degrade an earlier one beyond its tolerance ($\delta_\tau$, $\delta_F$ in YAML). Under saturation
or a fault the suit therefore gives up horizontal force first, then vertical, and never attitude. There is no
pseudoinverse and no clamping after the fact: every limit is a constraint inside the solve.

**Solver.** A dense dual active-set (Goldfarb–Idnani) on 12 variables, sized at compile time:
- capacity: at most $4(N+2)+24$ inequalities plus 4 equality rows;
- no allocation and no threads;
- warm-started from the previous tick's active set, with a fixed constraint order, so identical inputs give
  bit-identical outputs.

Iterations are capped (`allocation.max_iterations`). A capped solve returns its best feasible iterate and
sets `LIMIT_ALLOCATION`. The worst-case time is measured in the existing `release` timing preset. The budget is
the p99.9 of one tick's ten solves (three allocation stages and seven authority LPs, §6) under 300 µs on the
Mac. A libFuzzer target feeds the allocator hostile inputs (NaN,
degenerate levers, all thrusters masked).

## 5. Requirement 3: singularity-free attitude on SO(3)

A geometric controller on rotation matrices (Lee–Leok–McClamroch form). It uses no Euler angles anywhere,
so there is no gimbal lock:

$$e_R=\tfrac12\big(R_d^\top R-R^\top R_d\big)^\vee,\qquad e_\omega=\omega-R^\top R_d\,\omega_d,$$
$$\tau_d=-K_R\,e_R-K_\omega\,e_\omega+\omega\times J_c\omega+J_c\big(R^\top R_d\dot\omega_d-\hat\omega R^\top R_d\omega_d\big)+\text{§3 feedforward}.$$

- **Gains scale with the live inertia:** $K_R=\omega_n^2 J_c(q)$ and $K_\omega=2\zeta\omega_n J_c(q)$
  (`attitude.natural_frequency_rad_s`, `attitude.damping_ratio`). The attitude response is the same in every
  pose.
- **Desired attitude:** upright, at the commanded heading (yaw about up), leaning toward the net force by
  `attitude.lean_fraction` of its tilt. The net force's tilt stays bounded by the envelope's `max_tilt_rad`,
  as today.
- **No unwinding.** $e_R$ is a function of the rotation itself, not of a quaternion sign, so there is no
  double cover and no unwinding. Quaternions remain the telemetry format only.
- **Superseded by step 3 (operator decision 2026-12-24):** the error is now the geodesic $\log(R_d^\top R)^\vee=\theta u$,
  which is $\pi$ along the eigen-axis at the antipodal set, so the kick below was removed
  (`step3_limiter_pipeline.md` §5, §12).
- **The antipodal set (lock 4).** At exactly 180° from the target, $e_R=0$ while the error is largest. The
  set has measure zero, but a commanded 180° turn lands exactly on it.
  - When $\operatorname{tr}(R_d^\top R)<$ `attitude.antipodal_trace` (−0.999) and
    $\lVert e_R\rVert<$ `attitude.antipodal_error_floor`, $e_R$ is replaced by `attitude.antipodal_kick` times a
    unit rotation axis $a$.
  - $a$ is the column of $\tfrac12(R_d^\top R+I)$ with the largest diagonal entry, normalized. That is the
    eigenvector for eigenvalue 1 of the 180° rotation.
  - Its sign is fixed deterministically: positive along the body up axis, or along body x if a is
    perpendicular to up.
  - The kick is the same every time for the same input, and it ends as soon as $\lVert e_R\rVert$ grows past
    the floor.
  - Tests start from exactly 180.000° about yaw, roll, pitch and a skew axis, from 3.09 rad and from steep
    banks. Each converges, with no unwinding.
- **The inertia is checked before it scales a gain (lock 4).** The sanity shield runs before any gain is
  computed. $J_c$ from `SuitState.inertia_kgm2` must be:
  - finite;
  - positive definite: a Cholesky factorization whose every pivot is at least
    `attitude.min_principal_inertia_kgm2`;
  - physical: each principal moment at most the sum of the other two, within
    `attitude.inertia_triangle_tolerance`.
  - Symmetry holds by construction, since the six fields are the upper triangle.
  - A failure follows the existing non-finite-state path: thrust is refused, with a stated reason and a new
    limit, `LIMIT_STATE_INVALID` 20.

## 6. Requirement 4: actuator dynamics, coupled to the limiter

**In MuJoCo** (built in code from the spec):
- **Thrust:** a `general` actuator on each nozzle exit site, gear $(0,0,1,0,0,0)$ along the site's thrust
  axis. `dyntype=filterexact` with the spec's `thrust_time_constant_s` gives the first-order lag.
  `ctrlrange` is $[T_{\min},T_{\max}]$.
- **Gimbal:** two hinge joints per nozzle (pitch, then yaw), each driven by an `intvelocity` actuator.
  `ctrlrange` is $\pm$`gimbal_rate_rad_s`, which is the slew limit; `actrange` is $\pm$ the cone half-angle.
- **Sensing:** the measured thrust each thruster reports is MuJoCo's `actuator_force` along the live nozzle
  axis.

**In the limiter** (one tick, still allocation-free):
- **Net-force interlocks stay where they are.** Barrier, magnitude and tilt act on the net force $F_d$ before
  allocation, so clamping changes only $F_d$, never $\tau_d$, and cannot create a torque.
- **The braking barrier plans with the real authority.** It plans with
  `brake_authority_fraction` × $A_v(q,M)$, not with `max_thrust_n`.
  - Its reaction time uses the sum of the healthy thrusters' slews.
  - A failed boot therefore makes the floor barrier start braking earlier, by construction.

**$A_v(q,M)$ exactly (lock 3).**

Let $r$ = `min_moment_reserve_nm` and $S=\{0,\pm e_x,\pm e_y,\pm e_z\}$: no torque plus the six signed body
axes (±roll, ±pitch, ±yaw). Let $\mathcal C_M$ be §4's cones and thrust bounds with the mask applied. Slew is
left out, because the barrier's reaction time already accounts for it. For each $s\in S$, one LP on the same
12-variable solver:

$$U_s=\max_u\ e_{\text{up}}^\top B_F u\quad\text{s.t.}\quad u\in\mathcal C_M,\ \ P_hB_Fu=0,\ \ B_\tau u=r\,s,$$

and $L_s$ is the same LP minimized. Then $A_v=\min_{s\in S}U_s$, and the suit holds the reserve at weight $W$
if and only if $\max_s L_s\le W\le A_v$.

Why this is exact and not a single solve at zero torque:
- For a fixed wrench target, the attainable vertical forces form an interval, because $\mathcal C_M$ is convex
  and the map is linear.
- The vertical force $F$ holds the reserve exactly when $F$ lies in all seven intervals.
- At such an $F$, the seven solutions $u_s$ mix convexly into any torque in the octahedron of radius $r$
  ($\lVert\tau\rVert_1\le r$). Each axis's full ±r is reachable alone, and every mix of them along the
  octahedron's faces.
- A single zero-torque maximization saturates every thruster at its bound, which leaves zero headroom.

Cost and fallbacks:
- Cost: seven warm-started LPs per tick, each the size of one allocation stage. They count in the 300 µs
  budget (§4).
- An infeasible LP gives $U_s=-\infty$. Then $A_v=0$, and the §7 rule lands the suit.
- A capped LP keeps the previous tick's $A_v$ and sets `LIMIT_ALLOCATION`. A capped LP never raises $A_v$.
- The §7 table is this computation (the scipy oracle solves the same seven LPs). Step 2 tests the native
  solver against it.
- **Per-thruster limits are constraints of the allocation (§4), never clamps afterwards.** A step 7 checker
  then verifies the setpoints exactly: true cones (not facets), bounds and slew.
  - That check failing means a solver fault, not a limit. The limiter latches failsafe with
    `LIMIT_ALLOCATION` and scales the last verified setpoints uniformly by one factor $k\in[0,1]$.
  - Scaling every $f_i$ by the same $k$ scales the wrench by $k$, so it adds no asymmetric torque.
- **Proof obligation (test).** Force the net demand over `max_thrust_n`, into the ceiling barrier, and into
  saturation. The realized torque must equal $\tau_d$ within $\delta_\tau$ whenever $\tau_d$ is attainable.

## 7. Requirement 5: single thruster out

**Fault detection and reconfiguration.**
- Thruster $i$ is masked when it reports unhealthy, or when its residual
  $\lVert f_i^{\text{measured}}-f_i^{\text{model}}\rVert$ exceeds `thruster_fault_residual_n` for
  `thruster_fault_window_s`.
- **The model propagates both actuator dynamics (lock 2)**, so a healthy thruster at full rate leaves no
  residual:
  - $f_i^{\text{model}}=T_i^{m}d_i^{m}$;
  - thrust uses the exact discrete first-order lag, the same as MuJoCo's `filterexact`:
    $T_i^{m}\leftarrow T_i^{\text{cmd}}+(T_i^{m}-T_i^{\text{cmd}})\,e^{-\Delta t/\tau_i}$;
  - direction turns toward the commanded direction by at most $\dot\theta_i\Delta t$ per tick, about their
    common normal (the gimbal's rate limit). It is held when either thrust is under
    `allocation.direction_epsilon_n`;
  - both start from the measured state when the thruster is first armed.
- A healthy full-rate reversal is then followed by the model tick for tick. Only a thruster that does not do
  what it was told builds a residual.
- The mask is latched. The same tick, $M$ zeroes its column, its constraints pin $f_i=0$, and $A_v$ and the
  attainable moments are recomputed.

**Rule.** The suit may stay airborne only if the masked configuration can still hold weight
$W$ with at least `min_moment_reserve_nm` of moment on every axis (±roll, ±pitch, ±yaw).
- If it can: the brain keeps flying, and the HUD shows the fault.
- If not: the limiter latches `MODE_FAILSAFE_LATCHED` with `LIMIT_THRUSTER_FAULT` and flies the existing
  failsafe descent upright, with the barrier planning on the reduced $A_v$.

Staying up cannot buy authority: steady descent needs $F\approx W$, the same as hover. So when the reserve is
gone, the right action is to land at once, with attitude priority kept by §4.

**Analysis.** A linear program over the proposed layout (§9.1): 8-facet inscribed cones, segment masses by
de Leva shares on the current rig's bones, CoM at 1.005 m. The script becomes the test oracle for the native solver in
step 2 (§11).

| Case | max hover-compatible $F_z$ | TWR | ±roll (N·m) | ±pitch (N·m) | ±yaw (N·m) | verdict (reserve 20 N·m) |
|---|---|---|---|---|---|---|
| 100 kg, all healthy | 2200 N | 2.24 | 345 / 345 | 100 / 103 | 126 / 126 | fly |
| 100 kg, palm out | 1664 N | 1.70 | 113 / 342 | 35 / 36 | 44 / 44 | fly (degraded) |
| 100 kg, boot out | 1417 N | 1.45 | 119 / 345 | 73 / 77 | 113 / 108 | fly (degraded) |
| 120 kg, CoM +3 cm side, +3 cm fwd | 2200 N | 1.87 | 395 / 325 | 156 / 88 | 122 / 122 | fly |
| 120 kg, CoM offset, palm out | 1850 N | 1.57 | 73 / 307 | 84 / **15** | 66 / **18** | **land now** |
| 120 kg, CoM offset, boot out | 1450 N | 1.23 | 116 / 325 | 130 / 64 | 87 / 104 | fly (degraded) |

Reading:
- A boot failure costs the most vertical force (TWR 2.24 to 1.45).
- A palm failure costs the most pitch and yaw authority (100 to 35 N·m). The palms are the pitch and yaw
  levers, as in the films.
- With a heavy, offset pilot, a palm failure leaves 15 N·m of nose-down pitch, so the rule lands the suit.
- For scale, a 10 m/s gust on about 0.7 m² of frontal area with a 0.1 m centre-of-pressure offset is roughly
  4 N·m. Hence the proposed 20 N·m reserve.

**Closed-loop test matrix.** Every case is flown through the limiter in MuJoCo, every setpoint is verified
each tick, and each is listed with its pass criteria in the test:

| Group | Cases |
|---|---|
| nominal | takeoff → 10 m hover → land (touchdown ≤ `max_touchdown_speed_m_s`); waypoints with a 180° heading change (short way, no unwinding) |
| articulation | hover while the arms swing at the schedule's largest amplitude; legs tucked; attitude error ≤ bound |
| attitude | recovery from 0.9 rad bank (the failsafe takes it), from 3.09 rad error and from exactly 180.000° about four axes; no Euler anywhere; a non-SPD, non-finite or non-physical inertia refuses thrust |
| gusts | step and seeded turbulent lateral gusts up to 10 m/s, with a centre-of-pressure offset (new `aerodynamics.centre_of_pressure_m`) |
| faults | palm out and boot out in hover, climb, descent and near the floor; detection within the window; 120 kg offset palm out lands upright |
| no false faults | healthy full-rate gimbal reversals (edge of cone to edge, both axes) at 750 N and at 50 N, and full-range thrust steps, with seeded sensor noise, over 1,000 ticks each: zero masks; the peak residual is reported against `thruster_fault_residual_n` |
| clamping | over-demand, ceiling barrier, saturation: realized torque = $\tau_d$ within $\delta_\tau$ |
| robustness | seeded Monte Carlo (200 runs): mass ±20 %, CoM ±3 cm, inertia ±20 %, lag ±50 %, sensor noise |
| failsafe | brain silent → upright descent; E-stop → thrust off; NaN thruster telemetry → stop |
| parity | every new spec value mutated once → parity refuses to arm |
| point-mass | the 2D runner's existing tests unchanged, flying the zero-lever configuration |

## 8. Requirement 6: one nozzle contract, used everywhere

Each thruster is defined once in `suit_spec.yaml`:
- its parent segment;
- its exit position in the rest-pose body frame (Y up, origin at the sole centre, like the rig);
- its neutral thrust axis;
- its exit diameter, cone half-angle and ratings;
- a plume clearance length.

The readers:
- **MuJoCo:** a site on the parent segment at that position, plus the gimbal hinges.
- **Limiter:** live geometry each tick through `SuitState.thrusters`.
- **Blender:** the build reads the same section. It emits one empty node per thruster
  (`thruster_<name>`, parented to the segment's bone) in the glb, and builds a **keep-out volume** from it: a
  cylinder of exit radius + `keep_out_margin_m`, swept by the gimbal cone out to `plume_length_m`.
  - Step 9 C–F's placement validator refuses any plate feature, hardware or floater intersecting a keep-out
    volume, naming both.
  - The boot and gauntlet shapes get an opening at the nozzle, from the same numbers.
- **Unity:** attaches exhaust effects to the `thruster_<name>` nodes. Their length and brightness come from
  `SafetyStatus.applied` (thrust, direction). There are no coordinates in Unity.
- **HUD:** per-thruster bars and the fault mask from the stream.

**Decision D1 (approved 2026-12-17, built in step 1).** The skeleton lives in `suit_spec.yaml`.
- `backend/skeleton.py` mirrors it and exports it as the look's rig (`skeleton.rig`), in the look's frame
  through `frames.py`.
- The build hands that rig to Blender (`--rig-json`, which also carries the height).
- `design.py` takes every bone and parent from it. The look's chains only prove they meet it: each bone's chain
  centres at its head and tail lie within `rig_fit_m` (0.1 mm) of the skeleton's joints, or the build refuses.
- The values are today's rig, so nothing moves visibly.

## 9. Proposed diffs (for explicit approval)

### 9.1 `config/suit_spec.yaml` (as built in step 1; `body` keeps only `height_m`)

The skeleton, segments, servo, thrusters and keep-out live in `config/suit_spec.yaml` itself, and that file is
the authority. In outline:

- **`skeleton.joints`**: the rig's own joints in the Y-up body frame at rest. These are pelvis, neck_base, chin,
  head_top, shoulder, elbow, fingertips, hip, knee, ankle and sole.
  - Left-side rows mirror to `_r`.
  - The rig's forearm bone runs to the fingertips, and the head bone starts at the chin. The skeleton matches
    the rig exactly.
- **`skeleton.segments`**: torso (free root), head (fixed), upper_arm and thigh (hinge3), forearm and shin
  (hinge), boot (fixed).
  - Masses are de Leva's shares of 95.40 kg; the forearm carries the hand.
  - Each segment is a capsule from joint to joint. A boot is a flat-soled box, because a capsule would stand on
    a point. The box is the look's boot, measured: 0.13 × 0.07 × 0.30 m, centred 2 cm outboard of and 3.5 cm
    ahead of the ankle.
  - Each has its limits per axis. Angles are right-handed about the body axes: forward flexion of shoulder,
    elbow and hip is negative about x, the knee's is positive, and abduction of a left limb is positive about
    z.
  - Mirroring keeps the x range and reverses the y and z ranges.
- **`skeleton.servo`**: 800 N·m/rad and 80 N·m·s/rad, the position servo that holds each hinge at rest.
  - The 300 first proposed was below what standing needs. With no thrust the body is a stack of inverted
    pendulums on its boots, and below about 320 N·m/rad (bisected: tilt after 30 s with no thrust) the hips and
    knees fold and it falls. 800 is 2.5 times that, with the same 0.1 s time constant.
    `test_with_no_thrust_it_stands_on_its_boots` guards it.
- **`skeleton.ground_points`**: sole_l and sole_r. The suit's reported position (what the limiter calls
  altitude) is their midpoint, so a bent knee or a sagging hip never moves the floor the limiter sees.
- **`simulation_3d.integrator`**: implicitfast. The servo damping on a limb's light axis (an upper arm's twist,
  about 0.004 kg·m²) is far past explicit Euler's limit at a 1 ms step. Positions still advance
  semi-implicitly. Parity checks the integrator.
- **`thrusters`**:
  - boots: 750 N, 15° cone, exit Ø 0.09 m, recessed 2 cm into the sole, 1.5 kg;
  - palms: 350 N, 25° cone, exit Ø 0.06 m at the look's palm centre (0.330, 0.867, 0.002), 0.8 kg;
  - both axes point up (+y). That is the flight pose's palm-down, not the rest pose's.
- **`thruster_keep_out`**: margin 0.01 m, plume 0.6 m.
- **`aerodynamics.centre_of_pressure_m`**: deferred to step 4, where the gust tests use it. Until then, lift and
  drag act at the centre of mass, as before.

Parity requires the segments plus the thrusters to weigh exactly `mass_kg`: 95.40 + 2 × 1.5 + 2 × 0.8 = 100.0.
At rest the whole body's centre of mass sits 0.9757 m above the soles (measured on the built model by step 2's
oracle; an earlier note here said 0.972 m; step 4a's boot box moved it 1.2 mm toward the toes, z −0.0015 m, and
left its height exactly); the §7 analysis assumed 1.005 m, and step 2's oracle reruns it on the
built model. `body.width_m` and `body.depth_m` are removed.

What step 1 changed in the tests, each with its cause:

- **The landing tests judge "left the ground" by floor contact**, not by the reported height. A boot that rests
  on its edge, with the body a fraction of a degree off level, holds the soles' midpoint about a millimetre up
  while the suit stands on the floor the whole time.
- **A landing is judged 150 s after its own touchdown** (`loop.land`), not at a fixed clock time. At 0.995 of
  hover thrust only 5 N rests on the boots, and the suit rocks heel to toe (±3°, period about 14 s). The
  rocking is damped and dies out about 100 s after touchdown, measured over 300 s.
- **Hover holds the centre of mass exactly** (1e-9 m). The soles drift by less than a millimetre, because the
  limbs hang on their servos and their sag tips the torso slightly.
- **The exported MJCF is checked at MuJoCo's writing precision** (6 significant digits: `XML_PRECISION`). The
  model that flies is built in code and still checked exactly.

### 9.2 `config/safety_envelope.yaml` (three fields added; nothing else changes)

```yaml
min_moment_reserve_nm: 20.0      # moment the suit must still command on every axis while holding its weight; below: land now
thruster_fault_residual_n: 60.0  # measured vs expected thrust beyond this...
thruster_fault_window_s: 0.03    # ...this long masks the thruster (latched)
```

The new envelope rules (`native/src/envelope.cpp`): each is positive, and `max_thrust_n` may not exceed the
sum of the thrusters' `max_thrust_n` (otherwise it could promise thrust that does not exist).

### 9.3 `protocol/exosuit/v1/suit.proto`

```proto
// [abi] One thruster as the limiter sees it this tick (world frame, from the live pose).
message ThrusterState {
  Vector3 lever_m = 1;                 // nozzle exit minus the whole-body centre of mass
  Vector3 neutral_axis = 2;            // thrust direction with the gimbal centred (unit)
  double cone_half_angle_rad = 3;
  double max_thrust_n = 4;
  double min_thrust_n = 5;
  double max_thrust_slew_n_per_s = 6;
  double gimbal_rate_rad_s = 7;
  double time_constant_s = 8;
  Vector3 measured_thrust_n = 9;       // what the thruster reports making
  bool healthy = 10;                   // its own health flag; false masks it at once
}

// [abi] Fixed slots: no repeated fields cross the ABI.
message Thrusters {
  ThrusterState boot_l = 1;
  ThrusterState boot_r = 2;
  ThrusterState palm_l = 3;
  ThrusterState palm_r = 4;
}

// [abi] Inertia about the centre of mass, world frame.
message Inertia {
  double xx = 1; double yy = 2; double zz = 3; double xy = 4; double xz = 5; double yz = 6;
}

// [abi] One applied setpoint.
message ThrusterSetpoint {
  double thrust_n = 1;                 // along direction
  Vector3 direction = 2;               // world, unit
}

// [abi]
message ThrusterSetpoints {
  ThrusterSetpoint boot_l = 1;
  ThrusterSetpoint boot_r = 2;
  ThrusterSetpoint palm_l = 3;
  ThrusterSetpoint palm_r = 4;
}

message SuitState {          // existing fields 1-8 unchanged
  Thrusters thrusters = 9;
  Vector3 centre_of_mass_m = 10;
  Inertia inertia_kgm2 = 11;
  Vector3 limb_torque_feedforward_nm = 12;   // §3: d/dt of limb momentum plus the inertia-change term
}

message ThrustCommand {      // existing fields unchanged
  double heading_rad = 3;    // facing about the up axis; the native attitude controller holds it
}

message SafetyEnvelope {     // fields 1-16 unchanged
  double min_moment_reserve_nm = 17;
  double thruster_fault_residual_n = 18;
  double thruster_fault_window_s = 19;
}

// [abi] Allocation and attitude settings (config/flight_control.yaml), checked like the envelope.
message FlightControlConfig {
  uint64 cone_facets = 1;             // 4..16, even (compile-time capacity 16); envelope.cpp range-checks it
  uint64 max_iterations = 2;          // 1..256 (compile-time capacity); envelope.cpp range-checks it
  double regularization = 3;
  double torque_tolerance_nm = 4;     // delta_tau
  double vertical_tolerance_n = 5;    // delta_F
  Vector3 torque_weights = 6;         // roll, pitch, yaw
  double attitude_natural_frequency_rad_s = 7;
  double attitude_damping_ratio = 8;
  double lean_fraction = 9;
  double slew_thrust_floor_n = 10;    // lock 1
  double direction_epsilon_n = 11;    // lock 1: under this a thrust has no direction of its own
  double antipodal_trace = 12;        // lock 4
  double antipodal_error_floor = 13;
  double antipodal_kick = 14;
  double min_principal_inertia_kgm2 = 15;
  double inertia_triangle_tolerance = 16;
}

message SafetyStatus {       // fields 1-9 unchanged
  ThrusterSetpoints applied = 10;
  Vector3 torque_nm = 11;              // realized torque about the centre of mass, world
  uint64 thruster_fault_mask = 12;     // bit i: slot i (boot_l=0, boot_r=1, palm_l=2, palm_r=3) masked
  double vertical_authority_n = 13;    // A_v this tick, what the braking barrier planned with
}

message ForceBreakdown {     // fields 1-4 unchanged
  Vector3 torque_n_m = 5;
}

enum Limit {                 // 0-16 unchanged
  LIMIT_ALLOCATION = 17;      // the wrench asked for was not fully attainable, or the solve was capped
  LIMIT_THRUSTER_FAULT = 18;  // a thruster was masked
  LIMIT_MOMENT_RESERVE = 19;  // the masked suit cannot keep the moment reserve: landing now
  LIMIT_STATE_INVALID = 20;   // the live inertia is not finite, positive definite and physical: thrust refused
}
```

**Integers across the ABI (lock 5).**
- `codegen.py` maps `uint64` to `uint64_t` (with `double` and `bool`, its three scalars), so the two counts are
  real integers. No value has to be checked for being whole.
- `config_schema.py` refuses a non-integer YAML value, as it does for the profile's counts.
- `envelope.cpp` refuses any value out of range against the compile-time capacities, before the first tick.

`VehicleParams` is unchanged. Mass and gravity still come from the compiled model; geometry arrives live.

### 9.4 New protected file `config/flight_control.yaml`

```yaml
allocation:
  cone_facets: 8
  max_iterations: 64
  regularization: 1.0e-6
  torque_tolerance_nm: 0.5
  vertical_tolerance_n: 1.0
  torque_weights: [1.0, 1.0, 0.5]   # roll, pitch, yaw (yaw last among the torques)
  slew_thrust_floor_n: 10.0         # lateral slew never scales below this thrust (bounds the low-thrust error)
  direction_epsilon_n: 0.5          # a thrust under this holds its last direction (no 0/0)
attitude:
  natural_frequency_rad_s: 4.0
  damping_ratio: 0.9
  lean_fraction: 0.5
  antipodal_trace: -0.999           # tr(Rd^T R) below this is within ~1.8 deg of antipodal
  antipodal_error_floor: 1.0e-3     # ...and e_R this small: the kick applies
  antipodal_kick: 0.1               # the substitute error's size along the deterministic axis
  min_principal_inertia_kgm2: 0.5   # every Cholesky pivot of J_c at least this
  inertia_triangle_tolerance: 1.0e-6
```

### 9.5 Other protected code changes

- **`native/**`:**
  - allocator library;
  - attitude controller;
  - limiter pipeline steps 2, 3, 5, 6 and 7;
  - envelope and flight-control rules;
  - fuzz and timing targets.
- **`backend/sim3d/parity.py`:**
  - checks the articulated model against the spec: segment masses, the total, geom shapes, joint axes and
    limits, servo gains;
  - checks thruster sites, actuator lag, ranges and gimbals;
  - checks the centre of pressure;
  - checks the rig's bones against the skeleton (D1).

## 10. Mandates

- **Root cause.**
  - Limb torque is modelled through $B(q)$ and the momentum feedforward, not tuned away by gains.
  - Clamping lives inside the allocation, not after it.
  - The barrier plans with the authority the healthy thrusters really have.
- **Purity.** Every number above lives in `suit_spec.yaml`, `safety_envelope.yaml`, `flight_control.yaml` or
  `telemetry.yaml`. Code holds only compile-time capacities (4 slots, 16 facets), and the YAML is checked
  against them.
- **DRY.**
  - One allocator for the limiter, the failsafe and the point-mass model.
  - One geometry source for physics, look, Unity and the HUD.
  - parity.py extended, not duplicated.
  - suit.proto stays the only wire and ABI.
- **Resilience.**
  - Functions of at most 30 lines in Python and C++ (`native_guardrails.yaml`).
  - Allocation-free, deterministic native code under sanitizers, fuzz and timing (`scripts/native_check.py`).
  - `.venv` only (scipy is already there, for the LP test oracle).
  - The drawn suit still weighs nothing and never collides.

## 11. Order of work (each step green before the next)

| Step | What | Gate |
|---|---|---|
| 0 | this spec approved with locks 1-5 (done 2026-12-17); 4K Phase B report closed | operator |
| 1 | skeleton in the spec (D1), articulated MuJoCo, parity; still flown by one net force at the CoM | every existing sim3d test, including the 648-landing sweep (contact re-tuned only if it fails, with the cause recorded) |
| 2 | suit.proto + codegen + native allocator alone | unit, LP-oracle agreement, determinism, fuzz, timing, sanitizers |
| 3 | limiter pipeline (attitude, allocation, $A_v$, verification); point-mass zero-lever path | native closed-loop tests; the 2D suite unchanged |
| 4 | MuJoCo actuators (lag, gimbals), world adapter, nominal/articulation/attitude/gust tests | §7 matrix rows 1-4 |
| 5 | fault detection, reconfiguration, land-now rule, Monte Carlo | §7 matrix rows 5-9 |
| 5H | hazard analysis, begun beside step 5: each hazard to the pilot, what guards against it, the test that proves it (queued 2026-12-26; notes below) | every hazard has a guard and a test, or is listed as open |
| 5S | flight computer: a native control loop, its own process and watchdog, a flight recorder (queued 2026-12-25; notes below) | its own spec approved first; gates set there |
| 5P | pilot movement: a person inside who moves, flinches, panics or passes out (queued 2026-12-26; notes below) | its own spec approved first; gates set there |
| 5N | navigation: position, speed and tilt estimated from simulated sensors (queued 2026-12-26; notes below) | its own spec approved first; gates set there |
| 5E | N-120 electrical model in the flight simulation (queued 2026-12-25; notes below) | its own spec approved first; gates set there |
| 5F | fuel, flight time and pilot G-limits (queued 2026-12-25; notes below) | its own spec approved first; gates set there |
| 5T | engine behaviour, alongside 5F: start, stop and relight, shared failures, hot gas near the ground, weather, spinning-rotor effects (queued 2026-12-26; notes below) | its own spec approved first; gates set there |
| 5R | last-resort recovery, such as a ballistic parachute (queued 2026-12-26; notes below) | its own spec approved first; gates set there |
| 5L | structural loads on joints and frame (queued 2026-12-26; notes below) | its own spec approved first; gates set there |
| 5G | power core: the suit's simulated "reactor" (queued 2026-12-25; notes below) | its own spec approved first; gates set there |
| 6 | stream and HUD fields; build emits thruster nodes and keep-out volumes | stream suite, HUD tests, build tests |
| 6T | transforming panels, visual only, one forearm panel first (queued 2026-12-25; notes below) | its own spec approved first; gates set there |

Step 5's Monte Carlo must include a boot lost during the flare at 1-2 m: since step 4d+ each boot carries 403 N in hover
(not 196), so losing one costs about 0.41 m of height (`step4_palm_push.md` §4).

**Note for step 1 (logged 2026-12-21, Block 4C).** The look's boot grew in Block 4C. Its sole now measures
0.128 × 0.328 m (suit frame: x 0.1575 to 0.2855, y −0.243 to 0.085 for the left boot, so the toe reaches
24.7 cm ahead of the ankle). The spec's collision box is still 0.13 × 0.07 × 0.30 m. Blocks 4C and 4D are
visual only and leave `config/suit_spec.yaml` alone; step 1 re-measures the boot box from the look (about
2.8 cm longer, toe-forward) with the operator's approval, then re-runs the landing sweep.

**Notes for step 4 (logged 2026-12-24, from step 3; operator: not blocking step 3).**
- **Moving limbs miss the authority cache on every tick.** Step 3 caches A_v per fault mask while the
  body-frame geometry stays within `authority_cache_geom_tol` (1e-9). With every lever drifting 0.1 mm per tick
  (`timing_test`'s moving-limb benchmark), `evaluate()` takes p99.9 405 µs, max 515 µs, against S10's 300 µs.
  Each miss takes 75 iterations on average (108 max), and a mask change 91 (136 max). The operator named two
  directions:
  - **Sequential warm starts.** Step 3 already does this: a miss starts from the same mask's sets of the
    previous tick. The 75 iterations are that warm count, because the dual active-set method admits each active
    row in its own iteration (resolve restarts from the equality point). Warm starting alone cannot close the gap;
    a primal or homotopy warm start would be new solver work.
  - **A conservative Lipschitz deadband on the geometry.** A_v moves at most L·Δgeometry, so a small move can
    keep the cached A_v lowered by that bound, re-solving only past the deadband.

  Either way, step 4 owns the budget.
- **Weight-on-wheels touchdown cutback** (option (b) of step 3's sweep decision): its own step, with a closed-loop
  test. Until then the landing sweep allows near-weightless settling (`config/landing_sweep.yaml`).

**Notes for step 5S, the flight computer (queued 2026-12-25 by the operator; no code until its own spec is approved).**
Comes right after step 5 and before M2, so that an AI brain never flies the suit without it. Today a Python thread
(`backend/stream/runner.py`) runs the simulation and calls the C++ limiter each tick, with ordinary sleeps between
ticks: the limiter meets its time budget, but Python or macOS can delay a tick, and a Python crash stops the limiter
with it. In scope:
- **A native control loop.** C++ keeps the tick on time; lateness is measured, not assumed.
- **A separate safety process.** If the AI brain or Python crashes or hangs, the limiter keeps running and lands the suit.
- **An independent watchdog.** The limiter's own dead-man timer catches stale commands; this one catches a stopped loop.
- **A flight recorder.** Every tick saved without blocking the loop, in a ring buffer that survives a sudden loss of power with at most
  the last few ticks missing, so a crash can be replayed (added 2026-12-26). Surviving fire and impact is a hardware matter, for later.

Decided in its spec: how MuJoCo keeps step with the loop, how the processes talk, and what macOS can promise about
timing (it is not a real-time system). Simulated sensor and motor links (delay, noise, lost messages) belong with 5E;
a small flight-computer board, with no thrusters attached, waits until much later. Changes to protected files come
back with their diffs.

**Notes for step 5E, electrical (queued 2026-12-25 by the operator; no code until its own spec is approved).**
Step 5's thruster faults come first, because an electrical fault reaches flight as a thruster, sensor or power
fault. Today the flight never reads `config/suit_electrical.yaml`, and `loop.py` holds the battery at 0.9. In scope:
- **Battery drain.** State of charge and bus voltage from the actual loads (pumps, valves, igniters, servos,
  computers), fed to the limiter's existing battery floor.
- **Faults.** Blown branch fuse, lost CAN bus, lost main pack (the backup holds the safety rail) and a broken
  E-stop wire, each mapped to what it takes away in flight and added to the Monte Carlo.
- **Descent reserve.** Measure the draw of the worst failsafe descent. The 15 % floor leaves 29.2 Wh; the descent
  needs 18.6 Wh at nominal draw and 62.8 Wh at constant peak, both with the 1.25 margin.
- **Mass.** Decide whether the 3.26 kg harness is part of the 100 kg body or added to it.
- **Operator decision: the E-stop in the air.** By design, a press or one broken wire closes every fuel valve, so
  in flight the suit falls. The spec brings options for flight; the ground behaviour stays.

- **Interference and static (added 2026-12-26).** Shielding and routing rules for the igniters and pumps, strong outside radio fields, and
  static built up in dry air. Checked as rules on the layout; a simulation cannot measure them.

Changes to protected files (envelope, suit spec, native) come back with their diffs. Out of scope: circuit boards,
connector and part selection, heat, measured electrical noise, and fit inside the armour plates.

**Notes for steps 5H, 5N, 5R and 5L (queued 2026-12-26 by the operator; no code until each has its own approved spec).**
- **5H, hazard analysis.** One table across all the specs. It starts now and grows with every step after it. Beside it, two
  chores: merge step 4 to `main`, and run the test suites on GitHub (`.github/workflows/checks.yml`). The hazards of the person inside belong in it too: CO₂ and carbon
  monoxide, heat, smoke or water, passing out, and being trapped.
  Added 2026-12-26: fire and burns, from jets beside the hands and legs with fuel close by; people nearby; and three checks named after the
  aircraft standard ARP4761A:
  - *Zonal check, automated in 3D.* Fuel cut-off valves, both safety-rail runs and the flight controls stay out of the ±15° fragment zone of
    every rotor stage, or are shielded; it runs with the test suites. The angle is FAA AC 20-128A's for small fragments (±3° for a third
    of a disc, ±5° for intermediate pieces). **Distance cannot protect the pilot:** the turbines are worn on the shins and forearms, so
    a limb is always in the zone. Each rotor needs a containment ring, its mass in the budget, or that limb is an open hazard.
  - *Common-mode check.* No single electrical, calibration or software fault takes out both of a redundant pair. Two copies of the same
    code are one failure.
  - *Outside risks:* fire, leaking fluid, birds, lightning and strong radio fields.
- **5N, navigation.** The limiter is handed the simulation's exact state. A real suit estimates it from motion sensors, satellite
  positioning and a height sensor that drift, lag and fail. In scope: simulated sensors, a deterministic estimator, sensor faults,
  and every flight gate flown again on the estimate. The two IMUs of `n120_electrical.md` are the starting point.
- **5R, recovery.** What is left when two thrusters or all the fuel are lost, and the heights where a parachute cannot open in time.
  After 5F, which gives the true weight.
- **5L, structural loads.** Peak force and bending moment at each joint and segment, from the thrust and landings already flown,
  against stated strengths. After 5F for the same reason. Added 2026-12-26: the load passed to the wearer's joints, against 5P's limits,
  and the brackets that hold a containment ring through a rotor burst.

**Notes for steps 5F and 6T (queued 2026-12-25 by the operator; no code until each has its own approved spec).**
- **5F, fuel, flight time and pilot G-limits.** Nothing models fuel today. In scope: fuel burned from the thrust
  actually applied, the mass and centre of mass changing as it burns, flight time left, a fuel reserve that covers
  the failsafe descent, and a limit on the acceleration the pilot feels. Added 2026-12-26: the live mass and centre of mass feed the authority and
  braking calculations, and fuel slosh disturbs the attitude. An estimate that is missing, or outside what the tanks allow, is replaced by the
  worst case, never trusted. A centre of mass that moves every tick must still meet the 300 µs budget. It follows 5E, whose pump loads it shares.
  New limits belong in the protected envelope and come back with their diffs.
- **6T, transforming panels (visual only).** Starts with one forearm panel that slides or hinges open and closes, in
  the look's generator. Like the rest of the drawn suit, it adds no mass, collision or thrust. It must not cut
  through another plate or the body. Anything shown as a weapon is fictional animation and effects only.

**Notes for steps 5P and 5T (queued 2026-12-26 by the operator; no code until each has its own approved spec).**
- **5P, pilot movement.** Palm thrusters point where the forearms point, and every arm movement flown so far was scripted. In scope:
  - *A moving person:* seeded flinches, sneezes, reaching, panic and limp limbs, flown through the §7 gates.
  - *Flinch rejection.* Joints that stiffen against sudden movement, and a gentle push-back near the edge of what the suit can hold. The first
    cutoff is 3 Hz, in YAML, and is **to be measured, not trusted**: people move on purpose mostly below 2 Hz, but can swing an elbow at
    4-6 Hz, so any cutoff loses some intended movement and adds delay. The filter shapes what the joints do. It never touches what
    the limiter reads: the limiter always gets the thrusters' true directions.
  - *Joints that cannot injure.* Torque limits, mechanical stops at a person's safe range, and a release that needs no power. The limits are
    sourced, protected, and rank above every other wish, push-back included. N-120 has no limb motors in its spec yet, so 5P proposes them.
  - *Passing out.* Signs from movement, G-load (5F) and gas readings (M4L) must agree or last before the suit acts, and the pilot can cancel by
    responding. Then the limbs are eased into the hover posture and held there **within the injury limits**, not locked; the suit lands, and the limbs are released on the ground.
- **5T, engine behaviour.** Today a thruster is a lag, a limit and a fault. In scope:
  - *Start, stop and relight:* failed and slow starts, warm-up, shutdown heat, and the heights where a relight is too late.
  - *Shared failures:* bad fuel, a leak, or one fault that stops several engines at once. 5R takes over where these cannot be flown.
  - *Near the ground:* jets meeting under the suit make a hot fountain, some lift from it, and suction that pulls the suit down. Hot air
    in an intake cuts thrust and can stall the engine, all of them together. NASA measured a compressor-face rise of 145 °R (about 80 °C) on
    one aircraft model and 29 °R (16 °C) with deflectors. None of that carries over to a suit, so the size is a swept assumption until something
    better exists. M2G adds real terrain.
  - *Weather and thin air:* less thrust on hot days and high ground, rain and ice; dust, birds and loose clothing drawn in.
  - *Spinning rotors:* the turning torque ω × h when the suit flips or an arm swings, and the pitching moment from taking in air at speed. If the
    torque matters, pairs that spin opposite ways are the first fix.
  - *Wear:* start and stop cycles and exhaust temperature counted per engine, for M2C.
- **For scale:** a comparable engine on sale makes 550 N at 83,000 rpm, with 480-750 °C exhaust, and burns 0.144 kg per newton-hour. At that rate
  a 981 N hover burns about 2.4 kg a minute, so 10 to 15 kg of fuel is **roughly 4 to 6 minutes**, before any reserve.
- **Sources:** [AC 20-128A](https://www.faa.gov/documentLibrary/media/Advisory_Circular/AC_20-128A.pdf);
  hot gas: [NASA 1990](https://ntrs.nasa.gov/api/citations/19900016693/downloads/19900016693.pdf),
  [NASA 1987](https://ntrs.nasa.gov/api/citations/19870014978/downloads/19870014978.pdf);
  engine: [JetCat P550](https://www.jetcat.de/jetcat/anleitungen/P550-PRO-Datasheet.pdf); movement, from search summaries only:
  [below 2 Hz](https://www.frontiersin.org/articles/10.3389/fbioe.2016.00029/full), [4-6 Hz](https://link.springer.com/article/10.1007/BF02474193).
  ARP4761A was not read; its terms come from secondary sources.

**Notes for step 5G, the power core (queued 2026-12-25 by the operator; no code until its own spec is approved).**
The suit's "reactor", in simulation only. It follows 5E (electrical
loads) and 5F (fuel), which give it a load to carry and a baseline to beat. In scope:
- **The size of the problem, first.** Ideal cold-air jet power through the spec's four nozzles is about 102 kW to
  hover (981 N) and 344 kW at full thrust (2200 N), before any losses. The N-120 pack (194.4 Wh) would hold that
  hover for about 7 s, so the core has to supply hundreds of times the electronics' 214 W.
- **Compare sources on one table:** kerosene turbines (the baseline), a turbine-generator hybrid, batteries, fuel
  cells, and compact fission or fusion with its shielding and heat. Mass, power, energy and waste heat, each sourced.
- **A fictional core, labelled as one.** If no real source fits, its power, energy, mass and heat are set as stated
  assumptions, never presented as an achievable design.
- **The model:** output limit, ramp rate, energy left, waste heat and cooling, feeding the 5E bus and the thrusters.
- **Faults:** overheat, lost output and shutdown, with a backup that still covers the failsafe descent.
- **Operator decision:** keep turbines and let the core power the electronics, or move to electric thrusters. The
  second changes the thruster model in the protected suit spec.

## 12. Decisions for the operator

- **D1.** The skeleton moves to `suit_spec.yaml`, and the look reads it. (Recommended; the alternative keeps
  two skeletons.)
- **D2.** Thruster ratings and cones as in §9.1: boots 750 N at 15°, palms 350 N at 25°.
- **D3.** `min_moment_reserve_nm: 20`, which lands the heavy, offset pilot after a palm failure.
- **D4.** Attitude is owned by the native side; the brain sends net force plus heading.
- **D5.** New protected file `config/flight_control.yaml`.
- **D6.** The collision model changes from one box to segment capsules. The landing sweep is re-validated and
  any contact change is justified by measurement.
