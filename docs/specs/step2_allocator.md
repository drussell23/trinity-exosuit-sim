# Step 2: the protocol, the codegen and the native allocator, alone

Status: **approved 2026-12-23** (C1–C6, F1-a at 12 facets, protected `config/flight_control.yaml`, build
locks 1–5 below); **built** on `feat/step2-allocator`, findings in §9. It refines step 2 of
`multi_thruster_flight.md` §11, which was approved with locks 1–5 on 2026-12-17.

Build locks (operator, 2026-12-23):
1. `cone_reentry_margin_rad` in YAML: rule F1 is gap + margin < reach, with a cone-boundary re-entry test.
2. The point-mass scaling never divides by a zero (or vanishing) lever sum; a zero-lever test, no NaN.
3. The C3 fallback zeroes every masked slot and reports `stages_completed`; healthy counts 4..0 tested.
4. Warm starts reset when the mask changes (the mask is the warm key); no fast-math; bit-identical repeats.
5. Timing includes cold fault-transition ticks near saturation: p99.9 ≤ 300 µs for 3 stages + 14 LPs.

Step 2 builds the allocator and proves it on its own: unit tests, agreement with a scipy oracle,
determinism, fuzzing, timing and sanitizers. **Nothing flies differently.** The limiter's pipeline does not
call the allocator until step 3, and MuJoCo gets no thruster actuators until step 4. Every existing test runs
unchanged.

## 1. What step 2 delivers

| Piece | Where | Protected |
|---|---|---|
| New `[abi]` messages for the allocator, its settings and its two calls | `protocol/exosuit/v1/suit.proto`, regenerated `protocol_v1.h`, ABI manifest, descriptor, ledger | yes (`protocol/**`) |
| Dense Goldfarb–Idnani QP solver with fixed capacity | `native/include/exosuit/qp.hpp`, `native/src/qp.cpp` | yes (`native/**`) |
| Allocator: constraint builder, three lexicographic stages, seven authority LPs | `native/include/exosuit/allocator.hpp`, `native/src/allocator.cpp` | yes |
| Flight-control rules (ranges against the compile-time capacities, feasibility rule F1) | `native/src/envelope.cpp` (the one home of config rules) | yes |
| Five new FFI calls; ABI 2.0 → 2.1 (additive only) | `native/include/exosuit/ffi.h`, `native/src/ffi.cpp` | yes |
| Native tests, an `allocator_fuzz` target, solves added to the release timing test | `native/tests/`, `native/fuzz/` | yes |
| `config/flight_control.yaml` (allocation section only) and its row in `protected_zones.yaml` | `config/` | yes (new file, D5) |
| YAML loader and ctypes binding | `backend/flight_control.py`, `backend/safety/allocator.py` | no |
| scipy oracle and the rerun of the §7 table on the step 1 model | `backend/safety/tests/test_allocator_oracle.py` | no |

## 2. Changes to the approved spec, each with its reason

These are the points where building step 2 showed that the approved text needs a change. Each needs your OK.

**C1. The proto ships in pieces, step by step.** Field numbers stay exactly as in §9.3, but each field
ships with the step that first fills it. `exosuit_v1_released.json` is append-only, so a field released
before anything uses it is fixed forever, even if step 3 or 4 shows it was shaped wrong. Step 2 releases only
what the allocator reads and writes. The other §9.3 fields ship with the steps that fill them:

| Steps 3–5 | Fields |
|---|---|
| Step 3 | `SuitState` 9–12, `ThrustCommand.heading_rad`, `SafetyEnvelope` 17–19, `SafetyStatus` 10–13, `Inertia`, `Limit` 17–20, the attitude fields of `FlightControlConfig` |
| Step 4 | `ForceBreakdown.torque_n_m` |

**C2. Four call-shaped messages are added; §9.3 did not list them.** The scipy oracle has to call the native
allocator from Python, and the repository's rule is that every struct crossing the ABI comes from
`suit.proto`, never a hand-written mirror. So the two calls take and return `[abi]` messages
(`AllocationRequest`/`AllocationResult` and `AuthorityRequest`/`AuthorityResult`, §3). A thruster's
lagged actual state has the same shape as a setpoint (thrust plus a unit direction), so it reuses
`ThrusterSetpoints` and needs no new type.

**C3. A capped solve can't return "its best feasible iterate".** §4 says it can, but Goldfarb–Idnani is a
dual method: its iterates satisfy only the constraints already in the active set, so they are not primal
feasible until the solve finishes. When a stage hits the cap, the allocator does this instead:
- it returns the last stage that finished (stage 1 capped: nothing finished, so it returns
  `request.previous`, last tick's setpoints);
- it sets `ALLOCATION_FLAG_CAPPED`;
- step 3 then handles that exactly like a failed check in §6: `LIMIT_ALLOCATION`, failsafe, and the last
  verified setpoints scaled by one factor k.

The same applies to an empty constraint set (`ALLOCATION_FLAG_INFEASIBLE`). Nothing unverified ever reaches a
thruster.

**C4. The capacities are counted again.** §4's "4(N+2)+24 inequalities plus 4 equality rows" leaves out the
pin rows of stages 2 and 3, and the authority LPs' equalities. The counts per solve:

| Rows | Count | Max (N = 16) |
|---|---|---|
| Cone facets + umbrella cap + T_min (§6) | 4(2N + 1) | 132 |
| Slew: axial 2 + lateral 4, per thruster | 24 | 24 |
| Stage-2/3 torque pin, ‖·‖∞ | 6 | 6 |
| Stage-3 vertical pin | 2 | 2 |
| Lift limit on the floor (step 5 §11.1) | 1 | 1 |
| **Inequalities** | 8N + 37 | **165** |
| Authority LP equalities: P_h B_F u = 0 (2), B_τ u = r s (3) | 5 | **5** |

- **Masked thrusters are removed, not pinned.** A masked thruster's three variables leave the problem, so
  12 is the upper bound on the variables, never the count. That keeps the Hessian positive definite, and a
  masked slot gives exactly `thrust_n = 0`, with its held direction.

**C5. The authority LPs run on the QP solver with a stated error bound.** A Goldfarb–Idnani solve needs a
positive definite Hessian, so each LP is solved in scaled variables (C6) as

max ĉᵀu' − (ε_LP/2)‖u'‖², with ĉ = c'/‖c'‖ normalized.

The normalization keeps the unconstrained optimum near 1/ε_LP, not ‖c'‖/ε_LP, which would be badly
conditioned. The bound:
- The umbrella cap (§6) keeps every thruster's force within T_max,i, so ‖uᵢ'‖ ≤ 1 and ‖u'‖² ≤ 4, the
  healthy count. (Under the axial bound first approved it was Σᵢ 1/cos²θᵢ = 4.578.)
- The LP optimum in newtons is therefore underestimated by at most ‖c'‖ · (ε_LP/2) · 4, where
  ‖c'‖ = √(Σ T²_max,i) = 1170.5 N.
- The bound becomes a test: the oracle's HiGHS LP value minus the native value lies in [0, bound].

A new setting `allocation.authority_regularization` holds ε_LP. Proposed: 1e-5, which gives at most
0.0234 N, against the 1.0 N `vertical_tolerance_n`, with the unconstrained optimum near 1e5.

**C6. Variables are scaled.** The solver works in u'_i = f_i / T_max,i, so every variable is order 1 and the
inverse Cholesky factor stays well conditioned. ε still means what the spec says: it is converted at the
boundary.

## 3. Proto diff (`protocol/exosuit/v1/suit.proto`)

Additions only. Every existing field and enum value is unchanged.

```proto
// [abi] One thruster as the allocator sees it this tick (world frame, from the live pose). §9.3, unchanged.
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

// [abi] Fixed slots: no repeated fields cross the ABI. §9.3, unchanged.
message Thrusters {
  ThrusterState boot_l = 1;
  ThrusterState boot_r = 2;
  ThrusterState palm_l = 3;
  ThrusterState palm_r = 4;
}

// [abi] One setpoint, or one thruster's lagged actual state. §9.3, unchanged.
message ThrusterSetpoint {
  double thrust_n = 1;                 // along direction
  Vector3 direction = 2;               // world, unit
}

// [abi] §9.3, unchanged.
message ThrusterSetpoints {
  ThrusterSetpoint boot_l = 1;
  ThrusterSetpoint boot_r = 2;
  ThrusterSetpoint palm_l = 3;
  ThrusterSetpoint palm_r = 4;
}

// [abi] Allocation settings (config/flight_control.yaml). Step 2 releases fields 1-6, 10, 11, 17 and 18;
// the attitude fields 7-9 and 12-16 ship with step 3 under the numbers §9.3 gives them.
message FlightControlConfig {
  uint64 cone_facets = 1;             // even, 4..16 (capacity 16); envelope.cpp also applies rule F1
  uint64 max_iterations = 2;          // 1..256 (capacity)
  double regularization = 3;          // epsilon on ||u - u_prev||^2, in scaled variables
  double torque_tolerance_nm = 4;     // delta_tau
  double vertical_tolerance_n = 5;    // delta_F
  Vector3 torque_weights = 6;         // x: roll (about body Z, forward), y: pitch (body X), z: yaw (body Y)
  double slew_thrust_floor_n = 10;    // lock 1
  double direction_epsilon_n = 11;    // lock 1
  double authority_regularization = 17;  // C5: epsilon_LP, scaled variables, normalized objective
  double cone_reentry_margin_rad = 18;   // lock 1: rule F1 is facet gap + margin < one tick's reach
}

// [abi] One allocation call.
message AllocationRequest {
  Thrusters thrusters = 1;            // live geometry and health
  ThrusterSetpoints actual = 2;       // lagged thrust and held direction (§4, lock 1)
  ThrusterSetpoints previous = 3;     // last tick's setpoints: regularization, and the C3 fallback
  Vector3 force_n = 4;                // F_d, world, after the net-force interlocks
  Vector3 torque_nm = 5;              // tau_d about the centre of mass, world
  Quaternion attitude = 6;            // body to world: body axes for the torque weights
  Vector3 up = 7;                     // e_up, world, unit
  double dt_s = 8;                    // the control tick
  uint64 mask = 9;                    // bit i: slot i masked (boot_l=0, boot_r=1, palm_l=2, palm_r=3)
}

// In AllocationResult.flags_mask and AuthorityResult.flags_mask, flag F is bit (1 << F).
enum AllocationFlag {
  ALLOCATION_FLAG_UNSPECIFIED = 0;
  ALLOCATION_FLAG_TORQUE_UNATTAINED = 1;      // stage 1 residual above torque_tolerance_nm
  ALLOCATION_FLAG_VERTICAL_UNATTAINED = 2;    // stage 2 residual above vertical_tolerance_n
  ALLOCATION_FLAG_HORIZONTAL_UNATTAINED = 3;  // stage 3 residual above vertical_tolerance_n
  ALLOCATION_FLAG_CAPPED = 4;                 // a solve reached max_iterations (C3)
  ALLOCATION_FLAG_INFEASIBLE = 5;             // the constraint set was empty (C3)
  ALLOCATION_FLAG_INVALID_INPUT = 6;          // non-finite, non-unit or unphysical input: nothing solved; each slot
                                              // keeps its previous setpoint where that is valid, else thrust 0 held
}

// [abi] What the allocator did.
message AllocationResult {
  ThrusterSetpoints setpoints = 1;    // masked slots: thrust 0, held direction
  Vector3 force_n = 2;                // realized B_F u
  Vector3 torque_nm = 3;              // realized B_tau u
  uint64 flags_mask = 4;
  uint64 stages_completed = 5;        // 0..3
  uint64 iterations = 6;              // summed over the stages
}

// [abi] The seven authority LPs of §6 (lock 3).
message AuthorityRequest {
  Thrusters thrusters = 1;
  Quaternion attitude = 2;            // body to world: the signed body axes of S
  Vector3 up = 3;
  double moment_reserve_nm = 4;       // r (step 3 passes min_moment_reserve_nm)
  uint64 mask = 5;
}

// [abi] One LP pair: the attainable vertical force at one torque target.
message VerticalInterval {
  double lower_n = 1;                 // L_s
  double upper_n = 2;                 // U_s
  bool feasible = 3;                  // false: U_s = -inf, L_s = +inf
}

// [abi]
message AuthorityResult {
  VerticalInterval zero_torque = 1;
  VerticalInterval roll_pos = 2;
  VerticalInterval roll_neg = 3;
  VerticalInterval pitch_pos = 4;
  VerticalInterval pitch_neg = 5;
  VerticalInterval yaw_pos = 6;
  VerticalInterval yaw_neg = 7;
  double vertical_authority_n = 8;    // A_v = min_s U_s; 0 when any s is infeasible
  double min_holdable_n = 9;          // max_s L_s: the suit holds the reserve at weight W iff this <= W <= A_v
  uint64 flags_mask = 10;             // CAPPED or INVALID_INPUT; step 3 then keeps the last A_v (§6)
  uint64 iterations = 11;
}
```

## 4. API

**C ABI** (`ffi.h`, ABI 2.1: these are additions, and the existing calls are unchanged):

```c
enum { EXOSUIT_FAULT_FLIGHT_CONTROL = 3 };  /* exosuit_envelope_fault.message; field is the proto field number */

typedef struct exosuit_allocator exosuit_allocator;

/* OK if every setting is finite, in range against the compile-time capacities and passes rule F1
 * for these thrusters (§5); REFUSED with the first broken field in *out_fault otherwise. */
EXOSUIT_NODISCARD EXOSUIT_API exosuit_status exosuit_flight_control_check(
    const exosuit_flight_control_config *config, const exosuit_thrusters *thrusters,
    double control_dt_s, exosuit_envelope_fault *out_fault) EXOSUIT_NOEXCEPT;

/* Creates an allocator (it allocates here, and only here); REFUSED as above. */
EXOSUIT_NODISCARD EXOSUIT_API exosuit_status exosuit_allocator_create(
    const exosuit_flight_control_config *config, const exosuit_thrusters *thrusters,
    double control_dt_s, exosuit_allocator **out_allocator, exosuit_envelope_fault *out_fault) EXOSUIT_NOEXCEPT;

EXOSUIT_API void exosuit_allocator_destroy(exosuit_allocator *allocator) EXOSUIT_NOEXCEPT;

/* One allocation: three stages. No allocation, no lock, no I/O; one thread per allocator.
 * Bad input is reported in result->flags_mask (INVALID_INPUT), not as a status;
 * INVALID_ARG only for null pointers. */
EXOSUIT_NODISCARD EXOSUIT_API exosuit_status exosuit_allocator_allocate(
    exosuit_allocator *allocator, const exosuit_allocation_request *request,
    exosuit_allocation_result *out_result) EXOSUIT_NOEXCEPT;

/* The seven authority LPs (§6), warm-started per s. Same rules as allocate. */
EXOSUIT_NODISCARD EXOSUIT_API exosuit_status exosuit_allocator_authority(
    exosuit_allocator *allocator, const exosuit_authority_request *request,
    exosuit_authority_result *out_result) EXOSUIT_NOEXCEPT;
```

The thrusters are passed at create time and at check time so that rule F1 can be checked against the real
cones and gimbal rates. Each call still takes its live geometry from the request.

**C++** (`allocator.hpp`, `qp.hpp`; internal, never across the ABI):

```cpp
namespace exosuit {
inline constexpr std::size_t kThrusterSlots = 4;
inline constexpr std::size_t kMaxConeFacets = 16;
inline constexpr std::size_t kMaxIterations = 256;
inline constexpr std::size_t kMaxVars = 3 * kThrusterSlots;                   // 12
inline constexpr std::size_t kMaxInequalities = 8 * kMaxConeFacets + 37;      // 165 (C4, with the cap; step 5's lift limit)
inline constexpr std::size_t kMaxEqualities = 5;

class QpSolver {        // min 1/2 x'Hx + g'x  s.t.  A_eq x = b_eq,  A_in x <= b_in; fixed arrays, no heap
 public:
  QpOutcome solve(const QpProblem &problem, ActiveSet &warm, std::size_t max_iterations) noexcept;
};

class Allocator {
 public:
  Allocator(const exosuit_flight_control_config &config, double control_dt_s) noexcept;  // checked first
  [[nodiscard]] exosuit_allocation_result allocate(const exosuit_allocation_request &request) noexcept;
  [[nodiscard]] exosuit_authority_result authority(const exosuit_authority_request &request) noexcept;
 private:
  QpSolver solver_;
  std::array<ActiveSet, 3> stage_warm_;   // one per stage
  std::array<ActiveSet, 14> lp_warm_;     // 7 targets x (max, min)
};
}  // namespace exosuit
```

**Python:**
- `backend/flight_control.py`: `load_flight_control(path) -> FlightControlConfig`. It validates through
  `config_schema` (a non-integer count is refused, lock 5).
- `backend/safety/allocator.py`: `Allocator(config, thrusters, control_dt_s)` with `.allocate(request)` and
  `.authority(request)`, over the ctypes structs `abi.py` already builds from the manifest.

## 5. Decision F1: the facet count must leave the gimbal room

Every constraint the allocator places is checked: cones, thrust bounds, slew. If the set they define is ever
empty, the allocator has nothing to return. One case is predictable.
- **The case.** A thruster's actual direction lies in the true cone but outside the inscribed polygon. The
  setpoint must then come back inside the polygon within one tick of gimbal slew.
- **The distances.** The polygon falls short of the circle by at most θ − atan(tan θ · cos(π/N)) of angle. One
  tick's lateral reach is atan(tan(θ̇Δt)/√2), because lock 1 bounds the lateral slew by the square inscribed
  in the circle.

At the approved values, Δt = 0.01 s:

| Thruster | N = 8: gap / reach | N = 10 | N = 12 |
|---|---|---|---|
| boot (15°, 3 rad/s) | 0.0191 / 0.0212: ok | 0.0123: ok | 0.0085: ok |
| palm (25°, 4 rad/s) | **0.0295 / 0.0283: fails** | 0.0189: ok | 0.0131: ok |

**With the approved `cone_facets: 8` the palms fail.** A palm left at a mid-facet edge of its true cone (a
gust, a lag transient, or step 4's gimbal) gets an empty constraint set for that tick. That trips C3's
failsafe even though the thruster is healthy.

The proposal:
- add rule F1 to `envelope.cpp`: gap(θ_i, N) ≤ reach(θ̇_i, Δt) for every thruster, or the allocator refuses to
  arm;
- choose between two options:
  - **F1-a (recommended): `cone_facets: 10`.** It adds 8 inequality rows per solve. The 300 µs budget is
    measured, not assumed.
  - **F1-b: keep N = 8, and bound the lateral slew by an N-gon instead of a square.** Reach becomes
    atan(tan(θ̇Δt)·cos(π/N)), which gives 0.0370 rad for the palm. It costs 4(N − 4) more slew rows, 16 at
    N = 8.

Under either option, an empty set can still occur after a fault or a measurement outside the true cone. C3
handles it then.

**Decided: F1-a at `cone_facets: 12`, with lock 1's margin.** The rule `envelope.cpp` applies is
gap(θᵢ, N) + `cone_reentry_margin_rad` < reach(θ̇ᵢ, Δt) for every thruster. At margin 0.01 rad:

| Thruster | N = 10: gap + margin / reach | N = 12 |
|---|---|---|
| boot | 0.0223 / 0.0212: **fails** | 0.0185 / 0.0212: ok |
| palm | 0.0289 / 0.0283: **fails** | 0.0231 / 0.0283: ok |

So 10 facets is no fallback at this margin; it arms only with the margin under 0.0094 rad (palm). 12 met the
timing budget (§9), so no fallback was needed.

**F1's second half: back under the cap in one tick.** A thruster left on the true sphere (a measurement, a
lag transient) sits outside the umbrella cap (§6); the setpoint must come back under it within one tick of
thrust slew. The cap lies deepest under the sphere at the foot of the perpendicular to a cap plane, where its
depth is T_max (1 − 1/√(1 + κ²)). So F1 also requires, for every thruster,

  T_max,i (1 − 1/√(1 + κᵢ²)) < Ṫ_max,i Δt

| Thruster (N = 12) | cap depth | one tick of slew |
|---|---|---|
| boot | 6.87 N | 30 N |
| palm | 8.87 N | 20 N |

(T_max (1 − cos(θ/2)), 6.42 / 8.30 N, is the limit N → ∞ and understates it.) A unit test starts a palm on
the sphere at T_max and θ/2, at 24 azimuths, and gets a solvable tick back under T_max each time.

## 6. Constraints, written out (§4, made deterministic)

- **Tangent basis of a unit vector a.** Take k = the world axis least aligned with a (ties go x, then y, then
  z). Then b₁ = normalize(k × a) and b₂ = a × b₁. There are no branches on sign, so the same a always gives the
  same basis.
- **Inscribed cone.** For k = 0..N−1, with c_k = cos(2πk/N) b₁ + sin(2πk/N) b₂ built about the neutral axis
  aᵢ:

  c_kᵀ fᵢ ≤ tan θᵢ · cos(π/N) · aᵢᵀ fᵢ

  The facets' vertices lie on the true cone.
- **Thrust bounds: T_min,i ≤ aᵢᵀ fᵢ, and ‖fᵢ‖ ≤ T_max,i by an inscribed umbrella cap** (operator, 2026-12-23).
  Over each facet k, the plane through the apex T_max aᵢ and that facet's two rim vertices
  T_max (cos θᵢ aᵢ + sin θᵢ e) on the true sphere:

  aᵢᵀ fᵢ + κᵢ c_kᵀ fᵢ ≤ T_max,i,  κᵢ = tan(θᵢ/2) / cos(π/N)

  The capped polytope's vertices (the origin, the apex and the rim vertices) lie on or in the ball, so by
  convexity every feasible force does. Nothing is lost straight up or at a rim vertex; at mid-gimbal θ/2 the
  loss is 0.86 % (boot) and 2.37 % (palm). It replaces the axial bound aᵢᵀ fᵢ ≤ T_max,i, which let a thruster
  give T_max / cos θ at the cone's edge (3.5 % over on a boot, 10.4 % on a palm): step 7's exact
  ‖fᵢ‖ ≤ T_max check would have latched on it, and step 4's `ctrlrange` would have clipped it. Rows per
  thruster: N facets, N caps, T_min; `kMaxInequalities` = 8N + 37 (165 at the capacity N = 16).
- **Slew.** As lock 1: axial about d_i^a, and lateral about the tangent basis of d_i^a, with L_i from the
  lagged thrust and the floor.
  - Below `direction_epsilon_n`, d_i^a is the held direction (§4).
- **Stages.** As §4: torque, then vertical with the ‖·‖∞ torque pin, then horizontal with both pins. Each stage
  adds ε‖u − u_prev‖² in scaled variables.
  - W_τ is applied in the body frame, R diag(w) Rᵀ from `request.attitude`, so the yaw weight means yaw at any
    attitude.
- **Fixed order.** Constraints are always added slot by slot, facets first, so the same inputs give the same
  active-set sequence and bit-identical outputs.
- **Input refused** (INVALID_INPUT, nothing solved; each slot keeps its `previous` setpoint where the slot is
  unmasked, its thruster physical and that setpoint valid, else thrust 0 with its held direction; the realized
  force and torque read zero):
  - any non-finite number;
  - axes or directions off unit length by more than 1e-9;
  - a quaternion whose norm is off by more than 1e-9;
  - dt ≤ 0, or dt different from the one the allocator was created with;
  - T_min > T_max;
  - a mask bit above slot 3;
  - found by the fuzzer (§9): T_max at or below `direction_epsilon_n` (no setpoint could be non-zero, and
    1/T_max must stay bounded); one tick's gimbal step at or past π/2 (where tan wraps); an `actual` or
    `previous` thrust above T_max; scales whose squared rows would
    overflow a double.
- **Point mass (lock 2).** A lever sum Σ T_max‖r‖ at or below 1e-9 · F_s (under a nanometre on average) is
  taken as zero: τ_s = 1, so nothing divides by it.

## 7. Gates (all must pass before the step 2 PR)

| Gate | How |
|---|---|
| Unit | Native tests: basis determinism, facet geometry (vertices on the true cone), each stage's priority (saturate and check the torque holds), masked slots exact zero, held direction under ε, each C3 path, each INVALID_INPUT case |
| Oracle | Python, scipy 1.18.1 in `.venv`. Authority LPs against `linprog` (HiGHS) on the same constraints: native ∈ [HiGHS − C5 bound, HiGHS]. Stage QPs: the oracle's point (SLSQP, then an exact primal active-set refinement) proven by KKT residual ≤ 1e-10; the native point feasible on it with objective within 1e-6; every setpoint ‖f‖ ≤ T_max. Run over the §7 table's six cases on the built model's centre of mass (0.9757 m above the soles; `multi_thruster_flight.md` §9 notes 0.972 m, the analysis assumed 1.005 m), plus 500 seeded random poses, masks and demands |
| §7 table, rerun | The table is recomputed from the step 1 model and printed by the oracle test. If a verdict changes against the 2026-12-17 analysis, the test fails, and I report it before going on |
| Determinism | Same request sequence into two fresh allocators gives bit-identical results; also run under every preset |
| Fuzz | `allocator_fuzz`: hostile requests (NaN, degenerate levers, every mask, zero dt, opposed axes), 60 s like the others: no crash, no sanitizer report, and every result either flagged or passing the exact check |
| Timing | The release preset: p99.9 of one tick's 3 stages + 14 LP solves < 300 µs on this Mac, warm-started, over a seeded flight-like sequence |
| Allocation-free | `alloc_test.cpp` extended: no heap traffic in `allocate` or `authority` |
| Sanitizers and tidy | `scripts/native_check.py`: dev, asan-ubsan, tsan, release, fuzz; functions ≤ 30 lines |
| Codegen | `protocol/codegen.py --check`; ledger has additions only; struct sizes match through `exosuit_abi_struct_size` |
| Unchanged | Every existing suite: sim3d, safety, stream, aerodynamics, api, scripts, assets |

## 8. Decisions for you

1. **C1–C6**: the changes to the approved spec in §2. All six are recommended.
2. **F1**: (a) `cone_facets: 10` (recommended), or (b) an N-gon lateral slew bound at N = 8. Decided: (a) at
   12 facets (§5).
3. **`config/flight_control.yaml` for step 2**, protected from creation (D5):

   ```yaml
   allocation:
     cone_facets: 12                  # F1-a as decided; 10 fails rule F1 with the margin
     max_iterations: 128              # §9: 64 capped 12 of 5,000 random requests
     cone_reentry_margin_rad: 0.01    # lock 1
     regularization: 1.0e-6
     authority_regularization: 1.0e-5 # C5: LP optimum low by at most 0.0234 N
     torque_tolerance_nm: 0.5
     vertical_tolerance_n: 1.0
     torque_weights: [1.0, 1.0, 0.5]  # roll, pitch, yaw
     slew_thrust_floor_n: 10.0
     direction_epsilon_n: 0.5
   ```

## 9. What the build found (2026-12-23)

- **Timing.** One tick (3 stages + 14 LPs), with a cold fault transition (boot out, palm out) every 25th tick
  near saturation: thread-CPU p99.9 about 230–255 µs with the umbrella cap (155–175 µs under the axial bound),
  mean about 73 µs, against 300 µs. The gate is judged on thread CPU time; a desktop scheduler's preemption
  (one run saw a 6.5 ms stall) is printed with the wall clock but cannot fail it. What it took, all exact
  (bit-identical to the plain form):
  - the 14 LPs share one factorization and one set of equality rows: `QpSolver::prepare()` takes in the
    Hessian and equalities once, `resolve()` restarts from them with the closed-form equality point
    x = J₁R⁻ᵀb − J₂J₂ᵀg;
  - the stages and the LPs build their shared thruster rows once per call;
  - `prepare()` finds each row's nonzero span; a thruster's rows (one 3-wide block) are copied into three
    coefficient columns, so every slack and d = Jᵀn sums only the block's terms (the skipped terms are exact
    zeros), with the rows side by side.
- **The cap's cost, and its fix.** The cap doubled a cold tick's LP iterations (121 → 246 mean, 306 worst):
  traced, the dual method walks around a thruster's cap polygon a facet at a time (small violations, each a
  dual-only step) where a flat axial top let it slide. Hints fix most of it within lock 4: on a cold tick
  (a new mask), each LP takes its first hints from the zero-torque LP of its own sense, and each stage from
  the stage before it, all solved moments before on the same rows and mask. Hints only order the method's
  picks; the optimum is unchanged. Worst cold tick: 220 iterations.
- **`max_iterations` 128, not 64.** 12 of 5,000 random requests capped a stage at 64; none at 80. The worst
  call used 156 iterations over its three stages (85 with the cap and stage hints); no solve reaches 128.
- **The fuzzer found four ways a request could leave double range** (§6's last refusals), each now
  INVALID_INPUT with a unit test of its own.
- **One true degeneracy.** Where only zero thrust meets an authority target (the cones' common apex), HiGHS
  reports the point interval [0, 0] and the dual method may read it infeasible, or feasible with an interval
  of rounding's size (1.4e-6 N seen). Both mean A_v = 0; the oracle allows exactly that case, up to 1e-5 N
  above HiGHS (1e-6 N everywhere else).
- **The oracle was the one wrong once.** On a saturated request SLSQP stopped at KKT 1e-8, 4e-4 N·m from the
  stage-1 minimum (the objective is nearly flat there), and the shifted pins moved stage 3's vertical force
  by 0.0075 N. Re-solved from several starts the minimum is the native one (KKT 1e-14 to 1e-18). The oracle now
  refines every SLSQP point by an exact primal active-set method and accepts only KKT ≤ 1e-10.
- **§7 verdicts unchanged** on the built model (centre of mass 0.9757 m) at 12 facets, under the umbrella cap,
  with a 20 N·m reserve: fly, fly, fly, fly, land now, fly. A_v: 2186.1, 1796.1, 1388.7, 2156.6, 0 (a target
  infeasible), 1294.7 N. Under the axial bound first built they were 2200.0, 1839.0, 1450.0, 2200.0, 0,
  1355.3 N: that bound overstated authority by up to 4.5 % (boot out, 120 kg).


**Amended by step 3** (`step3_limiter_pipeline.md` §12): two allocator changes the limiter's exact
verification needed, both with tests, and the §7 verdicts above unchanged by them.
- **Stage anchor.** Each later stage's regularization is anchored to the previous stage's solution, not to
  the last tick's setpoints. Anchored to the last tick, the regularization pulled stage 3 up to 1 N off the
  force stage 2 had pinned, and verification refused it.
- **Snap to zero only where zero is allowed.** A thruster asked for under `direction_epsilon_n` was snapped to
  zero thrust. That broke the slew lower bound whenever T_min > 0 or the actual thrust was more than one slew
  step: at 180° roll verification refused it. It now snaps only when zero is allowed (T_min ≤ 0 and the actual
  thrust within one slew step) or when the force is exactly zero. The step 2 fuzzer missed it because its
  limit check skipped zero-thrust outputs; it now checks every healthy slot with the limiter's own
  `setpoint_within_limits`.
- **Relative pins** (decision 1, 2026-12-23). Stages 2 and 3 keep stage 1's torque within δ_τ only where stage 1
  attained τ_d and moved that axis by δ_τ or more. Elsewhere the band is `relative_torque_tolerance` of the
  axis's progress from the anchor, floored at `torque_pin_floor_nm`. Stage 3's vertical pin follows the same
  rule (`relative_vertical_tolerance`, `vertical_pin_floor_n`). Without it, inverted at zero thrust, stage 2
  gave back all of stage 1's sub-δ_τ pitch torque, and pitch 180° never recovered.
- **The authority is cached per fault mask** with the infeasible-U_s pruning (`AUTHORITY_TRUNCATED`); see
  step 3 §12, decision 2.
