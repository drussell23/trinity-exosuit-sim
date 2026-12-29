# Step 3: the limiter pipeline (attitude, allocation, A_v, verification) and the point-mass path

Status: **approved 2026-12-23**: S1–S10 as written, S7 (latched hold) over S7-b, both §9 config diffs, and the
five build locks below. Building on `feat/step3-limiter-pipeline`. It refines step 3 of `multi_thruster_flight.md` §11 (approved with locks 1–5 on 2026-12-17) on top of
step 2 (`step2_allocator.md`, merged as `c753c6e`).

Build locks (operator, 2026-12-23):
1. **Point mass: the thrusters ride the ideal body.** At low thrust a 40 N lateral slew can swing R_d by 0.1 rad
   or more in one tick, against a boot's 0.0212 rad of gimbal reach. So in `POINT_MASS` mode the `actual` and
   `previous` directions turn with the body step R_d(k) R_d(k−1)ᵀ before the allocation, as the gimbals ride
   the body. A unit test reverses the lateral force at 50–200 N and must see no infeasible tick.
2. **S7's edge cases.** A slot masked on the hold's first tick, or during the hold, is zeroed in u_v before
   scaling. If up(B_F u_v) ≤ `direction_epsilon_n` (tick 1, every slot masked, inverted), nothing divides by it:
   k ramps to 0 within slew. Slots with T_i ≤ `direction_epsilon_n` are left out of the slew bound on k, and
   k never takes a slot below its T_min. Each case has a unit test.
3. **Telemetry conditioning before the allocator** (§3a). Near-unit axes are renormalized within
   `unit_vector_tolerance`; anything further off, or non-finite, is invalid telemetry. A measured thrust up to
   `telemetry_clamp_tolerance_n` over T_max is clamped to T_max. Beyond that, or pointing outside its true cone
   by more than `cone_reentry_margin_rad`, it is a thruster fault and masks the slot.
   (Step 5a replaced both tests with the lag band: `step5_thruster_faults.md`, lock 1.)
4. **Phase margin at arming, and lagged closed-loop flights.** `envelope.cpp` refuses
   `attitude_damping_ratio` < `attitude_min_damping_ratio`, and an open-loop phase margin under
   `attitude_min_phase_margin_deg` (§5a), computed against the slowest thruster's `time_constant_s` and the
   control period. The native closed-loop cases fly with ideal actuators and again with first-order lag plus the
   gimbal rate limit: 0.9 rad bank, 180° yaw, boot out in hover, and the 120 kg offset palm-out landing.
5. **Frames and timing.** `SuitState.angular_velocity_rps` is body rates. A pitched-and-rolled unit test proves
   the controller reads it that way, and a sim3d test proves `world.state()` reports it so: MuJoCo's free-joint
   angular velocity is body-local, and `from_mujoco` only relabels its axes. `evaluate()` is timed end to end
   on thread CPU, with cold fault ticks near saturation. If it nears 300 µs, bit-identical active-facet
   pre-seeding of the caps is the next step.

Step 3 puts the step 2 allocator inside `SafetyLimiter::evaluate()`. Every tick then ends in four verified
thruster setpoints, not one net vector. The gate is native closed-loop tests, plus every existing suite still
passing. **MuJoCo still applies one net force at the centre of mass until step 4**, which adds the actuators,
the gimbals and the world adapter. Until then sim3d flies the point-mass path (S2).

## 1. What step 3 delivers

| Piece | Where | Protected |
|---|---|---|
| The fields §9.3 gives step 3 (with S3's corrections), regenerated ABI, manifest, descriptor, ledger | `protocol/**` | yes |
| Pipeline: mask, A_v, barrier on A_v, attitude, allocation, verification, land-now rule | `native/src/safety_limiter.cpp` (split into a few files under the 30-line rule) | yes |
| SO(3) attitude controller with the inertia shield and the antipodal kick (lock 4) | `native/src/attitude.cpp`, `native/include/exosuit/attitude.hpp` | yes |
| Setpoint verification (true cones, bounds, slew) and the hold-and-scale fallback | `native/src/verification.cpp` | yes |
| Envelope and flight-control rules for the new fields | `native/src/envelope.cpp` | yes |
| ABI 3.0: the new create call, the grown structs | `native/include/exosuit/ffi.h`, `native/src/ffi.cpp` | yes |
| Native tests, a test-only rigid-body plant for closed-loop flights, fuzz and timing | `native/tests/`, `native/fuzz/` | yes |
| `envelope.min_moment_reserve_nm`, `flight_control.yaml`'s `attitude` section | `config/` | yes |
| Python binding, the point-mass thrusters from the spec, the harnesses echoing setpoints | `backend/safety/`, `backend/sim3d/loop.py`, `backend/stream/` | no |

## 2. Changes to the approved spec, each with its reason

Writing step 3 against the code showed these points. Each needs your OK.

**S1. The point-mass path flies with ideal attitude.** A point mass never rotates, so its thrusters always point
straight up, and four cones (15° boots, 25° palms) can only tilt the net force so far. Measured with the 12-facet
cones and the umbrella cap:

| Vertical force | Envelope allows (0.6 rad) | Attainable upright | Max tilt upright |
|---|---|---|---|
| 500 N | 342 N sideways | 225 N | 24.2° |
| 981 N (hover, 100 kg) | 671 N | 375 N | 20.9° |
| 1500 N | 1026 N | 510 N | 18.8° |
| 1900 N | 1300 N (624 N under the 2000 N magnitude cap) | 613 N | 17.9° |

Upright, the limiter could no longer give the tilts its own envelope passes. In 3D the suit leans to get them:
§5's desired attitude leans by `lean_fraction` of the force's tilt. The point-mass model should therefore stand
for a suit whose attitude tracks perfectly. Its thrusters are given in the body frame and rotated by the desired
attitude R_d each tick. Scanned from 20 to 2000 N at 0.6 rad with `lean_fraction` 0.5, **every force that
`fit_envelope` passes is attainable, with no shortfall anywhere**. So the point-mass flights keep their
behaviour, and they still go through the one allocator.
- **Declared at arming, never inferred.** `geometry: POINT_MASS` or `LIVE`, chosen at create. A point-mass limiter
  refuses any tick whose levers are not zero (`LIMIT_INVALID_TELEMETRY`, stopped). A live limiter never treats
  zero levers as a point mass: a 3D suit whose telemetry collapsed its levers gets A_v = 0 and lands.
- **Point-mass authority** is the zero-torque interval only: A_v = U_0 and min holdable = L_0. With zero levers
  the moment reserve cannot exist, and asking for it would land every point-mass flight. Two LPs per tick, not 14.
- **No attitude controller in point mass:** τ_d = 0, and the inertia field is not read.

**S2. sim3d stays on the point-mass path until step 4.** §11 puts the world adapter (live levers from the sites,
the inertia from MuJoCo) in step 4, with the actuators that would apply the torque. Live geometry without
actuators would compute torques that nothing applies. So in step 3, `arm()` builds a point-mass limiter from
`suit_spec.yaml`'s thrusters. MuJoCo still receives `SafetyStatus.thrust_n`, now the realized net force B_F u.

**S3. Corrections to step 2's C1 field schedule.** The rule is that a field ships with the step that first fills it.
- `SafetyEnvelope` 18–19 (`thruster_fault_residual_n`, `thruster_fault_window_s`) move to **step 5**, which runs
  the residual detector. Step 3 masks a thruster only on its own `healthy` flag.
- `SuitState.centre_of_mass_m` (10) is **deferred**: nothing reads it. The levers already arrive relative to the
  centre of mass, and `position_m` is unchanged. It ships when a reader exists (the HUD in step 6, or never).
- Step 3 ships: `SuitState` 9, 11 and 12; `ThrustCommand.heading_rad`; `SafetyEnvelope` 17; `SafetyStatus` 10–13;
  `Inertia`; `Limit` 17–20; and `FlightControlConfig` 7–9 and 12–16.

**S4. The land-now rule ships with A_v, in step 3, not step 5.** The barrier plans with A_v from step 3 on, and its
math needs a positive braking deceleration. A suit that cannot hold its weight gives a non-positive one. So the
rule ships in the same step:
- **Fly** when max_s L_s ≤ W ≤ A_v, with W = m g.
- **Land now** otherwise: `MODE_FAILSAFE_LATCHED` with `LIMIT_MOMENT_RESERVE`, flying the failsafe descent upright.
- **When braking is impossible:** if brake_authority_fraction × A_v ≤ W, the floor barrier asks for all of A_v,
  marks `LIMIT_FLOOR`, and does no planning arithmetic. It falls as slowly as the thrusters allow.
- Step 5 adds detection (the residual) and the Monte Carlo. The rule itself is here.

**S5. The limiter is armed with its control period.** The allocator is built for one Δt and refuses any other
(step 2's INVALID_INPUT). The limiter measures its own dt from the clock, though.
- The allocation always plans one control period: `create()` takes `control_dt_s`.
- A tick that measures a longer gap still plans one period's thruster slew. That is conservative, because it moves
  less than the gap would allow.
- A stalled clock (dt = 0, `LIMIT_CLOCK`) holds the last verified setpoints, as today it holds the net output.

**S6. The slew and barrier plans start from the realized force.** The barrier's staircase and the net slew limit
plan from `output_`. From step 3 on, `output_` is what the thrusters make (B_F u of the applied setpoints), not
what was asked. Where the allocation falls short, the next tick then plans from the truth.

**S7. The verification fault path, made exact.** §6 says a failed check latches failsafe and scales the last
verified setpoints by one factor k ∈ [0, 1]; it does not say how k moves. Proposed:
- k follows the failsafe's vertical demand, k ← clamp(F_fs,up / up(B_F u_v), 0, 1), where u_v are the last
  verified setpoints;
- k moves each tick by at most min_i Ṫ_max,i Δt / T_i, so no thruster ever exceeds its slew;
- the directions are frozen, so attitude is not controlled on this path. It exists for solver faults only; no
  step 2 fuzz run or oracle case produced one. A capped, infeasible or invalid allocation takes it too (C3).
- **Alternative S7-b:** keep allocating every tick, and leave the hold as soon as one result verifies. It
  recovers attitude control after a one-tick fault, at the price of trusting a solver that has just failed once.
  I recommend S7 as written (latched); S7-b is yours to choose.

**S8. Reference attitude without derivatives.** Step 3 sets ω_d = 0 and ω̇_d = 0.
- R_d is rebuilt each tick from F_d and the heading, which are command-rate signals with no defined derivative.
  Differentiating them would amplify sensor noise.
- The feedforward term then reduces to ω × J_c ω plus `limb_torque_feedforward_nm`. That field is zero until
  step 4, whose world adapter fills it.
- **Failsafe heading:** the failsafe holds the last accepted command's heading, or 0 before any command. It never
  reads a heading off a tumbling body.

**S9. ABI 3.0.** The change is incompatible:
- `SuitState`, `ThrustCommand` and `SafetyStatus` grow;
- `exosuit_limiter_create` gains the flight-control config, the thrusters, the period and the geometry mode.

The binding's `ABI_MAJOR` goes to 3, as for the braking horizon at 2. The allocator's step 2 calls stay as they
are.

**S10. Timing.** `evaluate()`'s budget was 10 µs at p99.9; it is now the step 2 budget, **300 µs at p99.9 for the
whole tick**. That covers attitude, 3 stages, 14 LPs and the check, including cold fault-transition ticks
(lock 5). The old 10 µs test is retired: the screen-only paths (stopped, clock stall) keep a 10 µs check of their
own.

## 3. One tick, in order

Steps 1–4 and the net-force interlocks are unchanged except where marked.

1. **Clock** (S5), **screen** and **health**, as today. Then **conditioning** (§3a, lock 3). Telemetry validity now also covers:
   - every thruster field finite;
   - axes unit within 1e-9;
   - ratings equal to those armed with;
   - in point mass, zero levers;
   - in live mode, the inertia passes the shield (§5, else `LIMIT_STATE_INVALID`: thrust refused, stopped).
2. **Mask**, new. Bit i is latched when slot i reports `healthy = false`, and cleared only by `reset_estop` with all
   four healthy. A new bit marks `LIMIT_THRUSTER_FAULT`.
3. **Authority**, new. Live mode runs the 7 LP pairs at `min_moment_reserve_nm` (§6 lock 3); point mass runs the
   zero-torque pair.
   - A capped LP keeps the last A_v and marks `LIMIT_ALLOCATION`. On the first tick there is no last A_v, so it is
     0, which fails closed.
   - The land-now rule (S4) is applied here.
4. **Target**, as today: brain, watchdog/attitude failsafe or latched failsafe.
5. **Braking barrier**, planning on A_v (§4), then **fit_envelope** and the **net slew**, as today, from the
   realized output (S6). The result is F_d.
6. **R_d**, new: lean toward F_d and face the heading (§5). Point mass stops here for attitude: τ_d = 0.
7. **τ_d**, new, live mode only: the geometric controller (§5).
8. **Allocation**, new: the step 2 allocator with F_d, τ_d, the mask, the measured thrusters as `actual`, and the
   last applied setpoints as `previous`.
   - Unattained torque, vertical or horizontal marks `LIMIT_ALLOCATION`. That is shaping: the verdict is LIMITED.
9. **Verification**, new (§7). On a pass, the setpoints apply and `output_` = B_F u. On a fail, or on a capped,
   infeasible or invalid allocation, it takes S7's hold-and-scale, latched.
10. **Status**: the existing fields plus `applied`, the realized torque, the mask and A_v.

### 3a. Conditioning (lock 3), every tick before the allocator

- Neutral axes within `unit_vector_tolerance` of unit length are renormalized. Further off, or non-finite, is
  invalid telemetry. The attitude quaternion passes the envelope's `max_quaternion_norm_error` check, as today,
  and the allocator gets it normalized.
- A measured thrust vector m gives the actual thrust ‖m‖ and direction m/‖m‖. Under `direction_epsilon_n`, the
  slot keeps its last applied direction (step 2's held direction). In point mass, the direction then turns with
  the body step (lock 1).
- (Replaced by step 5a's lag band.) ‖m‖ ≤ T_max + `telemetry_clamp_tolerance_n` is clamped to T_max. Above that, or with the direction outside the
  true cone by more than `cone_reentry_margin_rad` (rule F1's margin, so a direction inside it can always
  re-enter in one tick), the slot is masked with `LIMIT_THRUSTER_FAULT`.
- The ratings must equal those armed with, bit for bit. Otherwise it is invalid telemetry.

## 4. The barrier on the real authority

- **Floor deceleration:** b = brake_authority_fraction × (min(max_thrust_n, A_v)/m − g). With every thruster
  healthy, A_v (2186 N upright) is above the envelope's 2000 N, so every existing barrier number is unchanged. A
  failed boot (A_v 1388.7 N) brakes earlier, by construction.
- **Ceiling deceleration:** b = fraction × (g − max(min_thrust_n, L)/m), where L is the largest lower bound the
  authority LPs report (above 0 whenever the reserve needs some thrust to make its moment).
- **Reaction time** uses the slew min(max_thrust_slew_n_per_s, Σ healthy Ṫ_max,i). Today that is 4000 against
  10000 N/s, so it is unchanged until a fault.
- **No braking possible** (S4): ask for all of the braking authority and mark `LIMIT_FLOOR`.
- **Landing now (found while building).** When the reserve is lost, A_v is 0 (some reserve target is
  infeasible), yet the suit can still make U_0 at zero torque: about 1800 N for the 120 kg offset palm-out
  case. A barrier planning on 0 would let it fall. So the barrier plans on A_v while flying, and on U_0 while
  landing now (0 only if the zero-torque LP itself is infeasible).

## 5. Attitude (live mode)

- **Desired attitude R_d:**
  - Body up b_y leans from world up toward F̂_d by `lean_fraction` × tilt(F_d), about e_up × F̂_d. A force under
    `direction_epsilon_n` gives no lean.
  - Heading ψ about world up: forward h = (sin ψ, 0, cos ψ), with 0 facing world +Z.
  - b_z = normalize(h − (h·b_y) b_y), and b_x = b_y × b_z (body x left, y up, z forward, as the step 2 weights).
  - R_d = [b_x b_y b_z]. The lean never exceeds `lean_fraction` × `max_tilt_rad` < 90°, so h never lies along b_y.
- **Errors:** the geodesic error e_R = log(R_e)^∨ = θ u with R_e = R_dᵀR (operator decision 2026-12-24, §12;
  it replaced ½(R_e − R_eᵀ)^∨ = sin θ u), and e_ω = ω (body rates, S8):
  - v = ½(R_e − R_eᵀ)^∨, c = clamp(½(tr R_e − 1), −1, 1), θ = atan2(‖v‖, c), accurate near 0 and π;
  - θ < `log_series_angle_rad`: e_R = (1 + θ²/6 + 7θ⁴/360) v (no 0/0; `envelope.cpp` keeps the threshold where
    the dropped θ⁶ term is under rounding);
  - tr R_e < `antipodal_trace`: e_R = θ a, with a the eigen-axis column of sym(R_e) − c I = (1 − c) a aᵀ (exact at
    any θ), signed along v while ‖v‖ ≥ `antipodal_error_floor` (continuous with the general branch) and with its
    fixed sign below that (at π itself);
  - otherwise e_R = (θ / ‖v‖) v.
  For small errors e_R matches ½(R_e − R_eᵀ)^∨ to second order, so the gains and §5a's margin are unchanged.
- **Torque:** τ_body = −K_R e_R − K_ω e_ω + ω × J_c ω + Rᵀ τ_ff, with K_R = ω_n² J_c and K_ω = 2ζω_n J_c.
  Then τ_d = R τ_body (world, for the allocator).
- **Inertia shield (lock 4), before any gain:** J_c = Rᵀ J_w R from the six fields must be finite, Cholesky with
  every pivot ≥ `min_principal_inertia_kgm2`, and each principal moment ≤ the sum of the other two within
  `inertia_triangle_tolerance`. Otherwise thrust is refused with `LIMIT_STATE_INVALID` (20), on the non-finite
  state path.
- **No antipodal kick.** Lock 4's kick (`multi_thruster_flight.md` §5) covered sin θ's dead zone at π. The
  geodesic error is π along the deterministic eigen-axis there, so the kick and its `antipodal_kick` field are
  gone (field 14 is now `attitude_log_series_angle_rad`; neither was ever on main).
- **The attitude failsafe** (tilt > `max_tilt_rad` or rate > `max_angular_rate_rad_s`) still flies MODE_FAILSAFE.
  It now actually rights the suit: R_d is upright at the held heading, since its F_d is near vertical.

### 5a. Phase margin (lock 4)

Per axis, after the gains' J_c scaling, the loop is the double integrator 1/s² under the PD law
ω_n² + 2ζω_n s, behind the slowest thruster's first-order lag 1/(τs + 1) and one control period of delay
e^{−sΔt} (half a period for the zero-order hold, half for the measurement-to-actuation latency):

  L(jω) = (ω_n² + j 2ζω_n ω) e^{−jωΔt} / (−ω² (1 + jτω))

|L| falls monotonically, so the crossover ω_c (|L| = 1) is found by bisection in fixed steps. The margin is
PM = atan(2ζω_c/ω_n) − atan(τω_c) − ω_cΔt. At ω_n = 4, ζ = 0.9, τ = 0.05 s and Δt = 0.01 s,
ω_c ≈ 7.1 rad/s and PM ≈ 49°. The gimbal's rate limit is not linear; the lagged closed-loop flights cover it.

## 6. Verification (exact, every tick)

For each healthy slot i, against the true values (not the facets), with tol = `verification_tolerance` × T_max,i:
- inside the true cone: the part of f_i across a_i is at most tan θ_i × (a_i·f_i) + tol;
- T_min,i − tol ≤ a_i·f_i, and ‖f_i‖ ≤ T_max,i + tol;
- (step 4f-0 widened this for the thrust lag: `step4_lag_aware_landing.md` §7, L-1)
- lock 1's slew about the conditioned actual direction d_i: d_i·f_i within T_actual ± Ṫ_max,i Δt (± tol), and each
  of the two tangent components at most max(T_actual − Ṫ_max,i Δt, `slew_thrust_floor_n`) × tan(θ̇_i Δt)/√2 + tol;
- every number finite, every direction unit.

Every masked slot must be exactly 0. These are exactly the physical limits the allocator's rows encode. The
slew bounds the force along the actual direction and across it, not ‖f‖: the across part may legally change the
magnitude by more than one slew step at mid thrust. It is step 2's fuzz checker (`check_limits`), moved into
`native/src/` so the limiter and the fuzzer run the same code. The check allocates nothing and costs well
under 1 µs.

## 7. Proto diff (`protocol/exosuit/v1/suit.proto`, additions only)

```proto
message SuitState {                       // fields 1-8 unchanged
  Thrusters thrusters = 9;                // live mode: world frame about the CoM; point mass: body frame, zero levers
  Inertia inertia_kgm2 = 11;              // about the CoM, world frame; live mode only (point mass: not read)
  Vector3 limb_torque_feedforward_nm = 12; // world; zero until step 4's world adapter fills it
}                                         // 10 (centre_of_mass_m) deferred (S3)

message ThrustCommand {                   // fields 1-2 unchanged
  double heading_rad = 3;                 // facing about world up; 0 faces +Z (S8)
}

message SafetyEnvelope {                  // fields 1-16 unchanged; 18-19 ship in step 5 (S3)
  double min_moment_reserve_nm = 17;      // moment kept on every axis while holding weight; below: land now
}

// [abi] Inertia about the centre of mass, world frame (upper triangle).
message Inertia { double xx = 1; double yy = 2; double zz = 3; double xy = 4; double xz = 5; double yz = 6; }

message FlightControlConfig {             // step 2's fields unchanged; attitude_* fields load from `attitude:`
  double attitude_natural_frequency_rad_s = 7;
  double attitude_damping_ratio = 8;
  double attitude_lean_fraction = 9;      // (0, 1): body lean as a share of the force's tilt
  double attitude_antipodal_trace = 12;
  double attitude_antipodal_error_floor = 13;
  double attitude_log_series_angle_rad = 14;
  double attitude_min_principal_inertia_kgm2 = 15;
  double attitude_inertia_triangle_tolerance = 16;
  double telemetry_clamp_tolerance_n = 19;    // lock 3: measured thrust this far over T_max is clamped
  double unit_vector_tolerance = 20;          // lock 3: axes this near unit length are renormalized
  double attitude_min_phase_margin_deg = 21;  // lock 4
  double attitude_min_damping_ratio = 22;     // lock 4
  double verification_tolerance = 23;         // §6: relative to T_max, the solver's rounding allowance
}

// [abi] How the limiter reads thruster geometry (S1). Not a config value: the caller's model decides it.
enum ThrusterGeometry {
  THRUSTER_GEOMETRY_UNSPECIFIED = 0;      // refused
  THRUSTER_GEOMETRY_LIVE = 1;             // world frame from the live pose, every tick
  THRUSTER_GEOMETRY_POINT_MASS = 2;       // body frame, zero levers, turned by R_d (ideal attitude)
}

message SafetyStatus {                    // fields 1-9 unchanged; thrust_n is now the realized B_F u (S6)
  ThrusterSetpoints applied = 10;
  Vector3 torque_nm = 11;                 // realized torque about the CoM, world (0 in point mass)
  uint64 thruster_fault_mask = 12;        // bit i: slot i masked (boot_l=0, boot_r=1, palm_l=2, palm_r=3)
  double vertical_authority_n = 13;       // A_v the barrier planned with this tick
}

enum Limit {                              // 0-16 unchanged
  LIMIT_ALLOCATION = 17;                  // wrench not fully attainable (shaping), or a solver fault (latched)
  LIMIT_THRUSTER_FAULT = 18;              // a thruster is masked
  LIMIT_MOMENT_RESERVE = 19;              // the masked suit cannot hold weight with the reserve: landing now
  LIMIT_STATE_INVALID = 20;               // live inertia not finite, positive definite and physical: thrust refused
}
```

## 8. API

**C ABI 3.0** (`ffi.h`). The allocator calls are unchanged. The limiter's create becomes:

```c
/* Arms a limiter. REFUSED (with *out_fault) if the envelope fails exosuit_envelope_check, the config or
 * thrusters fail exosuit_flight_control_check, geometry is UNSPECIFIED, or max_thrust_n exceeds the
 * thrusters' summed max_thrust_n. Allocates here, and only here. */
EXOSUIT_NODISCARD EXOSUIT_API exosuit_status exosuit_limiter_create(
    const exosuit_safety_envelope *envelope, const exosuit_vehicle_params *vehicle,
    const exosuit_flight_control_config *flight_control, const exosuit_thrusters *thrusters,
    double control_dt_s, exosuit_thruster_geometry geometry,
    exosuit_limiter **out_limiter, exosuit_envelope_fault *out_fault) EXOSUIT_NOEXCEPT;
```

`evaluate`, `request_estop` and `reset_estop` keep their signatures over the grown structs. `reset_estop`
also needs all four thrusters healthy to clear the mask.

**Python:**
- `SafetyLimiter(envelope, vehicle, flight_control, thrusters, control_dt_s, geometry)`.
- `point_mass_thrusters(spec)` builds the body-frame, zero-lever slots from `suit_spec.yaml`, through
  `skeleton.thrusters`.
- `Telemetry` gains per-slot health. The harnesses (`flight_harness.py`, `sim3d/loop.py`, the stream runner) echo
  last tick's `applied` as `measured_thrust_n`: ideal actuators until step 4 adds the lag.
- Commands become `(sequence, thrust_n, heading_rad)`. Heading defaults to 0 for the existing brains.

## 9. Config diffs (protected)

`config/safety_envelope.yaml`, one field:

```yaml
min_moment_reserve_nm: 20.0      # D3: moment kept on every axis while holding weight; below: land now
```

`config/flight_control.yaml`, three allocation keys (locks 3 and §6) and a new section (values from §9.4,
approved 2026-12-17). The proto names the attitude fields `attitude_*`, and the loader reads them from the
`attitude:` section without the prefix:

```yaml
allocation:                         # (step 2's keys unchanged)
  telemetry_clamp_tolerance_n: 2.0  # lock 3: over T_max by at most this is rounding or noise: clamped
  unit_vector_tolerance: 1.0e-6     # lock 3: an axis this near unit length is renormalized
  verification_tolerance: 1.0e-7    # §6: step 2's fuzz allowance, relative to T_max
attitude:
  natural_frequency_rad_s: 4.0
  damping_ratio: 0.9
  lean_fraction: 0.5                # S1: 0.5 makes the point mass attain every force the envelope passes
  antipodal_trace: -0.999
  antipodal_error_floor: 1.0e-3
  log_series_angle_rad: 1.0e-4
  min_principal_inertia_kgm2: 0.5
  inertia_triangle_tolerance: 1.0e-6
  min_phase_margin_deg: 40.0        # lock 4: 49 deg at these gains, 0.05 s lag and 0.01 s period
  min_damping_ratio: 0.7            # lock 4
```

Rules in `envelope.cpp`:
- every value finite;
- ω_n > 0, ζ ≥ `min_damping_ratio`, and the phase margin (§5a) ≥ `min_phase_margin_deg`;
- 0 < lean_fraction < 1;
- −1 < antipodal_trace < 0;
- the floor, `log_series_angle_rad` and the tolerances positive, and (31/15120)·`log_series_angle_rad`⁶ ≤ machine
  epsilon (the series' first dropped term under rounding);
- §12: each pin floor under its full band, `authority_cache_geom_tol` ≤ `unit_vector_tolerance`;
- min_moment_reserve_nm > 0;
- max_thrust_n ≤ Σ T_max,i (checked at create, with the thrusters).

## 10. Gates (all green before the step 3 PR)

| Gate | How |
|---|---|
| Unit | Lock 1's low-thrust lateral reversal (50–200 N, point mass): no infeasible tick; lock 2's three S7 cases; lock 3's conditioning (renormalize, clamp, fault); lock 4's phase-margin refusal; lock 5's pitched-and-rolled body rates; pipeline order; mask latch and reset; land-now both ways; barrier on A_v (a failed boot starts braking higher); no-braking path; S5 clock cases; S6 output; verification cases each failing once; S7's k within slew, monotone to the failsafe demand; R_d construction; e_R; the inertia shield's three refusals; the antipodal axis and sign deterministic |
| Native closed loop | A test-only 6-DOF rigid body (no MuJoCo) with N-120's thruster geometry, flown through `evaluate()` with ideal actuators. Cases: hover; climb, translate, land; 180° heading change (short way, no unwinding); the attitude failsafe from a 0.9 rad bank; recovery from 3.09 rad and from exactly 180.000° about yaw, roll, pitch and a skew axis; boot out in hover keeps flying; 120 kg offset with a palm out lands upright (`LIMIT_MOMENT_RESERVE`); bad inertia refuses thrust; the §6 proof obligation (over-demand, ceiling barrier, saturation: realized torque = τ_d within δ_τ whenever attainable). Lock 4: the bank, the 180° yaw, the boot out and the 120 kg palm out again with first-order lag and the gimbal rate limit |
| Point mass | `backend/safety` (the limiter flown with the real flight model), sim3d, stream and the landing sweep (432 since decision 3): same pass criteria. Flights may differ by the allocator's regularization (mN), and every difference is reported |
| Unchanged | aerodynamics (the 2D suite), api, electrical, assets, scripts, node, `codegen --check` |
| Fuzz | `limiter_fuzz` widened to the new fields: output finite, verified or held, STOPPED means 0, masked slots 0 |
| Timing | `evaluate()` p99.9 ≤ 300 µs (S10), with cold fault ticks near saturation; screen-only paths ≤ 10 µs |
| Allocation-free, sanitizers, tidy | `alloc_test` covers `evaluate()`; `scripts/native_check.py` on every preset |

## 11. Decisions for you

1. **S1–S10**, the changes in §2. All are recommended. S1 (ideal-attitude point mass) and S2 (sim3d on it until
   step 4) shape everything else.
2. **S7 or S7-b** for a verification fault. S7 latches the hold; S7-b retries every tick. S7 is recommended.
3. **The config diffs in §9**, both protected files.

## 12. Found while building (for review before the PR)

**Changes to the approved design, each with its root cause:**
- **The authority LPs run in the upright body frame.** In the current pose they gave A_v = 0 at a bank of
  0.6 rad or more (the reserve's vertical target is world up, which banked cones cannot all reach), so the
  0.9 rad bank latched land-now on its first tick. Solved against R_d(k−1) instead, A_v dipped during the
  recovery and latched it again. Upright body frame means the thrusters in body coordinates (point mass: the
  ideal body; live: the measured R), identity attitude, up = body up: the authority the suit has once righted,
  which is what the barrier and the land-now rule are about.
- **LIVE held directions start from the first conditioned body.** They started as the world-upright armed
  axes, so a suit armed banked had zero thrust as its only verified allocation.
- **A stalled clock skips the authority LPs** (S5 already holds the output): 50 µs → 0.5 µs on that path.
- **A non-finite `heading_rad` stops the suit** (INVALID_COMMAND), as any other non-finite command field.
- **Step 2's allocator, twice:** the stage anchor and the snap-to-zero rule (`step2_allocator.md`, amended).

**The operator's decisions (2026-12-23), as built:**

The five changes above are approved. `allocator_fuzz` already checks every healthy slot, zero-thrust ones
included, against the exact limits. `limiter_fuzz` never skipped them, and its header now says so.

1. **Pitch 180° from zero thrust: a relative pin, not a smaller δ_τ.** Inverted, every thrust pushes down, so
   stage 2 (vertical) wants T = 0. From zero thrust the lateral box allows under 0.5 N·m of pitch torque per
   tick, within `torque_tolerance_nm`, so stage 2 could give it all back. Stages 2 and 3 now keep stage 1's
   torque within a band per world axis (`pin_band`, `allocation_geometry.cpp`):
   - **The full band** (δ_τ = `torque_tolerance_nm`) where stage 1 attained τ_d and moved that axis by δ_τ or more.
   - **Otherwise** `min(δ_τ, max(torque_pin_floor_nm, relative_torque_tolerance · |progress|))`, where progress
     is stage 1's torque less the stage anchor's. With 0.1, stage 2 keeps at least 90 % of stage 1's progress.
   - **Normal attained hover keeps the full band**, never a `0 ≤ τ ≤ 0` equality.

   **The same pattern was on stage 3's vertical pin**, so the same rule now applies there. On the oracle's 306
   chains, 3 had stage 2 unattained with under 1 N of vertical progress, and stage 3 gave back the full 1.0 N.
   This takes **two keys the decision did not name**: `relative_vertical_tolerance` (0.1) and
   `vertical_pin_floor_n` (1e-3 N), both in `flight_control.yaml`. `envelope.cpp` checks each floor < its
   full band.

   Measured in `closed_loop_test` (300 m to fall):

   | Case | Nominal after | Height left |
   |---|---|---|
   | Pitch 180°, ideal | 4.44 s | 124 m |
   | Pitch 180°, lagged | 5.52 s | 3.25 m |
   | Roll | about 1.8 s | |
   | Skew | 2.6–2.9 s | |

   Every case passes. **Lagged pitch is marginal**, and its slowness is the attitude law's, not the
   allocator's. e_R has magnitude sin φ, so near π it grows at only λ = ω_n(√(ζ²+1) − ζ) = 1.78 /s. A probe
   using the angle (log-map) error, e·φ/sin φ, recovered pitch in about 2.4 s ideal and lagged, losing 30–48 m.
   That would change the approved law in `attitude.cpp`, so it is left for the operator.

2. **The authority is cached per fault mask** (`Allocator::authority`). There are 16 fixed slots, one per mask
   0–15, inside the allocator (no heap). `prime()` fills them when `SafetyLimiter` is created, from the armed
   geometry in the upright frame. Each slot holds its request, its result and its own 14 LP warm starts.
   - **A hit** returns the cached result with `iterations = 0`. A hit needs the same reserve, up and attitude
     exactly, every healthy slot's ratings exactly, and its lever and axis within `authority_cache_geom_tol`
     (1e-9, ∞-norm). Masked slots are not part of the key.
   - **A miss** solves warm from that mask's own sets and refreshes the slot. A capped result is not cached.
     There is never cross-mask reuse. A mask that was never solved, which cannot happen after `prime()`, takes
     its hints from its own zero-torque LP, as before.
   - **The infeasible-U_s pruning is built.** The first infeasible U_s ends the solve: A_v = 0 by S4 whatever
     the rest give. Its L_s and every later target are left unsolved (infeasible, 0), and the new
     `ALLOCATION_FLAG_AUTHORITY_TRUNCATED` (7) says so. A_v and min_holdable are bit-identical. The oracle
     checks the flag and that nothing is solved after the stop.
   - **The analytic L_0 = 0 pruning is NOT built: it is not bit-identical.** Where every healthy T_min is 0
     and every cone lies above the horizontal, the LP's L_0 is 1.09e-8 N (`0x1.77p-27`), not 0. Over 400
     probe ticks, 298 zero-torque intervals and 260 min_holdable values differed. The decision required
     bit-identity, so it was measured and dropped.

   Timing, thread CPU, release, quiet machine:

   | Path | p99.9 | Max |
   |---|---|---|
   | LIVE `evaluate()`, cold fault cycle every 25 ticks (S10 gate) | 117–119 µs (was 323–339) | 141–155 µs |
   | Point mass | 45–49 µs | |
   | Forced miss: moving limbs, every lever drifts 0.1 mm a tick (reported for step 4, not gated) | 405 µs | 515 µs |
   | Allocator gate: allocate + authority, every tick a miss | 182 µs | |

   On moving limbs, each miss takes 75 iterations on average (108 max), and a mask change 91 (136 max).
   Step 4, which moves the limbs, owns that budget.

3. **4 ms is out of the sweep grid** (`TICKS_S = (0.010, 0.020)`). `cone_facets` stays 12,
   `cone_reentry_margin_rad` stays 0.01, and F1 stays single-tick. `allocator_test` checks that a 4 ms
   tick is refused (`test_rule_f1_refuses_a_4_ms_tick`).

**The operator's second round (2026-12-24), as built:**

- **Truncated targets are one explicit encoding.** `kNoInterval` (`allocator.cpp`) is {0, 0, infeasible}. It is
  written to every target before the solve, and `solve_target` returns it for an infeasible one, so a truncated
  target is bit-for-bit an infeasible one. The operator suggested ±∞ bounds. 0 is kept because every output must
  stay finite (the fuzzers and the stream encoder check this), and `feasible` false already says not to read
  the bounds. `allocator_test` checks every target from the stop on.
- **The geodesic attitude error** (§5) replaced sin θ u and lock 4's kick. Measured in `closed_loop_test`, 300 m to
  fall:

  | Case | Nominal after (was) | Altitude (was) |
  |---|---|---|
  | Pitch 180°, ideal | 1.94 s (4.44 s) | 299.05 m (124.4 m) |
  | Pitch 180°, lagged | 2.60 s (5.52 s) | 294.31 m (3.25 m) |
  | Roll | 1.52 / 1.66 s (1.75 / 1.88 s) | |
  | Skew | 1.11 / 1.38 s (2.64 / 2.92 s) | |

  - **Overshoot is measured against a reference that holds still.** Each case is flown again with a vertical-only
    brain, and the error is taken to the upright attitude that brain asks for. Every case settles under 0.01 rad
    with at most 0.034 rad of overshoot (lagged pitch, about 1.9°); all others are under 0.008 rad. The test
    requires under 0.05 rad.
  - **Measured against each tick's R_d instead, the error rises for two reasons that are not overshoot.** When
    the position brain turns its horizontal correction on, R_d moves at about 6 mrad per tick. And at the top of a
    climb, F_d falls to a few newtons and its sub-newton lateral residue swings the lean, while the body stays
    upright (tilt 0.002 rad).
  - **The eigen-axis is now exact at any angle**, taken from sym(R_e) − cos θ I. Lock 4's ½(sym(R_e) + I) is
    exact only at π, and across the stitch zone it skewed the axis by (1 + cos θ)/(1 − cos θ).
  - **The decision's second antipodal test, θ > π − 1e-3, is already inside** tr R_e < −0.999 (θ > π − 0.0316),
    so it has no key of its own.
  - **Timing:** LIVE p99.9 114–127 µs. The moving-limb miss benchmark reads 428–442 µs; it is step 4's budget,
    logged in `multi_thruster_flight.md`.
- **Near-weightless settling in the sweep** (operator's tightened option (c)). The sweep's grid and criteria
  moved to `config/landing_sweep.yaml`, which the script validates. A landing may leave the floor after
  touchdown only when all three hold:
  - the brain asks at least 0.98 of the weight on every tick from touchdown on;
  - the suit's gap to the floor stays within 1.0 mm while off it;
  - the suit climbs no faster than 0.015 m/s at any tick after touchdown.

  Every other lift-off still fails. `scripts/tests/test_landing_sweep_3d.py` covers each edge.

  **The gap is measured, not the ground point.** Judged on the ground point's height, 3 of the 7 still failed
  (1.25–1.37 mm). The ground point sits pressed into the soft contact at rest and rides up as the boots rock, so
  it overstated the lift. Measured directly, the gap to the floor was 0.38–0.50 mm. `BodyState` now carries
  `floor_gap_m`: the nearest collision geom's distance along the floor normal, from the closed-form lowest point
  of each capsule and box. It equals MuJoCo's `mj_geomDistance` to 1e-12 (`test_world.py`), and `SuitWorld`
  refuses any other collision shape. The two bounds are not tied to each other: leaving the floor at 0.015 m/s
  against 99.5 % hover's 0.05 m/s² would coast 2.3 mm, so the 1.0 mm gap is the tighter bound. Option (b), a
  weight-on-wheels touchdown cutback, is its own future step. The contact values in `suit_spec.yaml` are
  unchanged.

**The 648-landing sweep** (`scripts/landing_sweep_3d.py`'s grid, flown on this branch and on main `c753c6e`
one after the other, same driver):

| | main | this branch |
|---|---|---|
| Armed | 648 | 432: the 216 at a 4 ms tick are refused by rule F1 (decision 3) |
| Failed | 15 (8 at 4 ms, 7 at 10/20 ms) | 7, the same 7 cases as main's at 10/20 ms |
| Fastest touchdown | 0.5001 m/s | 0.5004 m/s (limit 0.5, 1 % margin) |
| Largest final tilt | 0.2204° | 0.2204° |

- **The verdict is the same in all 432 cases both fly.** The 7 failures are main's own, unchanged: a constant
  99.5 % hover brain (and 99 % at 4 ms on main) at 6000 N/s slew or more rebounds off the contact after a
  0.5 m/s touchdown and drifts up, while thrust stays at the command, under the weight. They predate step 3;
  the sweep has not been all-green on the current body.
- **Touchdown speeds differ by up to 0.038 m/s** (239 cases over 1 mm/s; final tilt within 1.4e-7°). The
  first difference is the allocator's 0.4 mN on tick 1 (200 against 199.9996 N), the regularization the spec
  foresaw. The floor barrier then chatters bang-bang near contact (1641 and 1841 N on alternate ticks) and
  amplifies it: 2 mm/s at most at a 10 ms tick and 2000 N/s, 38 mm/s at 20 ms and 10 000 N/s.
