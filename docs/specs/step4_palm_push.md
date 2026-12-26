# Step 4d+: the palms' opposing push

2026-12-26. Follows `step4_mujoco_flight.md` §6.4 and §5.3 ("gimbal splay on hard throttle cuts"). **Approved by
the operator 2026-12-26** (§9). Numbers in §1-§6 come from a prototype built in a scratch copy, on commit `915e2cc`.

## 1. Root cause

Four thrusters make 12 force components; the wrench fixes 6. The other 6 (the null space) are thrust the wrench never
sees, such as two palms pushing against each other. Stage 1 only pulls toward the last tick's answer, so whatever enters
the null space stays there:
- limbs moving in flight: opposed arms for 60 s, lagged, take the palm push from 11 to 34 N;
- a hard throttle cut: the gimbals stay splayed, and lagged flips overshoot by up to 0.045 rad;
- a plain hover: the split depends on history. Boot/palm thrust settles at 196/294 N lagged and 403/88 N ideal.

## 2. The fix: the anchor's null-space part decays

Before stage 1, with W the 6 x n scaled wrench map of the healthy thrusters and x_prev the last setpoints (scaled):

    anchor = x_prev - g (I - W^+ W) x_prev,    g = 1 - exp(-dt / tau)

- Only thrust that cancels out is drawn down, toward the least total effort. W anchor = W x_prev, so the pull asks for
  no change of force or torque.
- The Hessian, the constraints and the number of solves are unchanged; H stays strictly positive definite.
- I - W^+ W comes from Gram-Schmidt (two passes) on W's six rows, in fixed arrays: no heap, no branch on time. A row
  that depends on the others is skipped, so a failed thruster or a point mass needs no special case.
- Stages 2 and 3 keep their anchors. `tau` is a time, so the tick rate does not change the behaviour.

## 3. What was measured

Opposed arms, 60 s, lagged; flips are `closed_loop_test`'s 90 cases, worst lagged overshoot.

| Version | Palm push at 0 / 20 / 60 s, N | Tilt, rad | Flips, rad | `closed_loop_test` |
|---|---|---|---|---|
| today | 11 / 18 / 34 | 0.0197 | 0.0448 | passes |
| lateral term in the Hessian, every stage, 1 s | 0 / 2 / 1 | 0.0311 | 0.0326 | **2 failures** |
| lateral pull on the anchor, 1 s | 0 / 3 / 1 | 0.0200 | 0.0340 | **1 failure** |
| absolute term in the Hessian, every stage, 1 s | 1 / 1 / 1 | 0.0044 | 0.0032 | **1 failure** (unwinding) |
| whole anchor decays, 0.5 s | 1 / 1 / 1 | 0.0043 | 0.0030 | passes; 5 `limiter_test` and 2 `pipeline_test` failures |
| **null space only, 0.5 s (proposed)** | 1 / 1 / 1 | 0.0043 | 0.0028 | passes; 3 `limiter_test` failures (§5) |

The lateral term removes the push but not the splay: it leaves the split between boots and palms free. The absolute
term is the one that works; applying it to the null space alone keeps it from pulling on the wrench.

**tau = 0.5 s.** Worst lagged flip: 0.003 rad from 0.1 to 1 s, 0.015 at 2 s, 0.035 at 4 s. 0.5 s is half the largest
value that still does the whole job.

The six 4d flights (20 s; tuck 10 s) at 0.5 s: tilt at most 0.0043, drift at most 0.082 m (60 s opposed: 0.094), exact
solves at most 9 % (23.4 % today), no limit acted. Allocator, pipeline, authority, ground idle, FFI and allocation tests
pass.
Timing p99.9: T1 62, T2 110, T3 155 us, as today.

## 4. What changes in flight

- **Hover moves to the boots:** 403 N per boot and 88 N per palm, always, instead of 196/294 on lagged thrusters. Total
  thrust is the same 981 N. Ideal jet power (T^1.5 / exit diameter) falls by about 10 %, and each arm carries 206 N less.
- **A failed palm costs less:** height lost 0.07 m against 0.29, tilt 0.007 rad against 0.036.
- **A failed boot costs more:** height lost **0.41 m against 0.08**, because the boot was carrying more. Tilt is the
  same (0.011), and the suit stays nominal. Measured at 10 m, lagged, for 6 s.

## 5. Three `limiter_test` checks need a tolerance (decision 2)

Where thrusters sit on a limit, the null space is not free, and the pull leaves a trace of the regularization in the force:

| Check | Tolerance now | Worst measured (0.5 s; 1 s) | Proposed |
|---|---|---|---|
| max thrust, 2,000 N | 1e-9 N | 1.6e-5; 1.0e-3 N | 2e-3 N |
| sideways cut to the tilt cone | 1e-6 N | 1.2e-4; 5.9e-5 N | 2e-3 N |
| a command already met: "exactly zero" | 0 | 2.3e-13 N | 1e-9 N |

`verification_tolerance` and every flight limit stay as they are.

## 6. The exact solve that repeats on a held pose

The first tuck (hips -0.24, knees +0.4) asks for the exact answer on every held tick because the certificate's least lift
is above the weight. `authority_deadband_low_torque_nm` (rho_low) is the margin that raises it.

| rho_low, N m | First tuck, held | Arms together / opposed |
|---|---|---|
| 15 (today) | 100 % | 9 % / 0 |
| **10 (proposed)** | **0** | **0 / 0** |
| 7 | not measured | 18 % / 15 % |
| 5 | 0 | 26 % / 23 % |

Lower is not better: under 10 the certificates run out during arm swings. At 10, timing passes (T2 116, T3 156 us), as do
the allocator, authority, pipeline and closed-loop tests.

At 10 the first tuck clears the weight by only 4 N (977 against 981 N), so it is a relief for that pose, not a margin.

**Deeper tucks: a geometric limit of the certificate (measured 2026-12-26).** Hips and knees scaled from the first tuck;
certified and exact least lift at the held pose, N:

| Tuck | Exact L | L_rob, rho_low = 0 | L_rob, rho_low = 0 and no cone shrink | What flies |
|---|---|---|---|---|
| first | 396 | 651 | 447 | certified |
| +8 % | 499 | **1,045** | 588 | nominal, exact every held tick |
| +12.5 % | 589 | **1,328** | 722 | nominal, exact every held tick |
| +26 % | **1,114** | infeasible | infeasible | land-now, correctly |
| +35 % | infeasible | infeasible | infeasible | land-now, correctly |

- **Cause:** the certified cone is narrower than the real one by delta_a (0.02 rad, on top of the inscribed facets).
  From about +8 % that alone puts L_rob over the 981 N weight even at rho_low = 0, so no rho_low can certify the pose and
  the reserve rule asks for the exact answer on every held tick. At +12.5 % with the shipped rho_high = 15 the certified
  LP has no solution at all, and the slot falls back to exact solves by itself.
- **Beyond about +26 %** the exact least lift is over the weight: the suit cannot hold its 20 N m reserve there. The
  moment-reserve failsafe latches and it descends. That is the pose's limit, not the solver's.
- **So:** no held pose deeper than the first tuck until the certificate can serve it. The shipped tuck is 10 % smaller.

## 7. The diff

`protocol/exosuit/v1/suit.proto`, `FlightControlConfig`:

```diff
   double authority_refresh_lead_ticks = 37;          // >= 0: also start a refresh this many ticks before its LPs would finish late
+  double null_space_decay_s = 38;                    // > 0: time constant by which thrust that cancels out is drawn down
 }
```

`config/flight_control.yaml`, `allocation`:

```diff
   regularization: 1.0e-6             # relative pull toward the previous setpoints (scaled variables, C6)
+  null_space_decay_s: 0.5            # thrust that cancels out (palm against palm) decays this fast; flips splay from 2 s
...
-  authority_deadband_low_torque_nm: 15.0      # rho_low: the lower LPs' inflation (<= both rho_high)
+  authority_deadband_low_torque_nm: 10.0      # rho_low: the lower LPs' inflation (<= both rho_high); 7 runs out in arm swings
```

Also: `native/` (allocator, envelope range check, the test fixture's two values), the generated bindings, and the FFI ABI
5 to 6 because the config struct grows. The Python oracle needs the same anchor.

## 8. Tests and gates

- Unit: W anchor = W x_prev within rounding, healthy and with each thruster failed; an opposing palm pair decays by
  exp(-dt/tau) per tick; two replays are bit-identical; zero, negative and NaN `null_space_decay_s` are refused.
- Closed loop: worst lagged flip gated at 0.01 rad (0.05 today), so the splay cannot return unseen.
- Flight: opposed arms for 60 s, palm push at most 5 N, as a new `articulation` limit in `config/flight_tests.yaml`
  (protected). The boot and palm failures of §4 become a test, with height lost at most 0.6 m.
- Then the full regression, with the timing runs alone.

## 9. Decisions (operator, 2026-12-26: all approved)

1. The null-space decay at 0.5 s, with the hover split and the boot-failure cost of §4.
2. The three test tolerances of §5, the two saturated ones at 2e-3 N (tightened by the operator from 1e-2).
3. rho_low 15 to 10, with deeper tucks recorded as a known limit (§6).
4. The new gates of §8: flips 0.01 rad, palm push 5 N, height lost 0.6 m.

**Build locks (operator):**
- Each non-zero row of W is normalized before the two-pass Gram-Schmidt, so the test for a dependent row is a
  dimensionless ratio, the same for a point mass and for any number of healthy thrusters.
- The Python oracle computes the null-space anchor with `np.linalg.svd`, not a copy of the C++ method.
- Tests cover all 16 fault masks, the point mass, and collinear levers.

## 10. As built (2026-12-26)

- `without_null_space` and `wrench_basis` (`native/src/allocation_geometry.cpp`); the one call is in `run_stages`.
- A row under `kUnitTolerance` (1e-9) of the force scale is a zero row; after normalizing, a remainder under the same
  ratio means a dependent row.
- `max_flip_overshoot_rad` is written once, in `config/flight_tests.yaml`; CMake reads it for `closed_loop_test`.
- The opposed arms now fly 60 s, so the palm-push gate sees the time over which the push used to build up.

| Flight (MuJoCo) | Thrusters | Tilt, rad | Drift, m | Palm push, N | Exact solves |
|---|---|---|---|---|---|
| `arm_swing` | lagged / ideal | 0.0032 / 0.0032 | 0.082 / 0.028 | 0.8 / 0.8 | 0 / 0 |
| `arm_swing_opposed`, 60 s | lagged / ideal | 0.0043 / 0.0043 | 0.094 / 0.030 | 1.2 / 1.2 | 0 / 0 |
| `legs_tucked` | lagged / ideal | 0.0012 / 0.0012 | 0.078 / 0.038 | 0.8 / 0.8 | 0 / 0 |

A lost boot costs 0.401 m lagged and 0.181 m ideal; a lost palm 0.042 m and 0.013 m; tilt at most 0.013 rad.
