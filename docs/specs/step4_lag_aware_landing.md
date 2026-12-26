# Step 4f-0: landings with real thruster lag

Status: **D-1 to D-4 approved 2026-12-26 with four locks (§5); built as step 4f-0.** §1 to §3 are the proposal, where
"today" is `27460f7` and "prototype" a scratch copy of the native code. §7 is what was built, with its three departures
from the locks as written; §6 is the flips, before and after.

## 1. What 4f found

The landing sweep has only ever flown the point-mass path, where thrust appears the instant it is asked for. Flown on
the LIVE path, with four lagged thrusters, landings fail. At the shipped slew limit (4000 N/s, 10 ms ticks; the
envelope allows 0.5 m/s):

| Start | Brain | Touchdown today | Ideal thrusters | Prototype |
|---|---|---|---|---|
| 30 m | thrust off | 3.67 m/s | 0.49 | 0.44 |
| 30 m | 90 % of hover | 3.16 m/s | not flown | 0.42 |
| 30 m | 99.5 % of hover | 1.66 m/s, then 4 m back up | 0.50 | 0.34 |
| 2 m | 50 %, then silent | 3.04 m/s | 0.50 (slew 2000) | 0.46 |

The pilot's own gentle landing from 10 m is fine today (0.17 m/s). It is the limiter's floor barrier, the last line of
defence, that arrives late.

## 2. Cause

1. **Thrust rises at half the planned rate.** The allocator keeps each setpoint within `slew · dt` of the *measured*
   thrust (step 2, lock 1). A nozzle with time constant τ closes only `1 - exp(-dt/τ)` of that gap in a tick: 18 % for
   a boot and 22 % for a palm at 10 ms. The four thrusters are rated 10,000 N/s together but gain 1,970 N/s. The floor
   barrier plans with 4,000.
2. **The barrier does not know about the lag.** It plans from the setpoints, not from the thrust being made, and with no
   delay before braking starts.

Check: with the envelope's slew lowered to 1,950 N/s so that the plan is true, the 30 m rows above fall to 0.36, 0.34 and
0.19 m/s with no code changed.

## 3. Proposed fix (native, protected)

- **L-1, the slew window.** The window around the measured thrust becomes `slew · dt / (1 - exp(-dt/τ))`. The *thrust
  made* then moves at most `slew · dt` in a tick, which is what the rating means and what lock 1 is for. Same change in
  the allocator and in the independent check (`verification.cpp`). τ is already in each thruster's ratings.
- **L-2, the floor barrier.** LIVE only: it holds for one tick plus the slowest healthy thruster's τ before braking, and
  starts from the lower of the setpoint and the thrust being made. The ceiling barrier gets the mirror image.

**Prototype results.** Timing, run alone: 176 µs worst fault tick, unchanged (budget 300 µs). Still to solve in the
build:
- `closed_loop_test`: 3 cases of "clamped force, torque kept within delta_tau" and 2 of "no unwinding" fail;
- `pipeline_test`: 16 failures, at least some in the hold's slew check, which expects the old window;
- the ceiling barrier is not in the prototype;
- the wider window shrinks the gimbal's sideways reach (it is taken from `thrust - window`), which may be what the
  closed-loop failures show. Not yet confirmed.

## 4. What the fix does not solve

- **L-3, 2 m drops at 2,000 N/s cannot be landed.** Thrusters off, 2 m up, braking flat out from the first tick, a
  2,000 N ceiling and a 50 ms lag stop the suit 1 cm above the floor; with the real thrusters' limits it arrives at 1.2 to
  1.5 m/s. No limiter can do better. That is 24 of the 432 cases, none at the shipped 4,000 N/s.
- **L-4, small hops at 99.5 % of hover.** With 5 N left on the boots, the touchdown's recoil (about 25 mm/s) floats the
  suit up 0.2 to 9 mm at the shipped slew and up to 44 mm at 2,000. Ground idle does not cut in, as it needs 0.10 s of
  unbroken contact. Ideal thrusters do it too (19 mm from 30 m), so lag is not the only cause.

## 5. Decisions

**Operator, 2026-12-26: D-1 to D-4 approved, with four locks.**
- **D-1, lock 1:** L-1 and L-2. Homogeneous slew cones about the actual direction instead of four constant lateral rows;
  τ = 0 gives exactly the bare step; allocator, verification, hold and oracle share one realized-slew helper; the
  ceiling gets a barrier for the lag too, from the live thrusters' time constants.
- **D-2, lock 2 (L-3):** all 24 cases stay in the sweep, judged against the best open-loop touchdown plus a YAML margin;
  the other 408 keep the strict 0.5 m/s.
- **D-3, lock 3 (L-4):** a rolling contact window, a 64-bit mask with no heap, frozen on a stalled clock, emptied by a climb
  command or vertical speed, engaging only on a tick that itself has contact.
- **D-4, lock 4:** the flips flown again after the fix, "settled" measured from the lean the air holds the suit at, worst
  against worst over a spread of start angles.

## 6. The flips (group 3)

### 6.1 On `27460f7`

14 flights (bank 0.9 rad, yaw 3.09 rad, 180° about five axes; ideal and lagged), the articulated suit in air against
step 3's reference plant from the same start. Every one recovers to nominal, and overshoot stays under 0.035 rad (limit
0.05). Four miss the "+20 %" rule:

| Flight | Settled within 0.01 rad (plant) | Height lost (plant) |
|---|---|---|
| skew, ideal | 5.72 s (2.36) | 9.1 m (8.4) |
| skew, lagged | 6.33 s (2.57) | 14.3 m (15.2) |
| roll, lagged | 3.47 s (2.75) | 26.6 m (27.6) |
| diagonal pitch-roll, ideal | 5.12 s (3.27) | 73.5 m (41.6) |

- **The skew flips are slow because of the air:** without it they settle in 2.51 and 2.65 s. The likely reason is that
  drag at the centre of pressure leans a moving suit and the attitude loop has no integral. Not yet confirmed.
- **The diagonal flip misses without air too** (4.33 s, 90.7 m). Flips near 180° are very sensitive to their start: step
  3's own plant spreads from 287 to 299 m of final altitude over start angles within 0.001 rad, so one flight against
  one flight is not a fair test.

### 6.2 After step 4f-0

**The lean is the air's.** With ω at rest, the attitude loop balances the air's torque at e = K_R^-1 τ_air (K_R = ω_n² J).
Over the last second of 10 s, measured against predicted: skew 0.0035 / 0.0034 rad ideal and 0.0038 / 0.0037 lagged;
diagonal 0.0035 / 0.0034 and 0.0037 / 0.0036; roll and pitch about 0.001. The difference is at most 0.0001 rad in all 14.

**All pass**, worst over starts 0, 1e-6 and ±2e-3 rad from π, against the reference plant from the same starts
(`test_recovery.py`, `flight_tests.yaml` `recovery`): settled in at most 2.00 s, never more than 16 % slower than the plant
(lagged skew: 2.00 against 1.72), height lost within 7 % of the plant's, overshoot at most 0.02 rad. The offsets clear `antipodal_error_floor` (1e-3): at exactly 1e-3 the suit turned one way
round and the plant the other.

Start against the same start, one flip is well slower: the lagged skew from 2e-3 rad past π settles in 2.00 s, the plant in
1.50 (33 %). No other start is more than 4 % slower. The gate takes the plant's slowest start (1.72) as the measure.

**Settled means within 0.02 rad and staying there** (operator, 2026-12-26; it was the first touch of 0.01 rad). The lagged diagonal
flip from 2e-3 rad past π took 2.35 s to touch 0.01, the plant 1.59: it hung between 0.011 and 0.017 rad. The cause is the
limbs. Braking the fall at 2,000 N bends the arm and leg joints by up to 0.17 rad, and as the thrust eases they spring back
and swing the torso, whose yaw inertia is small. Yaw after 1.5 s peaked at 0.022 rad, at 0.014 without the air, and at 0.004
with the limbs locked, air or not; the allocator made nearly all the yaw torque asked. First touch was also too kind: the lagged bank touched 0.01 at
1.05 s but stayed inside only from 1.85 s. `final_lean_rad` still catches a wobble that does not die out.

## 7. What was built (step 4f-0)

Files: `allocation_geometry`, `allocator`, `verification`, `envelope`, `safety_limiter`, `flight_pipeline`; ABI 7.0;
`suit.proto` (SafetyEnvelope 20 reserved, 26 and 27 new); `safety_envelope.yaml`, `flight_control.yaml`,
`flight_tests.yaml`, `landing_sweep.yaml`; `backend/sim3d/landing_bound.py`.

- **L-1, the window.** `setpoint_window_n` = slew · dt / (1 - exp(-dt/τ)), shared by the allocator and the check. An ideal
  thruster and a point mass report τ = 0, and get the bare step with no jump. The hold ramps by the bare step, since it moves
  on from the last setpoint, not from the thrust made.
- **L-1, the cone.** |b · f| ≤ tan(θ̇ dt)/√2 · (d · f + `slew_thrust_floor_n`), for both tangents. **Departure 1:** the locked
  form has its apex at zero thrust. Built that way, a suit with a 3 cm off-centre load fell from 10 m to the floor at 14 m/s
  with every thruster healthy and at zero: an idle nozzle cannot turn, so every first newton makes torque, torque comes
  first, and zero stays the best answer. With the apex 10 N behind zero (the setting that was there) the cone contains the
  exact one, so F1's re-entry holds, and lets through at most 0.3 N sideways beyond it.
- **L-2, the floor.** As locked: hold for dt plus the slowest healthy τ, from the lower of the setpoint and the lift made.
- **L-2, the ceiling.** **Departure 2:** the mirror image of the floor stops the first climb, but a suit *held* at the ceiling
  then swung 0.21 m over it, because each tick corrected the raw climb rate and counted the thrust still on its way twice.
  Built instead: the barrier plans on x' = x + τv and v' = v + τ(T/m - g), which answer the setpoint with no lag at all.
  The height trails x', so it cannot pass a ceiling x' stays under. Measured: no overshoot, no swing.
- **L-4, the window.** 0.20 s and a share of 0.10: two contact ticks at 10 ms, one at 20 ms, where the old debounce asked for
  0.10 s unbroken. At a share of 0.15 a landing still hopped 0.5 mm, at 0.25 five did, up to 1.1 mm.
- **L-5, the force slews from the force asked** (new, the root cause of most of what §3 left open). It used to slew from
  the setpoints' force. Torque comes first in the allocator, so the setpoints can jump away from the force for a tick, and
  slewing on from them carried the jump along:
  - inverted, the desired attitude is taken from that force, and swung from side to side every tick: up to 290 m lost;
  - at a touchdown the contact's jolt raised the setpoints 400 N in a tick, which then took 14 ticks to shed: hops of up
    to 125 mm.
  LIVE only: a point mass makes what it is asked.
- **L-6, the barrier may ask for a climb** (new, found while testing L-2). `stoppable_speed` answered 0 whenever even a suit at rest
  could not stop in time. With the thrust cut during a climb just off the floor, the true answer is negative: only a suit
  still climbing that fast can stop. The 0 made braking wait for the climb to die. A command chopped between zero and
  1.5 W could so touch down at 0.74 m/s lagged (`27460f7`: 6 to 7 m/s; ideal never over 0.5). Now the search starts from the speed that
  is always safe, which may be negative. 504 chopped flights and 1,200 landings under random commands, ideal and lagged: none over
  0.5 m/s, none over the descent rate, and 600 random flights near the ceiling never passed it.
- **Yaw weight 0.5 → 2** (`torque_weights`). **Departure 3:** not in the locks. Yaw has a ninth of the pitch and roll inertia,
  so a stage 1 that cannot make the pitch and roll asked bought hundreds of N·m of wrong-way yaw, up to 13 rad/s (F-4c-1).
  At 0.5, 36 of 90 flips unwound; at 1 some still did; from 1.5 to 12 none do.

**Also closed:** F-4b-2 (lagged hover and palm-out parity, 0.16 mm) now agrees to 1e-10 m and is no longer an expected
failure; F-4c-1's unwinding does not occur in any of the 90 flips.

**Findings, not changed here:**
- **F-4f-1:** a heading command stepped by 180° turns the suit at 5.5 to 5.9 rad/s, over `max_angular_rate_rad_s` (3), so the attitude
  failsafe flies about 0.5 s of it. `27460f7` does the same (5.2 to 5.5). **Closed for the pilot in the rest of 4f:** it now turns
  its heading command at `turn_rate_fraction` (0.6, `telemetry.yaml`) of that limit. A half turn peaks at 1.98 rad/s with no failsafe tick
  and is within 0.05 rad after 2.5 s (3 allowed). At 0.4 it misses the 3 s; 0.5 to 0.7 all pass. The limiter is unchanged: a
  brain that steps its own heading command still meets the failsafe.
- **F-4f-2:** the 24 cases bounce after their touchdown: they arrive at full braking thrust, which takes a while to shed.
  Each later touchdown is judged at 0.5 m/s.

**The bound of D-2** (`landing_bound.py`): one tick of free fall (the limiter's first tick has no elapsed time to slew over), then
the net setpoint climbs at the envelope's slew to its limit, shared by rating, through each thruster's lag. From 2 m at
2,000 N/s: 1.126 m/s at 10 ms and 1.532 at 20 ms; every other case 0. Filling the quicker palms first would reach
0.94: the bound is the best for thrust shared as the suit shares it, not for every possible sharing. Margin 0.10 m/s: a tick
of full braking is 0.08, and the speed is read on the last tick before contact.

## 8. Results

Run on 2026-12-26 on the development Mac, on mains power with low power mode off.

| Check | Result |
|---|---|
| Landing sweep, LIVE, 408 landable cases | 0 failed; fastest touchdown 0.486 m/s; every one softer than its own point-mass run |
| Landing sweep, LIVE, 24 cases no thrust can land softly | 1.21 to 1.54 m/s, at most 0.089 over the best possible (0.10 allowed) |
| Landing sweep, point mass, 432 cases | 0 failed; fastest touchdown 0.500 m/s |
| `timing_test` alone, five runs | T3 fault ticks p99.9 192 to 222 µs, T3 173 to 179, T2 113 to 118 (budget 300) |
| Flips and `test_settled_means_it_stays` | 15 passed |
| `native_check`: release, dev, asan-ubsan, tsan, fuzz | all passed |
| Allocator fuzz, five minutes | 50,909 runs, no failure |
| Safety suite with the SciPy oracle; sim3d; gusts | 115; 255; 6 passed |
| Scripts, assets, stream, aerodynamics, api, electrical | 989 passed |
| Node suite, `codegen --check` | passed |

The 24 are the 2 m starts at 2,000 N/s. They land 0.71 to 1.04 m/s faster than on the point mass, which has no lag to wait for, so
the 0.05 m/s comparison leaves them out and the bound judges them.

Timing is sensitive to what else runs: with an editor and other apps using three to four cores, two of five earlier runs
put the T3 fault ticks at 350 and 380 µs. In the five above, macOS's own photo analysis and file sync were still busy.

The matrix ran before the "settled" rule of §6.2 changed. That edit touches only `flight_tests.yaml`, `test_recovery.py` and
this page; the release preset, the flips, the nominal flights, the configuration tests and the protected zones ran again after it.
