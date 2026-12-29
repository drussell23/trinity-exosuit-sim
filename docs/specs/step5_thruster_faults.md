# Step 5: noticing a failed thruster, and what to do next

Status: **Q-1 to Q-5 approved 2026-12-26 with four engineering locks (§7, §8).** Built in four parts, 5a to 5d, results before each
commit. It fills in `multi_thruster_flight.md` §7,
approved 2026-12-17. The numbers below come from a scratch prototype: the detector in Python around the shipped limiter
(`651fd7e`), the faults injected in the MuJoCo thrusters. They are single runs, not a Monte Carlo.

## 1. What exists

Since step 3 a thruster is masked (never used again until a reset) when it reports `healthy = false`, when it reads over its rating,
or when its thrust points outside its cone. The suit then flies on if it can hold its weight with 20 N·m to spare on every axis, and
lands if not. Nothing compares what a thruster makes with what it was told to make, so one that fails while reporting itself healthy
is never masked. With a boot dead in hover, the suit sinks 1.21 m and stays about 1.1 m low.

## 2. Found while measuring

- **F-5-1, sensor noise makes the shipped limiter drop the suit.** Simulated thrust readings have been perfect until now. With 0.5 N
  (one sigma, each axis) of noise and the thrusters at zero, a reading of a newton or so points anywhere, falls outside the cone, and
  masks the thruster at once and for good. All four go on the first tick and the suit falls. A reading a few newtons over the rating
  does the same at full thrust. Both are single-tick tests.
- **F-5-2, the approved detector accuses healthy thrusters.** It assumes each thruster has exactly its rated lag, but the approved
  Monte Carlo varies the lag by ±50 %. In a flip, a healthy thruster with half its rated lag holds a residual of 118 N for the whole
  window. The limit is 60.
- **F-5-3, a boot lost low while braking hard cannot be landed softly, however fast it is noticed.** See §5.

## 3. Proposed detector (native, protected)

- **P-1, a band instead of a line.** For each thruster the limiter carries the least and the most thrust it could be making, for any lag
  within `thruster_fault_lag_tolerance` (0.5) of its rating. Each tick both ends move toward the setpoint by the exact first-order lag.
  The direction turns toward the setpoint's at the gimbal's rate and rides with the body. The residual is the distance from the reading
  to the nearest thrust in the band. At a steady setpoint the band closes to a line, so nothing is lost there.
- **P-2, masking.** A residual over `thruster_fault_residual_n` (60) for `thruster_fault_window_s` (0.03) masks the thruster, latched,
  in the same tick. `healthy = false` still masks at once. A non-finite reading still stops the suit (`LIMIT_INVALID_TELEMETRY`).
- **P-3, one judge (fixes F-5-1).** The two single-tick tests go. The detector sees the raw reading and decides. The allocator gets the
  nearest thrust the thruster could be making (lock 1).

Largest residual held for the whole window, healthy thrusters, no noise (limit 60 N):

| Flight | Approved exact model, lag ×0.5 / ×1 / ×1.5 | Proposed band, ×0.5 / ×1 / ×1.5 |
|---|---|---|
| climb, waypoint with half turn, land | 43 / 2 / 41 N | 2 / 2 / 2 N |
| arms swinging | 41 / 1 / 40 | 1 / 1 / 1 |
| flip from 180° | **118** / 6 / 52 | 8 / 6 / 5 |
| 30 m fall onto the barrier | 45 / 1 / 37 | 1 / 1 / 1 |

With 5 N of noise the residual was 12 to 43 N, but those runs still lost thrusters to the over-rating test P-3 removes, so the build
must measure it again.

## 4. What it catches (hover at 10 m, lag as rated)

| Fault, thruster still says healthy | Noticed after | Height lost: no detector → with it |
|---|---|---|
| boot dead | 30 ms | 1.21 → 0.13 m |
| palm dead | 30 ms | 0.64 → 0.03 |
| boot at half thrust | 30 ms | 1.21 → 0.11 |
| palm at half thrust | not in hover (53 N); 80 ms once it moves | 0.39 → 0.39 |
| boot stuck at full | 30 ms | climbs 1.17 → 0.00 |
| palm stuck at full | 40 ms | climbs 0.63 → 0.03 |
| thrust stuck where it was | not in hover; 60 to 90 ms once it moves | none in hover |
| gimbal stuck | never (14 N at most on a waypoint flight) | none; arrived within 0.02 m |
| sensor reads zero, thruster fine | 20 ms | none; a good thruster is given up |

Noticing a dead boot costs no more height than being told at once (0.13 m both ways), so a faster detector would gain nothing here.

**A thruster that will not shut off.** Masking only tells the allocator to stop using a thruster. One stuck at full that also ignores
its zero setpoint lifted the suit 26 m (boot) and 39 m (palm) in 6 s, still in nominal mode. The "stuck at full" rows above assume
masking also closes a separate cut-off valve (Q-3).

## 5. A boot lost near the floor

The floor barrier brakes as late as four healthy thrusters allow, with 80 % of their net braking. With a boot gone there is about 43 % left.
Touchdown speed, boot dead at the given height, noticed in 30 ms (limit 0.5 m/s):

| Descent | 0.3 m | 0.5 m | 1 m | 2 m |
|---|---|---|---|---|
| the pilot's own landing | not flown | 0.20 | 0.11 | 0.06 |
| failsafe descent, 2 m/s | 1.25 | 1.70 | 0.42 | 0.45 |
| fall onto the barrier, braking at 80 % (today) | 1.75 | 2.48 | 3.53 | 4.69 |
| the same, at 34 % (the first idea; Q-2 replaced it) | 1.27 | 1.40 | 1.53 | 1.43 |

- Being told of the fault at once hardly helps: 4.52 instead of 4.69 m/s at 2 m.
- At 34 % a 120 m fall takes 14.2 s instead of 13.5, and the worst touchdown measured drops from 4.69 to 1.53 m/s.
- A 1 m/s failsafe descent instead of 2 gives at most 0.97 m/s, but takes twice as long to come down.
- A lost palm is no problem from any height tried (at most 0.48 m/s).

## 6. Build order and gates

| Part | What | Gate |
|---|---|---|
| 5a | the lag band (locks 1 and 2: its update, direction and seeding); the allocator conditioned on it; sensor noise in the simulated thrusters | no healthy thruster masked and no allocator jitter at 0, 0.5 and 5 N of noise; existing suites; `evaluate()` ≤ 300 µs |
| 5b | the residual and its debounce (lock 2), masking, against an independent Python oracle | "no false faults" rows of `multi_thruster_flight.md` §7: 1,000 ticks each, zero masks; `evaluate()` ≤ 300 µs |
| 5c | N-1 floor braking (Q-2, lock 3) | both 432-landing sweeps; lock 3's checks; `evaluate()` ≤ 300 µs |
| 5d | faults in hover, climb, descent and near the floor; the heavy offset pilot losing a palm; the stratified Monte Carlo (lock 4) | below |

The band comes in 5a, not 5b, because lock 1 conditions on it. Between 5a and 5b no reading masks a thruster, however wrong it is:
the single-tick tests are gone and the detector is not there yet. `healthy = false` works throughout.

**Monte Carlo:** mass ±20 %, centre of mass ±3 cm, inertia ±20 %, lag ±50 %, sensor noise, one random thruster and fault kind per run, at a
random time, including a boot lost at 1 to 2 m. Pass: no healthy thruster masked, no crash, upright within 2° at rest, and touchdown
under 0.5 m/s or within 0.10 m/s of the best the remaining thrusters allow. 200 clean runs show a failure rate under about 1.5 % (95 %
confidence), not zero.

**Protected changes:** `suit.proto` and its generated files: SafetyEnvelope 18 `thruster_fault_residual_n`, 28 `thruster_fault_lag_tolerance` and
FlightControlConfig 19 `telemetry_clamp_tolerance_n` retired (5a); SafetyEnvelope 19 `thruster_fault_window_s` and SafetyStatus 15 `thruster_residual_n`, the largest this tick (5b);
SafetyEnvelope 29 `floor_barrier_single_fault_tolerant` (5c). Each part that changes a struct takes the next ABI major. `native/**`;
`safety_envelope.yaml`; `flight_control.yaml` (the retired setting); `flight_tests.yaml` (noise, fault and Monte Carlo gates).

## 7. Decisions (operator, 2026-12-26)

- **Q-1, approved:** the lag band and the single judge (P-1 to P-3), replacing the exact model of 2026-12-17, with locks 1 and 2.
- **Q-2, approved as N-1 braking, by another mechanism.** `brake_authority_fraction` stays 0.80. Lowering it to 0.34 would have braked an
  already faulted suit at 0.34 too, slowed the ceiling barrier, which a dead thruster does not weaken, and tied the number to one
  mass. Instead `floor_barrier_single_fault_tolerant: true`: with no slot masked the floor plans with
  A_v,floor = min(A_v(0), min over single faults i with A_v(1<<i) > m g of A_v(1<<i)). A fault that already means land-now is left out,
  so a heavy pilot who cannot lose a palm is still guarded against losing a boot. With a slot masked: the live A_v(mask). Ceiling: unchanged.
- **Q-3, approved:** a separate cut-off valve per thruster, closed by masking. Thrust spools down through the thruster's own lag, never at
  once. Its wiring is step 5E's.
- **Q-4, approved:** noise of 5 N (one sigma, each axis), with 0 and 0.5 N flown too; values in YAML.
- **Q-5, approved:** the failsafe descent stays at 2 m/s. If N-1 braking still leaves a boot lost in the last metre over 1.0 m/s, propose a
  slower last 3 to 5 m rather than a slower cruise.

## 8. Engineering locks (operator, 2026-12-26), and what the code says about them

1. **The allocator is protected from low-thrust noise.** 5 N per axis is about 8 N of noise on average, 16 times `direction_epsilon_n`. Put onto
   the cone's edge, its direction would jump every tick. So the raw reading goes only to the detector, and the allocator and the
   setpoint check get the band's: the reading's length along d_est, clamped into [T_lo, T_hi], in the direction d_est.
2. **The band is exact.** Each tick T_lo and T_hi are the least and most over the four corners {T_lo, T_hi} × {α_min, α_max}, with
   α = 1 - exp(-dt/τ) at τ(1 ± tolerance), and α = 1 if τ = 0. The residual is the distance from the reading to the segment
   [T_lo, T_hi] · d_est. d_est is held in the segment's frame, as `actuators.py` holds the gimbal. The band is seeded from the first tick's
   reading and again after `reset_estop`. The window is a whole number of ticks, and a stalled clock (dt = 0) moves nothing.
   - The whole-tick rule already exists (`whole_ticks`, `envelope.cpp`, from step 4f-0), with its own rounding guard. It is reused, not copied.
   - Telemetry gives a segment's thrust axis, not its full attitude. d_est is carried by the torso's turn and then by the shortest turn
     onto the reported axis. A twist about that axis is not seen.
3. **5c is checked for:** a boot lost low while braking, with about 1.5 m/s expected; no second penalty once a fault is masked; the ceiling
   unchanged; 80 to 120 kg; and both 432-landing sweeps.
   - **The single-fault slots of the certificate cache go stale.** They are solved at arming and again only while that fault is flying.
     Measured, 100 kg, one boot out: A_v is 1,309 N at rest (2.6 m/s² at 0.80), but 1,293 to 1,422 N with the arms swinging and down to
     1,166 N with the legs tucked (1.5 m/s²). The arming value would promise braking the suit does not have. Taking the minimum costs
     nothing; keeping four more certificates valid while the limbs move does, and 5c must fit that in the 300 µs.
4. **The Monte Carlo is stratified:** 200 seeded runs over all four slots, every fault kind (a boot lost at 1 to 2 m and a stuck-open valve
   spooling down among them), ±20 % mass and inertia, ±3 cm centre of mass, ±50 % lag and 5 N of noise. It prints a summary per fault and per
   phase of flight, with the 95 % confidence bound.

## 9. 5a as built

`native/src/thrust_band.cpp` holds the band; `flight_pipeline.cpp` seeds, advances and carries it each tick and hands the allocator the
reading taken inside it. The two single-tick tests and `telemetry_clamp_tolerance_n` are gone. ABI 8.

**Seeding needed one rule more than lock 2 gives.** An idle thruster's first reading is only noise, about 8 N in a random direction. Seeded
from it, the nozzles started leaning at random, kept the lean through idle (an idle nozzle holds its direction) and took off with it: 3 of
16 noisy takeoffs moved a setpoint by 118 to 167 N in a tick, against 38 N without noise. A reading no longer than
`thruster_fault_residual_n` could be of no thrust at all, so it now gives a thrust but no direction: the nozzle starts centred. That is why
the field came forward from 5b. All 16 takeoffs then matched the quiet one.

**Noise costs the suit nothing.** The same flight with and without noise, at 0.5 and 5 N, with the true lag at 0.5, 1 and 1.5 times its rating:

| phase | noisy against quiet |
|---|---|
| idle, takeoff, hover, landing | every setpoint within 0.07 N |
| waypoint with a half turn | setpoint steps from tick to tick (rms) at most 5 % larger |
| flip from about π | steps at most 1 % larger; path within 0.19 m |

No thruster was masked in any of them. `backend/sim3d/tests/test_sensor_noise.py` holds this; its bounds are `sensor_noise` in
`flight_tests.yaml`. `Imperfections` (`actuators.py`) gives a simulated thruster its noise and its true lag, for 5d as well.

**Time:** old and new builds run in turn, four times each: `evaluate()` live 25.1 µs on average (24.8 before), fault ticks at most 190 µs
(203 before), budget 300 µs.

**Landings:** 432 of 432 pass in both sweeps, point mass and live limiter; largest final tilt in the live one 0.295°.

**Tests changed on purpose.** `pipeline_test` drove the failed-allocation hold with a boot reading zero for a tick. The band no longer believes
that, so the hold is driven by an axis turned upside down for a tick instead.

## 10. 5b as built

`judge_slot` (`flight_pipeline.cpp`) is the only judge of a thruster. It masks one that says it is unhealthy at once, and one whose raw
reading has been over `thruster_fault_residual_n` off its band for `thruster_fault_window_s`, on the window's last tick and in that tick.
The window is `whole_ticks()`: at least one tick, at most 64. A tick within the limit starts the count again, a stalled clock neither counts
nor clears, and `reset_estop` clears it. `SafetyStatus.thruster_residual_n` is the largest residual among the thrusters not masked before
the tick. ABI 9.

A reading that is not a finite number never reaches the band: `screen` stops the suit first, with `LIMIT_INVALID_TELEMETRY`, as for all
telemetry (`LIMIT_STATE_INVALID` is the inertia's). After a reset the suit flies, to the bit, as one that never had the reading.

**Where a nozzle starts is not always known (corrects 5a).** The first reading, or the first after a reset, may be too small to show where
the nozzle points; 5a took it as centred. A healthy nozzle that was in fact leaning, and was at once told to push hard the other way, was
then up to 65 N off the band about 12 ticks later and was masked: a false alarm, found by `timing_test`'s swing with resets. The band
now also carries `aim_error_rad`, how far the real nozzle may be from its direction. It starts at the cone's half angle, or at
asin(limit / reading) for a reading over the limit. Both nozzles turn toward the same setpoint at the same rate, so the error never grows, and
once the band's has arrived the real one gains what it had to spare. The residual is measured to the nearest direction within that error.
A thruster that makes nothing is no nearer for it.

**Oracle.** `backend/sim3d/tests/fault_oracle.py` judges the same readings, written from this spec with SciPy's rotations. In every flight of
`test_thruster_faults.py`, on every tick, stalled ones included, it agrees on the mask and, to 1e-9 N, on `thruster_residual_n` (worst
difference 7e-11 N).

**Nobody is falsely accused** (`multi_thruster_flight.md` §7). Largest residual, limit 60 N, 5 N of noise, at least 1,000 ticks each, zero masks:

| Flight | lag ×0.5 | ×1 | ×1.5 |
|---|---|---|---|
| climb, waypoint with a half turn, land (1,600 ticks) | 21.4 | 21.4 | 21.5 |
| arm swing | 21.4 | 21.4 | 21.5 |
| flip from about 180° | 20.5 | 20.5 | 21.5 |
| 30 m drop onto the barrier | 21.1 | 20.9 | 20.9 |
| 10 m/s side gust | 21.4 | 21.4 | 21.5 |
| ground idle | 21.5 | 21.5 | 21.5 |
| off with every nozzle leaning to its edge | 21.4 | 21.4 | 21.5 |

They are nearly alike because they are the noise: the motion adds almost nothing. With a clock that repeats every fifth tick's time, still zero
masks. There a frozen band is compared with a thruster that flew on, so a single tick may read higher (58.7 N at most, in the flip at ×0.5),
and is not counted. One thruster alone (`thrust_band_test`): full-rate swings from edge to edge in both planes at 750 and 50 N, and
full-range steps, at five lags: 18.6 N at most.

**What is caught**, in a hover, noise 5 N, all three lags, from the fault to the mask:

| Fault | Noticed after |
|---|---|
| boot or palm dead | 40 ms |
| boot at half thrust | 40 to 60 ms |
| boot or palm stuck fully open | 40 to 50 ms |
| sensor reads zero | 30 ms |
| thrust frozen, gimbal stuck, palm at half thrust | not in the hover, where it does no harm; once the suit moves |

- The suit stayed in NOMINAL and within 0.26 m of its height over the next second.
- Two dead at once, or 20 ms apart, are both found, whichever two. A dead thruster that is asked for nothing looks healthy, and is found once
  it is asked for thrust (boot_l, then palm_r). What the suit can still do with two is 5d's.
- **Q-3's valve** (`ThrusterPlant.shut`) closes while a slot is masked. Thrust falls as exp(-t/τ), whatever is broken.

**Checks.** Every deliberate break of the detector, the band, the reset and the valve is caught by a test (list in the commit). One showed that a
good tick after a reset hid a stale count; the test now misreads the first tick. `limiter_fuzz` also requires a finite residual, a latched mask, and
that no reading masks anyone before a whole window has passed since a start or a reset.

**Timing.** `evaluate()`, budget 300 µs at p99.9; five runs each on a quiet Mac, 5a and 5b in turn, worst of the five:

| Workload | 5a p99.9 | 5b p99.9 | 5b worst tick |
|---|---|---|---|
| still | 57.6 µs | 57.0 µs | 71.8 µs |
| arm swing (T2) | 117.0 µs | 116.0 µs | 136.3 µs |
| arm swing, one fault (T3) | 171.2 µs | 169.9 µs | 188.7 µs |
| arm swing, two faults | 173.9 µs | 170.7 µs | 194.2 µs |

Counting fault ticks alone, 5b's worst was 194.2 µs. With other programs using two or three cores, both versions sometimes went over 300 µs.

**The full run (2026-12-26):** 25 checks, none failed, code unchanged throughout: every native preset (dev, release, asan-ubsan, tsan, fuzz),
`codegen --check`, 1,494 Python tests, the web tests, and five minutes of `limiter_fuzz` (23,365 runs). Both 432-landing sweeps: 0 failed. LIVE:
408 landable, fastest 0.486 m/s; the 24 that no thrust can land softly, 1.536 m/s against 1.532 at best.

**The native fixture was wrong.** `Suit`'s LIVE thrusters made each setpoint at once while reporting a 50 ms lag. The detector rightly masked
them, so `timing_test` timed a crippled suit. They now have the lag they report, and the test fails if a healthy one is ever masked. It also times
two thrusters lost in one tick.

## 11. 5c as built

Until a thruster fails, the floor barrier flies two plans and obeys the slower. One is the stop a healthy suit can make, as before. The other is
the stop it could still make if its hardest-working thruster died now (`after_fault_approach`, `safety_limiter.cpp`). ABI 10; envelope fields
29 `floor_barrier_single_fault_tolerant` and 30 `fault_lift_rise_n_per_s`.

**Two changes from Q-2, both approved 2026-12-26.**

- **The lift counted on is U_0(1<<i), not A_v(1<<i).** U_0 is the most lift with no torque and no sideways force, what landing now already brakes with. A_v
  also keeps the 20 N·m reserve, and with a boot out that reserve comes and goes twice in every arm swing (1,385 N, then none), so "every fault with
  A_v > m g" let the fault drop out of the plan at the wrong moment: 3.2 m/s. Each tick solves U_0 for all four single faults, one LP each,
  warm-started from that mask's own working set (about 20 µs). A fault that leaves less than the weight is left out: no braking helps it.
- **It falls at once and rises at most `fault_lift_rise_n_per_s`** (300 N/s), because the lift left moves with the arms. The first solve, and the first
  after `reset_estop`, is taken as it is. A stalled clock raises nothing. A refused solve keeps the last value.

**Why braking with U_0 alone still landed at 1.7 to 2.1 m/s.** 1 m up, arms still, U_0 with the slow release:

| Mass | Sink when the boot dies | Boot's lift lost | Fault noticed | Lift back over the weight | Touchdown |
|---|---|---|---|---|---|
| 80 kg | 3.24 m/s | 513 N | 30 ms | 90 ms | 2.06 m/s |
| 100 kg | 2.41 m/s | 529 N | 30 ms | 120 ms | 1.68 m/s |
| 120 kg | 1.61 m/s | 548 N | 30 ms | 160 ms | 1.41 m/s |

The plan began its stop with the lift the dead boot was still counted as making. The light suit is let in faster, so the same delay costs it more height.
Taking the delays away one at a time (80 kg): noticed in one tick, 1.58 m/s; with thruster lag nearly gone too, 1.81 (the healthy
plan then brakes later as well); with nozzles that also turn at 20 rad/s, 0.48. So the wait is three things: noticing, turning the nozzles to
balance on three thrusters (the total asked for falls for another 30 ms), then lag and slew.

**The reaction is now in the plan, from settings that already existed.** The after-fault stop starts from the lift made now less the largest single
thruster's. It holds that for `thruster_fault_window_s` + the lag + one tick, slews up at the thrusters' own rate, and brakes at
`brake_authority_fraction` of what U_0 leaves. `max_touchdown_speed_m_s` is always allowed: a suit that must be ready to lose half its lift would otherwise
never come down. After a fault: the live authority at 0.80, as before, its rises slowed and nothing else added. The ceiling is flown to the last bit as without the setting.

`braking_margin_m` and `stopping_altitude_m` follow the plan that binds, so a negative margin still means exactly that the barrier acts. A healthy suit can now show
less margin than a faulted one: it still has to notice.

**Touchdown after losing a boot in a fall** (asked for no thrust, noise 5 N; worst over 0.3, 0.5, 1, 2 and 3 m; bound 1.5 m/s):

| Mass, arms | U_0 and slow release only | As built |
|---|---|---|
| 80 kg still / swinging / opposed | 2.06 / 2.00 / 2.14 | 0.45 / 1.22 / 0.45 |
| 100 kg still / swinging / opposed | 1.68 / 1.31 / 1.80 | 0.45 / 0.70 / 0.45 |
| 120 kg still / swinging / opposed | 1.41 / 1.37 / 1.47 | 0.79 / 1.03 / 0.80 |

- **After a real fault the lift is counted on in the same way** (approved 2026-12-26; Q-2 had it live at once). A wider sweep, 288 falls with the swing met at 16
  points (0.3 to 4 m, three masses), had one over the bound: 1.64 m/s, 80 kg, boot lost at 2 m, started from 29 m. The fault was noticed and the lift
  recovered; then the faulted suit, planning with its live 1,382 N at the front of the swing, eased off, and the arms swung back and took that lift away. Now
  its live authority too falls at once and rises at 300 N/s. That flight now lands at 0.44 and the worst of the 288 is 1.37. It is a test (`swing_back`).
- **What it costs.** A healthy fall from 30 m asked for no thrust takes longer than with U_0 and the slow release alone: 80 kg 5.7 s (4.7), 100 kg 6.6 s (5.3), 120 kg 9.2 s (7.1); with the
  arms swinging 6.1, 8.4 and 10.4 s.
- **The pilot's own landings.** Healthy: 0.02, 0.00 and 0.14 m/s at 80, 100 and 120 kg. A boot lost at 0.3 m: 0.28, 0.32 and 0.35, accepted 2026-12-26
  with a bound of 0.40 (`max_faulted_pilot_touchdown_m_s`). At 100 kg it was already 0.32 without
  5c; at 120 kg it was 0.22, because the barrier now slows that descent and changes when the pilot flares. At 80 and 100 kg the barrier never touches the
  pilot's landing. While it does at 120 kg the setpoint steps by up to 40 N a tick; the thrust made is no rougher (the lag takes it).

### 11.1 On the floor, balancing adds no lift

**The hop.** Slower falls reach the floor at up to 0.48 m/s where they used to arrive at 0.34, and 2 of the 432 live landings then left it again for three ticks,
0.2 mm. The bug is older than 5c: set to land at 0.48 m/s with 5c off, landings do the same. The floor's push does not pass through the centre of mass, so contact
tips the body (0.17 rad/s); stage 1 puts torque first and the quickest way to more of it is more thrust: 976 N asked, 1,383 N told for one tick. At 99.5 % of the
weight 5 N hold the boots down. Ground idle asks for no torque, but takes over 30 ms later.

**The limit** (`AllocationRequest` fields 10 `lift_limited`, 11 `lift_limit_n`; one more row in every stage, 165 at most). With contact and a command under
`wow_cutback_thrust_fraction` of the weight, no stage makes more lift than min(lift asked, m g). Thrust still moves between thrusters and nozzles still turn. The
command is read before the slew limit, so a takeoff is free from its first tick. In the air nothing changes, to the last bit: `closed_loop_test`'s flips print the same.

**It is never infeasible.** A flare can touch down making 1,500 N when nothing is asked, and thrust falls only so far in a tick. So the limit is never under the lift
of a point that surely meets every row (`least_force`): each thruster at the bottom of its slew window, along its nozzle. A nozzle between the true cone and its
facets is not a feasible direction, so there the point is turned in to the facets' inscribed cone, which rule F1 puts within one tick's reach. `vertical_tolerance_n`
(1 N) goes on top, so that the point is inside the rows and not on their edge. With 976 N made and asked the floor is far below, and the limit is 976 N exactly.

**Leaning touchdowns** (sinking 0.4 m/s; healthy, a boot out, a palm out; 0, 50, 85 and 99.5 % of the weight asked). With the limit and without it:

| Lean at contact | Fell over, with | Fell over, without |
|---|---|---|
| to 0.05 rad fore or aft, to 0.10 rad sideways | 0 | 0 |
| 0.10, 0.20, 0.30 rad, all four ways (144) | 94 | 95 |

The falls are the feet's, not the allocator's. A still suit tips backward past 0.087 rad (5 degrees), forward past 0.25 and sideways past 0.29; an impact rocks it past that sooner,
and ground idle, which asks for no torque by design, does not catch it. Leaning forward, a healthy suit can fall from 0.0525 rad. The limit moves the lean a
landing survives by at most 0.0025 rad, either way. Two things are left open, both older than the limit:

- **Nothing balances a standing suit.** Landing with more lean than the feet can hold needs a balance controller on the ground.
- **A fallen suit keeps firing.** Past `max_tilt_rad` ground idle is off; on its side, contact flickers, and each tick without it the failsafe tries to right the suit in the air: about
  2,000 N along the floor, and in some runs a launch 5 m up.

With a palm out and 99.5 % asked, a suit landing 0.04 to 0.06 rad back still rocks clear of the floor for three ticks (0.2 mm). That is not this bug: the lift never passes what was
asked, and the flight is the same without the limit.

### 11.2 Checks

`lift_limit_test` covers the limit at every fault mask, 0 to 2,200 N made and nozzles to the edge of their cones; `test_allocator_oracle.py` states it again by angles and solves it with SciPy; `allocator_fuzz`
requires that it never makes a solvable problem infeasible, `limiter_fuzz` that no landing (1,500 to 2,000 N made, 0 to 980 asked, tilted, any fault mask) ends in the hold; `test_touchdowns.py` flies the hop,
the leans, takeoffs and touch-and-go.

`fault_floor_test` reads the plan from outside, as the fastest sink the barrier leaves alone; `test_fault_landings.py` flies the table. 25 deliberate breaks, each caught:
no slow release, before a fault, after one or landing now, a slow fall, twice the rise, no rise; no N-1 plan, the healthy A_v in place of U_0, either boot left out, unsurvivable faults planned for, the
wrong bound of the LP; the notice time, the lost lift or the 0.80 left out; the plan kept after a fault; the setting ignored; a reset or a stalled clock moving
it; touchdown speed not allowed; the margin blind to the fault, or counting it under touchdown speed; the ceiling reading it; a rise rate of 0 armed.

Twelve more on the lift limit: eleven caught. The twelfth, warm starts that do not know whether the limit is on, changes only how long a solve takes.

### 11.3 Results (2026-12-26 and 27)

One run over unchanged code, 0 failures: generated files current; every Python and web suite; `native_check` dev, asan-ubsan, tsan, release and fuzz;
five more minutes on each fuzzer (limiter 18,201 runs, allocator 64,700).

| Flights | Failed | Worst touchdown |
|---|---|---|
| 432 live landings | 0 | 0.493 m/s on the 408 that can land softly; on the other 24 1.533, where 1.532 is the best any thrust could do |
| 432 point-mass landings | 0 | 0.498 m/s |
| 288 falls losing a boot | 0 | 1.37 m/s (bound 1.5) |

**Timing, alone on a quiet Mac, 20 runs, all passed** (worst p99.9 of the 20; bound 300 us):

| Workload | Every tick | Ticks where a fault strikes |
|---|---|---|
| T2 arm swing | 138 us | |
| T3 one fault | 193 us | 234 us |
| T3 two faults | 195 us | 246 us |
| T4 touching down with faults | 205 us | 241 us |

Five runs just before, with macOS photo analysis on a full core as they began, gave one failure: one fault tick at 426 us. The same tick does the same work in every
run and none of the other 24 passed 246 us on fault ticks, 257 counting T4's, so it is put down to the machine; the cause was not traced. There are 799 fault ticks in a run, so
their p99.9 is the slowest one.
