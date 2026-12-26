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

**Protected changes:** `suit.proto` and its generated files: SafetyEnvelope 28 `thruster_fault_lag_tolerance` and FlightControlConfig 19
`telemetry_clamp_tolerance_n` retired (5a); SafetyEnvelope 18, 19 and SafetyStatus 15 `thruster_residual_n`, the largest this tick (5b);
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
