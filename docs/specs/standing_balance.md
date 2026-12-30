# Standing balance: staying up after a good landing

Status: **approved by the operator 2026-12-29, D-1 to D-4 as recommended, with five locks (§11).** B-1 is built (§12). Closes H-17 and lets step 5d pass with its rule unchanged.
Simulation only. Every number is **measured** on a prototype kept beside this file, unless marked *proposed*.

## 1. The problem

In step 5d all 200 flights that lost a thruster landed at 0.50 m/s or less. 48 then failed on their feet: 27 toppled, 21 leaned over 2 degrees. Every one had the pilot's centre of mass at least 1.4 cm
back. A healthy suit does the same at 2.5 cm.

## 2. The boots are not the cause (lock 1)

| Suit standing at rest | |
|---|---|
| sole behind the centre of mass | 8.35 cm |
| sole in front of it | 24.5 cm |
| collision box | the look's boot, measured in step 4a; no change proposed |

The heel is already longer than the 5 to 7 cm lock 1 expects, so there is nothing unrealistic to fix, and lengthening it would hide the fault. What is unusual is where the weight sits: right over the ankle, a quarter
of the way along the sole.

**The real cause: the suit lands on its toes, then rocks back.** Pilot's centre 2.5 cm back, nothing broken:

| Moment | What happens |
|---|---|
| in the air | the legs swing until the thrust lines up with the weight; the boots hang 1.7 degrees toes-down |
| contact | the toes touch, the heels 0.8 cm up |
| thrust fades, 0.3 s | the suit rocks back until the soles are flat, and arrives there moving backward |
| after | the ankles are rigid and nothing pushes back; the hips and knees give, and it goes over the heels |

Set down with no thrust, the same suit stands, even 3 cm back or dropped 2 cm. So it is the rocking, on top of soft legs, that fells it.

## 3. What was tried

Each row is the 5d flights again, on a prototype outside the repo.

| Design | Flights | Failed |
|---|---|---|
| today | 200 | 48 |
| sole levelled by a soft ankle in the air, balance from first contact | the 48 that failed | 0, but **a limp ankle in the air is a crash** (B2) |
| ankle locked in the air, released on `LIMIT_GROUND_IDLE` | 200 | 80: that signal exists only while the pilot program is commanding, so the balance never started after a silent landing |
| released on contact, height and thrust, sole not levelled | 48 silent landings | 8 |
| the same, sole levelled slowly while held stiff | 200 | 1 (0.506 m/s) |
| **the same, standing 3 cm ahead of the ankle (the design below)** | 200 | **0**: hardest touchdown 0.495 m/s, final lean 0.86 degrees at most |
| **the design below, wrong weigh-in (§6)** | 200 | **6** |

0.495 against a limit of 0.500 is a pass with nothing to spare. Another set of random flights could well have one over it.

**The lean before touchdown (lock 2, first layer) is done at the ankle, not with the whole body.** With a rigid ankle, leaning the body only tips the boots further. Putting the weight over the middle of the sole would also take
about 6.5 degrees of lean for a pilot 3 cm back, against a limit of 2. Turning the ankle until the sole is level removes the toe strike itself, and the body stays upright.

## 4. The design (proposed)

**B1, an ankle joint.** One hinge per boot, toes up and down. Sideways the stance is wide enough: 3 cm off to the side passed without one.

**B2, held stiffly in the air. This is the most important rule here.** The boot jets sit below the ankle. In the prototype a limp ankle in flight brought the suit down at 8.7 m/s.
- In the air the ankle is held at its rest angle, as rigid as today's. Under `trim_below_m` it turns slowly, still held, until the sole is level (5.7 degrees at most, its limit, in the 200 flights).
- It is released, in any mode, only when all of these hold: contact **now**, unbroken for `release_contact_debounce_s`; vertical speed within `release_max_vz_m_s`; height within `wow_contact_gap_m` of the floor; thrust made under
  `release_thrust_share` of the weight. It locks again on the first tick that one stops holding, **at the angle it then has**, so that locking does not jerk it. (The prototype used contact within the last 0.2 s, which stays true in a bounce.)
- Release is a handover, not a step: the torque the lock was carrying fades into the balance's own over `release_handover_s`, and only once the landing has settled.
- A contact sensor stuck on cannot release it alone: 48 flights with one stuck on, none released in the air, none failed. With the wrong weigh-in, one flight of 200 released it for a moment in a bounce, more than 5 mm up: the
  rule above is there to end that, and B-2 must show it does.
- With no power or no computer it stays locked where it is. In hardware that means a brake that needs power to open.
- The hold saw up to 478 N m, at the moment of a hard touchdown.

**B3, balance while released.** Every tick:
- Capture point: xi = x + v / w0, with w0 = sqrt(g / h). x and v are the centre of mass's place and speed fore and aft of the ankle, h its height. It says where the weight is heading.
- Pressure under the sole: p = xi + k (xi - x_ref), kept `zmp_margin_m` inside the heel and toe.
- Torque for each ankle: half of (weight not carried by thrust) times p, never above `max_torque_nm`.
- The hips turn slowly to bring the torso upright, but only while xi is near x_ref. Done earlier, it pushes the weight further back.

**B4, no thrust.** Balance never asks a jet for anything. It is separate from the limiter's thrust, which stays at ground idle.

**B5, no jets under a tipping suit: a change to the limiter.** Ground idle works only while the pilot program commands. In a silent or latched landing nothing holds the jets off once the suit is down, and one that starts to tip
is flown again: 614 and 935 N were seen under suits leaning 14 to 25 degrees. *Proposed:* ground idle applies in the failsafe modes too, under the same contact, speed and height rules (D-4), **all of them together and never contact alone**. A contact sensor
stuck on at 20 m in a failsafe descent must not idle the jets (H-14); that is its own test. It is older than this step.

**B6, it can still fall, and then switches off.** Past what the heel can hold, no ankle torque helps. Then the suit goes down, `LIMIT_FALLEN` latches at 0 N as today, and the ankle locks.

| Shove while standing | Result |
|---|---|
| backward, up to 0.30 m/s | recovers; peak lean 4.3 degrees |
| forward, 0.30 m/s | recovers; peak lean 3.7 degrees |
| forward, 0.60 m/s | falls; latched, 0 N |
| ankle limp on the ground, 3 cm back | falls; latched, 0 N |

A stronger ankle would not help backward: 32 N m already puts the weight on the edge of the heel.

**Where it lives.** C++, in the same 100 Hz tick, as its own small unit (`stance_balance`) beside the limiter and not inside it: no heap, functions of at most 30 lines, bit-exact replay, and the whole tick still inside 300 µs
at 99.9 %. The arithmetic is a few dozen operations; it is timed before it is accepted. Contact, ground idle, weigh-in and joint angles come from what already exists.

## 5. Settings

Nothing is fixed in code. The joint and its limits go in `suit_spec.yaml`, the balance in `safety_envelope.yaml`. Weight, height, sole edges and w0 are computed from the suit and the weigh-in, not set.

| Setting | Start | Why |
|---|---|---|
| `ankle.limits_rad` | -0.5 to 0.5 | wider than was used |
| `ankle.max_torque_nm` | 60 | most used in the 200 flights: 37; a forward shove of 0.3 m/s used all 60 |
| `ankle.hold_torque_nm` | 500 | 478 seen; a stand-in for a brake, sized by 5E |
| `ankle.trim_below_m`, `trim_rate_rad_s`, `trim_limit_rad` | 3.0, 0.1, 0.1 | the limit was reached |
| `balance.release_thrust_share` | 0.5 | |
| `balance.release_contact_debounce_s`, `release_max_vz_m_s`, `release_handover_s` | from B-2 | measured on the bounces of #43, #78 and #165 |
| `balance.settle_deadband_*` (hip and ankle, with hysteresis) | from B-2 | #124 took over 60 s over its last millimetre |
| `balance.capture_gain` (k) | 1.0 | 2.0 was no better |
| `balance.zmp_margin_m` | 0.015 heel, 0.020 toe | |
| `balance.x_ref_m` | 0.03 | more heel to catch a backward fall |
| `balance.hip_rate_per_s`, `hip_limit_rad`, `hip_within_m` | 2.0, 0.3, 0.03 | |

`kp` and `kd` from lock 2 are not separate settings: the capture point gives both from one gain and w0, so they cannot be set to fight each other. A wrong or missing value refuses to arm.

## 6. A weigh-in that is a little wrong (lock 4)

Mass off by 3 %, centre off by 0.5 cm both ways (random signs, always the full error), and the centre's height never measured, so wrong by up to 3 cm. The limiter, the pilot and the balance all believe it.

| 200 flights | Failed | Over 0.50 m/s |
|---|---|---|
| today's rigid ankle, no margin | 53 | 3 |
| today's rigid ankle, 3 % mass margin | 52 | 0 |
| this design, no margin | 6 | 2 (0.501, 0.682) |
| this design before the last change, no margin | 6 | 3 |
| this design before the last change, 3 % mass margin | 4 | 3 (0.503; two others in or after a fall) |

No healthy thruster was blamed in any of them. The six: three toppled after a hard bounce (#43, #78, #165), two touched down too fast (#75, #153), and one took over a minute to settle the last millimetre (#124).

**So a 3 % mass margin does not guarantee 0.50 m/s.** It helped the rigid suit and not clearly this one. The three topples come from the bounce: the suit leaves the floor again and comes down already moving backward. The margin above was
applied to the limiter's whole idea of the mass, not only to its braking, because braking alone needs a limiter change. B-3 tests that properly. No figure for it is proposed yet.

## 7. Protected changes

`suit_spec.yaml`, `safety_envelope.yaml`, `suit.proto` and its generated files, `native/**`; the ABI takes its next major, 12. Step 5S had planned to use 12, so it becomes 13. `flight_tests.yaml`: the wrong weigh-in's errors and
the shove tests. Diffs come to you first. `safety_limiter.cpp` for B5.

## 8. Build order

| Part | What | Done when |
|---|---|---|
| B-1 | the joint, held everywhere (§12) | every existing flight result unchanged within its present limits; both 432-landing sweeps; parity covers the joint |
| B-2 | the balance, its release rule, and ground idle in the failsafe modes (B5) | the table in §4; deliberate breaks caught: released in the air, released on contact alone, jets on under a tipping suit, torque limit ignored, lock lost at takeoff or with no power, a sign flipped, contact alone idling the jets at 20 m, the lock's torque dropped in one step. Also passes with noise **and one or two ticks of delay** on the speed and the joint angles, and with a 0.30 m/s shove sideways: it stands, or it falls and latches |
| B-3 | step 5d again; the bounce after a hard touchdown; a braking-only mass margin | **200 of 200 with the exact weigh-in, and 200 of 200 with the wrong one**, on GitHub too |

## 9. Limits of this result

- The prototype balances on the simulator's exact centre-of-mass speed and joint angles. Real ones have noise and delay (5N, 5E). B-2 adds both before it is accepted.
- Flat, level floor. Slopes and rooftops are M2G.
- Fore and aft only. A shove sideways has not been tried.
- 200 clean flights show a failure rate under about 1.5 % at 95 % confidence, not zero.

## 10. Decided (operator, 2026-12-29: all four as recommended)

- **D-1. Who moves the ankle?** (a) A powered ankle in the suit that locks when unpowered. (b) The pilot's own ankles inside a lockable joint. *Recommended: (a).* An unconscious pilot must still land and stay standing, and (b) cannot do that. It adds
  mass and power that the suit does not carry yet; 5E and 5P size them, and it would be the suit's first powered limb joint.
- **D-2. Level the sole at the ankle instead of leaning the body** (§3). *Recommended: yes.*
- **D-3. The mass margin** (§6). *Recommended:* none for now; B-3 measures one inside the braking plan alone. If the wrong weigh-in still fails after B-3, the results come back to you and the rule is not loosened.
- **D-4. Ground idle in the failsafe modes too** (B5). *Recommended: yes.* It changes the limiter, and it is what "no jets on the ground" needs.


## 11. The five locks (operator, 2026-12-29)

| Lock | Where | Note |
|---|---|---|
| 1. No release in a bounce, no kick at the handover, no endless settling | B2, §5 | locking again also keeps the angle it finds, not the rest angle |
| 2. Failsafe ground idle never on contact alone | B5 | tested at 20 m with the sensor stuck on |
| 3. Noise and 10 to 20 ms of delay; a sideways shove | §8, B-2 | 0.30 m/s |
| 4. A margin for a wrong mass, only inside the floor braking | §6, §8, B-3 | hover and balance keep the weighed mass. The exact weigh-in must gain room under 0.500 m/s too |
| 5. Weigh-in tighteners | step 5S, S11 | documents only until 5S |

## 12. B-1 as built

Built 2026-12-29. The joint is held everywhere; nothing balances yet.

- The boot's joint is a hinge (-0.5 to 0.5 rad). Its `hold` in `suit_spec.yaml` is the suit's own: 30,000 N m/rad, 1,500 N m s/rad, giving past 500 N m, and 10 kg m2 of its drive's own inertia. Every other joint keeps the pilot's muscles.
- Parity checks the ankle's axis, range, gains, largest torque and drive inertia. A pose that would move a held joint is refused. No native code changes, so the ABI stays 11 until B-2.
- **The first try failed 43 existing landing tests:** suits bounced, hopped and fell. The simulator solves the floor contact as if the boot swung freely, and a stiff servo answers only one physics step later. With the drive's inertia on the joint, both are solved in the
  same step. All of the landing tests pass with it anywhere from 1 to 30 kg m2. Tried and not kept: a hard lock in the solver, which has no largest torque and failed 2 or 3 of 113.
- A geared ankle drive does have such inertia, but 10 is a stand-in, not a design: 5E sizes it. In a hard impact part of the load passes through it and not through the 500 N m.
- The prototype had none, so part of the bouncing it showed (#43, #78, #165) may have been the simulator. B-3 will tell.
- Some falling-over tests sit on an edge: with the start angle changed by 1 or 2 %, the suit from before the joint also misses 5 of 25. So a pass there means less than it looks.
- For 5E: the modelled leg cable ends on the shin. The fuel, igniter and nozzle lines to the boot jet cross the ankle and now need slack; they are not modelled.

| Check | Before the joint | With it |
|---|---|---|
| point-mass landing sweep, 432 | 0 failed, fastest 0.498 m/s | 0 failed, 0.498 m/s |
| thruster-flown landing sweep, 432 | 0 failed, fastest 0.493 m/s where a soft landing is possible | 0 failed, 0.493 m/s |
| largest final tilt in the sweeps | 0.296 degrees | 0.301 degrees |
| step 5d, exact weigh-in, 200 | 48 failed, all standing | 49 failed: the same 48, and #196 at 2.04 degrees (1.99 before) |

No limit was changed. Landing by landing, one of the 864 touched down more than 0.05 m/s harder than before the joint: 0.277 to 0.349 m/s (30 m, 20 ms tick, 10,000 N/s).
All 1,719 Python tests, 43 web tests and 23 native tests pass; the native timing test was not repeated, because no native code changed.

## 13. B-2: what changes from §4 and §5 (APPROVED 2026-12-29)

Flown as a prototype on the built ankle.

| | Approved | Now proposed | Why |
|---|---|---|---|
| C-1 | the hips turn the torso upright | **ankles only** | the suit has no powered hips: that was the pilot's own muscle, which an unconscious pilot does not use |
| C-2 | stand at a fixed `x_ref_m` = 3 cm ahead of the ankle | stand over the pilot's own weighed centre, and move that point slowly (0.5 /s, at most 3 cm) until the torso leans 0.7 degrees forward by the tilt sensor | a centre weighed 0.5 cm wrong left the suit 2 to 3 degrees off. The 0.7 degrees keeps the 0.30 m/s backward shove |
| C-3 | release under 0.5 of the weight | under 0.8 | #165 landed drifting backward and the ankle opened too late |
| C-4 | - | release needs 5 ticks of unbroken contact and at most 0.10 m/s vertical; handover over 0.1 s | lock 1. Never released off the floor in 600 flights |
| C-5 | failsafe ground idle on contact, height and speed | the same, **and in the failsafe modes contact is believed only near the floor for everything**: idling, and leaving the floor barrier | **today a stuck contact sensor already drops a silently landing suit: 5.67 m/s from 15 m**, before B5 adds anything. A rule for the idle alone would pass its test and still crash |
| C-6 | - | the pilot program lands toward a point 0.1 m under the floor | #124 crept toward the floor ever more slowly and hung a millimetre up for over a minute |

*C-5's cost:* the limiter knows one floor height. On a raised pad or a roof a silent landing would not idle; that needs M2G. "Near" must allow for a leaning suit, whose soles' middle is up to about 5 cm high at contact; the allowance follows from the
sole's length and the tilt. In normal flight nothing changes.

**H-43, the skipping suit:** set down leaning 17 degrees. With the pilot program, 9 of 9 end upright and at rest. Silent, 9 of 9 are still skipping after 15 s at up to 8 m/s. B-2 flies these 9 as a test; **with C-5 and B5 prototyped in the limiter (scratch copy) no
one skips, but 9 of 9 fall over and are switched off within 1.6 s**, at up to 2.3 m/s sideways before that. Without thrust nothing rights a suit that lands leaning 17 degrees. The same prototype brings a silent suit with a stuck contact sensor down from
15.1 m at 0.45 m/s (least thrust 793 N), as with a healthy one; without it, 5.67 m/s.

**Shoves, standing, with noise and 20 ms of delay**

| Shove | Result |
|---|---|
| backward 0.30 m/s | stands, peak 4.1 degrees. With the pilot's centre 3 cm back it falls and latches at 0 N; at 0.25 it stands |
| forward 0.30 m/s | stands, peak 3.4 degrees |
| forward 0.60 m/s | falls, latched, 0 N |
| sideways 0.30 and 0.60 m/s | stands, peak 0.6 and 1.1 degrees (0.9 and 1.4 with the 0.7 degree lean) |

**The 200 fault flights with C-1 to C-4 and C-6** (today's limiter, without C-5 and B5; ankle, C-1 to C-4 and C-6 in the prototype)

| Weigh-in | Failed | Fastest touchdown | Worst end tilt |
|---|---|---|---|
| exact | 0 of 200 | 0.496 m/s | 0.88 degrees |
| wrong (3 % mass, 0.5 cm centre, height not measured) | 3 of 200: #75, #129, #153 | 0.507 m/s | 1.01 degrees |
| wrong, with noise and 20 ms of delay | 4 of 200: the same and #77 | 0.507 m/s | 1.18 degrees |

Every failure is a touchdown between 0.500 and 0.507 m/s: nobody fell. That is B-3's braking margin, which must also bring the exact weigh-in's fastest (0.496) under 0.495. Never released off the floor. Largest ankle torque 60 N m (the cap), largest torque
on the lock 363 N m.

### 13.1 Decisions and locks for the C++ (user, 2026-12-29)

C-1 to C-6 approved. H-43: falling over is chosen over skipping.

1. **Tilt trim (C-2).** `target_lean_rad`, `trim_rate_per_s`, `trim_max_m` and its gate live in YAML. It integrates only while standing calmly (released, handover finished, dt > 0, low pitch rate and tilt), is clamped to `trim_max_m`, and is zeroed at once on relock, takeoff or `LIMIT_FALLEN`.
2. **Hysteresis (C-3, C-4).** Unlock under `release_thrust_share`; relock at once on lost contact, or over `relock_thrust_share` or `relock_max_vz_m_s`. An ankle locked bent slews back toward neutral at `ankle.trim_rate_rad_s` once clearly airborne.
3. **Near the floor (C-5).** Height at most `wow_contact_gap_m + L_sole sin(min(|tilt|, max_tilt))`, from values the spec and envelope already hold. *Corrected in §14: no single length is right.*
4. **C-6.** `landing.floor_penetration_m` in YAML; the pilot's vertical integrator is frozen or zeroed while `LIMIT_GROUND_IDLE` is on. Test: land, then take off again.
5. **One combined run before any commit**, on the unified binary: the 600 flights (no topples, no release off the floor), 9 of 9 silent H-43 landings (no skip, off within 1.6 s) and 9 of 9 with the pilot, stuck contact from 15 and 20 m, shoves with noise and 20 ms of delay, the §8 deliberate breaks, no heap use, timing side by side on a quiet Mac.

## 14. B-2 as built

The balance is `native/src/stance_balance.cpp`, run after `evaluate()` in the same tick; `backend/sim3d/ankles.py` flies its command. What differs from §13:

- **Heel reserve 8 mm, not 15** (`balance.heel_margin_m`). Suits that land with one foot 7 to 10 cm ahead of the other carry their weight unevenly, so the real pressure ends about 1 cm short of the one asked for. With 15 mm, #165 and #168 (wrong weigh-in) leaned back 4 degrees, stopped, and slowly went over. With 8 mm nobody falls in the 200. Test: a 0.28 m/s backward shove with the centre 3 cm back, which fell with 15 mm.
- **Each ankle pushing by its own foot's load was tried and left out:** the same flights failed and the leans were the same.
- **Sole levelling stays.** Without it 11 (wrong weigh-in) and 13 (with noise) of 200 fall.
- **The pilot aims under the floor (C-6) only in the last `wow_contact_gap_m` (2 cm) and only when drifting less than `max_drift_m_s` (0.1).** Aimed there from higher up, a 120 kg suit losing a boot at 0.3 m touched down at 0.553 m/s against its bound of 0.4 (now 0.321); aimed there while drifting, tipped suits caught a toe and fell.
- **The lever in C-5 depends on which way the suit leans** (user's review, 2026-12-30). The suit's position is the middle between its ankles, so it stands on its heel by 0.081 m, its toe by 0.247 m, its side by 0.2855 m, times the tilt's sine, and on a corner by both parts.
  The sole's length, 0.328 m, was 4 times too loose straight back and too tight diagonally: 4 of 48 tipped landings touched the floor above the band (0.247 m: 10; half the length: 27). The exact lever loses none, with at most 1.0 cm of the 2 cm gap used. The three edges are
  `VehicleParams`' own, read from the model that flies; the balance's heel and toe are the same numbers.
- **Two rules, one for each question** (`floor.hpp`). `near_floor`: can this contact be the floor? Exact. `within_a_hop`: is a suit that was down still down? Up to its farthest corner's height, because it rocks from corner to corner. With the exact lever for both, tipped suits skipped along the
  floor again. It also holds a locked ankle still on a hop.
- **An attitude far from unit length locks the ankles.** Found by fuzzing: a huge finite reading overflowed, read as upright and left them released. The limiter and the balance now share one check (`attitude_valid`).
- **`max_lock_torque_nm`** bounds the torque carried over from the lock, so a bad reading cannot pass on more than the lock can hold.
- **No settle deadband** was needed.
- **H-44 stays open by decision:** three landings tipped back 17 degrees with a brain still asking for 0.85 of the weight are marked as expected to fail in `test_fallen_suit.py`. Whether such a suit falls is chance, before and after B-2. The planned lockout must take the mark away.
- **To tighten again:** `standing_balance.tipped.max_hop_m` is 0.10 (0.066 before the ankles moved), if B-3's slower last stretch brings the hop down.

Left for B-3: touchdowns of 0.500 to 0.512 m/s with a wrong weigh-in (#75, #77, #129, #153), and a boot jet lost in the last 25 cm (H-45: #9 and #165 with noise).
