# Step 5c+: a fallen suit stops firing

Status: APPROVED by the operator 2026-12-28 (Q-1 to Q-3, §7; the clipped floor, §8). Built.
Goes to `docs/specs/` after the speedup commit. Place in the order: after the speedup commit and the public copy with its GitHub checks, before 5d.

Each claim below is marked **measured** (in step 5's notes), **read** (from the code at `c38f654`) or **proposed** (to be measured).

## 1. The problem

**Measured** (`step5_thruster_faults.md` §11.1): a suit that lands leaning too far falls over, and on its side it keeps firing, about 2,000 N
along the floor. In some runs it launches itself 5 m up. The bug is older than 5c.

It matters in three ways:

- The person inside is dragged or thrown after the fall itself is over.
- **Read:** anyone who lifts a fallen suit breaks its contact with the floor, and the failsafe fires at the rescuer.
- 5d's 200 flights would mix two failures: the fall, and what the thrusters do afterwards.

## 2. Why it happens (read; the first build step confirms it by replay)

1. Past `max_tilt_rad` (0.6 rad) `target()` leaves NOMINAL for FAILSAFE, and that clears ground idle. FAILSAFE is worked out again each tick, with no memory of
   the floor.
2. `failsafe_thrust()` idles only on a tick with contact. On its side the suit rocks and contact flickers. On each tick without it, the failsafe believes it is flying:
   it asks for a 2 m/s descent and full righting torque.
3. **New in this draft: contact ticks may fire too.** `fly_thrusters()` drops the torque request only when ground idle is engaged, and in FAILSAFE it never is. So on
   the floor the force asked for is idle, but the righting torque is still asked for. 5c's lift limit holds only the *vertical* part. A lying suit's thrusters
   point along the floor, so they can push hard with almost no lift. That fits "2,000 N along the floor".
4. Nothing ever ends it. The loop runs until the suit is stopped by hand.

Cause 3 means that remembering contact is not enough. The torque has to go too.

## 3. Proposed behaviour

"Tilted out" below means tilt over `max_tilt_rad`. Fast rotation alone does not count: a spinning upright suit has not fallen.

**R1, lying: quiet at once.** While tilted out, and for `fallen_quiet_s` after the last tick with contact, the suit asks for idle thrust and **no torque**, in
FAILSAFE and in FAILSAFE_LATCHED. The slew limit still applies, as it does in ground idle.

**R2, fallen: off, and stays off.** When tilted out on every tick of `fallen_window_s`, with contact on at least `fallen_min_contact_fraction` of them, the limiter latches
`MODE_STOPPED` with a new reason, `LIMIT_FALLEN` (22). STOPPED already means thrust setpoints at zero, the brain ignored, no failsafe. Lifting the suit does not restart it.

**R3, reset only when upright.** `reset_estop()` refuses while `LIMIT_FALLEN` is latched and the suit is tilted out. Every existing reset condition stays.
An E-stop or any other stop in the air resets exactly as today.

**R4, a fall is still a failure.** The status shows `LIMIT_FALLEN`, and 5d counts it as a failed run ("upright within 2 degrees at rest" is unchanged). The fix must not
make falls look like landings.

**Unchanged:** every flight without contact while tilted out, to the last bit; recovery from a steep bank in the air; ground idle; the lift limit; E-stop.

### Why a tilted suit in contact should not try to fly out

**Measured:** a still suit tips past 0.087 rad backward, 0.25 forward and 0.29 sideways. At 0.6 rad it is at least twice past the point where its feet can hold it. Righting
it there needs a balance controller, which does not exist.

### The main danger: switching off in the air

A false latch in flight drops the suit, which is worse than the bug. So R2 needs tilt **and** contact over the whole window. A suit that
clips the floor while banked can meet it; §8 says how often. R1 does cost such a suit something: up to `fallen_quiet_s` without lift, at most 9.81 × 0.10 = 0.98 m/s of extra sink at the proposed value. §5 tests both.

## 4. Settings and interface

New in `safety_envelope.yaml`, all counted in whole ticks (`whole_ticks`). A stalled clock counts nothing.

| SafetyEnvelope field | Start value | Meaning |
|---|---|---|
| 31 `fallen_quiet_s` | 0.10 | idle this long after the last contact while tilted out |
| 32 `fallen_window_s` | 0.50 | tilted out this long before the latch (50 ticks; the limit is 64) |
| 33 `fallen_min_contact_fraction` | 0.50 | share of the window that must have contact |

**These start values are proposals, not measurements.** The first build step records contact on lying suits and sets them, with the longest gap in contact and the margin written here.

- `Limit` gains 22 `LIMIT_FALLEN`. The structs change, so ABI 10 becomes 11.
- Protected files: `suit.proto` and its generated files, `native/**`, `safety_envelope.yaml`, `flight_tests.yaml`.
- No new solve and no allocation. `evaluate()` stays at or under 300 us at p99.9.

## 5. Checks

**First, before any fix:** replay the known launch (`5c/launch.py`) and log contact, force asked, torque asked and thrust made on each tick. This confirms or corrects §2.

| Test | Pass |
|---|---|
| the 144 leaning touchdowns at 0.10 to 0.30 rad | every suit that falls latches; after the latch no thrust is asked for, and it never leaves the floor by over 0.05 m |
| laid down still: front, back, both sides, inverted; limbs at rest and swinging | latches; setpoints stay zero for 10 s |
| each thruster dead, and battery, temperature or landing-now failsafe | same result as the healthy suit |
| lifted 1 m off the floor after the latch, still tilted | stays off; reset refused |
| stood upright, then reset | reset accepted; it takes off normally |
| recovery from a bank near the floor without contact | same as today, to the last bit |
| a banked suit clips the floor | may be switched off (operator, 2026-12-28: touching the floor past `max_tilt_rad` counts as a fall, §8); never over 0.20 m up; extra sink at most 1.0 m/s |
| one contact sensor stuck on, in a steep bank in the air | **reported, see Q-2** |
| hops, takeoffs, touch-and-go, `closed_loop_test`'s flips | unchanged |

**Deliberate breaks, each of which a test must catch:** no contact memory; torque kept while lying; no latch; latch without contact; latch without tilt; latch on
rotation rate; reset allowed while tilted; the air E-stop's reset refused; a stalled clock counting; window one tick short; FAILSAFE_LATCHED left out.

**Then the usual gate:** full matrix, both 432-landing sweeps, 288 falls, fuzzers (a new rule: `LIMIT_FALLEN` never without contact), and 20 timing runs on a quiet Mac. Results go to
the operator before the commit.

## 6. What this does not fix

- **The fall itself.** Nothing balances a standing suit; landings leaning past the feet's hold still fall. That is a separate balance controller.
- **The impact on the person.** Structural loads and recovery are steps 5L and 5R.
- **Who may press reset.** Today any caller of the limiter can. Pilot authority and command security are M2P and M2S.
- **Fuel and exhaust.** The simulator only sets thrust to zero. Closing the real fuel valves after a fall, and hot exhaust near a lying person, belong to 5E and 5H.

## 7. Decisions (operator, 2026-12-28: all three approved as recommended)

**Q-1, approved. After a fall, latch off until someone resets it?** Yes, as R2 and R3. The alternative, idling with no latch, can fire again when the suit is rolled or lifted.

**Q-2, approved. What counts as contact on the real suit?** The simulator reports *any* part of the suit touching the floor. The step 4 spec says N-120 reads the *boots' load sensors*. A suit
on its side may have no load on its boots, so this fix would pass in simulation and **never trigger on the real suit**. Decision: make "contact on any part of the body, from
at least two independent sensors" a hardware requirement, keep the simulator's meaning, and add a boots-only run to show what is lost without it. Two sensors also
cover the stuck-on case in §5, where one bad sensor and a steep bank could switch the suit off in the air.

**Q-3, approved. Do this before 5d?** Yes. Otherwise 5d's results change when it is fixed later, and the 200 flights are run twice.

## 8. What the build measured (2026-12-28)

**The cause (§2) is confirmed.** Replaying 144 leaning touchdowns, 80 fall. Before the fix a fallen suit made 907 N on average on ticks *with* contact, nearly all of
it sideways, and one was thrown 28.5 m up. With the fix all 80 latch (77 in 0.5 s, three sliding at 3 to 4 m/s in about 1.1 s), none rises over 2 cm and nothing is made after the latch. The
three sliding ones fire once more before it, 822 N at most. Every run is the same to the last bit until the suit tips.

**The start values stay.** Over the 80 falls: quiet 0.05 s leaves some never latched; 0.15 and 0.20 s still let two fire again, for more lift lost.

**A clipped floor is a fall (operator, 2026-12-28).** 48 suits set 1 cm over the floor, tilted 0.62 to 0.9 rad and sinking, all flew on before the fix, up to 6.6 m high. With it 42
fall and are switched off, none over 0.14 m up. §5 had said never. Going quiet only after two or more contacts was tried and is worse: three falls never latch, and a suit laid on the floor is thrown 25 m.

**Contact sensing decides whether it works (Q-2).** With the boots' contact alone it never triggered in 8 runs. With one sensor stuck on, a suit banked 20 m up is switched off and falls.

**Everything else still passes (2026-12-29).** All native presets, every Python test, and 288 landings whose left boot fails in the last 3 m
(three masses, arms swinging; none meets the floor over 1.37 m/s). Both landing sweeps land 432 of 432, with
the same fastest touchdowns as before the fix: 0.498 m/s point mass; live 0.493 m/s, and 1.533 m/s in the 24 cases where no thrust can do better than 1.532.

**Speed: no slower, but `timing_test` does not pass every time on the Mac (2026-12-29).** The new version passed 15 of 20 runs. Timed in turn with the version before the fix, it failed 8 of 20
against 1 of 20; a second comparison, with the new version built in two folders, did not repeat that: 5 of 40 against 5 of 20. Both do the same work (176.5 and 176.6 billion instructions a run).
The failures are whole-flight p99.9 figures over 300 us, which one interruption can cause; since then every
`evaluate()` tick is judged on the fastest of three identical rounds, at the same limit, and the test passes 20 of 20.
