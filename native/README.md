# Native: the flight safety limiter

`SafetyLimiter` sits between the brain and the thrusters. Every control tick, the
command the brain sent (or nothing, if it sent nothing) goes in with the suit's
state; out comes the thrust the suit may actually apply, a verdict and the
limits that acted. The same compiled code runs under the Python simulation (via
`backend/safety/limiter.py`) and is meant to run on hardware.

## Interlocks

In order, each tick:

1. **Screen.** A non-finite state or command, or an unnormalised attitude
   quaternion, latches **STOPPED**: thrust exactly 0 until `reset_estop()` sees
   nominal telemetry. An E-stop request (`request_estop()`, a lock-free atomic,
   safe from any thread) latches the same way.
2. **Health.** Battery below `min_battery_soc` or temperature above `max_temp_c`
   latches **FAILSAFE_LATCHED**: a controlled descent the brain cannot override.
3. **Watchdog and attitude.** No new command for `watchdog_timeout_ms`, or tilt or
   rate past their limits, flies **FAILSAFE**: descend at
   `failsafe_descent_rate_m_s`, idle on the ground. It ends when the brain speaks.
4. **Sequence.** A command whose sequence number is not newer is **REJECTED**.
5. **Braking barriers.** The ceiling and floor barriers cap the vertical thrust so
   that, braking as hard as `brake_authority_fraction` of the suit's authority
   allows, it stops below `max_altitude_m` and meets `min_altitude_m` no faster
   than `max_touchdown_speed_m_s`, and sinks no faster than `max_descent_rate_m_s`.
   The plan includes the slew limit's reaction time and the one-tick staircase of
   the output, and finds where the suit actually stops in whichever phase it
   stops (hold, ramp or braking). The floor wins a conflict.
   **Landing:** the floor must be met no faster than `max_touchdown_speed_m_s`
   *and* with the thrust back at hover: braking thrust left at contact lifts the
   suit off, and shedding it keeps slowing the suit (by a²/(2J) for a
   surplus deceleration a at jerk J = slew/m), enough to stop it short and climb
   away. So each phase of the braking plan checks the speed against touchdown
   speed plus what the surplus at that moment will still shed, and adds the
   shed's distance, with two ticks of coasting for the output's lag. A descent from
   rest never reverses: tested across start heights, brains, slew rates and tick
   lengths, with any upward motion held below one slew step for one tick.
6. **Envelope.** Thrust magnitude within [`min_thrust_n`, `max_thrust_n`], lift
   first, horizontal thrust inside the `max_tilt_rad` cone.
7. **Slew.** The output moves at most `max_thrust_slew_n_per_s` × dt per tick. A
   clock that stalls or runs backwards holds the output and flags `CLOCK`; dt is
   capped at the watchdog period.

8. **Allocation (step 3, `docs/specs/step3_limiter_pipeline.md`).** The tick ends in
   four thruster setpoints, not one vector. Thruster telemetry is conditioned first
   (near-unit axes renormalized; each reading taken inside the band of thrust its
   thruster could be making, so sensor noise never reaches the allocator: step 5a). The vertical authority A_v is solved with the healthy
   thrusters in the upright body frame, and the barriers plan with it: a failed boot
   starts braking higher. A_v below the weight plus reserve means land now. It is
   cached per fault mask (16 slots, filled at arming): an unchanged geometry costs no
   LP, and a changed one is solved warm from that mask's own active sets. In
   `LIVE` geometry the attitude loop turns the net force into R_d and τ_d. The
   prioritized allocator then places them on the thrusters, and every setpoint is
   verified exactly (cones, bounds, slew, the net force) before it leaves. On the floor, unless
   asked to climb, balancing may not add lift (step 5 §11.1). A solver
   failure or a failed check latches the **hold** (S7): last verified directions,
   one scale ramping within slew to the failsafe demand. `POINT_MASS` geometry
   (sim3d until step 4) has zero levers, and the thrusters ride the ideal body.
9. **Fallen suit (`docs/specs/step5_fallen_suit.md`).** Tilted past `max_tilt_rad` with contact, and for
   `fallen_quiet_s` after the last contact, the suit asks for idle thrust and no torque. Tilted out for all of
   `fallen_window_s`, with contact on at least `fallen_min_contact_fraction` of it, it latches **STOPPED** with
   `FALLEN`, and `reset_estop()` refuses until it is upright. It needs contact sensed on any part of the body:
   with the boots alone it never triggers, and one stuck sensor can switch off a banked suit in the air.
10. **Arming.** `create()` takes the thrusters, `config/flight_control.yaml` and the
   control period, and refuses a geometry it cannot fly: rule F1 (gimbal and slew
   reach per tick), max_thrust_n ≤ Σ T_max, an attitude loop under
   `attitude_min_damping_ratio` or `attitude_min_phase_margin_deg`.
11. **Contact in the failsafes (`docs/specs/standing_balance.md` B5, C-5).** A silent or latched suit that is down idles its thrusters
   too, until it leaves the floor or drops. In those modes contact is believed only near the floor: at most `wow_contact_gap_m`
   plus how high the low corner of its soles would hold it at this tilt (`floor.hpp`: heel, toe or side, whichever way it leans). So a
   contact sensor stuck on aloft changes nothing. Once idle it stays so through a hop, up to where its farthest corner would lift it. `watch_for_fall` still takes contact as it comes (hazard H-14).

## Standing balance

`stance_balance.cpp` runs in the same tick, after `evaluate()`, and never touches a thruster. It says whether the ankles are
locked at an angle or released with a torque. They are released only with unbroken contact, near the floor, slow, upright and with
the thrusters carrying little; any one of those lost locks them that tick. Released, it keeps the centre of pressure ahead of
where the weight is heading, inside the sole and the drive's torque. Anything it cannot read locks them. It is armed with the
limiter's own envelope (`ankle`, `balance` in `config/safety_envelope.yaml`) and allocates nothing.

**What each status reports** (`SafetyStatus` in `suit.proto`), besides the thrust,
verdict, limits bitmask and mode:
- **Braking horizon** (read-only: it changes no output, proven bit-for-bit against
  the previous build): `braking_toward` (the ceiling when climbing, else the floor;
  `UNSPECIFIED` when stopped, as thrust off has no braking), `stopping_altitude_m`
  (where braking as hard as the barrier plans would end) and `braking_margin_m` (the
  room from there to that boundary; negative exactly when the barrier must act). It is
  the same `Approach` and `reach()` the barriers clamp with, so the MuJoCo halo, the
  HUD, Unity and reward functions all read the limiter's own numbers. Which barrier
  acted stays in `limits_hit_mask` (`CEILING`, `FLOOR`, `DESCENT_RATE`).
- **`clamped_thrust_delta_n`**: how far the applied thrust is from this tick's
  command (0 with no finite command), measured without overflow for huge commands.

- **`applied`, `torque_nm`, `thruster_fault_mask`, `vertical_authority_n`** (step 3):
  each thruster's verified setpoint, the torque they make about the centre of mass,
  the latched thruster faults, and A_v, the lift they can hold and brake with. Until a thruster fails, the floor
  barrier plans with less: what the worst survivable fault would leave (step 5).
- **`thruster_residual_n`** (step 5): the most any unmasked thruster's reading was from a
  thrust it could be making. Over `thruster_fault_residual_n` for `thruster_fault_window_s`,
  that thruster is masked.

`evaluate()` allocates nothing, takes no lock and throws nothing; the release
build measures it on thread CPU (`timing_test`: 300 µs at p99.9 with cold fault
ticks near saturation; screen-only paths 10 µs). Each `evaluate()` tick under the
300 µs is judged on the fastest of three identical rounds, so that one slow moment
of the machine does not fail it and a slow tick still does. The ticks a fault
strikes on are also judged alone.

## Bounds

`config/safety_envelope.yaml` holds every `SafetyEnvelope` field of
`protocol/exosuit/v1/suit.proto` and nothing else. The Python loader fails closed
on a missing, extra or non-finite value; `create()` then applies the range and
consistency rules (`src/envelope.cpp`, the one place they live) and refuses to
arm, naming the field. Vehicle mass and gravity come from the flight model.

## Building

C++20, clang, `-Wall -Wextra -Werror`, clang-tidy as errors (functions at most
`max_function_lines` of `config/native_guardrails.yaml`), no raw `new`/`delete`,
and a narrow `extern "C"` ABI (`include/exosuit/ffi.h`) that no exception crosses.
The ABI is versioned (`EXOSUIT_FFI_ABI_MAJOR`, also the library's SOVERSION;
`ffi.h` lists what each version changed). Every `[abi]` struct is checked at
compile time to be trivially copyable with standard layout, and the Python binding
refuses a library whose ABI major or any struct size differs from its own.

```bash
cmake --preset release && cmake --build --preset release && ctest --preset release -j 8 -LE timing
ctest --preset release -L timing                 # the timing budget, alone
python ../scripts/native_check.py               # all presets below, from clean
python ../scripts/native_check.py tsan fuzz     # some of them
```

| Preset | What it proves |
|---|---|
| `dev` | builds clean under clang-tidy; unit tests |
| `asan-ubsan` | no memory errors or undefined behaviour |
| `tsan` | the E-stop crosses threads without a data race |
| `release` | the timing budget, optimised |
| `fuzz` | libFuzzer on the limiter (output finite, within bounds and slew, STOPPED means 0) and on the envelope rules |

The sanitizer presets build at `-O1` with whole stacks: about three times as fast as `-O0`. Not `-O2`, which may remove the
undefined behaviour they look for. `-O1` has one gap of its own: a bad read whose value nothing uses is removed before
AddressSanitizer can see it. `dev` stays at `-O0`.

`native_check.py` runs tests side by side, one per logical core and never more than fit in `test_memory_share` of the memory.
`timing_test` runs alone afterwards, and fuzzers one at a time. `closed_loop_test` is a list of cases (`tests/shards.hpp`)
that CTest runs in as many parts as there are cores; `closed_loop_test.every_case_ran` then fails unless every case ran in
exactly one part. Run by hand, the binary runs them all.

Clang-tidy and libFuzzer come from Homebrew LLVM on macOS (`brew install llvm`).
The structs in `include/exosuit/protocol_v1.h` are generated: edit
`suit.proto`, then run `python protocol/codegen.py`.
