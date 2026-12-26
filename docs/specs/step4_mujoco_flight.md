# Step 4: MuJoCo actuators, live geometry and the flight test matrix

Status: **approved 2026-12-24** (D-1 to D-7, five refinements folded in). Built in order 4a-4f.
Branch `feat/step4-mujoco-flight`, cut from main `0b3a956`. Parent spec: `multi_thruster_flight.md` §3,
§7 rows 1-4 and §11 step 4. This spec carries the five locks of 2026-12-24 and the three Step 4 decisions
taken that day (boot box first, the robust deadband, the silhouette centre of pressure). Weight-on-wheels
ground idle, first planned as its own later step, was brought into 4a on 2026-12-24 (§3.2). Life support is its own track after M4.

## 1. What Step 4 changes, in one paragraph

Today the 3D world flies one net force at the centre of mass (POINT_MASS, `ThrusterEcho`), with the limbs held
at rest. Step 4 makes MuJoCo the plant the limiter really flies:
- four thruster sites, each with a first-order thrust lag and a rate-limited gimbal advanced every physics
  substep;
- LIVE geometry (levers, axes and inertia read from the articulated model every tick);
- limb movement in flight, with an open-loop feedforward (§6);
- wind, with drag at a measured centre of pressure.

The limiter gets one new mechanism, the certified authority deadband (lock 1), so that moving limbs stop
costing a full authority solve on every tick.

## 2. Facts measured for this spec (2026-12-24, on main `0b3a956`)

| Fact | Value | How |
|---|---|---|
| Moving-limb `evaluate()` (0.1 mm per tick lever drift, release build) | steady p50 116 µs, p99 361 µs, p99.9 393 µs; fault tick max 378 µs; tick after a fault max 424 µs | `timing_test` workload, split by tick type (scratch probe) |
| The same, limbs still | steady p99.9 125 µs; tick after a fault max 153 µs | same probe |
| Authority cache key | body frame (identity attitude, body up), so attitude motion alone never misses; **lever or axis motion past 1e-9 always misses** | `allocator.cpp` `same_geometry`, `flight_pipeline.cpp` `authority_request_in` |
| A_v against the moment reserve, 100 kg, healthy | 2186 N at 20 N·m, 2172 at 40, 2158 at 60 | oracle LPs (HiGHS), 12 facets |
| The same, palm out | 1796 N at 20 N·m, 1685 at 40, 1571 at 60 | same |
| The reserve at which a §7 verdict flips | 100 kg palm out: fly up to **44.67 N·m**. 120 kg CoM-offset boot out: fly up to **54.37 N·m**. The other four keep their approved verdicts to 60 N·m | bisection on the oracle |
| Current aerodynamics in a 10 m/s gust | about 12 N lift and **3 N drag** (`wing_area 2.0`, `Cd0 0.02`, applied at the CoM, from the ground velocity, no wind) | `world._aerodynamics` |
| Look's boot sole (Block 4C) | 0.128 × 0.328 m; suit frame x 0.1575-0.2855, z −0.085 to +0.243 (toe forward) | `multi_thruster_flight.md` step 1 note (look y is −spec z) |
| Spec's boot box | size [0.13, 0.07, 0.30], centre [0.2015, 0.035, 0.035], so x 0.1365-0.2665, z −0.115 to +0.185 | `suit_spec.yaml` |
| Arm mass per side | 2.67 + 2.10 + 0.8 (palm thruster) = 5.57 kg | `suit_spec.yaml` |
| `limb_torque_feedforward_nm` | already finite-checked and added into τ_d natively; the world sends zero until 4d (§6.1) | `safety_limiter.cpp:351`, `flight_pipeline.cpp:197` |
| Articulation schedule | **does not exist yet.** `telemetry.yaml` `pilot` has only gains | grep |

Two of these change the plan, and both are dealt with below:
- The current aerodynamics cannot make a 10 m/s gust matter (§7, D-2).
- At a realistic arm-swing speed, a deadband certificate lasts only a few ticks (§4.5, D-1).

## 3. Step 4a first: re-measure the boot collision box (protected `suit_spec.yaml`)

The look's boot is 2.8 cm longer and toe-forward since Block 4C. The collision box follows the look's sole,
and its height stays the same.

```diff
 # config/suit_spec.yaml, skeleton.segments, boot_l (boot_r mirrors it)
-       box_m: {size: [0.13, 0.07, 0.30], centre: [0.2015, 0.035, 0.035]}}
+       box_m: {size: [0.128, 0.07, 0.328], centre: [0.2215, 0.035, 0.079]}}
```

- **Where the numbers come from.** They are the look's sole extents: x 0.1575-0.2855 and z −0.085 to +0.243.
  A new test reads `asset_manifest.json`'s boot bounds and requires the box to match them within 1 mm. The
  tolerance goes in `config/flight_tests.yaml` (§9).
- **Height is unchanged.** The box spans y 0 to 0.07, as before. The sole stays at y = 0 (the user's
  "z = 0.0"), so `floor_gap_m` and the 0.9757 m CoM height stay exactly the same: the box's mass moves only in
  x and z. Predicted shift of the whole-body CoM: +1.2 mm toward the toe, and zero laterally (the mirrored
  boots cancel). Parity re-measures it, and `multi_thruster_flight.md` §2 records the new value.
- **Thruster exit inside the sole.** The exit stays at [0.180, 0.020, −0.004], 2.25 cm in from the box's
  inner edge. The 55 mm keep-out (45 mm exit radius + 10 mm `thruster_keep_out.margin_m`) is a look rule
  (`nozzle_zones`), not a collision rule. 4a re-runs the assets suite to show the sole still clears it.
- **Gate 4a, before anything else in Step 4:**
  - parity green;
  - the 432-landing sweep 432/432 on the unchanged POINT_MASS path, with the fastest touchdown and the
    tilt reported against Step 3's 0.500 m/s and 0.220°;
  - any heel-to-toe rocking change measured and recorded with its cause, as in step 1.

  It commits separately, so a regression is bisectable to the box alone.

### 3.1 What the gate found (2026-12-24) and its cause

With the new box the POINT_MASS sweep landed 401/432. All 31 failures are the constant brain at 0.995 of
hover. Every one tips over backward and ends lying at 89.65°. Every case at 0.99 or below passes, and the
fastest touchdown is 0.500 m/s.

**Energy audit** (case 30 m, 10 ms, 0.995, constant, 3000 N/s; every substep):
- **Nothing pumps the motion.**
  - The applied thrust is 975.76 N on every tick after touchdown (two distinct values, 3e-5 N apart), and no
    limit acts.
  - From 0.5 s all of the 4.9 N left on the floor is on the heel edge, with the toe in the air.
  - The pitch moves one way only, backward. |ω| falls from 0.021 rad/s at 0.5 s to its least, about
    0.0125 rad/s, near 5°, then grows as the CoM passes the heel edge.
- **It is one passive fall over the top, not a rock that grew.**
  - The touchdown leaves about 0.024 J of pitch energy, ½ · 109 kg·m² · (0.021 rad/s)².
  - The 5 N barrier left between 0.6° and the 4.9° tipping angle is about 0.014 J.
  - A passive pendulum would cross the top at about 0.014 rad/s; 0.0125 rad/s was measured, the gap being servo
    losses.
  - (The earlier "first rock peaks at 4.6°" was the largest angle in a 0-5 s window while the lean was still
    growing, not a peak.)
- **Why the new box does it and the old one did not.**
  - The footprint's centre is now 8.05 cm ahead of the CoM (3.8 cm before), so the touchdown impulse pitches
    the body back harder.
  - The heel edge is 8.35 cm behind the CoM (11.2 cm before), so the 5 N barrier fell from 0.032 J to 0.0178 J.
  - At full weight the same barrier is 3.50 J.

**Operator decision (2026-12-24).** The box stays exact to the look's boot (Block 4C, side IoU 0.885). The root
cause is the limiter holding 99.5 % of the suit's weight in thrust after it has landed, so weight-on-wheels
ground idle comes forward from its later step into 4a (§3.2).

### 3.2 Weight-on-wheels ground idle (`LIMIT_GROUND_IDLE`), built before 4b

**Rule.** A new latch in `SafetyLimiter`, evaluated each tick in NOMINAL mode before the vertical barrier.
The failsafe already idles on the ground, and STOPPED is unchanged.

1. **Arming (takeoff-safe).** The latch arms only while all three of these hold together:
   - **contact:** `state.on_ground` (the contact flag; on N-120, the boots' load sensors);
   - **low speed:** |v_y| ≤ `wow_max_speed_m_s`;
   - **no climb asked:** the command's upward component < `wow_cutback_thrust_fraction` · m g.

   *Step 4f-0 replaced the unbroken count below by a rolling window (`wow_window_s`, `wow_min_contact_fraction`):
   `step4_lag_aware_landing.md` §7, L-4. The integer-tick rule and the stalled clock are unchanged.*

   They must hold together for `wow_debounce_s`, counted in ticks of control time, never wall time. Any tick
   that breaks one of them resets the count to zero, so a 0.2 mm hop after touchdown restarts it.

   **Integer ticks (lock 1).** `create()` turns `wow_debounce_s` into a whole tick count once:
   - n = max(1, ⌈x · (1 − 4ε)⌉), where x = `wow_debounce_s` / `control_dt_s` and ε is the double's machine
     epsilon (`std::numeric_limits<double>::epsilon()`), not a tuned constant.
   - So 0.10 / 0.01 gives 10 ticks, never 11, whatever the quotient's last bit.
   - The latch counts ticks against n and never adds up seconds.
   - **A stalled clock** (dt = 0, `LIMIT_CLOCK`) changes nothing in the latch: no count, no reset, no release.
     The output is held on such ticks anyway.
2. **Engaged.**
   - **Target.** The vertical target is replaced by `min_thrust_n` (0 on N-120), and the whole thrust vector
     target becomes kUp · `min_thrust_n`, as the on-ground failsafe already does.
   - **Ramp.** The existing slew limit ramps the applied thrust down, so the ramp never exceeds the
     thrusters' slew. LIVE attitude control runs until the latch engages, through the whole debounce. From the
     engaged tick the ramp asks zero torque.
     - **Why (a change from the lock's first wording, found in 4a):** a suit at rest on its boots with any
       tilt the floor holds (a slope, a boot edge) gives the attitude loop an error the floor will not let it
       correct. It then asks for torque for ever. N-120 can only make that torque with thrust, so the thrust
       never fell under `direction_epsilon_n`: 16 N ideal, 78 N lagged, in the tilted-touchdown test.
     - **What changes:** the floor carries the attitude once the weight is on the boots. A ramp that asks no
       torque neither holds thrust up nor pushes the suit toward a tip.
   - **Reporting.** `LIMIT_GROUND_IDLE` is marked on every engaged tick.
   - **A hop does not release it.** Losing contact for a tick (a hop) does not release the latch: the suit
     comes back down at idle.
3. **Release.** The latch releases at once, on the same tick, on either of:
   - **deliberate takeoff:** the command's upward component ≥ `wow_takeoff_thrust_fraction` · m g. Normal flight
     resumes from the applied thrust, under the usual slew limit and barriers. Commands between the two
     fractions change nothing: an engaged latch stays engaged and an armed count keeps counting only below
     the cutback. That is the hysteresis.
   - **leaving the floor (lock 2):** **no contact** (`!state.on_ground`), **and** either
     altitude > `min_altitude_m` + `wow_contact_gap_m` or v_y < −`wow_drop_speed_m_s`. This covers a suit pushed
     or dropped off an edge while idling. The floor barrier then brakes it as in any descent.
     - **Grounded on a raised pad:** the altitude is over the gap, but contact holds, so the latch does not
       release.
     - **Why a separate drop speed.** The drop test cannot reuse `wow_max_speed_m_s` (0.05 m/s). At idle
       thrust, a hop of only 0.13 mm already comes back down at √(2 g h) = 0.05 m/s, and a 0.6 mm hop at
       0.11 m/s. That would release the latch on every hop's way down and chatter. `wow_drop_speed_m_s`
       (0.3 m/s) is reached after a 4.6 mm free fall: a hop that high is no hop, and a real ledge drop passes
       it in about 30 ms.
   - A mode change out of NOMINAL, an e-stop or a reset also clears the latch and its count.

   **Why altitude and not `floor_gap_m`.** `floor_gap_m` is the simulator's exact gap, which a suit cannot
   measure. The limiter already reads altitude (the ground point's height, the one the floor barrier uses),
   and `wow_contact_gap_m` keeps the release clear of the 0.9 mm the soles' midpoint rides up while rocking.
4. **Determinism.** The latch state and its tick count live in the limiter's fixed state, with nothing
   allocated. A replay gives the same engaged tick, bit for bit.
5. **Precedence.** The latch acts only on the NOMINAL target. STOPPED (e-stop, invalid telemetry,
   `LIMIT_STATE_INVALID`), FAILSAFE_LATCHED and FAILSAFE run first and are never overridden. Slew, the
   envelope and the fault mask apply after it as on every tick.

**Protected `config/safety_envelope.yaml`:**

```diff
+# Weight-on-wheels ground idle (docs/specs/step4_mujoco_flight.md §3.2)
+wow_debounce_s: 0.10                # contact, low speed and no climb held this long before thrust idles
+wow_max_speed_m_s: 0.05             # |vertical speed| at most this while arming
+wow_cutback_thrust_fraction: 1.01   # arming needs the command's upward thrust under this share of the weight
+wow_takeoff_thrust_fraction: 1.05   # a command at or above this share of the weight releases at once
+wow_contact_gap_m: 0.02             # released (no contact) when the altitude rises this far above min_altitude_m
+wow_drop_speed_m_s: 0.30           # released (no contact) when sinking faster than this: dropped off an edge
```

**`envelope.cpp` rules**, refused at arming:
- every value finite;
- `wow_debounce_s` ≥ the control tick;
- 0 < `wow_max_speed_m_s` ≤ `max_touchdown_speed_m_s`;
- 0 < `wow_cutback_thrust_fraction` < `wow_takeoff_thrust_fraction`;
- `wow_takeoff_thrust_fraction` · m g ≤ `max_thrust_n` (takeoff must be possible);
- `wow_contact_gap_m` > 0;
- `wow_max_speed_m_s` < `wow_drop_speed_m_s` ≤ `max_descent_rate_m_s`.

**Proto (protected):**

```diff
 message SafetyEnvelope {
   ...
   // 18-19 (thruster_fault_residual_n, thruster_fault_window_s) ship with step 5's residual detector
+  double wow_debounce_s = 20;
+  double wow_max_speed_m_s = 21;
+  double wow_cutback_thrust_fraction = 22;
+  double wow_takeoff_thrust_fraction = 23;
+  double wow_contact_gap_m = 24;
+  double wow_drop_speed_m_s = 25;
 }
 enum Limit {
+  LIMIT_GROUND_IDLE = 21;        // weight on the boots: thrust held at idle until a takeoff command
 }
```

**ABI (lock 3).** The C entry points are unchanged. The envelope struct grows through `codegen.py`, and the
Python loader, the stream and the HUD read the new limit from the descriptor.
- A larger struct is an incompatible layout, so `EXOSUIT_FFI_ABI_MAJOR` goes 3 → 4 (minor 0), as does the
  binding's `ABI_MAJOR`.
- `codegen.py --check` and the binding's `exosuit_abi_struct_size` comparison prove both sides agree.

**Fuzzer (lock 3).** `limiter_fuzz` gains WoW invariants:
- `LIMIT_GROUND_IDLE` is never reported in any mode but NOMINAL, so it never overrides STOPPED,
  FAILSAFE_LATCHED or `LIMIT_STATE_INVALID`;
- the applied thrust's change per tick stays within the slew limit on idle ticks too;
- a masked slot is exactly 0.0 N while idle;
- the latch never engages without contact.

The fuzzer's input gains the command's upward fraction near the two thresholds, so the hysteresis is
reached.

**Static stance check (`parity.py`, protected; refinement 2 of the decision).** Parity refuses a model whose
rest `subtree_com`, projected on the floor, lies inside the boots' support polygon by less than
`stance.min_tipping_margin_m`. The polygon is the convex hull of both boxes' bottom faces. The measured margin
today is 8.35 cm, at the heel. The threshold goes in the protected `suit_spec.yaml`:

```diff
+stance:
+  min_tipping_margin_m: 0.06        # rest CoM inside the boots' support polygon by at least this (parity)
```

**Tests and gate (4a):**

| Test | Pass |
|---|---|
| Native closed loop: touchdown at 0.995 W | latch engages `wow_debounce_s` after the last contact break; thrust at idle within weight / slew + one tick; on the floor from then on |
| Native: deliberate takeoff from rest (command 1.2 W) | never engages; leaves the floor on the first ticks the slew allows |
| Native: re-takeoff (land, idle, command 1.1 W) | releases on the command's tick; climbs |
| Native: hover 2 cm above the floor at 1.0 W | never engages (no contact) |
| Native: tilted touchdown (0.3 rad) | engages only once contact, low speed and no climb hold together; attitude loop active until thrust < `direction_epsilon_n` |
| Native: commands of 1.02-1.04 W while engaged | stays engaged (hysteresis) |
| Native: pushed off an edge while engaged | releases at `wow_contact_gap_m` (no contact); floor barrier brakes |
| Native: grounded on a raised pad (altitude 0.5 m, contact) | engages and stays engaged |
| Native: dropped off a pad while engaged | releases once sinking past `wow_drop_speed_m_s`, or above the gap with no contact |
| Native: 0.6 mm hop while engaged | stays engaged through the hop and its return |
| Native: a stalled clock while arming | the count holds: engages on the n-th advancing tick |
| `allocator_test`, fuzzers, `native_check` all presets | green; T1 timing unchanged |
| Assets: the footprint test and the nozzle-zone check | pass with the exact box |
| Parity: the stance margin | 8.35 cm ≥ 6 cm; a test moves the CoM back past it and arming is refused |
| 432-landing sweep, `near_weightless_settling` removed from `landing_sweep.yaml` | **432/432**: no floor contact lost after touchdown on any tick, no tip-over, upright within 2°, at rest |

## 4. Lock 1: the certified authority deadband

Built in 4c. §4.1-4.6 describe what is in the code; §4.7 lists where it departs from the first draft, and why.

### 4.1 What is proved

Each fault mask's slot holds a **certificate** instead of an exact-match cache entry. A certificate is:
- an anchor geometry g₀: body-frame levers r_i⁰ and axes a_i⁰;
- the vertical interval [L_rob, A_v,rob] of an LP that is deliberately harder than any pose near g₀.

The claim: for every pose g whose levers and axes satisfy

$$\varepsilon(g)=\sqrt3\sum_{i\ \text{healthy}} T_{\max,i}\,\lVert r_i-r_i^0\rVert_2\ \le\ \rho_m,
\qquad \angle(a_i,a_i^0)\le\delta_a\ \ \forall i,$$

the true interval contains the certified one: [L_rob, A_v,rob] ⊆ [L(g), A_v(g)]. That gives
A_v,rob ≤ A_v(g) and L_rob ≥ L(g). The proof is by set inclusion, in two parts.

**Forces (cones and caps).** Each healthy thruster's LP set at g₀ is the inscribed, capped polytope
P_N(a⁰, θ_q, T_q), with:
- θ_q = θ_in − δ_a, where tan θ_in = tan θ · cos(π/N). This is the circular cone inscribed in the facet
  polytope;
- T_q = T_max / √(1 + κ²), where κ = tan(θ/2)/cos(π/N). This is the umbrella cap's nearest plane.

Then P_N(a⁰, θ_q, T_q) ⊆ cone(a⁰, θ_q) ∩ ball(T_q) ⊆ cone(a, θ_in) ∩ ball(T_q) ⊆ P_N(a, θ, T_max). The middle
step is the triangle inequality on angles. Every force the certified LP may use is one the true LP may use
at g.

**A non-zero T_min (refinement 3).** Every N-120 thruster has `min_thrust_n` 0 today, but the proof keeps a
floor anyway. The certified axial bound is a⁰·f ≥ T_min / cos θ_in. For f in cone(a⁰, θ_q), the angle to any a
within δ_a is at most θ_in, so a·f ≥ ‖f‖ cos θ_in ≥ (a⁰·f) cos θ_in ≥ T_min. It is identically 0 today, and
an allocator test arms a thruster with T_min > 0 to exercise it.

The cost is measured in 4c before δ_a is tuned:
- boots: θ_in = 14.51° against 15°, T_q = 0.991 T_max;
- palms: θ_in = 24.25° against 25°, T_q = 0.975 T_max;
- plus δ_a.

**Torque (levers).** Force does not depend on the levers, so the error in torque is
E(f) = Σ (r_i − r_i⁰) × f_i, with ‖E‖₂ ≤ Σ ‖Δr_i‖₂ T_max,i = ε/√3.

At a fixed vertical force F, let S₀ be the anchor's convex set of achievable torques. Each target's feasible
F set is an interval, so at any F in [L_rob, A_v,rob] all six inflated targets ±(R + ρ_m)e_k lie in S₀. S₀
therefore contains their hull, the ℓ₁ ball B₁(R + ρ_m).

The true set S satisfies h_S(u) ≥ h_{S₀}(u) − ‖u‖₂ ε/√3 ≥ (R + ρ_m)‖u‖_∞ − ε‖u‖_∞. With ε ≤ ρ_m this is
at least R‖u‖_∞ = h_{B₁(R)}(u), so S ⊇ B₁(R) and every true reserve target is holdable at F.

- **No separate axis-rotation torque term is needed.** Torque depends only on f and r, and axis rotation is
  already covered by the cone step.
- **The reserve inflation is √3 Σ T_max,i ‖Δr_i‖₂, not Σ T_max,i δ_r.** The √3 converts the 2-norm torque
  error into the ∞-norm target the reserve uses. With the lock's constant the proof fails along a body
  diagonal. The spec uses √3.
- **The certificate measures the sum, not one radius.** It checks the live ε every tick, so boots that barely
  move (only the CoM shift moves them) consume little, and fast palms consume the most. No per-thruster
  radius is needed.
- **The cone-aware bound (refinement 1).** Every certified force satisfies ‖f_i‖ ≤ T_q,i and lies in
  cone(a_i⁰, θ_q,i). Let φ_i, in [0, π/2], be the angle between the line of Δr_i and a_i⁰. The largest ‖Δr_i × u‖
  over unit u in that cone is

  $$\ell_i=\lVert\Delta r_i\rVert\,\sin\!\big(\min(\varphi_i+\theta_{q,i},\ \tfrac{\pi}{2})\big),
  \qquad \varepsilon=\sqrt3\sum_i T_{q,i}\,\ell_i.$$

  It is never larger than the plain bound, because ℓ_i ≤ ‖Δr_i‖ and T_q ≤ T_max. The rest of the proof is
  unchanged. The plain bound stays in the oracle as a cross-check, and the 2000-pose inclusion test runs on this one.
- **The low-thrust bound.** The lower LPs carry their own inflation ρ_low ≤ ρ, because ρ on L raises the least lift
  the suit can hold. A small lift also bounds the torque error: each certified force makes at least
  ‖f_i‖ cos(∠(a_i⁰, up) + θ_q,i) of lift, so at lift F the error is at most
  need(F) = min(ε, √3 F · max_i ℓ_i / cos(∠(a_i⁰, up) + θ_q,i)). Where a certified cone reaches the horizontal
  there is no such bound, and need(F) = ε.
- **The reserve check.** The segment from a target's lower LP point (R + ρ_low at L_s) to its upper one (R + ρ at
  U_s) lies in the anchor's convex set, so the certified reserve rises linearly between them. Reserve less need is
  convex in F, so three lifts decide it: both ends of [L_rob, A_v,rob] and the point where need's two bounds
  cross. The pose is certified when need ≤ reserve at all three, for all six torque targets. With ρ_low = ρ, as
  shipped, this is at least as permissive as ε ≤ ρ.
- **Zero-torque value.** The certificate leaves `zero_torque.upper_n` alone and reports A_v,rob there. That is
  conservative, because A_v,rob ≤ A_v(g) ≤ U₀(g).
- **When the certificate is infeasible** (A_v,rob = 0, the land-now regime), the slot solves exactly at the
  live pose every tick, as Step 3 does. A deadband never manufactures a land-now verdict: the S7 latch acts on
  exact solves only. A feasible certificate can also miss the weight by its margin alone, so before S4 latches the
  limiter solves the exact LPs at the live pose, and those decide.

### 4.2 The refresh: certificate-driven, never blind polling

Each tick the limiter computes the pose's **spent share**: the larger of the lever share (need over reserve,
§4.1) and the axis share (the largest angle over its group's δ_a). A pose with a share above 1 is not certified.

1. **Valid, and no refresh is due:** use it. Nothing is solved.
2. **Valid, and a refresh is due:** start one, if none is running. It is due when either holds:
   - the spent share reaches `authority_refresh_trigger_fraction`;
   - the certificate's predicted life left, at the last tick's rate, is no longer than the refresh takes
     (⌈14 / LPs per tick⌉ ticks) plus `authority_refresh_lead_ticks`.
   - The next anchor is extrapolated to the middle of the next certificate's expected life:
     g_next = g + ġ · (k/2)·dt. Here ġ is the last two ticks' difference, and k is the number of ticks the
     last tick's rate predicts, for the levers or the axes, whichever runs out first.
   - **Bounded, geodesic extrapolation (refinement 2).**
     - Levers are extrapolated linearly. The shift g_next − g is then scaled by
       min(1, `max_extrap_fraction` · ρ_m / ε(g_next − g)), where ε is the same bound measured from g.
     - Each axis is extrapolated on S²: rotated about a_prev × a by (k/2) times the last tick's angle. This is
       exact unit length, with no renormalisation drift. The angle is clamped to
       `max_extrap_fraction` · δ_a.
     - So a sinusoidal turnaround can overshoot the anchor by at most that fraction of the region, never out of
       it.
   - The 14 LPs (7 targets, upper and lower) are solved `authority_refresh_lps_per_tick` per tick, in a
     second problem buffer, warm-started from the same mask's current certificate.
   - The old certificate stays in use until the new one is complete. The new one replaces it only if g
     satisfies the new one's conditions at that tick; otherwise the refresh restarts from the live pose.
3. **Invalid (a spent share above 1):** solve synchronously at the live pose, as Step 3 does today,
   and set `ALLOCATION_FLAG_AUTHORITY_FORCED`. This is the only path that can cost a full solve on a moving
   tick, and the timing gates count it.

**Aborting a refresh (refinement 2).** A mask change, or a forced synchronous solve on any mask, discards
the in-flight refresh deterministically. The buffer is marked empty and its target index is reset, with nothing
freed or allocated. The next refresh starts from the live pose. Unit tests cover:
- a turnaround reversal mid-refresh (the swing reverses while the LPs are being solved);
- a thruster failing mid-refresh;
- a forced solve mid-refresh.

In each case the A_v sequence must be bit-identical across two replays, and every certificate must pass the
inclusion check.

**Determinism.** Every branch depends only on the state, with no wall clock involved. A replay of the same
telemetry gives the same certificates, the same tick of each switch and bit-identical A_v. A test replays a
swing twice and compares every A_v bit for bit.

**Same-mask smooth warm starts.** A refresh starts from its own slot's active sets, never from another mask's.
A mask change starts the new mask's slot from its own last certificate's active sets (primed at create, as in
Step 3).

### 4.3 The fault during a swing

A mask change invalidates nothing in the other slots, but the new mask's certificate is from wherever its
limbs were at create (or at the last fault). The fault tick therefore solves the new mask synchronously at
the live pose, warm-started from its own slot. That is the 378 µs max measured today with misses on every
tick. Two things lower it under Step 4:
- the tick before the fault no longer pays a solve of its own, because the healthy certificate was valid;
- the new mask has 9 variables, not 12.

**Gate:** p99.9 over the fault ticks of the fault-during-swing benchmark ≤ 300 µs (§9 T3). If the measurement
misses, D-1 decides.

### 4.4 Settings: protected `config/flight_control.yaml`, `allocation:` section

| Key | Value | Meaning |
|---|---|---|
| `authority_deadband_torque_nm` | 15.0 | ρ, healthy: the upper LPs' inflation |
| `authority_deadband_faulted_torque_nm` | 15.0 | ρ, any thruster masked |
| `authority_deadband_low_torque_nm` | 15.0 (10.0 since 4d+, `step4_palm_push.md` §6) | ρ_low: the lower LPs' inflation |
| `authority_deadband_boot_axis_rad` | 0.02 | δ_a of the boots |
| `authority_deadband_palm_axis_rad` | 0.02 | δ_a of the palms, which turn with the forearms |
| `authority_refresh_trigger_fraction` | 0.5 | start the next certificate at this spent share... |
| `authority_refresh_lead_ticks` | 1.0 | ...or this many ticks before its LPs would finish late |
| `authority_refresh_lps_per_tick` | 7 | a refresh's 14 LPs take two ticks |
| `authority_max_extrap_fraction` | 0.45 | an extrapolated anchor stays within this share of its budgets |

The operator locked the three ρ and the two δ_a during 4c. An oracle test holds every §7 verdict unchanged at R + ρ.
Healthy ρ came down from the proposed 40 N·m: at rest, ρ 40 with the tightened cones took A_v from 2186 to 2130 N and
raised L from 146 to 488 N, and L is the lift floor (§5.3).

`envelope.cpp` gains range checks:
- every ρ ≥ 0 and finite, and ρ_low no larger than either ρ;
- 0 ≤ δ_a < θ_in for each group, against each armed thruster's own inscribed cone;
- lead ticks ≥ 0;
- trigger fraction and `max_extrap_fraction` in (0, 1);
- LPs per tick in 1..14.

`authority_cache_geom_tol` is retired, its name and number reserved: a certificate with ε = 0 is the old exact hit.
`codegen.py` now lets a released field leave the ABI only that way.

### 4.5 The honest arithmetic: how long a certificate lasts

This is the estimate made before 4c, at the proposed ρ of 40 and 15 N·m. It counts levers only; §4.7 has what was measured.

A symmetric arm swing moves the palms at speed v. The CoM moves at most about 0.11 v (5.57 kg per arm,
both arms), and the boot levers move with it. Then

ε̇ ≈ √3 (2·350 + 2·750·0.11) v ≈ 1500 v N·m per second, which is **15 v N·m per tick**.

| Palm speed | Consumed per tick | Healthy certificate (ρ 40) lasts | Faulted (ρ 15) lasts |
|---|---|---|---|
| 0.05 m/s (posture drift, servo sag) | 0.75 N·m | 53 ticks | 20 ticks |
| 0.3 m/s (slow reach) | 4.5 N·m | 9 ticks | 3 ticks |
| 1.0 m/s (0.5 rad swing at 0.5 Hz, a 0.65 m arm) | 15 N·m | 2.7 ticks | 1 tick |

The certificate removes the per-tick solve for drift and slow reaches. A fast swing still needs about one
refresh every 2 to 3 ticks, which is 14 LPs over that window: about 5 to 7 LPs per tick. The anchor
extrapolation (§4.2) roughly doubles the life at a constant velocity, because the error then grows with
acceleration, not speed.

Whether 4 to 7 LPs per tick fit in 300 µs p99.9 was the 4c measurement: they do (§4.7).

**D-1 (operator, after the 4c numbers), if a fast swing misses 300 µs:**
- **(i) Recommended:** cap the swing schedule's palm speed in `telemetry.yaml` at the speed that passes, and
  record it as a pilot limit.
- **(ii)** Raise healthy ρ further: about 7 N of A_v per 10 N·m.
- **(iii)** Accept a forced solve on those ticks, so the gate fails.

The 300 µs cap is not raised, and nothing polls every N ticks. No D-1 fallback was needed (§4.7).

### 4.6 ABI diff (protected `protocol/**`)

```diff
 message FlightControlConfig {
-  double authority_cache_geom_tol = 26;      // a mask's cached authority serves geometry within this (m, unit axes)
+  reserved 26;                               // authority_cache_geom_tol: replaced by the certificate (step 4)
+  reserved "authority_cache_geom_tol";
   ...
+  double authority_deadband_torque_nm = 29;          // rho, healthy mask
+  double authority_deadband_faulted_torque_nm = 30;  // rho, any thruster masked
+  double authority_deadband_boot_axis_rad = 31;      // delta_a, boots
+  double authority_deadband_palm_axis_rad = 32;      // delta_a, palms
+  double authority_deadband_low_torque_nm = 33;      // rho_low <= both rho
+  double authority_refresh_trigger_fraction = 34;    // (0, 1)
+  uint64 authority_refresh_lps_per_tick = 35;        // 1..14
+  double authority_max_extrap_fraction = 36;         // (0, 1)
+  double authority_refresh_lead_ticks = 37;          // >= 0
 }
 enum AllocationFlag {
+  ALLOCATION_FLAG_AUTHORITY_FORCED = 8;     // the certificate expired before its refresh finished: solved now
+  ALLOCATION_FLAG_AUTHORITY_REFRESHED = 9;  // a refreshed certificate took over this call
 }
 message AuthorityResult {
+  double deadband_used_nm = 12;             // epsilon against this mask's certificate (0 for an exact solve)
 }
 message SafetyStatus {
+  double authority_deadband_used_nm = 14;   // the same, for the stream, the HUD and the timing tests
 }
```

`AuthorityRequest` and the C entry points are unchanged: `exosuit_allocator_authority` keeps its signature,
and the certificates and the refresh buffer live inside the allocator. They are fixed-size, so there is no
allocation per tick. One entry point is new: `exosuit_allocator_exact_authority`, the uncertified LPs, for the oracle.
The ABI is 5.

### 4.7 What 4c measured, and what changed (2026-12-25)

- **The axes run out first, not the levers.** The palms ride the forearms, so an arm swing turns their axes:
  0.02 rad is about 1.3 ticks at 1 m/s. The trigger therefore watches both budgets, and a second, deadline
  trigger starts a refresh in time to finish.
- **The proposed 0.5 rad arm swing fails S4 exactly**, with no deadband involved: past about 0.25 rad the least
  holdable lift exceeds the suit's weight. T2 and T3 fly 0.2 rad at 0.5 Hz, about 0.38 m/s at the palm.
  **§6.2 flies it at 0.2 rad.**
- **`legs_tucked` as proposed (-0.6, +1.0) also fails S4 exactly**, past half its ramp: the feet move forward of the
  CoM. About 0.4 of it stays flyable on certificates. **§6.2 flies that.**
- **The first cone-aware bound was wrong to claim it never exceeds the plain one.** The oracle caught it: the sum of a
  perpendicular and a parallel term can. §4.1 now has the exact maximum over the cone.
- **Settings:** §4.4, with a separate δ_a per group, ρ_low and the lead ticks added.

- **Timing, alone on the Mac** (release build with the §5.5 fix, five runs, Low Power Mode on, battery; worst p99.9 thread
  CPU of the five, against 300 µs):

  | Test | Before the §5.5 fix | With it |
  |---|---|---|
  | Allocator tick | 56 µs | 56 µs |
  | T1, `evaluate()` live | 62 µs | 62 µs |
  | T2, arm swing | 107 µs | 110 µs |
  | T3, arm swing with faults | 147 µs | 154 µs |
  | T3, its 799 fault ticks | 172 µs | 178 µs |

  Five more runs on mains power with Low Power Mode off were no faster: with the fix, 57, 64, 113, 157 and 192 µs in
  the table's order. All ten runs passed.

  With Blender rendering beside it, both versions went over 300 µs on T3's fault ticks: timing runs are made alone.

## 5. Lock 2: exact per-substep actuators and the locked-joint parity gate

### 5.1 The world adapter (`backend/sim3d/world.py`, `loop.py`; not protected)

At each control tick the world receives the limiter's `applied` setpoints (thrust and world direction per
slot). For each of the 5 physics substeps (physics_dt 0.002 s, control_dt 0.01 s):

- **Direction.** The tick's world direction goes into the thruster's segment frame once, at the start of the
  tick. The gimbal holds an angle on its segment, as the native plant holds it on the body. That target is first
  clamped into the thruster's true cone θ_i about its segment-frame neutral axis (refinement 5). If it lies
  outside, it is rotated onto the cone's edge along the great circle through the axis. The clamp only ever
  removes frame-transform rounding, because the allocator's polytope lies inside the cone. A test counts the
  clamps and requires every one to move the target by under 1e-12 rad. The nozzle then
  turns along the great circle toward it, by at most `gimbal_rate_rad_s · dt_sim` (exact slerp). That stays
  inside the cone because both ends are inside it and the cone is geodesically convex (θ < π/2).
- **Thrust.** T ← T_cmd + (T − T_cmd)·exp(−dt_sim / τ_T), advanced before the substep. The value at the
  substep's end is held over it, the same convention as `closed_loop_test`'s plant. That keeps parity exact.
  It leads the continuous lag by half a substep, recorded here as a modelling choice.
- **Applying it.** Three general actuators per thruster site (`trntype = SITE`, gear the site's x, y and z).
  Their `ctrl` is the force in the site frame. MuJoCo applies it at the exit, so the limbs and joints feel
  palm thrust exactly where it acts.
- **What is read after each tick:**
  - `site_xpos` and `subtree_com[root]` give the levers;
  - the site's z axis with the gimbal centred gives the neutral axis;
  - the composite inertia about the CoM, built from `cinert`, gives `inertia_kgm2`;
  - the lag state gives `measured_thrust_n`.
- **Ships `ForceBreakdown.torque_n_m`** (`step2_allocator.md:45`): Σ (p_i − c) × f_i from the actuators, plus
  the aerodynamic torque (§7), about the CoM, world.

`ThrusterEcho` stays for the 1D flight model only. `arm()` switches to `THRUSTER_GEOMETRY_LIVE` with the
world's live thrusters, and parity checks the thruster sites against the spec. POINT_MASS stays a selectable
geometry, so the 4a sweep and Step 3's tests keep running unchanged.

**Finding to watch, not a change.** Palm thrust loads the arm joints. At hover, each palm carries about
156 N at a 0.124 m lateral offset from the shoulder, which is 19 N·m against the 800 N·m/rad servo: a
0.024 rad sag. Live levers absorb it. 4b reports the sag at the schedule's extreme pose, where the moment arm
is longer.

### 5.2 The locked-joint parity gate

Before any joint moves, MuJoCo with every hinge locked must fly like Step 3's native rigid-body plant.

- **The reference plant moves out of `closed_loop_test.cpp`** into `native/tests/reference_plant.{hpp,cpp}`.
  It is the same code: `actuate`, `integrate`, the semi-implicit Euler and the exponential-map quaternion
  update. `closed_loop_test` keeps using it.
- **A test-only shared library** `exosuit_reference_plant` (built by the test presets, never linked into
  `libexosuit_native`) wraps it in three `extern "C"` calls: `create(params)`, `step(setpoints)` and
  `state(out)`. Python loads it with ctypes, so the parity test compares MuJoCo against the native plant
  itself, not a Python copy (DRY).
- **The plant's inputs** are measured from the locked MuJoCo model: mass, the body-frame composite inertia
  about `subtree_com`, levers and axes. So the test compares dynamics, not parameters (parity already
  compares the parameters).
- **Locking.** `build_spec(..., locked=True)` builds every hinge as fixed: the same bodies, masses and geoms.
  The locked composite inertia must equal the servoed model's `cinert`-derived inertia at rest within 1e-12.

**The gate (tolerances in `config/flight_tests.yaml`):**

| Check | Over | Tolerance |
|---|---|---|
| One tick: position, velocity, attitude, angular rate | 1000 random states and setpoints | ≤ 1e-9 (relative) |
| 5 s scripted manoeuvres (hover, 0.5 rad bank and recovery, yaw 180°, palm-out step), closed loop through the real limiter, ideal and lagged | full run | position ≤ 1e-6 m, attitude ≤ 1e-6 rad, angular rate ≤ 1e-6 rad/s |
| `subtree_com` against the plant's CoM | every tick | ≤ 1e-12 m |
| World inertia about the CoM | every tick | ≤ 1e-9 relative |
| Realized torque: `ForceBreakdown.torque_n_m` against the plant's Σ r × f | every tick | ≤ 1e-9 N·m |

MuJoCo's implicitfast with no joint damping is semi-implicit Euler on a free body, and its free-joint
quaternion update is the same exponential map. 4b first shows the one-tick equality; the 5 s bounds hold while
the two stay on the same branch. If they do not hold, 4b reports the first divergent term instead of loosening
a tolerance.

**What 4b measured (2026-12-24), and what was decided.** Built as first written, the one-tick check failed by up
to 1e-4. Two divergent terms, each measured on its own:

- **F-4b-1a, the root frame.** MuJoCo integrates a free body at its frame's origin, which is the soles' centre,
  0.976 m under the CoM. Semi-implicit Euler there leaves −h²/2 ω×(ω×r) per step against the plant, which
  integrates at the CoM. That is 9.8 µm per tick at 1 rad/s with no force acting, matching the prediction to
  the digit.
- **F-4b-1b, the integrator.** The premise above is wrong as measured. `implicitfast` (and `implicit`) does not
  step a free body's gyroscopic term as explicit Euler: ω' differs from ω + h·q̈ by about 2e-6 rad/s per step.
  MuJoCo's `euler` matches the plant exactly. The accelerations themselves agree to 1e-16.
- **Decision (operator, 2026-12-24): gate-only.**
  - `build_spec(locked=True)` puts the locked model's root frame at the rest CoM (`model._root_at_centre`).
  - The gate flies MuJoCo's `euler` (`flight_tests.yaml locked_parity.integrator`).
  - The flying model keeps its root at the soles and keeps `implicitfast` for its stiff servos and soft contact.
  - Why the flying model's root stays put: with the limbs moving, the CoM leaves any fixed root point anyway,
    so moving it would make only the locked case exact. The term it would remove is under 1 mm/s at 1 rad/s.
- **Result:** one tick over 1000 random states and in-cone setpoints agrees to 1e-13 (ideal and lagged), with
  no cone clamp. The CoM agrees to 3e-14 m, the world inertia to 1.3e-14 relative and the realized torque to
  5e-11 N·m. The locked rest inertia equals the servoed model's to EXACT, which `parity.py` now checks.
  - The 5 s closed loops agree within 1e-10:
    - hover (ideal);
    - the 0.5 rad bank, yaw 180° and palm-out step, each ideal and lagged.
- **F-4b-2, lagged hover and palm-out from exactly upright, heading 0 and zero thrust.** These part by 2 cm. The
  divergent term is the closed loop's own sensitivity, not MuJoCo against the plant.
  - The plant flown against itself, 1e-14 apart, parts by 2.1 mm: the difference grows about 2.5× a tick for
    0.5 s, then levels off.
  - It needs exactly zero attitude error. 0.005 rad of pitch or yaw off upright, the same loop holds 1e-11.
    Already spooled to hover thrust, it holds 2.9e-8.
  - One source is `desired_attitude`'s `acos(dot(force, up)/|force|)`. Within an ulp of 1, it steps the lean
    by 2e-8 rad. Fixed in 4c (§5.3).
  - The two cases were kept strict-xfail until step 4f-0's slew window closed the gap to 1e-10
    (`step4_lag_aware_landing.md` §7). Every tolerance is unchanged.
- **The sag finding.** The articulated suit hovers nominal on the LIVE path (`test_live_flight.py`).
  - At rest with lagged thrusters, the palms carry 289 N each. The allocator splits the weight differently
    from the §5.1 estimate of 156 N. The upper arms sag 0.055 rad.
  - Ideal actuators put 401 N on each boot and sag the thighs 0.035 rad.
- **The plant's arithmetic.** It is built with the compiler's default floating-point contraction, as step 3 flew
  it. Strict IEEE-754 flips the lagged exact-π flip about x from 0.034 to 0.053 rad of overshoot, against 0.05.
  That case is sensitive to the last bit.
- **`ForceBreakdown.torque_n_m`** is in the proto. `SuitWorld.thrust_torque()` computes it. Nothing builds a
  ForceBreakdown yet.

**Proto (protected):**

```diff
 message ForceBreakdown {
   Vector3 lift_n = 1;
   Vector3 drag_n = 2;
   Vector3 thrust_n = 3;
   Vector3 total_n = 4;
+  Vector3 torque_n_m = 5;    // about the whole-body CoM, world: thrusters plus aerodynamics
 }
+// [abi] The test-only reference plant (native/tests/reference_plant): never part of libexosuit_native.
+message ReferencePlantParams {
+  double mass_kg = 1;
+  Inertia body_inertia_kgm2 = 2;   // about the CoM, body frame
+  Thrusters thrusters = 3;         // body-frame levers and axes, ratings, time constants, gimbal rates
+  double gravity_m_s2 = 4;
+  double control_dt_s = 5;
+  uint64 substeps = 6;
+  bool ideal_actuators = 7;
+}
```

`codegen.py` generates the struct. The reference plant's header includes the generated header, with no
hand-written mirror.

### 5.3 Step 4c, first commit: the zero-error attitude fix and the lift floor (2026-12-24)

Measured before any change, with the probes kept out of the repo. Every tolerance is unchanged.

- **The lean near upright.** `desired_attitude` took the tilt as `acos(up . F / |F|)`. Near upright that ratio is
  within an ulp of 1: sideways forces under about 1e-5 N on 1000 N read as no lean, and above that the lean moves
  in steps of about 2e-8 rad. It is now `atan2(|up x F|, up . F)`, exact there (`attitude_test`: 1e-9, 1e-6 and
  1e-3 N sideways on 1000 N within 1e-12 relative).
  - The plant against itself from exactly upright, 1e-14 apart: 2.1 mm before, 4.6e-8 m now. The pinning test
    now asserts it stays inside the manoeuvre bound.
  - MuJoCo against the plant, lagged hover from zero: 2.3 cm before, 0.16 mm now (palm-out 0.18 mm). Still over
    the 1e-6 bound, so both stay strict-xfail, with the reason below.
- **The π flip's "overshoot" was not the flip.** With the fix, step 3's lagged exact-π flip about body x read
  0.077 rad against 0.05. On the original code it read 0.034 at π and 0.183 at π + 1e-12, so it passed by luck.
  - Traced: the flip settles to about 1e-4 rad by 3-4 s. The rise was yaw drift in the last 0.5 s. The suit fell
    76 m in the flip, the vertical brain climbed at 2000 N to +24 m/s, and to stop at 300 m it asked for less
    than the weight. Total lift fell to 40-110 N, and lagged yaw drifted at 0.48 rad/s.
  - Ideal actuators rise 0.0014 rad. Instant thrust with rate-limited gimbals, 0.0013; lagged thrust with
    instant gimbals, up to 0.153. Equal thrust lags on every thruster do not remove it.
- **Root cause: the shaping let lift fall under the moment reserve's.** `fit_envelope` floored lift at the
  envelope's `min_thrust_n` (0). Under `min_holdable_n` (145.6 N on N-120, upright, healthy) the suit cannot
  hold the 20 N·m reserve on every axis, so the attitude loop has no torque to hold the body with.
  - **Fix (`safety_limiter.cpp`):** in the air, lift is at least `reserve_lift_n()` =
    max(`min_thrust_n`, `authority_.lower_n`), clamped to A_v. The ceiling brake and the ceiling approach already
    used that sum, so one helper now serves all of them. It is this tick's authority under this tick's fault mask,
    so it follows a failed thruster (`pipeline_test`: healthy and boot_l out, each within 1e-6 of its own
    `min_holdable_n`). On the floor, in ground idle, in land-now (descent comes first: the reserve can be over
    the weight) and before any authority is known, it is engine idle.
  - **Result:** π flips about yaw, roll, pitch and the skews (0.48, 0.6, 0.64) and (1, 0, 1)/√2, at π, π ± 1e-12,
    1e-9, 1e-6 and 1e-3, ideal and lagged (90 cases, two flights each): worst overshoot 0.0436 rad, all ideal
    under 0.004, no holds. `closed_loop_test` gates the whole spread.
- **Deferred: gimbal splay on hard throttle cuts.** The remaining 0.03-0.044 rad in lagged pitch and skew comes
  at the climb's throttle cut. The allocator tilts the gimbals into opposing yaw couples that cancel on paper,
  the thrust lag keeps each thruster 15-25 N above its command, and they stop cancelling. Step 2's
  regularization pulls only toward the last solve, so nothing pulls the couples back to neutral. Left as it is;
  every case passes. **Fixed in step 4d+** (`step4_palm_push.md`): the worst lagged flip is now about 0.003 rad.
- **Backlog (after 4c), F-4c-1:** the 7 unwinding cases are pitch x at π + 1e-9, π − 1e-9 and π + 1e-6 (ideal), and
  skew xz at π ± 1e-3 (ideal and lagged). Measured driver: the saturated stage 1's weighted torque norm gives the
  off-axis torques the wrong sign. Heading coupling has not been measured.
- **F-4c-1 (pre-existing, closed in step 4f-0, `step4_lag_aware_landing.md` §7): unwinding in the inverted failsafe.** Holding position, 7 of the 90 flips
  unwind before nominal: pitch x at 1e-9 to 1e-6 off π and skew xz at ±1e-3, ideal and lagged, with or without
  the floor. Inverted, the failsafe asks for about 1075 N·m about the flip axis and gets about 0. Stage 1
  minimises the weighted torque error, and with the main demand out of reach that minimum does not keep the
  demand's direction: the other axes come out with the wrong sign (+113 N·m against -86 wanted), so the body
  turns about the wrong axis and spins up in yaw. All 7 still reach nominal and fly on. "No unwinding" stays
  judged at exactly π, as before; the spread judges the overshoot, nominal, no hold and still flying.
- **Removed: the spool-up blend.** A C2 quintic geodesic blend from the held to the measured direction over
  [`direction_epsilon_n`, `direction_blend_high_n`] was built and measured. A 5 N or 2.5 N top latched the hold
  and crashed a lagged flip; 3-4 N lost 120-180 m; up to 2 N changed nothing. It left the parity gap unchanged.
  Below the band's top it tells the allocator that a lagged gimbal is partly where it was commanded rather than
  where it measurably is. Removed: the hard 0.5 N switch stays, the ABI stays at 4 and field 29 is free.
- **The crash it exposed: a warm-start stall in the QP.** Stage 2 ran out of its 128 iterations. The exact check
  passed; the solver capped. From that warm start it needs 130 iterations, from cold 46: the solution is on a
  degenerate corner, and the warm order adds and drops its rows in steps of about 1e-9. The problem and warm
  start are frozen as exact hex floats in `native/tests/qp_warm_stall_fixture.inc`; fixed in §5.4.
- **Lock 3, the symmetric saturated solve: nothing to fix.** On every tick of a lagged hover from zero, the solve
  in flight and a fresh one agree to 7.7e-10 N (ideal: exactly). That is the solver's 1e-10 slack tolerance. It
  already breaks ties on the lowest row index. There is one optimum and the solver finds it; the 0.16 mm is the
  QP's own sensitivity, MuJoCo's and the plant's 1e-13 differences moved where the active set changes.

### 5.4 Step 4c, second commit: the QP warm-start stall (2026-12-25)

- **The reproducer.** The stage-2 QP that capped in §5.3, with the warm start it was solved from, frozen as exact hex
  floats (`native/tests/qp_warm_stall_fixture.inc`). From that warm start the dual active set took 130 iterations
  against the configured 128; from cold, 46. Both reach the same point to 1e-16, with different final active
  sets: the optimum is a degenerate corner. Both palms are at their cone's apex, where all 12 facet rows meet
  in three variables.
- **Root cause: a hint ping-pong.** `pick_violated` read the warm-start hints again on every pick. A hint the method
  dropped (it conflicted) was still violated, so it came straight back in. Through the degenerate corner the two
  went round in near-zero steps: torque pin row 128 was added and dropped 8 times and palm_l's row 61 seven
  times; 36 of the 59 drops moved under 1e-6. Cold, no row went in more than twice.
  - Across the flight corpus (the 90 π flips with both brains, a hover each way, 564,928 solves), 3,329 solves
    took over 60 iterations. The same problems cold averaged 41 iterations against 71 warm.
- **Fix (`qp.cpp`): each hint is offered at most once per solve.** One bit per warm-start row, cleared at each
  solve: no allocation, the same bits every run.
  - The fixture solves in 68 iterations, at the cold optimum within 1e-12 (`allocator_test`).
  - The corpus: the worst single solve drops from 118 iterations to 106, solves over 60 from 3,329 to 1,023,
    and the mean from 5.41 to 5.27; no caps, no holds.
  - The timing test, both solvers built with the release flags (libc++ hardening, `-O3 -DNDEBUG`, strict
    contraction) and run interleaved four times (load average 4-5): the allocator tick's mean is 83-106 µs
    against 103-121 µs before, and its p99.9 192-253 µs against 251-364 µs, against the 300 µs budget. The most
    iterations in one call fall from 298 to 294.
- **Measured and not adopted:**
  - **No warm start at all.** The corpus worst drops to 72, but the timing test's allocator tick goes from
    p99.9 184-220 µs to 428-502 µs, over its 300 µs budget. The hints are what keep the typical solve cheap.
  - **The most-violated hint first:** the fixture still takes 116 iterations.
  - **Hints that expire after H iterations (16, 32, 64):** the fixture at 64-130, the corpus worst at 104-118.
  - **A cold restart in place after H iterations.** At H = 16 or 32 it is no better (the fixture at 63-79, the
    corpus worst at 100-115). At H = 64 it made 27 capped solves and 27 holds in the corpus, where the current
    solver has none: a restart throws away a nearly finished solve and the total runs past the cap.
  - **Dropping the T_min row when T_min is 0** (the facets imply it; it is one more row through the apex): the
    corpus worst is 124, no better.
  - **Remembering only rows with a positive multiplier:** the corpus is unchanged.
- **Decision (operator, 2026-12-25): no cold-restart safeguard.** The hint-once mask is the whole fix.
- **A possible later speedup, not measured:** drop a slot's cone-facet hints when its actual thrust is at the apex
  (at or under `direction_epsilon_n`). That might close the remaining 68-against-46 gap on the fixture without any
  restart. It is a hypothesis to test only if the microseconds are ever needed.
- **`allocator_fuzz`, two degenerate-corner generators:** actual or previous setpoints at exactly zero thrust (a
  cone's apex), and an inverted `up` that drives the slots there. The authority request stays upright, as the
  limiter solves it.
  - A new guarantee: an allocator warm from earlier steps and a fresh one reach the same setpoints, within 1e-6
    of each slot's T_max, whenever both complete every stage uncapped (one optimum per stage).
  - Five minutes locally (71,716 inputs) find nothing.

### 5.5 Step 4c: the false infeasible (2026-12-25)

- **Found by `allocator_fuzz`** in 26 s of a longer run (the preset's 60 s had passed): with boot_l out and no moment
  reserve, all seven authority targets are one LP, and the solver answered the first and read the second infeasible.
- **Root cause: the start's rounding.** The dual method starts at the unconstrained minimum, about 1 / regularization
  (7e4 in the LPs' units), and walks down to an answer near 1. Each step's rounding is relative to where it started,
  so x arrived up to about 7e-6 off its own active constraints. A redundant row (a slot at its cone's apex, every
  facet through one point) then read as violated past the 1e-10 slack tolerance. Nothing can mend a redundant row,
  so the solve ended infeasible. The bug predates 4c: `5f8dbc6` and `dfb8dd5` have it too.
- **What it reached: no flight number found.** At the suit's 20 N·m reserve the fly-or-land verdict never changed. The
  zero-torque target did read infeasible (24 of 20,000 palm-out poses tilted up to 6° with the levers moved up to
  5 cm; none in 600,000 with the levers in place). In all 4,350 such cases measured, the true level thrust was zero
  within rounding, which is what the limiter used anyway.
- **Fix (`qp.cpp`): verdicts stand on a fresh x.** `refresh_x` solves x again from its active set, by one residual
  correction through the factors already held.
  - A violation smaller than √ε · max(1, ‖x₀‖∞) may be rounding, so it is picked again on a fresh x. The band scales
    with the start and holds no tuned constant. It only decides when to look again: the slack tolerance is unchanged.
  - `x_fresh_` allows one refresh per active set, cleared by any move of x or change of the set, so nothing loops.
  - Before `kInfeasible`, the row is checked on a fresh x. In 560,000 measured poses that check never overturned one.
    The other infeasible exit, a new row found dependent after its full step, has no such check: `full_step` already
    refuses dependent rows, and it never fired in 71 million additions.
- **Measured and not adopted: a last refresh before returning the optimum.** It moved `limiter_test`'s 9,000 N demand
  7.5e-8 N off the thrust limit (the test allows 1e-9; without it, 2e-13), changed no verdict, and took T3's p99.9
  to 161 µs.
- **Tests:**
  - `allocator_test` holds the fuzzer's input in exact hex, and opposed rows 2e-10 and 5e-11 apart at three
    regularizations (infeasible and met, each within two iterations).
  - The oracle flies 20,000 palm-out poses to 6° and 20,000 extreme ones, 150 of each against HiGHS. The old solver
    fails both.
  - The oracle's exemption for targets only zero thrust can meet is gone: native must now agree there too.

## 6. Lock 3: moving limbs, and the open-loop feedforward

**Operator, 2026-12-26:** the coupled feedforward approved on 2026-12-24 is dropped; a strictly open-loop one, from the
planned movement alone, replaces it. The ABI is unchanged (`limb_torque_feedforward_nm`, SuitState field 12).

### 6.1 The feedforward (`backend/sim3d/feedforward.py`)

**What it sends:** the rate of change of the limbs' angular momentum about the whole-body CoM, torso still, from the
planned (q_ref, q̇_ref, q̈_ref): d/dt(A_j(q_ref) q̇_ref). MuJoCo's inverse dynamics give it exactly, on a private model
at the torso's rest pose: the root's torque T and force F, then T − r × F. The torso's attitude turns it to the world.

- **Open loop.** It reads the time and the attitude, never the flying suit's `qpos`, `qvel`, `qfrc_actuator` or thrust, so
  limb flex cannot reach it. A test bends the limbs and changes the thrust, and the bits sent do not change.
- **The servos' lag.** A limb follows its target damping / stiffness = 0.1 s late (`suit_spec.yaml`), so the plan is
  read that much earlier. The opposed swing's peak at 20 s: 0.0149 rad with it, 0.0265 without.
- **Continuous.** A movement grows along a quintic with no speed or acceleration at either end, so the torque does not
  jump where it starts or stops growing.
- **Tests** (`test_feedforward.py`): zero at rest and once tucked; equal to the rate of change of MuJoCo's own angular
  momentum, upright and leaning; continuous; blind to the flying limbs and thrust.

**Why the coupled design failed.** It solved MuJoCo's own coupled dynamics, with last tick's thrust as an input, for the
torque that holds the torso still. The solve was right: applied as a couple, its torque leaves 3e-14 of the torso's
acceleration. In flight it raised the peak tilt from 0.0135 to 0.20 rad (arms together) and from 0.0025 to 0.073 (legs).

- **Root cause: positive feedback through the limbs' own flex.** The hinge servos give under thrust. A change in thrust
  accelerates the limb it is mounted on at once, and the solve read that (`f_prev`, `qfrc_actuator`) as limb momentum
  to feed forward. In hover, 1 N·m more thrust moment from sideways and forward forces returned 0.97 to 1.12 N·m: a
  loop gain of about one, with a tick's delay and the thrust lag inside it.
- **Two errors in its written design.** The solve returns the couple still missing on top of last tick's thrust moment,
  which has to be added back. And the free-fall sign test used −J_c α, but the limbs are free, so J_c is the wrong
  inertia (the error reached 4 times the torque itself).

### 6.2 The movements (`config/telemetry.yaml`, `pilot.poses`; not protected)

`backend/sim3d/poses.py` gives each hinge's planned angle, rate and acceleration in closed form. A pose grows from rest
over `ramp_in_s`; with a `frequency_hz` it then swings both ways, without one it holds. The servos' targets move evenly
over each control tick.

| Pose | Joints and targets | Timing |
|---|---|---|
| `arm_swing` | both shoulders ±0.2 rad, together | 0.5 Hz |
| `arm_swing_opposed` | both shoulders ±0.2 rad, opposite ways | 0.5 Hz |
| `legs_tucked` | hips −0.216, knees +0.36 rad | 2 s ramp, held |

Sizes: operator, 2026-12-26 (§4.7). A pose is refused if it names an unknown joint, repeats one, passes a limit, or has
a non-finite target or a bad duration.

### 6.3 What flew (group 2; `config/flight_tests.yaml`, `articulation`)

The suit's own pilot holds 10 m for 20 s, then the limbs move for 20 s (the tuck: 10 s).

| Movement | Thrusters | Tilt, rad (≤ 0.05) | CoM drift, m (≤ 0.15) | Shoulder/hip sag, rad | Room to a stop, rad (≥ 0.3) | Exact solves (≤ 30 %, lagged) |
|---|---|---|---|---|---|---|
| `arm_swing` | lagged | 0.0120 | 0.094 | 0.104 | 0.336 | 23.4 % |
| `arm_swing` | ideal | 0.0039 | 0.029 | 0.062 | 0.393 | 11.9 % |
| `arm_swing_opposed` | lagged | 0.0149 | 0.080 | 0.091 | 0.369 | 0 |
| `arm_swing_opposed` | ideal | 0.0043 | 0.026 | 0.064 | 0.399 | 0 |
| `legs_tucked` | lagged | 0.0007 | 0.074 | 0.048 | 0.411 | 0 |
| `legs_tucked` | ideal | 0.0012 | 0.038 | 0.036 | 0.409 | 0 |

- **No limit of any kind acted:** no refused state, reserve landing, held allocation or masked thruster.
- **Sag** is the angle against the servo's target: its lag behind the movement as well as its give under thrust. Knees
  and elbows rest at a stop (0 rad); at worst thrust pressed an elbow 0.011 rad past it (gate 0.02).
- **An exact solve** is a tick whose certificate did not serve: it ran out, or it put the least holdable lift above the
  suit's weight and the reserve rule asked for the exact answer (§4.1).
- **The tuck was first larger (hips −0.24, knees +0.4 rad), and needed exact solves on 82 % of ticks with ideal
  thrusters.** The cause is a steady shift, not jostling. They settle with about twice the thrust
  on the boots (403 N against 196 N), which bends the knees 0.03 rad further and moves the boots about 10 mm back from
  the CoM. The certified least lift is then 1,081 N, over the 981 N weight, though the exact one is 397 N.
  - With lagged thrusters the same tuck cleared that line by 9 N, then crossed it (81 %) once the feedforward and the
    quintic ramp shifted its certificates. Such a tick took about 400 µs from Python, against 135 µs for a certified one
    and the 300 µs budget, so the gate was right to fail.
  - Operator, 2026-12-26: the tuck is 10 % smaller. The certified least lift is then 681 N lagged and 795 N ideal.
  - The cost itself remains: a pose held on that line pays for the exact answer on every tick. §6.4 looks at it.

**Before and after, opposed arms for 60 s** (the baseline for the step below):

| Thrusters | Feedforward | Tilt at 20 s | Tilt at 60 s | Palm push at 0 / 20 / 60 s |
|---|---|---|---|---|
| lagged | none | 0.0499 | 0.0554 | 11 / 25 / 54 N |
| lagged | open loop | 0.0149 | 0.0197 | 11 / 18 / 34 N |
| ideal | none | 0.0371 | 0.0404 | 1 / 5 / 16 N |
| ideal | open loop | 0.0043 | 0.0043 | 1 / 1 / 0 N |

### 6.4 The palms' opposing push (step 4d+)

**Fixed: `step4_palm_push.md`.** The §6.3 numbers are the ones before it. The problem as found:

While the limbs move, the two palms slowly come to push against each other, which turns the arms outward and raises the
yaw. The allocator's regularization only holds each answer to the last (`step2_allocator.md`), so nothing draws an
opposing pair back. The feedforward slows the growth but does not end it. A plain hover stays put for 300 s. The step
changes protected `native/`, so its short spec and YAML/proto diff come first. It also looks at the exact solve that repeats
on every tick of a held pose (§6.3).

## 7. Lock 4: centre of pressure from the silhouette, and the gust suite

### 7.1 Measuring it

A new script, `scripts/measure_centre_of_pressure.py`, rasterises the built look with `assets/exosuit/ortho.py`
at the sheets' calibrated scale (body height 1.80 m) from the front, from the side and from above. `ortho.py`
gains a `top` camera. For each view the script reports:
- the projected area A_v (m²);
- its area centroid in the suit frame. The front view gives x and y, the side view gives z and y, and the top
  view gives x and z.

A force from flow along the view's axis acts through that view's centroid, wherever it lies along the line of
action. For flow in direction d, the CoP is the |d|-weighted blend of the three centroids, and the drag area
is A(d) = Σ A_view |d · n_view|.

**cop_uncertainty_m** is the sum of two terms:
- the raster's resolution (half a pixel at the chosen px/m);
- the shift of each centroid between the rest pose and the schedule's extreme poses. This is measured on
  the collision geoms' silhouette, because the drawn suit is not posed by this script.

The script prints the YAML block. A test reruns the measurement and requires the stored values to be within
½ · cop_uncertainty_m of it. This ties the spec to the look only through a stored number: the physics still
reads `suit_spec.yaml` alone.

### 7.2 What the gust needs that the model does not have (D-2)

`world._aerodynamics` applies the wing model (wing area 2.0 m², Cd0 0.02) at the CoM from the ground
velocity. A 10 m/s side gust then gives about 3 N of drag, so no gust test could fail. Step 4 adds
bluff-body drag on the silhouette's own areas: D = ½ ρ C_D A(d) |v_rel| v_rel. Here v_rel is the full point
airspeed of the CoP (refinement 5), so the gust and 180° recovery tests carry exact aerodynamic pitch and roll
damping:
- The CoP is a point fixed on the torso.
- Its velocity is that point's velocity, read from MuJoCo (`mj_objectVelocity` at the point, world frame),
  minus the wind.
- With the joints locked that equals v_CoM + ω × (p_CoP − p_CoM) − v_wind. With limbs moving it stays exact,
  whereas the CoM form would add the limbs' share of the CoM velocity.
- A test checks the two against each other on the locked model within 1e-12 m/s.
- It acts at the CoP, with the matching torque about the CoM.
- The wing model's lift and drag also move to the CoP and to v_rel. Its coefficients are unchanged. Its
  Cd0 · area (0.04 m²) double-counts against the bluff term's roughly 0.7 m², and the double count is
  recorded.
- **C_D needs a value.** A standing human is about 1.0 to 1.3 in the literature. Proposal: nominal 1.0, with
  the gust suite also flown at 1.3.

**Expected size.** A 10 m/s broadside gust gives ½ · 1.225 · 100 · 1.0 · about 0.7 ≈ 43 N, and about 13 N·m
at a 0.3 m CoP offset. That is well inside the 20 N·m reserve, so the attitude loop should hold it with
margin. The gust suite proves it.

### 7.3 Protected `suit_spec.yaml` diff

```diff
 aerodynamics:
   wing_area_m2: 2.0
   Cl0: 0.1
   Cld_alpha: 5.0
   Cd0: 0.02
   k: 0.1
+  bluff_body:                       # scripts/measure_centre_of_pressure.py (look build <sha>), suit frame, rest pose
+    drag_coefficient: 1.0           # standing human: 1.0-1.3 (D-2); the gust suite also flies 1.3
+    projected_area_m2: {front: <A_f>, side: <A_s>, top: <A_t>}
+    centre_of_pressure_m: {front: [<x>, <y>], side: [<z>, <y>], top: [<x>, <z>]}
+    cop_uncertainty_m: <u>          # raster half-pixel plus the schedule's extreme-pose shift
```

**Measured (4e, look of `b42b34a`, 667 px/m front and top, 705 px/m side):**

| View | Area (m²) | Centroid (m, suit frame) |
|---|---|---|
| front | 0.7309 | x 0.0000, y 0.9306 |
| side | 0.4345 | z 0.0051, y 0.9380 |
| top | 0.2304 | x 0.0000, z 0.0354 |

`cop_uncertainty_m` is 0.0216: 0.7 mm of raster plus 20.8 mm, the furthest any limb pose moves a centroid (the
arm swing, seen from above).

`parity.py` gains checks that
the block is present, finite and positive, and that each centroid lies inside the skeleton's bounding box.

### 7.4 The gust suite (group 4)

| Axis | Cases |
|---|---|
| Profile | step (rise in one tick); 1-cosine over `gust_rise_s` (proposed 1.0 s) |
| Direction | front, side and quartering (45°), each signed both ways: 6 directions |
| Speed | 10 m/s peak |
| CoP | nominal, and nominal ± `cop_uncertainty_m` straight up and down |
| C_D | 1.0 and 1.3 |
| Thrusters | all healthy (the fault rows belong to Step 5) |

That is 2 × 6 × 3 × 2 = 72 runs, each a hover at 10 m with the gust held for 5 s, then released. (The approved
design had 48, with the CoP moved up only. Measured, the CoP lies below the CoM, so down is the harder case.)

**Pass** (all in `config/flight_tests.yaml`):
- attitude error ≤ `gust_max_attitude_error_rad` (proposed 0.10);
- position excursion ≤ `gust_max_drift_m` (proposed 1.0);
- no floor contact;
- no `LIMIT_STATE_INVALID` and no allocation fault;
- back within 0.05 m of the hover point within `gust_recover_s` (proposed 5 s) of release.

**Measured (4e, lagged thrusters, worst of the 12 gusts per row; every run passes with no limit raised):**

| CoP | C_D | Tilt (rad) | Drift (m) | Left 5 s after release (m) |
|---|---|---|---|---|
| nominal | 1.0 | 0.038 | 0.522 | 0.038 |
| nominal | 1.3 | 0.049 | 0.667 | 0.042 |
| raised | 1.0 | 0.035 | 0.522 | 0.038 |
| raised | 1.3 | 0.045 | 0.667 | 0.042 |
| lowered | 1.0 | 0.041 | 0.522 | 0.038 |
| lowered | 1.3 | 0.053 | 0.668 | 0.042 |

**Finding F-4e-1: each gust starts from a freshly settled hover.** A new pilot settles for 10 s and must be
within 5 mm (`start_within_m`). The altitude hold's integral has a slow pole (0.1 rad/s, a 10 s time constant), so the height
error a gust leaves dies out slowly: flown back to back under one pilot, gusts leave 48 to 55 mm after
5 s, and some miss the 50 mm gate. The pilot has no lateral integral, so a steady wind also leaves a steady
offset (the drift above). Both are the pilot's tuning, not the limiter's, and are left as they are.

## 8. Groups 1-3 of the §7 matrix

Group 3's "recovered" is measured from the lean the air holds the suit at, worst over a spread of starts
(`step4_lag_aware_landing.md` D-4); groups 1 and 3 are `test_nominal_flight.py` and `test_recovery.py`,
with the inertia refusal in `test_live_flight.py`.

| Group | Runs | Pass (YAML) |
|---|---|---|
| 1 nominal | takeoff, 10 m hover, land; three waypoints with a 180° heading change; LIVE actuators, ideal and lagged | no failsafe tick; hover holds the CoM within 0.02 m; heading within 0.05 rad after 3 s; touchdown under the envelope's speed with 0.01 margin; upright within 2° |
| 2 articulation | hover through `arm_swing` and `arm_swing_opposed` for 20 s each, and the `legs_tucked` ramp and hold; lagged and ideal | §6.3: tilt ≤ 0.05 rad, CoM drift ≤ 0.15 m, no limit acting, room to every shoulder and hip stop ≥ 0.3 rad, knees and elbows ≤ 0.02 rad past theirs, exact solves ≤ 30 % (lagged) |
| 3 attitude | recovery from 0.9 rad bank, 3.09 rad, and 180° about four axes, now on the articulated, lagged plant; non-SPD inertia refuses thrust | recovered (within 0.02 rad, and staying there) by the reference plant's time plus 20 %; altitude loss ≤ the plant's plus 20 %; overshoot ≤ 0.05 rad; the refusal sets `LIMIT_STATE_INVALID` and zero thrust |

## 9. Lock 5: the gate, the protected diff and the re-validation

### 9.1 Order, each its own commit, each gated

| Part | What | Gate |
|---|---|---|
| 4a | boot box (§3) | parity; 432/432 POINT_MASS sweep with deltas reported |
| 4b | actuators, world adapter, reference plant, locked parity (§5) | §5.2 table; Step 3 suites green |
| 4c | certified deadband (§4), native | oracle: certified intervals ⊆ exact ones on 2000 seeded poses within the deadband, plus verdicts unchanged at R + ρ; T1-T3; `native_check` all presets |
| 4d | articulation schedule and open-loop feedforward (§6) | group 2 (§6.3), `test_feedforward.py` |
| 4d+ | the palms' opposing push (§6.4), native: `step4_palm_push.md` | set there |
| 4e | CoP measurement and bluff drag (§7) | §7.1 test; group 4 |
| 4f | groups 1 and 3 on the full plant; the live-actuator sweep (§9.3) | §8, §9.3 |

**Timing gates** (release build, the `timing_test` harness):
- **T1:** LIVE with the limbs still, p99.9 ≤ 300 µs (today 114-127).
- **T2:** the `arm_swing` schedule's lever paths, p99.9 ≤ 300 µs over all ticks.
- **T3:** the same with a fault injected every `kFaultPeriod` ticks, p99.9 ≤ 300 µs over the fault ticks and
  over all ticks.

Each gate also reports the max and the count of forced solves. A replay of T2 must be bit-identical.

### 9.2 Every protected change

| File | Change |
|---|---|
| `config/suit_spec.yaml` | boot box ×2 (§3); `stance.min_tipping_margin_m` (§3.2); `aerodynamics.bluff_body` (§7.3) |
| `config/safety_envelope.yaml` | six `wow_*` values (§3.2) |
| `config/landing_sweep.yaml` | `verdict.near_weightless_settling` removed (§3.2) |
| `config/flight_control.yaml` | `allocation.authority_cache_geom_tol` removed; nine deadband and refresh settings (§4.4) |
| `protocol/exosuit/v1/suit.proto` | SafetyEnvelope 20-25 and `LIMIT_GROUND_IDLE = 21` (§3.2); FlightControlConfig 26 reserved, 29-37; AllocationFlag 8-9; AuthorityResult 12; SafetyStatus 14; ForceBreakdown 5; ReferencePlantParams (§4.6, §5.2) |
| `native/**` | `allocator.cpp` (certificates, refresh buffer, ε check, forced path); `allocation_geometry.cpp` (the inscribed cone θ_in and the cap T_q); `envelope.cpp` (the new ranges); `safety_limiter.cpp` (status field 14; the WoW latch, §3.2); `include/exosuit/ffi.h` (ABI 4.0); `envelope.cpp` (the six `wow_*` rules); `tests/limiter_test.cpp` and `tests/closed_loop_test.cpp` (the §3.2 WoW cases); `fuzz/limiter_fuzz.cpp` (the WoW invariants); `tests/reference_plant.*` (moved out of `closed_loop_test.cpp`) and its test-only library; `tests/timing_test.cpp` and `workload.hpp` (T2-T3 swing workloads); `tests/allocator_test.cpp` (certificate inclusion, determinism, forced path) |
| `backend/sim3d/parity.py` | thruster sites against the spec; locked-model inertia; `bluff_body` presence and bounds |
| `config/protected_zones.yaml` | proposed: add `config/flight_tests.yaml` and `config/landing_sweep.yaml` (gates, as weakening them hides failures) |

New unprotected files:
- `config/flight_tests.yaml` (every tolerance and pass bound of §3-§9);
- `scripts/measure_centre_of_pressure.py`;
- `backend/sim3d/actuators.py` (the lag, gimbal and per-substep loop);
- `backend/sim3d/feedforward.py` and `poses.py`;
- `backend/sim3d/wind.py` (gust profiles);
- tests beside each.

`telemetry.yaml` gains `pilot.poses`.

### 9.3 The 432-landing re-validation with live actuators

The same grid as `config/landing_sweep.yaml`:
- heights, ticks of 0.010 and 0.020 s, hover fractions, brains and slews;
- 150 s settle, judged by `floor_gap_m` (unchanged).

It is now flown on the LIVE path: articulated, servoed at rest, four lagged and gimballed thrusters.

**Pass** (24 cases no thrust can land from 2 m at 2,000 N/s are judged against the best possible touchdown instead:
`step4_lag_aware_landing.md` D-2):
- **all 432** land, with touchdown under the envelope speed with the 0.01 m/s margin, upright within 2.0°,
  rest speed 1e-3 m/s, and floor contact on every tick after touchdown (the strict rule: `near_weightless_settling` is retired in 4a);
- **no case regresses** beyond `revalidation_max_touchdown_increase_m_s` (proposed 0.05) against its own
  POINT_MASS 4a run, and every case past it is listed with its cause;
- the fastest touchdown and the worst tilt are reported beside Step 3's 0.500 m/s and 0.220°
  (flown 2026-12-26: 0.486 m/s over the 408 landable cases, and 0.295°);
- the lag is real, so touchdown speeds may change: the gate is the envelope plus the bounded delta, not
  equality.

## 10. Decisions

**Operator, 2026-12-24: D-1 to D-7 approved.**
- **D-1:** D-1(i), the palm-speed cap, applied only if the cone-aware bound (§4.1) still leaves fast swings
  over 300 µs.
- **D-2 to D-7:** approved as written.

Five refinements are folded in: the cone-aware bound (§4.1), the bounded geodesic extrapolation and the
refresh abort (§4.2), the T_min guard (§4.1), the explicit feedforward frames (§6.1-6.2), and the point
airspeed and the cone clamp (§7.2, §5.1).

**Operator, 2026-12-24 (after the 4a gate):**
- weight-on-wheels ground idle (§3.2) is approved, using `on_ground` and altitude, `LIMIT_GROUND_IDLE = 21`,
  the `wow_*` envelope values, the stance check and the retirement of `near_weightless_settling`;
- four locks are folded in: integer-tick debounce with a stalled-clock freeze, the contact-gated release with
  a drop-speed test, ABI 4.0 with the fuzzer invariants, and the stale lines;
- one adjustment to lock 2: the drop test has its own `wow_drop_speed_m_s`, because `wow_max_speed_m_s` would
  release on every hop's way back down (§3.2).

The original questions, as asked:

- **D-1 (§4.5):** the fast-swing fallback, decided after the 4c timing numbers. Recommended: a pilot
  palm-speed limit in `telemetry.yaml`.
- **D-2 (§7.2):** add bluff-body drag on the silhouette's areas, C_D 1.0 nominal and 1.3 tested. Without it
  the gust suite cannot fail.
- **D-3 (§4.1):** the reserve inflation uses √3 · Σ T_max,i ‖Δr_i‖₂ in place of Σ T_max,i · δ_r, as the proof
  requires.
- **D-4 (§4.4):** approve the starting values ρ 40/15 N·m and δ_a 0.02 rad, and the retirement of
  `cache_geom_tol`.
- **D-5 (§9.2):** add `flight_tests.yaml` and `landing_sweep.yaml` to `protected_zones.yaml`.
- **D-6 (§6.3):** approve the proposed swing (0.5 rad at 0.5 Hz) as the schedule's largest amplitude. *Superseded 2026-12-26: 0.2 rad (§6.2).*
- **D-7 (§5.2):** approve the test-only reference-plant library: native test code, outside
  `libexosuit_native`.
