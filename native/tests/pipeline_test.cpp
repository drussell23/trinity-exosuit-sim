// pipeline_test.cpp -- the allocation pipeline inside evaluate() (docs/specs/step3_limiter_pipeline.md §3), one
// behaviour per function: lock 1's low-thrust reversal, lock 2's hold cases, lock 3's conditioning (readings through step 5's band), the mask and
// the land-now rule (S4), the barrier on the real authority (§4), the clock stall (S5) and the arming refusals.
#include "allocator_fixture.hpp"
#include "check.hpp"
#include "fixture.hpp"

#include "exosuit/allocation_geometry.hpp"
#include "exosuit/allocator.hpp"
#include "exosuit/safety_limiter.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>

using exosuit::Vec3;
using exosuit::kUp;
using exosuit::slot_setpoint;
using exosuit::slot_state;
using exosuit::test::Suit;
using exosuit::test::check;
using exosuit::test::command;
using exosuit::test::hover_n;
using exosuit::test::kTickNs;
using exosuit::test::state_at;

namespace {

bool has(const exosuit_safety_status &s, exosuit_limit limit) {
    return (s.limits_hit_mask & (std::uint64_t{1} << static_cast<unsigned>(limit))) != 0;
}

struct Clock {
    std::uint64_t seq = 0;
    std::uint64_t now = 0;
};

exosuit_safety_status fly(Suit &l, const exosuit_suit_state &s, Vec3 thrust, int ticks, Clock &k) {
    exosuit_safety_status out{};
    for (int i = 0; i < ticks; ++i) {
        const exosuit_thrust_command c = command(++k.seq, thrust);
        k.now += kTickNs;
        out = l.evaluate(s, &c, k.now);
    }
    return out;
}

exosuit_safety_status raw(Suit &l, const exosuit_suit_state &s, Vec3 thrust, Clock &k) {
    const exosuit_thrust_command c = command(++k.seq, thrust);
    k.now += kTickNs;
    return l.evaluate_raw(s, &c, k.now);
}

exosuit_suit_state unhealthy(exosuit_suit_state s, std::uint64_t slots) {
    for (std::size_t i = 0; i < exosuit::kThrusterSlots; ++i) {
        slot_state(s.thrusters, i).healthy = (slots & (std::uint64_t{1} << i)) == 0U;
    }
    return s;
}

// Lock 1: at 50-200 N the lateral force reverses every 10 ticks; R_d swings with it, and the gimbals ride the ideal
// body, so no tick may come back infeasible (that would latch the hold).
void low_thrust_lateral_reversal_stays_feasible() {
    for (const double vertical : {50.0, 100.0, 200.0}) {
        Suit l;
        Clock k;
        bool held = false;
        for (int i = 0; i < 400; ++i) {
            const double side = (i / 10) % 2 == 0 ? 1.0 : -1.0;
            const auto out = fly(l, state_at(50.0), {.x = side * vertical * std::tan(0.55), .y = vertical, .z = 0.0}, 1, k);
            held = held || out.mode == EXOSUIT_MODE_FAILSAFE_LATCHED;
        }
        check(!held, "low-thrust lateral reversals: never infeasible");
    }
}

// Boots with a T_min above one tick's slew (40 N against 30 N): from zero thrust they cannot reach their floor in one
// tick, so the allocation is infeasible -- the way to drive the hold (S7) on purpose.
exosuit::SafetyLimiter::Arming tmin_arming() {
    exosuit::SafetyLimiter::Arming a = exosuit::test::arming();
    slot_state(a.thrusters, 0).min_thrust_n = 40.0;
    slot_state(a.thrusters, 1).min_thrust_n = 40.0;
    return a;
}

exosuit_suit_state with_tmin(exosuit_suit_state s) {
    slot_state(s.thrusters, 0).min_thrust_n = 40.0;
    slot_state(s.thrusters, 1).min_thrust_n = 40.0;
    return s;
}

// Lock 2: infeasible on the first allocating tick, nothing verified yet: k ramps to 0, no division, no NaN.
void hold_from_nothing_ramps_to_zero() {
    Suit l(tmin_arming());
    Clock k;
    exosuit_safety_status out{};
    for (int i = 0; i < 10; ++i) {
        out = fly(l, with_tmin(state_at(50.0)), kUp * hover_n(), 1, k);
    }
    check(out.mode == EXOSUIT_MODE_FAILSAFE_LATCHED && has(out, EXOSUIT_LIMIT_ALLOCATION), "infeasible: latched hold");
    for (std::size_t i = 0; i < exosuit::kThrusterSlots; ++i) {
        check(slot_setpoint(out.applied, i).thrust_n == 0.0, "nothing verified: every slot at zero");
    }
    check(exosuit::finite(out.thrust_n) && exosuit::norm(out.thrust_n) == 0.0, "zero net force, finite");
}

// Hovering with T_min boots. They cannot spool up from zero, so the suit is reset while they make the hover's thrust: the
// first tick after a reset believes its reading.
Suit hovering_with_tmin(Clock &k) {
    Suit l(tmin_arming());
    l.request_estop();
    (void)fly(l, with_tmin(state_at(50.0)), kUp * hover_n(), 1, k);
    check(l.reset_estop(with_tmin(state_at(50.0))), "reset");
    exosuit_suit_state s = with_tmin(state_at(50.0));
    const exosuit_thruster_setpoints spooled = exosuit::test::hover_setpoints();
    for (std::size_t i = 0; i < exosuit::kThrusterSlots; ++i) {
        const exosuit_thruster_setpoint &h = slot_setpoint(spooled, i);
        slot_state(s.thrusters, i).measured_thrust_n = h.direction * h.thrust_n;
    }
    (void)raw(l, s, kUp * hover_n(), k);
    const auto out = fly(l, with_tmin(state_at(50.0)), kUp * hover_n(), 50, k);
    check(out.mode == EXOSUIT_MODE_NOMINAL && std::abs(out.thrust_n.y - hover_n()) < 1e-3, "hovering on boots with a floor");
    return l;
}

// One tick of an axis no nozzle can follow: boot_l's turned right round, its thrust a cone away from every allowed one. Its
// T_min rules out answering with zero, so the allocation is infeasible: this drives the hold in flight. (A thrust reading cannot:
// the band takes it only as far as the thruster could be, step 5.)
exosuit_suit_state upside_down_boot(exosuit_suit_state s) {
    slot_state(s.thrusters, 0).neutral_axis = slot_state(s.thrusters, 0).neutral_axis * -1.0;
    return s;
}

// Lock 2: the hold starts the tick boot_l's axis is upside down (infeasible against its T_min) while palm_l fails: palm_l is
// zeroed at once; on the ground the goal is 0, k ramps within every slot's slew and stops at the boots' T_min.
void hold_zeroes_a_new_mask_and_respects_tmin() {
    Clock k;
    Suit l = hovering_with_tmin(k);
    const exosuit_suit_state glitch = upside_down_boot(unhealthy(l.echoed(with_tmin(state_at(50.0))), 4U));
    exosuit_safety_status out = raw(l, glitch, kUp * hover_n(), k);
    check(out.mode == EXOSUIT_MODE_FAILSAFE_LATCHED && has(out, EXOSUIT_LIMIT_ALLOCATION), "glitch: latched hold");
    check(slot_setpoint(out.applied, 2).thrust_n == 0.0, "the slot masked that tick is zero at once");
    for (int i = 0; i < 300; ++i) {
        const exosuit_safety_status before = out;
        out = fly(l, unhealthy(with_tmin(state_at(0.0)), 4U), kUp * hover_n(), 1, k);
        for (std::size_t j = 0; j < exosuit::kThrusterSlots; ++j) {
            const double step = slot_state(exosuit::test::thrusters(), j).max_thrust_slew_n_per_s * 0.01;
            const double moved = std::abs(slot_setpoint(out.applied, j).thrust_n - slot_setpoint(before.applied, j).thrust_n);
            check(moved <= step * (1.0 + 1e-9), "k moves within every slot's slew");
        }
        check(slot_setpoint(out.applied, 0).thrust_n >= 40.0 * (1.0 - 1e-12), "never below a boot's T_min");
    }
    // One k for every slot: the boot that carried less settles exactly at its T_min, the other just above it.
    const double lower = std::min(slot_setpoint(out.applied, 0).thrust_n, slot_setpoint(out.applied, 1).thrust_n);
    check(std::abs(lower - 40.0) < 1e-9, "k settles at the T_min floor");
}

// Lock 2: every slot masked during the hold: all zero, no division by the vanished lift.
void hold_with_every_slot_masked_is_zero() {
    Clock k;
    Suit l = hovering_with_tmin(k);
    const auto held = raw(l, upside_down_boot(l.echoed(with_tmin(state_at(50.0)))), kUp * hover_n(), k);
    check(held.mode == EXOSUIT_MODE_FAILSAFE_LATCHED && exosuit::norm(held.thrust_n) > 0.0, "glitch: latched hold");
    const auto out = fly(l, unhealthy(with_tmin(state_at(50.0)), 15U), kUp * hover_n(), 5, k);
    check(exosuit::norm(out.thrust_n) == 0.0 && exosuit::finite(out.thrust_n), "every slot masked: zero, finite");
}

// Lock 3: an axis 1e-7 off unit length is renormalized and flies; 1e-3 off is invalid telemetry.
void near_unit_axes_are_renormalized() {
    Suit l;
    Clock k;
    exosuit_suit_state s = state_at(50.0);
    slot_state(s.thrusters, 0).neutral_axis = kUp * (1.0 + 1e-7);
    const auto ok = fly(l, s, kUp * hover_n(), 100, k);
    check(ok.mode == EXOSUIT_MODE_NOMINAL && std::abs(ok.thrust_n.y - hover_n()) < 1e-3, "near unit: renormalized");
    slot_state(s.thrusters, 0).neutral_axis = kUp * (1.0 + 1e-3);
    const auto bad = fly(l, s, kUp * hover_n(), 1, k);
    check(bad.mode == EXOSUIT_MODE_STOPPED && has(bad, EXOSUIT_LIMIT_INVALID_TELEMETRY), "far off unit: refused");
}

bool same_setpoints(const exosuit_thruster_setpoints &a, const exosuit_thruster_setpoints &b) {
    bool same = true;
    for (std::size_t i = 0; i < exosuit::kThrusterSlots; ++i) {
        const exosuit_thruster_setpoint &x = slot_setpoint(a, i);
        const exosuit_thruster_setpoint &y = slot_setpoint(b, i);
        same = same && x.thrust_n == y.thrust_n && x.direction.x == y.direction.x && x.direction.y == y.direction.y &&
               x.direction.z == y.direction.z;
    }
    return same;
}

// Step 5 lock 1: one odd reading neither masks a thruster nor moves the allocator. An ideal suit's band is a single thrust, so
// its setpoints are those of a twin whose sensor read true, to the bit.
void an_odd_reading_changes_nothing() {
    const double cone = slot_state(exosuit::test::thrusters(), 0).cone_half_angle_rad;
    const std::array<Vec3, 5> readings{
        kUp * 753.0, Vec3{.x = std::sin(cone + 0.02), .y = std::cos(cone + 0.02), .z = 0.0} * 300.0, exosuit::kZero, kUp * -8.0,
        Vec3{.x = 5.0, .y = 395.0, .z = -5.0},};
    for (const Vec3 &reading : readings) {
        Suit odd;
        Suit twin;
        Clock k;
        Clock same;
        (void)fly(odd, state_at(50.0), kUp * hover_n(), 100, k);
        exosuit_suit_state s = odd.echoed(state_at(50.0));
        slot_state(s.thrusters, 0).measured_thrust_n = reading;
        const auto out = raw(odd, s, kUp * hover_n(), k);
        const auto want = fly(twin, state_at(50.0), kUp * hover_n(), 101, same);
        check(out.thruster_fault_mask == 0U && out.mode == EXOSUIT_MODE_NOMINAL, "an odd reading masks nothing");
        check(same_setpoints(out.applied, want.applied), "and moves no setpoint");
    }
}

// After a stop the thrusters were not followed: the band starts again from what they read, not from what it last was.
void a_reset_starts_from_the_readings() {
    Suit l(exosuit::test::arming());
    Clock k;
    (void)fly(l, state_at(50.0), kUp * hover_n(), 100, k);
    l.request_estop();
    check(fly(l, state_at(50.0), kUp * hover_n(), 1, k).mode == EXOSUIT_MODE_STOPPED, "stopped");
    check(l.reset_estop(state_at(50.0)), "reset");
    exosuit_suit_state spinning = l.echoed(state_at(50.0));
    slot_state(spinning.thrusters, 0).measured_thrust_n = kUp * 400.0;
    const auto out = raw(l, spinning, kUp * hover_n(), k);
    check(slot_setpoint(out.applied, 0).thrust_n > 300.0, "a boot still making 400 N is planned from 400 N");
}

// One tick of hovering with every reading in `slots` (boot_l's unless said) `off_n` over what its thruster makes; `stall`
// keeps the clock where it was.
exosuit_safety_status misread(Suit &l, double off_n, Clock &k, bool stall = false, std::uint64_t slots = 1U) {
    exosuit_suit_state s = l.echoed(state_at(50.0));
    for (std::size_t i = 0; i < exosuit::kThrusterSlots; ++i) {
        Vec3 &m = slot_state(s.thrusters, i).measured_thrust_n;
        m = (slots & (std::uint64_t{1} << i)) != 0U ? m + (kUp * off_n) : m;
    }
    const exosuit_thrust_command c = command(++k.seq, kUp * hover_n());
    k.now += stall ? 0U : kTickNs;
    return l.evaluate_raw(s, &c, k.now);
}

// Step 5 P-2: a reading over the limit on three ticks in a row (0.03 s) masks its thruster on the third, in that tick.
void a_wrong_reading_masks_after_the_window() {
    Suit l;
    Clock k;
    (void)fly(l, state_at(50.0), kUp * hover_n(), 100, k);
    for (int i = 0; i < 2; ++i) {
        const auto early = misread(l, -61.0, k);
        check(early.thruster_fault_mask == 0U && std::abs(early.thruster_residual_n - 61.0) < 1e-9, "not yet, but reported");
    }
    const auto out = misread(l, -61.0, k);
    check(out.thruster_fault_mask == 1U && has(out, EXOSUIT_LIMIT_THRUSTER_FAULT), "masked on the third tick");
    check(slot_setpoint(out.applied, 0).thrust_n == 0.0 && out.mode == EXOSUIT_MODE_NOMINAL, "off in that tick, flying on");
    check(std::abs(out.thruster_residual_n - 61.0) < 1e-9, "with the residual it was masked for");
    const auto later = misread(l, 500.0, k);
    check(later.thruster_fault_mask == 1U && later.thruster_residual_n < 1e-9, "latched, its reading judged no more");
}

void the_window_is_consecutive_ticks_over_the_limit() {
    Suit l;
    Clock k;
    (void)fly(l, state_at(50.0), kUp * hover_n(), 100, k);
    std::uint64_t mask = 0;
    for (int i = 0; i < 30; ++i) {
        mask |= misread(l, i % 3 == 2 ? 0.0 : 200.0, k).thruster_fault_mask;
    }
    for (int i = 0; i < 30; ++i) {
        mask |= misread(l, 59.0, k).thruster_fault_mask;
    }
    check(mask == 0U, "two ticks of three, or just under the limit for thirty: healthy");
}

// Lock 2: a stalled clock counts nothing toward the window, nor clears it.
void a_stalled_clock_counts_nothing() {
    Suit l;
    Clock k;
    (void)fly(l, state_at(50.0), kUp * hover_n(), 100, k);
    (void)misread(l, 200.0, k);
    (void)misread(l, 200.0, k);
    for (int i = 0; i < 10; ++i) {
        const auto stalled = misread(l, i % 2 == 0 ? 200.0 : 0.0, k, true);
        check(has(stalled, EXOSUIT_LIMIT_CLOCK) && stalled.thruster_fault_mask == 0U, "stalled: nobody is masked");
    }
    check(misread(l, 200.0, k).thruster_fault_mask == 1U, "the third tick that counts masks");
}

void a_window_under_a_tick_masks_at_once() {
    exosuit::SafetyLimiter::Arming a = exosuit::test::arming();
    a.envelope.thruster_fault_window_s = 1e-4;
    Suit l(a);
    Clock k;
    (void)fly(l, state_at(50.0), kUp * hover_n(), 100, k);
    check(misread(l, 200.0, k).thruster_fault_mask == 1U, "one bad tick is the window");
}

// A reset believes the health flags, not a thruster that still lies: it is caught again, after a whole new window.
void a_reset_starts_a_new_window() {
    Suit l;
    Clock k;
    (void)fly(l, state_at(50.0), kUp * hover_n(), 100, k);
    (void)misread(l, 200.0, k);
    (void)misread(l, 200.0, k);
    l.request_estop();
    (void)fly(l, state_at(50.0), kUp * hover_n(), 1, k);
    check(l.reset_estop(state_at(50.0)), "reset");
    const auto first = misread(l, 2000.0, k);  // more than it can make: off the band even when that starts from the reading
    check(first.thruster_residual_n > 1000.0 && first.thruster_fault_mask == 0U, "no count is left to trip on");
    check(misread(l, 2000.0, k).thruster_fault_mask == 0U, "counted from zero");
    check(misread(l, 2000.0, k).thruster_fault_mask == 1U, "and caught again");
}

// The window is a whole number of ticks, to the tick, whatever it is set to.
void the_window_ends_on_its_tick() {
    for (const int ticks : {1, 2, 3, 4, 7, 64}) {
        exosuit::SafetyLimiter::Arming a = exosuit::test::arming();
        a.envelope.thruster_fault_window_s = 0.01 * ticks;
        Suit l(a);
        Clock k;
        (void)fly(l, state_at(50.0), kUp * hover_n(), 100, k);
        int masked_on = 0;
        for (int i = 1; i <= ticks + 1 && masked_on == 0; ++i) {
            masked_on = misread(l, 200.0, k).thruster_fault_mask != 0U ? i : 0;
        }
        check(masked_on == ticks, "masked on the window's last tick, not one sooner or later");
    }
}

// Two at once share a tick; staggered, each has its own count.
void two_wrong_readings_mask_two() {
    Suit both;
    Clock k;
    (void)fly(both, state_at(50.0), kUp * hover_n(), 100, k);
    (void)misread(both, 200.0, k, false, 9U);
    check(misread(both, 200.0, k, false, 9U).thruster_fault_mask == 0U, "two ticks: neither");
    check(misread(both, 200.0, k, false, 9U).thruster_fault_mask == 9U, "boot_l and palm_r together on the third");
    Suit late;
    Clock c;
    (void)fly(late, state_at(50.0), kUp * hover_n(), 100, c);
    (void)misread(late, 200.0, c, false, 1U);
    (void)misread(late, 200.0, c, false, 5U);
    check(misread(late, 200.0, c, false, 5U).thruster_fault_mask == 1U, "boot_l first");
    check(misread(late, 200.0, c, false, 5U).thruster_fault_mask == 5U, "palm_l a tick later, on its own third");
}

// A reading that is not a number stops the suit before any band sees it: after a reset the suit flies as one that never had it.
void a_non_finite_reading_poisons_nothing() {
    constexpr double nan = std::numeric_limits<double>::quiet_NaN();
    constexpr double inf = std::numeric_limits<double>::infinity();
    for (const Vec3 bad : {Vec3{.x = nan, .y = 0.0, .z = 0.0}, Vec3{.x = 0.0, .y = inf, .z = 0.0}, Vec3{.x = 0.0, .y = 0.0, .z = -inf}}) {
        Suit hit;
        Suit twin;
        Clock k;
        Clock same;
        (void)fly(hit, state_at(50.0), kUp * hover_n(), 100, k);
        (void)fly(twin, state_at(50.0), kUp * hover_n(), 100, same);
        (void)misread(hit, 200.0, k);
        (void)misread(hit, 200.0, k);
        exosuit_suit_state s = hit.echoed(state_at(50.0));
        slot_state(s.thrusters, 1).measured_thrust_n = bad;
        const auto out = raw(hit, s, kUp * hover_n(), k);
        check(out.mode == EXOSUIT_MODE_STOPPED && has(out, EXOSUIT_LIMIT_INVALID_TELEMETRY) && out.thruster_fault_mask == 0U &&
              out.thruster_residual_n == 0.0 && exosuit::norm(out.thrust_n) == 0.0, "stopped, nobody accused");
        twin.request_estop();
        (void)fly(twin, state_at(50.0), kUp * hover_n(), 1, same);
        check(hit.reset_estop(state_at(50.0)) && twin.reset_estop(state_at(50.0)), "reset");
        const auto a = fly(hit, state_at(50.0), kUp * hover_n(), 100, k);
        const auto b = fly(twin, state_at(50.0), kUp * hover_n(), 100, same);
        check(a.thruster_fault_mask == 0U && a.thruster_residual_n == b.thruster_residual_n && same_setpoints(a.applied, b.applied),
              "and flies on as its twin does, to the bit");
    }
}

// A LIVE suit at rest: N-120's levers, upright.
exosuit_suit_state live_at(double altitude_m, std::uint64_t unhealthy_slots) {
    exosuit_suit_state s = unhealthy(state_at(altitude_m), unhealthy_slots);
    const exosuit_thrusters levers = exosuit::test::thrusters();
    for (std::size_t i = 0; i < exosuit::kThrusterSlots; ++i) {
        slot_state(s.thrusters, i).lever_m = slot_state(levers, i).lever_m;
    }
    return s;
}

// Lock 2: the band is what each thruster has had time to make, so with time standing still it must not move, lagged (LIVE) or
// ideal (POINT_MASS).
void a_stalled_clock_moves_no_band() {
    for (const auto geometry : {EXOSUIT_THRUSTER_GEOMETRY_LIVE, EXOSUIT_THRUSTER_GEOMETRY_POINT_MASS}) {
        const bool live = geometry == EXOSUIT_THRUSTER_GEOMETRY_LIVE;
        const exosuit_suit_state still = live ? live_at(50.0, 0U) : state_at(50.0);
        Suit l(exosuit::test::arming(geometry));
        Clock k;
        exosuit_safety_status out{};
        for (int i = 0; i < 3; ++i) {
            out = raw(l, still, kUp * hover_n(), k);  // sensors that read zero while the suit spools up
        }
        const double before = out.thruster_residual_n;
        for (int i = 0; i < 10; ++i) {
            const exosuit_thrust_command c = command(++k.seq, kUp * hover_n());
            out = l.evaluate_raw(still, &c, k.now);
        }
        check(before > 1.0 && std::abs(out.thruster_residual_n - before) < 1e-9, "ten stalled ticks: the same residual");
        check(raw(l, still, kUp * hover_n(), k).thruster_residual_n > before + 1.0, "the next real tick moves it on");
    }
}

// The least lift holding the moment reserve upright with `mask` out, solved apart from the limiter.
double holdable_n(std::uint64_t mask) {
    const exosuit::SafetyLimiter::Arming a = exosuit::test::arming(EXOSUIT_THRUSTER_GEOMETRY_LIVE);
    exosuit::Allocator alloc(a.flight_control, a.control_dt_s);
    exosuit_authority_request q{.thrusters = a.thrusters, .attitude = {.w = 1.0, .x = 0.0, .y = 0.0, .z = 0.0},
                                .up = kUp, .moment_reserve_nm = a.envelope.min_moment_reserve_nm, .mask = mask,};
    for (std::size_t i = 0; i < exosuit::kThrusterSlots; ++i) {
        slot_state(q.thrusters, i).healthy = (mask & (std::uint64_t{1} << i)) == 0U;
    }
    return alloc.authority(q).min_holdable_n;
}

// Step 4c: in the air the lift never falls under the moment reserve's, read from each tick's authority: asked for
// none, the suit holds that floor, and it moves with the fault mask (boot_l out); on the floor, only engine idle.
void lift_floor_tracks_the_live_reserve() {
    std::array<double, 2> floors{};
    for (std::size_t slot = 0; slot < floors.size(); ++slot) {
        const std::uint64_t mask = slot;  // healthy, then boot_l out
        Suit l(exosuit::test::arming(EXOSUIT_THRUSTER_GEOMETRY_LIVE));
        Clock k;
        const auto out = fly(l, live_at(50.0, mask), exosuit::kZero, 200, k);
        const double want = holdable_n(mask);
        check(out.mode == EXOSUIT_MODE_NOMINAL && want > 0.0 && want < hover_n(), "flies, a reserve under the weight");
        check(std::abs(out.thrust_n.y - want) <= 1e-6 * want && has(out, EXOSUIT_LIMIT_MIN_THRUST),
              "asked for no lift in the air: held at the reserve's");
        floors[slot] = out.thrust_n.y;
    }
    check(std::abs(floors[1] - floors[0]) > 1.0, "the floor follows the fault mask");
    Suit l(exosuit::test::arming(EXOSUIT_THRUSTER_GEOMETRY_LIVE));
    Clock k;
    const auto ground = fly(l, live_at(0.0, 0U), exosuit::kZero, 200, k);
    check(ground.thrust_n.y <= exosuit::test::envelope().min_thrust_n + 1e-9, "on the floor: engine idle");
}

void boot_out_keeps_flying() {
    Suit l;
    Clock k;
    const auto out = fly(l, unhealthy(state_at(50.0), 1U), kUp * hover_n(), 100, k);
    check(out.thruster_fault_mask == 1U && has(out, EXOSUIT_LIMIT_THRUSTER_FAULT), "boot_l masked and reported");
    check(out.mode == EXOSUIT_MODE_NOMINAL && std::abs(out.thrust_n.y - hover_n()) < 1e-3, "three thrusters hover");
    const double three = exosuit::test::certified_cap_n(exosuit::test::boot(1.0)) +
                         (2.0 * exosuit::test::certified_cap_n(exosuit::test::palm(1.0)));
    check(std::abs(out.vertical_authority_n - three) < 0.05, "A_v without boot_l: the certified caps of the other three");
    check(slot_setpoint(out.applied, 0).thrust_n == 0.0, "the masked slot makes nothing");
}

void both_boots_out_lands_now() {
    Suit l;
    Clock k;
    const auto out = fly(l, unhealthy(state_at(50.0), 3U), kUp * hover_n(), 5, k);
    check(out.mode == EXOSUIT_MODE_FAILSAFE_LATCHED && has(out, EXOSUIT_LIMIT_MOMENT_RESERVE), "700 N < weight: land now");
    const double palms = 2.0 * exosuit::test::certified_cap_n(exosuit::test::palm(1.0));
    check(std::abs(out.vertical_authority_n - palms) < 0.05, "landing plans with the palms' certified U_0");
}

void reset_needs_every_thruster_healthy() {
    Suit l;
    Clock k;
    (void)fly(l, unhealthy(state_at(50.0), 3U), kUp * hover_n(), 5, k);
    check(!l.reset_estop(unhealthy(state_at(50.0), 1U)), "a thruster still unhealthy: reset refused");
    check(l.reset_estop(state_at(50.0)), "all healthy: reset");
    const auto out = fly(l, state_at(50.0), kUp * hover_n(), 1, k);
    check(out.thruster_fault_mask == 0U && out.mode == EXOSUIT_MODE_NOMINAL, "mask and the land-now latch cleared");
}

// §4: with boot_l out the floor barrier plans on 1450 N, not 2000: falling at 8 m/s from 30 m it must brake sooner than a
// suit that counts on all four. (Looking one fault ahead, step 5, the healthy one brakes sooner still: it has yet to notice.)
void barrier_plans_on_the_real_authority() {
    exosuit::SafetyLimiter::Arming counting_on_all = exosuit::test::arming();
    counting_on_all.envelope.floor_barrier_single_fault_tolerant = false;
    Suit healthy(counting_on_all);
    Suit faulted(counting_on_all);
    Clock a;
    Clock b;
    const auto h = fly(healthy, state_at(30.0, -8.0), exosuit::kZero, 2, a);
    const auto f = fly(faulted, unhealthy(state_at(30.0, -8.0), 1U), exosuit::kZero, 2, b);
    check(f.braking_margin_m < h.braking_margin_m, "less authority, less braking margin");
    check(f.stopping_altitude_m < h.stopping_altitude_m, "the faulted suit stops lower: it must brake earlier");
}

// S4: one palm left (350 N) cannot brake the fall: the floor asks for all of it, finite, marked.
void no_braking_asks_for_everything() {
    Suit l;
    Clock k;
    const auto out = fly(l, unhealthy(state_at(30.0, -3.0), 11U), exosuit::kZero, 20, k);
    check(out.mode == EXOSUIT_MODE_FAILSAFE_LATCHED && has(out, EXOSUIT_LIMIT_FLOOR), "cannot brake: floor marked");
    check(out.thrust_n.y <= 350.0 + 1e-6 && out.thrust_n.y > 300.0, "asks for all 350 N it has");
    check(std::isfinite(out.braking_margin_m) && out.braking_margin_m <= 0.0 && out.stopping_altitude_m == 0.0,
          "horizon: the floor, the room all lost");
}

void stalled_clock_holds_the_setpoints() {
    Suit l;
    Clock k;
    const auto before = fly(l, state_at(50.0), {.x = 100.0, .y = hover_n(), .z = 0.0}, 100, k);
    const exosuit_thrust_command c = command(++k.seq, kUp * 1800.0);
    const auto stalled = l.evaluate(state_at(50.0), &c, k.now);
    check(has(stalled, EXOSUIT_LIMIT_CLOCK), "clock stalled");
    for (std::size_t i = 0; i < exosuit::kThrusterSlots; ++i) {
        check(slot_setpoint(stalled.applied, i).thrust_n == slot_setpoint(before.applied, i).thrust_n, "setpoints held");
    }
}

void telemetry_must_match_the_arming() {
    Suit l;
    Clock k;
    exosuit_suit_state lever = state_at(50.0);
    slot_state(lever.thrusters, 2).lever_m = {.x = 0.3, .y = 0.0, .z = 0.0};
    check(fly(l, lever, kUp * hover_n(), 1, k).mode == EXOSUIT_MODE_STOPPED, "point mass: a lever is refused");
    Suit m;
    exosuit_suit_state rating = state_at(50.0);
    slot_state(rating.thrusters, 3).max_thrust_n = 400.0;
    check(fly(m, rating, kUp * hover_n(), 1, k).mode == EXOSUIT_MODE_STOPPED, "a rating not armed with is refused");
    Suit live(exosuit::test::arming(EXOSUIT_THRUSTER_GEOMETRY_LIVE));
    exosuit_suit_state bad = state_at(50.0);
    bad.thrusters = exosuit::test::thrusters();
    bad.inertia_kgm2.xx = std::numeric_limits<double>::quiet_NaN();
    const auto out = fly(live, bad, kUp * hover_n(), 1, k);
    check(out.mode == EXOSUIT_MODE_STOPPED && has(out, EXOSUIT_LIMIT_STATE_INVALID), "live: bad inertia refuses thrust");
}

void non_finite_heading_is_refused() {
    Suit l;
    Clock k;
    (void)fly(l, state_at(50.0), kUp * hover_n(), 10, k);
    const exosuit_thrust_command c = command(++k.seq, kUp * hover_n(), std::numeric_limits<double>::infinity());
    k.now += kTickNs;
    const auto out = l.evaluate(state_at(50.0), &c, k.now);
    check(out.mode == EXOSUIT_MODE_STOPPED && has(out, EXOSUIT_LIMIT_INVALID_COMMAND), "infinite heading: refused");
}

exosuit_envelope_fault arm_fault(const exosuit::SafetyLimiter::Arming &a) {
    exosuit_envelope_fault fault{};
    (void)exosuit::SafetyLimiter::create(a, fault);
    return fault;
}

void arming_refusals() {
    exosuit::SafetyLimiter::Arming a = exosuit::test::arming();
    a.geometry = EXOSUIT_THRUSTER_GEOMETRY_UNSPECIFIED;
    check(arm_fault(a).message == EXOSUIT_FAULT_GEOMETRY, "no geometry: refused");
    a = exosuit::test::arming();
    slot_state(a.thrusters, 1).lever_m = {.x = 0.0, .y = -0.9, .z = 0.0};
    const auto lever = arm_fault(a);
    check(lever.message == EXOSUIT_FAULT_THRUSTER && lever.field == 2, "point mass with a lever: slot named");
    a = exosuit::test::arming();
    a.envelope.max_thrust_n = 2300.0;
    check(arm_fault(a).field == EXOSUIT_SAFETY_ENVELOPE_MAX_THRUST_N_FIELD, "promises more than the thrusters' 2200 N");
    check(arm_fault(exosuit::test::arming(EXOSUIT_THRUSTER_GEOMETRY_LIVE)).message == EXOSUIT_FAULT_NONE, "live arms");
}

}  // namespace

int main() {
    low_thrust_lateral_reversal_stays_feasible();
    hold_from_nothing_ramps_to_zero();
    hold_zeroes_a_new_mask_and_respects_tmin();
    hold_with_every_slot_masked_is_zero();
    near_unit_axes_are_renormalized();
    an_odd_reading_changes_nothing();
    a_reset_starts_from_the_readings();
    a_wrong_reading_masks_after_the_window();
    the_window_is_consecutive_ticks_over_the_limit();
    a_stalled_clock_counts_nothing();
    a_window_under_a_tick_masks_at_once();
    a_reset_starts_a_new_window();
    a_stalled_clock_moves_no_band();
    the_window_ends_on_its_tick();
    two_wrong_readings_mask_two();
    a_non_finite_reading_poisons_nothing();
    lift_floor_tracks_the_live_reserve();
    boot_out_keeps_flying();
    both_boots_out_lands_now();
    reset_needs_every_thruster_healthy();
    barrier_plans_on_the_real_authority();
    no_braking_asks_for_everything();
    stalled_clock_holds_the_setpoints();
    telemetry_must_match_the_arming();
    arming_refusals();
    non_finite_heading_is_refused();
    return exosuit::test::finish("pipeline_test");
}
