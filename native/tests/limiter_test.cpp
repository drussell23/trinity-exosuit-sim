// limiter_test.cpp -- every interlock of the safety limiter, one behaviour per function.
#include "check.hpp"
#include "fixture.hpp"

#include "exosuit/safety_limiter.hpp"

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>

using exosuit::Vec3;
using exosuit::kUp;
using exosuit::test::check;
using exosuit::test::command;
using exosuit::test::envelope;
using exosuit::test::hover_n;
using exosuit::test::kTickNs;
using exosuit::test::state_at;

namespace {

constexpr double kNaN = std::numeric_limits<double>::quiet_NaN();
constexpr double kTol = 1e-9;
// With thrusters on a limit the null space is not free, so stage 1's pull leaves O(eps T_max) in the force, eps the
// regularization (step4_palm_push.md §5).
constexpr double kSaturatedTol = 2e-3;
// The output is the allocation's realized force (step 3 S6), a regularized least-squares fit: within the
// regularization's 1e-6 relative of the asked force (1e-3 N at 1000 N), never the bit-exact clamp of a net vector.
constexpr double kAllocTol = 1e-3;

std::unique_ptr<exosuit::test::Suit> armed() {
    auto limiter = std::make_unique<exosuit::test::Suit>();
    check(limiter->armed(), "nominal envelope arms");
    return limiter;
}

bool has(const exosuit_safety_status &s, exosuit_limit limit) {
    return (s.limits_hit_mask & (std::uint64_t{1} << static_cast<unsigned>(limit))) != 0;
}

// Feeds the same command every tick for `ticks` ticks from tick `start`.
exosuit_safety_status hold(exosuit::test::Suit &l, const exosuit_suit_state &s, Vec3 thrust, std::uint64_t &seq,
                           int ticks, std::uint64_t &now) {
    exosuit_safety_status out{};
    for (int i = 0; i < ticks; ++i) {
        const exosuit_thrust_command c = command(++seq, thrust);
        now += kTickNs;
        out = l.evaluate(s, &c, now);
    }
    return out;
}

void silent_brain_flies_failsafe_and_idles_on_ground() {
    auto l = armed();
    std::uint64_t now = kTickNs;
    const auto first = l->evaluate(state_at(0.0), nullptr, now);
    check(first.verdict == EXOSUIT_VERDICT_FAILSAFE && has(first, EXOSUIT_LIMIT_WATCHDOG), "no command: failsafe");
    check(exosuit::norm(first.thrust_n) == 0.0, "on the ground with min thrust 0: idle");
}

void hover_command_passes_after_spool_up() {
    auto l = armed();
    std::uint64_t seq = 0;
    std::uint64_t now = 0;
    const auto out = hold(*l, state_at(50.0), kUp * hover_n(), seq, 100, now);
    check(out.verdict == EXOSUIT_VERDICT_PASSED, "hover passes once spooled up");
    check(std::abs(out.thrust_n.y - hover_n()) < kTol, "hover thrust applied exactly");
}

void slew_limits_every_step() {
    auto l = armed();
    std::uint64_t seq = 0;
    std::uint64_t now = 0;
    hold(*l, state_at(50.0), exosuit::kZero, seq, 2, now);
    const auto out = hold(*l, state_at(50.0), kUp * 1500.0, seq, 1, now);
    const double step_max = envelope().max_thrust_slew_n_per_s * (static_cast<double>(kTickNs) / 1e9);
    check(has(out, EXOSUIT_LIMIT_SLEW) && std::abs(exosuit::norm(out.thrust_n) - step_max) < kAllocTol,
          "one tick moves slew * dt");
}

void magnitude_and_tilt_keep_lift_first() {
    auto l = armed();
    std::uint64_t seq = 0;
    std::uint64_t now = 0;
    const Vec3 wild{.x = 5000.0, .y = 1500.0, .z = 0.0};
    const auto out = hold(*l, state_at(50.0), wild, seq, 200, now);
    // At the full tilt the palms carry what the boots' narrower cones cannot, and stage 3 may use the designed
    // vertical tolerance (vertical_tolerance_n) for the sideways force: the vertical part is kept within it.
    check(std::abs(out.thrust_n.y - 1500.0) < exosuit::test::flight_config().vertical_tolerance_n, "vertical part kept");
    check(std::abs(out.thrust_n.x - (1500.0 * std::tan(envelope().max_tilt_rad))) < kSaturatedTol, "sideways cut to the tilt cone");
    const auto big = hold(*l, state_at(50.0), kUp * 9000.0, seq, 200, now);
    check(std::abs(big.thrust_n.y - envelope().max_thrust_n) < kSaturatedTol && has(big, EXOSUIT_LIMIT_MAX_THRUST), "max thrust");
}

void clock_that_stands_still_holds_output() {
    auto l = armed();
    std::uint64_t seq = 0;
    std::uint64_t now = 0;
    const auto before = hold(*l, state_at(50.0), kUp * hover_n(), seq, 100, now);
    const exosuit_thrust_command c = command(++seq, kUp * 1900.0);
    const auto same = l->evaluate(state_at(50.0), &c, now);
    check(has(same, EXOSUIT_LIMIT_CLOCK) && same.thrust_n.y == before.thrust_n.y, "same time: held");
    const auto back = l->evaluate(state_at(50.0), &c, now - kTickNs);
    check(has(back, EXOSUIT_LIMIT_CLOCK) && back.thrust_n.y == before.thrust_n.y, "time backwards: held");
}

void stale_sequence_is_rejected() {
    auto l = armed();
    std::uint64_t seq = 10;
    std::uint64_t now = 0;
    hold(*l, state_at(50.0), kUp * hover_n(), seq, 100, now);
    const exosuit_thrust_command old = command(3, kUp * 1900.0);
    now += kTickNs;
    const auto out = l->evaluate(state_at(50.0), &old, now);
    check(out.verdict == EXOSUIT_VERDICT_REJECTED && has(out, EXOSUIT_LIMIT_STALE_SEQUENCE), "stale rejected");
    check(std::abs(out.thrust_n.y - hover_n()) < kTol && out.command_sequence == seq, "previous command kept");
}

void watchdog_takes_over_then_hands_back() {
    auto l = armed();
    std::uint64_t seq = 0;
    std::uint64_t now = 0;
    hold(*l, state_at(50.0), kUp * hover_n(), seq, 100, now);
    exosuit_safety_status out{};
    for (int i = 0; i < 30; ++i) {
        now += kTickNs;
        out = l->evaluate(state_at(50.0), nullptr, now);
    }
    check(out.mode == EXOSUIT_MODE_FAILSAFE && has(out, EXOSUIT_LIMIT_WATCHDOG), "300 ms of silence: failsafe");
    check(out.thrust_n.y < hover_n(), "failsafe starts to sink");
    const auto back = hold(*l, state_at(50.0), kUp * hover_n(), seq, 1, now);
    check(back.mode == EXOSUIT_MODE_NOMINAL, "a fresh command hands control back");
}

void attitude_out_of_envelope_is_failsafe() {
    auto l = armed();
    std::uint64_t seq = 0;
    std::uint64_t now = 0;
    exosuit_suit_state tilted = state_at(50.0);
    const double half = 0.5 * (envelope().max_tilt_rad + 0.1);
    tilted.attitude = {.w = std::cos(half), .x = std::sin(half), .y = 0.0, .z = 0.0};
    const auto out = hold(*l, tilted, kUp * hover_n(), seq, 1, now);
    check(out.mode == EXOSUIT_MODE_FAILSAFE && has(out, EXOSUIT_LIMIT_ATTITUDE), "over-tilted body: failsafe");
    const auto back = hold(*l, state_at(50.0), kUp * hover_n(), seq, 1, now);
    check(back.mode == EXOSUIT_MODE_NOMINAL, "upright again: nominal");
}

void nan_telemetry_latches_stop_until_nominal_reset() {
    auto l = armed();
    std::uint64_t seq = 0;
    std::uint64_t now = 0;
    hold(*l, state_at(50.0), kUp * hover_n(), seq, 100, now);
    exosuit_suit_state bad = state_at(50.0);
    bad.velocity_mps.y = kNaN;
    const auto stopped = hold(*l, bad, kUp * hover_n(), seq, 1, now);
    check(stopped.verdict == EXOSUIT_VERDICT_STOPPED && exosuit::norm(stopped.thrust_n) == 0.0, "NaN: thrust off");
    const auto still = hold(*l, state_at(50.0), kUp * hover_n(), seq, 5, now);
    check(still.mode == EXOSUIT_MODE_STOPPED && has(still, EXOSUIT_LIMIT_INVALID_TELEMETRY), "stays latched");
    check(!l->reset_estop(bad), "reset refused on NaN telemetry");
    check(l->reset_estop(state_at(50.0)), "reset accepted on nominal telemetry");
    now += kTickNs;
    const auto after = l->evaluate(state_at(50.0), nullptr, now);
    check(after.mode == EXOSUIT_MODE_FAILSAFE, "after reset: waits for a fresh command");
}

void nan_command_and_bad_quaternion_latch_stop() {
    auto l = armed();
    std::uint64_t seq = 0;
    std::uint64_t now = 0;
    const auto out = hold(*l, state_at(50.0), Vec3{.x = 0.0, .y = kNaN, .z = 0.0}, seq, 1, now);
    check(out.mode == EXOSUIT_MODE_STOPPED && has(out, EXOSUIT_LIMIT_INVALID_COMMAND), "NaN command: stop");
    auto q = armed();
    exosuit_suit_state skewed = state_at(50.0);
    skewed.attitude.w = 1.5;
    const auto bad_q = hold(*q, skewed, kUp * hover_n(), seq, 1, now);
    check(bad_q.mode == EXOSUIT_MODE_STOPPED && has(bad_q, EXOSUIT_LIMIT_INVALID_TELEMETRY), "unnormalised q: stop");
}

void estop_request_latches_stop() {
    auto l = armed();
    std::uint64_t seq = 0;
    std::uint64_t now = 0;
    hold(*l, state_at(50.0), kUp * hover_n(), seq, 100, now);
    l->request_estop();
    check(!l->reset_estop(state_at(50.0)), "reset refused while a stop request is pending");
    const auto out = hold(*l, state_at(50.0), kUp * hover_n(), seq, 1, now);
    check(out.verdict == EXOSUIT_VERDICT_STOPPED && has(out, EXOSUIT_LIMIT_ESTOP), "E-stop latched");
    check(l->reset_estop(state_at(50.0)), "explicit reset clears it");
}

void low_battery_latches_failsafe() {
    auto l = armed();
    std::uint64_t seq = 0;
    std::uint64_t now = 0;
    exosuit_suit_state low = state_at(50.0);
    low.battery_soc = envelope().min_battery_soc / 2.0;
    const auto out = hold(*l, low, kUp * 1900.0, seq, 1, now);
    check(out.mode == EXOSUIT_MODE_FAILSAFE_LATCHED && has(out, EXOSUIT_LIMIT_BATTERY), "low battery: latched");
    const auto ignored = hold(*l, state_at(50.0), kUp * 1900.0, seq, 50, now);
    check(ignored.mode == EXOSUIT_MODE_FAILSAFE_LATCHED && ignored.thrust_n.y < 1900.0, "brain ignored while latched");
    check(!l->reset_estop(low), "reset refused while battery is low");
    check(l->reset_estop(state_at(50.0)), "reset once battery is nominal");
}

void ceiling_barrier_brakes_a_fast_climb() {
    auto l = armed();
    std::uint64_t seq = 0;
    std::uint64_t now = 0;
    hold(*l, state_at(400.0), kUp * hover_n(), seq, 100, now);
    const auto out = hold(*l, state_at(495.0, 15.0), kUp * 2000.0, seq, 1, now);
    check(has(out, EXOSUIT_LIMIT_CEILING) && out.thrust_n.y < hover_n(), "5 m below the ceiling at 15 m/s: brake");
}

void descent_rate_is_capped() {
    const auto l = armed();
    std::uint64_t seq = 0;
    std::uint64_t now = 0;
    hold(*l, state_at(300.0), kUp * hover_n(), seq, 100, now);
    const auto out = hold(*l, state_at(300.0, -12.0), exosuit::kZero, seq, 1, now);
    check(has(out, EXOSUIT_LIMIT_DESCENT_RATE) && out.thrust_n.y > 0.0, "sinking past the limit: thrust kept on");
}

// The braking horizon: toward the boundary of travel, read from the barrier's own plan.
void horizon_points_toward_travel_and_names_its_boundary() {
    auto l = armed();
    std::uint64_t seq = 0;
    std::uint64_t now = 0;
    hold(*l, state_at(200.0), kUp * hover_n(), seq, 100, now);
    const auto up = hold(*l, state_at(200.0, 8.0), kUp * hover_n(), seq, 1, now);
    check(up.braking_toward == EXOSUIT_BARRIER_CEILING && up.stopping_altitude_m > 200.0, "climbing: ceiling, above");
    check(std::abs(up.stopping_altitude_m - (envelope().max_altitude_m - up.braking_margin_m)) < kTol,
          "ceiling margin is the room above the stop");
    const auto level = hold(*l, state_at(200.0, 0.0), kUp * hover_n(), seq, 1, now);
    check(level.braking_toward == EXOSUIT_BARRIER_FLOOR, "level: the floor (only a climb heads for the ceiling)");
    const auto down = hold(*l, state_at(200.0, -8.0), kUp * hover_n(), seq, 1, now);
    check(down.braking_toward == EXOSUIT_BARRIER_FLOOR && down.stopping_altitude_m < 200.0, "sinking: floor, below");
    check(std::abs(down.stopping_altitude_m - (envelope().min_altitude_m + down.braking_margin_m)) < kTol,
          "floor margin is the room below the stop");
}

void horizon_reaches_further_the_faster_the_suit_moves() {
    double last_stop = 0.0;
    for (const double climb : {1.0, 5.0, 10.0, 20.0, 40.0}) {
        auto l = armed();
        std::uint64_t seq = 0;
        std::uint64_t now = 0;
        hold(*l, state_at(200.0), kUp * hover_n(), seq, 100, now);
        const auto out = hold(*l, state_at(200.0, climb), kUp * hover_n(), seq, 1, now);
        check(out.stopping_altitude_m > last_stop, "a faster climb stops higher");
        last_stop = out.stopping_altitude_m;
    }
}

void horizon_falls_further_the_faster_the_suit_sinks() {
    double last_stop = std::numeric_limits<double>::infinity();
    for (const double sink : {0.5, 2.0, 4.0, 6.0, 9.0}) {
        auto l = armed();
        std::uint64_t seq = 0;
        std::uint64_t now = 0;
        hold(*l, state_at(200.0), kUp * hover_n(), seq, 100, now);
        const auto out = hold(*l, state_at(200.0, -sink), kUp * hover_n(), seq, 1, now);
        check(out.braking_toward == EXOSUIT_BARRIER_FLOOR && out.stopping_altitude_m < last_stop,
              "a faster sink stops lower");
        last_stop = out.stopping_altitude_m;
    }
}

// With a hover command and a sink inside the descent-rate cap, the floor clamps exactly
// when the speed exceeds what it can stop from: exactly when the margin is negative.
void a_negative_margin_is_exactly_when_the_floor_barrier_acts() {
    for (const double altitude : {50.0, 10.0, 5.0, 3.0, 2.0, 1.0}) {
        auto l = armed();
        std::uint64_t seq = 0;
        std::uint64_t now = 0;
        hold(*l, state_at(altitude + 50.0), kUp * hover_n(), seq, 100, now);
        const auto out = hold(*l, state_at(altitude, -6.0), kUp * hover_n(), seq, 1, now);
        check(!has(out, EXOSUIT_LIMIT_DESCENT_RATE), "inside the rate cap");
        check((out.braking_margin_m < 0.0) == has(out, EXOSUIT_LIMIT_FLOOR), "margin sign matches the floor");
    }
}

// The horizon is where braking from the output the tick starts with would end: this
// tick's command (which the slew then follows) never moves it.
void the_horizon_does_not_depend_on_this_ticks_command() {
    std::array<exosuit_safety_status, 2> seen{};
    const std::array<double, 2> asked{hover_n(), envelope().max_thrust_n};
    for (std::size_t i = 0; i < seen.size(); ++i) {
        auto l = armed();
        std::uint64_t seq = 0;
        std::uint64_t now = 0;
        hold(*l, state_at(200.0), kUp * hover_n(), seq, 100, now);
        seen[i] = hold(*l, state_at(200.0, 5.0), kUp * asked[i], seq, 1, now);
    }
    check(seen[0].thrust_n.y != seen[1].thrust_n.y, "the two commands moved the output differently");
    check(seen[0].stopping_altitude_m == seen[1].stopping_altitude_m &&
              seen[0].braking_margin_m == seen[1].braking_margin_m, "but not the horizon");
}

void a_negative_margin_is_exactly_when_the_ceiling_barrier_acts() {
    for (const double altitude : {300.0, 450.0, 480.0, 490.0, 495.0}) {
        auto l = armed();
        std::uint64_t seq = 0;
        std::uint64_t now = 0;
        hold(*l, state_at(altitude - 50.0), kUp * hover_n(), seq, 100, now);
        const auto out = hold(*l, state_at(altitude, 15.0), kUp * hover_n(), seq, 1, now);
        check((out.braking_margin_m < 0.0) == has(out, EXOSUIT_LIMIT_CEILING), "margin sign matches the barrier");
    }
}

void stopped_has_no_horizon() {
    auto l = armed();
    std::uint64_t seq = 0;
    std::uint64_t now = 0;
    hold(*l, state_at(100.0, -3.0), kUp * hover_n(), seq, 10, now);
    l->request_estop();
    const auto out = hold(*l, state_at(100.0, -3.0), kUp * hover_n(), seq, 1, now);
    check(out.mode == EXOSUIT_MODE_STOPPED && out.braking_toward == EXOSUIT_BARRIER_UNSPECIFIED, "no horizon");
    check(out.stopping_altitude_m == 0.0 && out.braking_margin_m == 0.0, "no horizon values");
}

void clamped_delta_measures_this_ticks_command() {
    auto l = armed();
    std::uint64_t seq = 0;
    std::uint64_t now = 0;
    hold(*l, state_at(100.0), kUp * hover_n(), seq, 100, now);
    const auto asked = hold(*l, state_at(100.0), kUp * 5000.0, seq, 1, now);
    check(std::abs(asked.clamped_thrust_delta_n - (5000.0 - asked.thrust_n.y)) < 1e-6, "asked minus applied");
    now += kTickNs;
    const auto silent = l->evaluate(state_at(100.0), nullptr, now);
    check(silent.clamped_thrust_delta_n == 0.0, "no command: nothing clamped");
    const auto steady = hold(*l, state_at(100.0), silent.thrust_n, seq, 1, now);
    check(std::abs(steady.thrust_n.y - silent.thrust_n.y) < kTol && steady.clamped_thrust_delta_n < kTol,
          "a command the output already meets: nothing clamped, not NaN");
    const exosuit_thrust_command bad = command(++seq, kUp * kNaN);
    now += kTickNs;
    const auto nan = l->evaluate(state_at(100.0), &bad, now);
    check(nan.mode == EXOSUIT_MODE_STOPPED && nan.clamped_thrust_delta_n == 0.0, "a NaN command measures nothing");
}

void a_huge_finite_command_measures_finite() {
    auto l = armed();
    std::uint64_t seq = 0;
    std::uint64_t now = 0;
    hold(*l, state_at(100.0), kUp * hover_n(), seq, 100, now);
    const Vec3 huge = {.x = 3e200, .y = 4e200, .z = 0.0};  // its squares overflow; its length (5e200) does not
    const auto out = hold(*l, state_at(100.0), huge, seq, 1, now);
    check(std::isfinite(out.clamped_thrust_delta_n) && std::abs((out.clamped_thrust_delta_n / 5e200) - 1.0) < 1e-12,
          "the clamp of a huge command is its exact size");
}

}  // namespace

int main() {
    horizon_points_toward_travel_and_names_its_boundary();
    horizon_reaches_further_the_faster_the_suit_moves();
    horizon_falls_further_the_faster_the_suit_sinks();
    a_negative_margin_is_exactly_when_the_floor_barrier_acts();
    the_horizon_does_not_depend_on_this_ticks_command();
    a_negative_margin_is_exactly_when_the_ceiling_barrier_acts();
    stopped_has_no_horizon();
    clamped_delta_measures_this_ticks_command();
    a_huge_finite_command_measures_finite();
    silent_brain_flies_failsafe_and_idles_on_ground();
    hover_command_passes_after_spool_up();
    slew_limits_every_step();
    magnitude_and_tilt_keep_lift_first();
    clock_that_stands_still_holds_output();
    stale_sequence_is_rejected();
    watchdog_takes_over_then_hands_back();
    attitude_out_of_envelope_is_failsafe();
    nan_telemetry_latches_stop_until_nominal_reset();
    nan_command_and_bad_quaternion_latch_stop();
    estop_request_latches_stop();
    low_battery_latches_failsafe();
    ceiling_barrier_brakes_a_fast_climb();
    descent_rate_is_capped();
    return exosuit::test::finish("limiter_test");
}
