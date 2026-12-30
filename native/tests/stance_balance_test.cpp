// stance_balance_test.cpp -- the standing balance (docs/specs/standing_balance.md §4, §13.1), one behaviour per function: when the
// ankles are released and when they lock, the handover, the torque and its limit, the trim and its gate, and the held angle.
#include "check.hpp"
#include "fixture.hpp"
#include "workload.hpp"

#include "exosuit/allocation_geometry.hpp"
#include "exosuit/stance_balance.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>

using exosuit::test::check;
using exosuit::test::envelope;
using exosuit::test::hover_n;
using exosuit::test::kControlDt;
using exosuit::test::kTickNs;
using exosuit::test::same_command;
using exosuit::test::stance_params;

namespace {

constexpr double kTol = 1e-9;
constexpr double kCentreHeightM = 1.05;
constexpr int kDebounce = 5;   // ticks: checked against the envelope in the_ticks_are_the_envelopes()
constexpr int kHandover = 10;

// A suit on its boots, all in one place for a test to change: the centre `ahead_m` of the ankles, leaning `lean_rad` forward.
struct Scene {
    double height_m = 0.0;
    double climb_m_s = 0.0;
    double lift_share = 0.0;
    double ahead_m = stance_params().centre_ahead_m;
    double speed_m_s = 0.0;
    double lean_rad = envelope().balance_target_lean_rad;
    double pitch_rate_rad_s = 0.0;
    double heading_rad = 0.0;
    double attitude_scale = 1.0;   // 1: a unit quaternion
    double angle_rad = 0.0;
    double sole_pitch_rad = 0.0;
    double carried_nm = 0.0;
    bool contact = true;
    bool fallen = false;
};

exosuit::Quat attitude(const Scene &s) {  // the lean about the body's x, then the heading about up
    const double cl = std::cos(0.5 * s.lean_rad);
    const double sl = std::sin(0.5 * s.lean_rad);
    const double ch = std::cos(0.5 * s.heading_rad);
    const double sh = std::sin(0.5 * s.heading_rad);
    const double k = s.attitude_scale;
    return {.w = k * ch * cl, .x = k * ch * sl, .y = k * sh * cl, .z = k * -sh * sl};
}

exosuit::Vec3 along(const Scene &s, double ahead, double up) {
    return {.x = ahead * std::sin(s.heading_rad), .y = up, .z = ahead * std::cos(s.heading_rad)};
}

class Stand {
  public:
    explicit Stand(const exosuit_stance_params &params = stance_params()) {
        exosuit_envelope_fault fault{};
        balance_ = exosuit::StanceBalance::create({.envelope = envelope(), .vehicle = exosuit::test::vehicle(), .params = params,
                                                   .control_dt_s = kControlDt,}, fault);
        check(balance_ != nullptr, "arms");
    }

    exosuit_stance_command step(const Scene &s, bool advance = true) {
        exosuit_suit_state state = exosuit::test::state_at(s.height_m, s.climb_m_s);
        state.on_ground = s.contact;
        state.attitude = attitude(s);
        state.angular_velocity_rps.x = s.pitch_rate_rad_s;
        exosuit_safety_status status{};
        status.applied.boot_l = {.thrust_n = s.lift_share * hover_n(), .direction = exosuit::kUp};
        status.limits_hit_mask = s.fallen ? std::uint64_t{1} << static_cast<unsigned>(EXOSUIT_LIMIT_FALLEN) : 0U;
        const exosuit_ankle_state a{.position_m = along(s, 0.0, s.height_m + 0.07), .angle_rad = s.angle_rad,
                                    .sole_pitch_rad = s.sole_pitch_rad, .torque_nm = s.carried_nm,};
        const exosuit_stance_state stance{.centre_of_mass_m = along(s, s.ahead_m, s.height_m + kCentreHeightM),
                                          .centre_velocity_mps = along(s, s.speed_m_s, 0.0), .ankle_l = a, .ankle_r = a,};
        now_ += advance ? kTickNs : 0;
        return balance_->step(state, status, stance, now_);
    }

    exosuit_stance_command run(const Scene &s, int ticks) {
        exosuit_stance_command out{};
        for (int i = 0; i < ticks; ++i) {
            out = step(s);
        }
        return out;
    }

    // Released, its handover over.
    exosuit_stance_command settle(const Scene &s) { return run(s, kDebounce + kHandover); }

  private:
    std::unique_ptr<exosuit::StanceBalance> balance_;
    std::uint64_t now_ = 0;
};

void the_ticks_are_the_envelopes() {
    check(std::llround(envelope().balance_release_contact_debounce_s / kControlDt) == kDebounce, "debounce");
    check(std::llround(envelope().balance_release_handover_s / kControlDt) == kHandover, "handover");
}

void releases_on_the_nth_tick_of_unbroken_contact() {
    Stand s;
    check(!s.run({}, kDebounce - 1).released && s.step({}).released, "released on exactly the n-th tick");
    Stand broken;
    (void)broken.run({}, kDebounce - 1);
    (void)broken.step({.contact = false});
    check(!broken.run({}, kDebounce - 1).released && broken.step({}).released, "a tick without contact starts the count again");
}

// Contact alone never releases: each other condition missing in turn.
void needs_every_condition_to_release() {
    const auto e = envelope();
    const Scene high{.height_m = e.wow_contact_gap_m * 1.1};
    const Scene stuck_at_20{.height_m = 20.0};
    const Scene sinking{.climb_m_s = -e.balance_release_max_vz_m_s * 1.1};
    const Scene rising{.climb_m_s = e.balance_release_max_vz_m_s * 1.1};
    const Scene thrusting{.lift_share = e.balance_release_thrust_share * 1.01};
    const Scene leaning{.lean_rad = e.max_tilt_rad * 1.01};
    const Scene fallen{.fallen = true};
    for (const Scene &scene : {high, stuck_at_20, sinking, rising, thrusting, leaning, fallen}) {
        Stand s;
        check(!s.run(scene, 100).released, "one condition missing: locked");
    }
}

// Between the release's limits and the relock's nothing changes either way; past them it locks on that tick.
void hysteresis_does_not_chatter() {
    const auto e = envelope();
    const Scene thrust{.lift_share = 0.5 * (e.balance_release_thrust_share + e.balance_relock_thrust_share)};
    const Scene speed{.climb_m_s = 0.5 * (e.balance_release_max_vz_m_s + e.balance_relock_max_vz_m_s)};
    for (const Scene &between : {thrust, speed}) {
        Stand released;
        (void)released.settle({});
        check(released.run(between, 50).released, "between the limits: stays released");
        Stand locked;
        check(!locked.run(between, 50).released, "between the limits: stays locked");
    }
    const Scene off{.contact = false};
    const Scene lifted{.lift_share = e.balance_relock_thrust_share * 1.01};
    const Scene bounced{.climb_m_s = e.balance_relock_max_vz_m_s * 1.01};
    const Scene fallen{.fallen = true};
    for (const Scene &past : {off, lifted, bounced, fallen}) {
        Stand s;
        (void)s.settle({});
        Scene bent = past;
        bent.angle_rad = 0.07;
        const auto out = s.step(bent);
        check(!out.released && std::abs(out.ankle_l.angle_rad - 0.07) < kTol && std::abs(out.ankle_r.angle_rad - 0.07) < kTol,
              "locks on that tick, at the angle it has");
    }
}

// The lock carried 300 N m: the torque leaves it by an even share each tick, never in one step.
void the_lock_hands_its_torque_over_evenly() {
    Stand s;
    const Scene carrying{.carried_nm = 300.0};
    (void)s.run(carrying, kDebounce - 1);
    Stand settled;
    const double balance = settled.settle({}).ankle_l.torque_nm;
    double last = carrying.carried_nm;
    for (int i = 1; i <= kHandover; ++i) {
        const auto out = s.step(carrying);
        check(std::abs((last - out.ankle_l.torque_nm) - ((carrying.carried_nm - balance) / kHandover)) < 0.05, "an even share");
        last = out.ankle_l.torque_nm;
    }
    check(std::abs(last - balance) < 0.05, "then the balance's own");
}

// A torque sensor gone mad: no more is handed over than the lock can carry.
void a_mad_torque_sensor_is_not_handed_on() {
    for (const double sign : {1.0, -1.0}) {
        Stand s;
        const auto out = s.run({.carried_nm = sign * 1e9}, kDebounce);
        check(out.released && std::abs(out.ankle_l.torque_nm) <= stance_params().max_lock_torque_nm, "the lock's most");
    }
}

// Further ahead or moving forward: pushed back (toes down, positive), whichever way the suit faces; and never over the drive's most.
void pushes_back_where_the_weight_is_heading() {
    for (const double heading : {0.0, 1.0, -2.5}) {
        Stand s;
        const Scene still{.heading_rad = heading};
        const double level = s.settle(still).ankle_l.torque_nm;
        Scene ahead = still;
        ahead.ahead_m += 0.02;
        Scene moving = still;
        moving.speed_m_s = 0.02 * std::sqrt(exosuit::test::vehicle().gravity_m_s2 / kCentreHeightM);
        const double pushed = s.step(ahead).ankle_l.torque_nm;
        check(pushed > level + 1.0 && std::abs(s.step(moving).ankle_l.torque_nm - pushed) < 1e-6, "x + v / w0");
        const double expected = 0.5 * hover_n() * 0.02 * (1.0 + envelope().balance_capture_gain);
        check(std::abs((pushed - level) - expected) < 1e-6, "half the weight times the pressure's move, each");
    }
}

void the_pressure_stays_inside_the_sole_and_the_torque_under_its_limit() {
    const auto p = stance_params();
    Stand forward;
    (void)forward.settle({});
    check(forward.step({.ahead_m = 0.2, .speed_m_s = 1.0}).ankle_l.torque_nm == p.max_torque_nm, "forward: the drive's most");
    Stand back;
    (void)back.settle({});
    const double heel = 0.5 * hover_n() * (envelope().balance_heel_margin_m - exosuit::test::vehicle().sole_heel_m);
    check(std::abs(back.step({.ahead_m = -0.05, .speed_m_s = -1.0}).ankle_l.torque_nm - heel) < 1e-6, "backward: the heel's edge");
    Stand carried;
    (void)carried.settle({});
    const double half = 0.5;
    check(std::abs(carried.step({.lift_share = half, .ahead_m = -0.05, .speed_m_s = -1.0}).ankle_l.torque_nm - (heel * half)) < 1e-6,
          "only the weight the thrusters do not carry");
}

void the_trim_brings_the_torso_to_its_lean_and_no_further_than_its_limit() {
    Stand s;
    const double target = envelope().balance_target_lean_rad;
    check(std::abs(s.run({}, 500).trim_m) < kTol, "at the lean asked for: no trim");
    const auto once = s.step({.lean_rad = target + 0.02});
    check(std::abs(once.trim_m + (envelope().balance_trim_rate_per_s * kCentreHeightM * 0.02 * kControlDt)) < 1e-9, "leaning on: back");
    check(std::abs(s.run({.lean_rad = target + 0.05}, 5000).trim_m + envelope().balance_trim_max_m) < kTol, "its limit backward");
    check(std::abs(s.run({.lean_rad = target - 0.05}, 5000).trim_m - envelope().balance_trim_max_m) < kTol, "and forward");
}

// A shove: turning, or far over. And the handover: none of it is learnt from.
void a_shove_or_a_landing_never_winds_the_trim_up() {
    const auto e = envelope();
    const Scene turning{.lean_rad = 0.05, .pitch_rate_rad_s = e.balance_trim_max_pitch_rate_rad_s * 1.1};
    const Scene far{.lean_rad = e.balance_target_lean_rad + (e.balance_trim_max_lean_rad * 1.1)};
    for (const Scene &shoved : {turning, far}) {
        Stand s;
        const double before = s.settle({}).trim_m;
        check(std::abs(before) < kTol && s.run(shoved, 500).trim_m == before, "not calm: no trim");
    }
    Stand landing;
    check(landing.run({.lean_rad = 0.05}, kDebounce + kHandover - 2).trim_m == 0.0, "none in the handover");
}

void locking_forgets_the_trim() {
    const Scene off{.contact = false};
    const Scene takeoff{.lift_share = 1.0};
    const Scene fallen{.fallen = true};
    for (const Scene &locks : {off, takeoff, fallen}) {
        Stand s;
        (void)s.settle({});
        check(s.run({.lean_rad = 0.05}, 100).trim_m < 0.0, "trimmed");
        check(s.step(locks).trim_m == 0.0, "zero on the tick it locks");
        check(s.run({}, kDebounce).trim_m == 0.0, "and still when released again");
    }
}

// Locked bent by a bounce, then in the air: it turns back at its rate, to neutral high up, to a level sole near the ground.
void a_bent_ankle_turns_back_once_clear_of_the_floor() {
    const auto e = envelope();
    Stand s;
    (void)s.settle({});
    const Scene bounce{.climb_m_s = 0.2, .angle_rad = 0.2, .contact = false};
    check(std::abs(s.run(bounce, 50).ankle_l.angle_rad - 0.2) < kTol, "a hop: held as it is");
    const Scene on_edge{.height_m = 0.06, .lean_rad = -0.3, .angle_rad = 0.2, .contact = false};  // 17 degrees back: its soles' middle
    check(std::abs(s.run(on_edge, 50).ankle_l.angle_rad - 0.2) < kTol, "a hop on one edge: held as well");
    const Scene high{.height_m = e.ankle_trim_below_m * 2.0, .angle_rad = 0.2, .contact = false};
    const double step = e.ankle_trim_rate_rad_s * kControlDt;
    check(std::abs(s.step(high).ankle_l.angle_rad - (0.2 - step)) < kTol, "clear of it: back at the trim rate");
    check(std::abs(s.run(high, 1000).ankle_l.angle_rad) < kTol, "to neutral, and there it stays");
    const Scene low{.height_m = e.ankle_trim_below_m * 0.5, .angle_rad = 0.0, .sole_pitch_rad = 0.04, .contact = false};
    check(std::abs(s.run(low, 1000).ankle_l.angle_rad + 0.04) < kTol, "near the ground: until the sole is level");
    const Scene steep{.height_m = e.ankle_trim_below_m * 0.5, .angle_rad = 0.0, .sole_pitch_rad = 0.4, .contact = false};
    check(std::abs(s.run(steep, 1000).ankle_l.angle_rad + e.ankle_trim_limit_rad) < kTol, "no further than its limit");
}

// A sensor gone mad locks the ankles where they last were; a stalled clock repeats the last command.
void unreadable_means_locked_and_a_stalled_clock_changes_nothing() {
    Stand s;
    (void)s.settle({.angle_rad = 0.03});
    const auto before = s.step({.angle_rad = 0.03, .carried_nm = 5.0});
    const auto held = s.step({.ahead_m = 0.1, .contact = false}, false);
    check(same_command(before, held), "stalled: the same command");
    const auto out = s.step({.ahead_m = std::numeric_limits<double>::quiet_NaN(), .angle_rad = 0.03});
    check(!out.released && std::abs(out.ankle_l.angle_rad - 0.03) < kTol, "unreadable: locked where it was");
    for (const Scene &overflows : {Scene{.ahead_m = 1.7e308, .speed_m_s = 1.7e308}, Scene{.ahead_m = -1.7e308, .speed_m_s = -1.7e308}}) {
        Stand huge;
        check(huge.settle({}).released, "standing");
        const auto r = huge.step(overflows);
        check(!r.released && std::isfinite(r.ankle_l.torque_nm) && std::isfinite(r.capture_point_m), "that tick itself: locked, finite");
    }
}

// Huge but no sum of them past a double: a reading like any other, and the torque stops at the drive's most.
void a_huge_reading_never_asks_for_more_than_the_drive() {
    for (const double speed : {1.7e308, -1.7e308}) {
        Stand s;
        (void)s.settle({});
        const auto r = s.step({.ahead_m = -0.5 * speed, .speed_m_s = speed});
        check(std::isfinite(r.capture_point_m) && std::abs(r.ankle_l.torque_nm) <= stance_params().max_torque_nm, "finite, within the drive");
    }
}

// Fuzzed 2026-12-30: an attitude whose square overflows turned nothing, so it read as upright and the ankles stayed released.
void an_attitude_far_from_unit_length_locks() {
    for (const double scale : {0.0, 0.9, 1.1, 1e174, std::numeric_limits<double>::quiet_NaN()}) {
        Stand s;
        (void)s.settle({});
        check(!s.step({.attitude_scale = scale}).released, "unreadable: locked");
        check(!s.run({.attitude_scale = scale}, kDebounce * 2).released, "and never released on it");
    }
}

// Two balances fed the same ticks give the same command.
void replays_bit_for_bit() {
    Stand a;
    Stand b;
    for (int i = 0; i < 2000; ++i) {
        const double phase = 0.05 * i;
        const Scene s{.climb_m_s = 0.25 * std::sin(0.3 * phase), .lift_share = 0.5 + (0.5 * std::sin(0.1 * phase)), .ahead_m = 0.03 * std::sin(phase),
                      .speed_m_s = 0.1 * std::cos(phase), .lean_rad = 0.02 * std::sin(phase), .carried_nm = 40.0, .contact = i % 97 != 0,};
        const auto x = a.step(s);
        const auto y = b.step(s);
        check(same_command(x, y), "the same command");
    }
}

// What a thruster makes counts even when it is told nothing, and a masked one's sensor does not.
void lift_is_the_more_of_told_and_made() {
    exosuit_envelope_fault fault{};
    const exosuit::StanceBalance::Arming arming{.envelope = envelope(), .vehicle = exosuit::test::vehicle(), .params = stance_params(),
                                                .control_dt_s = kControlDt,};
    for (const bool masked : {false, true}) {
        const auto balance = exosuit::StanceBalance::create(arming, fault);
        exosuit_suit_state state = exosuit::test::state_at(0.0);
        state.thrusters.palm_l.measured_thrust_n = exosuit::kUp * hover_n();
        exosuit_safety_status status{};
        status.thruster_fault_mask = masked ? 4U : 0U;
        const exosuit_ankle_state a{.position_m = {.x = 0.0, .y = 0.07, .z = 0.0}, .angle_rad = 0.0, .sole_pitch_rad = 0.0, .torque_nm = 0.0};
        const exosuit_stance_state stance{.centre_of_mass_m = {.x = 0.0, .y = kCentreHeightM, .z = 0.004}, .centre_velocity_mps = exosuit::kZero,
                                          .ankle_l = a, .ankle_r = a,};
        bool released = false;
        for (std::uint64_t i = 1; i <= 20; ++i) {
            released = balance->step(state, status, stance, i * kTickNs).released;
        }
        check(released == masked, "a palm still making the weight keeps it locked, unless its valve is shut");
    }
}

}  // namespace

int main() {
    the_ticks_are_the_envelopes();
    releases_on_the_nth_tick_of_unbroken_contact();
    needs_every_condition_to_release();
    hysteresis_does_not_chatter();
    the_lock_hands_its_torque_over_evenly();
    a_mad_torque_sensor_is_not_handed_on();
    pushes_back_where_the_weight_is_heading();
    the_pressure_stays_inside_the_sole_and_the_torque_under_its_limit();
    the_trim_brings_the_torso_to_its_lean_and_no_further_than_its_limit();
    a_shove_or_a_landing_never_winds_the_trim_up();
    locking_forgets_the_trim();
    a_bent_ankle_turns_back_once_clear_of_the_floor();
    unreadable_means_locked_and_a_stalled_clock_changes_nothing();
    a_huge_reading_never_asks_for_more_than_the_drive();
    an_attitude_far_from_unit_length_locks();
    replays_bit_for_bit();
    lift_is_the_more_of_told_and_made();
    return exosuit::test::finish("stance_balance_test");
}
