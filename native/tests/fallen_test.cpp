// fallen_test.cpp -- a fallen suit stops firing (docs/specs/step5_fallen_suit.md §3), one behaviour per function: quiet on
// contact and between contacts, the latch and what must never set it, the stalled clock, and the reset.
#include "check.hpp"
#include "fixture.hpp"

#include "exosuit/safety_limiter.hpp"

#include <cmath>
#include <cstddef>
#include <cstdint>

using exosuit::kUp;
using exosuit::test::check;
using exosuit::test::envelope;
using exosuit::test::hover_n;
using exosuit::test::kTickNs;

namespace {

constexpr int kQuiet = 10;   // fallen_quiet_s, fallen_window_s and the contacts needed, in 10 ms ticks
constexpr int kWindow = 50;
constexpr int kNeeded = 25;
constexpr double kOut = 1.2;  // rad: well past max_tilt_rad
constexpr double kStillN = 1e-6;

bool fallen(const exosuit_safety_status &s) {
    return (s.limits_hit_mask & (std::uint64_t{1} << static_cast<unsigned>(EXOSUIT_LIMIT_FALLEN))) != 0U;
}

double made_n(const exosuit_safety_status &s) {
    double total = 0.0;
    for (std::size_t i = 0; i < exosuit::kThrusterSlots; ++i) {
        total += exosuit::slot_setpoint(s.applied, i).thrust_n;
    }
    return total;
}

// The live suit leaning `tilt_rad` to its side near the floor, its thrusters with it.
exosuit_suit_state leaning(double tilt_rad, bool contact) {
    exosuit_suit_state s = exosuit::test::state_at(0.3);
    s.on_ground = contact;
    s.attitude = {.w = std::cos(0.5 * tilt_rad), .x = 0.0, .y = 0.0, .z = std::sin(0.5 * tilt_rad)};
    s.thrusters = exosuit::test::thrusters();
    for (std::size_t i = 0; i < exosuit::kThrusterSlots; ++i) {
        exosuit_thruster_state &t = exosuit::slot_state(s.thrusters, i);
        t.neutral_axis = exosuit::rotate(s.attitude, t.neutral_axis);
        t.lever_m = exosuit::rotate(s.attitude, t.lever_m);
    }
    return s;
}

// A live suit whose brain asks for its weight on every tick.
class Run {
  public:
    Run() : suit_(exosuit::test::arming(EXOSUIT_THRUSTER_GEOMETRY_LIVE)) {
        check(suit_.armed(), "arms");
        (void)suit_.evaluate(leaning(0.0, false), nullptr, now_);
    }

    exosuit_safety_status tick(const exosuit_suit_state &s, bool advance = true) {
        const exosuit_thrust_command c = exosuit::test::command(++seq_, kUp * hover_n());
        now_ += advance ? kTickNs : 0;
        return suit_.evaluate(s, &c, now_);
    }

    exosuit_safety_status ticks(const exosuit_suit_state &s, int n) {
        exosuit_safety_status out{};
        for (int i = 0; i < n; ++i) {
            out = tick(s);
        }
        return out;
    }

    // Ticks of `s` until the suit stops as fallen (0: not within `most`).
    int until_fallen(const exosuit_suit_state &s, int most) {
        for (int i = 1; i <= most; ++i) {
            if (fallen(tick(s))) {
                return i;
            }
        }
        return 0;
    }

    exosuit::test::Suit &suit() { return suit_; }

  private:
    exosuit::test::Suit suit_;
    std::uint64_t seq_ = 0;
    std::uint64_t now_ = kTickNs;
};

// Contact on every fifth tick: too little to latch, so the thrust must stay off by the quiet time alone.
void a_lying_suit_is_quiet_on_and_between_contacts() {
    Run r;
    check(made_n(r.ticks(leaning(0.0, false), 100)) > 0.5 * hover_n(), "flying before it falls");
    for (int i = 0; i < 300; ++i) {
        const auto out = r.tick(leaning(kOut, i % 5 == 0));
        check(!fallen(out), "a fifth of the ticks is not enough contact");
        check(i < 100 || (made_n(out) <= kStillN && exosuit::norm(out.torque_nm) <= kStillN), "no thrust and no torque");
    }
}

void quiet_ends_when_contact_is_old() {
    Run r;
    check(made_n(r.tick(leaning(kOut, true))) <= kStillN, "contact: quiet");
    for (int i = 1; i <= kQuiet; ++i) {
        check(made_n(r.tick(leaning(kOut, false))) <= kStillN, "within the quiet time");
    }
    check(made_n(r.tick(leaning(kOut, false))) > kStillN, "one tick past it the suit flies again: it is in the air");
}

void it_latches_on_the_last_tick_of_the_window() {
    Run r;
    check(r.until_fallen(leaning(kOut, true), 100) == kWindow, "stopped on exactly the window's last tick");
    const auto out = r.tick(leaning(kOut, true));
    check(out.mode == EXOSUIT_MODE_STOPPED && made_n(out) == 0.0, "stopped: thrust off");
}

void the_contact_share_is_exact() {
    for (const int contacts : {kNeeded - 1, kNeeded}) {
        Run r;
        bool latched = false;
        for (int i = 0; i < kWindow; ++i) {
            latched = fallen(r.tick(leaning(kOut, i < contacts)));
        }
        check(latched == (contacts == kNeeded), "half the window's ticks with contact, not one less");
    }
}

void a_stalled_clock_counts_nothing() {
    Run r;
    (void)r.ticks(leaning(kOut, true), kWindow - 1);
    for (int i = 0; i < 100; ++i) {
        check(!fallen(r.tick(leaning(kOut, true), false)), "no time passes: no count");
    }
    check(fallen(r.tick(leaning(kOut, true))), "the next advancing tick completes the window");
}

void what_is_not_a_fall() {
    Run bank;
    check(bank.until_fallen(leaning(kOut, false), 300) == 0, "tilted out in the air: never");
    Run lean;
    check(lean.until_fallen(leaning(envelope().max_tilt_rad - 0.01, true), 300) == 0, "on the floor within the tilt limit: never");
    Run spin;
    exosuit_suit_state s = leaning(0.0, true);
    s.angular_velocity_rps.y = envelope().max_angular_rate_rad_s * 1.5;
    check(spin.until_fallen(s, 300) == 0, "spinning upright on the floor: never");
}

void coming_upright_starts_the_count_again() {
    Run r;
    (void)r.ticks(leaning(kOut, true), kWindow - 1);
    check(!fallen(r.tick(leaning(0.0, true))), "upright for a tick");
    check(r.until_fallen(leaning(kOut, true), 100) == kWindow, "a whole window again");
}

void a_latched_failsafe_falls_quiet_too() {
    Run r;
    (void)r.ticks(leaning(0.0, false), 100);
    for (int i = 1; i <= kWindow; ++i) {
        exosuit_suit_state s = leaning(kOut, true);
        s.battery_soc = 0.5 * envelope().min_battery_soc;
        const auto out = r.tick(s);
        check(i == kWindow || out.mode == EXOSUIT_MODE_FAILSAFE_LATCHED, "the battery's failsafe until then");
        check(i < kWindow - 5 || made_n(out) <= kStillN, "quiet before the latch");
        check(fallen(out) == (i == kWindow), "then stopped, as any other");
    }
}

void it_stays_off_until_reset_upright() {
    Run r;
    check(r.until_fallen(leaning(kOut, true), 100) > 0, "fallen");
    exosuit_suit_state lifted = leaning(kOut, false);
    lifted.position_m.y = 1.3;
    for (int i = 0; i < 200; ++i) {
        const auto out = r.tick(lifted);
        check(fallen(out) && made_n(out) == 0.0, "lifted off the floor: still off");
    }
    check(!r.suit().reset_estop(lifted) && !r.suit().reset_estop(leaning(kOut, true)), "no reset while tilted out");
    check(r.suit().mode() == EXOSUIT_MODE_STOPPED, "a refused reset changes nothing");
    check(r.suit().reset_estop(leaning(0.0, true)), "stood upright: reset");
    check(!fallen(r.tick(leaning(0.0, true))), "and flies again");
    check(r.until_fallen(leaning(kOut, true), 100) == kWindow, "a second fall takes a whole window too");
}

void other_stops_reset_in_a_bank_as_before() {
    Run r;
    r.suit().request_estop();
    (void)r.ticks(leaning(kOut, false), 5);
    check(r.suit().mode() == EXOSUIT_MODE_STOPPED, "e-stopped, banked in the air");
    check(r.suit().reset_estop(leaning(kOut, false)), "its reset does not ask for upright");
}

// An e-stop on a lying suit is not a fall latch, so it resets tilted; nothing counted before it may carry over.
void an_e_stop_reset_forgets_the_fall_so_far() {
    Run r;
    (void)r.ticks(leaning(kOut, true), kWindow - 1);
    r.suit().request_estop();
    check(!fallen(r.tick(leaning(kOut, true))), "e-stopped one tick before the latch");
    check(r.suit().reset_estop(leaning(kOut, true)), "reset where it lies");
    check(r.until_fallen(leaning(kOut, true), 100) == kWindow, "a whole window again");
    Run lifted;
    (void)lifted.tick(leaning(kOut, true));
    lifted.suit().request_estop();
    (void)lifted.tick(leaning(kOut, false));
    check(lifted.suit().reset_estop(leaning(kOut, false)), "reset banked in the air");
    check(made_n(lifted.tick(leaning(kOut, false))) > kStillN, "the contact before the stop no longer holds the thrust off");
}

bool arms_with(double quiet_ticks, double window_ticks, double share) {
    auto a = exosuit::test::arming();
    a.envelope.fallen_quiet_s = quiet_ticks * exosuit::test::kControlDt;
    a.envelope.fallen_window_s = window_ticks * exosuit::test::kControlDt;
    a.envelope.fallen_min_contact_fraction = share;
    return exosuit::test::Suit(a).armed();
}

void settings_outside_their_range_are_refused() {
    check(arms_with(1.0, 1.0, 1.0) && arms_with(64.0, 64.0, 0.01), "1 to 64 ticks, any share over 0: armed");
    check(!arms_with(0.0, 50.0, 0.5) && !arms_with(65.0, 50.0, 0.5), "no quiet time, or over 64 ticks of it");
    check(!arms_with(10.0, 0.5, 0.5) && !arms_with(10.0, 65.0, 0.5), "a window under one tick or over 64");
    check(!arms_with(10.0, 50.0, 0.0) && !arms_with(10.0, 50.0, 1.01), "a share outside (0, 1]");
}

}  // namespace

int main() {
    a_lying_suit_is_quiet_on_and_between_contacts();
    quiet_ends_when_contact_is_old();
    it_latches_on_the_last_tick_of_the_window();
    the_contact_share_is_exact();
    a_stalled_clock_counts_nothing();
    what_is_not_a_fall();
    coming_upright_starts_the_count_again();
    a_latched_failsafe_falls_quiet_too();
    it_stays_off_until_reset_upright();
    other_stops_reset_in_a_bank_as_before();
    an_e_stop_reset_forgets_the_fall_so_far();
    settings_outside_their_range_are_refused();
    return exosuit::test::finish("fallen_test");
}
