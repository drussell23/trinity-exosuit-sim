// ground_idle_test.cpp -- weight-on-wheels ground idle (docs/specs/step4_mujoco_flight.md §3.2), one behaviour
// per function: arming, the rolling contact window in whole ticks, the stalled clock, the hysteresis, both releases, the raised
// pad, the hop, its place below STOPPED, and the failsafes' own rule (docs/specs/standing_balance.md B5, C-5).
#include "check.hpp"
#include "fixture.hpp"

#include "exosuit/safety_limiter.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <numbers>
#include <memory>

using exosuit::kUp;
using exosuit::test::check;
using exosuit::test::command;
using exosuit::test::envelope;
using exosuit::test::hover_n;
using exosuit::test::kTickNs;
using exosuit::test::state_at;

namespace {

constexpr double kTol = 1e-9;

bool idle(const exosuit_safety_status &s) {
    return (s.limits_hit_mask & (std::uint64_t{1} << static_cast<unsigned>(EXOSUIT_LIMIT_GROUND_IDLE))) != 0;
}

// A limiter with its clock started (the first evaluate() is a stalled tick by definition).
class Run {
  public:
    explicit Run(const exosuit::SafetyLimiter::Arming &a = exosuit::test::arming())
        : suit_(std::make_unique<exosuit::test::Suit>(a)) {
        check(suit_->armed(), "arms");
        (void)suit_->evaluate(state_at(0.0), nullptr, now_);
    }

    exosuit::test::Suit &suit() { return *suit_; }

    exosuit_safety_status tick(const exosuit_suit_state &s, double weights, bool advance = true) {
        const exosuit_thrust_command c = command(++seq_, kUp * (weights * hover_n()));
        now_ += advance ? kTickNs : 0;
        return suit_->evaluate(s, &c, now_);
    }

    // Ticks until the latch engages; the count of advancing ticks it took (0: not within `most`).
    int ticks_to_engage(const exosuit_suit_state &s, double weights, int most) {
        for (int i = 1; i <= most; ++i) {
            if (idle(tick(s, weights))) {
                return i;
            }
        }
        return 0;
    }

  private:
    std::unique_ptr<exosuit::test::Suit> suit_;
    std::uint64_t seq_ = 0;
    std::uint64_t now_ = kTickNs;
};

// The ticks with contact it takes to idle: 0.10 of 0.20 s at 10 ms, so never on a single one.
int contacts_needed() {
    return static_cast<int>(std::llround(envelope().wow_window_s / exosuit::test::kControlDt * envelope().wow_min_contact_fraction));
}

void engages_on_the_nth_tick_and_ramps_down_within_slew() {
    Run r;
    check(contacts_needed() == 2, "one contact alone never idles the suit");
    check(r.ticks_to_engage(state_at(0.0), 0.995, 50) == contacts_needed(),
          "engages on exactly the n-th tick on the boots at 0.995 W");
    const double step = envelope().max_thrust_slew_n_per_s * exosuit::test::kControlDt;
    double last = r.tick(state_at(0.0), 0.995).thrust_n.y;
    for (int i = 0; i < 100; ++i) {
        const auto out = r.tick(state_at(0.0), 0.995);
        check(idle(out) && out.thrust_n.y <= last + kTol && last - out.thrust_n.y <= step * (1.0 + kTol),
              "idle ramps down within the slew limit");
        last = out.thrust_n.y;
    }
    check(std::abs(last) < kTol, "thrust reaches idle (min_thrust_n 0)");
}

void a_fractional_quotient_still_gives_whole_ticks() {
    auto a = exosuit::test::arming();
    a.envelope.wow_window_s = 0.03;  // 0.03 / 0.01 is 2.9999999999999996 in doubles: 3 ticks, never 2 or 4
    a.envelope.wow_min_contact_fraction = 1.0;
    Run r(a);
    check(r.ticks_to_engage(state_at(0.0), 0.995, 20) == 3, "0.03 s at 10 ms is 3 ticks");
}

void a_stalled_clock_neither_counts_nor_resets() {
    Run r;
    const auto n = contacts_needed();
    for (int i = 1; i < n; ++i) {
        check(!idle(r.tick(state_at(0.0), 0.995)), "not yet");
        check(!idle(r.tick(state_at(0.0), 0.995, false)), "a stalled tick does not count");
    }
    check(idle(r.tick(state_at(0.0), 0.995)), "the n-th advancing tick engages");
}

bool arms_with_window(double ticks, double fraction) {
    auto a = exosuit::test::arming();
    a.envelope.wow_window_s = exosuit::test::kControlDt * ticks;
    a.envelope.wow_min_contact_fraction = fraction;
    return exosuit::test::Suit(a).armed();
}

void the_window_spans_one_to_sixty_four_ticks() {
    check(!arms_with_window(0.5, 1.0) && !arms_with_window(65.0, 1.0), "under one tick, over 64: refused at arming");
    check(arms_with_window(1.0, 1.0) && arms_with_window(64.0, 1.0), "1 and 64 ticks: armed");
    check(!arms_with_window(20.0, 0.0) && !arms_with_window(20.0, 1.01), "a contact share outside (0, 1]: refused");
    auto a = exosuit::test::arming();
    a.envelope.wow_window_s = exosuit::test::kControlDt * 64.0;
    a.envelope.wow_min_contact_fraction = 1.0;
    Run r(a);
    check(r.ticks_to_engage(state_at(0.0), 0.995, 80) == 64, "a full 64-tick window engages on the 64th");
}

void a_takeoff_command_never_engages() {
    Run r;
    check(r.ticks_to_engage(state_at(0.0), 1.2, 50) == 0, "1.2 W from the boots: never idles");
}

void a_takeoff_command_releases_on_its_own_tick() {
    Run r;
    check(r.ticks_to_engage(state_at(0.0), 0.995, 50) > 0, "landed: idle");
    const auto out = r.tick(state_at(0.0), 1.1);
    check(!idle(out) && out.thrust_n.y > 0.0, "1.1 W: released at once, thrust rising");
}

void commands_between_the_fractions_change_nothing() {
    Run r;
    check(r.ticks_to_engage(state_at(0.0), 0.995, 50) > 0, "landed: idle");
    check(idle(r.tick(state_at(0.0), 1.02)) && idle(r.tick(state_at(0.0), 1.04)), "1.02-1.04 W: still idle");
    Run fresh;
    check(fresh.ticks_to_engage(state_at(0.0), 1.03, 50) == 0, "1.03 W does not arm");
}

void a_low_hover_with_no_contact_never_engages() {
    Run r;
    exosuit_suit_state s = state_at(0.02);
    s.on_ground = false;
    check(r.ticks_to_engage(s, 1.0, 50) == 0, "2 cm hover at 1.0 W: no contact, no idle");
}

void sinking_fast_on_contact_does_not_arm() {
    Run r;
    check(r.ticks_to_engage(state_at(0.0, -0.2), 0.995, 50) == 0, "contact at 0.2 m/s sink: not slow");
}

exosuit_suit_state airborne(double altitude_m, double climb_m_s) {
    exosuit_suit_state s = state_at(altitude_m, climb_m_s);
    s.on_ground = false;
    return s;
}

// Millimetre hops near hover thrust: contact on every third tick only. The window counts through them, and the tick
// that engages has contact itself.
void small_hops_still_reach_idle_and_only_on_contact() {
    Run r;
    int contacts = 0;
    for (int i = 0; i < 60; ++i) {
        const bool down = i % 3 == 0;
        const bool idling = idle(r.tick(down ? state_at(0.0, 0.01) : airborne(0.0006, 0.01), 0.995));
        contacts += down ? 1 : 0;
        check(idling == (contacts >= contacts_needed()), "idles from the contact that fills the window's share");
        check(!idling || contacts > contacts_needed() || down, "never engages in the air");
        if (idling) {
            return;
        }
    }
    check(false, "hops: never idled");
}

// One contact short of idling, then airborne: however long it hangs there, no idle; the old contacts age out.
void a_bounce_peak_never_engages() {
    Run r;
    for (int i = 1; i < contacts_needed(); ++i) {
        check(!idle(r.tick(state_at(0.0), 0.995)), "one short");
    }
    const auto window = std::llround(envelope().wow_window_s / exosuit::test::kControlDt);
    for (int i = 1; i < window + contacts_needed(); ++i) {  // just long enough for the last of them to age out
        check(!idle(r.tick(airborne(0.001, 0.0), 0.995)), "in the air: never engages");
    }
    check(!idle(r.tick(state_at(0.0), 0.995)), "contacts older than the window do not count");
}

// A climb command, or any vertical speed over the limit, empties the window.
void a_climb_or_speed_starts_it_again() {
    for (const bool climb : {true, false}) {
        Run r;
        for (int i = 1; i < contacts_needed(); ++i) {
            (void)r.tick(state_at(0.0), 0.995);
        }
        const double fast = envelope().wow_max_speed_m_s * 1.1;
        (void)r.tick(state_at(0.0, climb ? 0.0 : fast), climb ? envelope().wow_cutback_thrust_fraction : 0.995);
        check(r.ticks_to_engage(state_at(0.0), 0.995, 50) == contacts_needed(), "emptied: a whole count again");
    }
}

void a_hop_keeps_it_engaged() {
    Run r;
    check(r.ticks_to_engage(state_at(0.0), 0.995, 50) > 0, "landed: idle");
    const double back = -std::sqrt(2.0 * exosuit::test::vehicle().gravity_m_s2 * 0.0006);  // a 0.6 mm hop's return
    check(idle(r.tick(airborne(0.0006, 0.1), 0.995)) && idle(r.tick(airborne(0.0003, back), 0.995)),
          "a 0.6 mm hop, up and back at 0.11 m/s: still idle");
}

void leaving_the_floor_releases_it() {
    Run r;
    check(r.ticks_to_engage(state_at(0.0), 0.995, 50) > 0, "landed: idle");
    check(!idle(r.tick(airborne(envelope().wow_contact_gap_m * 1.5, 0.0), 0.995)), "pushed above the gap: released");
    Run d;
    check(d.ticks_to_engage(state_at(0.0), 0.995, 50) > 0, "landed: idle");
    check(!idle(d.tick(airborne(0.005, -envelope().wow_drop_speed_m_s * 1.1), 0.995)), "dropping: released");
}

void a_raised_pad_with_contact_holds_it() {
    Run r;
    exosuit_suit_state pad = state_at(0.5);
    pad.on_ground = true;
    check(r.ticks_to_engage(pad, 0.995, 50) > 0, "on a 0.5 m pad: idles");
    for (int i = 0; i < 20; ++i) {
        check(idle(r.tick(pad, 0.995)), "contact holds it above the gap");
    }
}

void stopped_and_failsafes_come_first() {
    Run r;
    check(r.ticks_to_engage(state_at(0.0), 0.995, 50) > 0, "landed: idle");
    r.suit().request_estop();
    const auto stopped = r.tick(state_at(0.0), 0.995);
    check(stopped.mode == EXOSUIT_MODE_STOPPED && !idle(stopped), "STOPPED: never reported as ground idle");
    check(r.suit().reset_estop(state_at(0.0)), "reset");
    check(!idle(r.tick(state_at(0.0), 0.995)), "a reset clears the latch and its count");
    Run f;
    check(f.ticks_to_engage(state_at(0.0), 0.995, 50) > 0, "landed: idle");
    exosuit_suit_state low = state_at(0.0);
    low.battery_soc = envelope().min_battery_soc * 0.5;
    const auto latched = f.tick(low, 0.995);
    check(latched.mode == EXOSUIT_MODE_FAILSAFE_LATCHED && idle(latched) && latched.thrust_n.y <= 0.0, "latched failsafe on the floor: still idle");
}

// Leaning by `tilt_rad` toward `way_rad`: 0 forward, a quarter turn the left side, half a turn back.
exosuit::Quat leaning(double tilt_rad, double way_rad = std::numbers::pi) {
    const double sine = std::sin(0.5 * tilt_rad);
    return {.w = std::cos(0.5 * tilt_rad), .x = sine * std::cos(way_rad), .y = 0.0, .z = -sine * std::sin(way_rad)};
}

// A silent descent: height, vertical speed, contact and attitude as given, no command.
exosuit_suit_state silent_at(double altitude_m, double climb_m_s, bool contact, exosuit::Quat attitude = leaning(0.0)) {
    exosuit_suit_state s = state_at(altitude_m, climb_m_s);
    s.on_ground = contact;
    s.attitude = attitude;
    return s;
}

class SilentRun {
  public:
    SilentRun() { (void)suit_.evaluate(state_at(5.0), nullptr, now_); }
    exosuit_safety_status tick(const exosuit_suit_state &s, bool advance = true) {
        now_ += advance ? kTickNs : 0;
        return suit_.evaluate(s, nullptr, now_);
    }

  private:
    exosuit::test::Suit suit_;
    std::uint64_t now_ = kTickNs;
};

// How high the suit's position stands with the lowest corner of its soles on the floor, corner by corner.
double on_its_corner_m(exosuit::Quat attitude) {
    const exosuit_vehicle_params v = exosuit::test::vehicle();
    double lowest = 0.0;
    for (const double side : {-v.sole_side_m, v.sole_side_m}) {
        for (const double fore : {-v.sole_heel_m, v.sole_toe_m}) {
            lowest = std::min(lowest, exosuit::rotate(attitude, {.x = side, .y = 0.0, .z = fore}).y);
        }
    }
    return -lowest;
}

double believed_m(exosuit::Quat attitude) { return envelope().wow_contact_gap_m + on_its_corner_m(attitude); }

// From 20 m down to just over the floor with the contact sensor stuck on, beside the same descent with a healthy one.
void fly_a_stuck_descent(exosuit::Quat lean) {
    SilentRun stuck;
    SilentRun healthy;
    constexpr int kSteps = 2000;  // 20 m down to just over it
    for (int i = 0; i < kSteps; ++i) {
        const double h = 20.0 + (((believed_m(lean) * 1.001) - 20.0) * i / (kSteps - 1));
        const auto out = stuck.tick(silent_at(h, -0.2, true, lean));
        const auto same = healthy.tick(silent_at(h, -0.2, false, lean));
        check(!idle(out) && out.thrust_n.y == same.thrust_n.y, "stuck contact in the air: flown as if it were not there");
    }
    check(stuck.tick(silent_at(believed_m(lean) * 0.999, -0.2, true, lean)).thrust_n.y < exosuit::test::hover_n(), "near the floor: let go");
}

// The contact sensor stuck on: from 20 m down to just over the floor, whichever way it leans, no tick idles and the thrust is a
// healthy sensor's own. Within what its low corner explains, it is believed.
void a_stuck_contact_never_idles_a_failsafe_in_the_air() {
    for (const double tilt : {0.0, 0.275, 0.55}) {
        for (int eighth = 0; eighth < 8; ++eighth) {
            fly_a_stuck_descent(leaning(tilt, 0.25 * std::numbers::pi * eighth));
        }
    }
}

// Once down, a failsafe idles through hops, up to where its farthest corner would lift it; it flies again only off the floor or dropping.
void a_silent_landing_idles_through_its_hops() {
    const exosuit::Quat back = leaning(0.3);
    const exosuit_vehicle_params v = exosuit::test::vehicle();
    const double hop = envelope().wow_contact_gap_m + (std::hypot(v.sole_side_m, v.sole_toe_m) * std::sin(0.3));
    SilentRun never_down;
    SilentRun r;
    bool on = false;
    for (int i = 0; i < 20; ++i) {
        check(!idle(never_down.tick(silent_at(hop * 0.99, 0.0, true, back))), "not down yet: contact as high as a hop is not believed");
        on = idle(r.tick(silent_at(on_its_corner_m(back), 0.0, true, back)));
    }
    check(on, "leaning 17 degrees on its heels: idle");
    for (int i = 0; i < 30; ++i) {
        check(idle(r.tick(silent_at(hop * 0.99, 0.1, false, back))), "a hop: still idle");
    }
    check(!idle(r.tick(silent_at(hop * 1.01, 0.1, false, back))), "off the floor: flown again");
}

void a_failsafe_needs_every_condition_to_idle() {
    const double fast = envelope().wow_drop_speed_m_s * 1.1;
    for (const exosuit_suit_state &s : {silent_at(0.01, 0.0, false), silent_at(0.01, -fast, true), silent_at(0.5, 0.0, true)}) {
        SilentRun r;
        for (int i = 0; i < 50; ++i) {
            check(!idle(r.tick(s)), "no contact, too fast or too high: not idle");
        }
    }
    SilentRun dropped;
    for (int i = 0; i < 20; ++i) {
        (void)dropped.tick(silent_at(0.0, 0.0, true));
    }
    check(idle(dropped.tick(silent_at(0.0, 0.0, true))) && !idle(dropped.tick(silent_at(0.01, -fast, false))), "dropping: released");
    SilentRun stalled;
    for (int i = 0; i < 20; ++i) {
        check(!idle(stalled.tick(silent_at(0.0, 0.0, true), i == 0)), "a stalled clock counts one contact, never two");
    }
}

}  // namespace

int main() {
    a_stuck_contact_never_idles_a_failsafe_in_the_air();
    a_silent_landing_idles_through_its_hops();
    a_failsafe_needs_every_condition_to_idle();
    engages_on_the_nth_tick_and_ramps_down_within_slew();
    a_fractional_quotient_still_gives_whole_ticks();
    a_stalled_clock_neither_counts_nor_resets();
    the_window_spans_one_to_sixty_four_ticks();
    small_hops_still_reach_idle_and_only_on_contact();
    a_bounce_peak_never_engages();
    a_climb_or_speed_starts_it_again();
    a_takeoff_command_never_engages();
    a_takeoff_command_releases_on_its_own_tick();
    commands_between_the_fractions_change_nothing();
    a_low_hover_with_no_contact_never_engages();
    sinking_fast_on_contact_does_not_arm();
    a_hop_keeps_it_engaged();
    leaving_the_floor_releases_it();
    a_raised_pad_with_contact_holds_it();
    stopped_and_failsafes_come_first();
    return exosuit::test::finish("ground_idle_test");
}
