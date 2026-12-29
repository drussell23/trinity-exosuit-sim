// fault_floor_test.cpp -- the floor barrier until a thruster fails (docs/specs/step5_thruster_faults.md §11). What it plans
// with is private, so it is read from outside: how fast a suit may sink at a height before the barrier acts.
#include "allocator_fixture.hpp"
#include "check.hpp"
#include "fixture.hpp"
#include "workload.hpp"

#include "exosuit/allocator.hpp"
#include "exosuit/allocation_geometry.hpp"
#include "exosuit/safety_limiter.hpp"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <functional>
#include <memory>

namespace {

namespace t = exosuit::test;
using exosuit::kUp;
using exosuit::slot_state;
using exosuit::test::check;
using exosuit::test::Suit;

constexpr std::size_t kStrong = 0;    // of workload.hpp's arm swing: 1398 N left without a boot...
constexpr std::size_t kWeak = 150;    // ...and 1181 N at the back of the swing (weight: 981 N)
constexpr double kHeightM = 6.0;
constexpr int kSettleTicks = 100;
constexpr double kSameSpeed = 0.06;   // m/s: one tick's worth of plan and what the arms' own turn moves

bool has(const exosuit_safety_status &s, exosuit_limit limit) {
    return (s.limits_hit_mask & (std::uint64_t{1} << static_cast<unsigned>(limit))) != 0;
}

exosuit_suit_state posed(std::size_t swing, double altitude_m, double climb_m_s = 0.0, std::uint64_t out = 0) {
    exosuit_suit_state s = t::state_at(altitude_m, climb_m_s);
    s.thrusters = t::swing_thrusters(swing);
    for (std::size_t i = 0; i < exosuit::kThrusterSlots; ++i) {
        slot_state(s.thrusters, i).healthy = (out & (std::uint64_t{1} << i)) == 0U;
    }
    return s;
}

exosuit::SafetyLimiter::Arming live(bool looking = true) {
    exosuit::SafetyLimiter::Arming a = t::arming(EXOSUIT_THRUSTER_GEOMETRY_LIVE);
    a.envelope.floor_barrier_single_fault_tolerant = looking;
    return a;
}

class Flight {
  public:
    explicit Flight(const exosuit::SafetyLimiter::Arming &a) : suit_(a) {}

    exosuit_safety_status fly(const exosuit_suit_state &s, int ticks, double lift_n = t::hover_n()) {
        exosuit_safety_status out{};
        for (int i = 0; i < ticks; ++i) {
            const exosuit_thrust_command c = t::command(++seq_, kUp * lift_n);
            now_ += t::kTickNs;
            out = suit_.evaluate(s, &c, now_);
        }
        return out;
    }

    [[nodiscard]] Suit &suit() noexcept { return suit_; }

    void stall(const exosuit_suit_state &s, int ticks) {
        for (int i = 0; i < ticks; ++i) {
            const exosuit_thrust_command c = t::command(++seq_, kUp * t::hover_n());
            (void)suit_.evaluate(s, &c, now_);
        }
    }

  private:
    Suit suit_;
    std::uint64_t seq_ = 0;
    std::uint64_t now_ = 0;
};

using History = std::function<void(Flight &)>;

// The fastest sink the barrier leaves alone at kHeightM on the tick after `before`, in the pose `swing`.
double allowed_sink(const exosuit::SafetyLimiter::Arming &a, const History &before, std::size_t swing, std::uint64_t out = 0) {
    constexpr int kHalvings = 20;
    double lo = 0.0;
    double hi = a.envelope.max_descent_rate_m_s;
    for (int k = 0; k < kHalvings; ++k) {
        const double sink = 0.5 * (lo + hi);
        Flight f(a);
        before(f);
        const auto now = f.fly(posed(swing, kHeightM, -sink, out), 1);
        const bool acts = has(now, EXOSUIT_LIMIT_FLOOR);
        check(acts == (now.braking_margin_m < 0.0) && now.mode == EXOSUIT_MODE_NOMINAL, "the margin is negative exactly when the barrier acts");
        (acts ? hi : lo) = sink;
    }
    return lo;
}

History held(std::size_t swing, int ticks = kSettleTicks, std::uint64_t out = 0) {
    return [=](Flight &f) { (void)f.fly(posed(swing, kHeightM, 0.0, out), ticks); };
}

// The arms swung back, long enough for the lift left to rise all the way. The boots' share settles a little higher after a
// swing than in a suit that never moved, so this, not a fresh suit, is what a rise ends at.
void swung_back(Flight &f) {
    held(kWeak)(f);
    held(kStrong, 3 * kSettleTicks)(f);
}

bool near(double a, double b) { return std::abs(a - b) <= kSameSpeed; }

// The one LP the barrier solves for each fault is the first of the authority's seven, for any mask and pose.
void the_lift_left_is_the_authoritys_own() {
    auto a = std::make_unique<exosuit::Allocator>(t::flight_config(), t::kControlDt);
    auto b = std::make_unique<exosuit::Allocator>(t::flight_config(), t::kControlDt);
    for (std::size_t i = 0; i < 200; ++i) {
        exosuit_authority_request q = t::authority_request(20.0, std::uint64_t{1} << (i % exosuit::kThrusterSlots));
        q.thrusters = t::swing_thrusters(i);
        const auto alone = a->zero_torque_lift(q);
        check(alone && std::abs(*alone - b->exact_authority(q).zero_torque.upper_n) <= 1e-6, "U_0 without that thruster");
    }
}

void it_falls_at_once_and_rises_slowly() {
    const auto a = live();
    const double strong = allowed_sink(a, held(kStrong), kStrong);
    const double weak = allowed_sink(a, held(kWeak), kWeak);
    check(strong > weak + 1.0, "less lift left, less sink allowed");
    check(near(allowed_sink(a, held(kStrong), kWeak), weak), "it falls on the tick the lift does");
    check(near(allowed_sink(a, held(kWeak), kStrong), weak), "one tick later it has hardly risen");
    const auto risen = [](Flight &f) { held(kWeak)(f); held(kStrong, kSettleTicks)(f); };
    check(near(allowed_sink(a, risen, kStrong), allowed_sink(a, swung_back, kStrong)), "217 N at 300 N/s: risen after 100 ticks");
    const auto rising = [](Flight &f) { held(kWeak)(f); held(kStrong, 36)(f); };
    const double halfway = allowed_sink(a, rising, kStrong);
    check(halfway > weak + 0.3 && halfway < strong - 0.3, "and halfway there after half of that");
}

void the_first_answer_is_taken_as_it_is() {
    const auto a = live();
    constexpr int kSpoolTicks = 30;    // too short to have risen from the weak pose's
    const auto after_reset = [](Flight &f) {
        held(kWeak)(f);
        f.suit().request_estop();
        held(kWeak, 1)(f);
        check(f.suit().reset_estop(posed(kStrong, kHeightM)), "a nominal suit resets");
        held(kStrong, kSpoolTicks)(f);
    };
    check(near(allowed_sink(a, after_reset, kStrong), allowed_sink(a, swung_back, kStrong)), "a reset forgets the weak pose");
}

void a_stalled_clock_raises_nothing() {
    const auto a = live();
    const auto stalled = [](Flight &f) { held(kWeak)(f); f.stall(posed(kStrong, kHeightM), 2 * kSettleTicks); };
    check(allowed_sink(a, stalled, kStrong) == allowed_sink(a, held(kWeak), kStrong), "no time, no rise");
}

void it_ends_with_the_fault() {
    const History faulted = [](Flight &f) { held(kStrong)(f); held(kStrong, kSettleTicks, 1U)(f); };
    check(allowed_sink(live(true), faulted, kStrong, 1U) == allowed_sink(live(false), faulted, kStrong, 1U),
          "a fault already masked is not paid for twice");
    check(allowed_sink(live(true), held(kStrong), kStrong) + 1.0 < allowed_sink(live(false), held(kStrong), kStrong),
          "off, a healthy suit brakes as late as it can");
}

// The room left for a 2 m/s sink on the tick after `before`, one boot out.
double room_with_a_boot_out(bool slow_release, const History &before, std::size_t swing) {
    Flight f(live(slow_release));
    held(kStrong)(f);
    before(f);
    return f.fly(posed(swing, kHeightM, -2.0, 1U), 1).braking_margin_m;
}

// The lift a faulted suit really has swings with its arms as well, and is counted on in the same way.
void a_real_fault_is_counted_on_no_faster() {
    const History weak = held(kWeak, kSettleTicks, 1U);
    const History back = [](Flight &f) { held(kWeak, kSettleTicks, 1U)(f); held(kStrong, 3 * kSettleTicks, 1U)(f); };
    const double at_weak = room_with_a_boot_out(true, weak, kWeak);
    const double just_back = room_with_a_boot_out(true, weak, kStrong);
    const double long_back = room_with_a_boot_out(true, back, kStrong);
    check(just_back < at_weak + 0.05 && long_back > just_back + 0.2, "it rises slowly after a fault");
    check(room_with_a_boot_out(false, weak, kStrong) > just_back + 0.2, "with the setting off, the live lift at once");
    const History strong = held(kStrong, kSettleTicks, 1U);
    check(room_with_a_boot_out(true, strong, kWeak) < room_with_a_boot_out(true, strong, kStrong) - 0.2, "and falls at once");
}

// Either boot, not one of them: the suit leaning on one side is the mirror of it leaning on the other.
void either_side_is_looked_at() {
    const auto leaning = [](double shift_m) {
        exosuit_suit_state s = posed(kStrong, kHeightM);
        for (std::size_t i = 0; i < exosuit::kThrusterSlots; ++i) {
            slot_state(s.thrusters, i).lever_m.x += shift_m;
        }
        return s;
    };
    const auto margin = [&](double shift_m) {
        Flight f(live());
        (void)f.fly(leaning(shift_m), kSettleTicks);
        exosuit_suit_state s = leaning(shift_m);
        s.velocity_mps.y = -4.0;
        return f.fly(s, 1).braking_margin_m;
    };
    constexpr double kLeanM = 0.03;
    const double left = margin(kLeanM);
    const double right = margin(-kLeanM);
    check(std::abs(left - right) < 0.01 && left < margin(0.0) - 0.02, "off centre to either side, less room, and alike");
}

void it_keeps_the_braking_margin() {
    auto wary = live();
    wary.envelope.brake_authority_fraction = 0.6;
    check(allowed_sink(wary, held(kStrong), kStrong) + 0.2 < allowed_sink(live(), held(kStrong), kStrong),
          "after a fault too, only brake_authority_fraction of the braking is planned with");
}

void the_time_to_notice_is_in_the_plan() {
    auto slower = live();
    slower.envelope.thruster_fault_window_s *= 3.0;
    check(allowed_sink(slower, held(kStrong), kStrong) + 0.2 < allowed_sink(live(), held(kStrong), kStrong),
          "a fault noticed later is braked for sooner");
}

// The ceiling is untouched: a climb into it is flown to the last bit as without the setting.
void the_ceiling_never_reads_it() {
    Flight on(live(true));
    Flight off(live(false));
    double altitude = t::envelope().max_altitude_m - 30.0;
    double climb = 1.0;
    (void)on.fly(posed(kStrong, altitude), kSettleTicks);
    (void)off.fly(posed(kStrong, altitude), kSettleTicks);
    bool same = true;
    bool braked = false;
    for (int i = 0; i < 1000 && climb > 0.0; ++i) {
        const auto s = posed(kStrong, altitude, climb);
        const auto a = on.fly(s, 1, 1900.0);
        const auto b = off.fly(s, 1, 1900.0);
        same = same && exosuit::norm(a.thrust_n - b.thrust_n) == 0.0 && a.braking_margin_m == b.braking_margin_m;
        braked = braked || has(a, EXOSUIT_LIMIT_CEILING);
        climb += ((a.thrust_n.y / t::vehicle().mass_kg) - t::vehicle().gravity_m_s2) * t::kControlDt;
        altitude += climb * t::kControlDt;
    }
    check(same && braked, "the same climb, braked by the ceiling");
}

// However little lift a fault would leave, the suit still comes down: touchdown speed is always allowed.
void it_never_stops_a_descent() {
    auto heavy = live();
    heavy.vehicle.mass_kg = 119.0;    // 1167 N against 1181 N left
    const double sink = 0.99 * heavy.envelope.max_touchdown_speed_m_s;
    Flight f(heavy);
    const auto out = f.fly(posed(kWeak, 1.0, -sink), kSettleTicks, 119.0 * t::vehicle().gravity_m_s2);
    check(out.thruster_fault_mask == 0U && !has(out, EXOSUIT_LIMIT_FLOOR) && out.braking_margin_m > 0.0,
          "sinking at touchdown speed is left alone");
}

}  // namespace

int main() {
    try {
        the_lift_left_is_the_authoritys_own();
        it_falls_at_once_and_rises_slowly();
        the_first_answer_is_taken_as_it_is();
        a_stalled_clock_raises_nothing();
        it_ends_with_the_fault();
        a_real_fault_is_counted_on_no_faster();
        either_side_is_looked_at();
        it_keeps_the_braking_margin();
        the_time_to_notice_is_in_the_plan();
        the_ceiling_never_reads_it();
        it_never_stops_a_descent();
    } catch (const std::exception &error) {
        check(false, error.what());
    }
    return exosuit::test::finish("fault_floor_test");
}
