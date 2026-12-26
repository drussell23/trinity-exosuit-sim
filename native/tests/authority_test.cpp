// authority_test.cpp -- the certified authority deadband (step4_mujoco_flight.md §4): the low-thrust reserve check's
// corners against a dense scan, inclusion in the exact interval through the swing (rho_low = rho_high and split),
// the refresh and its deadline trigger, the swing's turnaround, a fault in the middle of a refresh, and replay.
#include "allocator_fixture.hpp"
#include "check.hpp"
#include "workload.hpp"

#include "exosuit/allocation_geometry.hpp"
#include "exosuit/allocator.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>

namespace {

using exosuit::test::check;
namespace t = exosuit::test;
using Targets = std::array<exosuit_vertical_interval, exosuit::kAuthorityTargets - 1>;

constexpr std::size_t kSwingTicks = 400;  // two periods of the 0.5 Hz swing
constexpr double kInclusionTolN = 0.05;   // the exact LP's own tolerance on its bounds

constexpr std::uint64_t flag(std::uint64_t f) noexcept { return std::uint64_t{1} << f; }
constexpr std::uint64_t kForced = flag(EXOSUIT_ALLOCATION_FLAG_AUTHORITY_FORCED);
constexpr std::uint64_t kRefreshed = flag(EXOSUIT_ALLOCATION_FLAG_AUTHORITY_REFRESHED);

Targets targets(double lower_n, double upper_n) noexcept {
    Targets out{};
    for (std::size_t s = 0; s < out.size(); ++s) {
        const double skew = 10.0 * static_cast<double>(s);  // each target its own interval
        out[s] = {.lower_n = lower_n + skew, .upper_n = upper_n - skew, .feasible = true};
    }
    return out;
}

// The spent share by brute force: need over reserve on a dense grid of lifts.
double scanned_share(const Targets &iv, double low_n, double high_n, exosuit::LeverSpend spent, double lo, double hi) {
    constexpr std::size_t kSteps = 20000;
    double share = 0.0;
    for (std::size_t k = 0; k <= kSteps; ++k) {
        const double f = low_n + ((high_n - low_n) * static_cast<double>(k) / static_cast<double>(kSteps));
        const double bound = std::isfinite(spent.low_slope) ? exosuit::kSqrt3 * spent.low_slope * f : spent.eps_high_nm;
        const double need = std::min(spent.eps_high_nm, bound);
        for (const exosuit_vertical_interval &v : iv) {
            share = std::max(share, need / exosuit::reserve_at(v, f, lo, hi));
        }
    }
    return share;
}

void check_against_scan(const char *what, const Targets &iv, double low_n, double high_n, exosuit::LeverSpend spent,
                        double lo, double hi) {
    const double share = exosuit::reserve_share(iv, low_n, high_n, spent, lo, hi);
    const double scanned = scanned_share(iv, low_n, high_n, spent, lo, hi);
    // Sound: no lift on the grid needs more. Tight: the grid's step (0.09 N of ~2000) misses the exact maximum by
    // at most its slope times half a step.
    check(scanned <= share * (1.0 + 1e-12) && share <= scanned * (1.0 + 1e-4), what);
}

// The four corners of the three-point check, split (rho_low 8 < rho_high 15) and not.
void test_reserve_share_corners() {
    const Targets iv = targets(200.0, 2100.0);
    for (const double lo : {8.0, 15.0}) {
        check_against_scan("a crossing inside (L_rob, A_v,rob)", iv, 280.0, 2100.0, {.eps_high_nm = 6.0, .low_slope = 0.004}, lo, 15.0);
        check_against_scan("the crossing below L_rob: clamped", iv, 280.0, 2100.0, {.eps_high_nm = 0.5, .low_slope = 0.004}, lo, 15.0);
        check_against_scan("the crossing above A_v,rob: clamped", iv, 280.0, 2100.0, {.eps_high_nm = 30.0, .low_slope = 0.004}, lo, 15.0);
    }
    const double inf = std::numeric_limits<double>::infinity();
    check_against_scan("a cone at the horizontal (c_i <= 0): eps_high alone", iv, 280.0, 2100.0,
                       {.eps_high_nm = 6.0, .low_slope = inf}, 8.0, 15.0);
    check(exosuit::reserve_share(iv, 280.0, 2100.0, {.eps_high_nm = 0.0, .low_slope = inf}, 8.0, 15.0) == 0.0,
          "no lever moved: nothing spent");
    check(exosuit::reserve_share(iv, 280.0, 2100.0, {.eps_high_nm = 6.0, .low_slope = 0.0}, 8.0, 15.0) == 0.0,
          "no low-thrust slope (alpha 0): nothing spent at any lift");
    const exosuit_vertical_interval point{.lower_n = 900.0, .upper_n = 900.0, .feasible = true};
    check(exosuit::reserve_at(point, 900.0, 8.0, 15.0) == 8.0 && exosuit::reserve_at(point, 2000.0, 8.0, 15.0) == 8.0,
          "a point interval (U_s <= L_s) holds rho_low");
    Targets points = iv;
    points[2] = point;
    check_against_scan("a point interval among the targets", points, 280.0, 2100.0, {.eps_high_nm = 6.0, .low_slope = 0.004}, 8.0, 15.0);
}

exosuit_flight_control_config split_config(double rho_low) noexcept {
    exosuit_flight_control_config c = t::flight_config();
    c.authority_deadband_low_torque_nm = rho_low;
    return c;
}

bool inside(const exosuit_authority_result &r, const exosuit_authority_result &e) noexcept {
    return r.vertical_authority_n <= e.vertical_authority_n + kInclusionTolN &&
           r.min_holdable_n >= e.min_holdable_n - kInclusionTolN;
}

struct SwingCounts {
    std::size_t outside = 0;
    std::size_t forced = 0;
    std::size_t refreshed = 0;
};

// The swing from tick 0 through one allocator; from `first` on, each served interval is checked against the exact
// one at the same pose and counted.
SwingCounts fly_swing(const exosuit_flight_control_config &c, std::size_t first, std::size_t ticks) {
    auto a = std::make_unique<exosuit::Allocator>(c, t::kControlDt);
    auto exact = std::make_unique<exosuit::Allocator>(c, t::kControlDt);
    a->prime(t::authority_request(20.0));
    SwingCounts n{};
    for (std::size_t i = 0; i < first + ticks; ++i) {
        exosuit_authority_request q = t::authority_request(20.0);
        q.thrusters = t::swing_thrusters(i);
        const exosuit_authority_result r = a->authority(q);
        if (i < first) {
            continue;
        }
        n.outside += inside(r, exact->exact_authority(q)) ? 0U : 1U;
        n.forced += (r.flags_mask & kForced) != 0U ? 1U : 0U;
        n.refreshed += (r.flags_mask & kRefreshed) != 0U ? 1U : 0U;
    }
    return n;
}

void test_inclusion_through_the_swing() {
    const SwingCounts same = fly_swing(t::flight_config(), 0, kSwingTicks);
    check(same.outside == 0, "rho_low = rho_high: every served interval inside the exact one");
    const SwingCounts split = fly_swing(split_config(8.0), 0, kSwingTicks);
    check(split.outside == 0, "rho_low 8 < rho_high 15: every served interval inside the exact one");
}

// step4 §4.2: certificates refreshed ahead of expiry, never a forced solve on the healthy swing; with the share
// trigger out of reach (0.99) the deadline alone starts them in time.
void test_refresh_and_deadline_trigger() {
    const SwingCounts n = fly_swing(t::flight_config(), 0, kSwingTicks);
    check(n.refreshed > 0 && n.forced == 0, "the swing: refreshed in time, nothing forced");
    exosuit_flight_control_config deadline = t::flight_config();
    deadline.authority_refresh_trigger_fraction = 0.99;
    const SwingCounts d = fly_swing(deadline, 0, kSwingTicks);
    check(d.refreshed > 0 && d.forced == 0 && d.outside == 0, "the deadline trigger alone: refreshed in time");
}

// The arms reverse at the swing's ends (ticks 50 and 150 of each 200): the extrapolated anchor overshoots there;
// the refresh lands or restarts from the live pose, never serves outside the exact interval, never forces.
void test_turnaround() {
    for (const std::size_t end : {std::size_t{50}, std::size_t{150}}) {
        const SwingCounts n = fly_swing(t::flight_config(), end - 20, 40);
        check(n.outside == 0 && n.forced == 0, "through a turnaround: inside, nothing forced");
    }
}

struct MidRefresh {
    std::unique_ptr<exosuit::Allocator> a;
    std::size_t tick = 0;
};

// Flies the swing until a tick that runs refresh LPs without a forced solve: a refresh is under way.
MidRefresh into_a_refresh() {
    MidRefresh m{.a = std::make_unique<exosuit::Allocator>(t::flight_config(), t::kControlDt)};
    m.a->prime(t::authority_request(20.0));
    for (; m.tick < kSwingTicks; ++m.tick) {
        exosuit_authority_request q = t::authority_request(20.0);
        q.thrusters = t::swing_thrusters(m.tick);
        const exosuit_authority_result r = m.a->authority(q);
        if (r.iterations > 0 && (r.flags_mask & (kForced | kRefreshed)) == 0U) {
            break;
        }
    }
    return m;
}

void test_fault_in_the_middle_of_a_refresh() {
    MidRefresh m = into_a_refresh();
    check(m.tick < kSwingTicks, "a refresh started on the swing");
    auto exact = std::make_unique<exosuit::Allocator>(t::flight_config(), t::kControlDt);
    exosuit_authority_request q = t::authority_request(20.0, 1);
    q.thrusters = t::swing_thrusters(++m.tick);
    const exosuit_authority_result faulted = m.a->authority(q);
    check((faulted.flags_mask & kRefreshed) == 0U && inside(faulted, exact->exact_authority(q)),
          "boot_l fails mid-refresh: the refresh aborted, the new mask's interval inside the exact one");
    q = t::authority_request(20.0);
    q.thrusters = t::swing_thrusters(++m.tick);
    const exosuit_authority_result back = m.a->authority(q);
    check((back.flags_mask & kRefreshed) == 0U && inside(back, exact->exact_authority(q)),
          "the fault clears: no stale refresh lands, served inside the exact interval");
}

bool same_bits(double a, double b) noexcept { return std::bit_cast<std::uint64_t>(a) == std::bit_cast<std::uint64_t>(b); }

bool same(const exosuit_authority_result &a, const exosuit_authority_result &b) noexcept {
    return same_bits(a.vertical_authority_n, b.vertical_authority_n) && same_bits(a.min_holdable_n, b.min_holdable_n) &&
           same_bits(a.deadband_used_nm, b.deadband_used_nm) && a.flags_mask == b.flags_mask &&
           a.iterations == b.iterations;
}

// The swing with the fault cycle, through refreshes, aborts and forced solves: the same bits on replay.
void test_replay_through_refreshes() {
    auto a = std::make_unique<exosuit::Allocator>(t::flight_config(), t::kControlDt);
    auto b = std::make_unique<exosuit::Allocator>(t::flight_config(), t::kControlDt);
    constexpr std::array<std::uint64_t, 4> kMasks{0, 1, 0, 4};
    bool identical = true;
    std::size_t refreshed = 0;
    for (std::size_t i = 0; i < 2 * kSwingTicks; ++i) {
        exosuit_authority_request q = t::authority_request(20.0, kMasks[(i / t::kFaultPeriod) % kMasks.size()]);
        q.thrusters = t::swing_thrusters(i);
        const exosuit_authority_result ra = a->authority(q);
        identical = identical && same(ra, b->authority(q));
        refreshed += (ra.flags_mask & kRefreshed) != 0U ? 1U : 0U;
    }
    check(identical && refreshed > 0, "refreshes, aborts and forced solves replay bit-identically");
}

}  // namespace

int main() {
    test_reserve_share_corners();
    test_inclusion_through_the_swing();
    test_refresh_and_deadline_trigger();
    test_turnaround();
    test_fault_in_the_middle_of_a_refresh();
    test_replay_through_refreshes();
    return exosuit::test::finish("authority_test");
}
