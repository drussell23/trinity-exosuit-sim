// allocator_fuzz.cpp -- arbitrary requests against the allocator's guarantees
// (docs/specs/step2_allocator.md §7). Each step reads a request -- thrusters near N-120's or
// raw doubles, actual and previous setpoints, demand, attitude, mask -- and checks:
//   - every setpoint is finite, its thrust never negative, its direction a unit vector or zero;
//   - a masked or unhealthy slot is zero thrust with its held direction (lock 3);
//   - INVALID_INPUT: each slot is its previous setpoint exactly, or zero thrust (§6);
//   - once a stage completed, every healthy setpoint -- zero thrust included -- passes the limiter's own exact
//     verification (verification.hpp: true cone, T_min, T_max, lock 1's slew box about the actual thrust);
//   - the lift limit (step5 §11): where the rows without it have a point and every nozzle starts inside its true cone,
//     the rows with it do too, and the lift is at or under what reachable_lift_limit_n allows;
//   - authority: finite, never below zero by more than C5's error bound, zero unless every target
//     is feasible;
//   - the certified deadband (step4 §4): through drift steps (levers and axes moved a little, served, refreshed or
//     forced), with rho_low, the LPs per tick, the trigger and the lead read from the input, every interval lies
//     inside the exact one at the same pose (a fresh allocator's exact_authority) within C5's bound, and the
//     deadband reported is finite, never negative, and 0 on a forced solve;
//   - a second allocator fed the same steps gives the same bytes (lock 4).
// Any broken guarantee aborts, and libFuzzer keeps the input.
#include "byte_reader.hpp"

#include "../tests/allocator_fixture.hpp"

#include "exosuit/allocation_geometry.hpp"
#include "exosuit/allocator.hpp"
#include "exosuit/envelope.hpp"
#include "exosuit/verification.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <numbers>
#include <span>

namespace {

using exosuit::fuzz::ByteReader;
constexpr double kRelative = 1e-7;  // solver rounding allowance, relative to T_max (verification_tolerance)
constexpr double kPathTolerance = 1e-6;  // warm against cold, relative to T_max: two solves' rounding through the pins
constexpr double kDt = exosuit::test::kControlDt;
using exosuit::test::kRestCom;

void require(bool held) {
    if (!held) {
        std::abort();
    }
}

// A fraction in [0, 1] from one byte.
double fraction(ByteReader &in) { return static_cast<double>(in.take<std::uint8_t>()) / 255.0; }

// The suit's flight-control settings, the same ones the native tests use.
exosuit_flight_control_config config() { return exosuit::test::flight_config(); }

constexpr double kDriftLeverM = 2e-3;     // a drift step moves each lever up to this per axis
constexpr double kDriftAxisRad = 0.03;    // and turns each axis up to this: inside delta_a and past it
constexpr std::size_t kDriftSteps = 3;

// The deadband's settings within their envelope rules (envelope.cpp): rho_low in [0, rho], LPs per tick 1..14, the
// trigger in (0, 1), the lead in [0, 3] ticks.
exosuit_flight_control_config deadband_config(ByteReader &in) {
    exosuit_flight_control_config c = config();
    const double rho = std::min(c.authority_deadband_torque_nm, c.authority_deadband_faulted_torque_nm);
    c.authority_deadband_low_torque_nm = rho * fraction(in);
    c.authority_refresh_lps_per_tick = 1 + (in.take<std::uint8_t>() % exosuit::kAuthorityLps);
    c.authority_refresh_trigger_fraction = 0.05 + (0.9 * fraction(in));
    c.authority_refresh_lead_ticks = 3.0 * fraction(in);
    return c;
}

exosuit::Vec3 unit_from(ByteReader &in, double spread) {
    const double polar = spread * fraction(in);
    const double azimuth = 2.0 * std::numbers::pi * fraction(in);
    return {.x = std::sin(polar) * std::cos(azimuth), .y = std::cos(polar), .z = std::sin(polar) * std::sin(azimuth)};
}

// N-120's thruster in slot i, its lever, axis and rating moved by the input; or raw doubles.
exosuit_thruster_state thruster(ByteReader &in, std::size_t i) {
    const bool boot = i < 2;
    const double side = i % 2 == 0 ? 1.0 : -1.0;
    exosuit_thruster_state t{
        .lever_m = {.x = (boot ? 0.18 : 0.33) * side, .y = (boot ? 0.02 : 0.867) - kRestCom, .z = 0.0},
        .neutral_axis = unit_from(in, 0.6), .cone_half_angle_rad = boot ? 0.2618 : 0.4363,
        .max_thrust_n = (boot ? 750.0 : 350.0) * (0.2 + fraction(in)), .min_thrust_n = 0.0,
        .max_thrust_slew_n_per_s = boot ? 3000.0 : 2000.0, .gimbal_rate_rad_s = boot ? 3.0 : 4.0,
        .time_constant_s = 0.05, .measured_thrust_n = exosuit::kZero, .healthy = (in.take<std::uint8_t>() & 7U) != 0U};
    t.lever_m.z = 0.4 * (fraction(in) - 0.5);
    t.min_thrust_n = (in.take<std::uint8_t>() & 3U) == 0U ? 0.2 * t.max_thrust_n * fraction(in) : 0.0;
    if ((in.take<std::uint8_t>() & 31U) == 0U) {
        t.max_thrust_n = in.take<double>();
        t.lever_m = {.x = in.take<double>(), .y = in.take<double>(), .z = in.take<double>()};
    }
    return t;
}

exosuit_thruster_setpoint setpoint(ByteReader &in, const exosuit_thruster_state &t) {
    const auto pick = in.take<std::uint8_t>();
    if ((pick & 31U) == 0U) {
        return {.thrust_n = in.take<double>(), .direction = {.x = in.take<double>(), .y = 1.0, .z = 0.0}};
    }
    if ((pick & 7U) == 1U) {  // a degenerate corner: the cone's apex, where every facet meets (step4 §5.4)
        return {.thrust_n = 0.0, .direction = unit_from(in, 0.7)};
    }
    const exosuit::Vec3 d = unit_from(in, 0.7);
    return {.thrust_n = std::isfinite(t.max_thrust_n) ? t.max_thrust_n * fraction(in) : 0.0, .direction = d};
}

exosuit_allocation_request request(ByteReader &in) {
    exosuit_allocation_request r{};
    for (std::size_t i = 0; i < exosuit::kThrusterSlots; ++i) {
        exosuit_thruster_state &t = exosuit::slot_state(r.thrusters, i);
        t = thruster(in, i);
        exosuit::slot_setpoint(r.actual, i) = setpoint(in, t);
        exosuit::slot_setpoint(r.previous, i) = setpoint(in, t);
    }
    r.force_n = {.x = 400.0 * (fraction(in) - 0.5), .y = 2400.0 * fraction(in), .z = 400.0 * (fraction(in) - 0.5)};
    r.torque_nm = {.x = 200.0 * (fraction(in) - 0.5), .y = 200.0 * (fraction(in) - 0.5),
                   .z = 200.0 * (fraction(in) - 0.5)};
    const exosuit::Vec3 up = unit_from(in, 0.5);
    r.up = (in.take<std::uint8_t>() & 7U) == 0U ? up * -1.0 : up;  // inverted: slots driven to their apex
    r.attitude = {.w = 1.0, .x = 0.0, .y = 0.0, .z = 0.0};
    r.dt_s = (in.take<std::uint8_t>() & 63U) == 0U ? in.take<double>() : kDt;
    r.mask = in.take<std::uint8_t>() & 0x1FU;
    const auto limit = in.take<std::uint8_t>();
    r.lift_limited = (limit & 1U) != 0U;
    r.lift_limit_n = limit == 0xFEU ? in.take<double>() : 1000.0 * fraction(in);
    return r;
}

void check_setpoints(const exosuit_allocation_request &r, const exosuit_allocation_result &out) {
    const bool invalid = (out.flags_mask & (std::uint64_t{1} << EXOSUIT_ALLOCATION_FLAG_INVALID_INPUT)) != 0U;
    const std::uint64_t mask = exosuit::effective_mask(r.thrusters, r.mask);
    for (std::size_t i = 0; i < exosuit::kThrusterSlots; ++i) {
        const exosuit_thruster_setpoint &s = exosuit::slot_setpoint(out.setpoints, i);
        require(std::isfinite(s.thrust_n) && s.thrust_n >= 0.0 && exosuit::finite(s.direction));
        // Every output, solved or kept: never more than the slot's T_max (a kept setpoint was checked so).
        require(s.thrust_n == 0.0 || s.thrust_n <= exosuit::slot_state(r.thrusters, i).max_thrust_n * (1.0 + kRelative));
        require(exosuit::norm(s.direction) == 0.0 || exosuit::unit(s.direction));
        const bool masked = (mask & (std::uint64_t{1} << i)) != 0U;
        const exosuit_thruster_setpoint &previous = exosuit::slot_setpoint(r.previous, i);
        const bool kept = std::memcmp(&s, &previous, sizeof s) == 0;
        require(!masked || s.thrust_n == 0.0);
        require(!invalid || s.thrust_n == 0.0 || kept);
        if (!invalid && !masked && out.stages_completed > 0) {
            require(exosuit::setpoint_within_limits(exosuit::slot_state(r.thrusters, i), exosuit::slot_setpoint(r.actual, i),
                                                    s, exosuit::verify_limits(config(), kDt)));
        }
    }
}

// Every healthy nozzle inside its true cone, a real thruster's size, and able to be told its T_min this tick.
bool plausible(const exosuit_allocation_request &r) {
    constexpr double kLargestN = 1e4;
    const std::uint64_t mask = exosuit::effective_mask(r.thrusters, r.mask);
    for (std::size_t i = 0; i < exosuit::kThrusterSlots; ++i) {
        const exosuit_thruster_state &t = exosuit::slot_state(r.thrusters, i);
        const exosuit_thruster_setpoint &a = exosuit::slot_setpoint(r.actual, i);
        const bool inside = exosuit::dot(t.neutral_axis, a.direction) >= std::cos(t.cone_half_angle_rad);
        const bool real = inside && t.max_thrust_n <= kLargestN && t.min_thrust_n <= a.thrust_n;
        if ((mask & (std::uint64_t{1} << i)) == 0U && !real) {
            return false;
        }
    }
    return true;
}

void check_lift_limit(exosuit_allocation_request r) {
    constexpr std::uint64_t kNothing = (std::uint64_t{1} << EXOSUIT_ALLOCATION_FLAG_CAPPED) |
                                       (std::uint64_t{1} << EXOSUIT_ALLOCATION_FLAG_INFEASIBLE) |
                                       (std::uint64_t{1} << EXOSUIT_ALLOCATION_FLAG_INVALID_INPUT);
    auto fresh = std::make_unique<exosuit::Allocator>(config(), kDt);
    r.lift_limited = false;
    if (!plausible(r) || (fresh->allocate(r).flags_mask & kNothing) != 0U) {
        return;
    }
    r.lift_limited = true;
    const exosuit_allocation_result out = fresh->allocate(r);
    require((out.flags_mask & kNothing) == 0U);
    const exosuit::AllocationSettings s = exosuit::settings_from(config(), kDt);
    exosuit::Plant plant{};
    exosuit::build_plant(r, s, plant);
    // A force written as zero thrust (direction_epsilon_n) may have been pushing down.
    const double room = (static_cast<double>(plant.count) * s.direction_epsilon_n) + (kPathTolerance * plant.force_scale);
    require(exosuit::dot(plant.up, out.force_n) <= exosuit::reachable_lift_limit_n(plant, s, r.lift_limit_n) + room);
}

// The stage 1 anchor (step4_palm_push.md §2): whatever the levers and the mask, the same wrench as the last setpoints
// to rounding, finite, nothing longer than them, and the same bits on a repeat.
void check_anchor(const exosuit_allocation_request &r, const exosuit_allocation_result &out) {
    if ((out.flags_mask & (std::uint64_t{1} << EXOSUIT_ALLOCATION_FLAG_INVALID_INPUT)) != 0U) {
        return;
    }
    const exosuit::AllocationSettings s = exosuit::settings_from(config(), kDt);
    exosuit::Plant plant{};
    exosuit::build_plant(r, s, plant);
    const std::size_t vars = 3 * plant.count;
    const exosuit::QpVector x = exosuit::previous_vars(plant);
    const exosuit::QpVector anchor = exosuit::without_null_space(plant, x, s.null_space_share);
    const exosuit::QpVector again = exosuit::without_null_space(plant, x, s.null_space_share);
    require(std::memcmp(&anchor, &again, sizeof anchor) == 0);
    const exosuit::Wrench was = exosuit::wrench_of(plant, x);
    const exosuit::Wrench is = exosuit::wrench_of(plant, anchor);
    const double scale = 10.0 * exosuit::kUnitTolerance * (plant.force_scale + plant.torque_scale);
    require(exosuit::norm(is.force - was.force) <= scale && exosuit::norm(is.torque - was.torque) <= scale);
    require(exosuit::row_dot(anchor, anchor, vars) <= exosuit::row_dot(x, x, vars) * (1.0 + kRelative));
}

bool same(const exosuit_vertical_interval &a, const exosuit_vertical_interval &b) {
    return std::memcmp(&a.lower_n, &b.lower_n, sizeof a.lower_n) == 0 &&
           std::memcmp(&a.upper_n, &b.upper_n, sizeof a.upper_n) == 0 && a.feasible == b.feasible;
}

// Field by field: VerticalInterval's bool leaves padding a byte compare would read.
bool same(const exosuit_authority_result &a, const exosuit_authority_result &b) {
    return same(a.zero_torque, b.zero_torque) && same(a.roll_pos, b.roll_pos) && same(a.roll_neg, b.roll_neg) &&
           same(a.pitch_pos, b.pitch_pos) && same(a.pitch_neg, b.pitch_neg) && same(a.yaw_pos, b.yaw_pos) &&
           same(a.yaw_neg, b.yaw_neg) &&
           std::memcmp(&a.vertical_authority_n, &b.vertical_authority_n, sizeof(double)) == 0 &&
           std::memcmp(&a.min_holdable_n, &b.min_holdable_n, sizeof(double)) == 0 && a.flags_mask == b.flags_mask &&
           a.iterations == b.iterations && std::memcmp(&a.deadband_used_nm, &b.deadband_used_nm, sizeof(double)) == 0;
}

// One optimum per stage, whatever the path (step4 §5.4): an allocator warm from earlier steps and a cold one agree,
// when both completed every stage uncapped, within the solver's rounding allowance.
void check_warm_matches_cold(const exosuit_allocation_request &r, const exosuit_allocation_result &warm) {
    const std::uint64_t capped = std::uint64_t{1} << EXOSUIT_ALLOCATION_FLAG_CAPPED;
    auto fresh = std::make_unique<exosuit::Allocator>(config(), kDt);
    const exosuit_allocation_result cold = fresh->allocate(r);
    if ((warm.flags_mask & capped) != 0U || (cold.flags_mask & capped) != 0U || warm.stages_completed != 3 ||
        cold.stages_completed != 3) {
        return;
    }
    const std::uint64_t mask = exosuit::effective_mask(r.thrusters, r.mask);
    for (std::size_t i = 0; i < exosuit::kThrusterSlots; ++i) {
        if ((mask & (std::uint64_t{1} << i)) != 0U) {
            continue;  // masked: zero thrust either way (check_setpoints)
        }
        const exosuit_thruster_setpoint &w = exosuit::slot_setpoint(warm.setpoints, i);
        const exosuit_thruster_setpoint &c = exosuit::slot_setpoint(cold.setpoints, i);
        const double scale = exosuit::slot_state(r.thrusters, i).max_thrust_n;
        require(exosuit::norm((w.direction * w.thrust_n) - (c.direction * c.thrust_n)) <= kPathTolerance * scale);
    }
}

// C5: the regularized LP lies at most (eps / 2) max|u|^2 * |c'| below the LP; the cap keeps each healthy
// |u_i| <= 1, so max|u|^2 is the healthy count (4 at most), and |c'| <= F_s.
double c5_bound(const exosuit_authority_request &q) {
    const std::uint64_t mask = exosuit::effective_mask(q.thrusters, q.mask);
    double healthy = 0.0;
    double force_sq = 0.0;
    for (std::size_t i = 0; i < exosuit::kThrusterSlots; ++i) {
        const exosuit_thruster_state &t = exosuit::slot_state(q.thrusters, i);
        if ((mask & (std::uint64_t{1} << i)) == 0U) {
            healthy += 1.0;
            force_sq += t.max_thrust_n * t.max_thrust_n;
        }
    }
    return 0.5 * config().authority_regularization * healthy * std::sqrt(force_sq) * (1.0 + kRelative);
}

// A drift step: each lever moved and each axis turned a little, as a moving limb would between two ticks.
exosuit_authority_request drifted(ByteReader &in, exosuit_authority_request q) {
    for (std::size_t i = 0; i < exosuit::kThrusterSlots; ++i) {
        exosuit_thruster_state &t = exosuit::slot_state(q.thrusters, i);
        const exosuit::Vec3 step{.x = fraction(in) - 0.5, .y = fraction(in) - 0.5, .z = fraction(in) - 0.5};
        t.lever_m = t.lever_m + (step * (2.0 * kDriftLeverM));
        const exosuit::Vec3 side = exosuit::cross(t.neutral_axis, unit_from(in, std::numbers::pi));
        const double angle = kDriftAxisRad * fraction(in);
        const double length = exosuit::norm(side);
        if (length > 0.0) {
            const exosuit::Vec3 turned = (t.neutral_axis * std::cos(angle)) + (side * (std::sin(angle) / length));
            t.neutral_axis = turned * (1.0 / exosuit::norm(turned));
        }
    }
    return q;
}

// Served, refreshed or forced, the interval lies inside the exact one at this pose (step4 §4.1).
void check_inside_exact(const exosuit_flight_control_config &c, const exosuit_authority_request &q,
                        const exosuit_authority_result &a) {
    const std::uint64_t skip = (std::uint64_t{1} << EXOSUIT_ALLOCATION_FLAG_INVALID_INPUT) |
                               (std::uint64_t{1} << EXOSUIT_ALLOCATION_FLAG_CAPPED);
    const bool forced = (a.flags_mask & (std::uint64_t{1} << EXOSUIT_ALLOCATION_FLAG_AUTHORITY_FORCED)) != 0U;
    require(std::isfinite(a.deadband_used_nm) && a.deadband_used_nm >= 0.0 && (!forced || a.deadband_used_nm == 0.0));
    auto fresh = std::make_unique<exosuit::Allocator>(c, kDt);
    const exosuit_authority_result e = fresh->exact_authority(q);
    if (((a.flags_mask | e.flags_mask) & skip) != 0U) {
        return;
    }
    const double bound = c5_bound(q);
    require(a.vertical_authority_n <= e.vertical_authority_n + bound);
    require(a.vertical_authority_n <= bound || a.min_holdable_n >= e.min_holdable_n - bound);
}

void check_authority(const exosuit_authority_request &q, const exosuit_authority_result &a) {
    if ((a.flags_mask & (std::uint64_t{1} << EXOSUIT_ALLOCATION_FLAG_INVALID_INPUT)) != 0U) {
        require(a.vertical_authority_n == 0.0 && a.min_holdable_n == 0.0 && !a.zero_torque.feasible);
        return;
    }
    const double bound = c5_bound(q);
    require(std::isfinite(a.vertical_authority_n) && a.vertical_authority_n >= -bound);
    require(!a.zero_torque.feasible || a.zero_torque.upper_n >= a.zero_torque.lower_n - (2.0 * bound));
    require(std::isfinite(a.min_holdable_n));
    require(a.zero_torque.feasible || a.vertical_authority_n == 0.0);
}

}  // namespace

extern "C" int LLVMFuzzerTestOneInput(const std::uint8_t *data, std::size_t size) {
    ByteReader in(std::span<const std::uint8_t>(data, size));
    const exosuit_flight_control_config c = deadband_config(in);
    auto a = std::make_unique<exosuit::Allocator>(c, kDt);
    auto b = std::make_unique<exosuit::Allocator>(c, kDt);
    for (int step = 0; step < 4 && !in.empty(); ++step) {
        const exosuit_allocation_request r = request(in);
        const exosuit_allocation_result ra = a->allocate(r);
        const exosuit_allocation_result rb = b->allocate(r);
        require(std::memcmp(&ra, &rb, sizeof ra) == 0);
        check_setpoints(r, ra);
        check_anchor(r, ra);
        check_warm_matches_cold(r, ra);
        check_lift_limit(r);
        // The authority is solved upright (the limiter's authority request): an inverted allocation's up is turned back.
        const exosuit::Vec3 upright = exosuit::dot(r.up, exosuit::kUp) < 0.0 ? r.up * -1.0 : r.up;
        exosuit_authority_request q{.thrusters = r.thrusters, .attitude = r.attitude, .up = upright,
                                    .moment_reserve_nm = 100.0 * fraction(in), .mask = r.mask};
        for (std::size_t drift = 0; drift <= kDriftSteps; ++drift) {
            const exosuit_authority_result qa = a->authority(q);
            require(same(qa, b->authority(q)));
            check_authority(q, qa);
            check_inside_exact(c, q, qa);
            q = drifted(in, q);
        }
    }
    return 0;
}
