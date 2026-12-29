// lift_limit_test.cpp -- on the floor, balancing adds no lift (docs/specs/step5_thruster_faults.md §11): the allocator's
// lift limit, the point it always leaves feasible, and when the limiter asks for it.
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
#include <memory>
#include <numbers>

namespace {

namespace t = exosuit::test;
using exosuit::kUp;
using exosuit::kThrusterSlots;
using exosuit::slot_setpoint;
using exosuit::slot_state;
using exosuit::Vec3;
using exosuit::test::check;

constexpr double kSolverTolN = 1e-3;
constexpr Vec3 kTip{.x = -60.0, .y = 0.0, .z = 0.0};  // N m of pitch: more than the boots can turn into in one tick
constexpr std::uint64_t kNothing = (std::uint64_t{1} << EXOSUIT_ALLOCATION_FLAG_CAPPED) |
                                   (std::uint64_t{1} << EXOSUIT_ALLOCATION_FLAG_INFEASIBLE) |
                                   (std::uint64_t{1} << EXOSUIT_ALLOCATION_FLAG_INVALID_INPUT);

std::unique_ptr<exosuit::Allocator> make() {
    return std::make_unique<exosuit::Allocator>(t::flight_config(), t::kControlDt);
}

exosuit_allocation_request limited(exosuit_allocation_request r, double limit_n) {
    r.lift_limited = true;
    r.lift_limit_n = limit_n;
    return r;
}

double reachable(const exosuit_allocation_request &r) {
    const exosuit::AllocationSettings s = exosuit::settings_from(t::flight_config(), t::kControlDt);
    exosuit::Plant plant{};
    exosuit::build_plant(r, s, plant);
    return exosuit::reachable_lift_limit_n(plant, s, r.lift_limit_n);
}

void balancing_adds_no_lift() {
    exosuit_allocation_request r = t::hover_request();
    r.torque_nm = kTip;
    const exosuit_allocation_result free = make()->allocate(r);
    const exosuit_allocation_result held = make()->allocate(limited(r, t::kWeightN));
    check(free.force_n.y > t::kWeightN + 100.0, "without the limit, torque buys lift");
    check(held.stages_completed == 3 && held.force_n.y <= t::kWeightN + kSolverTolN, "with it, no lift is added");
    check(held.torque_nm.x < -10.0, "and the thrusters still balance");
}

// A nozzle at the edge of its true cone is outside the facets: the point the limit leaves room for is turned back in.
void lean(exosuit_allocation_request &r, double share_of_cone, double turn) {
    for (std::size_t i = 0; i < kThrusterSlots; ++i) {
        const double angle = share_of_cone * slot_state(r.thrusters, i).cone_half_angle_rad;
        const double way = turn + static_cast<double>(i);
        const Vec3 d{.x = std::sin(angle) * std::cos(way), .y = std::cos(angle), .z = std::sin(angle) * std::sin(way)};
        slot_setpoint(r.actual, i).direction = d;
        slot_setpoint(r.previous, i).direction = d;
    }
}

void make_thrust(exosuit_allocation_request &r, double share_of_most) {
    for (std::size_t i = 0; i < kThrusterSlots; ++i) {
        const double thrust = share_of_most * slot_state(r.thrusters, i).max_thrust_n;
        slot_setpoint(r.actual, i).thrust_n = thrust;
        slot_setpoint(r.previous, i).thrust_n = thrust;
    }
}

void check_flare(exosuit::Allocator &a, const exosuit_allocation_request &r) {
    const exosuit_allocation_result out = a.allocate(r);
    check((out.flags_mask & kNothing) == 0U && out.stages_completed == 3, "a limit under what is reachable is still solved");
    check(out.force_n.y <= reachable(r) + kSolverTolN, "at or under the reachable limit");
}

// Touching down in a flare: 0 to 2200 N being made, a limit of 0 or the weight, every fault mask and nozzle angle.
void a_flare_is_never_infeasible() {
    auto a = make();
    for (std::uint64_t mask = 0; mask < 16; ++mask) {
        for (const double made : {0.0, 0.3, 0.7, 0.9, 1.0}) {
            for (const double cone : {0.0, 0.5, 0.99, 1.0}) {
                exosuit_allocation_request r = t::hover_request();
                r.mask = mask;
                r.torque_nm = kTip;
                make_thrust(r, made);
                lean(r, cone, made * 7.0);
                r.force_n = exosuit::kZero;
                check_flare(*a, limited(r, 0.0));
                r.force_n = kUp * t::kWeightN;
                check_flare(*a, limited(r, t::kWeightN));
            }
        }
    }
}

void the_least_force_meets_the_rows() {
    const exosuit::AllocationSettings s = exosuit::settings_from(t::flight_config(), t::kControlDt);
    for (int k = 0; k < 360; ++k) {
        exosuit_allocation_request r = t::hover_request();
        make_thrust(r, 0.8);
        lean(r, 1.0, static_cast<double>(k) * std::numbers::pi / 180.0);
        exosuit::Plant plant{};
        exosuit::build_plant(r, s, plant);
        exosuit::QpProblem p{};
        p.vars = 3 * plant.count;
        exosuit::add_thruster_rows(p, plant, s, true);
        exosuit::QpVector x{};
        for (std::size_t i = 0; i < plant.count; ++i) {
            const Vec3 f = exosuit::least_force(plant.slots[i], s) * (1.0 / plant.slots[i].max_thrust_n);
            x[3 * i] = f.x;
            x[(3 * i) + 1] = f.y;
            x[(3 * i) + 2] = f.z;
        }
        for (std::size_t row = 0; row < p.inequalities; ++row) {
            double at = 0.0;
            for (std::size_t v = 0; v < p.vars; ++v) {
                at += p.in_rows[(row * exosuit::kMaxVars) + v] * x[v];
            }
            check(at <= p.in_rhs[row] + 1e-12, "least_force is inside every thruster row");
        }
    }
}

void a_limit_that_is_no_number_is_refused() {
    const exosuit_allocation_result out = make()->allocate(limited(t::hover_request(), std::nan("")));
    check((out.flags_mask & (std::uint64_t{1} << EXOSUIT_ALLOCATION_FLAG_INVALID_INPUT)) != 0U, "refused");
}

// The most lift a hovering suit is told in the ticks after it starts to tip, asked for `weights` of its weight.
double most_lift_tipping(bool on_ground, double weights) {
    constexpr int kSettle = 60;
    constexpr int kTipping = 4;
    t::Suit suit(t::arming(EXOSUIT_THRUSTER_GEOMETRY_LIVE));
    exosuit_suit_state s = t::state_at(10.0);
    s.thrusters = t::thrusters();
    std::uint64_t now = 0;
    double most = 0.0;
    for (int i = 0; i < kSettle + kTipping; ++i) {
        const exosuit_thrust_command c = t::command(static_cast<std::uint64_t>(i) + 1, kUp * (weights * t::hover_n()));
        now += t::kTickNs;
        const bool tipping = i >= kSettle;
        s.on_ground = tipping && on_ground;
        s.velocity_mps.y = tipping ? -0.2 : 0.0;  // still settling: ground idle has not taken over
        s.angular_velocity_rps.x = tipping ? 0.17 : 0.0;
        const double lift = suit.evaluate(s, &c, now).thrust_n.y;
        most = tipping ? std::max(most, lift) : most;
    }
    return most / t::hover_n();
}

void only_on_the_floor_and_not_climbing() {
    const double cutback = t::envelope().wow_cutback_thrust_fraction;
    constexpr double kAdded = 0.05;
    const double tol = 1.1 / t::hover_n();  // vertical_tolerance_n
    check(most_lift_tipping(true, 0.995) <= 0.995 + tol, "on the floor: no lift past what was asked");
    constexpr double kLittle = 0.6;  // over the lift the moment reserve needs in the air, so asked for as it is
    check(most_lift_tipping(true, kLittle) <= kLittle + tol && most_lift_tipping(false, kLittle) > kLittle + kAdded,
          "asked for less, held to less");
    check(most_lift_tipping(true, cutback - 0.001) <= 1.0 + tol, "just under the cutback share: the weight at most");
    check(most_lift_tipping(false, 0.995) > 0.995 + kAdded, "in the air: balance comes first, as it did");
    check(most_lift_tipping(true, cutback) > cutback + kAdded, "asking to climb: untouched");
    const double takeoff = t::envelope().wow_takeoff_thrust_fraction;
    check(most_lift_tipping(true, takeoff) == most_lift_tipping(false, takeoff), "a takeoff is flown as in the air");
}

}  // namespace

int main() {
    balancing_adds_no_lift();
    a_flare_is_never_infeasible();
    the_least_force_meets_the_rows();
    a_limit_that_is_no_number_is_refused();
    only_on_the_floor_and_not_climbing();
    return t::finish("lift_limit_test");
}
