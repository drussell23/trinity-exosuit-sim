// allocator_test.cpp -- the QP solver on problems with known answers, then the
// allocator: hover, every healthy count (lock 3), point mass (lock 2), the warm start
// across a mask change (lock 4), cone re-entry and rule F1 (lock 1), bad input, and
// bit-identical repeats. The scipy oracle (backend/safety/tests) checks optimality.
#include "allocator_fixture.hpp"
#include "check.hpp"

#include "exosuit/allocator.hpp"
#include "exosuit/envelope.hpp"
#include "exosuit/qp.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <numbers>

namespace stall {
#include "qp_warm_stall_fixture.inc"
}  // namespace stall

namespace {

using exosuit::test::check;
namespace t = exosuit::test;

constexpr std::uint64_t flag(std::uint64_t f) noexcept { return std::uint64_t{1} << f; }

// min 1/2 |x - (2, 2)|^2 over two variables, plus whatever rows the caller adds.
exosuit::QpProblem two_variable() noexcept {
    exosuit::QpProblem p{};
    p.vars = 2;
    p.hessian[0] = 1.0;
    p.hessian[exosuit::kMaxVars + 1] = 1.0;
    p.gradient[0] = -2.0;
    p.gradient[1] = -2.0;
    return p;
}

void add_row(exosuit::QpProblem &p, double a, double b, double rhs, bool equality) noexcept {
    const double n = std::hypot(a, b);
    if (equality) {
        p.eq_rows[p.equalities * exosuit::kMaxVars] = a / n;
        p.eq_rows[(p.equalities * exosuit::kMaxVars) + 1] = b / n;
        p.eq_rhs[p.equalities++] = rhs / n;
    } else {
        p.in_rows[p.inequalities * exosuit::kMaxVars] = a / n;
        p.in_rows[(p.inequalities * exosuit::kMaxVars) + 1] = b / n;
        p.in_rhs[p.inequalities++] = rhs / n;
    }
}

void test_qp() {
    auto solver = std::make_unique<exosuit::QpSolver>();
    exosuit::QpWarmStart warm{};
    exosuit::QpProblem p = two_variable();
    add_row(p, 1.0, 1.0, 1.0, false);  // x + y <= 1: optimum (0.5, 0.5)
    exosuit::QpOutcome out = solver->solve(p, warm, 0, 64);
    check(out.status == exosuit::QpStatus::kOptimal && std::abs(out.x[0] - 0.5) < 1e-12 &&
              std::abs(out.x[1] - 0.5) < 1e-12, "qp: one active inequality");
    p = two_variable();
    add_row(p, 1.0, -1.0, 1.0, true);  // x - y = 1: optimum (2.5, 1.5)
    add_row(p, 0.0, 1.0, 1.0, false);  // y <= 1: optimum (2, 1)
    out = solver->solve(p, warm, 1, 64);
    check(out.status == exosuit::QpStatus::kOptimal && std::abs(out.x[0] - 2.0) < 1e-12 &&
              std::abs(out.x[1] - 1.0) < 1e-12, "qp: equality and inequality");
    p = two_variable();
    add_row(p, 1.0, 0.0, -1.0, false);  // x <= -1
    add_row(p, -1.0, 0.0, -1.0, false); // x >= 1
    check(solver->solve(p, warm, 2, 64).status == exosuit::QpStatus::kInfeasible, "qp: infeasible");
    p = two_variable();
    add_row(p, 1.0, 0.0, 1.0, false);
    add_row(p, 0.0, 1.0, 1.0, false);
    check(solver->solve(p, warm, 3, 1).status == exosuit::QpStatus::kCapped, "qp: capped at one iteration");
    const exosuit::QpProblem empty{};
    check(solver->solve(empty, warm, 4, 64).status == exosuit::QpStatus::kOptimal, "qp: no variables");
}

exosuit::Allocator make() noexcept { return {t::flight_config(), t::kControlDt}; }

void test_hover() {
    auto a = std::make_unique<exosuit::Allocator>(make());
    const exosuit_allocation_result r = a->allocate(t::hover_request());
    check(r.flags_mask == 0 && r.stages_completed == 3, "hover: three clean stages");
    check(std::abs(r.force_n.y - t::kWeightN) <= 1.0, "hover: weight carried");
    // Stages 2 and 3 may spend the torque pin's width (torque_tolerance_nm) about stage 1's torque,
    // which the regularization leaves a few micro-newton-metres from zero.
    const double pin = t::flight_config().torque_tolerance_nm + 1e-4;
    check(std::abs(r.torque_nm.x) <= pin && std::abs(r.torque_nm.y) <= pin && std::abs(r.torque_nm.z) <= pin,
          "hover: torque within the pin");
}

// Lock 3: every healthy count. Masked slots are zero thrust with their held direction.
void test_healthy_counts() {
    auto a = std::make_unique<exosuit::Allocator>(make());
    for (std::uint64_t mask = 0; mask < 16; ++mask) {
        exosuit_allocation_request req = t::hover_request();
        req.mask = mask;
        const exosuit_allocation_result r = a->allocate(req);
        for (std::size_t i = 0; i < 4; ++i) {
            const exosuit_thruster_setpoint &sp = exosuit::slot_setpoint(r.setpoints, i);
            const bool masked = (mask & (std::uint64_t{1} << i)) != 0U;
            check(!masked || (sp.thrust_n == 0.0 && sp.direction.y == 1.0), "masked slot zeroed, direction held");
            check(std::isfinite(sp.thrust_n) && exosuit::finite(sp.direction), "finite setpoint");
        }
    }
    exosuit_allocation_request none = t::hover_request();
    none.mask = 15;
    const exosuit_allocation_result r = a->allocate(none);
    check(r.force_n.y == 0.0 && (r.flags_mask & flag(EXOSUIT_ALLOCATION_FLAG_VERTICAL_UNATTAINED)) != 0U,
          "k = 0: zero thrust, vertical unattained");
    check(a->authority(t::authority_request(50.0, 15)).vertical_authority_n == 0.0, "k = 0: no authority");
}

// Lock 2: every lever zero (a point mass). No NaN; reserve 0 gives the full vertical sum,
// any reserve is honestly infeasible.
void test_point_mass() {
    auto a = std::make_unique<exosuit::Allocator>(make());
    exosuit_authority_request req = t::authority_request(0.0);
    exosuit_allocation_request alloc = t::hover_request();
    for (exosuit_thruster_state *s : {&req.thrusters.boot_l, &req.thrusters.boot_r, &req.thrusters.palm_l,
                                      &req.thrusters.palm_r, &alloc.thrusters.boot_l, &alloc.thrusters.boot_r,
                                      &alloc.thrusters.palm_l, &alloc.thrusters.palm_r,}) {
        s->lever_m = exosuit::kZero;
    }
    const exosuit_authority_result r0 = a->authority(req);
    const double reach = (2.0 * t::certified_cap_n(t::boot(1.0))) + (2.0 * t::certified_cap_n(t::palm(1.0)));
    check(std::abs(r0.vertical_authority_n - reach) < 0.05 && r0.min_holdable_n < 0.05,
          "point mass: 0 to the certified caps' sum (2200 N exact)");
    req.moment_reserve_nm = 10.0;
    const exosuit_authority_result r1 = a->authority(req);
    check(r1.vertical_authority_n == 0.0 && !r1.roll_pos.feasible && r1.zero_torque.feasible,
          "point mass: any reserve infeasible");
    const exosuit_allocation_result h = a->allocate(alloc);
    check(std::isfinite(h.force_n.y) && std::abs(h.force_n.y - t::kWeightN) <= 1.0, "point mass hover, no NaN");
}

// Lock 4: the warm start keyed on the mask; a fault and its recovery are each the same as a cold solve.
void test_warm_across_masks() {
    auto warm = std::make_unique<exosuit::Allocator>(make());
    for (std::uint64_t mask : {0U, 4U, 0U, 1U, 0U}) {
        exosuit_allocation_request req = t::hover_request();
        req.mask = mask;
        auto cold = std::make_unique<exosuit::Allocator>(make());
        const exosuit_allocation_result a = warm->allocate(req);
        const exosuit_allocation_result b = cold->allocate(req);
        check(std::abs(a.force_n.y - b.force_n.y) < 1e-6 && a.flags_mask == b.flags_mask,
              "warm and cold agree across a mask change");
    }
}

// Lock 1: a thruster held on its true cone's edge (outside the inscribed facets) comes back inside
// in one tick, with the slew rows honest.
void test_cone_reentry() {
    auto a = std::make_unique<exosuit::Allocator>(make());
    exosuit_allocation_request req = t::hover_request();
    const double theta = req.thrusters.palm_l.cone_half_angle_rad;
    const exosuit::Vec3 edge{.x = std::sin(theta), .y = std::cos(theta), .z = 0.0};
    req.actual.palm_l.direction = edge;
    req.previous.palm_l.direction = edge;
    const exosuit_allocation_result r = a->allocate(req);
    const exosuit::Vec3 d = r.setpoints.palm_l.direction;
    const double inside = std::tan(theta) * std::cos(std::numbers::pi / 12.0);
    check(r.stages_completed == 3 && (r.flags_mask & flag(EXOSUIT_ALLOCATION_FLAG_INFEASIBLE)) == 0U,
          "edge: solvable");
    check(std::hypot(d.x, d.z) <= (inside * d.y) + 1e-9, "edge: back inside the inscribed cone");
}

// The umbrella cap (|f| <= T_max): a palm left on the true sphere at T_max and mid-gimbal theta / 2,
// where the cap lies deepest under the sphere, at every azimuth, comes back under the cap in one tick.
void test_cap_reentry() {
    auto a = std::make_unique<exosuit::Allocator>(make());
    exosuit_allocation_request req = t::hover_request();
    const double half = req.thrusters.palm_l.cone_half_angle_rad / 2.0;
    constexpr int kAzimuths = 24;
    for (int k = 0; k < kAzimuths; ++k) {
        const double phi = 2.0 * std::numbers::pi * k / kAzimuths;
        const exosuit::Vec3 d{.x = std::sin(half) * std::cos(phi), .y = std::cos(half), .z = std::sin(half) * std::sin(phi)};
        req.actual.palm_l = {.thrust_n = req.thrusters.palm_l.max_thrust_n, .direction = d};
        req.previous.palm_l = req.actual.palm_l;
        const exosuit_allocation_result r = a->allocate(req);
        check(r.stages_completed == 3 && (r.flags_mask & flag(EXOSUIT_ALLOCATION_FLAG_INFEASIBLE)) == 0U,
              "sphere at theta/2: solvable");
        check(r.setpoints.palm_l.thrust_n <= req.thrusters.palm_l.max_thrust_n * (1.0 + 1e-9),
              "sphere at theta/2: back under T_max");
    }
}

// Every solved or kept setpoint at or under its slot's T_max: the true magnitude, not the axial part.
void check_magnitudes(const exosuit_allocation_request &req, const exosuit_allocation_result &r) {
    for (std::size_t i = 0; i < exosuit::kThrusterSlots; ++i) {
        const double most = exosuit::slot_state(req.thrusters, i).max_thrust_n * (1.0 + 1e-9);
        check(exosuit::slot_setpoint(r.setpoints, i).thrust_n <= most, "|f| <= T_max");
    }
}

// Saturating demand, every mask: the cap holds everywhere the solver lands.
void test_magnitude_bound() {
    auto a = std::make_unique<exosuit::Allocator>(make());
    for (std::uint64_t mask = 0; mask < 16; ++mask) {
        exosuit_allocation_request req = t::hover_request();
        req.mask = mask;
        req.force_n = {.x = 900.0, .y = 4000.0, .z = -700.0};
        req.torque_nm = {.x = 300.0, .y = -150.0, .z = 120.0};
        check_magnitudes(req, a->allocate(req));
    }
}

// Lock 1 as a limit on the thrust made (step4_lag_aware_landing.md L-1): a setpoint at the edge of its window moves
// the made thrust by exactly the rated step, and without a lag the window is that step, with no jump near it.
void test_setpoint_window() {
    for (const double dt : {0.01, 0.02}) {
        exosuit_thruster_state b = t::boot(1.0);
        const double step = b.max_thrust_slew_n_per_s * dt;
        const double made = exosuit::setpoint_window_n(b, dt) * (1.0 - std::exp(-dt / b.time_constant_s));
        check(std::abs(made - step) < 1e-9 * step, "a tick at the window's edge makes the rated step");
        b.time_constant_s = 0.0;
        check(exosuit::lag_share(0.0, dt) == 1.0 && exosuit::setpoint_window_n(b, dt) == step, "no lag: the step itself");
        b.time_constant_s = 1e-9;
        check(exosuit::setpoint_window_n(b, dt) == step, "a vanishing lag meets it with no jump");
        b.time_constant_s = -1e-3;
        check(!exosuit::thruster_valid(b, 0.5, dt), "a negative lag is not a thruster");
    }
}

// The full demand from a hover: every setpoint inside its lag's window, and at least one past the bare step.
void test_setpoints_use_the_window() {
    auto a = std::make_unique<exosuit::Allocator>(make());
    exosuit_allocation_request req = t::hover_request();
    req.force_n = exosuit::kUp * 2000.0;
    const exosuit_allocation_result r = a->allocate(req);
    bool past_step = false;
    for (std::size_t i = 0; i < 4; ++i) {
        const exosuit_thruster_state &th = exosuit::slot_state(req.thrusters, i);
        const exosuit_thruster_setpoint &sp = exosuit::slot_setpoint(r.setpoints, i);
        const double along = sp.thrust_n * exosuit::dot(sp.direction, exosuit::kUp);  // the window is along the held axis
        const double rise = along - exosuit::slot_setpoint(req.actual, i).thrust_n;
        check(rise <= exosuit::setpoint_window_n(th, t::kControlDt) * (1.0 + 1e-6), "inside the window");
        past_step = past_step || rise > 1.5 * exosuit::thrust_step_n(th, t::kControlDt);
    }
    check(past_step, "the lag's window is used, not the bare step");
}

// An idle suit under an off-centre load can start: with the slew cone's apex at zero thrust every first newton makes
// torque, torque comes first, and it stays at zero for ever (L-1).
void test_an_off_centre_load_leaves_idle() {
    auto a = std::make_unique<exosuit::Allocator>(make());
    exosuit_allocation_request req = t::hover_request();
    for (std::size_t i = 0; i < 4; ++i) {
        exosuit_thruster_state &th = exosuit::slot_state(req.thrusters, i);
        th.lever_m = th.lever_m - exosuit::Vec3{.x = 0.03, .y = 0.0, .z = 0.03};
        exosuit::slot_setpoint(req.actual, i).thrust_n = 0.0;
    }
    req.previous = req.actual;
    double lift = 0.0;
    for (int k = 0; k < 100; ++k) {
        const exosuit_allocation_result r = a->allocate(req);
        lift = r.force_n.y;
        for (std::size_t i = 0; i < 4; ++i) {  // ideal: made at once
            exosuit::slot_setpoint(req.actual, i) = exosuit::slot_setpoint(r.setpoints, i);
        }
        req.previous = req.actual;
    }
    check(lift > 0.9 * t::kWeightN, "an off-centre load lifts from idle within a second");
}

// Rule F1's second half: the umbrella cap's depth under the sphere within one tick of thrust slew.
void test_rule_f1_cap() {
    check(std::abs(exosuit::cap_depth_n(750.0, 0.2618, 12) - 6.87075) < 1e-4 &&
              std::abs(exosuit::cap_depth_n(350.0, 0.4363, 12) - 8.86829) < 1e-4,
          "cap depth: boot 6.87 N, palm 8.87 N at 12 facets");
    exosuit_thrusters slow = t::thrusters();
    slow.palm_r.max_thrust_slew_n_per_s = 850.0;  // 8.5 N a tick, under the palm cap's 8.87 N
    check(exosuit::check_flight_control(t::flight_config(), slow, t::kControlDt).field ==
              EXOSUIT_FLIGHT_CONTROL_CONFIG_CONE_FACETS_FIELD, "cap deeper than one tick's slew: refused");
    slow.palm_r.max_thrust_slew_n_per_s = 900.0;
    check(exosuit::check_flight_control(t::flight_config(), slow, t::kControlDt).message == EXOSUIT_FAULT_NONE,
          "cap within one tick's slew: armed");
}

// Decision 3 (step 3 §12): rule F1 is single-tick, so a 4 ms control period cannot arm N-120 at the approved
// 12 facets and 0.01 rad margin (the boots reach 0.00849 rad a tick against a 0.00854 rad gap), not even with
// no margin; the 10 ms tick the suit flies arms.
void test_rule_f1_refuses_a_4_ms_tick() {
    constexpr double kFourMs = 0.004;
    exosuit_flight_control_config c = t::flight_config();
    check(exosuit::check_flight_control(c, t::thrusters(), kFourMs).field == EXOSUIT_FLIGHT_CONTROL_CONFIG_CONE_FACETS_FIELD,
          "4 ms tick: refused by rule F1");
    c.cone_reentry_margin_rad = 0.0;
    check(exosuit::check_flight_control(c, t::thrusters(), kFourMs).field == EXOSUIT_FLIGHT_CONTROL_CONFIG_CONE_FACETS_FIELD,
          "4 ms tick, no margin: still refused");
    check(exosuit::check_flight_control(t::flight_config(), t::thrusters(), t::kControlDt).message == EXOSUIT_FAULT_NONE,
          "10 ms tick: armed");
}

std::uint64_t refused(const exosuit_flight_control_config &c) noexcept {
    return static_cast<std::uint64_t>(exosuit::check_flight_control(c, t::thrusters(), t::kControlDt).field);
}

// The relative pins' floors stay under their absolute pins.
void test_pin_relations() {
    exosuit_flight_control_config c = t::flight_config();
    c.torque_pin_floor_nm = c.torque_tolerance_nm;
    check(refused(c) == EXOSUIT_FLIGHT_CONTROL_CONFIG_TORQUE_PIN_FLOOR_NM_FIELD, "torque floor at the pin: refused");
    c = t::flight_config();
    c.vertical_pin_floor_n = c.vertical_tolerance_n;
    check(refused(c) == EXOSUIT_FLIGHT_CONTROL_CONFIG_VERTICAL_PIN_FLOOR_N_FIELD, "vertical floor at the pin: refused");
    c = t::flight_config();
    c.relative_torque_tolerance = 1.0;
    check(refused(c) == EXOSUIT_FLIGHT_CONTROL_CONFIG_RELATIVE_TORQUE_TOLERANCE_FIELD, "relative share 1: refused");
}

// step4 §4.4: the deadband's ranges.
void test_deadband_relations() {
    exosuit_flight_control_config c = t::flight_config();
    c.authority_deadband_boot_axis_rad = 0.2618 - exosuit::facet_gap_rad(0.2618, c.cone_facets);  // the boot's theta_in
    check(refused(c) == EXOSUIT_FLIGHT_CONTROL_CONFIG_AUTHORITY_DEADBAND_BOOT_AXIS_RAD_FIELD, "boot delta_a at theta_in: refused");
    c = t::flight_config();
    c.authority_deadband_palm_axis_rad = 0.4363 - exosuit::facet_gap_rad(0.4363, c.cone_facets);  // the palm's
    check(refused(c) == EXOSUIT_FLIGHT_CONTROL_CONFIG_AUTHORITY_DEADBAND_PALM_AXIS_RAD_FIELD, "palm delta_a at theta_in: refused");
    c = t::flight_config();
    c.authority_deadband_low_torque_nm = c.authority_deadband_faulted_torque_nm + 1.0;
    check(refused(c) == EXOSUIT_FLIGHT_CONTROL_CONFIG_AUTHORITY_DEADBAND_LOW_TORQUE_NM_FIELD, "rho_low over rho_high: refused");
    c = t::flight_config();
    c.authority_deadband_torque_nm = -1.0;
    check(refused(c) == EXOSUIT_FLIGHT_CONTROL_CONFIG_AUTHORITY_DEADBAND_TORQUE_NM_FIELD, "negative rho: refused");
}

// step4 §4.4: the background refresh's ranges.
void test_refresh_relations() {
    exosuit_flight_control_config c = t::flight_config();
    for (const std::uint64_t lps : {std::uint64_t{0}, std::uint64_t{exosuit::kAuthorityLps + 1}}) {
        c = t::flight_config();
        c.authority_refresh_lps_per_tick = lps;
        check(refused(c) == EXOSUIT_FLIGHT_CONTROL_CONFIG_AUTHORITY_REFRESH_LPS_PER_TICK_FIELD, "LPs per tick outside 1..14: refused");
    }
    c = t::flight_config();
    c.authority_refresh_trigger_fraction = 1.0;
    check(refused(c) == EXOSUIT_FLIGHT_CONTROL_CONFIG_AUTHORITY_REFRESH_TRIGGER_FRACTION_FIELD, "trigger at rho: refused");
    c = t::flight_config();
    c.authority_max_extrap_fraction = 0.0;
    check(refused(c) == EXOSUIT_FLIGHT_CONTROL_CONFIG_AUTHORITY_MAX_EXTRAP_FRACTION_FIELD, "no extrapolation room: refused");
}

// Rule F1 and its margin at 12, 10 and 8 facets.
void test_rule_f1() {
    exosuit_flight_control_config c = t::flight_config();
    const auto field = [&] { return exosuit::check_flight_control(c, t::thrusters(), t::kControlDt); };
    check(field().message == EXOSUIT_FAULT_NONE, "12 facets, 0.01 margin: armed");
    c.cone_facets = 10;
    check(field().field == EXOSUIT_FLIGHT_CONTROL_CONFIG_CONE_FACETS_FIELD, "10 facets, 0.01 margin: palm refused");
    c.cone_reentry_margin_rad = 0.0;
    check(field().message == EXOSUIT_FAULT_NONE, "10 facets, no margin: armed");
    c.cone_facets = 8;
    check(field().field == EXOSUIT_FLIGHT_CONTROL_CONFIG_CONE_FACETS_FIELD, "8 facets: palm refused");
    c = t::flight_config();
    c.cone_facets = 7;
    check(field().message == EXOSUIT_FAULT_FLIGHT_CONTROL, "odd facets refused");
    c = t::flight_config();
    c.regularization = std::nan("");
    check(field().field == EXOSUIT_FLIGHT_CONTROL_CONFIG_REGULARIZATION_FIELD, "NaN setting refused");
    for (const double bad_decay : {0.0, -0.5, std::nan("")}) {
        c = t::flight_config();
        c.null_space_decay_s = bad_decay;
        check(field().field == EXOSUIT_FLIGHT_CONTROL_CONFIG_NULL_SPACE_DECAY_S_FIELD, "null-space decay refused");
    }
    check(exosuit::check_flight_control(t::flight_config(), t::thrusters(), 0.0).message ==
              EXOSUIT_FAULT_CONTROL_PERIOD, "zero period refused");
    exosuit_thrusters bad = t::thrusters();
    bad.palm_r.max_thrust_n = -1.0;
    check(exosuit::check_flight_control(t::flight_config(), bad, t::kControlDt).field == 4, "bad slot named");
}

// step4_palm_push.md §2: thrusters at rest, axes and levers as given, each with a previous force off its axis.
exosuit::Plant pushed_plant(const std::array<exosuit::Vec3, exosuit::kThrusterSlots> &levers, std::uint64_t mask) noexcept {
    exosuit_allocation_request req = t::hover_request();
    req.mask = mask;
    for (std::size_t i = 0; i < exosuit::kThrusterSlots; ++i) {
        const double lean = 0.05 * static_cast<double>(i + 1);
        exosuit::slot_state(req.thrusters, i).lever_m = levers[i];
        exosuit_thruster_setpoint &p = exosuit::slot_setpoint(req.previous, i);
        p = {.thrust_n = 100.0 + (40.0 * static_cast<double>(i)),
             .direction = {.x = std::sin(lean) * 0.6, .y = std::cos(lean), .z = std::sin(lean) * -0.8},};
    }
    exosuit::Plant plant{};
    exosuit::build_plant(req, exosuit::settings_from(t::flight_config(), t::kControlDt), plant);
    return plant;
}

double widest(const exosuit::QpVector &a, const exosuit::QpVector &b, double by) noexcept {
    double most = 0.0;
    for (std::size_t i = 0; i < a.size(); ++i) {
        most = std::max(most, std::abs(a[i] - (by * b[i])));
    }
    return most;
}

// W anchor = W x_prev, the null-space part of the anchor is `keep` times x_prev's, and a repeat gives the same bits.
void check_null_space(const exosuit::Plant &plant, std::size_t rank) {
    constexpr double kShare = 0.25;
    const exosuit::QpVector x = exosuit::previous_vars(plant);
    const exosuit::QpVector anchor = exosuit::without_null_space(plant, x, kShare);
    const exosuit::Wrench was = exosuit::wrench_of(plant, x);
    const exosuit::Wrench is = exosuit::wrench_of(plant, anchor);
    check(exosuit::norm(is.force - was.force) < 1e-9 && exosuit::norm(is.torque - was.torque) < 1e-9, "anchor: same wrench");
    exosuit::QpVector null_x{};
    exosuit::QpVector null_anchor{};
    const exosuit::QpVector rest_x = exosuit::without_null_space(plant, x, 1.0);
    const exosuit::QpVector rest_anchor = exosuit::without_null_space(plant, anchor, 1.0);
    for (std::size_t i = 0; i < x.size(); ++i) {
        null_x[i] = x[i] - rest_x[i];
        null_anchor[i] = anchor[i] - rest_anchor[i];
    }
    check(widest(null_anchor, null_x, 1.0 - kShare) < 1e-14, "anchor: only the null space, by exactly its share");
    check(exosuit::wrench_basis(plant).rank == rank, "anchor: the wrench map's rank");
    const exosuit::QpVector again = exosuit::without_null_space(plant, x, kShare);
    check(std::bit_cast<std::array<std::uint64_t, exosuit::kMaxVars>>(again) ==
              std::bit_cast<std::array<std::uint64_t, exosuit::kMaxVars>>(anchor), "anchor: bit-identical repeat");
}

// Every fault mask, on N-120's levers (rank: none 0, one 3, two 5, three or four 6), on a point mass (the torque rows
// are zero: 3), on levers a picometre long (a point mass to rounding: 3) and on levers along one line (no torque about
// it: 5).
void test_null_space() {
    const exosuit_thrusters built = t::thrusters();
    const std::array<exosuit::Vec3, 4> suit{built.boot_l.lever_m, built.boot_r.lever_m, built.palm_l.lever_m, built.palm_r.lever_m};
    const std::array<exosuit::Vec3, 4> point{};
    const std::array<exosuit::Vec3, 4> nearly_point{suit[0] * 1e-12, suit[1] * 1e-12, suit[2] * 1e-12, suit[3] * 1e-12};
    const exosuit::Vec3 line{.x = 0.48, .y = 0.6, .z = 0.64};
    const std::array<exosuit::Vec3, 4> collinear{line * 0.9, line * -0.4, line * 0.3, line * -1.1};
    constexpr std::array<std::size_t, 5> kRank{0, 3, 5, 6, 6};
    for (std::uint64_t mask = 0; mask <= exosuit::kAllSlots; ++mask) {
        const auto healthy = exosuit::kThrusterSlots - static_cast<std::size_t>(std::popcount(mask));
        check_null_space(pushed_plant(suit, mask), kRank[healthy]);
        check_null_space(pushed_plant(point, mask), std::min<std::size_t>(healthy, 1) * 3);
        check_null_space(pushed_plant(nearly_point, mask), std::min<std::size_t>(healthy, 1) * 3);
        check_null_space(pushed_plant(collinear, mask), std::min<std::size_t>(kRank[healthy], 5));
    }
}

// The palms pushed against each other in hover: the push falls by exp(-dt / tau) each tick, the wrench held.
void test_palm_push_decays() {
    auto a = std::make_unique<exosuit::Allocator>(make());
    exosuit_allocation_request req = t::hover_request();
    const double lean = 0.1;
    req.previous.palm_l.direction = {.x = std::sin(lean), .y = std::cos(lean), .z = 0.0};
    req.previous.palm_r.direction = {.x = -std::sin(lean), .y = std::cos(lean), .z = 0.0};
    const auto push = [](const exosuit_thruster_setpoints &s) {
        return s.palm_l.thrust_n * s.palm_l.direction.x;
    };
    req.actual = req.previous;
    (void)a->allocate(req);
    const double keep = std::exp(-t::kControlDt / t::flight_config().null_space_decay_s);
    double before = push(req.previous);
    bool falls = before > 10.0;
    for (int tick = 0; tick < 200; ++tick) {
        const exosuit_allocation_result r = a->allocate(req);
        falls = falls && push(r.setpoints) < before && r.stages_completed == 3;
        before = push(r.setpoints);
        req.previous = r.setpoints;
        req.actual = r.setpoints;
    }
    check(falls && before < 1.05 * std::pow(keep, 200) * 100.0 * 0.445, "opposing palms: the push only falls, and drains");
}

void test_invalid_input() {
    auto a = std::make_unique<exosuit::Allocator>(make());
    exosuit_allocation_request req = t::hover_request();
    req.force_n.x = std::nan("");
    const exosuit_allocation_result r = a->allocate(req);
    check(r.flags_mask == flag(EXOSUIT_ALLOCATION_FLAG_INVALID_INPUT) &&
              r.setpoints.boot_l.thrust_n == req.previous.boot_l.thrust_n &&
              r.setpoints.palm_r.thrust_n == req.previous.palm_r.thrust_n,
          "NaN force: invalid, previous setpoints kept");
    req.previous.palm_l.thrust_n = std::nan("");
    req.mask = 2;  // boot_r masked
    const exosuit_allocation_result bad = a->allocate(req);
    check(bad.setpoints.palm_l.thrust_n == 0.0 && bad.setpoints.boot_r.thrust_n == 0.0 &&
              bad.setpoints.boot_l.thrust_n == req.previous.boot_l.thrust_n,
          "invalid: a bad previous slot and a masked slot are zero, the rest kept");
    req = t::hover_request();
    req.dt_s = 0.02;
    check(a->allocate(req).flags_mask == flag(EXOSUIT_ALLOCATION_FLAG_INVALID_INPUT), "wrong dt refused");
    req = t::hover_request();
    req.mask = 16;
    check(a->allocate(req).flags_mask == flag(EXOSUIT_ALLOCATION_FLAG_INVALID_INPUT), "mask bit 4 refused");
    req = t::hover_request();
    req.thrusters.boot_l.healthy = false;
    req.thrusters.boot_l.max_thrust_n = std::nan("");
    check((a->allocate(req).flags_mask & flag(EXOSUIT_ALLOCATION_FLAG_INVALID_INPUT)) == 0U,
          "an unhealthy slot's values are ignored");
}

// The fuzzer's finds, each failing closed: a rating whose squares overflow, a rating under
// direction_epsilon_n (subnormal), a previous setpoint past the constraint set, and a lever sum
// so small (subnormal) that dividing by it would overflow: that one is a point mass (lock 2).
void test_numeric_domain() {
    auto a = std::make_unique<exosuit::Allocator>(make());
    constexpr std::uint64_t kInvalid = std::uint64_t{1} << EXOSUIT_ALLOCATION_FLAG_INVALID_INPUT;
    exosuit_allocation_request req = t::hover_request();
    req.thrusters.boot_l.max_thrust_n = 6.4e257;
    check(a->allocate(req).flags_mask == kInvalid, "overflowing rating refused");
    check(a->authority(exosuit_authority_request{.thrusters = req.thrusters, .attitude = req.attitude, .up = req.up,
                                                 .moment_reserve_nm = 0.0, .mask = 0,})
                  .flags_mask == kInvalid, "overflowing rating refused by authority");
    req = t::hover_request();
    req.thrusters.palm_r.max_thrust_n = 9.56e-310;
    check(a->allocate(req).flags_mask == kInvalid, "subnormal rating refused");
    req = t::hover_request();
    req.previous.boot_r.thrust_n = 3.16e284;
    check(a->allocate(req).flags_mask == kInvalid, "previous past the constraint set refused");
    exosuit_authority_request q = t::authority_request(0.0, 14U);  // boot_l alone
    q.thrusters.boot_l.lever_m = {.x = 4.9e-323, .y = 0.0, .z = 0.0};
    const exosuit_authority_result r = a->authority(q);
    check(std::isfinite(r.vertical_authority_n) && std::abs(r.vertical_authority_n - t::certified_cap_n(t::boot(1.0))) < 0.05,
          "subnormal lever: a point mass, its certified cap");
}

// Bit identity, double by double (a byte compare would also read padding).
bool same_bits(double a, double b) noexcept { return std::bit_cast<std::uint64_t>(a) == std::bit_cast<std::uint64_t>(b); }

bool same_bits(exosuit::Vec3 a, exosuit::Vec3 b) noexcept {
    return same_bits(a.x, b.x) && same_bits(a.y, b.y) && same_bits(a.z, b.z);
}

bool same_bits(const exosuit_allocation_result &a, const exosuit_allocation_result &b) noexcept {
    bool same = same_bits(a.force_n, b.force_n) && same_bits(a.torque_nm, b.torque_nm) &&
                a.flags_mask == b.flags_mask && a.stages_completed == b.stages_completed && a.iterations == b.iterations;
    for (std::size_t i = 0; i < exosuit::kThrusterSlots; ++i) {
        const exosuit_thruster_setpoint &x = exosuit::slot_setpoint(a.setpoints, i);
        const exosuit_thruster_setpoint &y = exosuit::slot_setpoint(b.setpoints, i);
        same = same && same_bits(x.thrust_n, y.thrust_n) && same_bits(x.direction, y.direction);
    }
    return same;
}

// A flown sequence twice through fresh allocators: every byte of every result the same.
void test_bit_identical() {
    auto a = std::make_unique<exosuit::Allocator>(make());
    auto b = std::make_unique<exosuit::Allocator>(make());
    exosuit_allocation_request req = t::hover_request();
    bool same = true;
    for (int tick = 0; tick < 300; ++tick) {
        const auto phase = static_cast<double>(tick);
        req.force_n = {.x = 40.0 * std::sin(phase * 0.05), .y = t::kWeightN + (20.0 * std::cos(phase * 0.03)), .z = 0.0};
        req.torque_nm = {.x = 5.0 * std::sin(phase * 0.07), .y = 0.0, .z = 3.0};
        req.mask = tick > 150 && tick < 200 ? 4U : 0U;
        const exosuit_allocation_result ra = a->allocate(req);
        const exosuit_allocation_result rb = b->allocate(req);
        same = same && same_bits(ra, rb);
        req.previous = ra.setpoints;
        req.actual = ra.setpoints;
    }
    check(same, "bit-identical repeats");
}

bool same_interval(const exosuit_vertical_interval &a, const exosuit_vertical_interval &b) {
    return same_bits(a.lower_n, b.lower_n) && same_bits(a.upper_n, b.upper_n) && a.feasible == b.feasible;
}

// Every field but the iteration count, bit for bit.
bool same_authority(const exosuit_authority_result &a, const exosuit_authority_result &b) {
    bool same = same_bits(a.vertical_authority_n, b.vertical_authority_n) &&
                same_bits(a.min_holdable_n, b.min_holdable_n) && a.flags_mask == b.flags_mask;
    for (std::size_t t = 0; t < exosuit::kAuthorityTargets; ++t) {
        const std::array<const exosuit_vertical_interval *, exosuit::kAuthorityTargets> x{
            &a.zero_torque, &a.roll_pos, &a.roll_neg, &a.pitch_pos, &a.pitch_neg, &a.yaw_pos, &a.yaw_neg,};
        const std::array<const exosuit_vertical_interval *, exosuit::kAuthorityTargets> y{
            &b.zero_torque, &b.roll_pos, &b.roll_neg, &b.pitch_pos, &b.pitch_neg, &b.yaw_pos, &b.yaw_neg,};
        same = same && same_interval(*x[t], *y[t]);
    }
    return same;
}

// step4 §4: one certificate per mask, served (nothing solved, the same bits) while the healthy levers and axes
// stay inside its deadband and everything else is equal; past it, solved now and flagged; a sudden fault after
// prime() is served.
void test_authority_cache() {
    constexpr std::uint64_t kForced = std::uint64_t{1} << EXOSUIT_ALLOCATION_FLAG_AUTHORITY_FORCED;
    auto a = std::make_unique<exosuit::Allocator>(make());
    a->prime(t::authority_request(20.0));
    const exosuit_authority_result armed = a->authority(t::authority_request(20.0));
    check(armed.iterations == 0 && armed.vertical_authority_n > 0.0 && (armed.flags_mask & kForced) == 0U,
          "primed: the healthy mask is served");
    check(a->authority(t::authority_request(20.0, 1)).iterations == 0, "primed: a sudden boot fault is served");
    exosuit_authority_request near = t::authority_request(20.0);
    near.thrusters.palm_l.lever_m.x += 1e-3;  // epsilon = sqrt(3) T_q 1 mm, about 0.6 N m of 40
    const exosuit_authority_result inside = a->authority(near);
    check(inside.iterations == 0 && inside.vertical_authority_n == armed.vertical_authority_n &&
          inside.deadband_used_nm > 0.0 && inside.deadband_used_nm < 1.0, "inside the deadband: served, epsilon reported");
    exosuit_authority_request moved = t::authority_request(20.0);
    moved.thrusters.palm_l.lever_m.x += 0.2;  // about 118 N m
    const exosuit_authority_result past = a->authority(moved);
    check(past.iterations > 0 && (past.flags_mask & kForced) != 0U && past.deadband_used_nm == 0.0,
          "a limb moved past the deadband: solved now, flagged, at the live pose");
    exosuit_authority_request turned = t::authority_request(20.0);
    turned.thrusters.boot_r.neutral_axis = {.x = std::sin(0.03), .y = std::cos(0.03), .z = 0.0};  // past delta_a
    check((a->authority(turned).flags_mask & kForced) != 0U, "an axis turned past delta_a: solved now");
    check(a->authority(t::authority_request(25.0)).iterations > 0, "another reserve: solved");
    exosuit_authority_request masked = t::authority_request(20.0, 1);
    masked.thrusters.boot_l.lever_m.x += 1.0;  // the masked slot's geometry is not part of the key
    check(a->authority(masked).iterations == 0, "a masked slot's geometry does not miss");
}

// Decision 2's pruning: the first infeasible U_s ends the solve; A_v and the holdable floor are 0, as before.
void test_authority_truncation() {
    auto a = std::make_unique<exosuit::Allocator>(make());
    exosuit_authority_request point = t::authority_request(5.0);
    for (std::size_t i = 0; i < exosuit::kThrusterSlots; ++i) {
        exosuit::slot_state(point.thrusters, i).lever_m = exosuit::kZero;  // no lever: any reserve infeasible
    }
    const exosuit_authority_result r = a->authority(point);
    constexpr std::uint64_t kTruncated = std::uint64_t{1} << EXOSUIT_ALLOCATION_FLAG_AUTHORITY_TRUNCATED;
    check(r.zero_torque.feasible && !r.roll_pos.feasible && (r.flags_mask & kTruncated) != 0U, "truncated after roll+");
    check(r.vertical_authority_n == 0.0 && r.min_holdable_n == 0.0, "A_v 0 and no holdable floor");
    for (const exosuit_vertical_interval *unsolved : {&r.roll_pos, &r.roll_neg, &r.pitch_pos, &r.pitch_neg, &r.yaw_pos, &r.yaw_neg}) {
        check(!unsolved->feasible && same_bits(unsolved->lower_n, 0.0) && same_bits(unsolved->upper_n, 0.0),
              "every target from the stop on: infeasible, bounds exactly +0");
    }
    check((a->authority(t::authority_request(20.0)).flags_mask & kTruncated) == 0U, "a feasible suit is not truncated");
}

// The same requests in the same order give the same bits, cache misses and hits alike.
void test_authority_replay() {
    auto a = std::make_unique<exosuit::Allocator>(make());
    auto b = std::make_unique<exosuit::Allocator>(make());
    bool same = true;
    for (std::size_t i = 0; i < 200; ++i) {
        exosuit_authority_request q = t::authority_request(20.0, (i / 20) % 2 == 0 ? 0U : 4U);
        q.thrusters.boot_r.lever_m.z += i % 3 == 0 ? 0.0 : 1e-5 * static_cast<double>(i);
        same = same && same_authority(a->authority(q), b->authority(q));
    }
    check(same, "authority replays bit-identically");
}

}  // namespace

namespace {

// Step 4c (step4_mujoco_flight.md §5.4): a stage-2 QP from a lagged pi flip, frozen with the warm start it was solved
// from. Its optimum is a degenerate corner (both palms at their cone's apex). Hints offered on every pick sent it
// round an add/drop ping-pong: 130 iterations against the configured 128, a capped solve, the hold, a crash. Each
// hint offered once, it must finish well inside the cap, at the point a cold solve reaches.
exosuit::QpProblem stall_problem() noexcept {
    exosuit::QpProblem p{};
    p.vars = stall::kVars;
    p.equalities = stall::kEqualities;
    p.inequalities = stall::kInequalities;
    std::ranges::copy(stall::kHessian, p.hessian.begin());
    std::ranges::copy(stall::kGradient, p.gradient.begin());
    std::ranges::copy(stall::kEqRows, p.eq_rows.begin());
    std::ranges::copy(stall::kEqRhs, p.eq_rhs.begin());
    std::ranges::copy(stall::kInRows, p.in_rows.begin());
    std::ranges::copy(stall::kInRhs, p.in_rhs.begin());
    return p;
}

void test_warm_start_through_a_degenerate_corner() {
    const exosuit::QpProblem p = stall_problem();
    auto solver = std::make_unique<exosuit::QpSolver>();
    exosuit::QpWarmStart warm{.key = stall::kWarmKey, .count = stall::kWarmCount, .rows = stall::kWarmRows};
    const exosuit::QpOutcome hinted = solver->solve(p, warm, stall::kKeyAtSolve, stall::kCap);
    exosuit::QpWarmStart none{};
    const exosuit::QpOutcome cold = solver->solve(p, none, stall::kKeyAtSolve, stall::kCap);
    check(hinted.status == exosuit::QpStatus::kOptimal && cold.status == exosuit::QpStatus::kOptimal, "both solve");
    check(hinted.iterations <= stall::kCap - (stall::kCap / 4), "hinted: well inside the cap (was 130 of 128)");
    double gap = 0.0;
    for (std::size_t i = 0; i < stall::kVars; ++i) {
        gap = std::max(gap, std::abs(hinted.x[i] - cold.x[i]));
    }
    check(gap <= 1e-12, "the hinted and the cold solve reach the same optimum");
}

}  // namespace

namespace {

// The authority LPs' shape in one variable: min 1/2 eps x^2 - x starts at 1 / eps, far from any answer, against
// x <= 0 and x >= gap.
exosuit::QpProblem opposed_rows(double regularization, double gap) noexcept {
    exosuit::QpProblem p{};
    p.vars = 1;
    p.hessian[0] = regularization;
    p.gradient[0] = -1.0;
    p.in_rows[0] = 1.0;
    p.in_rows[exosuit::kMaxVars] = -1.0;
    p.in_rhs[1] = -gap;
    p.inequalities = 2;
    return p;
}

// step4 §5.5: a gap past the slack tolerance (1e-10) is infeasible however small, one inside it is met, at once and
// at any start: the refreshed x tells them apart and nothing loops.
void test_qp_tiny_gap() {
    auto solver = std::make_unique<exosuit::QpSolver>();
    for (const double regularization : {1.0, 1e-5, 1e-9}) {
        exosuit::QpWarmStart none{};
        const exosuit::QpOutcome apart = solver->solve(opposed_rows(regularization, 2e-10), none, 0, 64);
        check(apart.status == exosuit::QpStatus::kInfeasible && apart.iterations <= 2, "a 2e-10 gap: infeasible, no loop");
        exosuit::QpWarmStart fresh{};
        const exosuit::QpOutcome met = solver->solve(opposed_rows(regularization, 5e-11), fresh, 0, 64);
        check(met.status == exosuit::QpStatus::kOptimal && met.iterations <= 2 && std::abs(met.x[0]) <= 1e-10,
              "a gap inside the tolerance: met");
    }
}

exosuit_thruster_state frozen(exosuit::Vec3 lever, exosuit::Vec3 axis, double max_thrust_n, exosuit_thruster_state base) noexcept {
    base.lever_m = lever;
    base.neutral_axis = axis;
    base.max_thrust_n = max_thrust_n;
    return base;
}

// allocator_fuzz's input of 2026-12-25, exact hex floats: boot_l out, no reserve, so all seven targets are one LP.
// The start's rounding left x 1.3e-10 past a redundant row and the second target read infeasible (step4 §5.5).
exosuit_authority_request false_infeasible() noexcept {
    exosuit_authority_request q = t::authority_request(0.0, 1U);
    constexpr exosuit::Vec3 kTilted{.x = 0x1.1803b11a9f323p-1, .y = 0x1.aa9c67b874079p-1, .z = -0x1.4d9ca9ea6dc0bp-4};
    q.thrusters = {
        .boot_l = frozen({.x = 0x1.70a3d70a3d70ap-3, .y = -0x1.e95182a9930bep-1, .z = 0x1.86531fecb9865p-3},
                         {.x = 0x1.0c6e37acaecdcp-2, .y = 0x1.edb0e0cc98e9dp-1, .z = -0x1.3fcf916f381d5p-5}, 0x1.2cp+7, t::boot(1.0)),
        .boot_r = frozen({.x = -0x1.70a3d70a3d70ap-3, .y = -0x1.e95182a9930bep-1, .z = 0x1.86531fecb9865p-3}, kTilted,
                         0x1.b92d2d2d2d2d3p+9, t::boot(-1.0)),
        .palm_l = frozen({.x = 0x1.51eb851eb851fp-2, .y = -0x1.bd3c36113405p-4, .z = -0x1.999999999999ap-3},
                         {.x = 0x1.7d28f03074276p-5, .y = 0x1.ff6ee528e0096p-1, .z = -0x1.c61e229b6c9efp-8},
                         0x1.9bc3c3c3c3c3cp+8, t::palm(1.0)),
        .palm_r = frozen({.x = -0x1.51eb851eb851fp-2, .y = -0x1.bd3c36113405p-4, .z = 0x1.999999999999ap-3}, kTilted,
                         0x1.9bc3c3c3c3c3cp+8, t::palm(-1.0)),
    };
    return q;
}

void test_no_false_infeasible() {
    const exosuit_authority_request q = false_infeasible();
    auto one = std::make_unique<exosuit::Allocator>(make());
    const exosuit_authority_result r = one->exact_authority(q);
    for (const exosuit_vertical_interval &i : {r.roll_pos, r.roll_neg, r.pitch_pos, r.pitch_neg, r.yaw_pos, r.yaw_neg}) {
        check(i.feasible && std::abs(i.upper_n - r.zero_torque.upper_n) <= 1e-6 &&
                  std::abs(i.lower_n - r.zero_torque.lower_n) <= 1e-6, "seven statements of one LP, one answer");
    }
    check(r.zero_torque.feasible && std::abs(r.vertical_authority_n - 789.53074) <= 1e-4, "its authority");
    auto two = std::make_unique<exosuit::Allocator>(make());
    check(same_authority(r, two->exact_authority(q)), "bit-identical on a second allocator");
}

}  // namespace

int main() {
    test_qp();
    test_qp_tiny_gap();
    test_no_false_infeasible();
    test_hover();
    test_healthy_counts();
    test_point_mass();
    test_warm_across_masks();
    test_cone_reentry();
    test_rule_f1();
    test_rule_f1_refuses_a_4_ms_tick();
    test_pin_relations();
    test_deadband_relations();
    test_refresh_relations();
    test_rule_f1_cap();
    test_cap_reentry();
    test_setpoint_window();
    test_setpoints_use_the_window();
    test_an_off_centre_load_leaves_idle();
    test_magnitude_bound();
    test_null_space();
    test_palm_push_decays();
    test_invalid_input();
    test_numeric_domain();
    test_bit_identical();
    test_authority_cache();
    test_authority_truncation();
    test_authority_replay();
    test_warm_start_through_a_degenerate_corner();
    return exosuit::test::finish("allocator_test");
}
