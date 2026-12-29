// allocation_geometry.cpp -- the allocator's plant and rows (allocation_geometry.hpp).
// Compiled with -ffp-contract=off: strict IEEE-754 order in every build.
#include "exosuit/allocation_geometry.hpp"

#include "allocator_detail.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <limits>
#include <cstdint>
#include <numbers>

namespace exosuit {
namespace {

[[nodiscard]] constexpr std::size_t at(std::size_t row, std::size_t col) noexcept { return (row * kMaxVars) + col; }

[[nodiscard]] Vec3 normalized(Vec3 v) noexcept { return v * (1.0 / norm(v)); }

[[nodiscard]] bool finite_positive(double v) noexcept { return std::isfinite(v) && v > 0.0; }

// A row acting on one slot's three variables only.
[[nodiscard]] QpVector slot_row(std::size_t k, Vec3 coefficients) noexcept {
    QpVector row{};
    row[(3 * k) + 0] = coefficients.x;
    row[(3 * k) + 1] = coefficients.y;
    row[(3 * k) + 2] = coefficients.z;
    return row;
}

// The inscribed cone and, over it, the umbrella cap: N planes through the apex T_max a and each pair of
// adjacent rim vertices T_max (cos(theta) a + sin(theta) e) on the true sphere, so every feasible force
// is inside the ball |f| <= T_max (its hull's vertices are on or in it). In scaled variables:
//   a . v + kappa c_f . v <= 1,  kappa = tan(theta / 2) / cos(pi / N).
void add_cone_rows(QpProblem &p, const Slot &slot, std::size_t k, const AllocationSettings &s) noexcept {
    const Basis basis = tangent_basis(slot.axis);
    const double reach = inscribed_tan(slot.tan_cone, s.inscribe);
    const double cap = cap_slope(slot.tan_cone, s.inscribe);
    for (std::size_t f = 0; f < s.facets; ++f) {
        const Vec3 out = (basis.b1 * s.facet_cos[f]) + (basis.b2 * s.facet_sin[f]);
        add_inequality(p, slot_row(k, out - (slot.axis * reach)), 0.0);  // c_f . v <= tan(theta) cos(pi/N) a . v
        add_inequality(p, slot_row(k, slot.axis + (out * cap)), slot.cap_fraction);  // the cap above facet f
    }
    add_inequality(p, slot_row(k, slot.axis * -1.0), -slot.min_thrust_n / slot.max_thrust_n);  // a . f >= T_min
}

// Lock 1: the setpoint within its window of the actual thrust, along the actual direction; across it, inside the
// square cone one tick of gimbal turn reaches, whatever the thrust. The cone's apex sits slew_thrust_floor_n behind
// zero, so it contains the exact one (rule F1 holds) and an idle nozzle can start to turn. With the apex at zero it
// cannot: under an off-centre load every first newton makes torque, torque comes first, and the suit falls with no
// thrust at all (docs/specs/step4_lag_aware_landing.md L-1).
void add_slew_rows(QpProblem &p, const Slot &slot, std::size_t k, const AllocationSettings &s) noexcept {
    const double scale = 1.0 / slot.max_thrust_n;
    add_inequality(p, slot_row(k, slot.held), (slot.actual_thrust_n + slot.window_n) * scale);
    add_inequality(p, slot_row(k, slot.held * -1.0), -(slot.actual_thrust_n - slot.window_n) * scale);
    const double slope = lateral_slope(slot.gimbal_step_rad);
    const Vec3 reach = slot.held * slope;
    const double apex = slope * s.slew_thrust_floor_n * scale;
    const Basis basis = tangent_basis(slot.held);
    add_inequality(p, slot_row(k, basis.b1 - reach), apex);
    add_inequality(p, slot_row(k, (basis.b1 * -1.0) - reach), apex);
    add_inequality(p, slot_row(k, basis.b2 - reach), apex);
    add_inequality(p, slot_row(k, (basis.b2 * -1.0) - reach), apex);
}

// Normalizes `row` (first `vars` entries) and `rhs` by the row's length; a zero row is left as it is.
void normalize(QpVector &row, double &rhs, std::size_t vars) noexcept {
    const double inv = row_scale(row, vars);
    for (std::size_t i = 0; i < vars; ++i) {
        row[i] *= inv;
    }
    rhs *= inv;
}

Slot slot_from(const exosuit_thruster_state &t, const exosuit_thruster_setpoint &actual,
               const exosuit_thruster_setpoint &previous, double dt_s) noexcept {
    Slot slot;
    slot.lever = t.lever_m;
    slot.axis = t.neutral_axis;
    slot.held = actual.direction;
    slot.max_thrust_n = t.max_thrust_n;
    slot.min_thrust_n = t.min_thrust_n;
    slot.tan_cone = std::tan(t.cone_half_angle_rad);
    slot.gimbal_step_rad = t.gimbal_rate_rad_s * dt_s;
    slot.window_n = setpoint_window_n(t, dt_s);
    slot.actual_thrust_n = actual.thrust_n;
    slot.previous_force = previous.direction * previous.thrust_n;
    return slot;
}

void set_scales(Plant &plant) noexcept {
    double force_sq = 0.0;
    double torque = 0.0;
    for (std::size_t k = 0; k < plant.count; ++k) {
        const Slot &slot = plant.slots[k];
        force_sq += slot.max_thrust_n * slot.max_thrust_n;
        torque += slot.max_thrust_n * norm(slot.lever);
    }
    plant.force_scale = force_sq > 0.0 ? std::sqrt(force_sq) : 1.0;
    // Lock 2: never divide by a lever sum that is zero or nearly so (under a nanometre on average).
    plant.torque_scale = torque > kUnitTolerance * plant.force_scale ? torque : 1.0;
    // A row entry is at most T_max (1 + |lever|) <= force_scale + torque_scale; twelve of them squared
    // must stay finite, or the request lies outside the arithmetic and is invalid input.
    const double bound = plant.force_scale + plant.torque_scale;
    plant.finite = std::isfinite(bound * bound * static_cast<double>(kMaxVars));
}

}  // namespace

double pin_band(const PinRule &rule, double moved, bool unattained) noexcept {
    if (!unattained && moved >= rule.full) {
        return rule.full;
    }
    return std::min(rule.full, std::max(rule.floor, rule.relative * moved));
}

namespace {

// The certified deadband's settings (step4 §4.4).
void set_deadband(const exosuit_flight_control_config &config, AllocationSettings &s) noexcept {
    s.deadband_torque_nm = config.authority_deadband_torque_nm;
    s.deadband_faulted_torque_nm = config.authority_deadband_faulted_torque_nm;
    s.deadband_low_torque_nm = config.authority_deadband_low_torque_nm;
    s.deadband_axis_rad = {config.authority_deadband_boot_axis_rad, config.authority_deadband_boot_axis_rad,
                           config.authority_deadband_palm_axis_rad, config.authority_deadband_palm_axis_rad,};
    s.refresh_trigger_fraction = config.authority_refresh_trigger_fraction;
    s.refresh_lead_ticks = config.authority_refresh_lead_ticks;
    s.refresh_lps_per_tick = static_cast<std::size_t>(config.authority_refresh_lps_per_tick);
    s.max_extrap_fraction = config.authority_max_extrap_fraction;
}

}  // namespace

AllocationSettings settings_from(const exosuit_flight_control_config &config, double dt_s) noexcept {
    AllocationSettings s;
    s.facets = static_cast<std::size_t>(config.cone_facets);
    s.max_iterations = static_cast<std::size_t>(config.max_iterations);
    s.regularization = config.regularization;
    s.null_space_share = -std::expm1(-dt_s / config.null_space_decay_s);
    s.authority_regularization = config.authority_regularization;
    s.torque_tolerance_nm = config.torque_tolerance_nm;
    s.vertical_tolerance_n = config.vertical_tolerance_n;
    s.torque_pin = {.full = config.torque_tolerance_nm, .relative = config.relative_torque_tolerance,
                    .floor = config.torque_pin_floor_nm,};
    s.vertical_pin = {.full = config.vertical_tolerance_n, .relative = config.relative_vertical_tolerance,
                      .floor = config.vertical_pin_floor_n,};
    s.torque_weights = config.torque_weights;
    s.slew_thrust_floor_n = config.slew_thrust_floor_n;
    s.direction_epsilon_n = config.direction_epsilon_n;
    s.dt_s = dt_s;
    const auto n = static_cast<double>(s.facets);
    for (std::size_t f = 0; f < s.facets; ++f) {
        const double angle = 2.0 * std::numbers::pi * static_cast<double>(f) / n;
        s.facet_cos[f] = std::cos(angle);
        s.facet_sin[f] = std::sin(angle);
    }
    s.inscribe = std::cos(std::numbers::pi / n);
    set_deadband(config, s);
    return s;
}

const exosuit_thruster_state &slot_state(const exosuit_thrusters &t, std::size_t i) noexcept {
    const std::array<const exosuit_thruster_state *, kThrusterSlots> slots{&t.boot_l, &t.boot_r, &t.palm_l, &t.palm_r};
    return *slots[i];
}

exosuit_thruster_state &slot_state(exosuit_thrusters &t, std::size_t i) noexcept {
    const std::array<exosuit_thruster_state *, kThrusterSlots> slots{&t.boot_l, &t.boot_r, &t.palm_l, &t.palm_r};
    return *slots[i];
}

const exosuit_thruster_setpoint &slot_setpoint(const exosuit_thruster_setpoints &s, std::size_t i) noexcept {
    const std::array<const exosuit_thruster_setpoint *, kThrusterSlots> slots{&s.boot_l, &s.boot_r, &s.palm_l,
                                                                              &s.palm_r,};
    return *slots[i];
}

exosuit_thruster_setpoint &slot_setpoint(exosuit_thruster_setpoints &s, std::size_t i) noexcept {
    const std::array<exosuit_thruster_setpoint *, kThrusterSlots> slots{&s.boot_l, &s.boot_r, &s.palm_l, &s.palm_r};
    return *slots[i];
}

bool unit(Vec3 v) noexcept { return finite(v) && std::abs(norm(v) - 1.0) <= kUnitTolerance; }

bool unit(Quat q) noexcept { return finite(q) && std::abs(norm(q) - 1.0) <= kUnitTolerance; }

bool thruster_valid(const exosuit_thruster_state &t, double direction_epsilon_n, double dt_s) noexcept {
    return finite(t.lever_m) && unit(t.neutral_axis) && t.cone_half_angle_rad > 0.0 &&
           t.cone_half_angle_rad < std::numbers::pi / 2.0 && std::isfinite(t.max_thrust_n) &&
           t.max_thrust_n > direction_epsilon_n && t.gimbal_rate_rad_s * dt_s < std::numbers::pi / 2.0 &&
           std::isfinite(t.min_thrust_n) && t.min_thrust_n >= 0.0 && t.min_thrust_n <= t.max_thrust_n &&
           finite_positive(t.max_thrust_slew_n_per_s) && finite_positive(t.gimbal_rate_rad_s) &&
           std::isfinite(t.time_constant_s) && t.time_constant_s >= 0.0;
}

double lag_share(double time_constant_s, double dt_s) noexcept {
    return time_constant_s > 0.0 ? -std::expm1(-dt_s / time_constant_s) : 1.0;
}

double thrust_step_n(const exosuit_thruster_state &t, double dt_s) noexcept { return t.max_thrust_slew_n_per_s * dt_s; }

double setpoint_window_n(const exosuit_thruster_state &t, double dt_s) noexcept {
    return thrust_step_n(t, dt_s) / lag_share(t.time_constant_s, dt_s);
}

double lateral_slope(double gimbal_step_rad) noexcept { return std::tan(gimbal_step_rad) / std::numbers::sqrt2; }

double cap_slope(double tan_cone, double inscribe) noexcept {
    const double tan_half = tan_cone / (1.0 + std::sqrt(1.0 + (tan_cone * tan_cone)));  // tan(theta / 2), exactly
    return tan_half / inscribe;
}

double inscribed_tan(double tan_cone, double inscribe) noexcept { return tan_cone * inscribe; }

double cap_fraction(double tan_cone, double inscribe) noexcept {
    const double kappa = cap_slope(tan_cone, inscribe);
    return 1.0 / std::sqrt(1.0 + (kappa * kappa));
}

CertifiedCone certified_cone(double cone_half_angle_rad, double deadband_axis_rad, double inscribe) noexcept {
    const double tan_cone = std::tan(cone_half_angle_rad);
    const double inscribed = std::atan(inscribed_tan(tan_cone, inscribe));
    const double tight = inscribed - deadband_axis_rad;
    return {.tan_cone = std::tan(tight), .half_angle = tight, .sin_cone = std::sin(tight), .cos_cone = std::cos(tight), .cap_fraction = cap_fraction(tan_cone, inscribe),
            .floor_scale = 1.0 / std::cos(inscribed),};
}

double reserve_at(const exosuit_vertical_interval &iv, double lift_n, double rho_low, double rho_high) noexcept {
    if (!(iv.upper_n > iv.lower_n)) {
        return rho_low;
    }
    const double along = std::clamp((lift_n - iv.lower_n) / (iv.upper_n - iv.lower_n), 0.0, 1.0);
    return rho_low + ((rho_high - rho_low) * along);
}

namespace {

double need_at(LeverSpend spent, double lift_n) noexcept {
    if (!std::isfinite(spent.low_slope)) {
        return spent.eps_high_nm;  // a cone at the horizontal: only the T_q bound
    }
    return std::min(spent.eps_high_nm, kSqrt3 * spent.low_slope * std::max(lift_n, 0.0));
}

}  // namespace

double reserve_share(const std::array<exosuit_vertical_interval, kAuthorityTargets - 1> &torque_targets,
                     double low_n, double high_n, LeverSpend spent, double rho_low, double rho_high) noexcept {
    if (spent.eps_high_nm == 0.0) {
        return 0.0;  // no lever moved
    }
    const double bottom = std::min(low_n, high_n);
    const double top = std::max(low_n, high_n);
    const bool crosses = std::isfinite(spent.low_slope) && spent.low_slope > 0.0;
    const double cross = crosses ? spent.eps_high_nm / (kSqrt3 * spent.low_slope) : top;
    const std::array<double, 3> lifts{bottom, top, std::clamp(cross, bottom, top)};
    double share = 0.0;
    for (const exosuit_vertical_interval &iv : torque_targets) {
        for (const double f : lifts) {
            const double have = reserve_at(iv, f, rho_low, rho_high);
            share = std::max(share, have > 0.0 ? need_at(spent, f) / have : std::numeric_limits<double>::infinity());
        }
    }
    return share;
}

void certify(Plant &plant, const exosuit_thrusters &thrusters, const AllocationSettings &s) noexcept {
    for (std::size_t k = 0; k < plant.count; ++k) {
        Slot &slot = plant.slots[k];
        const CertifiedCone c = certified_cone(slot_state(thrusters, slot.index).cone_half_angle_rad,
                                               s.deadband_axis_rad[slot.index], s.inscribe);
        slot.tan_cone = c.tan_cone;
        slot.cap_fraction = c.cap_fraction;
        slot.min_thrust_n *= c.floor_scale;
    }
}

bool setpoint_valid(const exosuit_thruster_setpoint &s, const exosuit_thruster_state &t) noexcept {
    const double most = t.max_thrust_n * (1.0 + kUnitTolerance);
    return std::isfinite(s.thrust_n) && s.thrust_n >= 0.0 && s.thrust_n <= most && unit(s.direction);
}

std::uint64_t effective_mask(const exosuit_thrusters &t, std::uint64_t requested) noexcept {
    std::uint64_t mask = requested;
    for (std::size_t i = 0; i < kThrusterSlots; ++i) {
        mask |= slot_state(t, i).healthy ? 0U : (std::uint64_t{1} << i);
    }
    return mask;
}

Basis tangent_basis(Vec3 a) noexcept {
    const double ax = std::abs(a.x);
    const double ay = std::abs(a.y);
    const double az = std::abs(a.z);
    Vec3 k{.x = 1.0, .y = 0.0, .z = 0.0};
    if (ay < ax && ay <= az) {
        k = {.x = 0.0, .y = 1.0, .z = 0.0};
    } else if (az < ax && az < ay) {
        k = {.x = 0.0, .y = 0.0, .z = 1.0};
    }
    const Vec3 b1 = normalized(cross(k, a));
    return {.b1 = b1, .b2 = cross(a, b1)};
}

void build_plant(const exosuit_allocation_request &request, const AllocationSettings &s, Plant &plant) noexcept {
    plant.mask = effective_mask(request.thrusters, request.mask);
    plant.count = 0;
    for (std::size_t i = 0; i < kThrusterSlots; ++i) {
        if ((plant.mask & (std::uint64_t{1} << i)) == 0U) {
            plant.slots[plant.count] = slot_from(slot_state(request.thrusters, i), slot_setpoint(request.actual, i),
                                                 slot_setpoint(request.previous, i), s.dt_s);
            plant.slots[plant.count].index = i;
            ++plant.count;
        }
    }
    plant.up = request.up;
    plant.attitude = request.attitude;
    set_scales(plant);
}

void build_authority_plant(const exosuit_authority_request &request, Plant &plant) noexcept {
    plant.mask = effective_mask(request.thrusters, request.mask);
    plant.count = 0;
    const exosuit_thruster_setpoint none{.thrust_n = 0.0, .direction = kUp};
    for (std::size_t i = 0; i < kThrusterSlots; ++i) {
        if ((plant.mask & (std::uint64_t{1} << i)) == 0U) {
            plant.slots[plant.count] = slot_from(slot_state(request.thrusters, i), none, none, 0.0);
            plant.slots[plant.count].index = i;
            ++plant.count;
        }
    }
    plant.up = request.up;
    plant.attitude = request.attitude;
    set_scales(plant);
}

QpVector wrench_row(const Plant &plant, Vec3 force_dir, Vec3 torque_dir) noexcept {
    QpVector row{};
    for (std::size_t k = 0; k < plant.count; ++k) {
        const Slot &slot = plant.slots[k];
        // torque_dir . (lever x f) = f . (torque_dir x lever)
        const Vec3 c = (force_dir + cross(torque_dir, slot.lever)) * slot.max_thrust_n;
        row[(3 * k) + 0] = c.x;
        row[(3 * k) + 1] = c.y;
        row[(3 * k) + 2] = c.z;
    }
    return row;
}

double row_scale(const QpVector &row, std::size_t vars) noexcept {
    double sq = 0.0;
    for (std::size_t i = 0; i < vars; ++i) {
        sq += row[i] * row[i];
    }
    return sq > 0.0 ? 1.0 / std::sqrt(sq) : 1.0;
}

double row_dot(const QpVector &row, const QpVector &x, std::size_t vars) noexcept {
    double sum = 0.0;
    for (std::size_t i = 0; i < vars; ++i) {
        sum += row[i] * x[i];
    }
    return sum;
}

void add_inequality(QpProblem &p, const QpVector &row, double rhs) noexcept {
    QpVector scaled = row;
    normalize(scaled, rhs, p.vars);
    for (std::size_t i = 0; i < p.vars; ++i) {
        p.in_rows[at(p.inequalities, i)] = scaled[i];
    }
    p.in_rhs[p.inequalities] = rhs;
    ++p.inequalities;
}

void add_equality(QpProblem &p, const QpVector &row, double rhs) noexcept {
    QpVector scaled = row;
    normalize(scaled, rhs, p.vars);
    for (std::size_t i = 0; i < p.vars; ++i) {
        p.eq_rows[at(p.equalities, i)] = scaled[i];
    }
    p.eq_rhs[p.equalities] = rhs;
    ++p.equalities;
}

void add_thruster_rows(QpProblem &p, const Plant &plant, const AllocationSettings &s, bool with_slew) noexcept {
    for (std::size_t k = 0; k < plant.count; ++k) {
        add_cone_rows(p, plant.slots[k], k, s);
        if (with_slew) {
            add_slew_rows(p, plant.slots[k], k, s);
        }
    }
}

Vec3 least_force(const Slot &slot, const AllocationSettings &s) noexcept {
    const double axial = dot(slot.axis, slot.held);
    const Vec3 side = slot.held - (slot.axis * axial);
    const double lean = norm(side);
    const double reach = inscribed_tan(slot.tan_cone, s.inscribe);
    const bool inside = axial > 0.0 && lean <= reach * axial;
    const Vec3 nearest = lean > 0.0 ? normalized(slot.axis + (side * (reach / lean))) : slot.axis;
    const Vec3 direction = inside ? slot.held : nearest;
    const double along = dot(slot.held, direction);
    const double fallen = std::max(slot.actual_thrust_n - slot.window_n, 0.0);
    const double by_window = along > 0.0 ? fallen / along : 0.0;  // turned over: no force meets the rows anyway
    return direction * std::max(by_window, slot.min_thrust_n / dot(slot.axis, direction));
}

double reachable_lift_limit_n(const Plant &plant, const AllocationSettings &s, double limit_n) noexcept {
    double least = 0.0;
    for (std::size_t k = 0; k < plant.count; ++k) {
        least += dot(plant.up, least_force(plant.slots[k], s));
    }
    return std::max(limit_n, least + s.vertical_tolerance_n);
}

QpVector previous_vars(const Plant &plant) noexcept {
    QpVector x{};
    for (std::size_t k = 0; k < plant.count; ++k) {
        const Slot &slot = plant.slots[k];
        const Vec3 v = slot.previous_force * (1.0 / slot.max_thrust_n);
        x[(3 * k) + 0] = v.x;
        x[(3 * k) + 1] = v.y;
        x[(3 * k) + 2] = v.z;
    }
    return x;
}

namespace {

// row <- row - (its part along the basis).
void remove_basis_part(const WrenchBasis &basis, QpVector &row, std::size_t vars) noexcept {
    for (std::size_t m = 0; m < basis.rank; ++m) {
        const double along = row_dot(basis.rows[m], row, vars);
        for (std::size_t i = 0; i < vars; ++i) {
            row[i] -= along * basis.rows[m][i];
        }
    }
}

void scale_row(QpVector &row, double by, std::size_t vars) noexcept {
    for (std::size_t i = 0; i < vars; ++i) {
        row[i] *= by;
    }
}

// Adds `row` (newtons, or newton-metres) to the basis by Gram-Schmidt, two passes. It is brought to unit length first,
// so what is left of it is a ratio without units: under kUnitTolerance the row depends on the basis. A row under
// kUnitTolerance of the force scale is a zero row (a point mass's torque), as in set_scales.
void add_to_basis(WrenchBasis &basis, QpVector row, double force_scale, std::size_t vars) noexcept {
    const double length = std::sqrt(row_dot(row, row, vars));
    if (!(length > kUnitTolerance * force_scale)) {
        return;
    }
    scale_row(row, 1.0 / length, vars);
    remove_basis_part(basis, row, vars);
    remove_basis_part(basis, row, vars);
    const double left = std::sqrt(row_dot(row, row, vars));
    if (!(left > kUnitTolerance)) {
        return;
    }
    scale_row(row, 1.0 / left, vars);
    basis.rows[basis.rank] = row;
    ++basis.rank;
}

}  // namespace

WrenchBasis wrench_basis(const Plant &plant) noexcept {
    WrenchBasis basis;
    const std::size_t vars = 3 * plant.count;
    for (const Vec3 axis : detail::kWorldAxes) {
        add_to_basis(basis, wrench_row(plant, axis, kZero), plant.force_scale, vars);
    }
    for (const Vec3 axis : detail::kWorldAxes) {
        add_to_basis(basis, wrench_row(plant, kZero, axis), plant.force_scale, vars);
    }
    return basis;
}

QpVector without_null_space(const Plant &plant, const QpVector &x, double share) noexcept {
    const std::size_t vars = 3 * plant.count;
    QpVector null_part = x;
    remove_basis_part(wrench_basis(plant), null_part, vars);
    QpVector out = x;
    for (std::size_t i = 0; i < vars; ++i) {
        out[i] -= share * null_part[i];
    }
    return out;
}

Wrench wrench_of(const Plant &plant, const QpVector &x) noexcept {
    Wrench w{.force = kZero, .torque = kZero};
    for (std::size_t k = 0; k < plant.count; ++k) {
        const Slot &slot = plant.slots[k];
        const Vec3 f = Vec3{.x = x[(3 * k) + 0], .y = x[(3 * k) + 1], .z = x[(3 * k) + 2]} * slot.max_thrust_n;
        w.force = w.force + f;
        w.torque = w.torque + cross(slot.lever, f);
    }
    return w;
}

}  // namespace exosuit
