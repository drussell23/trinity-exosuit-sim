// allocator.cpp -- the three allocation stages (allocator.hpp); the authority LPs are in authority.cpp.
// Compiled with -ffp-contract=off: strict IEEE-754 order in every build.
#include "exosuit/allocator.hpp"

#include "allocator_detail.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>

namespace exosuit {
namespace {

using detail::at;
using detail::bit;
using detail::clear_objective;
using detail::kWorldAxes;
using detail::max_abs;
using detail::reset;
using detail::scaled;

constexpr double kDtTolerance = 1e-12;  // relative

[[nodiscard]] Vec3 off_axis(Vec3 v, Vec3 up) noexcept { return v - (up * dot(v, up)); }

// The direction a masked slot reports: its held direction, or zero when that is not a unit vector.
[[nodiscard]] Vec3 held_or_zero(const exosuit_thruster_setpoint &actual) noexcept {
    return unit(actual.direction) ? actual.direction : kZero;
}

// Every slot zero thrust with its held direction: what a masked slot always reports (lock 3).
void zero_setpoints(const exosuit_allocation_request &request, exosuit_thruster_setpoints &out) noexcept {
    for (std::size_t i = 0; i < kThrusterSlots; ++i) {
        exosuit_thruster_setpoint &sp = slot_setpoint(out, i);
        sp.thrust_n = 0.0;
        sp.direction = held_or_zero(slot_setpoint(request.actual, i));
    }
}

// INVALID_INPUT (step2_allocator.md §6): nothing is solved and each slot keeps its previous setpoint,
// unless the slot is masked or unhealthy, or its thruster or previous setpoint is itself not valid:
// that slot is zero thrust with its held direction.
void fallback_setpoints(const exosuit_allocation_request &request, const AllocationSettings &s,
                        exosuit_thruster_setpoints &out) noexcept {
    zero_setpoints(request, out);
    const std::uint64_t mask = effective_mask(request.thrusters, request.mask & kAllSlots);
    for (std::size_t i = 0; i < kThrusterSlots; ++i) {
        const exosuit_thruster_state &t = slot_state(request.thrusters, i);
        const exosuit_thruster_setpoint &previous = slot_setpoint(request.previous, i);
        const bool keep = (mask & (std::uint64_t{1} << i)) == 0U &&
                          thruster_valid(t, s.direction_epsilon_n, s.dt_s) && setpoint_valid(previous, t);
        if (keep) {
            slot_setpoint(out, i) = previous;
        }
    }
}

}  // namespace

Allocator::Allocator(const exosuit_flight_control_config &config, double control_dt_s) noexcept
    : settings_(settings_from(config, control_dt_s)) {}

bool Allocator::request_valid(const exosuit_allocation_request &request) const noexcept {
    if (request.mask > kAllSlots || !unit(request.up) || !unit(request.attitude) || !finite(request.force_n) ||
        !finite(request.torque_nm) || !std::isfinite(request.dt_s) || !std::isfinite(request.lift_limit_n) ||
        std::abs(request.dt_s - settings_.dt_s) > kDtTolerance * settings_.dt_s) {
        return false;
    }
    const std::uint64_t mask = effective_mask(request.thrusters, request.mask);
    for (std::size_t i = 0; i < kThrusterSlots; ++i) {
        const bool healthy = (mask & (std::uint64_t{1} << i)) == 0U;
        const exosuit_thruster_state &t = slot_state(request.thrusters, i);
        if (healthy && !(thruster_valid(t, settings_.direction_epsilon_n, settings_.dt_s) && setpoint_valid(slot_setpoint(request.actual, i), t) &&
                         setpoint_valid(slot_setpoint(request.previous, i), t))) {
            return false;
        }
    }
    return true;
}

exosuit_allocation_result Allocator::allocate(const exosuit_allocation_request &request) noexcept {
    exosuit_allocation_result out{};
    const bool valid = request_valid(request);
    if (valid) {
        build_plant(request, settings_, plant_);
    }
    if (!valid || !plant_.finite) {
        fallback_setpoints(request, settings_, out.setpoints);
        out.flags_mask = bit(EXOSUIT_ALLOCATION_FLAG_INVALID_INPUT);
        return out;
    }
    const QpVector best = run_stages(request, out);
    write_setpoints(request, best, out.stages_completed == 0, out);
    realize(out);
    return out;
}

// The rows every stage shares: each thruster's own, then the lift limit when there is one.
void Allocator::build_base_rows(const exosuit_allocation_request &request) noexcept {
    reset(problem_, 3 * plant_.count);
    add_thruster_rows(problem_, plant_, settings_, true);
    layout_ = plant_.mask;
    if (request.lift_limited) {
        add_inequality(problem_, wrench_row(plant_, plant_.up, kZero),
                       reachable_lift_limit_n(plant_, settings_, request.lift_limit_n));
        layout_ |= std::uint64_t{1} << kThrusterSlots;
    }
    base_rows_ = problem_.inequalities;
}

// The three stages in order on the shared thruster rows; the last completed stage's variables.
QpVector Allocator::run_stages(const exosuit_allocation_request &request, exosuit_allocation_result &out) noexcept {
    build_base_rows(request);
    const QpVector previous = previous_vars(plant_);
    const Wrench start = wrench_of(plant_, previous);
    // Stage 1 pulls toward last tick less a share of what cancels out; each later stage toward the one before.
    anchor_ = without_null_space(plant_, previous, settings_.null_space_share);
    Wrench pinned{.force = kZero, .torque = kZero};
    QpVector best{};
    for (std::size_t stage = 0; stage < kStages; ++stage) {
        const StageRun run = run_stage(stage, request, pinned);
        out.iterations += run.outcome.iterations;
        if (run.outcome.status != QpStatus::kOptimal) {
            const bool capped = run.outcome.status == QpStatus::kCapped;
            out.flags_mask |= bit(capped ? EXOSUIT_ALLOCATION_FLAG_CAPPED : EXOSUIT_ALLOCATION_FLAG_INFEASIBLE);
            break;
        }
        out.flags_mask |= residual_flags(stage, request, run.wrench);
        set_bands(stage, {.force = run.wrench.force - start.force, .torque = run.wrench.torque - start.torque},
                  out.flags_mask);
        pinned.torque = stage == 0 ? run.wrench.torque : pinned.torque;
        pinned.force = stage == 1 ? run.wrench.force : pinned.force;
        best = run.outcome.x;
        anchor_ = best;
        out.stages_completed = stage + 1;
    }
    return best;
}

Allocator::StageRun Allocator::run_stage(std::size_t stage, const exosuit_allocation_request &request,
                                         const Wrench &pinned) noexcept {
    clear_objective(problem_);
    problem_.inequalities = base_rows_;
    add_pins(stage, pinned);
    stage_objective(stage, request);
    // As the LPs: a cold stage takes its first hints from the stage before it, on the same base rows and
    // layout this tick (the pins come after the base rows, so the indices agree).
    if (stage > 0 && stage_warm_[stage].key != layout_ && stage_warm_[stage - 1].key == layout_) {
        stage_warm_[stage] = stage_warm_[stage - 1];
    }
    StageRun run;
    run.outcome = solver_.solve(problem_, stage_warm_[stage], layout_, settings_.max_iterations);
    run.wrench = wrench_of(plant_, run.outcome.x);
    return run;
}

// Stage 1: weighted torque error about the body axes; stage 2: vertical force; stage 3: horizontal force.
// Each objective is normalized by the torque or force scale, so the regularization is relative (C6).
void Allocator::stage_objective(std::size_t stage, const exosuit_allocation_request &request) noexcept {
    if (stage == 0) {
        const std::array<double, 3> weights{settings_.torque_weights.y, settings_.torque_weights.z,
                                            settings_.torque_weights.x,};  // body x pitch, y yaw, z roll
        const double inv = 1.0 / plant_.torque_scale;
        for (std::size_t k = 0; k < 3; ++k) {
            const Vec3 axis = rotate(plant_.attitude, kWorldAxes[k]);
            add_objective_row(scaled(wrench_row(plant_, kZero, axis), weights[k] * inv),
                              weights[k] * dot(axis, request.torque_nm) * inv);
        }
    } else if (stage == 1) {
        const double inv = 1.0 / plant_.force_scale;
        add_objective_row(scaled(wrench_row(plant_, plant_.up, kZero), inv), dot(plant_.up, request.force_n) * inv);
    } else {
        const double inv = 1.0 / plant_.force_scale;
        const Basis horizontal = tangent_basis(plant_.up);
        for (const Vec3 h : {horizontal.b1, horizontal.b2}) {
            add_objective_row(scaled(wrench_row(plant_, h, kZero), inv), dot(h, request.force_n) * inv);
        }
    }
    finish_objective(settings_.regularization, anchor_);
}

// The torque pin per world axis (step 3 §12, decision 1; pin_band): progress is stage 1's torque less the
// start's, so a small attainable torque (pitch from zero thrust, inverted) is never traded away whole.
// After stage 1, the torque bands from its progress; after stage 2, stage 3's vertical band by the same rule.
void Allocator::set_bands(std::size_t stage, const Wrench &progress, std::uint64_t flags) noexcept {
    if (stage == 0) {
        const bool unattained = (flags & bit(EXOSUIT_ALLOCATION_FLAG_TORQUE_UNATTAINED)) != 0U;
        const std::array<double, 3> moved{std::abs(progress.torque.x), std::abs(progress.torque.y),
                                          std::abs(progress.torque.z),};
        for (std::size_t k = 0; k < 3; ++k) {
            torque_band_[k] = pin_band(settings_.torque_pin, moved[k], unattained);
        }
    } else if (stage == 1) {
        const bool unattained = (flags & bit(EXOSUIT_ALLOCATION_FLAG_VERTICAL_UNATTAINED)) != 0U;
        vertical_band_ = pin_band(settings_.vertical_pin, std::abs(dot(plant_.up, progress.force)), unattained);
    }
}

// Stages 2 and 3 keep stage 1's torque within its band on every world axis; stage 3 also keeps stage 2's
// vertical force within its band.
void Allocator::add_pins(std::size_t stage, const Wrench &pinned) noexcept {
    if (stage >= 1) {
        for (std::size_t k = 0; k < 3; ++k) {
            const QpVector row = wrench_row(plant_, kZero, kWorldAxes[k]);
            const double held = dot(kWorldAxes[k], pinned.torque);
            add_inequality(problem_, row, torque_band_[k] + held);
            add_inequality(problem_, scaled(row, -1.0), torque_band_[k] - held);
        }
    }
    if (stage == 2) {
        const QpVector row = wrench_row(plant_, plant_.up, kZero);
        const double held = dot(plant_.up, pinned.force);
        add_inequality(problem_, row, vertical_band_ + held);
        add_inequality(problem_, scaled(row, -1.0), vertical_band_ - held);
    }
}

// Adds 1/2 (row . x - target)^2 to the objective.
void Allocator::add_objective_row(const QpVector &row, double target) noexcept {
    const std::size_t n = problem_.vars;
    for (std::size_t i = 0; i < n; ++i) {
        problem_.gradient[i] -= row[i] * target;
        for (std::size_t j = 0; j < n; ++j) {
            problem_.hessian[at(i, j)] += row[i] * row[j];
        }
    }
}

// Adds 1/2 eps |x - previous|^2.
void Allocator::finish_objective(double regularization, const QpVector &previous) noexcept {
    for (std::size_t i = 0; i < problem_.vars; ++i) {
        problem_.hessian[at(i, i)] += regularization;
        problem_.gradient[i] -= regularization * previous[i];
    }
}

std::uint64_t Allocator::residual_flags(std::size_t stage, const exosuit_allocation_request &request,
                                        const Wrench &got) const noexcept {
    if (stage == 0) {
        const bool missed = max_abs(got.torque - request.torque_nm) > settings_.torque_tolerance_nm;
        return missed ? bit(EXOSUIT_ALLOCATION_FLAG_TORQUE_UNATTAINED) : 0U;
    }
    if (stage == 1) {
        const bool missed = std::abs(dot(plant_.up, got.force - request.force_n)) > settings_.vertical_tolerance_n;
        return missed ? bit(EXOSUIT_ALLOCATION_FLAG_VERTICAL_UNATTAINED) : 0U;
    }
    const bool missed = norm(off_axis(got.force - request.force_n, plant_.up)) > settings_.vertical_tolerance_n;
    return missed ? bit(EXOSUIT_ALLOCATION_FLAG_HORIZONTAL_UNATTAINED) : 0U;
}

// Healthy slots from `x` (or, with no completed stage, the previous setpoints exactly as given, C3);
// masked slots zero with their held direction (lock 3). A force under direction_epsilon_n is zero
// thrust with the held direction, but only where zero is inside the slot's own limits (T_min 0, and the thrust
// able to fall to 0 within one window): elsewhere a snap would break the very bound verification checks.
void Allocator::write_setpoints(const exosuit_allocation_request &request, const QpVector &x, bool from_previous,
                                exosuit_allocation_result &out) const noexcept {
    zero_setpoints(request, out.setpoints);
    for (std::size_t k = 0; k < plant_.count; ++k) {
        const Slot &slot = plant_.slots[k];
        exosuit_thruster_setpoint &sp = slot_setpoint(out.setpoints, slot.index);
        if (from_previous) {
            sp = slot_setpoint(request.previous, slot.index);
            continue;
        }
        const Vec3 f = Vec3{.x = x[(3 * k) + 0], .y = x[(3 * k) + 1], .z = x[(3 * k) + 2]} * slot.max_thrust_n;
        const double thrust = norm(f);
        const bool zero_allowed = slot.min_thrust_n <= 0.0 && slot.actual_thrust_n <= slot.window_n;
        const bool snap = thrust < settings_.direction_epsilon_n && (zero_allowed || !(thrust > 0.0));
        sp.thrust_n = snap ? 0.0 : thrust;
        sp.direction = snap ? slot.held : f * (1.0 / thrust);
    }
}

// The force and torque the written setpoints make, about the centre of mass.
void Allocator::realize(exosuit_allocation_result &out) const noexcept {
    out.force_n = kZero;
    out.torque_nm = kZero;
    for (std::size_t k = 0; k < plant_.count; ++k) {
        const Slot &slot = plant_.slots[k];
        const exosuit_thruster_setpoint &sp = slot_setpoint(out.setpoints, slot.index);
        const Vec3 f = sp.direction * sp.thrust_n;
        out.force_n = out.force_n + f;
        out.torque_nm = out.torque_nm + cross(slot.lever, f);
    }
}

}  // namespace exosuit
