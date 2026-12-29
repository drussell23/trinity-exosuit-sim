// authority.cpp -- the authority LPs and their certificates (allocator.hpp; docs/specs/step4_mujoco_flight.md §4).
// Compiled with -ffp-contract=off: strict IEEE-754 order in every build.
#include "exosuit/allocator.hpp"

#include "allocator_detail.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <numbers>
#include <optional>

namespace exosuit {
namespace {

using detail::at;
using detail::bit;
using detail::kBodyX;
using detail::kBodyY;
using detail::kBodyZ;
using detail::kWorldAxes;
using detail::max_abs;
using detail::reset;
using detail::same_quat;
using detail::same_ratings;
using detail::scaled;

// The one encoding of a target with no interval, solved infeasible or left unsolved after a truncation: finite,
// so every output stays finite, and never feasible, so nothing reads its bounds.
constexpr exosuit_vertical_interval kNoInterval{.lower_n = 0.0, .upper_n = 0.0, .feasible = false};

// The body axis and sign of each authority target: none, +-roll, +-pitch, +-yaw.
struct Target {
    Vec3 axis;
    double sign;
};
constexpr std::array<Target, kAuthorityTargets> kTargets{{{.axis = kZero, .sign = 0.0},
                                                          {.axis = kBodyZ, .sign = 1.0},
                                                          {.axis = kBodyZ, .sign = -1.0},
                                                          {.axis = kBodyX, .sign = 1.0},
                                                          {.axis = kBodyX, .sign = -1.0},
                                                          {.axis = kBodyY, .sign = 1.0},
                                                          {.axis = kBodyY, .sign = -1.0},},};

[[nodiscard]] exosuit_vertical_interval &interval(exosuit_authority_result &r, std::size_t target) noexcept {
    const std::array<exosuit_vertical_interval *, kAuthorityTargets> slots{
        &r.zero_torque, &r.roll_pos, &r.roll_neg, &r.pitch_pos, &r.pitch_neg, &r.yaw_pos, &r.yaw_neg,};
    return *slots[target];
}

[[nodiscard]] const exosuit_vertical_interval &interval(const exosuit_authority_result &r, std::size_t target) noexcept {
    return interval(const_cast<exosuit_authority_result &>(r), target);  // NOLINT(cppcoreguidelines-pro-type-const-cast)
}

[[nodiscard]] bool healthy(std::uint64_t mask, std::size_t i) noexcept { return (mask & (std::uint64_t{1} << i)) == 0U; }

// The angle between two unit vectors, exact near 0 (atan2 of |a x b| over a . b).
[[nodiscard]] double angle_between(Vec3 a, Vec3 b) noexcept { return std::atan2(norm(cross(a, b)), dot(a, b)); }

// The cone-aware lever term of one slot (step4 §4.1): the largest |dr x u| over the unit u in cone(a0, theta_q),
// so |dr x f| <= |f| term for every certified force f. With phi the angle between the line of dr and a0 (in
// [0, pi/2]), it is |dr| sin(phi + theta_q) = |dr_perp| cos(theta_q) + |dr_par| sin(theta_q), or |dr| once the
// cone reaches a direction perpendicular to dr (phi + theta_q >= pi/2). Never above the plain |dr|, nor above
// the split bound |dr_perp| + |dr_par| sin(theta_q).
[[nodiscard]] double lever_term(Vec3 shift, Vec3 axis, double sin_cone, double cos_cone) noexcept {
    const double along = std::abs(dot(shift, axis));
    const double across = norm(shift - (axis * dot(shift, axis)));
    const bool reaches_perpendicular = (along * cos_cone) <= (across * sin_cone);  // tan(phi) >= cot(theta_q)
    return reaches_perpendicular ? norm(shift) : (across * cos_cone) + (along * sin_cone);
}

// `v` turned about the unit `about` (perpendicular to it) by `angle`: exact unit length, no renormalisation.
[[nodiscard]] Vec3 turned(Vec3 v, Vec3 about, double angle) noexcept {
    return (v * std::cos(angle)) + (cross(about, v) * std::sin(angle));
}

// Everything but the levers and axes a certificate must match exactly: the reserve, up, attitude and ratings.
[[nodiscard]] bool same_fixed(const exosuit_authority_request &a, const exosuit_authority_request &b,
                              std::uint64_t mask) noexcept {
    bool same = a.moment_reserve_nm == b.moment_reserve_nm && max_abs(a.up - b.up) == 0.0 &&
                same_quat(a.attitude, b.attitude);
    for (std::size_t i = 0; same && i < kThrusterSlots; ++i) {
        same = !healthy(mask, i) || same_ratings(slot_state(a.thrusters, i), slot_state(b.thrusters, i));
    }
    return same;
}

// Every healthy lever and axis bit-identical: what an exact (uncertified) result serves.
[[nodiscard]] bool same_geometry(const exosuit_authority_request &a, const exosuit_authority_request &b,
                                 std::uint64_t mask) noexcept {
    bool same = true;
    for (std::size_t i = 0; same && i < kThrusterSlots; ++i) {
        const exosuit_thruster_state &x = slot_state(a.thrusters, i);
        const exosuit_thruster_state &y = slot_state(b.thrusters, i);
        same = !healthy(mask, i) || (max_abs(x.lever_m - y.lever_m) == 0.0 && max_abs(x.neutral_axis - y.neutral_axis) == 0.0);
    }
    return same;
}

}  // namespace

bool Allocator::authority_valid(const exosuit_authority_request &request) const noexcept {
    if (request.mask > kAllSlots || !unit(request.up) || !unit(request.attitude) ||
        !std::isfinite(request.moment_reserve_nm) || request.moment_reserve_nm < 0.0) {
        return false;
    }
    const std::uint64_t mask = effective_mask(request.thrusters, request.mask);
    for (std::size_t i = 0; i < kThrusterSlots; ++i) {
        if (healthy(mask, i) && !thruster_valid(slot_state(request.thrusters, i), settings_.direction_epsilon_n, settings_.dt_s)) {
            return false;
        }
    }
    return true;
}

// The serve: a certificate whose deadband holds the live pose, else a solve now (FORCED). A mask change, or a solve
// now on any mask, ends the refresh in flight (step4 §4.2).
exosuit_authority_result Allocator::authority(const exosuit_authority_request &request) noexcept {
    exosuit_authority_result out{};
    const bool valid = authority_valid(request);
    if (valid) {
        build_authority_plant(request, now_.plant);
    }
    if (!valid || !now_.plant.finite) {
        out.flags_mask = bit(EXOSUIT_ALLOCATION_FLAG_INVALID_INPUT);
        return out;
    }
    const std::uint64_t mask = now_.plant.mask;
    if (refresh_.active && refresh_.mask != mask) {
        abort_refresh();
    }
    Use used{};
    if (serves(certificates_[mask], request, used)) {
        out = served(certificates_[mask], request, used);
    } else {
        abort_refresh();
        out = solve_now(request);
        out.flags_mask |= bit(EXOSUIT_ALLOCATION_FLAG_AUTHORITY_FORCED);
    }
    last_request_ = request;
    have_last_ = true;
    return out;
}

exosuit_authority_result Allocator::exact_authority(const exosuit_authority_request &request) noexcept {
    exosuit_authority_result out{};
    const bool valid = authority_valid(request);
    if (valid) {
        build_authority_plant(request, now_.plant);
    }
    if (!valid || !now_.plant.finite) {
        out.flags_mask = bit(EXOSUIT_ALLOCATION_FLAG_INVALID_INPUT);
        return out;
    }
    return run_now(request, false);
}

std::optional<double> Allocator::zero_torque_lift(const exosuit_authority_request &request) noexcept {
    if (!authority_valid(request)) {
        return std::nullopt;
    }
    AuthorityRun run{};
    begin_run(now_, run, request, false);
    std::uint64_t iterations = 0;
    step_run(now_, run, 1, iterations);  // U_0 is the first of the LPs
    const bool capped = (run.result.flags_mask & bit(EXOSUIT_ALLOCATION_FLAG_CAPPED)) != 0U;
    return capped || !now_.plant.finite ? std::nullopt : std::optional<double>(run.result.zero_torque.upper_n);
}

void Allocator::prime(exosuit_authority_request armed) noexcept {
    for (std::uint64_t mask = 0; mask < kMaskCount; ++mask) {
        armed.mask = mask;
        (void)authority(armed);
    }
}

// rho: the reserve inflation a mask's certificate is solved with. A suit that holds no reserve (POINT_MASS, S1) has
// no levers and inflates nothing: its certificate serves only its own levers.
double Allocator::inflation_nm(const exosuit_authority_request &request, std::uint64_t mask) const noexcept {
    if (request.moment_reserve_nm <= 0.0) {
        return 0.0;
    }
    return mask == 0U ? settings_.deadband_torque_nm : settings_.deadband_faulted_torque_nm;
}

double Allocator::low_inflation_nm(const exosuit_authority_request &request, std::uint64_t mask) const noexcept {
    return std::min(settings_.deadband_low_torque_nm, inflation_nm(request, mask));
}

bool Allocator::serves(const Certificate &c, const exosuit_authority_request &request, Use &used) const noexcept {
    const std::uint64_t mask = now_.plant.mask;
    if (!c.filled || !same_fixed(c.anchor, request, mask)) {
        return false;
    }
    return c.robust ? within_deadband(c, request, used) : same_geometry(c.anchor, request, mask);
}

// step4 §4.1: every healthy axis within its delta_a of the anchor's, and the lever budget unspent.
bool Allocator::within_deadband(const Certificate &c, const exosuit_authority_request &request,
                                Use &used) const noexcept {
    const Spend spent = spend(c, request.thrusters, c.anchor.thrusters);
    const double levers = lever_share(c, spent, request);
    used.nm = spent.eps_high_nm;
    used.share = std::max(levers, spent.axis_share);
    return spent.axes_inside && levers <= 1.0;
}

Allocator::Spend Allocator::spend(const Certificate &c, const exosuit_thrusters &live,
                                  const exosuit_thrusters &from) const noexcept {
    Spend out{};
    double sum = 0.0;
    for (std::size_t i = 0; i < kThrusterSlots; ++i) {
        if (!healthy(now_.plant.mask, i)) {
            continue;
        }
        const exosuit_thruster_state &a = slot_state(live, i);
        const exosuit_thruster_state &b = slot_state(from, i);
        const double term = lever_term(a.lever_m - b.lever_m, b.neutral_axis, c.sin_cone[i], c.cos_cone[i]);
        sum += c.cap_n[i] * term;
        const bool lifts = c.lift[i] > 0.0;
        out.low_slope = term == 0.0 ? out.low_slope
                                    : std::max(out.low_slope, lifts ? term / c.lift[i] : std::numeric_limits<double>::infinity());
        const double angle = angle_between(a.neutral_axis, b.neutral_axis);
        out.axes_inside = out.axes_inside && angle <= settings_.deadband_axis_rad[i];
        out.axis_share = std::max(out.axis_share, settings_.deadband_axis_rad[i] > 0.0 ? angle / settings_.deadband_axis_rad[i] : 0.0);
    }
    out.eps_high_nm = kSqrt3 * sum;
    return out;
}

// The lever budget's spent share against this certificate's intervals (reserve_share, step4 §4.1).
double Allocator::lever_share(const Certificate &c, const Spend &spent,
                              const exosuit_authority_request &request) const noexcept {
    std::array<exosuit_vertical_interval, kAuthorityTargets - 1> targets{};
    for (std::size_t t = 1; t < kAuthorityTargets; ++t) {
        targets[t - 1] = interval(c.result, t);
    }
    return reserve_share(targets, c.result.min_holdable_n, c.result.vertical_authority_n,
                         {.eps_high_nm = spent.eps_high_nm, .low_slope = spent.low_slope},
                         low_inflation_nm(request, now_.plant.mask), inflation_nm(request, now_.plant.mask));
}

Allocator::Certificate Allocator::certificate(const exosuit_authority_request &anchor,
                                              const exosuit_authority_result &result, bool robust) const noexcept {
    Certificate c{.filled = true, .robust = robust, .anchor = anchor, .result = result};
    for (std::size_t i = 0; i < kThrusterSlots; ++i) {
        const exosuit_thruster_state &t = slot_state(anchor.thrusters, i);
        const CertifiedCone cone = certified_cone(t.cone_half_angle_rad, settings_.deadband_axis_rad[i], settings_.inscribe);
        c.cap_n[i] = t.max_thrust_n * cone.cap_fraction;
        c.sin_cone[i] = cone.sin_cone;
        c.cos_cone[i] = cone.cos_cone;
        c.lift[i] = std::cos(angle_between(t.neutral_axis, anchor.up) + cone.half_angle);
    }
    return c;
}

exosuit_authority_result Allocator::served(const Certificate &c, const exosuit_authority_request &request,
                                           Use used) noexcept {
    exosuit_authority_result out = c.result;
    out.iterations = 0;  // nothing solved for the serve itself
    out.deadband_used_nm = used.nm;
    if (c.robust) {
        advance_refresh(request, used, out);
    }
    return out;
}

// The certified LPs at the live pose; where they are infeasible (the land-now regime), the exact ones, served only
// at this geometry. A capped run is returned and kept by nothing.
exosuit_authority_result Allocator::solve_now(const exosuit_authority_request &request) noexcept {
    const std::uint64_t mask = now_.plant.mask;
    const std::uint64_t capped = bit(EXOSUIT_ALLOCATION_FLAG_CAPPED);
    const exosuit_authority_result robust = run_now(request, true);
    if ((robust.flags_mask & capped) != 0U) {
        return robust;
    }
    if (robust.zero_torque.feasible && robust.vertical_authority_n > 0.0) {
        certificates_[mask] = certificate(request, robust, true);
        return robust;
    }
    exosuit_authority_result exact = run_now(request, false);
    exact.iterations += robust.iterations;
    if ((exact.flags_mask & capped) == 0U) {
        certificates_[mask] = certificate(request, exact, false);
    }
    return exact;
}

exosuit_authority_result Allocator::run_now(const exosuit_authority_request &request, bool robust) noexcept {
    AuthorityRun run{};
    begin_run(now_, run, request, robust);
    step_run(now_, run, kAuthorityLps, run.result.iterations);
    finish_run(run, robust);
    return run.result;
}

// step4 §4.2: from the trigger on, the next certificate's LPs, refresh_lps_per_tick a call; done, it takes over only
// if the live pose is inside its deadband.
void Allocator::advance_refresh(const exosuit_authority_request &request, Use used,
                                exosuit_authority_result &out) noexcept {
    if (!refresh_.active && refresh_due(request, used)) {
        start_refresh(extrapolated(request));
    }
    if (!refresh_.active) {
        return;
    }
    step_run(refresh_work_, refresh_.run, settings_.refresh_lps_per_tick, out.iterations);
    if (refresh_.run.done) {
        finish_refresh(request, out);
    }
}

// The trigger: a budget's share (levers or axes, whichever is further spent) past refresh_trigger_fraction, or the
// certificate's predicted life left (at last tick's rate) too short for a refresh to finish, plus refresh_lead_ticks.
bool Allocator::refresh_due(const exosuit_authority_request &request, Use used) const noexcept {
    if (used.share >= settings_.refresh_trigger_fraction) {
        return true;
    }
    double lever_step = 0.0;
    const double life = one_tick_life(certificates_[now_.plant.mask], request, lever_step);
    const auto per_tick = static_cast<double>(settings_.refresh_lps_per_tick);
    const double refresh_ticks = std::ceil(static_cast<double>(kAuthorityLps) / per_tick);
    return life > 0.0 && (1.0 - used.share) * life <= refresh_ticks + settings_.refresh_lead_ticks;
}

void Allocator::finish_refresh(const exosuit_authority_request &request, exosuit_authority_result &out) noexcept {
    finish_run(refresh_.run, true);
    const exosuit_authority_result &next = refresh_.run.result;
    const bool usable = (next.flags_mask & bit(EXOSUIT_ALLOCATION_FLAG_CAPPED)) == 0U && next.zero_torque.feasible &&
                        next.vertical_authority_n > 0.0;
    const Certificate candidate = certificate(refresh_.anchor, next, true);
    abort_refresh();
    if (!usable) {
        return;  // the current certificate serves on; the trigger starts another
    }
    Use used{};
    if (!within_deadband(candidate, request, used)) {
        start_refresh(request);  // the swing left the anchor behind: again, from the live pose
        return;
    }
    const std::uint64_t iterations = out.iterations;
    certificates_[now_.plant.mask] = candidate;
    out = candidate.result;
    out.iterations = iterations + candidate.result.iterations;
    out.deadband_used_nm = used.nm;
    out.flags_mask |= bit(EXOSUIT_ALLOCATION_FLAG_AUTHORITY_REFRESHED);
}

void Allocator::start_refresh(const exosuit_authority_request &anchor) noexcept {
    refresh_.active = true;
    refresh_.mask = now_.plant.mask;
    refresh_.anchor = anchor;
    begin_run(refresh_work_, refresh_.run, anchor, true);
}

// Deterministic: the buffer marked empty and its LP index reset; nothing freed or allocated.
void Allocator::abort_refresh() noexcept {
    refresh_.active = false;
    refresh_.run = AuthorityRun{};
}

// The next anchor (step4 §4.2, refinement 2): the pose carried half the next certificate's predicted life on at
// last tick's rate, levers linearly and axes on the sphere, each shift capped at max_extrap_fraction of its
// budget, so a turnaround overshoots by at most that share of it.
exosuit_authority_request Allocator::extrapolated(const exosuit_authority_request &request) const noexcept {
    exosuit_authority_request next = request;
    double lever_step = 0.0;
    const double half = 0.5 * one_tick_life(certificates_[now_.plant.mask], request, lever_step);
    if (!have_last_ || !(half > 0.0)) {
        return next;
    }
    const double lever_scale = lever_step > 0.0 ? std::min(half, settings_.max_extrap_fraction / lever_step) : 0.0;
    for (std::size_t i = 0; i < kThrusterSlots; ++i) {
        exosuit_thruster_state &t = slot_state(next.thrusters, i);
        const exosuit_thruster_state &before = slot_state(last_request_.thrusters, i);
        if (!healthy(now_.plant.mask, i)) {
            continue;
        }
        t.lever_m = t.lever_m + ((t.lever_m - before.lever_m) * lever_scale);
        const Vec3 about = cross(before.neutral_axis, t.neutral_axis);
        const double turn = std::min(half * angle_between(before.neutral_axis, t.neutral_axis),
                                     settings_.max_extrap_fraction * settings_.deadband_axis_rad[i]);
        t.neutral_axis = norm(about) > 0.0 ? turned(t.neutral_axis, about * (1.0 / norm(about)), turn) : t.neutral_axis;
    }
    return next;
}

// The ticks a certificate lasts at last tick's rate: one over the larger share of a budget one tick spends, levers or
// axes (k = min(k_levers, k_axes); 0 with no motion or no previous call). lever_step: one tick's lever share.
double Allocator::one_tick_life(const Certificate &c, const exosuit_authority_request &request,
                                double &lever_step) const noexcept {
    if (!have_last_) {
        return 0.0;
    }
    const Spend step = spend(c, request.thrusters, last_request_.thrusters);
    lever_step = lever_share(c, step, request);
    const double fastest = std::max(lever_step, step.axis_share);
    return fastest > 0.0 && std::isfinite(fastest) ? 1.0 / fastest : 0.0;
}

// A run's plant and rows at `request`: certified (tightened cones and caps, reserve R + rho) or exact.
void Allocator::begin_run(AuthorityWork &w, AuthorityRun &run, const exosuit_authority_request &request,
                          bool robust) noexcept {
    build_authority_plant(request, w.plant);
    if (robust) {
        certify(w.plant, request.thrusters, settings_);
    }
    w.reserve_nm = request.moment_reserve_nm + (robust ? inflation_nm(request, w.plant.mask) : 0.0);
    w.low_reserve_nm = request.moment_reserve_nm + (robust ? low_inflation_nm(request, w.plant.mask) : 0.0);
    run = AuthorityRun{};
    for (std::size_t t = 0; t < kAuthorityTargets; ++t) {
        interval(run.result, t) = kNoInterval;
    }
    if (!build_authority_problem(w)) {
        run.done = true;
        run.feasible = false;
    }
}

// Up to `lps` of the run's LPs. The first infeasible U_s ends it (decision 2's second pruning): A_v is 0 by S4
// whatever the rest would give, so they are left unsolved and flagged; a failed U_s's L_s is not solved.
void Allocator::step_run(AuthorityWork &w, AuthorityRun &run, std::size_t lps, std::uint64_t &iterations) noexcept {
    for (std::size_t n = 0; n < lps && !run.done; ++n) {
        const std::size_t target = run.next_lp / 2;
        const bool upper = run.next_lp % 2 == 0;
        set_target(w, target, upper ? w.reserve_nm : w.low_reserve_nm);
        QpStatus status = QpStatus::kInfeasible;
        const double value = solve_lp(w, run.next_lp, status, iterations);
        exosuit_vertical_interval &iv = interval(run.result, target);
        run.result.flags_mask |= status == QpStatus::kCapped ? bit(EXOSUIT_ALLOCATION_FLAG_CAPPED) : 0U;
        if (status != QpStatus::kOptimal) {
            iv = kNoInterval;
            run.done = true;
            run.feasible = false;
            run.result.flags_mask |= target + 1 < kAuthorityTargets ? bit(EXOSUIT_ALLOCATION_FLAG_AUTHORITY_TRUNCATED) : 0U;
            return;
        }
        iv = upper ? exosuit_vertical_interval{.lower_n = 0.0, .upper_n = value, .feasible = false}
                   : exosuit_vertical_interval{.lower_n = value, .upper_n = iv.upper_n, .feasible = true};
        ++run.next_lp;
        run.done = run.next_lp == kAuthorityLps;
    }
}

// A_v = min_s U_s and L = max_s L_s. A certificate reports A_v,rob as its zero-torque bound too: its own U_0 is
// the anchor's, while A_v,rob <= A_v(g) <= U_0(g) at every pose it serves (step4 §4.1).
void Allocator::finish_run(AuthorityRun &run, bool robust) noexcept {
    exosuit_authority_result &out = run.result;
    out.vertical_authority_n = run.feasible ? out.zero_torque.upper_n : 0.0;
    out.min_holdable_n = run.feasible ? out.zero_torque.lower_n : 0.0;
    for (std::size_t t = 1; run.feasible && t < kAuthorityTargets; ++t) {
        out.vertical_authority_n = std::min(out.vertical_authority_n, interval(out, t).upper_n);
        out.min_holdable_n = std::max(out.min_holdable_n, interval(out, t).lower_n);
    }
    if (robust && run.feasible) {
        out.zero_torque.upper_n = out.vertical_authority_n;
    }
}

// The rows all fourteen LPs share, and their one factorization (the Hessian is C5's eps * I):
// cones and thrust bounds (no slew: the barrier's reaction time covers it), no horizontal force,
// and three torque rows whose right-hand sides each target sets.
bool Allocator::build_authority_problem(AuthorityWork &w) noexcept {
    reset(w.problem, 3 * w.plant.count);
    add_thruster_rows(w.problem, w.plant, settings_, false);
    const Basis horizontal = tangent_basis(w.plant.up);
    add_equality(w.problem, wrench_row(w.plant, horizontal.b1, kZero), 0.0);
    add_equality(w.problem, wrench_row(w.plant, horizontal.b2, kZero), 0.0);
    for (std::size_t k = 0; k < 3; ++k) {
        const QpVector row = wrench_row(w.plant, kZero, kWorldAxes[k]);
        w.torque_scale[k] = row_scale(row, w.problem.vars);
        add_equality(w.problem, row, 0.0);
    }
    for (std::size_t i = 0; i < w.problem.vars; ++i) {
        w.problem.hessian[at(i, i)] = settings_.authority_regularization;
    }
    w.objective = scaled(wrench_row(w.plant, w.plant.up, kZero), 1.0 / w.plant.force_scale);
    return w.solver.prepare(w.problem);
}

void Allocator::set_target(AuthorityWork &w, std::size_t target, double reserve_nm) noexcept {
    const Vec3 torque = rotate(w.plant.attitude, kTargets[target].axis) * (kTargets[target].sign * reserve_nm);
    for (std::size_t k = 0; k < 3; ++k) {
        w.problem.eq_rhs[2 + k] = dot(kWorldAxes[k], torque) * w.torque_scale[k];
    }
}

// max (lp even) or min (lp odd) of the vertical force, solved as the regularized QP of C5 with a unit objective.
double Allocator::solve_lp(AuthorityWork &w, std::size_t lp, QpStatus &status, std::uint64_t &iterations) noexcept {
    const bool maximize = lp % 2 == 0;
    for (std::size_t i = 0; i < w.problem.vars; ++i) {
        w.problem.gradient[i] = maximize ? -w.objective[i] : w.objective[i];
    }
    // Each mask keeps its own sets (decision 2: never another mask's). A cold LP (a mask not solved before, as
    // at prime()) takes its first hints from that mask's zero-torque LP of the same sense, solved moments ago
    // on the same rows. Hints only order the method's picks; the optimum is the same.
    std::array<QpWarmStart, kAuthorityLps> &sets = lp_warm_[w.plant.mask];
    if (sets[lp].key != w.plant.mask && lp >= 2 && sets[lp % 2].key == w.plant.mask) {
        sets[lp] = sets[lp % 2];
    }
    const QpOutcome outcome = w.solver.resolve(w.problem, sets[lp], w.plant.mask, settings_.max_iterations);
    status = outcome.status;
    iterations += outcome.iterations;
    return row_dot(w.objective, outcome.x, w.problem.vars) * w.plant.force_scale;
}

}  // namespace exosuit
