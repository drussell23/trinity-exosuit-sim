// flight_pipeline.cpp -- the allocation half of SafetyLimiter::evaluate()
// (docs/specs/step3_limiter_pipeline.md §3): conditioning and the fault mask (lock 3), the vertical
// authority and the land-now rule (S4), the desired attitude and torque (§5), the allocation, its exact
// verification (§6) and the latched hold-and-scale (S7, lock 2). Allocation-free and noexcept.
#include "exosuit/allocation_geometry.hpp"
#include "exosuit/allocator.hpp"
#include "exosuit/attitude.hpp"
#include "exosuit/safety_limiter.hpp"
#include "exosuit/verification.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>

namespace exosuit {
namespace {

constexpr std::uint64_t flag(exosuit_allocation_flag f) noexcept { return std::uint64_t{1} << static_cast<unsigned>(f); }
constexpr std::uint64_t slot_bit(std::size_t i) noexcept { return std::uint64_t{1} << i; }

// A shortfall the allocation states (shaping), and a solve that produced nothing trustworthy (C3: the hold).
constexpr std::uint64_t kUnattained = flag(EXOSUIT_ALLOCATION_FLAG_TORQUE_UNATTAINED) |
                                      flag(EXOSUIT_ALLOCATION_FLAG_VERTICAL_UNATTAINED) |
                                      flag(EXOSUIT_ALLOCATION_FLAG_HORIZONTAL_UNATTAINED);
constexpr std::uint64_t kSolverFault = flag(EXOSUIT_ALLOCATION_FLAG_CAPPED) | flag(EXOSUIT_ALLOCATION_FLAG_INFEASIBLE) |
                                       flag(EXOSUIT_ALLOCATION_FLAG_INVALID_INPUT);
constexpr std::uint64_t kAuthorityFault = flag(EXOSUIT_ALLOCATION_FLAG_CAPPED) |
                                          flag(EXOSUIT_ALLOCATION_FLAG_INVALID_INPUT);

[[nodiscard]] Quat unit_quat(Quat q) noexcept {
    const double n = norm(q);
    return {.w = q.w / n, .x = q.x / n, .y = q.y / n, .z = q.z / n};
}

[[nodiscard]] Vec3 unit_vec(Vec3 v) noexcept { return v * (1.0 / norm(v)); }

[[nodiscard]] bool zero(Vec3 v) noexcept { return v.x == 0.0 && v.y == 0.0 && v.z == 0.0; }

// The ratings are fixed at arming: telemetry must repeat them bit for bit.
[[nodiscard]] bool same_ratings(const exosuit_thruster_state &a, const exosuit_thruster_state &b) noexcept {
    return a.cone_half_angle_rad == b.cone_half_angle_rad && a.max_thrust_n == b.max_thrust_n &&
           a.min_thrust_n == b.min_thrust_n && a.max_thrust_slew_n_per_s == b.max_thrust_slew_n_per_s &&
           a.gimbal_rate_rad_s == b.gimbal_rate_rad_s && a.time_constant_s == b.time_constant_s;
}

}  // namespace

bool SafetyLimiter::masked(std::size_t slot) const noexcept { return (mask_ & slot_bit(slot)) != 0U; }

bool SafetyLimiter::slot_valid(const exosuit_thruster_state &in, const exosuit_thruster_state &armed) const noexcept {
    const bool numbers = finite(in.lever_m) && finite(in.neutral_axis) && finite(in.measured_thrust_n);
    const bool near_unit = std::abs(norm(in.neutral_axis) - 1.0) <= flight_.unit_vector_tolerance;
    const bool lever_ok = geometry_ != EXOSUIT_THRUSTER_GEOMETRY_POINT_MASS || zero(in.lever_m);
    return numbers && near_unit && lever_ok && same_ratings(in, armed);
}

bool SafetyLimiter::thrusters_valid(const exosuit_suit_state &state) const noexcept {
    bool valid = true;
    for (std::size_t i = 0; i < kThrusterSlots; ++i) {
        valid = valid && slot_valid(slot_state(state.thrusters, i), slot_state(armed_, i));
    }
    return valid;
}

// LIVE: lock 4's inertia shield on J_c in the body frame. POINT_MASS never reads the inertia (S1).
bool SafetyLimiter::state_physical(const exosuit_suit_state &state) const noexcept {
    if (geometry_ == EXOSUIT_THRUSTER_GEOMETRY_POINT_MASS) {
        return true;
    }
    return inertia_physical(body_inertia(state.inertia_kgm2, rotation_of(state.attitude)), attitude_);
}

// Lock 3: this tick's thrusters as the allocator needs them. POINT_MASS reads the body-frame axes in last tick's
// ideal body (R_d(k-1)); LIVE reads the world axes as measured, and a held direction rides the measured body step.
void SafetyLimiter::condition(const exosuit_suit_state &state, Tick &tick) noexcept {
    const bool point_mass = geometry_ == EXOSUIT_THRUSTER_GEOMETRY_POINT_MASS;
    const Mat3 frame = point_mass ? body_prev_ : kIdentity;
    const Mat3 now = rotation_of(state.attitude);
    const Mat3 turn = point_mass || !have_body_ ? kIdentity : compose(now, transpose(body_prev_));
    for (std::size_t i = 0; i < kThrusterSlots; ++i) {
        condition_slot(state, i, frame, turn);
    }
    request_.previous = applied_;
    request_.mask = mask_;
    if (mask_ != 0U) {
        mark(tick, EXOSUIT_LIMIT_THRUSTER_FAULT);
    }
}

void SafetyLimiter::condition_slot(const exosuit_suit_state &state, std::size_t i, const Mat3 &frame,
                                   const Mat3 &turn) noexcept {
    const exosuit_thruster_state &in = slot_state(state.thrusters, i);
    exosuit_thruster_state &t = slot_state(request_.thrusters, i);
    t = in;
    t.neutral_axis = apply(frame, unit_vec(in.neutral_axis));
    if (geometry_ == EXOSUIT_THRUSTER_GEOMETRY_POINT_MASS) {
        t.time_constant_s = 0.0;  // a point mass makes its setpoint at once
    }
    if (!in.healthy) {
        mask_ |= slot_bit(i);
    }
    slot_setpoint(request_.actual, i) = condition_actual(i, t, in.measured_thrust_n, turn);  // world, both modes
    t.healthy = !masked(i);
}

// The direction a slot keeps when it makes no thrust of its own: its last applied one, carried by the body
// (lock 1), or its axis on the first tick.
Vec3 SafetyLimiter::held_direction(std::size_t i, const exosuit_thruster_state &t, const Mat3 &turn) const noexcept {
    return have_body_ ? unit_vec(apply(turn, slot_setpoint(applied_, i).direction)) : t.neutral_axis;
}

// A measured thrust over T_max by at most telemetry_clamp_tolerance_n is clamped to T_max; further over, or
// pointing outside the true cone by more than cone_reentry_margin_rad, the slot is masked (a thruster fault).
exosuit_thruster_setpoint SafetyLimiter::condition_actual(std::size_t i, const exosuit_thruster_state &t,
                                                          Vec3 measured, const Mat3 &turn) noexcept {
    const double size = stable_norm(measured);
    const Vec3 held = held_direction(i, t, turn);
    if (size > t.max_thrust_n + flight_.telemetry_clamp_tolerance_n) {
        mask_ |= slot_bit(i);
        return {.thrust_n = 0.0, .direction = held};
    }
    if (size <= flight_.direction_epsilon_n) {
        return {.thrust_n = size, .direction = held};
    }
    const Vec3 direction = measured * (1.0 / size);
    const double off_axis = std::acos(std::clamp(dot(direction, t.neutral_axis), -1.0, 1.0));
    if (off_axis > t.cone_half_angle_rad + flight_.cone_reentry_margin_rad) {
        mask_ |= slot_bit(i);
    }
    return {.thrust_n = std::min(size, t.max_thrust_n), .direction = direction};
}

// The LPs on this tick's conditioned thrusters. A point mass holds no moment reserve (S1): its seven targets are
// all the zero-torque one. A capped or refused LP keeps the last authority (0 before any).
// The authority is the masked suit's, upright: what it can hold and brake with once the attitude loop has it
// level, not what the pose it is passing through allows. A banked suit makes no zero-sideways force, and a leaning
// R_d makes less, yet neither is out of authority: solved in the pose, a recovery from a bank latched land-now.
// Solved in body coordinates with up the body's: POINT_MASS's thrusters ride R_d(k-1) (lock 1), LIVE's are
// measured in the world, in the body R.
exosuit_authority_request SafetyLimiter::authority_request(const exosuit_suit_state &state) const noexcept {
    const bool point_mass = geometry_ == EXOSUIT_THRUSTER_GEOMETRY_POINT_MASS;
    return authority_request_in(point_mass ? body_prev_ : rotation_of(state.attitude));
}

// The authority request with the thrusters taken back to the body frame by `frame` (identity at arming).
exosuit_authority_request SafetyLimiter::authority_request_in(const Mat3 &frame) const noexcept {
    const bool point_mass = geometry_ == EXOSUIT_THRUSTER_GEOMETRY_POINT_MASS;
    exosuit_authority_request q{.thrusters = request_.thrusters, .attitude = {.w = 1.0, .x = 0.0, .y = 0.0, .z = 0.0},
                                .up = kUp,
                                .moment_reserve_nm = point_mass ? 0.0 : envelope_.min_moment_reserve_nm, .mask = mask_,};
    for (std::size_t i = 0; i < kThrusterSlots; ++i) {
        exosuit_thruster_state &t = slot_state(q.thrusters, i);
        t.neutral_axis = unit_vec(apply_t(frame, t.neutral_axis));
        t.lever_m = apply_t(frame, t.lever_m);
    }
    return q;
}

void SafetyLimiter::update_authority(const exosuit_suit_state &state, Tick &tick) noexcept {
    const exosuit_authority_result r = allocator_.authority(authority_request(state));
    if ((r.flags_mask & kAuthorityFault) != 0U) {
        mark(tick, EXOSUIT_LIMIT_ALLOCATION);
        return;
    }
    take_authority(r);
}

void SafetyLimiter::take_authority(const exosuit_authority_result &r) noexcept {
    authority_ = {.vertical_n = r.vertical_authority_n, .lower_n = r.min_holdable_n,
                  .zero_torque_n = r.zero_torque.feasible ? r.zero_torque.upper_n : 0.0,
                  .deadband_used_nm = r.deadband_used_nm, .known = true,};
}

// S4: lower <= W <= A_v.
bool SafetyLimiter::reserve_holds() const noexcept {
    const double weight = vehicle_.mass_kg * vehicle_.gravity_m_s2;
    return authority_.lower_n <= weight && weight <= authority_.vertical_n;
}

// S4: the suit flies on only while it can hold its weight with the reserve. A certified interval is the live one
// narrowed, so before it lands the suit, the exact LPs at this pose decide (step4 §4.1: a deadband never
// manufactures a land-now verdict). A refused exact solve leaves the certified verdict standing.
void SafetyLimiter::apply_reserve_rule(const exosuit_suit_state &state) noexcept {
    if (landing_now_ || reserve_holds()) {
        return;
    }
    const exosuit_authority_result exact = allocator_.exact_authority(authority_request(state));
    if ((exact.flags_mask & kAuthorityFault) == 0U) {
        take_authority(exact);
    }
    if (!reserve_holds()) {
        landing_now_ = true;
        latch_failsafe(EXOSUIT_LIMIT_MOMENT_RESERVE);
    }
}

void SafetyLimiter::fly_thrusters(const exosuit_suit_state &state, Vec3 force, Tick &tick) noexcept {
    if (holding_) {
        hold_step(force);
    } else {
        const Mat3 rd = desired_attitude(force, command_.heading_rad, attitude_);
        Vec3 torque = kZero;
        if (geometry_ == EXOSUIT_THRUSTER_GEOMETRY_POINT_MASS) {
            turn_with_body(compose(rd, transpose(body_prev_)));  // lock 1: the gimbals ride the ideal body
            body_prev_ = rd;
            have_body_ = true;
        } else if (!wow_engaged_) {
            // Ground idle (step4 §3.2): the floor carries the attitude, so the ramp to idle asks no torque. Leveling
            // a body the floor will not let turn would hold thrust up for ever, or push it toward a tip.
            torque = desired_torque(state, rd);
        }
        allocate(state, force, torque, tick);
    }
    output_ = realized_force();
}

Vec3 SafetyLimiter::desired_torque(const exosuit_suit_state &state, const Mat3 &rd) const noexcept {
    const Mat3 r = rotation_of(state.attitude);
    return attitude_torque(r, rd, state.angular_velocity_rps, body_inertia(state.inertia_kgm2, r),
                           state.limb_torque_feedforward_nm, attitude_);
}

// Lock 1: the axes, the actual and the previous directions turn with the ideal body's step R_d(k) R_d(k-1)ᵀ.
void SafetyLimiter::turn_with_body(const Mat3 &turn) noexcept {
    for (std::size_t i = 0; i < kThrusterSlots; ++i) {
        exosuit_thruster_state &t = slot_state(request_.thrusters, i);
        t.neutral_axis = unit_vec(apply(turn, t.neutral_axis));
        exosuit_thruster_setpoint &a = slot_setpoint(request_.actual, i);
        a.direction = unit_vec(apply(turn, a.direction));
        exosuit_thruster_setpoint &p = slot_setpoint(request_.previous, i);
        p.direction = unit_vec(apply(turn, p.direction));
    }
}

// The step 2 allocator, then the exact check. A capped, infeasible or refused solve, or a setpoint that fails the
// check, latches the hold (S7) this same tick: nothing unverified reaches a thruster.
void SafetyLimiter::allocate(const exosuit_suit_state &state, Vec3 force, Vec3 torque, Tick &tick) noexcept {
    request_.force_n = force;
    request_.torque_nm = torque;
    request_.attitude = unit_quat(state.attitude);
    request_.up = kUp;
    request_.dt_s = control_dt_s_;
    const exosuit_allocation_result r = allocator_.allocate(request_);
    if ((r.flags_mask & kUnattained) != 0U) {
        mark(tick, EXOSUIT_LIMIT_ALLOCATION);
    }
    if ((r.flags_mask & kSolverFault) != 0U || !setpoints_verified(request_, r.setpoints, verify_)) {
        holding_ = true;
        hold_k_ = 1.0;
        latch_failsafe(EXOSUIT_LIMIT_ALLOCATION);
        hold_step(force);
        return;
    }
    applied_ = r.setpoints;
    verified_ = r.setpoints;
}

// k's goal: the failsafe's vertical demand over the held setpoints' vertical force; 0 when that is no lift at all
// (none verified yet, every slot masked, inverted), so nothing divides by it (lock 2).
double SafetyLimiter::hold_target(Vec3 force) const noexcept {
    Vec3 held = kZero;
    for (std::size_t i = 0; i < kThrusterSlots; ++i) {
        const exosuit_thruster_setpoint &s = slot_setpoint(verified_, i);
        held = held + (s.direction * s.thrust_n);
    }
    const double lift = dot(held, kUp);
    return lift > flight_.direction_epsilon_n ? std::clamp(dot(force, kUp) / lift, 0.0, 1.0) : 0.0;
}

// S7 with lock 2: masked slots leave u_v at once; k moves toward its goal no faster than any carrying slot may
// slew, and never takes one below its T_min. The directions stay frozen. The step is the made thrust's, not the
// setpoint window: k moves on from the last setpoint, not from the thrust made, and a lagged ramp is as fast as its
// setpoint's.
void SafetyLimiter::hold_step(Vec3 force) noexcept {
    for (std::size_t i = 0; i < kThrusterSlots; ++i) {
        slot_setpoint(verified_, i).thrust_n = masked(i) ? 0.0 : slot_setpoint(verified_, i).thrust_n;
    }
    const double goal = hold_target(force);
    double step = 1.0;
    double least = 0.0;
    for (std::size_t i = 0; i < kThrusterSlots; ++i) {
        const double carried = slot_setpoint(verified_, i).thrust_n;
        if (carried > flight_.direction_epsilon_n) {
            step = std::min(step, thrust_step_n(slot_state(armed_, i), control_dt_s_) / carried);
            least = std::max(least, slot_state(armed_, i).min_thrust_n / carried);
        }
    }
    hold_k_ = std::clamp(std::max(std::clamp(goal, hold_k_ - step, hold_k_ + step), least), 0.0, 1.0);
    for (std::size_t i = 0; i < kThrusterSlots; ++i) {
        const exosuit_thruster_setpoint &v = slot_setpoint(verified_, i);
        slot_setpoint(applied_, i) = {.thrust_n = v.thrust_n * hold_k_, .direction = v.direction};
    }
}

void SafetyLimiter::stop_thrusters() noexcept {
    for (std::size_t i = 0; i < kThrusterSlots; ++i) {
        slot_setpoint(applied_, i).thrust_n = 0.0;
    }
    verified_ = applied_;
    hold_k_ = 1.0;
    output_ = kZero;
    asked_ = kZero;
}

// LIVE: the measured attitude, so the next tick's held directions ride the body's step.
// LIVE: the body this tick, for next tick's step. The first one seen also seeds the held directions: until then
// they are the armed axes, which say nothing of how the suit is turned (a suit armed banked would hold them
// outside its own cones, where only zero thrust is feasible).
void SafetyLimiter::note_body(const exosuit_suit_state &state) noexcept {
    if (geometry_ != EXOSUIT_THRUSTER_GEOMETRY_LIVE) {
        return;
    }
    if (!have_body_) {
        for (std::size_t i = 0; i < kThrusterSlots; ++i) {
            slot_setpoint(applied_, i).direction = slot_setpoint(request_.actual, i).direction;
        }
        verified_ = applied_;
    }
    body_prev_ = rotation_of(state.attitude);
    have_body_ = true;
}

Vec3 SafetyLimiter::realized_force() const noexcept {
    Vec3 total = kZero;
    for (std::size_t i = 0; i < kThrusterSlots; ++i) {
        const exosuit_thruster_setpoint &s = slot_setpoint(applied_, i);
        total = total + (s.direction * s.thrust_n);
    }
    return total;
}

Vec3 SafetyLimiter::realized_torque() const noexcept {
    Vec3 total = kZero;
    for (std::size_t i = 0; i < kThrusterSlots; ++i) {
        const exosuit_thruster_setpoint &s = slot_setpoint(applied_, i);
        total = total + cross(slot_state(request_.thrusters, i).lever_m, s.direction * s.thrust_n);
    }
    return total;
}

}  // namespace exosuit
