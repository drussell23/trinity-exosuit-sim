// stance_balance.cpp -- the standing balance (stance_balance.hpp; docs/specs/standing_balance.md). Allocation-free and noexcept.
#include "exosuit/stance_balance.hpp"

#include "exosuit/allocation_geometry.hpp"
#include "exosuit/envelope.hpp"
#include "exosuit/floor.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <memory>

namespace exosuit {
namespace {

constexpr Vec3 kFront{.x = 0.0, .y = 0.0, .z = 1.0};  // the body's front (suit.proto: Z forward)

const exosuit_ankle_state &ankle(const exosuit_stance_state &s, std::size_t i) noexcept { return i == 0 ? s.ankle_l : s.ankle_r; }
exosuit_ankle_command &ankle(exosuit_stance_command &c, std::size_t i) noexcept { return i == 0 ? c.ankle_l : c.ankle_r; }

bool readable(const exosuit_ankle_state &a) noexcept {
    return finite(a.position_m) && std::isfinite(a.angle_rad) && std::isfinite(a.sole_pitch_rad) && std::isfinite(a.torque_nm);
}

bool readable(const exosuit_suit_state &state, const exosuit_stance_state &stance) noexcept {
    bool ok = finite(state.position_m) && finite(state.velocity_mps) && finite(state.angular_velocity_rps) && finite(stance.centre_of_mass_m) && finite(stance.centre_velocity_mps) &&
              readable(stance.ankle_l) && readable(stance.ankle_r);
    for (std::size_t i = 0; i < kThrusterSlots; ++i) {
        ok = ok && finite(slot_state(state.thrusters, i).measured_thrust_n);
    }
    return ok && dot(stance.centre_of_mass_m - state.position_m, kUp) > 0.0;
}

bool fallen(const exosuit_safety_status &status) noexcept {
    return (status.limits_hit_mask & (std::uint64_t{1} << static_cast<unsigned>(EXOSUIT_LIMIT_FALLEN))) != 0U;
}

}  // namespace

std::unique_ptr<StanceBalance> StanceBalance::create(const Arming &arming, exosuit_envelope_fault &fault) {
    fault = check_stance(arming.envelope, arming.vehicle, arming.params, arming.control_dt_s);
    if (fault.message != EXOSUIT_FAULT_NONE) {
        return nullptr;
    }
    return std::make_unique<StanceBalance>(Key{}, arming);
}

StanceBalance::StanceBalance(Key /*key*/, const Arming &arming) noexcept
    : envelope_(arming.envelope), vehicle_(arming.vehicle), params_(arming.params), control_dt_s_(arming.control_dt_s),
      debounce_ticks_(whole_ticks(arming.envelope.balance_release_contact_debounce_s / arming.control_dt_s)) {}

exosuit_stance_command StanceBalance::step(const exosuit_suit_state &state, const exosuit_safety_status &status,
                                           const exosuit_stance_state &stance, std::uint64_t now_ns) noexcept {
    if (clock_started_ && now_ns <= last_now_ns_) {
        return command_;
    }
    clock_started_ = true;
    last_now_ns_ = now_ns;
    const Reading r = attitude_valid(envelope_, state.attitude) && readable(state, stance) ? read(state, status, stance) : Reading{};
    if (!r.finite) {  // locked at the last angles known
        contact_ticks_ = 0;
        command_ = {.released = false, .ankle_l = {.angle_rad = command_.ankle_l.angle_rad, .torque_nm = 0.0},
                    .ankle_r = {.angle_rad = command_.ankle_r.angle_rad, .torque_nm = 0.0}, .capture_point_m = 0.0, .trim_m = 0.0,};
        return command_;
    }
    contact_ticks_ = r.contact ? std::min(contact_ticks_ + 1U, debounce_ticks_) : 0U;
    switch_lock(r, stance);
    if (command_.released) {
        balance(r, stance);
    } else {
        hold(r, stance);
    }
    return command_;
}

StanceBalance::Reading StanceBalance::read(const exosuit_suit_state &state, const exosuit_safety_status &status,
                                           const exosuit_stance_state &stance) const noexcept {
    const Vec3 up = rotate(state.attitude, kUp);
    const bool upright = !fallen(status) && tilt_rad(state.attitude) <= envelope_.max_tilt_rad;
    const Vec3 facing = horizontal(rotate(state.attitude, kFront));
    // Within max_tilt_rad the front is never near vertical; past it nothing is balanced and its direction is not used.
    const Vec3 front = upright ? facing * (1.0 / norm(facing)) : kFront;
    const Vec3 ankles = (stance.ankle_l.position_m + stance.ankle_r.position_m) * 0.5;
    const double height = dot(stance.centre_of_mass_m - state.position_m, kUp);
    // The capture point x + v / w0 is where the weight is heading.
    const double capture = dot(stance.centre_of_mass_m - ankles, front) +
                           (dot(stance.centre_velocity_mps, front) / std::sqrt(vehicle_.gravity_m_s2 / height));
    const double share = lift_n(state, status) / (vehicle_.mass_kg * vehicle_.gravity_m_s2);
    return {.lean_rad = std::atan2(dot(up, front), dot(up, kUp)), .pitch_rate_rad_s = state.angular_velocity_rps.x,
            .capture_m = capture, .centre_height_m = height,
            .height_m = dot(state.position_m, kUp) - envelope_.min_altitude_m, .climb_m_s = dot(state.velocity_mps, kUp),
            .lift_share = share, .contact = state.on_ground, .upright = upright,
            .within_a_hop = within_a_hop(envelope_, vehicle_, state),
            .finite = std::isfinite(capture) && std::isfinite(share) && std::isfinite(height),};
}

// The lift made: of each thruster the more of what it reports and what it is now told, so neither a thruster still winding down
// nor one starting up is missed. A masked one's valve is shut whatever its sensor says.
double StanceBalance::lift_n(const exosuit_suit_state &state, const exosuit_safety_status &status) noexcept {
    double lift = 0.0;
    for (std::size_t i = 0; i < kThrusterSlots; ++i) {
        const exosuit_thruster_setpoint &told = slot_setpoint(status.applied, i);
        const double asked = told.thrust_n * dot(told.direction, kUp);
        const bool masked = (status.thruster_fault_mask & (std::uint64_t{1} << i)) != 0U;
        lift += masked ? asked : std::max(asked, dot(slot_state(state.thrusters, i).measured_thrust_n, kUp));
    }
    return lift;
}

// Everything together, never contact alone: a contact sensor stuck on in the air releases nothing (H-14, H-41).
bool StanceBalance::may_release(const Reading &r) const noexcept {
    return r.upright && contact_ticks_ >= debounce_ticks_ && r.height_m <= envelope_.wow_contact_gap_m &&
           std::abs(r.climb_m_s) <= envelope_.balance_release_max_vz_m_s && r.lift_share < envelope_.balance_release_thrust_share;
}

// Any one of them, at once. The limits on speed and thrust lie past the release's, so ripples near those do not chatter the lock.
bool StanceBalance::must_lock(const Reading &r) const noexcept {
    return !r.upright || !r.contact || r.height_m > envelope_.wow_contact_gap_m ||
           std::abs(r.climb_m_s) > envelope_.balance_relock_max_vz_m_s || r.lift_share > envelope_.balance_relock_thrust_share;
}

void StanceBalance::switch_lock(const Reading &r, const exosuit_stance_state &stance) noexcept {
    if (command_.released && must_lock(r)) {
        lock(stance);
    } else if (!command_.released && may_release(r)) {
        command_.released = true;
        released_ticks_ = 0;
        for (std::size_t i = 0; i < kAnkles; ++i) {
            carried_nm_[i] = std::clamp(ankle(stance, i).torque_nm, -params_.max_lock_torque_nm, params_.max_lock_torque_nm);
        }
    }
}

double StanceBalance::held_angle(const exosuit_stance_state &stance, std::size_t i) const noexcept {
    return std::clamp(ankle(stance, i).angle_rad, params_.min_angle_rad, params_.max_angle_rad);
}

// Where each ankle now is, so locking jerks nothing. The trim starts again from the weighed centre.
void StanceBalance::lock(const exosuit_stance_state &stance) noexcept {
    command_ = {};
    for (std::size_t i = 0; i < kAnkles; ++i) {
        ankle(command_, i).angle_rad = held_angle(stance, i);
    }
}

// In the air, clear of the floor, each locked ankle turns slowly: near the ground until its sole is level, higher up to neutral.
// So one that a bounce locked bent does not keep its jet askew. On the floor, or a hop from it, it stays.
void StanceBalance::hold(const Reading &r, const exosuit_stance_state &stance) noexcept {
    if (r.contact || !r.upright || r.within_a_hop) {
        return;
    }
    const double step = envelope_.ankle_trim_rate_rad_s * control_dt_s_;
    for (std::size_t i = 0; i < kAnkles; ++i) {
        const exosuit_ankle_state &a = ankle(stance, i);
        const double level = r.height_m < envelope_.ankle_trim_below_m ? a.angle_rad - a.sole_pitch_rad : 0.0;
        const double wanted = std::clamp(level, -envelope_.ankle_trim_limit_rad, envelope_.ankle_trim_limit_rad);
        double &held = ankle(command_, i).angle_rad;
        held += std::clamp(wanted - held, -step, step);
    }
}

// The pressure under the soles goes past the capture point by capture_gain times its
// distance from the point to stand over, inside the sole, and each ankle makes half the torque that takes. What the lock carried
// fades into that over the handover.
void StanceBalance::balance(const Reading &r, const exosuit_stance_state &stance) noexcept {
    ++released_ticks_;
    const double since_s = static_cast<double>(released_ticks_) * control_dt_s_;
    const double handover = std::max(0.0, 1.0 - (since_s / envelope_.balance_release_handover_s));
    trim(r, handover);
    const double target = params_.centre_ahead_m + command_.trim_m;
    const double pressure = std::clamp(r.capture_m + (envelope_.balance_capture_gain * (r.capture_m - target)),
                                       envelope_.balance_heel_margin_m - vehicle_.sole_heel_m,
                                       vehicle_.sole_toe_m - envelope_.balance_toe_margin_m);
    const double carried_n = vehicle_.mass_kg * vehicle_.gravity_m_s2 * std::clamp(1.0 - r.lift_share, 0.0, 1.0);
    const double torque = std::clamp(carried_n * pressure / static_cast<double>(kAnkles), -params_.max_torque_nm, params_.max_torque_nm);
    command_.capture_point_m = r.capture_m;
    for (std::size_t i = 0; i < kAnkles; ++i) {
        // The angle goes along, so that a lock in a later tick, even one with no reading, has the last one.
        ankle(command_, i) = {.angle_rad = held_angle(stance, i), .torque_nm = torque + (handover * (carried_nm_[i] - torque))};
    }
}

// Only while standing calmly: after the handover, near the lean asked for and hardly turning. A shove never winds it up.
void StanceBalance::trim(const Reading &r, double handover) noexcept {
    const double off = r.lean_rad - envelope_.balance_target_lean_rad;
    const bool calm = handover <= 0.0 && std::abs(off) <= envelope_.balance_trim_max_lean_rad &&
                      std::abs(r.pitch_rate_rad_s) <= envelope_.balance_trim_max_pitch_rate_rad_s;
    if (calm) {
        const double step = envelope_.balance_trim_rate_per_s * r.centre_height_m * off * control_dt_s_;
        command_.trim_m = std::clamp(command_.trim_m - step, -envelope_.balance_trim_max_m, envelope_.balance_trim_max_m);
    }
}

}  // namespace exosuit
