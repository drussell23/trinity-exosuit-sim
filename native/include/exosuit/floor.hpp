// floor.hpp -- how far a suit is tilted, and whether its soles can be on the floor at that tilt: the one rule for each, which the
// limiter and the standing balance share.
#ifndef EXOSUIT_FLOOR_HPP
#define EXOSUIT_FLOOR_HPP

#include "exosuit/protocol_v1.h"
#include "exosuit/vec3.hpp"

#include <algorithm>
#include <cmath>

namespace exosuit {

// Whether an attitude can be used at all. One that is finite but far from unit length would overflow, and then read as upright.
[[nodiscard]] inline bool attitude_valid(const exosuit_safety_envelope &envelope, Quat attitude) noexcept {
    return finite(attitude) && std::abs(norm(attitude) - 1.0) <= envelope.max_quaternion_norm_error;
}

[[nodiscard]] inline double tilt_rad(Quat attitude) noexcept { return std::acos(std::clamp(dot(rotate(attitude, kUp), kUp), -1.0, 1.0)); }

[[nodiscard]] inline double tilt_sine(const exosuit_safety_envelope &envelope, Quat attitude) noexcept {
    return std::sin(std::min(tilt_rad(attitude), envelope.max_tilt_rad));
}

// How far the soles reach toward the suit's low side: exact for level feet side by side.
[[nodiscard]] inline double low_reach_m(const exosuit_vehicle_params &vehicle, Quat attitude) noexcept {
    const Vec3 up = rotate({.w = attitude.w, .x = -attitude.x, .y = -attitude.y, .z = -attitude.z}, kUp);  // in the body's axes
    const double across = std::hypot(up.x, up.z);
    const double fore_aft = std::max(vehicle.sole_heel_m * up.z, -vehicle.sole_toe_m * up.z);  // leaning back, the front points up
    return across > 0.0 ? ((vehicle.sole_side_m * std::abs(up.x)) + fore_aft) / across : 0.0;
}

[[nodiscard]] inline double floor_height_m(const exosuit_safety_envelope &envelope, const exosuit_suit_state &state) noexcept {
    return dot(state.position_m, kUp) - envelope.min_altitude_m;
}

// Whether a contact can be the floor: no higher than a suit standing on the low corner of its soles, for a tilt up to max_tilt_rad.
// wow_contact_gap_m is for the rest: limbs that sag, feet that are not level.
[[nodiscard]] inline bool near_floor(const exosuit_safety_envelope &envelope, const exosuit_vehicle_params &vehicle,
                                     const exosuit_suit_state &state) noexcept {
    const double raised = low_reach_m(vehicle, state.attitude) * tilt_sine(envelope, state.attitude);
    return floor_height_m(envelope, state) <= envelope.wow_contact_gap_m + raised;
}

// Whether a suit that was on the floor is only hopping: no higher than its farthest corner would lift it, whichever way it tilts, as
// a tipped suit rocks from corner to corner. Never less than near_floor, so a landed suit does not skip on its own thrust (H-43).
[[nodiscard]] inline bool within_a_hop(const exosuit_safety_envelope &envelope, const exosuit_vehicle_params &vehicle,
                                       const exosuit_suit_state &state) noexcept {
    const double farthest = std::hypot(vehicle.sole_side_m, std::max(vehicle.sole_heel_m, vehicle.sole_toe_m));
    return floor_height_m(envelope, state) <= envelope.wow_contact_gap_m + (farthest * tilt_sine(envelope, state.attitude));
}

}  // namespace exosuit

#endif  // EXOSUIT_FLOOR_HPP
