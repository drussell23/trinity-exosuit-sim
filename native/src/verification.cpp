// verification.cpp -- see verification.hpp.
#include "exosuit/verification.hpp"

#include "exosuit/allocation_geometry.hpp"
#include "exosuit/vec3.hpp"

#include <cmath>
#include <cstddef>
#include <cstdint>

namespace exosuit {
namespace {

// The true cone, T_min and the umbrella cap's |f| <= T_max.
[[nodiscard]] bool within_cone(const exosuit_thruster_state &t, Vec3 f, double tol) noexcept {
    const double axial = dot(t.neutral_axis, f);
    const double lateral = norm(f - (t.neutral_axis * axial));
    return lateral <= (std::tan(t.cone_half_angle_rad) * axial) + tol && axial >= t.min_thrust_n - tol &&
           norm(f) <= t.max_thrust_n + tol;
}

// Lock 1: along the actual direction within the setpoint window of the actual thrust, across it inside the
// square cone the gimbal reaches in one tick.
[[nodiscard]] bool within_slew(const exosuit_thruster_state &t, const exosuit_thruster_setpoint &a, Vec3 f,
                               const VerifyLimits &limits, double tol) noexcept {
    const double window = setpoint_window_n(t, limits.dt_s);
    const double along = dot(a.direction, f);
    if (along > a.thrust_n + window + tol || along < a.thrust_n - window - tol) {
        return false;
    }
    const double box = (lateral_slope(t.gimbal_rate_rad_s * limits.dt_s) * (along + limits.slew_thrust_floor_n)) + tol;
    const Basis b = tangent_basis(a.direction);
    return std::abs(dot(b.b1, f)) <= box && std::abs(dot(b.b2, f)) <= box;
}

[[nodiscard]] bool well_formed(const exosuit_thruster_setpoint &s) noexcept {
    return std::isfinite(s.thrust_n) && s.thrust_n >= 0.0 && finite(s.direction) && unit(s.direction);
}

}  // namespace

VerifyLimits verify_limits(const exosuit_flight_control_config &config, double dt_s) noexcept {
    return {.slew_thrust_floor_n = config.slew_thrust_floor_n, .dt_s = dt_s,
            .relative = config.verification_tolerance,};
}

bool setpoint_within_limits(const exosuit_thruster_state &t, const exosuit_thruster_setpoint &actual,
                            const exosuit_thruster_setpoint &s, const VerifyLimits &limits) noexcept {
    const double tol = limits.relative * t.max_thrust_n;
    const Vec3 f = s.direction * s.thrust_n;
    return within_cone(t, f, tol) && within_slew(t, actual, f, limits, tol);
}

bool setpoints_verified(const exosuit_allocation_request &r, const exosuit_thruster_setpoints &s,
                        const VerifyLimits &limits) noexcept {
    const std::uint64_t mask = effective_mask(r.thrusters, r.mask);
    for (std::size_t i = 0; i < kThrusterSlots; ++i) {
        const exosuit_thruster_setpoint &out = slot_setpoint(s, i);
        if (!well_formed(out)) {
            return false;
        }
        const bool masked = (mask & (std::uint64_t{1} << i)) != 0U;
        const bool ok = masked ? out.thrust_n == 0.0
                               : setpoint_within_limits(slot_state(r.thrusters, i), slot_setpoint(r.actual, i), out, limits);
        if (!ok) {
            return false;
        }
    }
    return true;
}

}  // namespace exosuit
