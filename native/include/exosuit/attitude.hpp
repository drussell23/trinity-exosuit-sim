// attitude.hpp -- the native attitude controller on SO(3) (docs/specs/multi_thruster_flight.md §5,
// docs/specs/step3_limiter_pipeline.md §5): a geometric controller on rotation matrices, no Euler
// angles anywhere. Allocation-free and noexcept: it runs inside SafetyLimiter::evaluate().
//
// Frames: body x left, y up, z forward (suit.proto); a rotation's columns are the body axes in the
// world. Body rates (SuitState.angular_velocity_rps) are in the body frame.
#ifndef EXOSUIT_ATTITUDE_HPP
#define EXOSUIT_ATTITUDE_HPP

#include "exosuit/protocol_v1.h"
#include "exosuit/vec3.hpp"

#include <array>

namespace exosuit {

// A rotation (or any 3x3 matrix) by its columns.
struct Mat3 {
    std::array<Vec3, 3> col{};
};

inline constexpr Mat3 kIdentity{.col = {Vec3{.x = 1.0, .y = 0.0, .z = 0.0}, Vec3{.x = 0.0, .y = 1.0, .z = 0.0},
                                         Vec3{.x = 0.0, .y = 0.0, .z = 1.0},},};

[[nodiscard]] Mat3 rotation_of(Quat q) noexcept;               // body to world (q normalised first)
[[nodiscard]] Vec3 apply(const Mat3 &m, Vec3 v) noexcept;      // m v
[[nodiscard]] Vec3 apply_t(const Mat3 &m, Vec3 v) noexcept;    // m^T v
[[nodiscard]] Mat3 compose(const Mat3 &a, const Mat3 &b) noexcept;  // a b
[[nodiscard]] Mat3 transpose(const Mat3 &m) noexcept;

// The attitude settings of FlightControlConfig, fixed when the limiter is armed.
struct AttitudeSettings {
    double natural_frequency_rad_s = 0.0;
    double damping_ratio = 0.0;
    double lean_fraction = 0.0;
    double antipodal_trace = 0.0;
    double antipodal_error_floor = 0.0;
    double log_series_angle_rad = 0.0;  // under this angle θ/sin θ is its series (no 0/0)
    double min_principal_inertia_kgm2 = 0.0;
    double inertia_triangle_tolerance = 0.0;
    double direction_epsilon_n = 0.0;  // a force under this gives no lean
};

[[nodiscard]] AttitudeSettings attitude_settings(const exosuit_flight_control_config &config) noexcept;

// R_d: body up leaned from world up toward `force` by lean_fraction of the force's tilt, facing
// `heading_rad` about world up (0 faces +Z). A force under direction_epsilon_n gives no lean.
[[nodiscard]] Mat3 desired_attitude(Vec3 force, double heading_rad, const AttitudeSettings &s) noexcept;

// J_c in the body frame, Rᵀ J_w R, from the world tensor's upper triangle.
[[nodiscard]] Mat3 body_inertia(const exosuit_inertia &world, const Mat3 &r) noexcept;

// Lock 4's shield: finite, LDLᵀ pivots all at least min_principal_inertia_kgm2, and every principal
// moment at most the sum of the other two (tr(J) I - 2 J positive semidefinite, within
// inertia_triangle_tolerance x tr(J)).
[[nodiscard]] bool inertia_physical(const Mat3 &body, const AttitudeSettings &s) noexcept;

// θ/sin θ = 1 + θ²/6 + 7θ⁴/360 + kLogSeriesRemainder θ⁶ + ...: attitude_error stops at θ⁴, and
// envelope.cpp keeps log_series_angle_rad where the θ⁶ term is under rounding.
inline constexpr double kLogSeriesRemainder = 31.0 / 15120.0;

// The geodesic error e = log(R_dᵀR)^∨ = θ u (operator decision 2026-12-24, replacing lock 4's sin θ error and
// its kick): v = ½ (R_e - R_eᵀ)^∨ = sin θ u, θ = atan2(|v|, (tr R_e - 1) / 2). Under log_series_angle_rad it is
// v times the series of θ/sin θ; where tr R_e < antipodal_trace, θ times the eigen-axis of R_e + I, signed along v
// while |v| >= antipodal_error_floor and with its fixed sign below that. Small angles match ½ (R_dᵀR - RᵀR_d)^∨,
// so the gains and the phase margin are unchanged.
[[nodiscard]] Vec3 attitude_error(const Mat3 &r, const Mat3 &rd, const AttitudeSettings &s) noexcept;

// τ_d in the world frame: τ_body = J (-ω_n² e_R - 2ζω_n ω) + ω × Jω + Rᵀ τ_ff (ω_d = ω̇_d = 0, step 3 S8),
// with `body_rates` ω in the body frame and `feedforward` τ_ff in the world.
[[nodiscard]] Vec3 attitude_torque(const Mat3 &r, const Mat3 &rd, Vec3 body_rates, const Mat3 &body_j,
                                   Vec3 feedforward, const AttitudeSettings &s) noexcept;

// Lock 4: the open-loop phase margin (degrees) of one J-scaled axis: the PD law ω_n² + 2ζω_n s on
// 1/s² (ω_n = wn, ζ = zeta), behind a first-order lag of `lag_s` and `delay_s` of transport delay.
[[nodiscard]] double phase_margin_deg(double wn, double zeta, double lag_s, double delay_s) noexcept;  // wn rad/s

}  // namespace exosuit

#endif  // EXOSUIT_ATTITUDE_HPP
