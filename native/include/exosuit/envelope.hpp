// envelope.hpp -- the one place the safety envelope's rules live.
#ifndef EXOSUIT_ENVELOPE_HPP
#define EXOSUIT_ENVELOPE_HPP

#include "exosuit/ffi.h"

#include <cstdint>

namespace exosuit {

// The first rule `envelope` or `vehicle` breaks, or {EXOSUIT_FAULT_NONE, 0} when
// the limiter may arm: every bound finite and inside its range, pairs ordered,
// and the vehicle able both to hover and to sink within the thrust bounds.
[[nodiscard]] exosuit_envelope_fault check_envelope(const exosuit_safety_envelope &envelope,
                                                    const exosuit_vehicle_params &vehicle) noexcept;

// The first rule the allocation settings break, or {EXOSUIT_FAULT_NONE, 0} when an
// allocator may be created: every setting finite and in range against the compile-time
// capacities (qp.hpp), the control period positive, every thruster physical, and rule F1
// (docs/specs/step2_allocator.md §5): for every thruster, the inscribed cone's largest gap
// plus cone_reentry_margin_rad is less than one tick's lateral gimbal reach, and the umbrella cap's
// depth below the true sphere is less than one tick's thrust slew.
[[nodiscard]] exosuit_envelope_fault check_flight_control(const exosuit_flight_control_config &config,
                                                          const exosuit_thrusters &thrusters,
                                                          double control_dt_s) noexcept;

// Everything a limiter is armed with (docs/specs/step3_limiter_pipeline.md §8): the envelope, the allocation and
// attitude settings with lock 4's damping floor and phase margin, a known thruster geometry (a point mass's
// levers exactly zero) and max_thrust_n within the thrusters' summed ratings.
[[nodiscard]] exosuit_envelope_fault check_arming(const exosuit_safety_envelope &envelope,
                                                  const exosuit_vehicle_params &vehicle,
                                                  const exosuit_flight_control_config &config,
                                                  const exosuit_thrusters &thrusters, double control_dt_s,
                                                  exosuit_thruster_geometry geometry) noexcept;

// Everything the standing balance is armed with (docs/specs/standing_balance.md): the envelope as above, a sole that reaches both
// ways past its margins, a weighed centre over it, a drive with some torque, and stops wide enough for the trim.
[[nodiscard]] exosuit_envelope_fault check_stance(const exosuit_safety_envelope &envelope, const exosuit_vehicle_params &vehicle,
                                                  const exosuit_stance_params &params, double control_dt_s) noexcept;

// The most control ticks a window may span: the ground-idle one keeps one bit each.
inline constexpr std::uint64_t kWindowTicks = 64;
// A tick quotient as whole ticks, rounded up past double rounding, at least one.
[[nodiscard]] std::uint64_t whole_ticks(double ticks) noexcept;
// Whether a window spans at most kWindowTicks control ticks.
[[nodiscard]] bool window_fits(double window_s, double control_dt_s) noexcept;

// Rule F1's two angles, for the tests: the facets' largest gap below the true cone, and one
// tick's lateral reach under lock 1's square bound.
[[nodiscard]] double facet_gap_rad(double cone_half_angle_rad, std::uint64_t facets) noexcept;
[[nodiscard]] double lateral_reach_rad(double gimbal_rate_rad_s, double control_dt_s) noexcept;
// The umbrella cap's deepest point below the sphere |f| = T_max (the foot of the perpendicular to a cap
// plane), T_max (1 - 1/sqrt(1 + kappa^2)): rule F1 needs it under one tick's thrust slew.
[[nodiscard]] double cap_depth_n(double max_thrust_n, double cone_half_angle_rad, std::uint64_t facets) noexcept;

}  // namespace exosuit

#endif  // EXOSUIT_ENVELOPE_HPP
