// allocator_fixture.hpp -- N-120's four thrusters, settings and requests the allocator
// tests start from. The thrusters are config/suit_spec.yaml's at the rest pose, with
// levers from the built model's rest-pose centre of mass (0.9757 m above the soles; the
// spec's step 1 note says 0.972); the settings mirror
// config/flight_control.yaml. Test data only: the Python oracle reads the real files.
#ifndef EXOSUIT_TESTS_ALLOCATOR_FIXTURE_HPP
#define EXOSUIT_TESTS_ALLOCATOR_FIXTURE_HPP

#include "exosuit/allocation_geometry.hpp"
#include "exosuit/ffi.h"
#include "exosuit/vec3.hpp"

#include <cstddef>
#include <cstdint>

namespace exosuit::test {

inline constexpr double kControlDt = 0.01;
inline constexpr double kRestCom = 0.9757;
inline constexpr double kWeightN = 100.0 * 9.80665;

inline exosuit_flight_control_config flight_config() noexcept {
    return {.cone_facets = 12, .max_iterations = 128, .regularization = 1e-6, .torque_tolerance_nm = 0.5,
            .vertical_tolerance_n = 1.0, .torque_weights = {.x = 1.0, .y = 1.0, .z = 2.0},
            .attitude_natural_frequency_rad_s = 4.0, .attitude_damping_ratio = 0.9, .attitude_lean_fraction = 0.5,
            .slew_thrust_floor_n = 10.0, .direction_epsilon_n = 0.5, .attitude_antipodal_trace = -0.999,
            .attitude_antipodal_error_floor = 1e-3, .attitude_log_series_angle_rad = 1e-4,
            .attitude_min_principal_inertia_kgm2 = 0.5, .attitude_inertia_triangle_tolerance = 1e-6,
            .authority_regularization = 1e-5, .cone_reentry_margin_rad = 0.01,
            .unit_vector_tolerance = 1e-6, .attitude_min_phase_margin_deg = 40.0, .attitude_min_damping_ratio = 0.7,
            .verification_tolerance = 1e-7, .relative_torque_tolerance = 0.1, .torque_pin_floor_nm = 1e-3,
            .relative_vertical_tolerance = 0.1, .vertical_pin_floor_n = 1e-3, .authority_deadband_torque_nm = 15.0,
            .authority_deadband_faulted_torque_nm = 15.0, .authority_deadband_boot_axis_rad = 0.02,
            .authority_deadband_palm_axis_rad = 0.02, .authority_deadband_low_torque_nm = 10.0,
            .authority_refresh_trigger_fraction = 0.5, .authority_refresh_lps_per_tick = 7,
            .authority_max_extrap_fraction = 0.45, .authority_refresh_lead_ticks = 1.0,
            .null_space_decay_s = 0.5,
    };
}

inline exosuit_thruster_state boot(double side) noexcept {
    return {.lever_m = {.x = 0.180 * side, .y = 0.020 - kRestCom, .z = -0.004}, .neutral_axis = kUp,
            .cone_half_angle_rad = 0.2618, .max_thrust_n = 750.0, .min_thrust_n = 0.0,
            .max_thrust_slew_n_per_s = 3000.0, .gimbal_rate_rad_s = 3.0, .time_constant_s = 0.05,
            .measured_thrust_n = kZero, .healthy = true,
    };
}

inline exosuit_thruster_state palm(double side) noexcept {
    return {.lever_m = {.x = 0.330 * side, .y = 0.867 - kRestCom, .z = 0.002}, .neutral_axis = kUp,
            .cone_half_angle_rad = 0.4363, .max_thrust_n = 350.0, .min_thrust_n = 0.0,
            .max_thrust_slew_n_per_s = 2000.0, .gimbal_rate_rad_s = 4.0, .time_constant_s = 0.04,
            .measured_thrust_n = kZero, .healthy = true,
    };
}

inline exosuit_thrusters thrusters() noexcept {
    return {.boot_l = boot(1.0), .boot_r = boot(-1.0), .palm_l = palm(1.0), .palm_r = palm(-1.0)};
}

// The weight shared in proportion to T_max, every thruster along its axis.
inline exosuit_thruster_setpoints hover_setpoints() noexcept {
    const double share = kWeightN / 2200.0;
    const exosuit_thruster_setpoint b{.thrust_n = 750.0 * share, .direction = kUp};
    const exosuit_thruster_setpoint p{.thrust_n = 350.0 * share, .direction = kUp};
    return {.boot_l = b, .boot_r = b, .palm_l = p, .palm_r = p};
}

inline exosuit_allocation_request hover_request() noexcept {
    return {.thrusters = thrusters(), .actual = hover_setpoints(), .previous = hover_setpoints(),
            .force_n = kUp * kWeightN, .torque_nm = kZero, .attitude = {.w = 1.0, .x = 0.0, .y = 0.0, .z = 0.0},
            .up = kUp, .dt_s = kControlDt, .mask = 0, .lift_limited = false, .lift_limit_n = 0.0,
    };
}

inline exosuit_authority_request authority_request(double reserve_nm, std::uint64_t mask = 0) noexcept {
    return {.thrusters = thrusters(), .attitude = {.w = 1.0, .x = 0.0, .y = 0.0, .z = 0.0}, .up = kUp,
            .moment_reserve_nm = reserve_nm, .mask = mask,
    };
}

// A certificate's vertical reach of one thruster on its axis: the cap's nearest plane, T_q (step4 §4.1).
inline double certified_cap_n(const exosuit_thruster_state &t) noexcept {
    const exosuit::AllocationSettings s = exosuit::settings_from(flight_config(), kControlDt);
    return t.max_thrust_n * exosuit::cap_fraction(std::tan(t.cone_half_angle_rad), s.inscribe);  // T_q: not delta_a's
}

}  // namespace exosuit::test

#endif  // EXOSUIT_TESTS_ALLOCATOR_FIXTURE_HPP
