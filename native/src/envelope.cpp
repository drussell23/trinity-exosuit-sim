// envelope.cpp -- every rule the safety envelope must meet before the limiter arms.
// Table-driven: one row per SafetyEnvelope field, and a static_assert ties the
// table to the generated field count, so a new field in suit.proto cannot arm
// without a rule.
#include "exosuit/envelope.hpp"

#include "exosuit/allocation_geometry.hpp"
#include "exosuit/attitude.hpp"
#include "exosuit/qp.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <numbers>

namespace exosuit {
namespace {

constexpr double kInf = std::numeric_limits<double>::infinity();

// A closed or open interval a value must lie in.
struct Range {
    double lo;
    double hi;
    bool lo_open;
    bool hi_open;
};

[[nodiscard]] bool holds(const Range &r, double v) noexcept {
    const bool above = r.lo_open ? v > r.lo : v >= r.lo;
    const bool below = r.hi_open ? v < r.hi : v <= r.hi;
    return std::isfinite(v) && above && below;
}

constexpr Range kAny{.lo = -kInf, .hi = kInf, .lo_open = true, .hi_open = true};
constexpr Range kPositive{.lo = 0.0, .hi = kInf, .lo_open = true, .hi_open = true};
constexpr Range kNonNegative{.lo = 0.0, .hi = kInf, .lo_open = false, .hi_open = true};
constexpr Range kTilt{.lo = 0.0, .hi = std::numbers::pi / 2.0, .lo_open = true, .hi_open = true};
constexpr Range kLean{.lo = -std::numbers::pi / 2.0, .hi = std::numbers::pi / 2.0, .lo_open = true, .hi_open = true};
constexpr Range kFractionBelowOne{.lo = 0.0, .hi = 1.0, .lo_open = false, .hi_open = true};
constexpr Range kOpenUnit{.lo = 0.0, .hi = 1.0, .lo_open = true, .hi_open = true};
constexpr Range kShare{.lo = 0.0, .hi = 1.0, .lo_open = true, .hi_open = false};
constexpr Range kNegativeCosine{.lo = -1.0, .hi = 0.0, .lo_open = true, .hi_open = true};
constexpr Range kRightAngleDeg{.lo = 0.0, .hi = 90.0, .lo_open = true, .hi_open = true};

// Rounding guard on a tick quotient, in units of the double's epsilon: 0.10 / 0.01 must give 10 ticks whatever its
// last bit, never 11 (docs/specs/step4_mujoco_flight.md §3.2 lock 1).
constexpr double kTickQuotientUlps = 4.0;

struct EnvelopeRule {
    std::int32_t field;
    double exosuit_safety_envelope::*member;
    Range range;
};

using E = exosuit_safety_envelope;
constexpr auto kEnvelopeRules = std::to_array<EnvelopeRule>({
    {.field = EXOSUIT_SAFETY_ENVELOPE_MAX_THRUST_N_FIELD, .member = &E::max_thrust_n, .range = kPositive},
    {.field = EXOSUIT_SAFETY_ENVELOPE_MIN_THRUST_N_FIELD, .member = &E::min_thrust_n, .range = kNonNegative},
    {.field = EXOSUIT_SAFETY_ENVELOPE_MAX_THRUST_SLEW_N_PER_S_FIELD, .member = &E::max_thrust_slew_n_per_s, .range = kPositive},
    {.field = EXOSUIT_SAFETY_ENVELOPE_MAX_TILT_RAD_FIELD, .member = &E::max_tilt_rad, .range = kTilt},
    {.field = EXOSUIT_SAFETY_ENVELOPE_MAX_ANGULAR_RATE_RAD_S_FIELD, .member = &E::max_angular_rate_rad_s, .range = kPositive},
    {.field = EXOSUIT_SAFETY_ENVELOPE_MIN_ALTITUDE_M_FIELD, .member = &E::min_altitude_m, .range = kAny},
    {.field = EXOSUIT_SAFETY_ENVELOPE_MAX_ALTITUDE_M_FIELD, .member = &E::max_altitude_m, .range = kAny},
    {.field = EXOSUIT_SAFETY_ENVELOPE_MAX_DESCENT_RATE_M_S_FIELD, .member = &E::max_descent_rate_m_s, .range = kPositive},
    {.field = EXOSUIT_SAFETY_ENVELOPE_WATCHDOG_TIMEOUT_MS_FIELD, .member = &E::watchdog_timeout_ms, .range = kPositive},
    {.field = EXOSUIT_SAFETY_ENVELOPE_MIN_BATTERY_SOC_FIELD, .member = &E::min_battery_soc, .range = kFractionBelowOne},
    {.field = EXOSUIT_SAFETY_ENVELOPE_MAX_TEMP_C_FIELD, .member = &E::max_temp_c, .range = kAny},
    {.field = EXOSUIT_SAFETY_ENVELOPE_MAX_QUATERNION_NORM_ERROR_FIELD, .member = &E::max_quaternion_norm_error, .range = kOpenUnit},
    {.field = EXOSUIT_SAFETY_ENVELOPE_BRAKE_AUTHORITY_FRACTION_FIELD, .member = &E::brake_authority_fraction, .range = kShare},
    {.field = EXOSUIT_SAFETY_ENVELOPE_FAILSAFE_DESCENT_RATE_M_S_FIELD, .member = &E::failsafe_descent_rate_m_s, .range = kPositive},
    {.field = EXOSUIT_SAFETY_ENVELOPE_FAILSAFE_RATE_GAIN_PER_S_FIELD, .member = &E::failsafe_rate_gain_per_s, .range = kPositive},
    {.field = EXOSUIT_SAFETY_ENVELOPE_MAX_TOUCHDOWN_SPEED_M_S_FIELD, .member = &E::max_touchdown_speed_m_s, .range = kPositive},
    {.field = EXOSUIT_SAFETY_ENVELOPE_MIN_MOMENT_RESERVE_NM_FIELD, .member = &E::min_moment_reserve_nm, .range = kPositive},
    {.field = EXOSUIT_SAFETY_ENVELOPE_WOW_MAX_SPEED_M_S_FIELD, .member = &E::wow_max_speed_m_s, .range = kPositive},
    {.field = EXOSUIT_SAFETY_ENVELOPE_WOW_CUTBACK_THRUST_FRACTION_FIELD, .member = &E::wow_cutback_thrust_fraction, .range = kPositive},
    {.field = EXOSUIT_SAFETY_ENVELOPE_WOW_TAKEOFF_THRUST_FRACTION_FIELD, .member = &E::wow_takeoff_thrust_fraction, .range = kPositive},
    {.field = EXOSUIT_SAFETY_ENVELOPE_WOW_CONTACT_GAP_M_FIELD, .member = &E::wow_contact_gap_m, .range = kPositive},
    {.field = EXOSUIT_SAFETY_ENVELOPE_WOW_DROP_SPEED_M_S_FIELD, .member = &E::wow_drop_speed_m_s, .range = kPositive},
    {.field = EXOSUIT_SAFETY_ENVELOPE_WOW_WINDOW_S_FIELD, .member = &E::wow_window_s, .range = kPositive},
    {.field = EXOSUIT_SAFETY_ENVELOPE_WOW_MIN_CONTACT_FRACTION_FIELD, .member = &E::wow_min_contact_fraction, .range = kShare},
    {.field = EXOSUIT_SAFETY_ENVELOPE_THRUSTER_FAULT_RESIDUAL_N_FIELD, .member = &E::thruster_fault_residual_n, .range = kPositive},
    {.field = EXOSUIT_SAFETY_ENVELOPE_THRUSTER_FAULT_WINDOW_S_FIELD, .member = &E::thruster_fault_window_s, .range = kPositive},
    {.field = EXOSUIT_SAFETY_ENVELOPE_THRUSTER_FAULT_LAG_TOLERANCE_FIELD, .member = &E::thruster_fault_lag_tolerance, .range = kFractionBelowOne},
    {.field = EXOSUIT_SAFETY_ENVELOPE_FAULT_LIFT_RISE_N_PER_S_FIELD, .member = &E::fault_lift_rise_n_per_s, .range = kPositive},
    {.field = EXOSUIT_SAFETY_ENVELOPE_FALLEN_QUIET_S_FIELD, .member = &E::fallen_quiet_s, .range = kPositive},
    {.field = EXOSUIT_SAFETY_ENVELOPE_FALLEN_WINDOW_S_FIELD, .member = &E::fallen_window_s, .range = kPositive},
    {.field = EXOSUIT_SAFETY_ENVELOPE_FALLEN_MIN_CONTACT_FRACTION_FIELD, .member = &E::fallen_min_contact_fraction, .range = kShare},
    {.field = EXOSUIT_SAFETY_ENVELOPE_ANKLE_TRIM_BELOW_M_FIELD, .member = &E::ankle_trim_below_m, .range = kNonNegative},
    {.field = EXOSUIT_SAFETY_ENVELOPE_ANKLE_TRIM_RATE_RAD_S_FIELD, .member = &E::ankle_trim_rate_rad_s, .range = kPositive},
    {.field = EXOSUIT_SAFETY_ENVELOPE_ANKLE_TRIM_LIMIT_RAD_FIELD, .member = &E::ankle_trim_limit_rad, .range = kPositive},
    {.field = EXOSUIT_SAFETY_ENVELOPE_BALANCE_RELEASE_THRUST_SHARE_FIELD, .member = &E::balance_release_thrust_share, .range = kShare},
    {.field = EXOSUIT_SAFETY_ENVELOPE_BALANCE_RELOCK_THRUST_SHARE_FIELD, .member = &E::balance_relock_thrust_share, .range = kShare},
    {.field = EXOSUIT_SAFETY_ENVELOPE_BALANCE_RELEASE_CONTACT_DEBOUNCE_S_FIELD, .member = &E::balance_release_contact_debounce_s, .range = kPositive},
    {.field = EXOSUIT_SAFETY_ENVELOPE_BALANCE_RELEASE_MAX_VZ_M_S_FIELD, .member = &E::balance_release_max_vz_m_s, .range = kPositive},
    {.field = EXOSUIT_SAFETY_ENVELOPE_BALANCE_RELOCK_MAX_VZ_M_S_FIELD, .member = &E::balance_relock_max_vz_m_s, .range = kPositive},
    {.field = EXOSUIT_SAFETY_ENVELOPE_BALANCE_RELEASE_HANDOVER_S_FIELD, .member = &E::balance_release_handover_s, .range = kPositive},
    {.field = EXOSUIT_SAFETY_ENVELOPE_BALANCE_CAPTURE_GAIN_FIELD, .member = &E::balance_capture_gain, .range = kPositive},
    {.field = EXOSUIT_SAFETY_ENVELOPE_BALANCE_HEEL_MARGIN_M_FIELD, .member = &E::balance_heel_margin_m, .range = kPositive},
    {.field = EXOSUIT_SAFETY_ENVELOPE_BALANCE_TOE_MARGIN_M_FIELD, .member = &E::balance_toe_margin_m, .range = kPositive},
    {.field = EXOSUIT_SAFETY_ENVELOPE_BALANCE_TARGET_LEAN_RAD_FIELD, .member = &E::balance_target_lean_rad, .range = kLean},
    {.field = EXOSUIT_SAFETY_ENVELOPE_BALANCE_TRIM_RATE_PER_S_FIELD, .member = &E::balance_trim_rate_per_s, .range = kPositive},
    {.field = EXOSUIT_SAFETY_ENVELOPE_BALANCE_TRIM_MAX_M_FIELD, .member = &E::balance_trim_max_m, .range = kPositive},
    {.field = EXOSUIT_SAFETY_ENVELOPE_BALANCE_TRIM_MAX_LEAN_RAD_FIELD, .member = &E::balance_trim_max_lean_rad, .range = kPositive},
    {.field = EXOSUIT_SAFETY_ENVELOPE_BALANCE_TRIM_MAX_PITCH_RATE_RAD_S_FIELD, .member = &E::balance_trim_max_pitch_rate_rad_s, .range = kPositive},
});
constexpr std::size_t kEnvelopeSwitches = 1;  // floor_barrier_single_fault_tolerant: a bool has no range
static_assert(kEnvelopeRules.size() + kEnvelopeSwitches == static_cast<std::size_t>(EXOSUIT_SAFETY_ENVELOPE_FIELD_COUNT),
              "every SafetyEnvelope number in suit.proto needs a rule here");

constexpr exosuit_envelope_fault kNoFault{.message = EXOSUIT_FAULT_NONE, .field = 0};

constexpr exosuit_envelope_fault envelope_fault(std::int32_t field) noexcept {
    return {.message = EXOSUIT_FAULT_ENVELOPE, .field = field};
}

exosuit_envelope_fault check_fields(const E &envelope) noexcept {
    for (const EnvelopeRule &rule : kEnvelopeRules) {
        if (!holds(rule.range, envelope.*rule.member)) {
            return envelope_fault(rule.field);
        }
    }
    return kNoFault;
}

constexpr exosuit_envelope_fault vehicle_fault(std::int32_t field) noexcept {
    return {.message = EXOSUIT_FAULT_VEHICLE, .field = field};
}

exosuit_envelope_fault check_soles(const exosuit_vehicle_params &vehicle, const Range &range) noexcept {
    if (!holds(range, vehicle.sole_heel_m)) {
        return vehicle_fault(EXOSUIT_VEHICLE_PARAMS_SOLE_HEEL_M_FIELD);
    }
    if (!holds(range, vehicle.sole_toe_m)) {
        return vehicle_fault(EXOSUIT_VEHICLE_PARAMS_SOLE_TOE_M_FIELD);
    }
    if (!holds(range, vehicle.sole_side_m)) {
        return vehicle_fault(EXOSUIT_VEHICLE_PARAMS_SOLE_SIDE_M_FIELD);
    }
    return kNoFault;
}

exosuit_envelope_fault check_vehicle(const exosuit_vehicle_params &vehicle) noexcept {
    if (!holds(kPositive, vehicle.mass_kg)) {
        return vehicle_fault(EXOSUIT_VEHICLE_PARAMS_MASS_KG_FIELD);
    }
    if (!holds(kPositive, vehicle.gravity_m_s2)) {
        return vehicle_fault(EXOSUIT_VEHICLE_PARAMS_GRAVITY_M_S2_FIELD);
    }
    return check_soles(vehicle, kNonNegative);
}

// Pairs must be ordered, and the thrust bounds must let the vehicle both climb
// (max above weight) and sink (min below weight), or no braking is possible.
exosuit_envelope_fault check_relations(const E &envelope, const exosuit_vehicle_params &vehicle) noexcept {
    const double weight = vehicle.mass_kg * vehicle.gravity_m_s2;
    if (!(envelope.max_thrust_n > weight)) {
        return envelope_fault(EXOSUIT_SAFETY_ENVELOPE_MAX_THRUST_N_FIELD);
    }
    if (!(envelope.min_thrust_n < weight)) {
        return envelope_fault(EXOSUIT_SAFETY_ENVELOPE_MIN_THRUST_N_FIELD);
    }
    if (!(envelope.max_altitude_m > envelope.min_altitude_m)) {
        return envelope_fault(EXOSUIT_SAFETY_ENVELOPE_MAX_ALTITUDE_M_FIELD);
    }
    if (!(envelope.failsafe_descent_rate_m_s <= envelope.max_descent_rate_m_s)) {
        return envelope_fault(EXOSUIT_SAFETY_ENVELOPE_FAILSAFE_DESCENT_RATE_M_S_FIELD);
    }
    if (!(envelope.max_touchdown_speed_m_s <= envelope.max_descent_rate_m_s)) {
        return envelope_fault(EXOSUIT_SAFETY_ENVELOPE_MAX_TOUCHDOWN_SPEED_M_S_FIELD);
    }
    return kNoFault;
}

// Weight-on-wheels ground idle (docs/specs/step4_mujoco_flight.md §3.2): arming slower than a touchdown, a
// cutback below the takeoff command, a takeoff the thrusters can make, and a drop speed past any arming speed.
exosuit_envelope_fault check_ground_idle(const E &envelope, const exosuit_vehicle_params &vehicle) noexcept {
    const double weight = vehicle.mass_kg * vehicle.gravity_m_s2;
    if (!(envelope.wow_max_speed_m_s <= envelope.max_touchdown_speed_m_s)) {
        return envelope_fault(EXOSUIT_SAFETY_ENVELOPE_WOW_MAX_SPEED_M_S_FIELD);
    }
    if (!(envelope.wow_cutback_thrust_fraction < envelope.wow_takeoff_thrust_fraction)) {
        return envelope_fault(EXOSUIT_SAFETY_ENVELOPE_WOW_CUTBACK_THRUST_FRACTION_FIELD);
    }
    if (!(envelope.wow_takeoff_thrust_fraction * weight <= envelope.max_thrust_n)) {
        return envelope_fault(EXOSUIT_SAFETY_ENVELOPE_WOW_TAKEOFF_THRUST_FRACTION_FIELD);
    }
    if (!(envelope.wow_max_speed_m_s < envelope.wow_drop_speed_m_s)) {
        return envelope_fault(EXOSUIT_SAFETY_ENVELOPE_WOW_DROP_SPEED_M_S_FIELD);
    }
    if (!(envelope.wow_drop_speed_m_s <= envelope.max_descent_rate_m_s)) {
        return envelope_fault(EXOSUIT_SAFETY_ENVELOPE_WOW_DROP_SPEED_M_S_FIELD);
    }
    return kNoFault;
}

// The standing balance (docs/specs/standing_balance.md): locking again takes more than releasing did, so nothing near either
// limit makes the lock chatter, and the lean it is brought to is itself one the trim may act at.
exosuit_envelope_fault check_balance(const E &envelope) noexcept {
    if (!(envelope.balance_release_thrust_share < envelope.balance_relock_thrust_share)) {
        return envelope_fault(EXOSUIT_SAFETY_ENVELOPE_BALANCE_RELOCK_THRUST_SHARE_FIELD);
    }
    if (!(envelope.balance_release_max_vz_m_s < envelope.balance_relock_max_vz_m_s)) {
        return envelope_fault(EXOSUIT_SAFETY_ENVELOPE_BALANCE_RELOCK_MAX_VZ_M_S_FIELD);
    }
    if (!(std::abs(envelope.balance_target_lean_rad) + envelope.balance_trim_max_lean_rad < envelope.max_tilt_rad)) {
        return envelope_fault(EXOSUIT_SAFETY_ENVELOPE_BALANCE_TRIM_MAX_LEAN_RAD_FIELD);
    }
    return kNoFault;
}

constexpr exosuit_envelope_fault stance_fault(std::int32_t field) noexcept {
    return {.message = EXOSUIT_FAULT_STANCE, .field = field};
}

exosuit_envelope_fault check_feet(const E &envelope, const exosuit_vehicle_params &vehicle, const exosuit_stance_params &p) noexcept {
    if (vehicle.sole_heel_m <= envelope.balance_heel_margin_m) {
        return vehicle_fault(EXOSUIT_VEHICLE_PARAMS_SOLE_HEEL_M_FIELD);
    }
    if (vehicle.sole_toe_m <= envelope.balance_toe_margin_m) {
        return vehicle_fault(EXOSUIT_VEHICLE_PARAMS_SOLE_TOE_M_FIELD);
    }
    const Range over_the_sole{.lo = envelope.balance_heel_margin_m - vehicle.sole_heel_m,
                              .hi = vehicle.sole_toe_m - envelope.balance_toe_margin_m, .lo_open = true, .hi_open = true,};
    if (!holds(over_the_sole, p.centre_ahead_m)) {
        return stance_fault(EXOSUIT_STANCE_PARAMS_CENTRE_AHEAD_M_FIELD);
    }
    if (!holds(kPositive, p.max_torque_nm)) {
        return stance_fault(EXOSUIT_STANCE_PARAMS_MAX_TORQUE_NM_FIELD);
    }
    if (!std::isfinite(p.max_lock_torque_nm) || p.max_lock_torque_nm < p.max_torque_nm) {
        return stance_fault(EXOSUIT_STANCE_PARAMS_MAX_LOCK_TORQUE_NM_FIELD);
    }
    if (!std::isfinite(p.min_angle_rad) || p.min_angle_rad > -envelope.ankle_trim_limit_rad) {
        return stance_fault(EXOSUIT_STANCE_PARAMS_MIN_ANGLE_RAD_FIELD);
    }
    if (!std::isfinite(p.max_angle_rad) || p.max_angle_rad < envelope.ankle_trim_limit_rad) {
        return stance_fault(EXOSUIT_STANCE_PARAMS_MAX_ANGLE_RAD_FIELD);
    }
    return kNoFault;
}

// ---- allocation settings (config/flight_control.yaml) ----------------------------

using F = exosuit_flight_control_config;
struct FlightRule {
    std::int32_t field;
    double exosuit_flight_control_config::*member;
    Range range;
};
constexpr auto kFlightRules = std::to_array<FlightRule>({
    {.field = EXOSUIT_FLIGHT_CONTROL_CONFIG_REGULARIZATION_FIELD, .member = &F::regularization, .range = kPositive},
    {.field = EXOSUIT_FLIGHT_CONTROL_CONFIG_NULL_SPACE_DECAY_S_FIELD, .member = &F::null_space_decay_s, .range = kPositive},
    {.field = EXOSUIT_FLIGHT_CONTROL_CONFIG_TORQUE_TOLERANCE_NM_FIELD, .member = &F::torque_tolerance_nm, .range = kPositive},
    {.field = EXOSUIT_FLIGHT_CONTROL_CONFIG_VERTICAL_TOLERANCE_N_FIELD, .member = &F::vertical_tolerance_n, .range = kPositive},
    {.field = EXOSUIT_FLIGHT_CONTROL_CONFIG_SLEW_THRUST_FLOOR_N_FIELD, .member = &F::slew_thrust_floor_n, .range = kPositive},
    {.field = EXOSUIT_FLIGHT_CONTROL_CONFIG_DIRECTION_EPSILON_N_FIELD, .member = &F::direction_epsilon_n, .range = kPositive},
    {.field = EXOSUIT_FLIGHT_CONTROL_CONFIG_AUTHORITY_REGULARIZATION_FIELD, .member = &F::authority_regularization, .range = kPositive},
    {.field = EXOSUIT_FLIGHT_CONTROL_CONFIG_CONE_REENTRY_MARGIN_RAD_FIELD, .member = &F::cone_reentry_margin_rad, .range = kNonNegative},
    {.field = EXOSUIT_FLIGHT_CONTROL_CONFIG_ATTITUDE_NATURAL_FREQUENCY_RAD_S_FIELD, .member = &F::attitude_natural_frequency_rad_s, .range = kPositive},
    {.field = EXOSUIT_FLIGHT_CONTROL_CONFIG_ATTITUDE_DAMPING_RATIO_FIELD, .member = &F::attitude_damping_ratio, .range = kPositive},
    {.field = EXOSUIT_FLIGHT_CONTROL_CONFIG_ATTITUDE_LEAN_FRACTION_FIELD, .member = &F::attitude_lean_fraction, .range = kOpenUnit},
    {.field = EXOSUIT_FLIGHT_CONTROL_CONFIG_ATTITUDE_ANTIPODAL_TRACE_FIELD, .member = &F::attitude_antipodal_trace, .range = kNegativeCosine},
    {.field = EXOSUIT_FLIGHT_CONTROL_CONFIG_ATTITUDE_ANTIPODAL_ERROR_FLOOR_FIELD, .member = &F::attitude_antipodal_error_floor, .range = kPositive},
    {.field = EXOSUIT_FLIGHT_CONTROL_CONFIG_ATTITUDE_LOG_SERIES_ANGLE_RAD_FIELD, .member = &F::attitude_log_series_angle_rad, .range = kPositive},
    {.field = EXOSUIT_FLIGHT_CONTROL_CONFIG_ATTITUDE_MIN_PRINCIPAL_INERTIA_KGM2_FIELD, .member = &F::attitude_min_principal_inertia_kgm2, .range = kPositive},
    {.field = EXOSUIT_FLIGHT_CONTROL_CONFIG_ATTITUDE_INERTIA_TRIANGLE_TOLERANCE_FIELD, .member = &F::attitude_inertia_triangle_tolerance, .range = kPositive},
    {.field = EXOSUIT_FLIGHT_CONTROL_CONFIG_UNIT_VECTOR_TOLERANCE_FIELD, .member = &F::unit_vector_tolerance, .range = kOpenUnit},
    {.field = EXOSUIT_FLIGHT_CONTROL_CONFIG_ATTITUDE_MIN_PHASE_MARGIN_DEG_FIELD, .member = &F::attitude_min_phase_margin_deg, .range = kRightAngleDeg},
    {.field = EXOSUIT_FLIGHT_CONTROL_CONFIG_ATTITUDE_MIN_DAMPING_RATIO_FIELD, .member = &F::attitude_min_damping_ratio, .range = kPositive},
    {.field = EXOSUIT_FLIGHT_CONTROL_CONFIG_VERIFICATION_TOLERANCE_FIELD, .member = &F::verification_tolerance, .range = kOpenUnit},
    {.field = EXOSUIT_FLIGHT_CONTROL_CONFIG_RELATIVE_TORQUE_TOLERANCE_FIELD, .member = &F::relative_torque_tolerance, .range = kOpenUnit},
    {.field = EXOSUIT_FLIGHT_CONTROL_CONFIG_TORQUE_PIN_FLOOR_NM_FIELD, .member = &F::torque_pin_floor_nm, .range = kPositive},
    {.field = EXOSUIT_FLIGHT_CONTROL_CONFIG_RELATIVE_VERTICAL_TOLERANCE_FIELD, .member = &F::relative_vertical_tolerance, .range = kOpenUnit},
    {.field = EXOSUIT_FLIGHT_CONTROL_CONFIG_VERTICAL_PIN_FLOOR_N_FIELD, .member = &F::vertical_pin_floor_n, .range = kPositive},
    {.field = EXOSUIT_FLIGHT_CONTROL_CONFIG_AUTHORITY_DEADBAND_TORQUE_NM_FIELD, .member = &F::authority_deadband_torque_nm, .range = kNonNegative},
    {.field = EXOSUIT_FLIGHT_CONTROL_CONFIG_AUTHORITY_DEADBAND_FAULTED_TORQUE_NM_FIELD, .member = &F::authority_deadband_faulted_torque_nm, .range = kNonNegative},
    {.field = EXOSUIT_FLIGHT_CONTROL_CONFIG_AUTHORITY_DEADBAND_BOOT_AXIS_RAD_FIELD, .member = &F::authority_deadband_boot_axis_rad, .range = kNonNegative},
    {.field = EXOSUIT_FLIGHT_CONTROL_CONFIG_AUTHORITY_DEADBAND_PALM_AXIS_RAD_FIELD, .member = &F::authority_deadband_palm_axis_rad, .range = kNonNegative},
    {.field = EXOSUIT_FLIGHT_CONTROL_CONFIG_AUTHORITY_DEADBAND_LOW_TORQUE_NM_FIELD, .member = &F::authority_deadband_low_torque_nm, .range = kNonNegative},
    {.field = EXOSUIT_FLIGHT_CONTROL_CONFIG_AUTHORITY_REFRESH_TRIGGER_FRACTION_FIELD, .member = &F::authority_refresh_trigger_fraction, .range = kOpenUnit},
    {.field = EXOSUIT_FLIGHT_CONTROL_CONFIG_AUTHORITY_REFRESH_LEAD_TICKS_FIELD, .member = &F::authority_refresh_lead_ticks, .range = kNonNegative},
    {.field = EXOSUIT_FLIGHT_CONTROL_CONFIG_AUTHORITY_MAX_EXTRAP_FRACTION_FIELD, .member = &F::authority_max_extrap_fraction, .range = kOpenUnit},
});
// The four settings checked outside the table: the three counts and the torque weights.
static_assert(kFlightRules.size() + 4 == static_cast<std::size_t>(EXOSUIT_FLIGHT_CONTROL_CONFIG_FIELD_COUNT),
              "every FlightControlConfig field in suit.proto needs a rule here");

constexpr exosuit_envelope_fault flight_fault(std::int32_t field) noexcept {
    return {.message = EXOSUIT_FAULT_FLIGHT_CONTROL, .field = field};
}

// The relative pins' floors below their absolute pins (step 3 §12, decision 1).
exosuit_envelope_fault check_flight_relations(const F &config) noexcept {
    if (!(config.torque_pin_floor_nm < config.torque_tolerance_nm)) {
        return flight_fault(EXOSUIT_FLIGHT_CONTROL_CONFIG_TORQUE_PIN_FLOOR_NM_FIELD);
    }
    if (!(config.vertical_pin_floor_n < config.vertical_tolerance_n)) {
        return flight_fault(EXOSUIT_FLIGHT_CONTROL_CONFIG_VERTICAL_PIN_FLOOR_N_FIELD);
    }
    // step4 §4.1: the lower LPs' inflation never exceeds the upper ones' (the interpolated reserve rises).
    if (!(config.authority_deadband_low_torque_nm <=
          std::min(config.authority_deadband_torque_nm, config.authority_deadband_faulted_torque_nm))) {
        return flight_fault(EXOSUIT_FLIGHT_CONTROL_CONFIG_AUTHORITY_DEADBAND_LOW_TORQUE_NM_FIELD);
    }
    // The series of θ/sin θ stops at θ⁴: its first dropped term must be under rounding at the threshold.
    const double sixth = std::pow(config.attitude_log_series_angle_rad, 6);
    if (!(kLogSeriesRemainder * sixth <= std::numeric_limits<double>::epsilon())) {
        return flight_fault(EXOSUIT_FLIGHT_CONTROL_CONFIG_ATTITUDE_LOG_SERIES_ANGLE_RAD_FIELD);
    }
    return kNoFault;
}

exosuit_envelope_fault check_flight_fields(const F &config) noexcept {
    const bool facets_ok = config.cone_facets >= 4 && config.cone_facets <= kMaxConeFacets && config.cone_facets % 2 == 0;
    if (!facets_ok) {
        return flight_fault(EXOSUIT_FLIGHT_CONTROL_CONFIG_CONE_FACETS_FIELD);
    }
    if (config.max_iterations < 1 || config.max_iterations > kMaxIterations) {
        return flight_fault(EXOSUIT_FLIGHT_CONTROL_CONFIG_MAX_ITERATIONS_FIELD);
    }
    if (config.authority_refresh_lps_per_tick < 1 || config.authority_refresh_lps_per_tick > kAuthorityLps) {
        return flight_fault(EXOSUIT_FLIGHT_CONTROL_CONFIG_AUTHORITY_REFRESH_LPS_PER_TICK_FIELD);
    }
    const exosuit_vector3 &w = config.torque_weights;
    if (!(holds(kPositive, w.x) && holds(kPositive, w.y) && holds(kPositive, w.z))) {
        return flight_fault(EXOSUIT_FLIGHT_CONTROL_CONFIG_TORQUE_WEIGHTS_FIELD);
    }
    for (const FlightRule &rule : kFlightRules) {
        if (!holds(rule.range, config.*rule.member)) {
            return flight_fault(rule.field);
        }
    }
    return check_flight_relations(config);
}

// Rule F1 for one thruster: back inside the inscribed cone in one tick of gimbal slew (with the margin),
// and back under the umbrella cap from anywhere on the true sphere in one tick of thrust slew.
bool rule_f1_holds(const F &config, const exosuit_thruster_state &t, double dt_s) noexcept {
    const double needed = facet_gap_rad(t.cone_half_angle_rad, config.cone_facets) + config.cone_reentry_margin_rad;
    const double depth = cap_depth_n(t.max_thrust_n, t.cone_half_angle_rad, config.cone_facets);
    return needed < lateral_reach_rad(t.gimbal_rate_rad_s, dt_s) && depth < thrust_step_n(t, dt_s);
}

// Lock 4: the damping floor, then the attitude loop's phase margin against the slowest thruster's lag and one
// control period of delay (docs/specs/step3_limiter_pipeline.md §5a).
exosuit_envelope_fault check_attitude_loop(const F &config, const exosuit_thrusters &thrusters, double dt_s) noexcept {
    if (!(config.attitude_damping_ratio >= config.attitude_min_damping_ratio)) {
        return flight_fault(EXOSUIT_FLIGHT_CONTROL_CONFIG_ATTITUDE_DAMPING_RATIO_FIELD);
    }
    double lag_s = 0.0;
    for (std::size_t i = 0; i < kThrusterSlots; ++i) {
        lag_s = std::max(lag_s, slot_state(thrusters, i).time_constant_s);
    }
    const double margin = phase_margin_deg(config.attitude_natural_frequency_rad_s, config.attitude_damping_ratio,
                                           lag_s, dt_s);
    if (!(margin >= config.attitude_min_phase_margin_deg)) {
        return flight_fault(EXOSUIT_FLIGHT_CONTROL_CONFIG_ATTITUDE_NATURAL_FREQUENCY_RAD_S_FIELD);
    }
    return kNoFault;
}

// step4 §4.4: each slot's delta_a under its inscribed cone, so its certified cone keeps a positive half-angle.
exosuit_envelope_fault check_deadband_axes(const F &config, const exosuit_thrusters &thrusters) noexcept {
    for (std::size_t i = 0; i < kThrusterSlots; ++i) {
        const bool boot = i < 2;
        const double delta = boot ? config.authority_deadband_boot_axis_rad : config.authority_deadband_palm_axis_rad;
        const double cone = slot_state(thrusters, i).cone_half_angle_rad;
        if (!(delta < cone - facet_gap_rad(cone, config.cone_facets))) {
            return flight_fault(boot ? EXOSUIT_FLIGHT_CONTROL_CONFIG_AUTHORITY_DEADBAND_BOOT_AXIS_RAD_FIELD
                                     : EXOSUIT_FLIGHT_CONTROL_CONFIG_AUTHORITY_DEADBAND_PALM_AXIS_RAD_FIELD);
        }
    }
    return kNoFault;
}

// Every slot physical (its Thrusters field number on failure), then rule F1 for each.
exosuit_envelope_fault check_thrusters(const F &config, const exosuit_thrusters &thrusters, double dt_s) noexcept {
    for (std::size_t i = 0; i < kThrusterSlots; ++i) {
        if (!thruster_valid(slot_state(thrusters, i), config.direction_epsilon_n, dt_s)) {
            return {.message = EXOSUIT_FAULT_THRUSTER, .field = static_cast<std::int32_t>(i + 1)};
        }
    }
    for (std::size_t i = 0; i < kThrusterSlots; ++i) {
        if (!rule_f1_holds(config, slot_state(thrusters, i), dt_s)) {
            return flight_fault(EXOSUIT_FLIGHT_CONTROL_CONFIG_CONE_FACETS_FIELD);
        }
    }
    return check_deadband_axes(config, thrusters);
}

// A known geometry; a point mass's levers all exactly zero (S1); and the envelope's max_thrust_n no more than the
// thrusters' summed ratings, or it would promise thrust that does not exist (multi_thruster_flight.md §9.2).
exosuit_envelope_fault check_geometry(const E &envelope, const exosuit_thrusters &thrusters,
                                      exosuit_thruster_geometry geometry) noexcept {
    if (geometry != EXOSUIT_THRUSTER_GEOMETRY_LIVE && geometry != EXOSUIT_THRUSTER_GEOMETRY_POINT_MASS) {
        return {.message = EXOSUIT_FAULT_GEOMETRY, .field = 0};
    }
    double rated_n = 0.0;
    for (std::size_t i = 0; i < kThrusterSlots; ++i) {
        const exosuit_thruster_state &t = slot_state(thrusters, i);
        const bool at_mass = t.lever_m.x == 0.0 && t.lever_m.y == 0.0 && t.lever_m.z == 0.0;
        if (geometry == EXOSUIT_THRUSTER_GEOMETRY_POINT_MASS && !at_mass) {
            return {.message = EXOSUIT_FAULT_THRUSTER, .field = static_cast<std::int32_t>(i + 1)};
        }
        rated_n += t.max_thrust_n;
    }
    if (!(envelope.max_thrust_n <= rated_n)) {
        return envelope_fault(EXOSUIT_SAFETY_ENVELOPE_MAX_THRUST_N_FIELD);
    }
    return kNoFault;
}

// The windows as control ticks. Ground idle and a fall must see at least one whole tick; a fault window shorter than one means the
// first bad reading masks.
exosuit_envelope_fault check_windows(const E &envelope, double control_dt_s) noexcept {
    if (envelope.wow_window_s < control_dt_s || !window_fits(envelope.wow_window_s, control_dt_s)) {
        return envelope_fault(EXOSUIT_SAFETY_ENVELOPE_WOW_WINDOW_S_FIELD);
    }
    if (!window_fits(envelope.thruster_fault_window_s, control_dt_s)) {
        return envelope_fault(EXOSUIT_SAFETY_ENVELOPE_THRUSTER_FAULT_WINDOW_S_FIELD);
    }
    if (!window_fits(envelope.fallen_quiet_s, control_dt_s)) {
        return envelope_fault(EXOSUIT_SAFETY_ENVELOPE_FALLEN_QUIET_S_FIELD);
    }
    if (envelope.fallen_window_s < control_dt_s || !window_fits(envelope.fallen_window_s, control_dt_s)) {
        return envelope_fault(EXOSUIT_SAFETY_ENVELOPE_FALLEN_WINDOW_S_FIELD);
    }
    if (!window_fits(envelope.balance_release_contact_debounce_s, control_dt_s)) {
        return envelope_fault(EXOSUIT_SAFETY_ENVELOPE_BALANCE_RELEASE_CONTACT_DEBOUNCE_S_FIELD);
    }
    return kNoFault;
}

}  // namespace

std::uint64_t whole_ticks(double ticks) noexcept {
    const double shaved = ticks * (1.0 - (kTickQuotientUlps * std::numeric_limits<double>::epsilon()));
    return std::max<std::uint64_t>(1U, static_cast<std::uint64_t>(std::ceil(shaved)));
}

bool window_fits(double window_s, double control_dt_s) noexcept {
    const double ticks = window_s / control_dt_s;
    return ticks < static_cast<double>(kWindowTicks) + 1.0 && whole_ticks(ticks) <= kWindowTicks;
}

double facet_gap_rad(double cone_half_angle_rad, std::uint64_t facets) noexcept {
    const double inscribe = std::cos(std::numbers::pi / static_cast<double>(facets));
    return cone_half_angle_rad - std::atan(inscribed_tan(std::tan(cone_half_angle_rad), inscribe));
}

double cap_depth_n(double max_thrust_n, double cone_half_angle_rad, std::uint64_t facets) noexcept {
    const double inscribe = std::cos(std::numbers::pi / static_cast<double>(facets));
    return max_thrust_n * (1.0 - cap_fraction(std::tan(cone_half_angle_rad), inscribe));
}

double lateral_reach_rad(double gimbal_rate_rad_s, double control_dt_s) noexcept {
    const double step = gimbal_rate_rad_s * control_dt_s;
    return step < std::numbers::pi / 2.0 ? std::atan(std::tan(step) / std::numbers::sqrt2) : 0.0;
}

exosuit_envelope_fault check_flight_control(const exosuit_flight_control_config &config,
                                            const exosuit_thrusters &thrusters, double control_dt_s) noexcept {
    exosuit_envelope_fault fault = check_flight_fields(config);
    if (fault.message == EXOSUIT_FAULT_NONE && !holds(kPositive, control_dt_s)) {
        fault = {.message = EXOSUIT_FAULT_CONTROL_PERIOD, .field = 0};
    }
    if (fault.message == EXOSUIT_FAULT_NONE) {
        fault = check_thrusters(config, thrusters, control_dt_s);
    }
    if (fault.message == EXOSUIT_FAULT_NONE) {
        fault = check_attitude_loop(config, thrusters, control_dt_s);
    }
    return fault;
}

exosuit_envelope_fault check_arming(const exosuit_safety_envelope &envelope, const exosuit_vehicle_params &vehicle,
                                    const exosuit_flight_control_config &config, const exosuit_thrusters &thrusters,
                                    double control_dt_s, exosuit_thruster_geometry geometry) noexcept {
    exosuit_envelope_fault fault = check_envelope(envelope, vehicle);
    if (fault.message == EXOSUIT_FAULT_NONE) {
        fault = check_windows(envelope, control_dt_s);
    }
    if (fault.message == EXOSUIT_FAULT_NONE) {
        fault = check_flight_control(config, thrusters, control_dt_s);
    }
    if (fault.message == EXOSUIT_FAULT_NONE) {
        fault = check_geometry(envelope, thrusters, geometry);
    }
    // A suit with a body stands on soles; without their edges no tilted touchdown would be near the floor.
    if (fault.message == EXOSUIT_FAULT_NONE && geometry == EXOSUIT_THRUSTER_GEOMETRY_LIVE) {
        fault = check_soles(vehicle, kPositive);
    }
    return fault;
}

exosuit_envelope_fault check_stance(const exosuit_safety_envelope &envelope, const exosuit_vehicle_params &vehicle,
                                    const exosuit_stance_params &params, double control_dt_s) noexcept {
    exosuit_envelope_fault fault = check_envelope(envelope, vehicle);
    if (fault.message == EXOSUIT_FAULT_NONE && !holds(kPositive, control_dt_s)) {
        fault = {.message = EXOSUIT_FAULT_CONTROL_PERIOD, .field = 0};
    }
    if (fault.message == EXOSUIT_FAULT_NONE) {
        fault = check_windows(envelope, control_dt_s);
    }
    if (fault.message == EXOSUIT_FAULT_NONE) {
        fault = check_feet(envelope, vehicle, params);
    }
    return fault;
}

exosuit_envelope_fault check_envelope(const exosuit_safety_envelope &envelope,
                                      const exosuit_vehicle_params &vehicle) noexcept {
    exosuit_envelope_fault fault = check_fields(envelope);
    if (fault.message == EXOSUIT_FAULT_NONE) {
        fault = check_vehicle(vehicle);
    }
    if (fault.message == EXOSUIT_FAULT_NONE) {
        fault = check_relations(envelope, vehicle);
    }
    if (fault.message == EXOSUIT_FAULT_NONE) {
        fault = check_ground_idle(envelope, vehicle);
    }
    if (fault.message == EXOSUIT_FAULT_NONE) {
        fault = check_balance(envelope);
    }
    return fault;
}

}  // namespace exosuit
