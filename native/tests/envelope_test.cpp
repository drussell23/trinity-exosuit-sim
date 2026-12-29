// envelope_test.cpp -- the limiter refuses to arm on any missing, non-finite,
// out-of-range or inconsistent bound, and names the field.
#include "check.hpp"
#include "fixture.hpp"

#include "exosuit/envelope.hpp"

#include <array>
#include <limits>
#include <string_view>

using exosuit::check_envelope;
using exosuit::test::check;
using exosuit::test::envelope;
using exosuit::test::vehicle;

namespace {

constexpr double kNaN = std::numeric_limits<double>::quiet_NaN();
constexpr double kInf = std::numeric_limits<double>::infinity();

struct FieldCase {
    double exosuit_safety_envelope::*member;
    std::int32_t field;
};

using E = exosuit_safety_envelope;
constexpr auto kFields = std::to_array<FieldCase>({
    {.member = &E::max_thrust_n, .field = EXOSUIT_SAFETY_ENVELOPE_MAX_THRUST_N_FIELD},
    {.member = &E::min_thrust_n, .field = EXOSUIT_SAFETY_ENVELOPE_MIN_THRUST_N_FIELD},
    {.member = &E::max_thrust_slew_n_per_s, .field = EXOSUIT_SAFETY_ENVELOPE_MAX_THRUST_SLEW_N_PER_S_FIELD},
    {.member = &E::max_tilt_rad, .field = EXOSUIT_SAFETY_ENVELOPE_MAX_TILT_RAD_FIELD},
    {.member = &E::max_angular_rate_rad_s, .field = EXOSUIT_SAFETY_ENVELOPE_MAX_ANGULAR_RATE_RAD_S_FIELD},
    {.member = &E::min_altitude_m, .field = EXOSUIT_SAFETY_ENVELOPE_MIN_ALTITUDE_M_FIELD},
    {.member = &E::max_altitude_m, .field = EXOSUIT_SAFETY_ENVELOPE_MAX_ALTITUDE_M_FIELD},
    {.member = &E::max_descent_rate_m_s, .field = EXOSUIT_SAFETY_ENVELOPE_MAX_DESCENT_RATE_M_S_FIELD},
    {.member = &E::watchdog_timeout_ms, .field = EXOSUIT_SAFETY_ENVELOPE_WATCHDOG_TIMEOUT_MS_FIELD},
    {.member = &E::min_battery_soc, .field = EXOSUIT_SAFETY_ENVELOPE_MIN_BATTERY_SOC_FIELD},
    {.member = &E::max_temp_c, .field = EXOSUIT_SAFETY_ENVELOPE_MAX_TEMP_C_FIELD},
    {.member = &E::max_quaternion_norm_error, .field = EXOSUIT_SAFETY_ENVELOPE_MAX_QUATERNION_NORM_ERROR_FIELD},
    {.member = &E::brake_authority_fraction, .field = EXOSUIT_SAFETY_ENVELOPE_BRAKE_AUTHORITY_FRACTION_FIELD},
    {.member = &E::failsafe_descent_rate_m_s, .field = EXOSUIT_SAFETY_ENVELOPE_FAILSAFE_DESCENT_RATE_M_S_FIELD},
    {.member = &E::failsafe_rate_gain_per_s, .field = EXOSUIT_SAFETY_ENVELOPE_FAILSAFE_RATE_GAIN_PER_S_FIELD},
    {.member = &E::max_touchdown_speed_m_s, .field = EXOSUIT_SAFETY_ENVELOPE_MAX_TOUCHDOWN_SPEED_M_S_FIELD},
    {.member = &E::min_moment_reserve_nm, .field = EXOSUIT_SAFETY_ENVELOPE_MIN_MOMENT_RESERVE_NM_FIELD},
    {.member = &E::wow_window_s, .field = EXOSUIT_SAFETY_ENVELOPE_WOW_WINDOW_S_FIELD},
    {.member = &E::wow_min_contact_fraction, .field = EXOSUIT_SAFETY_ENVELOPE_WOW_MIN_CONTACT_FRACTION_FIELD},
    {.member = &E::thruster_fault_residual_n, .field = EXOSUIT_SAFETY_ENVELOPE_THRUSTER_FAULT_RESIDUAL_N_FIELD},
    {.member = &E::thruster_fault_window_s, .field = EXOSUIT_SAFETY_ENVELOPE_THRUSTER_FAULT_WINDOW_S_FIELD},
    {.member = &E::thruster_fault_lag_tolerance, .field = EXOSUIT_SAFETY_ENVELOPE_THRUSTER_FAULT_LAG_TOLERANCE_FIELD},
    {.member = &E::wow_max_speed_m_s, .field = EXOSUIT_SAFETY_ENVELOPE_WOW_MAX_SPEED_M_S_FIELD},
    {.member = &E::wow_cutback_thrust_fraction, .field = EXOSUIT_SAFETY_ENVELOPE_WOW_CUTBACK_THRUST_FRACTION_FIELD},
    {.member = &E::wow_takeoff_thrust_fraction, .field = EXOSUIT_SAFETY_ENVELOPE_WOW_TAKEOFF_THRUST_FRACTION_FIELD},
    {.member = &E::wow_contact_gap_m, .field = EXOSUIT_SAFETY_ENVELOPE_WOW_CONTACT_GAP_M_FIELD},
    {.member = &E::wow_drop_speed_m_s, .field = EXOSUIT_SAFETY_ENVELOPE_WOW_DROP_SPEED_M_S_FIELD},
    {.member = &E::fault_lift_rise_n_per_s, .field = EXOSUIT_SAFETY_ENVELOPE_FAULT_LIFT_RISE_N_PER_S_FIELD},
    {.member = &E::fallen_quiet_s, .field = EXOSUIT_SAFETY_ENVELOPE_FALLEN_QUIET_S_FIELD},
    {.member = &E::fallen_window_s, .field = EXOSUIT_SAFETY_ENVELOPE_FALLEN_WINDOW_S_FIELD},
    {.member = &E::fallen_min_contact_fraction, .field = EXOSUIT_SAFETY_ENVELOPE_FALLEN_MIN_CONTACT_FRACTION_FIELD},
});
static_assert(kFields.size() + 1 == static_cast<std::size_t>(EXOSUIT_SAFETY_ENVELOPE_FIELD_COUNT));

void expect_fault(const E &e, const exosuit_vehicle_params &v, std::int32_t message, std::int32_t field,
                  std::string_view what) {
    const exosuit_envelope_fault fault = check_envelope(e, v);
    check(fault.message == message && fault.field == field, what);
}

void every_field_rejects_nan_and_infinity() {
    for (const FieldCase &c : kFields) {
        for (const double bad : {kNaN, kInf, -kInf}) {
            E e = envelope();
            e.*c.member = bad;
            expect_fault(e, vehicle(), EXOSUIT_FAULT_ENVELOPE, c.field, "non-finite field is named");
        }
    }
}

void ranges_and_relations() {
    E e = envelope();
    e.max_altitude_m = e.min_altitude_m;
    expect_fault(e, vehicle(), EXOSUIT_FAULT_ENVELOPE, EXOSUIT_SAFETY_ENVELOPE_MAX_ALTITUDE_M_FIELD, "inverted altitude");
    e = envelope();
    e.max_thrust_n = exosuit::test::hover_n();
    expect_fault(e, vehicle(), EXOSUIT_FAULT_ENVELOPE, EXOSUIT_SAFETY_ENVELOPE_MAX_THRUST_N_FIELD, "cannot hover");
    e = envelope();
    e.min_thrust_n = exosuit::test::hover_n();
    expect_fault(e, vehicle(), EXOSUIT_FAULT_ENVELOPE, EXOSUIT_SAFETY_ENVELOPE_MIN_THRUST_N_FIELD, "cannot sink");
    e = envelope();
    e.failsafe_descent_rate_m_s = e.max_descent_rate_m_s + 1.0;
    expect_fault(e, vehicle(), EXOSUIT_FAULT_ENVELOPE, EXOSUIT_SAFETY_ENVELOPE_FAILSAFE_DESCENT_RATE_M_S_FIELD,
                 "failsafe faster than allowed");
    e = envelope();
    e.max_touchdown_speed_m_s = e.max_descent_rate_m_s * 2.0;
    expect_fault(e, vehicle(), EXOSUIT_FAULT_ENVELOPE, EXOSUIT_SAFETY_ENVELOPE_MAX_TOUCHDOWN_SPEED_M_S_FIELD,
                 "touchdown faster than allowed descent");
    e = envelope();
    e.min_battery_soc = 1.0;
    expect_fault(e, vehicle(), EXOSUIT_FAULT_ENVELOPE, EXOSUIT_SAFETY_ENVELOPE_MIN_BATTERY_SOC_FIELD, "soc 1.0");
    e = envelope();
    e.max_tilt_rad = 2.0;
    expect_fault(e, vehicle(), EXOSUIT_FAULT_ENVELOPE, EXOSUIT_SAFETY_ENVELOPE_MAX_TILT_RAD_FIELD, "tilt past 90 deg");
}

// Weight-on-wheels (docs/specs/step4_mujoco_flight.md §3.2): each relation refused, naming its field.
void ground_idle_relations() {
    E e = envelope();
    e.wow_max_speed_m_s = e.max_touchdown_speed_m_s * 2.0;
    expect_fault(e, vehicle(), EXOSUIT_FAULT_ENVELOPE, EXOSUIT_SAFETY_ENVELOPE_WOW_MAX_SPEED_M_S_FIELD,
                 "arming faster than a touchdown");
    e = envelope();
    e.wow_cutback_thrust_fraction = e.wow_takeoff_thrust_fraction;
    expect_fault(e, vehicle(), EXOSUIT_FAULT_ENVELOPE, EXOSUIT_SAFETY_ENVELOPE_WOW_CUTBACK_THRUST_FRACTION_FIELD,
                 "no hysteresis");
    e = envelope();
    e.wow_takeoff_thrust_fraction = (e.max_thrust_n / exosuit::test::hover_n()) * 1.01;
    e.wow_cutback_thrust_fraction = 1.01;
    expect_fault(e, vehicle(), EXOSUIT_FAULT_ENVELOPE, EXOSUIT_SAFETY_ENVELOPE_WOW_TAKEOFF_THRUST_FRACTION_FIELD,
                 "takeoff past the thrusters");
    e = envelope();
    e.wow_drop_speed_m_s = e.wow_max_speed_m_s;
    expect_fault(e, vehicle(), EXOSUIT_FAULT_ENVELOPE, EXOSUIT_SAFETY_ENVELOPE_WOW_DROP_SPEED_M_S_FIELD,
                 "drop speed within the arming speed");
    e = envelope();
    e.wow_drop_speed_m_s = e.max_descent_rate_m_s * 2.0;
    expect_fault(e, vehicle(), EXOSUIT_FAULT_ENVELOPE, EXOSUIT_SAFETY_ENVELOPE_WOW_DROP_SPEED_M_S_FIELD,
                 "drop speed past the descent limit");
    e = envelope();
    e.wow_contact_gap_m = 0.0;
    expect_fault(e, vehicle(), EXOSUIT_FAULT_ENVELOPE, EXOSUIT_SAFETY_ENVELOPE_WOW_CONTACT_GAP_M_FIELD, "zero gap");
}

// Step 5: a residual limit of zero would trust no sensor, and a lag tolerance of one allows no lag at all.
void thruster_fault_ranges() {
    E e = envelope();
    e.thruster_fault_residual_n = 0.0;
    expect_fault(e, vehicle(), EXOSUIT_FAULT_ENVELOPE, EXOSUIT_SAFETY_ENVELOPE_THRUSTER_FAULT_RESIDUAL_N_FIELD, "no residual");
    for (const double bad : {-300.0, 0.0}) {
        e = envelope();
        e.fault_lift_rise_n_per_s = bad;
        expect_fault(e, vehicle(), EXOSUIT_FAULT_ENVELOPE, EXOSUIT_SAFETY_ENVELOPE_FAULT_LIFT_RISE_N_PER_S_FIELD, "a rise not over 0");
    }
    for (const double bad : {-0.1, 1.0}) {
        e = envelope();
        e.thruster_fault_lag_tolerance = bad;
        expect_fault(e, vehicle(), EXOSUIT_FAULT_ENVELOPE, EXOSUIT_SAFETY_ENVELOPE_THRUSTER_FAULT_LAG_TOLERANCE_FIELD,
                     "lag tolerance outside [0, 1)");
    }
}

// Lock 2: the fault window is whole ticks, at least one however short, and no longer than any window may be.
void the_fault_window_is_whole_ticks() {
    constexpr double dt = exosuit::test::kControlDt;
    check(exosuit::whole_ticks(0.03 / dt) == 3U && exosuit::whole_ticks(0.0301 / dt) == 4U && exosuit::whole_ticks(1e-4 / dt) == 1U,
          "rounded up past double rounding, at least one");
    exosuit::SafetyLimiter::Arming a = exosuit::test::arming();
    const auto fault = [&a](double window_s) {
        a.envelope.thruster_fault_window_s = window_s;
        return exosuit::check_arming(a.envelope, a.vehicle, a.flight_control, a.thrusters, a.control_dt_s, a.geometry);
    };
    check(fault(1e-4).message == EXOSUIT_FAULT_NONE && fault(0.64).message == EXOSUIT_FAULT_NONE, "1 and 64 ticks arm");
    check(fault(0.65).field == EXOSUIT_SAFETY_ENVELOPE_THRUSTER_FAULT_WINDOW_S_FIELD &&
          fault(1e300).field == EXOSUIT_SAFETY_ENVELOPE_THRUSTER_FAULT_WINDOW_S_FIELD, "more is refused, however much");
}

void vehicle_is_checked() {
    exosuit_vehicle_params v = vehicle();
    v.mass_kg = 0.0;
    expect_fault(envelope(), v, EXOSUIT_FAULT_VEHICLE, EXOSUIT_VEHICLE_PARAMS_MASS_KG_FIELD, "zero mass");
    v = vehicle();
    v.gravity_m_s2 = kNaN;
    expect_fault(envelope(), v, EXOSUIT_FAULT_VEHICLE, EXOSUIT_VEHICLE_PARAMS_GRAVITY_M_S2_FIELD, "nan gravity");
}

}  // namespace

int main() {
    check(check_envelope(envelope(), vehicle()).message == EXOSUIT_FAULT_NONE, "nominal envelope arms");
    every_field_rejects_nan_and_infinity();
    ranges_and_relations();
    ground_idle_relations();
    thruster_fault_ranges();
    the_fault_window_is_whole_ticks();
    vehicle_is_checked();
    return exosuit::test::finish("envelope_test");
}
