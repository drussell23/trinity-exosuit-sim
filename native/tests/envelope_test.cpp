// envelope_test.cpp -- the limiter refuses to arm on any missing, non-finite,
// out-of-range or inconsistent bound, and names the field.
#include "check.hpp"
#include "fixture.hpp"

#include "exosuit/envelope.hpp"

#include <array>
#include <limits>
#include <string_view>
#include <tuple>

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
    {.member = &E::ankle_trim_below_m, .field = EXOSUIT_SAFETY_ENVELOPE_ANKLE_TRIM_BELOW_M_FIELD},
    {.member = &E::ankle_trim_rate_rad_s, .field = EXOSUIT_SAFETY_ENVELOPE_ANKLE_TRIM_RATE_RAD_S_FIELD},
    {.member = &E::ankle_trim_limit_rad, .field = EXOSUIT_SAFETY_ENVELOPE_ANKLE_TRIM_LIMIT_RAD_FIELD},
    {.member = &E::balance_release_thrust_share, .field = EXOSUIT_SAFETY_ENVELOPE_BALANCE_RELEASE_THRUST_SHARE_FIELD},
    {.member = &E::balance_relock_thrust_share, .field = EXOSUIT_SAFETY_ENVELOPE_BALANCE_RELOCK_THRUST_SHARE_FIELD},
    {.member = &E::balance_release_contact_debounce_s, .field = EXOSUIT_SAFETY_ENVELOPE_BALANCE_RELEASE_CONTACT_DEBOUNCE_S_FIELD},
    {.member = &E::balance_release_max_vz_m_s, .field = EXOSUIT_SAFETY_ENVELOPE_BALANCE_RELEASE_MAX_VZ_M_S_FIELD},
    {.member = &E::balance_relock_max_vz_m_s, .field = EXOSUIT_SAFETY_ENVELOPE_BALANCE_RELOCK_MAX_VZ_M_S_FIELD},
    {.member = &E::balance_release_handover_s, .field = EXOSUIT_SAFETY_ENVELOPE_BALANCE_RELEASE_HANDOVER_S_FIELD},
    {.member = &E::balance_capture_gain, .field = EXOSUIT_SAFETY_ENVELOPE_BALANCE_CAPTURE_GAIN_FIELD},
    {.member = &E::balance_heel_margin_m, .field = EXOSUIT_SAFETY_ENVELOPE_BALANCE_HEEL_MARGIN_M_FIELD},
    {.member = &E::balance_toe_margin_m, .field = EXOSUIT_SAFETY_ENVELOPE_BALANCE_TOE_MARGIN_M_FIELD},
    {.member = &E::balance_target_lean_rad, .field = EXOSUIT_SAFETY_ENVELOPE_BALANCE_TARGET_LEAN_RAD_FIELD},
    {.member = &E::balance_trim_rate_per_s, .field = EXOSUIT_SAFETY_ENVELOPE_BALANCE_TRIM_RATE_PER_S_FIELD},
    {.member = &E::balance_trim_max_m, .field = EXOSUIT_SAFETY_ENVELOPE_BALANCE_TRIM_MAX_M_FIELD},
    {.member = &E::balance_trim_max_lean_rad, .field = EXOSUIT_SAFETY_ENVELOPE_BALANCE_TRIM_MAX_LEAN_RAD_FIELD},
    {.member = &E::balance_trim_max_pitch_rate_rad_s, .field = EXOSUIT_SAFETY_ENVELOPE_BALANCE_TRIM_MAX_PITCH_RATE_RAD_S_FIELD},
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

// The standing balance (docs/specs/standing_balance.md): no hysteresis, a window too long, or feet nobody stands on: refused.
void balance_relations() {
    E e = envelope();
    e.balance_relock_thrust_share = e.balance_release_thrust_share;
    expect_fault(e, vehicle(), EXOSUIT_FAULT_ENVELOPE, EXOSUIT_SAFETY_ENVELOPE_BALANCE_RELOCK_THRUST_SHARE_FIELD, "thrust: no hysteresis");
    e = envelope();
    e.balance_relock_max_vz_m_s = e.balance_release_max_vz_m_s;
    expect_fault(e, vehicle(), EXOSUIT_FAULT_ENVELOPE, EXOSUIT_SAFETY_ENVELOPE_BALANCE_RELOCK_MAX_VZ_M_S_FIELD, "speed: no hysteresis");
    e = envelope();
    e.balance_trim_max_lean_rad = e.max_tilt_rad;
    expect_fault(e, vehicle(), EXOSUIT_FAULT_ENVELOPE, EXOSUIT_SAFETY_ENVELOPE_BALANCE_TRIM_MAX_LEAN_RAD_FIELD, "trims a fallen suit");
}

void the_feet_are_checked() {
    using P = exosuit_stance_params;
    struct Bad { double P::*member; double value; std::int32_t field; };
    const auto kBad = std::to_array<Bad>({
        {.member = &P::centre_ahead_m, .value = -0.07, .field = EXOSUIT_STANCE_PARAMS_CENTRE_AHEAD_M_FIELD},
        {.member = &P::centre_ahead_m, .value = 0.23, .field = EXOSUIT_STANCE_PARAMS_CENTRE_AHEAD_M_FIELD},
        {.member = &P::max_torque_nm, .value = 0.0, .field = EXOSUIT_STANCE_PARAMS_MAX_TORQUE_NM_FIELD},
        {.member = &P::max_lock_torque_nm, .value = 59.0, .field = EXOSUIT_STANCE_PARAMS_MAX_LOCK_TORQUE_NM_FIELD},
        {.member = &P::min_angle_rad, .value = -0.05, .field = EXOSUIT_STANCE_PARAMS_MIN_ANGLE_RAD_FIELD},
        {.member = &P::max_angle_rad, .value = 0.05, .field = EXOSUIT_STANCE_PARAMS_MAX_ANGLE_RAD_FIELD},
    });
    const auto fault_of = [](const P &p, const E &e) { return exosuit::check_stance(e, vehicle(), p, exosuit::test::kControlDt); };
    check(fault_of(exosuit::test::stance_params(), envelope()).message == EXOSUIT_FAULT_NONE, "N-120's feet stand");
    for (const Bad &bad : kBad) {
        P p = exosuit::test::stance_params();
        p.*bad.member = bad.value;
        const exosuit_envelope_fault fault = fault_of(p, envelope());
        check(fault.message == EXOSUIT_FAULT_STANCE && fault.field == bad.field, "the bad foot is named");
    }
    E e = envelope();
    e.balance_release_contact_debounce_s = 1.0;  // 100 ticks, over 64
    check(fault_of(exosuit::test::stance_params(), e).field == EXOSUIT_SAFETY_ENVELOPE_BALANCE_RELEASE_CONTACT_DEBOUNCE_S_FIELD, "too long");
}

// Only a point mass has no soles, and the balance needs room inside them. Each edge is named.
void a_suit_with_a_body_needs_soles() {
    using V = exosuit_vehicle_params;
    struct Edge { double V::*member; std::int32_t field; };
    const auto kEdges = std::to_array<Edge>({{.member = &V::sole_heel_m, .field = EXOSUIT_VEHICLE_PARAMS_SOLE_HEEL_M_FIELD},
                                             {.member = &V::sole_toe_m, .field = EXOSUIT_VEHICLE_PARAMS_SOLE_TOE_M_FIELD},
                                             {.member = &V::sole_side_m, .field = EXOSUIT_VEHICLE_PARAMS_SOLE_SIDE_M_FIELD},});
    for (const Edge &edge : kEdges) {
        auto live = exosuit::test::arming(EXOSUIT_THRUSTER_GEOMETRY_LIVE);
        auto point = exosuit::test::arming(EXOSUIT_THRUSTER_GEOMETRY_POINT_MASS);
        live.vehicle.*edge.member = 0.0;
        point.vehicle.*edge.member = 0.0;
        exosuit_envelope_fault fault{};
        check(exosuit::SafetyLimiter::create(point, fault) != nullptr, "a point mass has none");
        check(exosuit::SafetyLimiter::create(live, fault) == nullptr && fault.message == EXOSUIT_FAULT_VEHICLE && fault.field == edge.field,
              "with a body: refused, and named");
        for (const double bad : {-0.1, kNaN, kInf}) {
            point.vehicle.*edge.member = bad;
            expect_fault(point.envelope, point.vehicle, EXOSUIT_FAULT_VEHICLE, edge.field, "no such edge");
        }
    }
    for (const auto &[member, margin, field] : {std::tuple{&V::sole_heel_m, envelope().balance_heel_margin_m, EXOSUIT_VEHICLE_PARAMS_SOLE_HEEL_M_FIELD},
                                                std::tuple{&V::sole_toe_m, envelope().balance_toe_margin_m, EXOSUIT_VEHICLE_PARAMS_SOLE_TOE_M_FIELD},}) {
        V v = vehicle();
        v.*member = margin;
        const exosuit_envelope_fault fault = exosuit::check_stance(envelope(), v, exosuit::test::stance_params(), exosuit::test::kControlDt);
        check(fault.message == EXOSUIT_FAULT_VEHICLE && fault.field == field, "no room inside the margin to push on");
    }
}

}  // namespace

int main() {
    balance_relations();
    the_feet_are_checked();
    a_suit_with_a_body_needs_soles();
    check(check_envelope(envelope(), vehicle()).message == EXOSUIT_FAULT_NONE, "nominal envelope arms");
    every_field_rejects_nan_and_infinity();
    ranges_and_relations();
    ground_idle_relations();
    thruster_fault_ranges();
    the_fault_window_is_whole_ticks();
    vehicle_is_checked();
    return exosuit::test::finish("envelope_test");
}
