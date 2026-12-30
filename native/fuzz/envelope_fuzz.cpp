// envelope_fuzz.cpp -- arbitrary envelopes and vehicles, armed with N-120's thrusters and flight-control
// settings in either geometry. Either the limiter refuses to arm and names a real field, or it arms and its very
// first ticks (hovering, climbing, falling) give finite thrust that its thrusters can make.
#include "byte_reader.hpp"

#include "../tests/fixture.hpp"

#include "exosuit/envelope.hpp"
#include "exosuit/safety_limiter.hpp"

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <span>

namespace {

using exosuit::fuzz::ByteReader;

// The highest field number, not how many there are: 20 is retired.
constexpr std::int32_t kLastEnvelopeField = EXOSUIT_SAFETY_ENVELOPE_BALANCE_TRIM_MAX_PITCH_RATE_RAD_S_FIELD;

void require(bool held) {
    if (!held) {
        std::abort();
    }
}

exosuit_safety_envelope envelope(ByteReader &in) {
    exosuit_safety_envelope e{};
    for (double *field : {&e.max_thrust_n, &e.min_thrust_n, &e.max_thrust_slew_n_per_s, &e.max_tilt_rad,
                          &e.max_angular_rate_rad_s, &e.min_altitude_m, &e.max_altitude_m, &e.max_descent_rate_m_s,
                          &e.watchdog_timeout_ms, &e.min_battery_soc, &e.max_temp_c, &e.max_quaternion_norm_error,
                          &e.brake_authority_fraction, &e.failsafe_descent_rate_m_s, &e.failsafe_rate_gain_per_s,
                          &e.max_touchdown_speed_m_s, &e.min_moment_reserve_nm, &e.wow_max_speed_m_s,
                          &e.wow_cutback_thrust_fraction, &e.wow_takeoff_thrust_fraction, &e.wow_contact_gap_m,
                          &e.wow_drop_speed_m_s, &e.wow_window_s, &e.wow_min_contact_fraction,
                          &e.thruster_fault_residual_n, &e.thruster_fault_window_s, &e.thruster_fault_lag_tolerance,
                          &e.fault_lift_rise_n_per_s, &e.fallen_quiet_s, &e.fallen_window_s, &e.fallen_min_contact_fraction,
                          &e.ankle_trim_below_m, &e.ankle_trim_rate_rad_s, &e.ankle_trim_limit_rad,
                          &e.balance_release_thrust_share, &e.balance_relock_thrust_share, &e.balance_release_contact_debounce_s,
                          &e.balance_release_max_vz_m_s, &e.balance_relock_max_vz_m_s, &e.balance_release_handover_s,
                          &e.balance_capture_gain, &e.balance_heel_margin_m, &e.balance_toe_margin_m,
                          &e.balance_target_lean_rad, &e.balance_trim_rate_per_s, &e.balance_trim_max_m,
                          &e.balance_trim_max_lean_rad, &e.balance_trim_max_pitch_rate_rad_s}) {
        *field = in.take<double>();
    }
    e.floor_barrier_single_fault_tolerant = (in.take<std::uint8_t>() & 1U) != 0U;
    return e;
}

// The force all four thrusters together can make, at most.
double thrusters_max_n(const exosuit_thrusters &t) {
    double total = 0.0;
    for (std::size_t i = 0; i < exosuit::kThrusterSlots; ++i) {
        total += exosuit::slot_state(t, i).max_thrust_n;
    }
    return total;
}

void fly_a_little(const exosuit::SafetyLimiter::Arming &a) {
    for (const double climb : {0.0, 30.0, -30.0}) {
        exosuit::test::Suit suit(a);
        require(suit.armed());
        exosuit_suit_state s = exosuit::test::state_at(a.envelope.min_altitude_m + 10.0, climb);
        s.thrusters = a.thrusters;
        s.max_temp_c = a.envelope.max_temp_c;
        for (std::uint64_t t = 1; t <= 3; ++t) {
            const exosuit_thrust_command c = exosuit::test::command(t, exosuit::kUp * a.envelope.max_thrust_n);
            const exosuit_safety_status out = suit.evaluate(s, &c, t * exosuit::test::kTickNs);
            require(exosuit::finite(out.thrust_n));
            require(exosuit::norm(out.thrust_n) <= thrusters_max_n(a.thrusters) * (1.0 + 1e-9));
        }
    }
}

bool names_a_field(const exosuit_envelope_fault &f) {
    switch (f.message) {
    case EXOSUIT_FAULT_ENVELOPE:
        return f.field >= 1 && f.field <= kLastEnvelopeField;
    case EXOSUIT_FAULT_VEHICLE:
        return f.field >= 1 && f.field <= EXOSUIT_VEHICLE_PARAMS_FIELD_COUNT;
    case EXOSUIT_FAULT_FLIGHT_CONTROL:
        return f.field >= 1 && f.field <= EXOSUIT_FLIGHT_CONTROL_CONFIG_FIELD_COUNT;
    case EXOSUIT_FAULT_THRUSTER:
        return f.field >= 1 && f.field <= EXOSUIT_THRUSTERS_FIELD_COUNT;
    case EXOSUIT_FAULT_CONTROL_PERIOD:
    case EXOSUIT_FAULT_GEOMETRY:
        return true;
    default:
        return false;
    }
}

}  // namespace

extern "C" int LLVMFuzzerTestOneInput(const std::uint8_t *data, std::size_t size) {
    ByteReader in(std::span<const std::uint8_t>(data, size));
    const exosuit_safety_envelope e = envelope(in);
    const exosuit_vehicle_params v{.mass_kg = in.take<double>(), .gravity_m_s2 = in.take<double>(), .sole_heel_m = in.take<double>(),
                                   .sole_toe_m = in.take<double>(), .sole_side_m = in.take<double>()};
    const bool live = (in.take<std::uint8_t>() & 1U) != 0U;
    exosuit::SafetyLimiter::Arming a =
        exosuit::test::arming(live ? EXOSUIT_THRUSTER_GEOMETRY_LIVE : EXOSUIT_THRUSTER_GEOMETRY_POINT_MASS);
    a.envelope = e;
    a.vehicle = v;
    exosuit_envelope_fault fault{};
    auto limiter = exosuit::SafetyLimiter::create(a, fault);
    if (limiter == nullptr) {
        require(names_a_field(fault));
        return 0;
    }
    require(exosuit::check_arming(e, v, a.flight_control, a.thrusters, a.control_dt_s, a.geometry).message ==
            EXOSUIT_FAULT_NONE);
    fly_a_little(a);
    return 0;
}
