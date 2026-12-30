// fixture.hpp -- a nominal envelope, vehicle, arming and state the native tests start from, and a limiter (Suit) whose
// thrusters do as they are told, exactly as fast as they are rated.
#ifndef EXOSUIT_TESTS_FIXTURE_HPP
#define EXOSUIT_TESTS_FIXTURE_HPP

#include "allocator_fixture.hpp"

#include "exosuit/allocation_geometry.hpp"
#include "exosuit/ffi.h"
#include "exosuit/attitude.hpp"
#include "exosuit/safety_limiter.hpp"
#include "exosuit/thrust_band.hpp"
#include "exosuit/vec3.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>

namespace exosuit::test {

inline constexpr std::uint64_t kTickNs = 10'000'000;  // 100 Hz

inline exosuit_safety_envelope envelope() noexcept {
    return {.max_thrust_n = 2000.0, .min_thrust_n = 0.0, .max_thrust_slew_n_per_s = 4000.0,
            .max_tilt_rad = 0.6, .max_angular_rate_rad_s = 3.0, .min_altitude_m = 0.0,
            .max_altitude_m = 500.0, .max_descent_rate_m_s = 10.0, .watchdog_timeout_ms = 250.0,
            .min_battery_soc = 0.15, .max_temp_c = 85.0, .max_quaternion_norm_error = 0.01,
            .brake_authority_fraction = 0.8, .failsafe_descent_rate_m_s = 2.0,
            .failsafe_rate_gain_per_s = 1.5, .max_touchdown_speed_m_s = 0.5, .min_moment_reserve_nm = 20.0,
            .thruster_fault_residual_n = 60.0, .thruster_fault_window_s = 0.03,
            .wow_max_speed_m_s = 0.05, .wow_cutback_thrust_fraction = 1.01,
            .wow_takeoff_thrust_fraction = 1.05, .wow_contact_gap_m = 0.02, .wow_drop_speed_m_s = 0.30,
            .wow_window_s = 0.20, .wow_min_contact_fraction = 0.10,
            .thruster_fault_lag_tolerance = 0.5, .floor_barrier_single_fault_tolerant = true,
            .fault_lift_rise_n_per_s = 300.0,
            .fallen_quiet_s = 0.10, .fallen_window_s = 0.50, .fallen_min_contact_fraction = 0.50,
            .ankle_trim_below_m = 3.0, .ankle_trim_rate_rad_s = 0.1, .ankle_trim_limit_rad = 0.1,
            .balance_release_thrust_share = 0.8, .balance_relock_thrust_share = 0.9, .balance_release_contact_debounce_s = 0.05,
            .balance_release_max_vz_m_s = 0.10, .balance_relock_max_vz_m_s = 0.30, .balance_release_handover_s = 0.1,
            .balance_capture_gain = 1.0, .balance_heel_margin_m = 0.015, .balance_toe_margin_m = 0.020,
            .balance_target_lean_rad = 0.0122, .balance_trim_rate_per_s = 0.5, .balance_trim_max_m = 0.03,
            .balance_trim_max_lean_rad = 0.10, .balance_trim_max_pitch_rate_rad_s = 0.05,
    };
}

// N-120's weight and soles (config/suit_spec.yaml).
inline exosuit_vehicle_params vehicle() noexcept { return {.mass_kg = 100.0, .gravity_m_s2 = 9.80665, .sole_heel_m = 0.081, .sole_toe_m = 0.247,
                                                                .sole_side_m = 0.2855,}; }

// N-120's ankles (config/suit_spec.yaml), the pilot's centre 4 mm ahead of the ankles.
inline exosuit_stance_params stance_params() noexcept {
    return {.centre_ahead_m = 0.004, .max_torque_nm = 60.0, .min_angle_rad = -0.5, .max_angle_rad = 0.5,
            .max_lock_torque_nm = 500.0,};
}

inline double hover_n() noexcept { return vehicle().mass_kg * vehicle().gravity_m_s2; }

// N-120's thrusters as a point mass flies them (S1): body-frame axes, every lever zero.
inline exosuit_thrusters point_mass_thrusters() noexcept {
    exosuit_thrusters t = thrusters();
    for (std::size_t i = 0; i < kThrusterSlots; ++i) {
        slot_state(t, i).lever_m = kZero;
    }
    return t;
}

// The built model's rest-pose inertia about its centre of mass (100 kg), world = body at rest.
inline exosuit_inertia rest_inertia() noexcept {
    return {.xx = 21.3891, .yy = 2.4566, .zz = 23.0834, .xy = 0.0, .xz = 0.0, .yz = 0.1328};
}

inline SafetyLimiter::Arming arming(exosuit_thruster_geometry geometry = EXOSUIT_THRUSTER_GEOMETRY_POINT_MASS) noexcept {
    const bool point_mass = geometry == EXOSUIT_THRUSTER_GEOMETRY_POINT_MASS;
    return {.envelope = envelope(), .vehicle = vehicle(), .flight_control = flight_config(),
            .thrusters = point_mass ? point_mass_thrusters() : thrusters(), .control_dt_s = kControlDt,
            .geometry = geometry,};
}

inline exosuit_suit_state state_at(double altitude_m, double climb_m_s = 0.0) noexcept {
    return {.sim_time_s = 0.0, .position_m = {.x = 0.0, .y = altitude_m, .z = 0.0},
            .velocity_mps = {.x = 0.0, .y = climb_m_s, .z = 0.0}, .on_ground = altitude_m <= 0.0,
            .attitude = {.w = 1.0, .x = 0.0, .y = 0.0, .z = 0.0},
            .angular_velocity_rps = {.x = 0.0, .y = 0.0, .z = 0.0}, .battery_soc = 0.9, .max_temp_c = 40.0,
            .thrusters = point_mass_thrusters(), .inertia_kgm2 = rest_inertia(), .limb_torque_feedforward_nm = kZero,
    };
}

inline exosuit_thrust_command command(std::uint64_t sequence, Vec3 thrust_n, double heading_rad = 0.0) noexcept {
    return {.sequence = sequence, .thrust_n = thrust_n, .heading_rad = heading_rad};
}

// Four healthy thrusters: LIVE ones with exactly their rated lag and gimbal rate, each nozzle riding its segment; a point
// mass's make each setpoint at once. A thruster quicker than it says it is would rightly be masked as faulty (step 5).
class HealthyThrusters {
  public:
    explicit HealthyThrusters(exosuit_thruster_geometry geometry) noexcept : live_(geometry == EXOSUIT_THRUSTER_GEOMETRY_LIVE) {}

    // `s` with the readings of thrusters told `applied` for the `dt_s` that led to it.
    void fly(exosuit_suit_state &s, const exosuit_thruster_setpoints &applied, double dt_s) noexcept {
        const Mat3 body = rotation_of(s.attitude);
        const Mat3 turn = compose(body, transpose(body_));
        for (std::size_t i = 0; i < kThrusterSlots; ++i) {
            const exosuit_thruster_state &t = slot_state(s.thrusters, i);
            ThrustBand &made = made_[i];
            const exosuit_thruster_setpoint &told = slot_setpoint(applied, i);
            if (!live_ || !flown_) {
                made = {.direction = live_ ? t.neutral_axis : told.direction, .axis = t.neutral_axis,
                        .least_n = live_ ? 0.0 : told.thrust_n, .most_n = live_ ? 0.0 : told.thrust_n, .aim_error_rad = 0.0,};
            } else if (dt_s > 0.0) {
                made = carried_band(advanced_band(made, t, told, 0.0, dt_s), turn, t.neutral_axis);
            }
        }
        body_ = body;
        flown_ = true;
        report(s);
    }

    void report(exosuit_suit_state &s) const noexcept {
        for (std::size_t i = 0; i < kThrusterSlots; ++i) {
            slot_state(s.thrusters, i).measured_thrust_n = made_[i].direction * made_[i].least_n;
        }
    }

  private:
    std::array<ThrustBand, kThrusterSlots> made_{};
    Mat3 body_ = kIdentity;
    bool live_;
    bool flown_ = false;
};

// A limiter flying healthy thrusters: each tick reads what they made of last tick's setpoints.
class Suit {
  public:
    explicit Suit(const SafetyLimiter::Arming &a = arming()) : thrusters_(a.geometry) {
        exosuit_envelope_fault fault{};
        limiter_ = SafetyLimiter::create(a, fault);
    }

    [[nodiscard]] bool armed() const noexcept { return limiter_ != nullptr; }

    exosuit_safety_status evaluate(exosuit_suit_state s, const exosuit_thrust_command *c, std::uint64_t now) noexcept {
        thrusters_.fly(s, applied_, now > last_ns_ ? static_cast<double>(now - last_ns_) * 1e-9 : 0.0);
        return evaluate_raw(s, c, now);
    }

    // One tick with `s` exactly as given (an injected reading), its applied setpoints kept.
    exosuit_safety_status evaluate_raw(const exosuit_suit_state &s, const exosuit_thrust_command *c,
                                       std::uint64_t now) noexcept {
        const exosuit_safety_status out = limiter_->evaluate(s, c, now);
        applied_ = out.applied;
        last_ns_ = now;
        return out;
    }

    // `s` as a point mass's thrusters would report it next, for a test to change before evaluate_raw().
    [[nodiscard]] exosuit_suit_state echoed(exosuit_suit_state s) const noexcept {
        echo(s);
        return s;
    }

    void request_estop() noexcept { limiter_->request_estop(); }
    [[nodiscard]] bool reset_estop(exosuit_suit_state s) noexcept {
        thrusters_.report(s);
        return limiter_->reset_estop(s);
    }
    [[nodiscard]] exosuit_mode mode() const noexcept { return limiter_->mode(); }

  private:
    void echo(exosuit_suit_state &s) const noexcept {
        for (std::size_t i = 0; i < kThrusterSlots; ++i) {
            const exosuit_thruster_setpoint &a = slot_setpoint(applied_, i);
            slot_state(s.thrusters, i).measured_thrust_n = a.direction * a.thrust_n;
        }
    }

    std::unique_ptr<SafetyLimiter> limiter_;
    HealthyThrusters thrusters_;
    exosuit_thruster_setpoints applied_{};
    std::uint64_t last_ns_ = 0;
};

}  // namespace exosuit::test

#endif  // EXOSUIT_TESTS_FIXTURE_HPP
