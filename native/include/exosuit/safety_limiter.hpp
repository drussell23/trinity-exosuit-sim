// safety_limiter.hpp -- the deterministic flight safety limiter.
//
// Every thrust command, from the brain or an operator, passes evaluate() before
// it reaches the physics (simulation today, motors later; same compiled code).
// evaluate() allocates nothing, takes no lock and does no I/O.
//
// Interlocks, in the order evaluate() applies them:
//   1. Emergency stop and NaN shield: an E-stop request, any non-finite
//      telemetry or command, or an unnormalised quaternion latches MODE_STOPPED
//      (thrust off) until reset_estop() sees nominal telemetry.
//   2. Health: battery below or temperature above the envelope latches
//      MODE_FAILSAFE_LATCHED (controlled descent; the brain is ignored) until reset.
//   3. Dead-man watchdog: no fresh command within watchdog_timeout_ms, or body
//      tilt / rotation rate out of the envelope, flies MODE_FAILSAFE (controlled
//      descent) until a fresh command arrives inside the envelope. Tilted out with the floor under it, the suit
//      has fallen (docs/specs/step5_fallen_suit.md): no thrust, no torque, and soon MODE_STOPPED until reset upright.
//   4. Predictive braking barrier: vertical thrust is bounded so the suit can
//      always stop before the ceiling or the floor, accounting for the braking
//      acceleration available and the time the slew limit needs to reach it.
//   5. Thrust envelope: magnitude, tilt from vertical (lift has priority over
//      translation), then the slew limit on a strictly monotonic clock.
//   6. Allocation (docs/specs/step3_limiter_pipeline.md): the thrusters are conditioned
//      and masked, the vertical authority A_v planned with (and the land-now rule
//      applied), the attitude controller's torque found, and the step 2 allocator turns
//      force and torque into four setpoints. Every setpoint is verified exactly before it
//      applies; a failed check latches a hold of the last verified setpoints (S7).
//
// Each status also reports the braking horizon (read-only: it changes no
// output): where braking as hard as barrier 4 plans would end, toward the
// boundary the suit travels to, from the very approach barrier 4 clamps with.
#ifndef EXOSUIT_SAFETY_LIMITER_HPP
#define EXOSUIT_SAFETY_LIMITER_HPP

#include "exosuit/allocator.hpp"
#include "exosuit/attitude.hpp"
#include "exosuit/ffi.h"
#include "exosuit/thrust_band.hpp"
#include "exosuit/vec3.hpp"
#include "exosuit/verification.hpp"

#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>

namespace exosuit {

struct Approach;  // how the suit would approach a boundary (safety_limiter.cpp)

class SafetyLimiter {
    // Only create() can construct a limiter, and only from a checked envelope.
    class Key {
        friend class SafetyLimiter;
        Key() = default;
    };

  public:
    // Everything a limiter is armed with.
    struct Arming {
        exosuit_safety_envelope envelope;
        exosuit_vehicle_params vehicle;
        exosuit_flight_control_config flight_control;
        exosuit_thrusters thrusters;    // the ratings every tick's telemetry must repeat
        double control_dt_s;            // the period the allocator plans (S5)
        exosuit_thruster_geometry geometry;
    };

    // A limiter, or null with `fault` set if the arming fails check_arming (envelope.hpp).
    [[nodiscard]] static std::unique_ptr<SafetyLimiter> create(const Arming &arming, exosuit_envelope_fault &fault);

    SafetyLimiter(Key key, const Arming &arming) noexcept;

    // One control tick. `command` is null when nothing new arrived.
    [[nodiscard]] exosuit_safety_status evaluate(const exosuit_suit_state &state, const exosuit_thrust_command *command,
                                                 std::uint64_t now_ns) noexcept;

    // Latches the E-stop at the next evaluate(). Safe from any thread.
    void request_estop() noexcept;

    // Clears a latched stop or failsafe if `state` is finite and nominal and no
    // stop request is pending. A fresh command is then required before the
    // limiter follows the brain again.
    [[nodiscard]] bool reset_estop(const exosuit_suit_state &state) noexcept;

    [[nodiscard]] exosuit_mode mode() const noexcept { return mode_; }

  private:
    struct Tick {
        std::uint64_t limits = 0;
        double dt_s = 0.0;
        bool rejected = false;
        bool asked = false;                       // a finite command arrived this tick
        Vec3 asked_n = kZero;                     // ... and asked for this thrust
        exosuit_barrier toward = EXOSUIT_BARRIER_UNSPECIFIED;  // braking horizon (none when stopped)
        double stopping_altitude_m = 0.0;
        double margin_m = 0.0;
        bool lift_limited = false;                // on the ground, not asking to climb: balancing may add no lift
        double residual_n = 0.0;                  // the most any unmasked thruster's reading was off its band
    };

    struct Vertical {
        double altitude_m = 0.0;
        double climb_m_s = 0.0;
    };

    // The vertical authority from this tick's LPs (S4, §4).
    struct Authority {
        double vertical_n = 0.0;     // A_v: with the moment reserve (POINT_MASS: at zero torque)
        double lower_n = 0.0;        // the largest lower bound: holding the reserve needs at least this
        double zero_torque_n = 0.0;  // U_0: what landing now plans with
        double after_fault_n = std::numeric_limits<double>::infinity();  // the lift counted on after a fault; infinite: no limit
        double deadband_used_nm = 0.0;  // epsilon against the certificate it came from (0: an exact solve)
        bool known = false;
    };

    static constexpr std::uint64_t kNoContact = std::numeric_limits<std::uint64_t>::max();

    static void mark(Tick &tick, exosuit_limit limit) noexcept;
    double advance_clock(std::uint64_t now_ns, Tick &tick) noexcept;
    void screen(const exosuit_suit_state &state, const exosuit_thrust_command *command, Tick &tick) noexcept;
    void latch_stop(exosuit_limit reason) noexcept;
    void watch_for_fall(const exosuit_suit_state &state, double dt_s) noexcept;
    void forget_fall() noexcept;
    void latch_failsafe(exosuit_limit reason) noexcept;
    void accept(const exosuit_thrust_command *command, std::uint64_t now_ns, Tick &tick) noexcept;
    [[nodiscard]] Vec3 target(const exosuit_suit_state &state, std::uint64_t now_ns, Tick &tick) noexcept;
    [[nodiscard]] Vec3 ground_idle(const exosuit_suit_state &state, Vec3 wanted, Tick &tick) noexcept;
    void update_ground_idle(const exosuit_suit_state &state, double up_n) noexcept;
    [[nodiscard]] Vec3 failsafe_target(const exosuit_suit_state &state, Tick &tick) noexcept;
    void update_failsafe_idle(const exosuit_suit_state &state) noexcept;
    void count_contact(bool settling, bool contact) noexcept;
    [[nodiscard]] bool on_floor(const exosuit_suit_state &state) const noexcept;
    [[nodiscard]] bool asks_to_climb(double up_n) const noexcept;
    [[nodiscard]] bool left_floor(const exosuit_suit_state &state) const noexcept;
    void clear_ground_idle() noexcept;
    [[nodiscard]] bool brain_silent(std::uint64_t now_ns) const noexcept;
    [[nodiscard]] bool telemetry_valid(const exosuit_suit_state &state) const noexcept;
    [[nodiscard]] bool tilted_out(const exosuit_suit_state &state) const noexcept;
    [[nodiscard]] bool attitude_out(const exosuit_suit_state &state) const noexcept;
    [[nodiscard]] Vec3 failsafe_thrust(const exosuit_suit_state &state) const noexcept;
    [[nodiscard]] Vec3 brake_vertical(Vec3 thrust, const exosuit_suit_state &state, Tick &tick) const noexcept;
    [[nodiscard]] double reachable_thrust(double direction, double dt_s) const noexcept;
    [[nodiscard]] double thrust_lag_s() const noexcept;
    [[nodiscard]] double made_lift_n() const noexcept;
    [[nodiscard]] Vertical without_lag(const exosuit_suit_state &state) const noexcept;
    [[nodiscard]] double held_lift(double dt_s) const noexcept;
    [[nodiscard]] Approach ceiling_approach(const exosuit_suit_state &state, double dt_s) const noexcept;
    [[nodiscard]] Approach floor_approach(const exosuit_suit_state &state, double dt_s) const noexcept;
    [[nodiscard]] double greatest_slot_lift_n() const noexcept;
    [[nodiscard]] Approach after_fault_approach(const exosuit_suit_state &state, double dt_s) const noexcept;
    [[nodiscard]] bool looks_one_fault_ahead() const noexcept;
    [[nodiscard]] double floor_margin(const exosuit_suit_state &state, const Approach &approach, double dt_s) const noexcept;
    [[nodiscard]] double safe_sink(const exosuit_suit_state &state, const Approach &approach, double dt_s) const noexcept;
    void horizon(const exosuit_suit_state &state, Tick &tick) const noexcept;
    [[nodiscard]] double ceiling_thrust(const exosuit_suit_state &state, double dt_s) const noexcept;
    [[nodiscard]] double floor_thrust(const exosuit_suit_state &state, double dt_s, bool &rate_binds) const noexcept;
    [[nodiscard]] Vec3 fit_envelope(Vec3 thrust, double least_up_n, Tick &tick) const noexcept;
    [[nodiscard]] double reserve_lift_n() const noexcept;
    [[nodiscard]] double lift_floor_n(const exosuit_suit_state &state) const noexcept;
    [[nodiscard]] Vec3 limit_slew(Vec3 thrust, Tick &tick) const noexcept;
    [[nodiscard]] Vec3 slew_anchor() const noexcept;
    [[nodiscard]] exosuit_safety_status finish(const Tick &tick) const noexcept;
    [[nodiscard]] double slew_n_per_s() const noexcept;
    [[nodiscard]] double brake_authority_n() const noexcept;
    [[nodiscard]] bool floor_can_brake() const noexcept;
    [[nodiscard]] bool ceiling_can_brake() const noexcept;

    // The allocation pipeline (flight_pipeline.cpp).
    [[nodiscard]] bool thrusters_valid(const exosuit_suit_state &state) const noexcept;
    [[nodiscard]] bool slot_valid(const exosuit_thruster_state &in, const exosuit_thruster_state &armed) const noexcept;
    [[nodiscard]] bool state_physical(const exosuit_suit_state &state) const noexcept;
    void condition(const exosuit_suit_state &state, Tick &tick) noexcept;
    void condition_slot(const exosuit_suit_state &state, std::size_t i, const Mat3 &frame) noexcept;
    void track_band(std::size_t i, Vec3 measured, const Mat3 &turn, double dt_s) noexcept;
    void judge_slot(std::size_t i, const exosuit_thruster_state &in, Tick &tick) noexcept;
    [[nodiscard]] exosuit_authority_request authority_request(const exosuit_suit_state &state) const noexcept;
    [[nodiscard]] exosuit_authority_request authority_request_in(const Mat3 &frame) const noexcept;
    void update_authority(const exosuit_suit_state &state, Tick &tick) noexcept;
    void apply_reserve_rule(const exosuit_suit_state &state) noexcept;
    [[nodiscard]] bool reserve_holds() const noexcept;
    void track_fault_lift(const exosuit_suit_state &state, Tick &tick) noexcept;
    [[nodiscard]] double brakeable_lift_n(double lift_n) const noexcept;
    void count_on(double lift_n, double dt_s) noexcept;
    void take_authority(const exosuit_authority_result &r) noexcept;
    void fly_thrusters(const exosuit_suit_state &state, Vec3 force, Tick &tick) noexcept;
    [[nodiscard]] Vec3 desired_torque(const exosuit_suit_state &state, const Mat3 &rd) const noexcept;
    void turn_with_body(const Mat3 &turn) noexcept;
    void allocate(const exosuit_suit_state &state, Vec3 force, Vec3 torque, Tick &tick) noexcept;
    void hold_step(Vec3 force) noexcept;
    [[nodiscard]] double hold_target(Vec3 force) const noexcept;
    void stop_thrusters() noexcept;
    void note_body(const exosuit_suit_state &state) noexcept;
    [[nodiscard]] Vec3 realized_force() const noexcept;
    [[nodiscard]] Vec3 realized_torque() const noexcept;
    [[nodiscard]] bool masked(std::size_t slot) const noexcept;

    // Ordered by alignment (the padding check): the armed values in their constructor order, then the
    // tick state, the 4-byte enums, and the flags last.
    exosuit_safety_envelope envelope_;
    exosuit_vehicle_params vehicle_;
    exosuit_flight_control_config flight_;
    exosuit_thrusters armed_;
    double control_dt_s_;
    std::uint64_t wow_window_ticks_;            // wow_window_s as whole control ticks (§3.2 lock 1)
    std::uint64_t wow_contacts_needed_;         // the ticks of that window with contact it takes to idle
    std::uint64_t fault_window_ticks_;          // thruster_fault_window_s as whole control ticks (step 5 lock 2)
    std::uint64_t fallen_quiet_ticks_;          // the fallen suit's settings as whole control ticks
    std::uint64_t fallen_window_ticks_;
    std::uint64_t fallen_contacts_needed_;
    AttitudeSettings attitude_;
    VerifyLimits verify_;
    Allocator allocator_;
    exosuit_allocation_request request_{};      // this tick's conditioned allocation request
    exosuit_thruster_setpoints applied_{};      // what the thrusters were last told (verified or held)
    exosuit_thruster_setpoints verified_{};     // the last verified setpoints: u_v of the hold (S7)
    std::array<ThrustBand, kThrusterSlots> bands_{};  // what each thruster may be making (step 5)
    std::array<std::uint64_t, kThrusterSlots> off_band_ticks_{};  // ticks in a row each reading was too far off its band
    double hold_k_ = 1.0;
    std::uint64_t mask_ = 0;                    // latched thruster faults, bit i = slot i
    Authority authority_{};
    Mat3 body_prev_ = kIdentity;                // LIVE: last measured attitude; POINT_MASS: last R_d
    std::uint64_t latched_limits_ = 0;
    Vec3 output_ = kZero;
    Vec3 asked_ = kZero;                        // the force last asked of the thrusters, after every limit
    std::uint64_t last_now_ns_ = 0;
    exosuit_thrust_command command_{};
    std::uint64_t command_ns_ = 0;
    std::uint64_t wow_contacts_ = 0;            // contact on the last advancing ticks, one bit each, newest lowest
    std::uint64_t contact_age_ = kNoContact;    // advancing ticks since the last contact
    std::uint64_t fallen_ticks_ = 0;            // advancing ticks in a row tilted out, up to the window
    std::uint64_t fallen_contacts_ = 0;         // contact on those, one bit each, newest lowest
    exosuit_thruster_geometry geometry_;
    exosuit_mode mode_ = EXOSUIT_MODE_NOMINAL;
    std::atomic<bool> estop_requested_{false};
    bool holding_ = false;
    bool landing_now_ = false;                  // S4: the reserve was lost (latched until reset)
    bool wow_engaged_ = false;                  // weight-on-wheels ground idle (§3.2)
    bool lying_ = false;                        // tilted out with the floor under it: no thrust, no torque
    bool have_body_ = false;
    bool bands_known_ = false;                  // seeded from a reading, at the first tick and after a reset
    bool clock_started_ = false;
    bool have_command_ = false;
    bool have_sequence_ = false;

    static_assert(std::atomic<bool>::is_always_lock_free, "the E-stop flag must be lock-free");
};

}  // namespace exosuit

#endif  // EXOSUIT_SAFETY_LIMITER_HPP
