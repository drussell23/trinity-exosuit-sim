// stance_balance.hpp -- the suit standing on its own ankles (docs/specs/standing_balance.md §4, §13), beside the limiter.
//
// Every control tick, after the limiter's evaluate(), step() says what the two ankle drives do:
//   - locked: hold an angle. In the air always; near the ground the angle turns the soles level, higher up to neutral.
//     A hard landing is taken by the lock.
//   - released: make a torque. Only on the floor, by contact now and unbroken for a while, height, vertical speed and thrust
//     together, never by contact alone. The torque puts the pressure under the soles where it catches the weight (the
//     capture point), and slowly moves the point the suit stands over until its torso has the lean asked for.
// It never asks a thruster for anything. No command, or an unreadable state, means locked.
// step() allocates nothing, takes no lock and does no I/O.
#ifndef EXOSUIT_STANCE_BALANCE_HPP
#define EXOSUIT_STANCE_BALANCE_HPP

#include "exosuit/ffi.h"
#include "exosuit/vec3.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>

namespace exosuit {

inline constexpr std::size_t kAnkles = 2;  // left, right

class StanceBalance {
    // Only create() can construct one, and only from checked settings.
    class Key {
        friend class StanceBalance;
        Key() = default;
    };

  public:
    struct Arming {
        exosuit_safety_envelope envelope;
        exosuit_vehicle_params vehicle;
        exosuit_stance_params params;
        double control_dt_s;  // the period step() is called at
    };

    // A balance, or null with `fault` set if the arming fails check_stance (envelope.hpp).
    [[nodiscard]] static std::unique_ptr<StanceBalance> create(const Arming &arming, exosuit_envelope_fault &fault);

    StanceBalance(Key key, const Arming &arming) noexcept;

    // One control tick: the state and the limiter's answer to it. A clock that stands still repeats the last command.
    [[nodiscard]] exosuit_stance_command step(const exosuit_suit_state &state, const exosuit_safety_status &status,
                                              const exosuit_stance_state &stance, std::uint64_t now_ns) noexcept;

  private:
    // This tick's stance, fore and aft: forward and leaning forward are positive.
    struct Reading {
        double lean_rad = 0.0;
        double pitch_rate_rad_s = 0.0;
        double capture_m = 0.0;       // where the weight is heading, ahead of the ankles
        double centre_height_m = 0.0; // the centre of mass over the soles
        double height_m = 0.0;        // the soles over the floor
        double climb_m_s = 0.0;
        double lift_share = 0.0;      // the weight's share the thrusters carry
        bool contact = false;
        bool upright = false;         // within max_tilt_rad and not fallen
        bool within_a_hop = false;    // no higher than a hop on its soles' edges
        bool finite = false;          // every reading readable, and no sum of them overflowed
    };

    [[nodiscard]] Reading read(const exosuit_suit_state &state, const exosuit_safety_status &status,
                               const exosuit_stance_state &stance) const noexcept;
    [[nodiscard]] static double lift_n(const exosuit_suit_state &state, const exosuit_safety_status &status) noexcept;
    [[nodiscard]] bool may_release(const Reading &r) const noexcept;
    [[nodiscard]] bool must_lock(const Reading &r) const noexcept;
    void switch_lock(const Reading &r, const exosuit_stance_state &stance) noexcept;
    void lock(const exosuit_stance_state &stance) noexcept;
    void hold(const Reading &r, const exosuit_stance_state &stance) noexcept;
    void balance(const Reading &r, const exosuit_stance_state &stance) noexcept;
    [[nodiscard]] double held_angle(const exosuit_stance_state &stance, std::size_t i) const noexcept;
    void trim(const Reading &r, double handover) noexcept;

    exosuit_safety_envelope envelope_;
    exosuit_vehicle_params vehicle_;
    exosuit_stance_params params_;
    double control_dt_s_;
    std::uint64_t debounce_ticks_;
    std::uint64_t contact_ticks_ = 0;    // ticks in a row with contact, this one included
    std::uint64_t released_ticks_ = 0;   // ticks since the release
    std::uint64_t last_now_ns_ = 0;
    std::array<double, kAnkles> carried_nm_{};  // what each lock carried as it was released
    exosuit_stance_command command_{};
    bool clock_started_ = false;
};

}  // namespace exosuit

#endif  // EXOSUIT_STANCE_BALANCE_HPP
