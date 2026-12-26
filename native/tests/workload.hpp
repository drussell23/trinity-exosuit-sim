// workload.hpp -- the step 3 evaluate() workload timing_test times and alloc_test checks for heap use: near
// saturation and near the ceiling, rocking about two axes, live or point-mass, with a cold fault every
// kFaultPeriod ticks (step 3 lock 5).
#ifndef EXOSUIT_TESTS_WORKLOAD_HPP
#define EXOSUIT_TESTS_WORKLOAD_HPP

#include "fixture.hpp"

#include "exosuit/allocation_geometry.hpp"

#include <array>
#include <cmath>
#include <cstddef>
#include <numbers>

namespace exosuit::test {

inline constexpr std::size_t kFaultPeriod = 25;  // ticks between thruster faults: every one a cold start
inline constexpr double kLimbDriftM = 1e-4;       // moving limbs: each lever wanders this far, a new geometry each tick

// Slot k's lever moved as a limb would on tick i: far past authority_cache_geom_tol, so every tick misses.
inline Vec3 limb_drift(std::size_t i, std::size_t k) noexcept {
    const double phase = (static_cast<double>(i) * 0.1) + static_cast<double>(k);
    return Vec3{.x = std::sin(phase), .y = std::cos(phase), .z = std::sin(2.0 * phase)} * kLimbDriftM;
}

// The cold-fault cycle: healthy, boot_l out, healthy (after a reset), palm_l out, each kFaultPeriod ticks.
inline exosuit_suit_state faulted(exosuit_suit_state s, std::size_t i) {
    constexpr std::array<std::size_t, 4> kSlot{4, 0, 4, 2};  // 4: none
    const std::size_t slot = kSlot[(i / kFaultPeriod) % kSlot.size()];
    if (slot < kThrusterSlots) {
        slot_state(s.thrusters, slot).healthy = false;
    }
    return s;
}

// Near saturation and near the ceiling, rocking about two axes, the thrusters live or point-mass; with
// `moving_limbs` (live only) every lever drifts each tick (limb_drift), as step 4's moving limbs will.
inline exosuit_suit_state workload_state(std::size_t i, exosuit_thruster_geometry geometry, bool moving_limbs = false) {
    const auto phase = static_cast<double>(i);
    exosuit_suit_state s = state_at(i % 3 == 0 ? 495.0 : 50.0, i % 3 == 0 ? 15.0 : -3.0);
    if (geometry == EXOSUIT_THRUSTER_GEOMETRY_LIVE) {
        s.thrusters = thrusters();
        const double half = 0.5 * 0.3 * std::sin(phase * 0.01);
        s.attitude = {.w = std::cos(half), .x = std::sin(half) * 0.6, .y = 0.0, .z = std::sin(half) * 0.8};
        s.angular_velocity_rps = {.x = 0.4 * std::cos(phase * 0.01), .y = 0.1, .z = -0.3 * std::sin(phase * 0.01)};
        const Mat3 r = rotation_of(s.attitude);
        for (std::size_t k = 0; k < kThrusterSlots; ++k) {
            exosuit_thruster_state &t = slot_state(s.thrusters, k);
            t.lever_m = apply(r, moving_limbs ? t.lever_m + limb_drift(i, k) : t.lever_m);
            t.neutral_axis = apply(r, t.neutral_axis);
        }
    }
    return faulted(s, i);
}

// Tick i's command: a lateral swing, thrust alternating near saturation and low, a slow heading drift.
inline exosuit_thrust_command workload_command(std::size_t i) noexcept {
    const auto phase = static_cast<double>(i);
    return command(i + 1, {.x = 300.0 * std::sin(phase * 0.05), .y = i % 2 == 0 ? 2500.0 : 700.0, .z = 0.0},
                   0.2 * std::sin(phase * 0.003));
}

// Step 4's arm_swing (step4 §6.3; the proposal until telemetry.yaml carries it): both upper arms flex together about
// body x, kSwingAmplitudeRad at kSwingFrequencyHz, about 0.38 m/s at the palm. Each palm thruster rides its forearm, so
// its lever and its neutral axis both turn about the shoulder (config/suit_spec.yaml), and every lever moves with
// the centre of mass: each arm's 5.57 kg of 100 kg taken as riding with its palm, §4.5's worst case.
inline constexpr double kSwingAmplitudeRad = 0.2;  // operator 2026-12-26: 0.3-0.5 fails S4 exactly (step4 §4.5)
inline constexpr double kSwingFrequencyHz = 0.5;
inline constexpr double kArmMassShare = 5.57 / 100.0;
inline constexpr std::array<Vec3, 2> kShoulders{{{.x = 0.2058, .y = 1.4593 - kRestCom, .z = 0.0},
                                                 {.x = -0.2058, .y = 1.4593 - kRestCom, .z = 0.0},},};

inline Vec3 turned_about_x(Vec3 v, double angle) noexcept {
    return {.x = v.x, .y = (v.y * std::cos(angle)) - (v.z * std::sin(angle)),
            .z = (v.y * std::sin(angle)) + (v.z * std::cos(angle)),};
}

// The body-frame thrusters of the swing at tick i (palm_l is slot 2, palm_r slot 3).
inline exosuit_thrusters swing_thrusters(std::size_t i) noexcept {
    const double t = static_cast<double>(i) * kControlDt;
    const double angle = kSwingAmplitudeRad * std::sin(2.0 * std::numbers::pi * kSwingFrequencyHz * t);
    exosuit_thrusters out = thrusters();
    Vec3 com_shift = kZero;
    for (std::size_t arm = 0; arm < kShoulders.size(); ++arm) {
        exosuit_thruster_state &palm = slot_state(out, 2 + arm);
        const Vec3 moved = kShoulders[arm] + turned_about_x(palm.lever_m - kShoulders[arm], angle);
        com_shift = com_shift + ((moved - palm.lever_m) * kArmMassShare);
        palm.lever_m = moved;
        palm.neutral_axis = turned_about_x(palm.neutral_axis, angle);
    }
    for (std::size_t k = 0; k < kThrusterSlots; ++k) {
        slot_state(out, k).lever_m = slot_state(out, k).lever_m - com_shift;
    }
    return out;
}

// T2 and T3 (step4 §9.1): the workload's demand and rocking with the swing's thrusters, in the world; with
// `faults`, the cold fault cycle as well.
inline exosuit_suit_state swing_state(std::size_t i, bool faults) {
    exosuit_suit_state s = workload_state(i, EXOSUIT_THRUSTER_GEOMETRY_LIVE);
    const Mat3 r = rotation_of(s.attitude);
    s.thrusters = swing_thrusters(i);
    for (std::size_t k = 0; k < kThrusterSlots; ++k) {
        exosuit_thruster_state &t = slot_state(s.thrusters, k);
        t.lever_m = apply(r, t.lever_m);
        t.neutral_axis = apply(r, t.neutral_axis);
    }
    return faults ? faulted(s, i) : s;
}

}  // namespace exosuit::test

#endif  // EXOSUIT_TESTS_WORKLOAD_HPP
