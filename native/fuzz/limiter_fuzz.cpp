// limiter_fuzz.cpp -- arbitrary telemetry, commands and clocks against the limiter's guarantees, armed in
// either geometry with N-120's thrusters. Each step reads a state (thruster health, measured thrust, axes,
// levers and inertia included), maybe a command and heading, a clock step (which may be zero) and control
// flags; after every evaluate():
//   - the applied thrust and every setpoint are finite, each slot's thrust in [0, T_max] with a unit direction
//     (every slot, zero-thrust ones included: none is skipped; the exact per-thruster limits are allocator_fuzz's,
//     on every healthy slot at zero thrust too, since here a failed check is a legal latched hold);
//   - a slot the status reports masked makes exactly zero thrust;
//   - STOPPED means exactly zero thrust, and only reset_estop() leaves it;
//   - otherwise the realized thrust never exceeds what the thrusters together can make;
//   - verdict and mode are values the protocol defines;
//   - the braking horizon: none when STOPPED; otherwise it names the ceiling or
//     the floor, is finite, and its stop is that boundary minus (plus) the margin;
//   - the clamp size is a number and never negative (infinite only past the doubles);
//   - ground idle (docs/specs/step4_mujoco_flight.md §3.2): reported only in NOMINAL (never over STOPPED or a
//     failsafe), only with contact or straight after an idle tick (a hop), and an idle tick never raises the
//     applied thrust or moves it by more than one slew step from the last tick's (same fault mask).
// Any broken guarantee aborts, and libFuzzer keeps the input.
#include "byte_reader.hpp"

#include "../tests/fixture.hpp"

#include "exosuit/allocation_geometry.hpp"
#include "exosuit/safety_limiter.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <span>

namespace {

using exosuit::fuzz::ByteReader;

constexpr double kSlack = 1e-9;  // relative rounding allowance
// The realized force is a regularized least-squares fit of the asked one: within the regularization's 1e-6
// relative of it (limiter_test's kAllocTol), so the idle-ramp checks allow ten times that of the thrusters' total.
constexpr double kAllocationSlack = 1e-5;

void require(bool held) {
    if (!held) {
        std::abort();
    }
}

exosuit_vector3 vec(ByteReader &in) {
    return {.x = in.take<double>(), .y = in.take<double>(), .z = in.take<double>()};
}

// A small part of a vector from bytes: near-nominal telemetry most of the time, raw doubles now and then.
exosuit_vector3 nudge(ByteReader &in, exosuit_vector3 v, double size) {
    if ((in.take<std::uint8_t>() & 15U) == 0U) {
        return vec(in);
    }
    const auto part = [&in, size] { return size * ((static_cast<double>(in.take<std::uint8_t>()) / 127.5) - 1.0); };
    return {.x = v.x + part(), .y = v.y + part(), .z = v.z + part()};
}

void thrusters(ByteReader &in, exosuit_thrusters &t) {
    for (std::size_t i = 0; i < exosuit::kThrusterSlots; ++i) {
        exosuit_thruster_state &slot = exosuit::slot_state(t, i);
        const auto bits = in.take<std::uint8_t>();
        slot.healthy = (bits & 7U) != 0U;
        slot.measured_thrust_n = nudge(in, slot.neutral_axis * (slot.max_thrust_n * 0.5), slot.max_thrust_n * 0.6);
        if ((bits & 0xF0U) == 0U) {
            slot.neutral_axis = nudge(in, slot.neutral_axis, 1e-6);
            slot.lever_m = nudge(in, slot.lever_m, 1e-3);
        }
    }
}

exosuit_suit_state state(ByteReader &in, const exosuit_thrusters &armed) {
    exosuit_suit_state s{};
    s.sim_time_s = in.take<double>();
    s.position_m = vec(in);
    s.velocity_mps = vec(in);
    const auto ground = in.take<std::uint8_t>();
    s.on_ground = (ground & 1U) != 0U;
    if ((ground & 6U) == 0U) {  // near the floor and slow: where ground idle arms, hops and releases
        s.position_m = nudge(in, exosuit::kZero, 0.03);
        s.velocity_mps = nudge(in, exosuit::kZero, 0.4);
    }
    s.attitude = {.w = in.take<double>(), .x = in.take<double>(), .y = in.take<double>(), .z = in.take<double>()};
    s.angular_velocity_rps = vec(in);
    s.battery_soc = in.take<double>();
    s.max_temp_c = in.take<double>();
    s.thrusters = armed;
    thrusters(in, s.thrusters);
    s.inertia_kgm2 = exosuit::test::rest_inertia();
    if ((in.take<std::uint8_t>() & 15U) == 0U) {
        s.inertia_kgm2 = {.xx = in.take<double>(), .yy = in.take<double>(), .zz = in.take<double>(),
                          .xy = in.take<double>(), .xz = in.take<double>(), .yz = in.take<double>()};
    }
    s.limb_torque_feedforward_nm = nudge(in, exosuit::kZero, 5.0);
    return s;
}

void check_horizon(const exosuit_safety_status &out, const exosuit_safety_envelope &e) {
    require(out.braking_toward == EXOSUIT_BARRIER_CEILING || out.braking_toward == EXOSUIT_BARRIER_FLOOR);
    require(std::isfinite(out.stopping_altitude_m) && std::isfinite(out.braking_margin_m));
    const bool ceiling = out.braking_toward == EXOSUIT_BARRIER_CEILING;
    const double expected = ceiling ? e.max_altitude_m - out.braking_margin_m : e.min_altitude_m + out.braking_margin_m;
    require(std::abs(out.stopping_altitude_m - expected) <= kSlack * (1.0 + std::abs(expected)));
}

// Every slot: finite, in [0, T_max], a unit direction; exactly zero when masked. Returns their total T_max.
double check_setpoints(const exosuit_safety_status &out, const exosuit_thrusters &armed) {
    double total = 0.0;
    for (std::size_t i = 0; i < exosuit::kThrusterSlots; ++i) {
        const exosuit_thruster_setpoint &sp = exosuit::slot_setpoint(out.applied, i);
        const double t_max = exosuit::slot_state(armed, i).max_thrust_n;
        total += t_max;
        require(std::isfinite(sp.thrust_n) && sp.thrust_n >= 0.0 && sp.thrust_n <= t_max * (1.0 + kSlack));
        require(exosuit::finite(sp.direction) && exosuit::unit(sp.direction));
        require((out.thruster_fault_mask & (std::uint64_t{1} << i)) == 0U || sp.thrust_n == 0.0);
    }
    return total;
}

void check_step(const exosuit_safety_status &out, const exosuit::SafetyLimiter::Arming &a, bool was_stopped,
                bool reset) {
    require(exosuit::finite(out.thrust_n) && exosuit::finite(out.torque_nm));
    require(out.verdict >= EXOSUIT_VERDICT_PASSED && out.verdict <= EXOSUIT_VERDICT_FAILSAFE);
    require(out.mode >= EXOSUIT_MODE_NOMINAL && out.mode <= EXOSUIT_MODE_STOPPED);
    require(!std::isnan(out.clamped_thrust_delta_n) && out.clamped_thrust_delta_n >= 0.0);
    const double most = check_setpoints(out, a.thrusters);
    if (out.mode == EXOSUIT_MODE_STOPPED) {
        require(exosuit::norm(out.thrust_n) == 0.0);
        require(out.braking_toward == EXOSUIT_BARRIER_UNSPECIFIED && out.stopping_altitude_m == 0.0 &&
                out.braking_margin_m == 0.0);
        return;
    }
    check_horizon(out, a.envelope);
    require(!was_stopped || reset);
    require(exosuit::norm(out.thrust_n) <= most * (1.0 + kSlack));
}

bool idle(const exosuit_safety_status &out) {
    return (out.limits_hit_mask & (std::uint64_t{1} << static_cast<unsigned>(EXOSUIT_LIMIT_GROUND_IDLE))) != 0U;
}

// What the previous tick left: whether it idled, its applied thrust and fault mask.
struct Previous {
    bool idle = false;
    exosuit_vector3 thrust{};
    std::uint64_t mask = 0;
};

void check_ground_idle(const exosuit_safety_status &out, const exosuit_suit_state &s, const Previous &prev,
                       const exosuit::SafetyLimiter::Arming &a, double dt_s, double most) {
    if (!idle(out)) {
        return;
    }
    require(out.mode == EXOSUIT_MODE_NOMINAL);
    require(s.on_ground || prev.idle);
    if (out.thruster_fault_mask != prev.mask) {
        return;  // a newly masked slot drops to zero at once, by design
    }
    const double slack = kAllocationSlack * most;
    require(exosuit::norm(out.thrust_n) <= exosuit::norm(prev.thrust) + slack);
    require(exosuit::norm(out.thrust_n - prev.thrust) <= (a.envelope.max_thrust_slew_n_per_s * dt_s) + slack);
}

// A command near the weight (its vertical share around the cutback and takeoff fractions) or raw doubles.
exosuit_vector3 command_force(ByteReader &in, std::uint8_t flags) {
    if ((flags & 8U) == 0U) {
        return vec(in);
    }
    const double share = 0.9 + (0.2 * static_cast<double>(in.take<std::uint8_t>()) / 255.0);
    return exosuit::kUp * (share * exosuit::test::hover_n());
}

}  // namespace

extern "C" int LLVMFuzzerTestOneInput(const std::uint8_t *data, std::size_t size) {
    ByteReader in(std::span<const std::uint8_t>(data, size));
    const bool live = (in.take<std::uint8_t>() & 1U) != 0U;
    const exosuit::SafetyLimiter::Arming a =
        exosuit::test::arming(live ? EXOSUIT_THRUSTER_GEOMETRY_LIVE : EXOSUIT_THRUSTER_GEOMETRY_POINT_MASS);
    exosuit_envelope_fault fault{};
    auto limiter = exosuit::SafetyLimiter::create(a, fault);
    require(limiter != nullptr);
    std::uint64_t now = 0;
    bool stopped = false;
    bool started = false;
    Previous prev{};
    while (!in.empty()) {
        const exosuit_suit_state s = state(in, a.thrusters);
        const auto flags = in.take<std::uint8_t>();
        const std::uint64_t sequence = in.take<std::uint64_t>();
        const exosuit_vector3 force = command_force(in, flags);
        const exosuit_thrust_command c{.sequence = sequence, .thrust_n = force, .heading_rad = in.take<double>()};
        const std::uint64_t step_ns = in.take<std::uint32_t>();
        if ((flags & 2U) != 0U) {
            limiter->request_estop();
        }
        const bool reset = (flags & 4U) != 0U && limiter->reset_estop(s);
        now += step_ns;
        const exosuit_safety_status out = limiter->evaluate(s, (flags & 1U) != 0U ? &c : nullptr, now);
        check_step(out, a, stopped, reset);
        const double dt_s = started ? std::min(static_cast<double>(step_ns) / 1e9, a.envelope.watchdog_timeout_ms / 1e3)
                                    : 0.0;
        check_ground_idle(out, s, prev, a, dt_s, check_setpoints(out, a.thrusters));
        prev = {.idle = idle(out), .thrust = out.thrust_n, .mask = out.thruster_fault_mask};
        started = true;
        stopped = out.mode == EXOSUIT_MODE_STOPPED;
    }
    return 0;
}
