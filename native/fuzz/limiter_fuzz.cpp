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
//     the floor, is finite, and its stop is that boundary minus (plus) the margin, or the boundary when nothing can brake;
//   - the thruster residual is finite and never negative, a masked slot stays masked until a reset, and until
//     a whole fault window has passed since the start or a reset only a thruster that says it is unhealthy is masked;
//   - the clamp size is a number and never negative (infinite only past the doubles);
//   - ground idle (docs/specs/step4_mujoco_flight.md §3.2): reported only in NOMINAL (never over STOPPED or a
//     failsafe), only with contact or straight after an idle tick (a hop), and an idle tick never raises the
//     applied thrust or moves it by more than one slew step from the last tick's (same fault mask).
// One input in four is a landing instead (step5 §11): tilted, any thrusters already failed, 1500-2000 N being made on
// contact and 0-980 N asked, the thrusters doing as they are told. There no solve may fail: the limiter never holds (S7).
// Half of those are falls (step5_fallen_suit.md): upright or far over, on the floor or off it, the clock now and then stalled. The
// suit stops as fallen on exactly the tick a plain count of the last 50 says so, and never otherwise.
// Any broken guarantee aborts, and libFuzzer keeps the input.
#include "byte_reader.hpp"

#include "../tests/fixture.hpp"

#include "exosuit/allocation_geometry.hpp"
#include "exosuit/safety_limiter.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <numbers>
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
    // Nothing to brake with (every thruster dead, say): the boundary itself, and the distance to it, never positive.
    const bool cannot_brake = out.stopping_altitude_m == (ceiling ? e.max_altitude_m : e.min_altitude_m) && out.braking_margin_m <= 0.0;
    require(cannot_brake || std::abs(out.stopping_altitude_m - expected) <= kSlack * (1.0 + std::abs(expected)));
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
    require(std::isfinite(out.thruster_residual_n) && out.thruster_residual_n >= 0.0);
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

// What the previous tick left: whether it idled, its applied thrust, fault mask and setpoints.
struct Previous {
    bool idle = false;
    exosuit_vector3 thrust{};
    std::uint64_t mask = 0;
    exosuit_thruster_setpoints applied{};
};

// Thrusters that did as they were told: without some of these, step 5's judge would mask every one within ticks.
void echo(exosuit_suit_state &s, const exosuit_thruster_setpoints &applied) {
    for (std::size_t i = 0; i < exosuit::kThrusterSlots; ++i) {
        const exosuit_thruster_setpoint &told = exosuit::slot_setpoint(applied, i);
        exosuit::slot_state(s.thrusters, i).measured_thrust_n = told.direction * told.thrust_n;
    }
}

void check_ground_idle(const exosuit_safety_status &out, const exosuit_suit_state &s, const Previous &prev,
                       const exosuit::SafetyLimiter::Arming &a, double dt_s, double most) {
    if (!idle(out)) {
        return;
    }
    require(out.mode != EXOSUIT_MODE_STOPPED);
    require(s.on_ground || prev.idle);
    if (out.mode != EXOSUIT_MODE_NOMINAL) {  // a failsafe idles only near the floor, however the contact sensor reads (C-5)
        const double corner = std::hypot(a.vehicle.sole_side_m, std::max(a.vehicle.sole_heel_m, a.vehicle.sole_toe_m));
        require(s.position_m.y - a.envelope.min_altitude_m <= a.envelope.wow_contact_gap_m + corner);
    }
    if (out.thruster_fault_mask != prev.mask) {
        return;  // a newly masked slot drops to zero at once, by design
    }
    const double slack = kAllocationSlack * most;
    require(exosuit::norm(out.thrust_n) <= exosuit::norm(prev.thrust) + slack);
    require(exosuit::norm(out.thrust_n - prev.thrust) <= (a.envelope.max_thrust_slew_n_per_s * dt_s) + slack);
}

// Since the start or the last reset: the ticks that count toward a fault window, and the slots that called themselves unhealthy.
struct Judged {
    std::uint64_t ticks = 0;
    std::uint64_t unhealthy = 0;
};

// No count outlives a reset: nobody is masked by readings before a whole window (0.03 s, three ticks) of them.
void check_judge(const exosuit_safety_status &out, const exosuit_suit_state &s, Judged &j, std::uint64_t step_ns, bool started) {
    if (out.mode == EXOSUIT_MODE_STOPPED) {
        return;  // not judged while stopped
    }
    j.ticks += started && step_ns > 0U ? 1U : 0U;
    for (std::size_t i = 0; i < exosuit::kThrusterSlots; ++i) {
        j.unhealthy |= exosuit::slot_state(s.thrusters, i).healthy ? 0U : std::uint64_t{1} << i;
    }
    require(j.ticks >= 3U || (out.thruster_fault_mask & ~j.unhealthy) == 0U);
}

// A command near the weight (its vertical share around the cutback and takeoff fractions) or raw doubles.
exosuit_vector3 command_force(ByteReader &in, std::uint8_t flags) {
    if ((flags & 8U) == 0U) {
        return vec(in);
    }
    const double share = 0.9 + (0.2 * static_cast<double>(in.take<std::uint8_t>()) / 255.0);
    return exosuit::kUp * (share * exosuit::test::hover_n());
}

double fraction(ByteReader &in) { return static_cast<double>(in.take<std::uint8_t>()) / 255.0; }

// A landing's thrusters at the tilt `s` has, sharing `made_n` by rating along their axes, the slots of `out` failed.
void land_thrusters(exosuit_suit_state &s, double made_n, std::uint64_t out) {
    double most = 0.0;
    s.thrusters = exosuit::test::thrusters();
    for (std::size_t i = 0; i < exosuit::kThrusterSlots; ++i) {
        most += exosuit::slot_state(s.thrusters, i).max_thrust_n;
    }
    for (std::size_t i = 0; i < exosuit::kThrusterSlots; ++i) {
        exosuit_thruster_state &t = exosuit::slot_state(s.thrusters, i);
        t.neutral_axis = exosuit::rotate(s.attitude, t.neutral_axis);
        t.lever_m = exosuit::rotate(s.attitude, t.lever_m);
        t.measured_thrust_n = t.neutral_axis * (made_n * t.max_thrust_n / most);
        t.healthy = (out & (std::uint64_t{1} << i)) == 0U;
    }
}

exosuit_suit_state touchdown(ByteReader &in) {
    constexpr double kMostTiltRad = 0.35;
    const double half = 0.5 * kMostTiltRad * fraction(in);
    const double way = 2.0 * std::numbers::pi * fraction(in);
    exosuit_suit_state s = exosuit::test::state_at(0.0);
    s.attitude = {.w = std::cos(half), .x = std::sin(half) * std::cos(way), .y = 0.0, .z = std::sin(half) * std::sin(way)};
    const double made_n = 1500.0 + (500.0 * fraction(in));
    land_thrusters(s, made_n, in.take<std::uint8_t>() & exosuit::kAllSlots);
    return s;
}

void land(ByteReader &in) {
    const exosuit::SafetyLimiter::Arming a = exosuit::test::arming(EXOSUIT_THRUSTER_GEOMETRY_LIVE);
    exosuit_envelope_fault fault{};
    auto limiter = exosuit::SafetyLimiter::create(a, fault);
    require(limiter != nullptr);
    exosuit_suit_state s = touchdown(in);
    (void)limiter->evaluate(s, nullptr, 0);
    constexpr std::uint64_t kReserve = std::uint64_t{1} << static_cast<unsigned>(EXOSUIT_LIMIT_MOMENT_RESERVE);
    for (std::uint64_t k = 1; !in.empty(); ++k) {
        s.on_ground = (in.take<std::uint8_t>() & 7U) != 0U;
        s.velocity_mps.y = 0.5 * (fraction(in) - 0.8);
        s.angular_velocity_rps = {.x = 2.0 * (fraction(in) - 0.5), .y = 0.0, .z = 2.0 * (fraction(in) - 0.5)};
        const exosuit_thrust_command c = exosuit::test::command(k, exosuit::kUp * (980.0 * fraction(in)));
        const exosuit_safety_status out = limiter->evaluate(s, &c, k * exosuit::test::kTickNs);
        check_step(out, a, false, false);
        require(out.mode != EXOSUIT_MODE_FAILSAFE_LATCHED || (out.limits_hit_mask & kReserve) != 0U);
        echo(s, out.applied);
    }
}

// The rule restated from its spec: 50 advancing ticks in a row past the tilt limit, 25 of them with contact.
struct Fall {
    std::array<bool, 50> contact{};
    std::size_t out = 0;

    bool sees(bool tilted, bool on_ground) {
        std::shift_left(contact.begin(), contact.end(), 1);
        contact.back() = on_ground;
        out = tilted ? out + 1U : 0U;
        return out >= contact.size() && std::count(contact.begin(), contact.end(), true) >= 25;
    }
};

exosuit_suit_state leaning(double tilt_rad, bool on_ground) {
    exosuit_suit_state s = exosuit::test::state_at(0.3);
    s.on_ground = on_ground;
    s.attitude = {.w = std::cos(0.5 * tilt_rad), .x = 0.0, .y = 0.0, .z = std::sin(0.5 * tilt_rad)};
    land_thrusters(s, 0.0, 0U);
    return s;
}

void fall(ByteReader &in) {
    const exosuit::SafetyLimiter::Arming a = exosuit::test::arming(EXOSUIT_THRUSTER_GEOMETRY_LIVE);
    exosuit_envelope_fault fault{};
    auto limiter = exosuit::SafetyLimiter::create(a, fault);
    require(limiter != nullptr);
    exosuit_safety_status out = limiter->evaluate(leaning(0.0, false), nullptr, 0);
    Fall judge;
    bool fallen = false;
    std::uint64_t now = 0;
    for (std::uint64_t k = 1; !in.empty(); ++k) {
        const auto bits = in.take<std::uint8_t>();
        const bool tilted = (bits & 0x3EU) != 0U;
        const bool advance = (bits & 0xC0U) != 0xC0U;
        exosuit_suit_state s = leaning(tilted ? 1.2 : 0.3, (bits & 1U) != 0U);
        echo(s, out.applied);
        now += advance ? exosuit::test::kTickNs : 0U;
        const exosuit_thrust_command c = exosuit::test::command(k, exosuit::kUp * exosuit::test::hover_n());
        out = limiter->evaluate(s, &c, now);
        fallen = fallen || (advance && judge.sees(tilted, s.on_ground));
        check_step(out, a, false, false);
        require(fallen == (out.mode == EXOSUIT_MODE_STOPPED));
        require(fallen == ((out.limits_hit_mask & (std::uint64_t{1} << static_cast<unsigned>(EXOSUIT_LIMIT_FALLEN))) != 0U));
    }
}

}  // namespace

extern "C" int LLVMFuzzerTestOneInput(const std::uint8_t *data, std::size_t size) {
    ByteReader in(std::span<const std::uint8_t>(data, size));
    const auto kind = in.take<std::uint8_t>();
    if ((kind & 6U) == 6U) {
        (kind & 8U) != 0U ? fall(in) : land(in);
        return 0;
    }
    const bool live = (kind & 1U) != 0U;
    const exosuit::SafetyLimiter::Arming a =
        exosuit::test::arming(live ? EXOSUIT_THRUSTER_GEOMETRY_LIVE : EXOSUIT_THRUSTER_GEOMETRY_POINT_MASS);
    exosuit_envelope_fault fault{};
    auto limiter = exosuit::SafetyLimiter::create(a, fault);
    require(limiter != nullptr);
    std::uint64_t now = 0;
    bool stopped = false;
    bool started = false;
    Previous prev{};
    Judged judged{};
    while (!in.empty()) {
        exosuit_suit_state s = state(in, a.thrusters);
        const auto flags = in.take<std::uint8_t>();
        const std::uint64_t sequence = in.take<std::uint64_t>();
        const exosuit_vector3 force = command_force(in, flags);
        const exosuit_thrust_command c{.sequence = sequence, .thrust_n = force, .heading_rad = in.take<double>()};
        const std::uint64_t step_ns = in.take<std::uint32_t>();
        if ((flags & 2U) != 0U) {
            limiter->request_estop();
        }
        if ((flags & 16U) != 0U) {
            echo(s, prev.applied);
        }
        const bool reset = (flags & 4U) != 0U && limiter->reset_estop(s);
        now += step_ns;
        const exosuit_safety_status out = limiter->evaluate(s, (flags & 1U) != 0U ? &c : nullptr, now);
        check_step(out, a, stopped, reset);
        require(reset || (prev.mask & ~out.thruster_fault_mask) == 0U);
        judged = reset ? Judged{} : judged;
        check_judge(out, s, judged, step_ns, started);
        const double dt_s = started ? std::min(static_cast<double>(step_ns) / 1e9, a.envelope.watchdog_timeout_ms / 1e3)
                                    : 0.0;
        check_ground_idle(out, s, prev, a, dt_s, check_setpoints(out, a.thrusters));
        prev = {.idle = idle(out), .thrust = out.thrust_n, .mask = out.thruster_fault_mask, .applied = out.applied};
        started = true;
        stopped = out.mode == EXOSUIT_MODE_STOPPED;
    }
    return 0;
}
