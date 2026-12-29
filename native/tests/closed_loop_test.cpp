// closed_loop_test.cpp -- step 3's closed-loop gate (docs/specs/step3_limiter_pipeline.md §10): a test-only 6-DOF
// rigid body with N-120's thrusters, flown through SafetyLimiter::evaluate() in LIVE mode. No MuJoCo: the body is
// one rigid inertia (the built model's, about its centre of mass), the thrusters body-fixed at their levers.
// Actuators are ideal (each makes its setpoint) or, for lock 4, lagged: thrust through the exact first-order lag
// of its time constant, the nozzle turning toward its setpoint (body frame) at most its gimbal rate.
#include "allocator_fixture.hpp"
#include "check.hpp"
#include "fixture.hpp"
#include "reference_plant.hpp"
#include "shards.hpp"

#include "exosuit/allocation_geometry.hpp"
#include "exosuit/attitude.hpp"
#include "exosuit/safety_limiter.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <iostream>
#include <limits>
#include <memory>
#include <numbers>
#include <sstream>
#include <string>
#include <string_view>
#include <vector>

using exosuit::Mat3;
using exosuit::Quat;
using exosuit::Vec3;
using exosuit::kUp;
using exosuit::kZero;
using exosuit::slot_setpoint;
using exosuit::slot_state;
using exosuit::test::Actuators;
using exosuit::test::Case;
using exosuit::test::about;
using exosuit::test::check;
using exosuit::test::inverse;

namespace {

constexpr double kG = 9.80665;
constexpr std::uint64_t kSubsteps = 10;    // 1 ms integration under the 10 ms control tick
constexpr double kPi = std::numbers::pi;

// The suit: mass, body inertia and the thrusters' body levers about its centre of mass.
struct Build {
    double mass_kg = 100.0;
    Vec3 com_shift_m = kZero;   // the CoM moved from the rest model's (the heavy, offset pilot)
};

// Step 3's plant (reference_plant.hpp) and the floor's first contact.
struct Plant : exosuit::test::RigidPlant {
    double touchdown_speed = -1.0;
};

Plant make_plant(const Build &b, Actuators actuators, double altitude_m, Quat attitude) {
    Plant p;
    p.actuators = actuators;
    p.mass_kg = b.mass_kg;
    p.inertia = exosuit::body_inertia(exosuit::test::rest_inertia(), exosuit::kIdentity);
    for (Vec3 &c : p.inertia.col) {
        c = c * (b.mass_kg / 100.0);
    }
    p.inertia_inv = inverse(p.inertia);
    const exosuit_thrusters t = exosuit::test::thrusters();
    p.ratings = t;
    p.gravity_m_s2 = kG;
    for (std::size_t i = 0; i < 4; ++i) {
        p.lever[i] = slot_state(t, i).lever_m - b.com_shift_m;
        p.nozzle[i] = kUp;
    }
    p.x = {.x = 0.0, .y = altitude_m + exosuit::test::kRestCom, .z = 0.0};
    p.q = attitude;
    return p;
}

double altitude(const Plant &p) { return p.x.y - exosuit::test::kRestCom; }

exosuit_inertia world_inertia(const Plant &p, const Mat3 &r) {
    const Mat3 j = exosuit::compose(r, exosuit::compose(p.inertia, exosuit::transpose(r)));
    return {.xx = j.col[0].x, .yy = j.col[1].y, .zz = j.col[2].z, .xy = j.col[1].x, .xz = j.col[2].x, .yz = j.col[2].y};
}

// The ratings a plant reports: an ideal one makes its setpoint at once, so its lag is 0 (step 4f-0 L-1).
exosuit_thrusters rated(Actuators actuators) {
    exosuit_thrusters t = exosuit::test::thrusters();
    for (std::size_t i = 0; i < 4 && actuators == Actuators::kIdeal; ++i) {
        slot_state(t, i).time_constant_s = 0.0;
    }
    return t;
}

exosuit_suit_state telemetry(const Plant &p) {
    const Mat3 r = exosuit::rotation_of(p.q);
    exosuit_suit_state s = exosuit::test::state_at(altitude(p));
    s.position_m.y = altitude(p);
    s.velocity_mps = p.v;
    s.on_ground = altitude(p) <= 1e-9;
    s.attitude = p.q;
    s.angular_velocity_rps = p.w;
    s.thrusters = rated(p.actuators);
    for (std::size_t i = 0; i < 4; ++i) {
        exosuit_thruster_state &t = slot_state(s.thrusters, i);
        t.lever_m = exosuit::apply(r, p.lever[i]);
        t.neutral_axis = exosuit::apply(r, kUp);
        t.measured_thrust_n = exosuit::apply(r, p.nozzle[i]) * p.thrust[i];
        t.healthy = !p.dead[i];
    }
    s.inertia_kgm2 = world_inertia(p, r);
    return s;
}

// The floor: inelastic, the first contact's sink rate kept.
void ground(Plant &p) {
    if (altitude(p) >= 0.0) {
        return;
    }
    if (p.touchdown_speed < 0.0) {
        p.touchdown_speed = -p.v.y;
    }
    p.x.y = exosuit::test::kRestCom;
    p.v = kZero;
    p.w = kZero;
}

void step(Plant &p, const exosuit_thruster_setpoints &applied) {
    exosuit::test::fly_tick(p, applied, exosuit::test::kControlDt, kSubsteps,
                            [&p](exosuit::test::RigidPlant &) { ground(p); });
}

// A position-holding brain: PD on altitude and on the horizontal position, heading as asked. With
// `hold_horizontal` false it asks no horizontal force, so F_d stays vertical and R_d holds still.
struct Brain {
    Vec3 target{};
    double heading_rad = 0.0;
    bool hold_horizontal = true;
    double fixed_weights = 0.0;  // > 0: ask this share of the weight straight up, every tick, instead of the PD
};

Vec3 brain_force(const Plant &p, const Brain &b) {
    if (b.fixed_weights > 0.0) {
        return kUp * (b.fixed_weights * p.mass_kg * kG);
    }
    const double up = kG + (1.0 * (b.target.y - altitude(p))) - (2.0 * p.v.y);
    const double gain = b.hold_horizontal ? 1.0 : 0.0;
    const double ax = gain * std::clamp((0.5 * (b.target.x - p.x.x)) - (1.2 * p.v.x), -2.0, 2.0);
    const double az = gain * std::clamp((0.5 * (b.target.z - p.x.z)) - (1.2 * p.v.z), -2.0, 2.0);
    return Vec3{.x = ax, .y = up, .z = az} * p.mass_kg;
}

struct Flight {
    Plant plant;
    std::unique_ptr<exosuit::test::Suit> suit;  // only its limiter: the plant reports what the thrusters made
    exosuit_safety_status last{};
    std::uint64_t seq = 0;
    std::uint64_t now = 0;
    double max_rate = 0.0;
    bool latched_hold = false;
    bool idle_in_air = false;   // ground idle reported on a tick with no contact before it ever touched down
    double idle_from_s = -1.0;  // when ground idle was first reported
};

exosuit::SafetyLimiter::Arming live_arming(const Build &b, Actuators actuators) {
    exosuit::SafetyLimiter::Arming a = exosuit::test::arming(EXOSUIT_THRUSTER_GEOMETRY_LIVE);
    a.thrusters = rated(actuators);
    a.vehicle.mass_kg = b.mass_kg;
    for (std::size_t i = 0; i < 4; ++i) {
        slot_state(a.thrusters, i).lever_m = slot_state(a.thrusters, i).lever_m - b.com_shift_m;
    }
    return a;
}

Flight start(const Build &b, Actuators actuators, double altitude_m, Quat attitude = {.w = 1.0, .x = 0, .y = 0, .z = 0}) {
    Flight f{.plant = make_plant(b, actuators, altitude_m, attitude),
             .suit = std::make_unique<exosuit::test::Suit>(live_arming(b, actuators)),};
    check(f.suit->armed(), "the live suit arms");
    return f;
}

void tick(Flight &f, const Brain &b) {
    const exosuit_thrust_command c = exosuit::test::command(++f.seq, brain_force(f.plant, b), b.heading_rad);
    f.now += exosuit::test::kTickNs;
    f.last = f.suit->evaluate_raw(telemetry(f.plant), &c, f.now);
    f.latched_hold = f.latched_hold || (f.last.mode == EXOSUIT_MODE_FAILSAFE_LATCHED &&
                                        (f.last.limits_hit_mask & (std::uint64_t{1} << EXOSUIT_LIMIT_ALLOCATION)) != 0U &&
                                        (f.last.limits_hit_mask & (std::uint64_t{1} << EXOSUIT_LIMIT_MOMENT_RESERVE)) == 0U);
    const bool idle = (f.last.limits_hit_mask & (std::uint64_t{1} << EXOSUIT_LIMIT_GROUND_IDLE)) != 0U;
    f.idle_in_air = f.idle_in_air || (idle && f.plant.touchdown_speed < 0.0);
    if (idle && f.idle_from_s < 0.0) {
        f.idle_from_s = static_cast<double>(f.seq) * exosuit::test::kControlDt;
    }
    step(f.plant, f.last.applied);
    f.max_rate = std::max(f.max_rate, exosuit::norm(f.plant.w));
}

void fly_for(Flight &f, const Brain &b, double seconds) {
    for (int i = 0; i < static_cast<int>(std::lround(seconds / exosuit::test::kControlDt)); ++i) {
        tick(f, b);
    }
}

double tilt(const Plant &p) {
    return std::acos(std::clamp(exosuit::dot(exosuit::rotate(p.q, kUp), kUp), -1.0, 1.0));
}

const char *name(Actuators a) { return a == Actuators::kIdeal ? "ideal" : "lagged"; }

void hover(Actuators a) {
    Flight f = start({}, a, 10.0);
    fly_for(f, {.target = {.x = 0.0, .y = 10.0, .z = 0.0}}, 10.0);
    check(std::abs(altitude(f.plant) - 10.0) < 0.1 && tilt(f.plant) < 0.02, name(a));
    check(f.last.mode == EXOSUIT_MODE_NOMINAL && !f.latched_hold, "hover: nominal throughout");
}

double yaw_of(const Plant &p) {
    const Vec3 forward = exosuit::rotate(p.q, {.x = 0.0, .y = 0.0, .z = 1.0});
    return std::atan2(forward.x, forward.z);
}

// A 180-degree heading change at 1 rad/s: the short way, never past the target, no unwinding.
void heading_turn(Actuators a) {
    Flight f = start({}, a, 10.0);
    Brain b{.target = {.x = 0.0, .y = 10.0, .z = 0.0}};
    fly_for(f, b, 1.0);
    double unwrapped = 0.0;
    double previous = yaw_of(f.plant);
    bool overshoot = false;
    for (int i = 0; i < 700; ++i) {
        b.heading_rad = std::min(kPi, 0.01 * i);
        tick(f, b);
        const double y = yaw_of(f.plant);
        unwrapped += std::remainder(y - previous, 2.0 * kPi);
        previous = y;
        overshoot = overshoot || unwrapped < -0.05 || unwrapped > kPi + 0.05;
    }
    check(std::abs(unwrapped - kPi) < 0.03 && !overshoot, "180-degree turn: the short way, no unwinding");
    check(f.last.mode == EXOSUIT_MODE_NOMINAL && tilt(f.plant) < 0.05, name(a));
}

// The attitude failsafe from `attitude` (radians off upright): within `seconds` back to nominal, and the tilt never
// climbing back by more than `rewind_rad` from the least it has reached on the way (no unwinding). After that the
// suit leans only as the brain flies it home (half the force's tilt): under max_tilt_rad.
struct Recovery {
    bool nominal = false;
    bool rewound = false;
    double final_tilt = 0.0;
    double altitude = 0.0;
    double nominal_at_s = -1.0;  // when the attitude failsafe handed back to the brain
    double settled_at_s = -1.0;  // when upright_error first fell under kSettledRad after that
    double overshoot = 0.0;      // after nominal, the most upright_error rose above its lowest so far
};

constexpr double kRewindRad = 0.05;  // a rise past this before nominal is unwinding; the overshoot after it has its own gate
constexpr double kSettledRad = 0.01;

// The angle from the body to the attitude a vertical-only brain (hold_horizontal false) asks for: upright, at its
// heading. The reference holds still, so a rise in this angle is the body overshooting. (Measured against the R_d of
// each tick's F_d instead it also rises when F_d nears zero at the top of the climb and its sub-newton lateral
// residue swings the lean, with the body still upright.)
double upright_error(const Flight &f, const Brain &b) {
    const auto settings = exosuit::attitude_settings(exosuit::test::flight_config());
    const Mat3 rd = exosuit::desired_attitude(kUp, b.heading_rad, settings);
    return exosuit::norm(exosuit::attitude_error(exosuit::rotation_of(f.plant.q), rd, settings));
}

void track_overshoot(Recovery &r, double error, double now_s, double &low) {
    low = std::min(low, error);
    r.overshoot = std::max(r.overshoot, error - low);
    r.settled_at_s = r.settled_at_s < 0.0 && error < kSettledRad ? now_s : r.settled_at_s;
}

Recovery recover(Flight &f, const Brain &b, double seconds) {
    Recovery r;
    double least = tilt(f.plant);
    double settled = std::numbers::pi;
    for (int i = 0; i < static_cast<int>(std::lround(seconds / exosuit::test::kControlDt)); ++i) {
        tick(f, b);
        if (!r.nominal && f.last.mode == EXOSUIT_MODE_NOMINAL) {
            r.nominal_at_s = static_cast<double>(i + 1) * exosuit::test::kControlDt;
        }
        r.nominal = r.nominal || f.last.mode == EXOSUIT_MODE_NOMINAL;
        if (!r.nominal) {
            r.rewound = r.rewound || tilt(f.plant) > least + kRewindRad;
            least = std::min(least, tilt(f.plant));
        } else {
            track_overshoot(r, upright_error(f, b), static_cast<double>(i + 1) * exosuit::test::kControlDt, settled);
        }
    }
    r.final_tilt = tilt(f.plant);
    r.altitude = altitude(f.plant);
    return r;
}

void bank_recovery(Actuators a) {
    Flight f = start({}, a, 50.0, about({.x = 0.0, .y = 0.0, .z = 1.0}, 0.9));
    const Recovery r = recover(f, {.target = {.x = 0.0, .y = 50.0, .z = 0.0}}, 6.0);
    check(r.nominal && !r.rewound && !f.latched_hold, name(a));
    check(r.final_tilt < exosuit::test::envelope().max_tilt_rad && r.altitude > 40.0 && f.last.mode == EXOSUIT_MODE_NOMINAL,
          "bank: recovered, flying nominal");
}

// Exactly 180 degrees (and 3.09 rad) from upright, high enough to lose height on the way.
// Flown twice: holding position (back to nominal, no unwinding, still flying), and with a vertical-only brain so the
// reference holds still and the attitude loop's own settling shows (no overshoot through upright).
// `judge_unwinding`: also require no unwinding before nominal. Judged at exactly pi and 3.09 rad; off pi by 1e-9 to
// 1e-3 the inverted failsafe's saturated stage 1 can turn the body about the wrong axis and unwind (step 4c finding
// F-4c-1, step4_mujoco_flight.md §5.3), a Step 2/3 property flown there on its own.
void large_error_recovery(Vec3 axis, double angle, Actuators a, bool judge_unwinding = true) {
    Flight f = start({}, a, 300.0, about(axis, angle));
    const Recovery r = recover(f, {.target = {.x = 0.0, .y = 300.0, .z = 0.0}}, 10.0);
    Flight still = start({}, a, 300.0, about(axis, angle));
    const Recovery s = recover(still, {.target = {.x = 0.0, .y = 300.0, .z = 0.0}, .hold_horizontal = false}, 10.0);
    std::cerr << "large error " << angle << " rad about (" << axis.x << ", " << axis.y << ", " << axis.z << "), "
              << name(a) << ": nominal after " << r.nominal_at_s << " s, altitude " << r.altitude << " m; upright reference: settled "
              << s.settled_at_s << " s, overshoot " << s.overshoot << " rad\n";
    check(r.nominal && !f.latched_hold, "large error: back to nominal, no hold");
    check(!judge_unwinding || !r.rewound, "large error: no unwinding");
    check(s.nominal && s.settled_at_s > 0.0 && s.overshoot <= EXOSUIT_MAX_FLIP_OVERSHOOT_RAD, "large error: settles on R_d without overshoot");
    check(r.final_tilt < exosuit::test::envelope().max_tilt_rad && r.altitude > 0.0 && f.last.mode == EXOSUIT_MODE_NOMINAL,
          "large error: still flying, upright");
}

void boot_out_in_hover(Actuators a) {
    Flight f = start({}, a, 10.0);
    const Brain b{.target = {.x = 0.0, .y = 10.0, .z = 0.0}};
    fly_for(f, b, 2.0);
    f.plant.dead[0] = true;
    fly_for(f, b, 8.0);
    check(f.last.thruster_fault_mask == 1U && f.last.mode == EXOSUIT_MODE_NOMINAL, "boot out: masked, flying on");
    check(std::abs(altitude(f.plant) - 10.0) < 0.5 && tilt(f.plant) < 0.1 && !f.latched_hold, name(a));
}

// The heavy, offset pilot loses a palm: the reserve is gone, the suit lands now, upright and soft.
void heavy_offset_palm_out_lands(Actuators a) {
    const Build heavy{.mass_kg = 120.0, .com_shift_m = {.x = 0.03, .y = 0.0, .z = 0.03}};
    Flight f = start(heavy, a, 10.0);
    const Brain b{.target = {.x = 0.0, .y = 10.0, .z = 0.0}};
    fly_for(f, b, 3.0);
    check(f.last.mode == EXOSUIT_MODE_NOMINAL && altitude(f.plant) > 9.0, "heavy offset: flies before the fault");
    f.plant.dead[2] = true;
    double worst_tilt = 0.0;
    for (int i = 0; i < 3000 && f.plant.touchdown_speed < 0.0; ++i) {
        tick(f, b);
        worst_tilt = std::max(worst_tilt, tilt(f.plant));
    }
    const bool reserve = (f.last.limits_hit_mask & (std::uint64_t{1} << EXOSUIT_LIMIT_MOMENT_RESERVE)) != 0U;
    check(f.last.mode == EXOSUIT_MODE_FAILSAFE_LATCHED && reserve, "palm out: land now");
    check(f.plant.touchdown_speed >= 0.0 && f.plant.touchdown_speed <= 0.7, name(a));
    check(worst_tilt < 0.15 && !f.latched_hold, "lands upright, no solver fault");
}

// Both boundaries, met with the braking the lag leaves (step4_lag_aware_landing.md L-2): a brain that asks for half
// the weight, then one that asks for all the thrust there is.
void floor_barrier_brakes_in_time(Actuators a, double fall_m) {
    Flight down = start({}, a, fall_m);
    for (int i = 0; i < 4000 && down.plant.touchdown_speed < 0.0; ++i) {
        tick(down, {.fixed_weights = 0.5});
    }
    check(down.plant.touchdown_speed >= 0.0 && down.plant.touchdown_speed <= exosuit::test::envelope().max_touchdown_speed_m_s * 1.01,
          "floor: touches down within the envelope's speed");
}

void ceiling_barrier_brakes_in_time(Actuators a, double room_m) {
    const double most = exosuit::test::envelope().max_altitude_m;
    Flight up = start({}, a, most - room_m);
    double top = 0.0;
    for (int i = 0; i < 3000; ++i) {
        tick(up, {.fixed_weights = 2.0});
        top = std::max(top, altitude(up.plant));
    }
    check(top <= most && top > most - 1.0, "ceiling: stops under it, and near it");
}

// Any command at all (L-6): thrust cut and given back every `half_ticks`, so it is often cut while the suit still climbs
// off the floor. Never over the descent rate, never down faster than the touchdown speed.
void a_chopped_command_lands_within_the_envelope(Actuators a, int half_ticks, double weights) {
    const exosuit_safety_envelope e = exosuit::test::envelope();
    for (int k = 0; k < 12; ++k) {
        Flight f = start({}, a, 10.0 + (0.37 * k));
        double sink = 0.0;
        for (int i = 0; i < 4000 && f.plant.touchdown_speed < 0.0; ++i) {
            tick(f, {.fixed_weights = (i / half_ticks) % 2 == 0 ? 1e-3 : weights});
            sink = std::max(sink, -f.plant.v.y);
        }
        check(f.plant.touchdown_speed <= e.max_touchdown_speed_m_s * 1.01, "chopped command: touchdown speed");
        check(sink <= e.max_descent_rate_m_s, "chopped command: descent rate");
    }
}

// The proof obligation (§6): over-demand, the ceiling barrier and saturation clamp only the force. On every tick the
// allocation attains (no LIMIT_ALLOCATION), the realized torque is the controller's tau_d within delta_tau on every
// world axis, the band stages 2 and 3 may use (allocator.cpp add_pins). tau_d leans for the force asked, not the one
// made (flight_pipeline.cpp fly_thrusters), and these commands ask straight up: R_d is exactly upright.
double torque_miss(const exosuit_suit_state &s, const exosuit_safety_status &out) {
    const auto settings = exosuit::attitude_settings(exosuit::test::flight_config());
    const Mat3 r = exosuit::rotation_of(s.attitude);
    const Vec3 asked = exosuit::attitude_torque(r, exosuit::desired_attitude(kUp, 0.0, settings), s.angular_velocity_rps,
                                                exosuit::body_inertia(s.inertia_kgm2, r), kZero, settings);
    const Vec3 miss = out.torque_nm - asked;
    return std::max({std::abs(miss.x), std::abs(miss.y), std::abs(miss.z)});
}

struct Clamp {
    double altitude;
    double climb;
    double ask;
};

void clamping_keeps_the_torque(const Clamp &c) {
    Flight f = start({}, Actuators::kIdeal, c.altitude, about({.x = 1.0, .y = 0.0, .z = 0.0}, 0.2));
    f.plant.v.y = c.climb;
    double worst = 0.0;
    int attained = 0;
    for (int i = 0; i < 300; ++i) {
        const exosuit_suit_state s = telemetry(f.plant);
        const exosuit_thrust_command cmd = exosuit::test::command(++f.seq, kUp * c.ask);
        f.now += exosuit::test::kTickNs;
        f.last = f.suit->evaluate_raw(s, &cmd, f.now);
        if (i > 0 && (f.last.limits_hit_mask & (std::uint64_t{1} << EXOSUIT_LIMIT_ALLOCATION)) == 0U) {  // tick 0: dt 0
            worst = std::max(worst, torque_miss(s, f.last));
            ++attained;
        }
        step(f.plant, f.last.applied);
    }
    // δ_τ is held about stage 1's torque, which itself sits off τ_d by its regularization's pull (C6): measured
    // here at most 3e-4 N·m, so 1e-3 N·m is allowed for it on top of the band.
    constexpr double kStageOneResidualNm = 1e-3;
    check(attained > 200 && worst <= exosuit::test::flight_config().torque_tolerance_nm + kStageOneResidualNm,
          "clamped force, torque kept within delta_tau");
}

}  // namespace

// ---- weight-on-wheels ground idle (docs/specs/step4_mujoco_flight.md §3.2) ----------------------------------

namespace {

double applied_total(const exosuit_safety_status &s) {
    double total = 0.0;
    for (std::size_t i = 0; i < 4; ++i) {
        total += slot_setpoint(s.applied, i).thrust_n;
    }
    return total;
}

bool idle_now(const Flight &f) {
    return (f.last.limits_hit_mask & (std::uint64_t{1} << EXOSUIT_LIMIT_GROUND_IDLE)) != 0U;
}

// Landing on 99.5 % of the weight: idle once on the boots, thrust at zero, on the floor from then on. Tilted, the
// floor holds the touchdown tilt (this plant does not tip): idle asks no torque, so thrust still reaches zero.
void touchdown_cuts_to_idle(Actuators a, Quat attitude) {
    Flight f = start({}, a, 1.0, attitude);
    fly_for(f, {.fixed_weights = 0.995}, 20.0);
    check(f.plant.touchdown_speed >= 0.0 && !f.idle_in_air, "idles only after touchdown");
    check(idle_now(f) && applied_total(f.last) == 0.0 && altitude(f.plant) <= 1e-9, name(a));
}

// From the boots at 1.5 W (the PD toward 5 m): never idles, climbs.
void takeoff_never_idles(Actuators a) {
    Flight f = start({}, a, 0.0);
    fly_for(f, {.target = {.x = 0.0, .y = 5.0, .z = 0.0}}, 10.0);
    check(f.idle_from_s < 0.0 && std::abs(altitude(f.plant) - 5.0) < 0.2, name(a));
}

// Landed and idling, then a climb command: released, airborne.
void re_takeoff_releases(Actuators a) {
    Flight f = start({}, a, 1.0);
    fly_for(f, {.fixed_weights = 0.995}, 20.0);
    check(idle_now(f), "landed: idle");
    fly_for(f, {.target = {.x = 0.0, .y = 3.0, .z = 0.0}}, 8.0);
    check(!idle_now(f) && std::abs(altitude(f.plant) - 3.0) < 0.2, name(a));
}

// Hovering, then held 2 cm above the floor at the weight: no contact, never idles. (Started at 2 cm with the
// thrusters still at zero, the suit drops onto the floor before they spool up and idles there, as it should.)
void low_hover_never_idles(Actuators a) {
    Flight f = start({}, a, 3.0);
    fly_for(f, {.target = {.x = 0.0, .y = 3.0, .z = 0.0}}, 5.0);
    fly_for(f, {.target = {.x = 0.0, .y = 0.02, .z = 0.0}}, 15.0);
    check(f.idle_from_s < 0.0 && f.plant.touchdown_speed < 0.0 && std::abs(altitude(f.plant) - 0.02) < 0.005,
          name(a));
}

// ---- the cases ----------------------------------------------------------------------------------------------

std::string label(std::string_view what, std::initializer_list<double> numbers = {}) {
    std::ostringstream out;
    out.precision(std::numeric_limits<double>::max_digits10);
    out << what;
    for (const double number : numbers) {
        out << ' ' << number;
    }
    return out.str();
}

template <typename Fly>
void add(std::vector<Case> &cases, const std::string &what, Actuators a, Fly fly) {
    cases.push_back({.name = what + ", " + name(a), .run = [=] { fly(a); }});
}

void add_ground_idle(std::vector<Case> &cases, Actuators a) {
    const Quat level{.w = 1.0, .x = 0.0, .y = 0.0, .z = 0.0};
    const Quat tilted = about({.x = 0.0, .y = 0.0, .z = 1.0}, 0.3);  // the attitude loop levels it
    add(cases, "touchdown cuts to idle, level", a, [=](Actuators x) { touchdown_cuts_to_idle(x, level); });
    add(cases, "touchdown cuts to idle, tilted", a, [=](Actuators x) { touchdown_cuts_to_idle(x, tilted); });
    add(cases, "takeoff never idles", a, takeoff_never_idles);
    add(cases, "re-takeoff releases", a, re_takeoff_releases);
    add(cases, "low hover never idles", a, low_hover_never_idles);
}

void add_flights(std::vector<Case> &cases, Actuators a) {
    add(cases, "hover", a, hover);
    add(cases, "heading turn", a, heading_turn);
    add(cases, "bank recovery", a, bank_recovery);
    add(cases, "boot out in hover", a, boot_out_in_hover);
    add(cases, "heavy offset, palm out, lands", a, heavy_offset_palm_out_lands);
    for (const double fall_m : {2.0, 30.0, 120.0}) {
        add(cases, label("floor barrier from", {fall_m}), a, [=](Actuators x) { floor_barrier_brakes_in_time(x, fall_m); });
    }
    for (const double room_m : {5.0, 60.0}) {
        add(cases, label("ceiling barrier within", {room_m}), a, [=](Actuators x) { ceiling_barrier_brakes_in_time(x, room_m); });
    }
}

void add_chopped_commands(std::vector<Case> &cases, Actuators a) {
    for (const int half_ticks : {1, 3, 8, 20, 30, 50, 80}) {
        for (const double weights : {1.0, 1.5, 2.0}) {
            add(cases, label("chopped command", {static_cast<double>(half_ticks), weights}), a,
                [=](Actuators x) { a_chopped_command_lands_within_the_envelope(x, half_ticks, weights); });
        }
    }
}

void add_flips(std::vector<Case> &cases, Actuators a) {
    add(cases, "flip 3.09 about y", a, [](Actuators x) { large_error_recovery({.x = 0.0, .y = 1.0, .z = 0.0}, 3.09, x); });
    // Step 4c: exactly pi is a knife edge (the overshoot once read 0.034 at pi and 0.183 at pi + 1e-12), so every
    // axis is judged over a symmetric spread of start angles around it, not at one value.
    for (const Vec3 axis : {Vec3{.x = 0, .y = 1, .z = 0}, Vec3{.x = 0, .y = 0, .z = 1}, Vec3{.x = 1, .y = 0, .z = 0},
                            Vec3{.x = 0.48, .y = 0.6, .z = 0.64}, Vec3{.x = std::numbers::sqrt2 / 2.0, .y = 0, .z = std::numbers::sqrt2 / 2.0},}) {
        for (const double off : {0.0, 1e-12, -1e-12, 1e-9, -1e-9, 1e-6, -1e-6, 1e-3, -1e-3}) {
            add(cases, label("flip by pi plus the first, about the rest:", {off, axis.x, axis.y, axis.z}), a,
                [=](Actuators x) { large_error_recovery(axis, kPi + off, x, off == 0.0); });
        }
    }
}

std::vector<Case> every_case() {
    std::vector<Case> cases;
    for (const Actuators a : {Actuators::kIdeal, Actuators::kLagged}) {
        add_ground_idle(cases, a);
        add_flights(cases, a);
        add_chopped_commands(cases, a);
        add_flips(cases, a);
    }
    for (const Clamp c : {Clamp{.altitude = 20.0, .climb = 0.0, .ask = 9000.0}, Clamp{.altitude = 495.0, .climb = 5.0, .ask = 2500.0},
                          Clamp{.altitude = 50.0, .climb = 0.0, .ask = 2000.0},}) {
        cases.push_back({.name = label("clamping keeps the torque at", {c.altitude, c.ask}), .run = [=] { clamping_keeps_the_torque(c); }});
    }
    return cases;
}

}  // namespace

int main(int argc, char **argv) {
    return exosuit::test::run_suite("closed_loop_test", every_case, {argv, static_cast<std::size_t>(argc)});
}
