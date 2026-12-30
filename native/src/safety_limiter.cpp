// safety_limiter.cpp -- see safety_limiter.hpp for the interlocks and their order.
#include "exosuit/safety_limiter.hpp"

#include "exosuit/allocation_geometry.hpp"
#include "exosuit/envelope.hpp"
#include "exosuit/floor.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <utility>

namespace exosuit {

// How the suit would approach a boundary, all along the axis toward it.
struct Approach {
    double distance;    // to the boundary (negative: already past it)
    double decel;       // braking deceleration available, at full braking thrust
    double hold_s;      // time the current thrust is held before braking can start: one tick and the thrust lag
    double reaction_s;  // time the slew limit needs to reach full braking thrust
    double accel_now;   // acceleration toward the boundary at the current thrust
    double end_speed;   // speed the suit may meet the boundary with (0: must stop)
    double shed_jerk;   // > 0: meet it with thrust back at hover, shed at this rate (m/s^3)
};

namespace {

constexpr double kNsPerS = 1e9;
constexpr double kNsPerMs = 1e6;
// On the ground the ground carries the suit: no lower bound on vertical thrust.
constexpr double kNoFloor = -std::numeric_limits<double>::infinity();

constexpr std::uint64_t bit(exosuit_limit limit) noexcept { return std::uint64_t{1} << static_cast<unsigned>(limit); }

// Limits that changed a command (as opposed to rejecting or overriding it).
constexpr std::uint64_t kShapingLimits = bit(EXOSUIT_LIMIT_MAX_THRUST) | bit(EXOSUIT_LIMIT_MIN_THRUST) |
                                         bit(EXOSUIT_LIMIT_SLEW) | bit(EXOSUIT_LIMIT_TILT) |
                                         bit(EXOSUIT_LIMIT_CEILING) | bit(EXOSUIT_LIMIT_FLOOR) |
                                         bit(EXOSUIT_LIMIT_DESCENT_RATE) | bit(EXOSUIT_LIMIT_CLOCK) |
                                         bit(EXOSUIT_LIMIT_ALLOCATION);

// Bisection steps near a boundary: the bracket up to v_b is at most the speed
// the slew ramp can shed (a few m/s), so 2^-32 of it is well under a micron per
// second.
constexpr int kSpeedBisections = 32;

// The low `ticks` bits (1..kWindowTicks): a contact window's.
constexpr std::uint64_t window_bits(std::uint64_t ticks) noexcept {
    return std::numeric_limits<std::uint64_t>::max() >> (kWindowTicks - ticks);
}

// The ramp phase, as acceleration toward the boundary a(tau) = a0 - jerk * tau.
struct Ramp {
    double a0;
    double jerk;
    double length_s;
};

double ramp_position(const Ramp &r, double v, double tau) noexcept {
    return (v * tau) + (0.5 * r.a0 * tau * tau) - (r.jerk * tau * tau * tau / 6.0);
}

// Landing (shed_jerk > 0): braking thrust cannot vanish at contact, and shedding
// a surplus deceleration a over hover takes a / J at jerk J, slowing the suit by
// a^2 / (2 J) more. So the speed at which shedding must start is end_speed plus
// that loss, or the suit stops short of the boundary and climbs away.
double landing_speed(const Approach &a, double surplus) noexcept {
    if (a.shed_jerk <= 0.0 || surplus <= 0.0) {
        return a.end_speed;
    }
    return a.end_speed + (surplus * surplus / (2.0 * a.shed_jerk));
}

// Distance covered while shedding that surplus, entering at landing_speed and
// leaving at end_speed: over t = a / J it is end_speed t + a t^2 / 6, plus two
// ticks coasting at end_speed. The output can sit two slew steps above the
// planned shed: the plan starts from the lowest thrust this tick can reach (one
// step below the output) and the output follows the plan a tick late (one
// more). Coasting those two ticks puts the thrust at hover before contact, not
// a step or two above it, where it would lift the suit off again.
double shed_distance(const Approach &a, double surplus) noexcept {
    if (a.shed_jerk <= 0.0 || surplus <= 0.0) {
        return 0.0;
    }
    const double t = surplus / a.shed_jerk;
    return (a.end_speed * (t + (2.0 * a.hold_s))) + (surplus * t * t / 6.0);
}

// Where the speed falls to landing_speed during the ramp, which then ends the
// approach: thrust slews from there back down to hover. The ramp's surplus is
// J tau - a0 (positive from tau = a0 / J), so the speed's margin over
// landing_speed there is the quadratic C + B tau - J tau^2 with
//   B = 2 a0,   C = v - e - a0^2 / (2 J),
// whose later root is (B + sqrt(B^2 + 4 J C)) / (2 J). Without a shed the margin
// is v - e itself: C = v - e, B = a0, and the curve is J tau^2 / 2. A margin that
// is not positive once the surplus is (it only rises before) needs no braking.
double slow_in_ramp(const Approach &a, const Ramp &r, double x, double speed) noexcept {
    const double e = a.end_speed;
    const bool shed = a.shed_jerk > 0.0;
    const double curve = shed ? r.jerk : 0.5 * r.jerk;
    const double b = shed ? 2.0 * r.a0 : r.a0;
    const double c = shed ? speed - e - (r.a0 * r.a0 / (2.0 * r.jerk)) : speed - e;
    const double disc = (b * b) + (4.0 * curve * c);
    const double slow = disc >= 0.0 ? (b + std::sqrt(disc)) / (2.0 * curve) : 0.0;
    if (slow <= (shed ? std::max(0.0, r.a0 / r.jerk) : 0.0)) {
        return 0.0;
    }
    const double tau = std::min(slow, r.length_s);
    const double surplus = (r.jerk * tau) - r.a0;
    return std::max(0.0, x + ramp_position(r, speed, tau) + shed_distance(a, surplus));
}

// How far toward the boundary the suit gets before it may cross it, moving at
// speed v now, if the limiter brakes as hard as it can: the thrust is held for
// hold_s (the output is a staircase, one tick per step, which never lies below a
// linear ramp started one tick late), then slews to full braking over
// reaction_s, then brakes at decel, and (when landing) sheds back to hover. The
// speed's margin over landing_speed rises while thrust is below hover and falls
// above it, so it goes from positive to not at most once: the answer is there,
// in whichever phase. Crossing the boundary is safe only at end_speed (0: never).
double reach(const Approach &a, double v) noexcept {
    const double h = a.hold_s;
    const double hold_limit = landing_speed(a, -a.accel_now);
    if (v > hold_limit && v + (a.accel_now * h) <= hold_limit) {
        const double tau = (v - hold_limit) / -a.accel_now;  // slows enough during the hold
        return (v * tau) + (0.5 * a.accel_now * tau * tau) + shed_distance(a, -a.accel_now);
    }
    const double x = (v * h) + (0.5 * a.accel_now * h * h);
    double speed = v + (a.accel_now * h);
    double ramp_x = 0.0;
    const double entry = landing_speed(a, a.decel);
    if (a.reaction_s > 0.0) {
        const Ramp r{.a0 = a.accel_now, .jerk = (a.accel_now + a.decel) / a.reaction_s, .length_s = a.reaction_s};
        const double ramp_end = speed + (r.a0 * r.length_s) - (0.5 * r.jerk * r.length_s * r.length_s);
        if (ramp_end <= entry) {  // decided by the end speed, so rounding cannot skip it
            return slow_in_ramp(a, r, x, speed);
        }
        ramp_x = ramp_position(r, speed, r.length_s);
        speed = ramp_end;
    }
    if (speed <= entry) {
        return 0.0;  // never faster than allowed: any crossing is a safe one
    }
    const double braking = ((speed * speed) - (entry * entry)) / (2.0 * a.decel);
    return std::max(0.0, x + ramp_x + braking + shed_distance(a, a.decel));
}

// Speed gained from now to the end of the ramp, the same for any starting speed:
// a0 h over the hold, then k = (a0 - b) t / 2 over the ramp.
double gain_to_braking(const Approach &a) noexcept {
    return (a.accel_now * a.hold_s) + (0.5 * (a.accel_now - a.decel) * a.reaction_s);
}

// The fastest safe speed when the suit is still faster than landing_speed once
// full braking starts, so reach() is hold + ramp + braking + shed distance. With s the speed
// when braking starts, reach() = d is the quadratic
//   s^2 + 2 b (h + t) s - (end^2 + 2 b (d + k (h + t) + a0 h^2 / 2 - c)) = 0,
// c = t^2 (a0/3 - b/6) the ramp's extra distance; v = s - gain.
double braking_case_speed(const Approach &a) noexcept {
    const double end = landing_speed(a, a.decel);
    const double d = a.distance - shed_distance(a, a.decel);
    const double h = a.hold_s;
    const double t = a.reaction_s;
    const double k = 0.5 * (a.accel_now - a.decel) * t;
    const double c = t * t * ((a.accel_now / 3.0) - (a.decel / 6.0));
    const double lead = a.decel * (h + t);
    const double room = d + (k * (h + t)) + (0.5 * a.accel_now * h * h) - c;
    const double disc = (lead * lead) + (end * end) + (2.0 * a.decel * room);
    return std::sqrt(std::max(0.0, disc)) - lead - gain_to_braking(a);
}

// The speed that is safe at any distance: over the hold and the ramp it peaks at end_speed, so reach() is 0. Away from
// the boundary (negative) when the thrust is low enough for the suit to gain more than end_speed before it turns.
double always_safe_speed(const Approach &a) noexcept {
    const double toward = std::max(0.0, a.accel_now);
    return a.end_speed - (toward * a.hold_s) - (0.5 * toward * toward * a.reaction_s / (toward + a.decel));
}

// Fastest speed toward the boundary from which reach() stays within distance.
// reach() grows with speed. Above v_b, the speed whose ramp ends exactly at
// end_speed, reach() is closed-form, so one reach(v_b) says whether the answer
// lies there (solve the quadratic) or below it, near the boundary, where the
// stop falls inside the ramp: bisect up from always_safe_speed in fixed time.
// The answer may be negative: with the thrust this low, only a suit still moving
// away that fast can stop in time. (Answering 0 there let one whose climb died
// 0.2 m up touch down at 0.74 m/s: step4_lag_aware_landing.md L-6.)
// At or past a boundary that may be met at speed (the floor: touchdown), the
// suit crosses at end_speed; past one that may not (the ceiling), it heads back
// at the speed braking allows.
double stoppable_speed(const Approach &a) noexcept {
    if (a.distance <= 0.0) {
        return a.end_speed > 0.0 ? a.end_speed : -std::sqrt(2.0 * a.decel * -a.distance);
    }
    const double v_b = landing_speed(a, a.decel) - gain_to_braking(a);
    if (reach(a, v_b) <= a.distance) {
        return std::max(v_b, braking_case_speed(a));
    }
    double lo = std::min(v_b, always_safe_speed(a));
    double hi = v_b;
    for (int step = 0; step < kSpeedBisections; ++step) {
        const double mid = 0.5 * (lo + hi);
        (reach(a, mid) <= a.distance ? lo : hi) = mid;
    }
    return lo;
}

}  // namespace

std::unique_ptr<SafetyLimiter> SafetyLimiter::create(const Arming &arming, exosuit_envelope_fault &fault) {
    fault = check_arming(arming.envelope, arming.vehicle, arming.flight_control, arming.thrusters,
                         arming.control_dt_s, arming.geometry);
    if (fault.message != EXOSUIT_FAULT_NONE) {
        return nullptr;
    }
    return std::make_unique<SafetyLimiter>(Key{}, arming);
}

// Every thruster starts at zero thrust, held along its armed axis.
SafetyLimiter::SafetyLimiter(Key /*key*/, const Arming &arming) noexcept
    : envelope_(arming.envelope), vehicle_(arming.vehicle), flight_(arming.flight_control),
      armed_(arming.thrusters), control_dt_s_(arming.control_dt_s),
      wow_window_ticks_(whole_ticks(arming.envelope.wow_window_s / arming.control_dt_s)),
      wow_contacts_needed_(whole_ticks(arming.envelope.wow_min_contact_fraction * static_cast<double>(wow_window_ticks_))),
      fault_window_ticks_(whole_ticks(arming.envelope.thruster_fault_window_s / arming.control_dt_s)),
      fallen_quiet_ticks_(whole_ticks(arming.envelope.fallen_quiet_s / arming.control_dt_s)),
      fallen_window_ticks_(whole_ticks(arming.envelope.fallen_window_s / arming.control_dt_s)),
      fallen_contacts_needed_(whole_ticks(arming.envelope.fallen_min_contact_fraction * static_cast<double>(fallen_window_ticks_))),
      attitude_(attitude_settings(arming.flight_control)),
      verify_(verify_limits(arming.flight_control, arming.control_dt_s)),
      allocator_(arming.flight_control, arming.control_dt_s), geometry_(arming.geometry) {
    for (std::size_t i = 0; i < kThrusterSlots; ++i) {
        const Vec3 axis = slot_state(armed_, i).neutral_axis;
        slot_setpoint(applied_, i) = {.thrust_n = 0.0, .direction = axis * (1.0 / norm(axis))};
    }
    verified_ = applied_;
    request_.thrusters = armed_;
    allocator_.prime(authority_request_in(kIdentity));  // decision 2: every mask's authority and warm sets, armed
}

void SafetyLimiter::mark(Tick &tick, exosuit_limit limit) noexcept { tick.limits |= bit(limit); }

exosuit_safety_status SafetyLimiter::evaluate(const exosuit_suit_state &state, const exosuit_thrust_command *command,
                                              std::uint64_t now_ns) noexcept {
    Tick tick;
    tick.dt_s = advance_clock(now_ns, tick);
    tick.asked = command != nullptr && finite(command->thrust_n);
    tick.asked_n = tick.asked ? command->thrust_n : kZero;
    screen(state, command, tick);
    if (mode_ == EXOSUIT_MODE_STOPPED) {
        stop_thrusters();  // motors off: no slew, no failsafe, no braking horizon
        return finish(tick);
    }
    accept(command, now_ns, tick);
    condition(state, tick);
    // The hold flies its frozen setpoints, and a stalled clock flies nothing (S5): no LPs, the last authority kept.
    if (!holding_ && tick.dt_s > 0.0) {
        update_authority(state, tick);
        apply_reserve_rule(state);
        track_fault_lift(state, tick);
    }
    const Vec3 wanted = target(state, now_ns, tick);
    tick.lift_limited = on_floor(state) && !asks_to_climb(dot(wanted, kUp));
    horizon(state, tick);  // from the output braking starts from, before this tick moves it
    const Vec3 force = limit_slew(fit_envelope(brake_vertical(wanted, state, tick), lift_floor_n(state), tick), tick);
    asked_ = force;
    if (tick.dt_s > 0.0) {  // a stalled clock holds the setpoints, as it holds the output (S5)
        fly_thrusters(state, force, tick);
    }
    note_body(state);
    tick.limits |= latched_limits_;
    return finish(tick);
}

// Seconds since the last tick. Time that stands still or runs backwards yields
// zero (output held); a scheduling gap counts at most one watchdog period.
double SafetyLimiter::advance_clock(std::uint64_t now_ns, Tick &tick) noexcept {
    if (!clock_started_) {
        clock_started_ = true;
        last_now_ns_ = now_ns;
        return 0.0;
    }
    if (now_ns <= last_now_ns_) {
        mark(tick, EXOSUIT_LIMIT_CLOCK);
        return 0.0;
    }
    const double dt_s = static_cast<double>(now_ns - last_now_ns_) / kNsPerS;
    last_now_ns_ = now_ns;
    return std::min(dt_s, envelope_.watchdog_timeout_ms * kNsPerMs / kNsPerS);
}

void SafetyLimiter::screen(const exosuit_suit_state &state, const exosuit_thrust_command *command,
                           Tick &tick) noexcept {
    if (estop_requested_.exchange(false, std::memory_order_acq_rel)) {
        latch_stop(EXOSUIT_LIMIT_ESTOP);
    }
    if (!telemetry_valid(state)) {
        latch_stop(EXOSUIT_LIMIT_INVALID_TELEMETRY);
    } else if (!state_physical(state)) {
        latch_stop(EXOSUIT_LIMIT_STATE_INVALID);
    } else if (state.battery_soc < envelope_.min_battery_soc) {
        latch_failsafe(EXOSUIT_LIMIT_BATTERY);
    } else if (state.max_temp_c > envelope_.max_temp_c) {
        latch_failsafe(EXOSUIT_LIMIT_TEMPERATURE);
    }
    if (command != nullptr && (!finite(command->thrust_n) || !std::isfinite(command->heading_rad))) {
        latch_stop(EXOSUIT_LIMIT_INVALID_COMMAND);
    }
    watch_for_fall(state, tick.dt_s);
    tick.limits |= latched_limits_;
}

void SafetyLimiter::latch_stop(exosuit_limit reason) noexcept {
    mode_ = EXOSUIT_MODE_STOPPED;
    clear_ground_idle();
    latched_limits_ |= bit(reason);
}

void SafetyLimiter::latch_failsafe(exosuit_limit reason) noexcept {
    if (mode_ != EXOSUIT_MODE_STOPPED) {
        mode_ = EXOSUIT_MODE_FAILSAFE_LATCHED;
    }
    latched_limits_ |= bit(reason);
}

// A suit tilted past max_tilt_rad with the floor under it has fallen (docs/specs/step5_fallen_suit.md): nothing it can do with
// its thrusters stands it up, so it lies quiet, and once it has lain a whole window with contact on enough of it, stops
// until it is reset upright. Tilt alone is a bank in the air, contact alone a landing, and a spin neither. A stalled clock
// counts nothing.
void SafetyLimiter::watch_for_fall(const exosuit_suit_state &state, double dt_s) noexcept {
    if (mode_ == EXOSUIT_MODE_STOPPED || dt_s <= 0.0) {
        return;
    }
    if (state.on_ground) {
        contact_age_ = 0;
    } else if (contact_age_ != kNoContact) {
        ++contact_age_;
    }
    const bool out = tilted_out(state);
    lying_ = out && contact_age_ <= fallen_quiet_ticks_;
    fallen_ticks_ = out ? std::min(fallen_ticks_ + 1U, fallen_window_ticks_) : 0U;
    const std::uint64_t now = state.on_ground ? 1U : 0U;
    fallen_contacts_ = out ? ((fallen_contacts_ << 1U) | now) & window_bits(fallen_window_ticks_) : 0U;
    if (fallen_ticks_ == fallen_window_ticks_ && std::cmp_greater_equal(std::popcount(fallen_contacts_), fallen_contacts_needed_)) {
        latch_stop(EXOSUIT_LIMIT_FALLEN);
    }
}

void SafetyLimiter::forget_fall() noexcept {
    lying_ = false;
    contact_age_ = kNoContact;
    fallen_ticks_ = 0;
    fallen_contacts_ = 0;
}

// Takes a fresh command, unless a latch ignores the brain or its sequence is stale.
void SafetyLimiter::accept(const exosuit_thrust_command *command, std::uint64_t now_ns, Tick &tick) noexcept {
    if (command == nullptr) {
        return;
    }
    if (mode_ == EXOSUIT_MODE_FAILSAFE_LATCHED) {
        tick.rejected = true;
        return;
    }
    if (have_sequence_ && command->sequence <= command_.sequence) {
        mark(tick, EXOSUIT_LIMIT_STALE_SEQUENCE);
        tick.rejected = true;
        return;
    }
    command_ = *command;
    command_ns_ = now_ns;
    have_command_ = true;
    have_sequence_ = true;
}

Vec3 SafetyLimiter::target(const exosuit_suit_state &state, std::uint64_t now_ns, Tick &tick) noexcept {
    if (mode_ == EXOSUIT_MODE_FAILSAFE_LATCHED) {
        return failsafe_target(state, tick);
    }
    const bool silent = brain_silent(now_ns);
    const bool attitude = attitude_out(state);
    if (silent) {
        mark(tick, EXOSUIT_LIMIT_WATCHDOG);
    }
    if (attitude) {
        mark(tick, EXOSUIT_LIMIT_ATTITUDE);
    }
    mode_ = (silent || attitude) ? EXOSUIT_MODE_FAILSAFE : EXOSUIT_MODE_NOMINAL;
    if (mode_ != EXOSUIT_MODE_NOMINAL) {
        return failsafe_target(state, tick);
    }
    return ground_idle(state, command_.thrust_n, tick);
}

// The failsafes' target. Down, thrust stays at idle until the suit leaves the floor (docs/specs/standing_balance.md B5), as ground
// idle does for the brain: flown again at every hop, one that landed leaning skipped along the floor at 8 m/s (H-43).
Vec3 SafetyLimiter::failsafe_target(const exosuit_suit_state &state, Tick &tick) noexcept {
    if (tick.dt_s > 0.0) {
        update_failsafe_idle(state);
    }
    if (!wow_engaged_) {
        return failsafe_thrust(state);
    }
    mark(tick, EXOSUIT_LIMIT_GROUND_IDLE);
    return kUp * envelope_.min_thrust_n;
}

// Contact on enough of the window, one of them now, the height of a suit on the floor and a low vertical speed, all together:
// never contact alone, which a stuck sensor gives at any height (H-14).
void SafetyLimiter::update_failsafe_idle(const exosuit_suit_state &state) noexcept {
    const double climb = dot(state.velocity_mps, kUp);
    if (wow_engaged_) {
        wow_engaged_ = within_a_hop(envelope_, vehicle_, state) && climb >= -envelope_.wow_drop_speed_m_s;
        return;
    }
    const bool settling = near_floor(envelope_, vehicle_, state) && std::abs(climb) <= envelope_.wow_drop_speed_m_s;
    count_contact(settling, state.on_ground);
}

// Weight-on-wheels ground idle (docs/specs/step4_mujoco_flight.md §3.2): standing on the boots, slow and not
// asking to climb, with contact on enough of the last wow_window_ticks_ ticks, thrust idles until a takeoff
// command or the floor is left. It acts on the NOMINAL target only, and a stalled clock changes nothing in it.
Vec3 SafetyLimiter::ground_idle(const exosuit_suit_state &state, Vec3 wanted, Tick &tick) noexcept {
    if (tick.dt_s > 0.0) {
        update_ground_idle(state, dot(wanted, kUp));
    }
    if (!wow_engaged_) {
        return wanted;
    }
    mark(tick, EXOSUIT_LIMIT_GROUND_IDLE);
    return kUp * envelope_.min_thrust_n;
}

// Engaged: released by a command at the takeoff share of the weight, or by leaving the floor. Not engaged: a rolling
// window of contact bits, one per tick, so the millimetre hops of a landing near hover thrust do not start it again
// (docs/specs/step4_lag_aware_landing.md L-4). A climb command or any vertical speed empties it, and only a tick with
// contact engages: never in the air, not at the top of a bounce and not hovering low.
void SafetyLimiter::update_ground_idle(const exosuit_suit_state &state, double up_n) noexcept {
    const double weight = vehicle_.mass_kg * vehicle_.gravity_m_s2;
    if (wow_engaged_) {
        wow_engaged_ = up_n < envelope_.wow_takeoff_thrust_fraction * weight && !left_floor(state);
        return;
    }
    const bool settling = std::abs(dot(state.velocity_mps, kUp)) <= envelope_.wow_max_speed_m_s &&
                          !asks_to_climb(up_n);
    count_contact(settling, state.on_ground);
}

// One tick of the contact window, emptied when the suit is not settling; ground idle engages once enough of it had contact.
void SafetyLimiter::count_contact(bool settling, bool contact) noexcept {
    const std::uint64_t now = contact ? 1U : 0U;
    wow_contacts_ = settling ? ((wow_contacts_ << 1U) | now) & window_bits(wow_window_ticks_) : 0U;
    wow_engaged_ = contact && std::cmp_greater_equal(std::popcount(wow_contacts_), wow_contacts_needed_);
    if (wow_engaged_) {
        wow_contacts_ = 0;
    }
}

// Contact, as far as it is believed: in the failsafes only near the floor (docs/specs/standing_balance.md C-5). A sensor stuck on
// took a silent landing's thrust and floor barrier away at any height, and it hit at 5.67 m/s from 15 m.
bool SafetyLimiter::on_floor(const exosuit_suit_state &state) const noexcept {
    return state.on_ground && (mode_ == EXOSUIT_MODE_NOMINAL || near_floor(envelope_, vehicle_, state));
}

// Upward thrust at or over the cutback share of the weight: on the ground, neither idled nor limited in lift.
bool SafetyLimiter::asks_to_climb(double up_n) const noexcept {
    return up_n >= envelope_.wow_cutback_thrust_fraction * vehicle_.mass_kg * vehicle_.gravity_m_s2;
}

// Off the floor, not a hop: no contact, and above the gap or sinking past the drop speed (a hop's return at
// idle stays under it). With contact (a raised pad) the latch holds.
bool SafetyLimiter::left_floor(const exosuit_suit_state &state) const noexcept {
    const double above = dot(state.position_m, kUp) - envelope_.min_altitude_m;
    return !state.on_ground &&
           (above > envelope_.wow_contact_gap_m || dot(state.velocity_mps, kUp) < -envelope_.wow_drop_speed_m_s);
}

void SafetyLimiter::clear_ground_idle() noexcept {
    wow_engaged_ = false;
    wow_contacts_ = 0;
}

bool SafetyLimiter::brain_silent(std::uint64_t now_ns) const noexcept {
    if (!have_command_) {
        return true;
    }
    const std::uint64_t elapsed_ns = now_ns > command_ns_ ? now_ns - command_ns_ : 0;
    return static_cast<double>(elapsed_ns) > envelope_.watchdog_timeout_ms * kNsPerMs;
}

bool SafetyLimiter::telemetry_valid(const exosuit_suit_state &state) const noexcept {
    const bool numbers = std::isfinite(state.sim_time_s) && finite(state.position_m) &&
                         finite(state.velocity_mps) &&
                         finite(state.angular_velocity_rps) && std::isfinite(state.battery_soc) &&
                         std::isfinite(state.max_temp_c) && finite(state.limb_torque_feedforward_nm);
    return numbers && attitude_valid(envelope_, state.attitude) &&
           thrusters_valid(state);
}

bool SafetyLimiter::tilted_out(const exosuit_suit_state &state) const noexcept { return tilt_rad(state.attitude) > envelope_.max_tilt_rad; }

bool SafetyLimiter::attitude_out(const exosuit_suit_state &state) const noexcept {
    return tilted_out(state) || norm(state.angular_velocity_rps) > envelope_.max_angular_rate_rad_s;
}

// Controlled descent: idle on the ground, and between a fallen suit's contacts; in the air, sink at the failsafe rate
// and stop drifting sideways, as a first-order response at failsafe_rate_gain.
Vec3 SafetyLimiter::failsafe_thrust(const exosuit_suit_state &state) const noexcept {
    if (on_floor(state) || lying_) {
        return kUp * envelope_.min_thrust_n;
    }
    const Vec3 wanted_velocity = kUp * -envelope_.failsafe_descent_rate_m_s;
    const Vec3 acceleration = (wanted_velocity - state.velocity_mps) * envelope_.failsafe_rate_gain_per_s;
    return (acceleration + (kUp * vehicle_.gravity_m_s2)) * vehicle_.mass_kg;
}

Vec3 SafetyLimiter::brake_vertical(Vec3 thrust, const exosuit_suit_state &state, Tick &tick) const noexcept {
    if (tick.dt_s <= 0.0 || lying_) {
        return thrust;  // no time passes: the slew limit holds the output anyway; fallen: nothing left to brake for
    }
    bool rate_binds = false;
    // No braking possible (S4): the ceiling asks for the least thrust that holds the reserve, the floor for all of
    // the braking authority.
    const double ceiling = ceiling_can_brake() ? ceiling_thrust(state, tick.dt_s)
                                               : reserve_lift_n();
    double floor = kNoFloor;
    if (!on_floor(state)) {
        if (!floor_can_brake()) {  // falling as slowly as the thrusters allow: the barrier is in force
            mark(tick, EXOSUIT_LIMIT_FLOOR);
            const double up = dot(thrust, kUp);
            return thrust + (kUp * (std::max(up, brake_authority_n()) - up));
        }
        floor = floor_thrust(state, tick.dt_s, rate_binds);
    }
    const double up = dot(thrust, kUp);
    const double high = std::max(ceiling, floor);  // the floor wins a conflict
    if (up > high) {
        mark(tick, EXOSUIT_LIMIT_CEILING);
        return thrust + (kUp * (high - up));
    }
    if (up < floor) {
        mark(tick, rate_binds ? EXOSUIT_LIMIT_DESCENT_RATE : EXOSUIT_LIMIT_FLOOR);
        return thrust + (kUp * (floor - up));
    }
    return thrust;
}

// The vertical thrust this tick can reach: one slew step up (`direction` +1) or down (-1) from the force asked or the
// setpoints, whichever lies further that way. The barriers plan from it.
double SafetyLimiter::reachable_thrust(double direction, double dt_s) const noexcept {
    const double set = dot(output_, kUp);
    const double asked = dot(slew_anchor(), kUp);
    return (direction > 0.0 ? std::max(set, asked) : std::min(set, asked)) + (direction * slew_n_per_s() * dt_s);
}

// The slowest healthy thruster's lag, as conditioned this tick (0 for a point mass, whose setpoints are made at once).
double SafetyLimiter::thrust_lag_s() const noexcept {
    double lag = 0.0;
    for (std::size_t i = 0; i < kThrusterSlots; ++i) {
        lag = std::max(lag, masked(i) ? 0.0 : slot_state(request_.thrusters, i).time_constant_s);
    }
    return lag;
}

// The lift the healthy thrusters make now, as measured.
double SafetyLimiter::made_lift_n() const noexcept {
    double lift = 0.0;
    for (std::size_t i = 0; i < kThrusterSlots; ++i) {
        const exosuit_thruster_setpoint &a = slot_setpoint(request_.actual, i);
        lift += masked(i) ? 0.0 : a.thrust_n * dot(a.direction, kUp);
    }
    return lift;
}

// The lift the suit may be left with while the lag holds back the floor's braking: the lower of the setpoint this
// tick can reach and the lift being made (docs/specs/step4_lag_aware_landing.md L-2). With no lag they are one.
double SafetyLimiter::held_lift(double dt_s) const noexcept {
    const double reach = reachable_thrust(-1.0, dt_s);
    return thrust_lag_s() > 0.0 ? std::min(reach, made_lift_n()) : reach;
}

// A lagged suit seen without its lag, for the ceiling. With every thrust T closing on its setpoint u at the rate
// (u - T) / tau, the pair
//   v' = v + tau (T / m - g)   and   x' = x + tau v
// moves as if u acted at once: dv'/dt = u / m - g and dx'/dt = v'. The barrier plans on that pair and needs nothing
// else for the lag. The height itself trails x' (tau dx/dt = x' - x), so it never passes a ceiling x' stays under.
// Correcting the raw climb instead counts the thrust still on its way twice, and a suit held at the ceiling swung
// 0.2 m over it (docs/specs/step4_lag_aware_landing.md L-2). No lag: the height and climb themselves.
SafetyLimiter::Vertical SafetyLimiter::without_lag(const exosuit_suit_state &state) const noexcept {
    const double climb = dot(state.velocity_mps, kUp);
    const double altitude = dot(state.position_m, kUp);
    const double lag = thrust_lag_s();
    if (lag <= 0.0) {
        return {.altitude_m = altitude, .climb_m_s = climb};
    }
    return {
        .altitude_m = altitude + (lag * climb),
        .climb_m_s = climb + (lag * ((made_lift_n() / vehicle_.mass_kg) - vehicle_.gravity_m_s2)),
    };
}

// How the suit would approach max_altitude_m, planned from the highest thrust
// this tick can reach (the slew limit allows one step up), so whatever this tick
// applies, the next tick can still brake in time. The lag is taken out first (without_lag).
Approach SafetyLimiter::ceiling_approach(const exosuit_suit_state &state, double dt_s) const noexcept {
    const double m = vehicle_.mass_kg;
    const double g = vehicle_.gravity_m_s2;
    const double now = reachable_thrust(1.0, dt_s);
    const double least = reserve_lift_n();
    const double decel = envelope_.brake_authority_fraction * (g - (least / m));
    const Vertical seen = without_lag(state);
    return {
        .distance = envelope_.max_altitude_m - seen.altitude_m - (std::max(seen.climb_m_s, 0.0) * dt_s),
        .decel = decel,
        .hold_s = dt_s,
        .reaction_s = std::max(0.0, now - (m * (g - decel))) / slew_n_per_s(),
        .accel_now = (now / m) - g,
        .end_speed = 0.0,
        .shed_jerk = 0.0,  // the ceiling may be met at any thrust
    };
}

// Largest upward thrust that still lets the suit stop below max_altitude_m.
double SafetyLimiter::ceiling_thrust(const exosuit_suit_state &state, double dt_s) const noexcept {
    const double climb = without_lag(state).climb_m_s;
    return vehicle_.mass_kg * (vehicle_.gravity_m_s2 + ((stoppable_speed(ceiling_approach(state, dt_s)) - climb) / dt_s));
}

// Smallest upward thrust that keeps the sink rate within max_descent_rate_m_s and
// lands: meets min_altitude_m no faster than max_touchdown_speed_m_s with the
// thrust shed back to hover, so the suit never stops short of the floor and
// climbs away. The rate cap is lowered by the speed still gained while thrust
// lags and slews up to hover, so it holds instead of being overrun. Plans from the lowest
// thrust this tick can reach. `rate_binds` says which limit acted.
double SafetyLimiter::floor_thrust(const exosuit_suit_state &state, double dt_s, bool &rate_binds) const noexcept {
    const double m = vehicle_.mass_kg;
    const double g = vehicle_.gravity_m_s2;
    const double sink = -dot(state.velocity_mps, kUp);
    const Approach approach = floor_approach(state, dt_s);
    const double accel_down = approach.accel_now;
    const double now = reachable_thrust(-1.0, dt_s);
    const double to_hover_s = std::max(0.0, (m * g) - now) / slew_n_per_s();
    const double gained = std::max(accel_down, 0.0) * ((0.5 * to_hover_s) + thrust_lag_s());
    const double rate_cap = std::max(0.0, envelope_.max_descent_rate_m_s - gained);
    const double stoppable = safe_sink(state, approach, dt_s);
    rate_binds = rate_cap <= stoppable;
    return m * (g + ((sink - std::min(stoppable, rate_cap)) / dt_s));
}

// How the suit would approach min_altitude_m, planned from the lowest thrust
// this tick can reach: it may meet the floor at touchdown speed with the thrust
// shed back to hover.
Approach SafetyLimiter::floor_approach(const exosuit_suit_state &state, double dt_s) const noexcept {
    const double m = vehicle_.mass_kg;
    const double g = vehicle_.gravity_m_s2;
    const double now = reachable_thrust(-1.0, dt_s);
    const double counted = mask_ != 0U || landing_now_ ? std::min(brake_authority_n(), authority_.after_fault_n) : brake_authority_n();
    const double most = std::min(envelope_.max_thrust_n, counted);
    const double decel = envelope_.brake_authority_fraction * ((most / m) - g);
    const double sink = -dot(state.velocity_mps, kUp);
    return {
        .distance = dot(state.position_m, kUp) - envelope_.min_altitude_m - (std::max(sink, 0.0) * dt_s),
        .decel = decel,
        .hold_s = dt_s + thrust_lag_s(),
        .reaction_s = std::max(0.0, (m * (g + decel)) - now) / slew_n_per_s(),
        .accel_now = g - (held_lift(dt_s) / m),
        .end_speed = envelope_.max_touchdown_speed_m_s,
        .shed_jerk = slew_n_per_s() / m,
    };
}

// The most lift any one thruster is making: what the suit loses if that one dies.
double SafetyLimiter::greatest_slot_lift_n() const noexcept {
    double most = 0.0;
    for (std::size_t i = 0; i < kThrusterSlots; ++i) {
        const exosuit_thruster_setpoint &a = slot_setpoint(request_.actual, i);
        most = std::max(most, a.thrust_n * dot(a.direction, kUp));
    }
    return most;
}

// How the suit would approach the floor if its hardest-working thruster died now (step 5 Q-2): without that one's lift until
// the fault is noticed and the others' lag has passed, then slewing up to what the worst survivable fault leaves.
Approach SafetyLimiter::after_fault_approach(const exosuit_suit_state &state, double dt_s) const noexcept {
    const double m = vehicle_.mass_kg;
    const double g = vehicle_.gravity_m_s2;
    const double left = held_lift(dt_s) - greatest_slot_lift_n();
    const double most = std::min(envelope_.max_thrust_n, authority_.after_fault_n);
    Approach a = floor_approach(state, dt_s);
    a.decel = envelope_.brake_authority_fraction * ((most / m) - g);
    a.hold_s += envelope_.thruster_fault_window_s;
    a.reaction_s = std::max(0.0, (m * (g + a.decel)) - left) / slew_n_per_s();
    a.accel_now = g - (left / m);
    return a;
}

// Infinite while floor_barrier_single_fault_tolerant is off, before the first solve, or when no single fault is survivable.
bool SafetyLimiter::looks_one_fault_ahead() const noexcept {
    return mask_ == 0U && !landing_now_ && std::isfinite(authority_.after_fault_n);
}

// The room left before the floor barrier acts: negative exactly when the sink is over safe_sink().
double SafetyLimiter::floor_margin(const exosuit_suit_state &state, const Approach &approach, double dt_s) const noexcept {
    const double sink = -dot(state.velocity_mps, kUp);
    const double healthy = approach.distance - reach(approach, sink);
    if (sink <= envelope_.max_touchdown_speed_m_s || !looks_one_fault_ahead()) {
        return healthy;
    }
    const Approach after = after_fault_approach(state, dt_s);
    return std::min(healthy, after.distance - reach(after, sink));
}

// The fastest the suit may sink here. Until a thruster fails, also slow enough to land as well after losing any one
// (step 5 Q-2); touchdown speed is always allowed, or a suit with no lift to spare would never come down. After a fault,
// the lift floor_approach() counts on at the full brake_authority_fraction: never both. The ceiling needs none of this: gravity
// stops a climb.
double SafetyLimiter::safe_sink(const exosuit_suit_state &state, const Approach &approach, double dt_s) const noexcept {
    const double healthy = stoppable_speed(approach);
    if (!looks_one_fault_ahead()) {
        return healthy;
    }
    const double after = stoppable_speed(after_fault_approach(state, dt_s));
    return std::min(healthy, std::max(after, envelope_.max_touchdown_speed_m_s));
}

// The braking horizon toward the boundary the suit travels to, from the same
// approach the barrier clamps with: reach() is how far full braking carries it.
// When the barrier cannot brake toward that boundary (S4), the stop is the boundary itself and the margin is
// all the room left, lost.
void SafetyLimiter::horizon(const exosuit_suit_state &state, Tick &tick) const noexcept {
    const double climb = dot(state.velocity_mps, kUp);
    const double altitude = dot(state.position_m, kUp);
    if (!(climb > 0.0 ? ceiling_can_brake() : floor_can_brake())) {
        const bool up = climb > 0.0;
        tick.toward = up ? EXOSUIT_BARRIER_CEILING : EXOSUIT_BARRIER_FLOOR;
        tick.stopping_altitude_m = up ? envelope_.max_altitude_m : envelope_.min_altitude_m;
        tick.margin_m = -std::max(0.0, up ? envelope_.max_altitude_m - altitude : altitude - envelope_.min_altitude_m);
        return;
    }
    if (climb > 0.0) {
        const Approach approach = ceiling_approach(state, tick.dt_s);
        tick.margin_m = approach.distance - reach(approach, std::max(0.0, without_lag(state).climb_m_s));
        tick.stopping_altitude_m = envelope_.max_altitude_m - tick.margin_m;
        tick.toward = EXOSUIT_BARRIER_CEILING;
        return;
    }
    tick.margin_m = floor_margin(state, floor_approach(state, tick.dt_s), tick.dt_s);
    tick.stopping_altitude_m = envelope_.min_altitude_m + tick.margin_m;
    tick.toward = EXOSUIT_BARRIER_FLOOR;
}

// The least thrust that holds the moment reserve (S4): under it the suit cannot turn itself on every axis.
double SafetyLimiter::reserve_lift_n() const noexcept { return std::max(envelope_.min_thrust_n, authority_.lower_n); }

// The least lift this tick may ask for. In the air, the reserve's, from this tick's authority (its fault mask), never
// over A_v: below it the attitude loop has no torque to hold the body with (step4 §5.3: a coast at 40-110 N let
// lagged yaw drift 0.48 rad/s). On the floor, in ground idle and landing now (descent before attitude: the reserve
// may be over the weight) only engine idle.
double SafetyLimiter::lift_floor_n(const exosuit_suit_state &state) const noexcept {
    const bool idle_allowed = on_floor(state) || lying_ || wow_engaged_ || landing_now_ || !authority_.known;
    const double most = std::max(envelope_.min_thrust_n, authority_.vertical_n);
    return idle_allowed ? envelope_.min_thrust_n : std::min(reserve_lift_n(), most);
}

// Magnitude and tilt, with lift first: the vertical part is kept (within the
// magnitude, and at least `least_up_n`) and the horizontal part shrinks to fit the tilt cone.
Vec3 SafetyLimiter::fit_envelope(Vec3 thrust, double least_up_n, Tick &tick) const noexcept {
    const double asked = dot(thrust, kUp);
    const double up = std::clamp(asked, std::min(least_up_n, envelope_.max_thrust_n), envelope_.max_thrust_n);
    if (up > asked) {
        mark(tick, least_up_n > 0.0 ? EXOSUIT_LIMIT_MIN_THRUST : EXOSUIT_LIMIT_TILT);
    } else if (up < asked) {
        mark(tick, EXOSUIT_LIMIT_MAX_THRUST);
    }
    Vec3 side = horizontal(thrust);
    const double by_tilt = up * std::tan(envelope_.max_tilt_rad);
    const double by_size = std::sqrt((envelope_.max_thrust_n * envelope_.max_thrust_n) - (up * up));
    const double side_max = std::min(by_tilt, by_size);
    if (const double side_len = norm(side); side_len > side_max) {
        mark(tick, by_tilt <= by_size ? EXOSUIT_LIMIT_TILT : EXOSUIT_LIMIT_MAX_THRUST);
        side = side * (side_max / side_len);
    }
    const Vec3 fitted = side + (kUp * up);
    if (const double size = norm(fitted); size < envelope_.min_thrust_n) {
        mark(tick, EXOSUIT_LIMIT_MIN_THRUST);
        return size > 0.0 ? fitted * (envelope_.min_thrust_n / size) : kUp * envelope_.min_thrust_n;
    }
    return fitted;
}

Vec3 SafetyLimiter::limit_slew(Vec3 thrust, Tick &tick) const noexcept {
    const Vec3 from = slew_anchor();
    const Vec3 step = thrust - from;
    const double step_len = norm(step);
    const double step_max = slew_n_per_s() * tick.dt_s;
    if (step_len <= step_max) {
        return thrust;
    }
    mark(tick, EXOSUIT_LIMIT_SLEW);
    return from + (step * (step_max / step_len));
}

// Where the force asked for slews from. A point mass makes what it is asked, so its last output. LIVE, the last force
// asked: the allocator puts torque first, so its setpoints can jump away from that force for a tick, and slewing on
// from them carried the jump along. Inverted, that turned the desired attitude from side to side every tick; at a
// touchdown it held 400 N too much and bounced the suit (docs/specs/step4_lag_aware_landing.md L-5).
Vec3 SafetyLimiter::slew_anchor() const noexcept {
    return geometry_ == EXOSUIT_THRUSTER_GEOMETRY_POINT_MASS ? output_ : asked_;
}

exosuit_safety_status SafetyLimiter::finish(const Tick &tick) const noexcept {
    exosuit_verdict verdict = EXOSUIT_VERDICT_PASSED;
    if (mode_ == EXOSUIT_MODE_STOPPED) {
        verdict = EXOSUIT_VERDICT_STOPPED;
    } else if (mode_ == EXOSUIT_MODE_FAILSAFE || mode_ == EXOSUIT_MODE_FAILSAFE_LATCHED) {
        verdict = EXOSUIT_VERDICT_FAILSAFE;
    } else if (tick.rejected) {
        verdict = EXOSUIT_VERDICT_REJECTED;
    } else if ((tick.limits & kShapingLimits) != 0) {
        verdict = EXOSUIT_VERDICT_LIMITED;
    }
    return {.thrust_n = output_, .verdict = verdict, .limits_hit_mask = tick.limits,
            .command_sequence = command_.sequence, .mode = mode_, .braking_toward = tick.toward,
            .stopping_altitude_m = tick.stopping_altitude_m, .braking_margin_m = tick.margin_m,
            .clamped_thrust_delta_n = tick.asked ? stable_norm(tick.asked_n - output_) : 0.0,
            .applied = applied_, .torque_nm = realized_torque(), .thruster_fault_mask = mask_,
            .vertical_authority_n = brake_authority_n(), .authority_deadband_used_nm = authority_.deadband_used_nm,
            .thruster_residual_n = tick.residual_n,};
}

// The net slew the barrier plans with and the output follows: the envelope's, or the healthy thrusters' sum
// if that is less (multi_thruster_flight.md §6).
double SafetyLimiter::slew_n_per_s() const noexcept {
    double healthy = 0.0;
    for (std::size_t i = 0; i < kThrusterSlots; ++i) {
        healthy += masked(i) ? 0.0 : slot_state(armed_, i).max_thrust_slew_n_per_s;
    }
    return std::min(envelope_.max_thrust_slew_n_per_s, healthy);
}

// What the barrier plans with: A_v while flying, U_0 while landing now (§4).
double SafetyLimiter::brake_authority_n() const noexcept {
    return landing_now_ ? authority_.zero_torque_n : authority_.vertical_n;
}

bool SafetyLimiter::floor_can_brake() const noexcept {
    const double most = std::min(envelope_.max_thrust_n, brake_authority_n());
    return slew_n_per_s() > 0.0 && (most / vehicle_.mass_kg) > vehicle_.gravity_m_s2;
}

bool SafetyLimiter::ceiling_can_brake() const noexcept {
    const double least = reserve_lift_n();
    return slew_n_per_s() > 0.0 && (least / vehicle_.mass_kg) < vehicle_.gravity_m_s2;
}

void SafetyLimiter::request_estop() noexcept { estop_requested_.store(true, std::memory_order_release); }

bool SafetyLimiter::reset_estop(const exosuit_suit_state &state) noexcept {
    bool healthy = true;
    for (std::size_t i = 0; i < kThrusterSlots; ++i) {
        healthy = healthy && slot_state(state.thrusters, i).healthy;
    }
    const bool nominal = telemetry_valid(state) && state_physical(state) && healthy &&
                         state.battery_soc >= envelope_.min_battery_soc && state.max_temp_c <= envelope_.max_temp_c;
    // Fallen: only once someone has stood the suit up, or it would fire at whoever is lifting it.
    const bool lies_fallen = (latched_limits_ & bit(EXOSUIT_LIMIT_FALLEN)) != 0U && tilted_out(state);
    if (!nominal || lies_fallen || estop_requested_.load(std::memory_order_acquire)) {
        return false;
    }
    mode_ = EXOSUIT_MODE_NOMINAL;
    latched_limits_ = 0;
    have_command_ = false;  // follow the brain again only after it speaks
    mask_ = 0;              // the thrusters all report healthy again; one that lies is caught again
    off_band_ticks_ = {};
    holding_ = false;
    hold_k_ = 1.0;
    landing_now_ = false;
    authority_.after_fault_n = std::numeric_limits<double>::infinity();  // taken afresh, not risen from before the stop
    bands_known_ = false;   // the thrusters were not followed while stopped: start again from their readings
    clear_ground_idle();
    forget_fall();
    return true;
}

}  // namespace exosuit
