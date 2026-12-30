// stance_fuzz.cpp -- arbitrary ticks against the standing balance's guarantees (docs/specs/standing_balance.md §4, §13.1): any bit
// pattern in any reading, mixed with ticks near a real stance, and a clock that stalls or runs backward. Whatever it reads:
//   - its command is finite, each ankle's angle within its travel and the trim within its limit;
//   - it is released only with contact, near the floor, slow, upright, not fallen and with the thrusters carrying little, whatever
//     the contact sensor says alone;
//   - released, no ankle is told more than its lock carries, and past the handover no more than its drive makes; locked, its trim is zero;
//   - a clock that has not passed its last reading repeats the last command;
//   - a second balance fed the same ticks gives the same commands.
// Any broken guarantee aborts, and libFuzzer keeps the input.
#include "byte_reader.hpp"

#include "../tests/fixture.hpp"
#include "../tests/workload.hpp"

#include "exosuit/allocation_geometry.hpp"
#include "exosuit/stance_balance.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <memory>
#include <numbers>
#include <span>

namespace {

using exosuit::fuzz::ByteReader;

constexpr double kSlack = 1e-9;
constexpr std::size_t kMostTicks = 256;

void require(bool held) {
    if (!held) {
        std::abort();
    }
}

std::unique_ptr<exosuit::StanceBalance> armed() {
    exosuit_envelope_fault fault{};
    auto balance = exosuit::StanceBalance::create({.envelope = exosuit::test::envelope(), .vehicle = exosuit::test::vehicle(),
                                                   .params = exosuit::test::stance_params(), .control_dt_s = exosuit::test::kControlDt},
                                                  fault);
    require(balance != nullptr);
    return balance;
}

// A lean of any size, any way: raw doubles alone hardly ever make a unit quaternion, and any other is refused before its tilt counts.
exosuit_quaternion any_lean(ByteReader &in) {
    const double half = 0.5 * std::numbers::pi * in.take<std::uint8_t>() / 255.0;
    const double way = 2.0 * std::numbers::pi * in.take<std::uint8_t>() / 255.0;
    return {.w = std::cos(half), .x = std::sin(half) * std::cos(way), .y = 0.0, .z = std::sin(half) * std::sin(way)};
}

// The readings the input picks, replaced by raw doubles. One boot is told a thrust; the other reports one, and may be masked.
void corrupt(ByteReader &in, exosuit::test::Standing &t) {
    const auto pick = in.take<std::uint8_t>();
    const auto raw = [&](unsigned bit, double &to) { to = ((pick >> bit) & 1U) != 0U ? in.take<double>() : to; };
    raw(0, t.state.position_m.y);
    raw(1, t.state.velocity_mps.y);
    raw(2, t.status.applied.boot_l.thrust_n);
    t.status.applied.boot_l.direction = exosuit::kUp;
    raw(3, t.stance.centre_of_mass_m.z);
    raw(4, t.stance.centre_velocity_mps.z);
    raw(5, t.stance.ankle_l.angle_rad);
    raw(6, t.stance.ankle_r.torque_nm);
    raw(7, t.state.attitude.x);
    const auto flags = in.take<std::uint8_t>();
    t.state.on_ground = (flags & 1U) == 0U;
    t.status.limits_hit_mask = (flags & 6U) == 6U ? std::uint64_t{1} << static_cast<unsigned>(EXOSUIT_LIMIT_FALLEN) : 0U;
    t.state.thrusters.boot_r.measured_thrust_n.y = (flags & 8U) != 0U ? in.take<double>() : 0.0;
    t.status.thruster_fault_mask = (flags & 16U) != 0U ? 2U : 0U;
    t.state.attitude = (flags & 32U) != 0U ? any_lean(in) : t.state.attitude;
}

// The weight's share on the thrusters, as corrupt() sets them.
double lift_share(const exosuit::test::Standing &t) {
    const double told = std::max(t.status.applied.boot_l.thrust_n, 0.0);
    const double reported = t.status.thruster_fault_mask != 0U ? 0.0 : std::max(t.state.thrusters.boot_r.measured_thrust_n.y, 0.0);
    return (told + reported) / exosuit::test::hover_n();
}

// How upright, from the attitude's own numbers: the cosine of its tilt.
double upright_cosine(const exosuit_quaternion &q) {
    const double n = std::hypot(std::hypot(q.w, q.x), std::hypot(q.y, q.z));
    return 1.0 - (2.0 * (((q.x / n) * (q.x / n)) + ((q.z / n) * (q.z / n))));
}

void check_released(const exosuit::test::Standing &t) {
    const auto e = exosuit::test::envelope();
    require(t.state.on_ground && t.status.limits_hit_mask == 0U);
    require(t.state.position_m.y - e.min_altitude_m <= e.wow_contact_gap_m);
    require(std::abs(t.state.velocity_mps.y) <= e.balance_relock_max_vz_m_s);
    require(upright_cosine(t.state.attitude) >= std::cos(e.max_tilt_rad) - kSlack);
    require(lift_share(t) <= e.balance_relock_thrust_share + kSlack);
}

// `released_ticks`: how many in a row, this one included.
void check_command(const exosuit_stance_command &out, std::size_t released_ticks) {
    const auto e = exosuit::test::envelope();
    const auto p = exosuit::test::stance_params();
    const bool handed_over = static_cast<double>(released_ticks) * exosuit::test::kControlDt >= e.balance_release_handover_s;
    const double most = handed_over ? p.max_torque_nm : p.max_lock_torque_nm;
    for (const exosuit_ankle_command &a : {out.ankle_l, out.ankle_r}) {
        require(std::isfinite(a.torque_nm) && std::abs(a.torque_nm) <= (out.released ? most + kSlack : 0.0));
        require(a.angle_rad >= p.min_angle_rad && a.angle_rad <= p.max_angle_rad);
    }
    require(std::isfinite(out.capture_point_m) && std::abs(out.trim_m) <= (out.released ? e.balance_trim_max_m : 0.0));
}

// Two balances fed the same ticks, and what the last accepted one said.
class Run {
  public:
    // Under 8 the clock stalls, under 16 it runs backward; from 128 up the readings go bad.
    void tick(ByteReader &in, std::size_t i) {
        const auto step = in.take<std::uint8_t>();
        if (step >= 16) {
            now_ += exosuit::test::kTickNs;
        } else if (step >= 8) {
            now_ -= exosuit::test::kTickNs;
        }
        exosuit::test::Standing t = exosuit::test::standing_tick(i);
        if (step >= 128) {
            corrupt(in, t);
        }
        const exosuit_stance_command out = balance_->step(t.state, t.status, t.stance, now_);
        require(exosuit::test::same_command(out, twin_->step(t.state, t.status, t.stance, now_)));
        if (now_ > latest_) {
            accepted(out, t);
        } else {
            require(exosuit::test::same_command(out, last_));
        }
    }

  private:
    void accepted(const exosuit_stance_command &out, const exosuit::test::Standing &t) {
        latest_ = now_;
        last_ = out;
        released_ticks_ = out.released ? released_ticks_ + 1 : 0;
        check_command(out, released_ticks_);
        if (out.released) {
            check_released(t);
        }
    }

    std::unique_ptr<exosuit::StanceBalance> balance_ = armed();
    std::unique_ptr<exosuit::StanceBalance> twin_ = armed();
    std::uint64_t now_ = kMostTicks * exosuit::test::kTickNs;  // room to run backward all the way
    std::uint64_t latest_ = 0;
    std::size_t released_ticks_ = 0;
    exosuit_stance_command last_{};
};

}  // namespace

extern "C" int LLVMFuzzerTestOneInput(const std::uint8_t *data, std::size_t size) {
    ByteReader in(std::span<const std::uint8_t>(data, size));
    Run run;
    for (std::size_t i = 0; !in.empty() && i < kMostTicks; ++i) {
        run.tick(in, i);
    }
    return 0;
}
