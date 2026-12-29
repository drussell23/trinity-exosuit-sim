// thrust_band_test.cpp -- what a thruster may be making (docs/specs/step5_thruster_faults.md P-1, locks 1 and 2): the band
// holds every lag within the tolerance, its nozzle moves as the simulated one does, and no reading takes it anywhere the
// thruster could not be.
#include "allocator_fixture.hpp"
#include "check.hpp"
#include "fixture.hpp"

#include "exosuit/allocation_geometry.hpp"
#include "exosuit/attitude.hpp"
#include "exosuit/thrust_band.hpp"
#include "exosuit/vec3.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <limits>
#include <numbers>
#include <string_view>

using exosuit::ThrustBand;
using exosuit::Vec3;
using exosuit::kUp;
using exosuit::kZero;
using exosuit::test::check;

namespace {

constexpr double kDt = exosuit::test::kControlDt;
constexpr double kErrorN = 60.0;

exosuit_thruster_state boot() { return exosuit::slot_state(exosuit::test::thrusters(), 0); }

Vec3 leaning(double angle_rad) { return {.x = std::sin(angle_rad), .y = std::cos(angle_rad), .z = 0.0}; }

double angle(Vec3 a, Vec3 b) { return std::acos(std::clamp(exosuit::dot(a, b), -1.0, 1.0)); }

ThrustBand at(double thrust_n, Vec3 direction) {
    return {.direction = direction, .axis = kUp, .least_n = thrust_n, .most_n = thrust_n, .aim_error_rad = 0.0};
}

// Setpoints that reverse at every phase of the lag, for thrusters with lags all over the tolerance: none ever leaves the
// band, the band never turns inside out, and each of its ends is one a thruster in tolerance could really reach.
void every_lag_in_tolerance_stays_in_the_band() {
    const exosuit_thruster_state t = boot();
    constexpr double tolerance = 0.5;
    std::array<double, 11> made{};
    ThrustBand band = at(0.0, kUp);
    double widest = 0.0;
    for (int tick = 0; tick < 2000; ++tick) {
        const double told = (tick / (1 + (tick % 7))) % 2 == 0 ? 700.0 : 30.0;
        band = exosuit::advanced_band(band, t, {.thrust_n = told, .direction = kUp}, tolerance, kDt);
        for (std::size_t k = 0; k < made.size(); ++k) {
            const double tau = t.time_constant_s * (1.0 - tolerance + (0.1 * static_cast<double>(k)));
            made[k] = told + ((made[k] - told) * std::exp(-kDt / tau));
            check(made[k] >= band.least_n - 1e-9 && made[k] <= band.most_n + 1e-9, "a lag in tolerance is in the band");
        }
        widest = std::max(widest, band.most_n - band.least_n);
        check(band.least_n <= band.most_n && band.least_n >= 0.0 && band.most_n <= t.max_thrust_n, "the band is one");
    }
    check(widest > 50.0, "a reversing setpoint opens the band");
    for (int tick = 0; tick < 200; ++tick) {
        band = exosuit::advanced_band(band, t, {.thrust_n = 400.0, .direction = kUp}, tolerance, kDt);
    }
    check(band.most_n - band.least_n < 1e-6 && std::abs(band.most_n - 400.0) < 1e-6, "a steady setpoint closes it");
}

// Lock 2's four corners: which end and which lag bound the band depends on where the setpoint lies, so a ramp turned round
// halfway (or a setpoint inside the band) must still take the least and the most of all four.
void the_band_takes_the_right_corners() {
    const exosuit_thruster_state t = boot();
    const double quick = std::exp(-kDt / (t.time_constant_s * 0.5));
    const double slow = std::exp(-kDt / (t.time_constant_s * 1.5));
    ThrustBand mid_ramp = at(0.0, kUp);
    mid_ramp.least_n = 200.0;
    mid_ramp.most_n = 400.0;
    const auto next = [&](double told) { return exosuit::advanced_band(mid_ramp, t, {.thrust_n = told, .direction = kUp}, 0.5, kDt); };
    const auto near = [](double a, double b) { return std::abs(a - b) < 1e-9; };
    const ThrustBand up = next(600.0);
    check(near(up.least_n, 600.0 - (400.0 * slow)) && near(up.most_n, 600.0 - (200.0 * quick)), "rising: slowest low, quickest high");
    const ThrustBand down = next(50.0);
    check(near(down.least_n, 50.0 + (150.0 * quick)) && near(down.most_n, 50.0 + (350.0 * slow)), "turned round: the other two");
    const ThrustBand inside = next(300.0);
    check(near(inside.least_n, 300.0 - (100.0 * slow)) && near(inside.most_n, 300.0 + (100.0 * slow)), "inside: the slow lag both ways");
}

void no_tolerance_is_the_exact_lag() {
    const exosuit_thruster_state t = boot();
    const ThrustBand b = exosuit::advanced_band(at(100.0, kUp), t, {.thrust_n = 400.0, .direction = kUp}, 0.0, kDt);
    const double exact = 400.0 + ((100.0 - 400.0) * std::exp(-kDt / t.time_constant_s));
    check(b.least_n == exact && b.most_n == exact, "one lag: one thrust, to the bit");
}

void a_thruster_with_no_lag_makes_its_setpoint() {
    exosuit_thruster_state t = boot();
    t.time_constant_s = 0.0;
    const ThrustBand b = exosuit::advanced_band(at(100.0, kUp), t, {.thrust_n = 400.0, .direction = leaning(0.2)}, 0.5, kDt);
    check(b.least_n == 400.0 && b.most_n == 400.0 && b.direction.x == std::sin(0.2), "no lag: made at once");
}

void the_nozzle_turns_at_its_gimbals_rate() {
    const exosuit_thruster_state t = boot();
    ThrustBand b = at(300.0, kUp);
    const double step = t.gimbal_rate_rad_s * kDt;
    b = exosuit::advanced_band(b, t, {.thrust_n = 300.0, .direction = leaning(2.5 * step)}, 0.5, kDt);
    check(std::abs(angle(b.direction, kUp) - step) < 1e-9, "one tick: one step of the gimbal");
    b = exosuit::advanced_band(b, t, {.thrust_n = 300.0, .direction = leaning(2.5 * step)}, 0.5, kDt);
    b = exosuit::advanced_band(b, t, {.thrust_n = 300.0, .direction = leaning(2.5 * step)}, 0.5, kDt);
    check(b.direction.x == leaning(2.5 * step).x, "and there on the third, exactly");
}

// The segment turns more than the torso (a swinging arm): the nozzle keeps its angle to the segment's axis.
void the_nozzle_rides_its_segment() {
    const ThrustBand b = at(300.0, leaning(0.15));
    const Vec3 torso_up = leaning(0.05);
    const exosuit::Mat3 turn{.col = {Vec3{.x = std::cos(0.05), .y = -std::sin(0.05), .z = 0.0}, torso_up,
                                     Vec3{.x = 0.0, .y = 0.0, .z = 1.0},},};
    const Vec3 axis = leaning(0.35);
    const ThrustBand moved = exosuit::carried_band(b, turn, axis);
    check(std::abs(angle(moved.direction, axis) - 0.15) < 1e-9 && std::abs(angle(moved.direction, kUp) - 0.5) < 1e-9,
          "carried with the segment, its angle kept");
    check(moved.least_n == 300.0 && moved.most_n == 300.0 && moved.axis.x == axis.x, "its thrust untouched");
    const ThrustBand over = exosuit::carried_band(b, exosuit::kIdentity, kUp * -1.0);
    check(over.direction.y == -1.0, "an axis turned right round: the nozzle taken as centred");
}

void a_first_reading_seeds_the_nearest_thrust() {
    const exosuit_thruster_state t = boot();
    const double cone = t.cone_half_angle_rad;
    const auto seed = [&t](Vec3 m) { return exosuit::seeded_band(t, m, kErrorN); };
    const ThrustBand inside = seed(leaning(0.1) * 300.0);
    check(std::abs(inside.least_n - 300.0) < 1e-9 && std::abs(angle(inside.direction, kUp) - 0.1) < 1e-9, "inside: as read");
    const ThrustBand beside = seed(leaning(cone + 0.1) * 300.0);
    check(std::abs(angle(beside.direction, kUp) - cone) < 1e-9 && std::abs(beside.most_n - (300.0 * std::cos(0.1))) < 1e-9,
          "beside the cone: its nearest point");
    check(seed(kUp * 900.0).most_n == t.max_thrust_n, "over the rating: the rating");
    check(seed(kUp * -8.0).most_n == 0.0 && seed(kUp * -8.0).direction.y == 1.0, "noise backwards: nothing, along the axis");
    const ThrustBand faint = seed(leaning(0.1) * 50.0);
    check(std::abs(faint.most_n - (50.0 * std::cos(0.1))) < 1e-9 && faint.direction.y == 1.0,
          "within the sensor's error: its thrust, but the nozzle centred");
    check(seed(kUp * -300.0).most_n == 0.0 && seed(kZero).most_n == 0.0, "backwards or nothing: no thrust");
    const ThrustBand huge = seed(kUp * std::numeric_limits<double>::max());
    check(huge.most_n == t.max_thrust_n && huge.direction.y == 1.0, "a huge finite reading: the rating, no overflow");
}

void a_reading_is_taken_inside_the_band() {
    ThrustBand b = at(0.0, leaning(0.1));
    b.least_n = 380.0;
    b.most_n = 420.0;
    const auto taken = [&b](Vec3 m) { return exosuit::within_band(b, m); };
    check(std::abs(taken(b.direction * 400.0).thrust_n - 400.0) < 1e-9, "inside: its length along the nozzle");
    check(taken(kZero).thrust_n == 380.0 && taken(kUp * 900.0).thrust_n == 420.0, "outside: the nearest end");
    check(taken(Vec3{.x = 5.0, .y = -8.0, .z = 3.0}).direction.x == b.direction.x, "its direction never the sensor's");
    const double most = std::numeric_limits<double>::max();
    const double odd = taken({.x = most, .y = -most, .z = most}).thrust_n;
    check(odd >= 380.0 && odd <= 420.0, "huge finite entries: still a thrust in the band, not NaN");
}

void the_residual_is_the_distance_to_the_band() {
    ThrustBand b = at(0.0, kUp);
    b.least_n = 380.0;
    b.most_n = 420.0;
    const auto off = [&b](Vec3 m) { return exosuit::band_residual_n(b, m); };
    check(off(kUp * 400.0) == 0.0 && off(kUp * 380.0) == 0.0, "in the band: nothing");
    check(off(kZero) == 380.0 && off(kUp * 500.0) == 80.0, "past an end: from that end");
    check(off({.x = 30.0, .y = 400.0, .z = -40.0}) == 50.0, "beside it: across");
    check(std::abs(off({.x = 30.0, .y = 460.0, .z = 0.0}) - 50.0) < 1e-12, "past a corner: both");
    const double most = std::numeric_limits<double>::max();
    check(std::isfinite(off({.x = most, .y = -most, .z = most})) && off({.x = most, .y = -most, .z = most}) > 1e300,
          "a huge finite reading: huge, finite, not NaN");
}

// A healthy thruster as the simulator makes one (actuators.py): its own lag, its gimbal at its rate, 1 ms at a time.
struct Healthy {
    double thrust = 0.0;
    double lean = 0.0;
};

Healthy stepped(Healthy h, const exosuit_thruster_state &t, double lag_scale, Healthy told) {
    constexpr int substeps = 10;
    const double dt = kDt / substeps;
    for (int k = 0; k < substeps; ++k) {
        h.thrust = told.thrust + ((h.thrust - told.thrust) * std::exp(-dt / (t.time_constant_s * lag_scale)));
        h.lean += std::clamp(told.lean - h.lean, -t.gimbal_rate_rad_s * dt, t.gimbal_rate_rad_s * dt);
    }
    return h;
}

// Seeded Gaussian noise (splitmix64 and Box-Muller): the same draws from every standard library.
double uniform(std::uint64_t &seed) {
    seed += 0x9E3779B97F4A7C15U;
    std::uint64_t z = seed;
    z = (z ^ (z >> 30U)) * 0xBF58476D1CE4E5B9U;
    z = (z ^ (z >> 27U)) * 0x94D049BB133111EBU;
    return (static_cast<double>((z ^ (z >> 31U)) >> 11U) + 0.5) * 0x1p-53;
}

double gaussian(std::uint64_t &seed, double sigma) {
    const double size = std::sqrt(-2.0 * std::log(uniform(seed)));
    return sigma * size * std::cos(2.0 * std::numbers::pi * uniform(seed));
}

struct Orders {
    std::string_view name;
    double low_n;
    double high_n;
    bool swings;     // the nozzle, edge of the cone to edge...
    bool about_x;    // ...in the plane of z, not x
};

Vec3 pointing(const Orders &o, double lean) {
    return o.about_x ? Vec3{.x = 0.0, .y = std::cos(lean), .z = std::sin(lean)} : leaning(lean);
}

// The largest residual a healthy thruster shows over 1,000 ticks of `o`, its orders reversed as soon as they are met.
double worst_residual(const Orders &o, double lag_scale, double noise_n) {
    const exosuit_thruster_state t = boot();
    const double edge = o.swings ? t.cone_half_angle_rad : 0.0;
    const int half = o.swings ? static_cast<int>(std::ceil(2.0 * edge / (t.gimbal_rate_rad_s * kDt))) : 12;
    Healthy real{.thrust = o.low_n, .lean = 0.0};
    ThrustBand band = at(o.low_n, kUp);
    std::uint64_t seed = 20261226U;
    double worst = 0.0;
    for (int tick = 0; tick < 1000; ++tick) {
        const bool up = (tick / half) % 2 == 0;
        const Healthy told{.thrust = up ? o.high_n : o.low_n, .lean = up ? edge : -edge};
        real = stepped(real, t, lag_scale, told);
        band = exosuit::advanced_band(band, t, {.thrust_n = told.thrust, .direction = pointing(o, told.lean)}, 0.5, kDt);
        const Vec3 noise{.x = gaussian(seed, noise_n), .y = gaussian(seed, noise_n), .z = gaussian(seed, noise_n)};
        worst = std::max(worst, exosuit::band_residual_n(band, (pointing(o, real.lean) * real.thrust) + noise));
    }
    return worst;
}

// A healthy thruster started (or reset) with its nozzle leaning anywhere, making too little to read it by, and at once told to
// push hard the other way, or to chase a turning setpoint: its nozzle is always within the band's aim error, that error
// closes, and it is never accused.
void a_nozzle_that_starts_anywhere_is_allowed_for() {
    const exosuit_thruster_state t = boot();
    const double cone = t.cone_half_angle_rad;
    double worst = 0.0;
    for (const double start : {-1.0, -0.5, 0.0, 1.0}) {
        for (const double swing_hz : {0.0, 0.5, 2.0}) {
            Healthy real{.thrust = 5.0, .lean = start * cone};
            ThrustBand band = exosuit::seeded_band(t, leaning(real.lean) * real.thrust, kErrorN);
            check(band.aim_error_rad == cone && band.direction.y == 1.0, "unread: centred, anywhere in the cone");
            for (int tick = 0; tick < 100; ++tick) {
                const Healthy told{.thrust = t.max_thrust_n, .lean = cone * std::cos(2.0 * std::numbers::pi * swing_hz * kDt * tick)};
                real = stepped(real, t, 0.5, told);
                band = exosuit::advanced_band(band, t, {.thrust_n = told.thrust, .direction = leaning(told.lean)}, 0.5, kDt);
                check(angle(band.direction, leaning(real.lean)) <= band.aim_error_rad + 1e-7, "within the aim error");
                worst = std::max(worst, exosuit::band_residual_n(band, leaning(real.lean) * real.thrust));
            }
            check(band.aim_error_rad == 0.0, "known again within a second");
        }
    }
    check(worst < 1.0, "nothing to accuse it of: only the first reading's length, taken along the axis, is a little off");
}

void a_first_reading_aims_as_well_as_it_can() {
    const exosuit_thruster_state t = boot();
    const ThrustBand read = exosuit::seeded_band(t, leaning(0.1) * 300.0, kErrorN);
    check(std::abs(read.aim_error_rad - std::asin(kErrorN / 300.0)) < 1e-12, "300 N, 60 N of error: 0.2 rad either way");
    ThrustBand b = at(300.0, kUp);
    b.aim_error_rad = 0.1;
    check(exosuit::band_residual_n(b, leaning(0.1) * 300.0) < 1e-9, "as far off as it may be: nothing");
    check(std::abs(exosuit::band_residual_n(b, leaning(0.3) * 300.0) - (300.0 * std::sin(0.2))) < 60.0 * 0.05, "further: from there");
    check(std::abs(exosuit::band_residual_n(b, kUp * -100.0) - std::hypot(100.0 * std::sin(0.1), 300.0 + (100.0 * std::cos(0.1)))) < 1e-9,
          "backwards: all of it");
    check(exosuit::band_residual_n(b, kZero) == 300.0, "a dead thruster is no nearer for it");
}

// multi_thruster_flight.md §7, no false faults: not one tick of these is over the limit, let alone a window of them.
void a_healthy_thruster_is_never_accused() {
    const std::array<Orders, 5> cases{
        Orders{.name = "swings about z, 750 N", .low_n = 750.0, .high_n = 750.0, .swings = true, .about_x = false},
        Orders{.name = "swings about x, 750 N", .low_n = 750.0, .high_n = 750.0, .swings = true, .about_x = true},
        Orders{.name = "swings about z, 50 N", .low_n = 50.0, .high_n = 50.0, .swings = true, .about_x = false},
        Orders{.name = "swings about x, 50 N", .low_n = 50.0, .high_n = 50.0, .swings = true, .about_x = true},
        Orders{.name = "full-range thrust steps", .low_n = 0.0, .high_n = boot().max_thrust_n, .swings = false, .about_x = false},};
    for (const Orders &o : cases) {
        for (const double noise_n : {0.0, 0.5, 5.0}) {
            double worst = 0.0;
            for (const double lag_scale : {0.5, 0.75, 1.0, 1.25, 1.5}) {
                worst = std::max(worst, worst_residual(o, lag_scale, noise_n));
            }
            std::cerr << o.name << ", noise " << noise_n << " N: peak residual " << worst << " N of " << kErrorN << '\n';
            check(worst < kErrorN, "a healthy thruster stays within the limit");
        }
    }
}

}  // namespace

int main() {
    every_lag_in_tolerance_stays_in_the_band();
    the_band_takes_the_right_corners();
    no_tolerance_is_the_exact_lag();
    a_thruster_with_no_lag_makes_its_setpoint();
    the_nozzle_turns_at_its_gimbals_rate();
    the_nozzle_rides_its_segment();
    a_first_reading_seeds_the_nearest_thrust();
    a_reading_is_taken_inside_the_band();
    the_residual_is_the_distance_to_the_band();
    a_healthy_thruster_is_never_accused();
    a_nozzle_that_starts_anywhere_is_allowed_for();
    a_first_reading_aims_as_well_as_it_can();
    return exosuit::test::finish("thrust_band_test");
}
