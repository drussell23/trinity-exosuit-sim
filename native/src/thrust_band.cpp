// thrust_band.cpp -- see thrust_band.hpp.
#include "exosuit/thrust_band.hpp"

#include "exosuit/allocation_geometry.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>

namespace exosuit {
namespace {

[[nodiscard]] Vec3 normalized(Vec3 v) noexcept { return v * (1.0 / norm(v)); }

// A reading as a size and a unit direction, with no overflow however large its finite entries are.
struct Reading {
    double scale;  // its largest entry
    Vec3 part;     // the reading over `scale`
};

[[nodiscard]] Reading reading_of(Vec3 v) noexcept {
    const double scale = std::max({std::abs(v.x), std::abs(v.y), std::abs(v.z)});
    if (scale == 0.0) {
        return {.scale = 0.0, .part = kZero};
    }
    return {.scale = scale, .part = {.x = v.x / scale, .y = v.y / scale, .z = v.z / scale}};
}

[[nodiscard]] double lagged(double from, double to, double tau_s, double dt_s) noexcept {
    return tau_s > 0.0 ? to + ((from - to) * std::exp(-dt_s / tau_s)) : to;
}

// `from` turned toward `to` (unit vectors) along the great circle, by at most `most_rad`.
[[nodiscard]] Vec3 turned_toward(Vec3 from, Vec3 to, double most_rad) noexcept {
    const double angle = std::acos(std::clamp(dot(from, to), -1.0, 1.0));
    const double s = std::sin(angle);
    if (angle <= most_rad || s < kUnitTolerance) {
        return to;
    }
    return normalized((from * (std::sin(angle - most_rad) / s)) + (to * (std::sin(most_rad) / s)));
}

// `v` under the shortest rotation that takes `from` onto `to` (unit vectors).
[[nodiscard]] Vec3 aligned(Vec3 v, Vec3 from, Vec3 to) noexcept {
    const Vec3 w = cross(from, to);
    const double c = 1.0 + dot(from, to);
    if (c < kUnitTolerance) {
        return to;  // turned right round: no shortest way, so the nozzle is taken as centred
    }
    return normalized(v + cross(w, v) + (cross(w, cross(w, v)) * (1.0 / c)));
}

// How far the nozzle may be from the band's once both have turned toward `goal` for a tick, by at most `reach_rad`. Until the
// band's arrives neither gains on the other; when it does, what it had to spare is what the real one catches up by.
[[nodiscard]] double aim_error_after(const ThrustBand &band, Vec3 goal, double reach_rad) noexcept {
    const double left_rad = std::atan2(norm(cross(band.direction, goal)), dot(band.direction, goal));
    return left_rad > reach_rad ? band.aim_error_rad : std::max(0.0, band.aim_error_rad + left_rad - reach_rad);
}

}  // namespace

ThrustBand seeded_band(const exosuit_thruster_state &t, Vec3 measured, double error_n) noexcept {
    const Reading r = reading_of(measured);
    const double length = norm(r.part);
    const double aim_rad = r.scale * length > error_n ? std::asin(error_n / (r.scale * length)) : t.cone_half_angle_rad;
    const auto pushing = [&t, aim_rad](double thrust_n, Vec3 direction) {
        const double made = std::clamp(thrust_n, 0.0, t.max_thrust_n);
        return ThrustBand{.direction = direction, .axis = t.neutral_axis, .least_n = made, .most_n = made,
                          .aim_error_rad = aim_rad,};
    };
    if (r.scale * length <= error_n) {
        return pushing(r.scale * dot(r.part, t.neutral_axis), t.neutral_axis);
    }
    const Vec3 pointing = r.part * (1.0 / length);
    const double along = dot(pointing, t.neutral_axis);
    const Vec3 across = pointing - (t.neutral_axis * along);
    const double side = norm(across);
    const double cosine = std::cos(t.cone_half_angle_rad);
    const double sine = std::sin(t.cone_half_angle_rad);
    if ((side * cosine) <= (along * sine)) {
        return pushing(r.scale * length, pointing);
    }
    const double share = (along * cosine) + (side * sine);  // of the reading, along the cone's nearest edge
    if (share <= 0.0) {
        return pushing(0.0, t.neutral_axis);
    }
    return pushing(r.scale * length * share, normalized((t.neutral_axis * cosine) + (across * (sine / side))));
}

ThrustBand advanced_band(const ThrustBand &band, const exosuit_thruster_state &t, const exosuit_thruster_setpoint &told,
                         double lag_tolerance, double dt_s) noexcept {
    const double quick_s = t.time_constant_s * (1.0 - lag_tolerance);
    const double slow_s = t.time_constant_s * (1.0 + lag_tolerance);
    const std::array<double, 4> corners{
        lagged(band.least_n, told.thrust_n, quick_s, dt_s), lagged(band.least_n, told.thrust_n, slow_s, dt_s),
        lagged(band.most_n, told.thrust_n, quick_s, dt_s), lagged(band.most_n, told.thrust_n, slow_s, dt_s),};
    const auto [least, most] = std::ranges::minmax(corners);
    const double reach_rad = t.gimbal_rate_rad_s * dt_s;
    return {.direction = t.time_constant_s > 0.0 ? turned_toward(band.direction, told.direction, reach_rad) : told.direction,
            .axis = band.axis, .least_n = least, .most_n = most,
            .aim_error_rad = t.time_constant_s > 0.0 ? aim_error_after(band, told.direction, reach_rad) : 0.0,};
}

ThrustBand carried_band(const ThrustBand &band, const Mat3 &turn, Vec3 axis) noexcept {
    ThrustBand out = band;
    out.direction = aligned(normalized(apply(turn, band.direction)), normalized(apply(turn, band.axis)), axis);
    out.axis = axis;
    return out;
}

exosuit_thruster_setpoint within_band(const ThrustBand &band, Vec3 measured) noexcept {
    const Reading r = reading_of(measured);
    return {.thrust_n = std::clamp(r.scale * dot(r.part, band.direction), band.least_n, band.most_n),
            .direction = band.direction,};
}

double band_residual_n(const ThrustBand &band, Vec3 measured) noexcept {
    const Reading r = reading_of(measured);
    const double along = dot(r.part, band.direction);
    const double across = norm(cross(r.part, band.direction));
    const double cosine = std::cos(band.aim_error_rad);
    const double sine = std::sin(band.aim_error_rad);
    const double beside = (across * cosine) - (along * sine);  // from the nearest direction the nozzle may point in
    const bool in_reach = beside <= 0.0 && along > 0.0;
    const double ahead_n = r.scale * (in_reach ? norm(r.part) : (along * cosine) + (across * sine));
    const double off_n = ahead_n - std::clamp(ahead_n, band.least_n, band.most_n);
    return std::min(std::hypot(in_reach ? 0.0 : r.scale * beside, off_n), std::numeric_limits<double>::max());
}

}  // namespace exosuit
