// attitude.cpp -- see attitude.hpp.
#include "exosuit/attitude.hpp"

#include "exosuit/allocation_geometry.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <numbers>

namespace exosuit {
namespace {

// Fixed step counts keep the phase-margin search deterministic: the bracket doubles at most this
// often from ω_n (2^64 spans any physical crossover), and bisection halves it to rounding.
constexpr int kBracketSteps = 64;
constexpr int kBisections = 128;

[[nodiscard]] double entry(const Mat3 &m, std::size_t row, std::size_t column) noexcept {
    const Vec3 &c = m.col[column];
    const std::array<double, 3> parts{c.x, c.y, c.z};
    return parts[row];
}

// Rᵀ_d R: entry (i, j) is body axis i of the target against body axis j of the suit.
[[nodiscard]] Mat3 relative(const Mat3 &rd, const Mat3 &r) noexcept {
    Mat3 m;
    for (std::size_t j = 0; j < 3; ++j) {
        m.col[j] = apply_t(rd, r.col[j]);
    }
    return m;
}

// The LDLᵀ pivots of a symmetric matrix, each required to be at least `floor` and positive; false at the
// first that is not (so nothing ever divides by a pivot that failed).
[[nodiscard]] bool pivots_at_least(const Mat3 &a, double floor) noexcept {
    const auto ok = [floor](double d) noexcept { return d >= floor && d > 0.0; };
    const double d1 = entry(a, 0, 0);
    if (!ok(d1)) {
        return false;
    }
    const double l10 = entry(a, 1, 0) / d1;
    const double l20 = entry(a, 2, 0) / d1;
    const double d2 = entry(a, 1, 1) - (l10 * l10 * d1);
    if (!ok(d2)) {
        return false;
    }
    const double l21 = (entry(a, 2, 1) - (l20 * l10 * d1)) / d2;
    return ok(entry(a, 2, 2) - (l20 * l20 * d1) - (l21 * l21 * d2));
}

// The unit axis of a near-180-degree rotation m with cos θ = `cosine`: sym(m) - cos θ I = (1 - cos θ) u uᵀ, so its
// column with the largest diagonal entry is along u, exactly at any θ. Signed positive along body up (else body x,
// else body z; a part within kUnitTolerance is rounding, not a direction) so the same input gives the same axis.
[[nodiscard]] Vec3 antipodal_axis(const Mat3 &m, double cosine) noexcept {
    std::size_t best = 0;
    std::array<double, 3> diagonal{};
    for (std::size_t j = 0; j < 3; ++j) {
        diagonal[j] = entry(m, j, j) - cosine;
        best = diagonal[j] > diagonal[best] ? j : best;
    }
    Vec3 a{};
    std::array<double *, 3> parts{&a.x, &a.y, &a.z};
    for (std::size_t i = 0; i < 3; ++i) {
        const double sym = 0.5 * (entry(m, i, best) + entry(m, best, i));
        *parts[i] = sym - (i == best ? cosine : 0.0);
    }
    a = a * (1.0 / norm(a));
    double sign_of = a.z;
    for (const double part : {a.x, a.y}) {  // body up decides first, then body x, then body z
        sign_of = std::abs(part) > kUnitTolerance ? part : sign_of;
    }
    return sign_of < 0.0 ? a * -1.0 : a;
}

[[nodiscard]] double loop_gain(double wn, double zeta, double lag_s, double w) noexcept {
    const double numerator = std::hypot(wn * wn, 2.0 * zeta * wn * w);
    return numerator / (w * w * std::hypot(1.0, lag_s * w));
}

}  // namespace

Mat3 rotation_of(Quat q) noexcept {
    return {.col = {rotate(q, Vec3{.x = 1.0, .y = 0.0, .z = 0.0}), rotate(q, Vec3{.x = 0.0, .y = 1.0, .z = 0.0}),
                    rotate(q, Vec3{.x = 0.0, .y = 0.0, .z = 1.0}),},};
}

Vec3 apply(const Mat3 &m, Vec3 v) noexcept { return (m.col[0] * v.x) + (m.col[1] * v.y) + (m.col[2] * v.z); }

Vec3 apply_t(const Mat3 &m, Vec3 v) noexcept {
    return {.x = dot(m.col[0], v), .y = dot(m.col[1], v), .z = dot(m.col[2], v)};
}

Mat3 compose(const Mat3 &a, const Mat3 &b) noexcept {
    return {.col = {apply(a, b.col[0]), apply(a, b.col[1]), apply(a, b.col[2])}};
}

Mat3 transpose(const Mat3 &m) noexcept {
    return {.col = {apply_t(m, Vec3{.x = 1.0, .y = 0.0, .z = 0.0}), apply_t(m, Vec3{.x = 0.0, .y = 1.0, .z = 0.0}),
                    apply_t(m, Vec3{.x = 0.0, .y = 0.0, .z = 1.0}),},};
}

AttitudeSettings attitude_settings(const exosuit_flight_control_config &config) noexcept {
    return {.natural_frequency_rad_s = config.attitude_natural_frequency_rad_s,
            .damping_ratio = config.attitude_damping_ratio, .lean_fraction = config.attitude_lean_fraction,
            .antipodal_trace = config.attitude_antipodal_trace,
            .antipodal_error_floor = config.attitude_antipodal_error_floor,
            .log_series_angle_rad = config.attitude_log_series_angle_rad,
            .min_principal_inertia_kgm2 = config.attitude_min_principal_inertia_kgm2,
            .inertia_triangle_tolerance = config.attitude_inertia_triangle_tolerance,
            .direction_epsilon_n = config.direction_epsilon_n,};
}

Mat3 desired_attitude(Vec3 force, double heading_rad, const AttitudeSettings &s) noexcept {
    Vec3 body_up = kUp;
    const double size = norm(force);
    const Vec3 toward = cross(kUp, force * (size > 0.0 ? 1.0 / size : 0.0));
    const double across = norm(toward);
    if (size > s.direction_epsilon_n && across > 0.0) {
        const double tilt = std::atan2(across * size, dot(force, kUp));
        const double lean = s.lean_fraction * tilt;
        const Vec3 axis = toward * (1.0 / across);
        body_up = (kUp * std::cos(lean)) + (cross(axis, kUp) * std::sin(lean));
    }
    const Vec3 heading{.x = std::sin(heading_rad), .y = 0.0, .z = std::cos(heading_rad)};
    Vec3 forward = heading - (body_up * dot(heading, body_up));
    forward = forward * (1.0 / norm(forward));
    return {.col = {cross(body_up, forward), body_up, forward}};
}

Mat3 body_inertia(const exosuit_inertia &w, const Mat3 &r) noexcept {
    const Mat3 world{.col = {Vec3{.x = w.xx, .y = w.xy, .z = w.xz}, Vec3{.x = w.xy, .y = w.yy, .z = w.yz},
                             Vec3{.x = w.xz, .y = w.yz, .z = w.zz},},};
    return compose(transpose(r), compose(world, r));
}

bool inertia_physical(const Mat3 &body, const AttitudeSettings &s) noexcept {
    if (!(finite(body.col[0]) && finite(body.col[1]) && finite(body.col[2]))) {
        return false;
    }
    if (!pivots_at_least(body, s.min_principal_inertia_kgm2)) {
        return false;
    }
    const double trace = entry(body, 0, 0) + entry(body, 1, 1) + entry(body, 2, 2);
    const double shift = trace * (1.0 + s.inertia_triangle_tolerance);  // tr(J)(1 + tol) I - 2 J
    Mat3 triangle;
    for (std::size_t j = 0; j < 3; ++j) {
        const Vec3 unit_j = kIdentity.col[j];
        triangle.col[j] = (unit_j * shift) - (body.col[j] * 2.0);
    }
    return pivots_at_least(triangle, 0.0);
}

Vec3 attitude_error(const Mat3 &r, const Mat3 &rd, const AttitudeSettings &s) noexcept {
    const Mat3 m = relative(rd, r);
    const Vec3 v{.x = 0.5 * (entry(m, 2, 1) - entry(m, 1, 2)), .y = 0.5 * (entry(m, 0, 2) - entry(m, 2, 0)),
                 .z = 0.5 * (entry(m, 1, 0) - entry(m, 0, 1)),};
    const double trace = entry(m, 0, 0) + entry(m, 1, 1) + entry(m, 2, 2);
    const double sine = norm(v);
    const double cosine = std::clamp(0.5 * (trace - 1.0), -1.0, 1.0);
    const double angle = std::atan2(sine, cosine);
    if (trace < s.antipodal_trace) {
        // Near π, v/|v| is rounding: the eigen-axis is not. It takes v's sign while v has one, so the error
        // is continuous with the branch below; at π itself (v = 0) it keeps its fixed sign.
        const Vec3 axis = antipodal_axis(m, cosine);
        return axis * (sine >= s.antipodal_error_floor && dot(axis, v) < 0.0 ? -angle : angle);
    }
    if (angle < s.log_series_angle_rad) {
        const double square = angle * angle;
        return v * (1.0 + (square / 6.0) + (7.0 * square * square / 360.0));
    }
    return v * (angle / sine);
}

Vec3 attitude_torque(const Mat3 &r, const Mat3 &rd, Vec3 body_rates, const Mat3 &body_j, Vec3 feedforward,
                     const AttitudeSettings &s) noexcept {
    const double wn = s.natural_frequency_rad_s;
    const Vec3 e = attitude_error(r, rd, s);
    const Vec3 wanted = (e * -(wn * wn)) + (body_rates * (-2.0 * s.damping_ratio * wn));
    const Vec3 body = apply(body_j, wanted) + cross(body_rates, apply(body_j, body_rates)) + apply_t(r, feedforward);
    return apply(r, body);
}

double phase_margin_deg(double wn, double zeta, double lag_s, double delay_s) noexcept {
    double lo = wn;
    double hi = wn;
    for (int i = 0; i < kBracketSteps && loop_gain(wn, zeta, lag_s, hi) > 1.0; ++i) {
        lo = hi;
        hi *= 2.0;
    }
    for (int i = 0; i < kBracketSteps && loop_gain(wn, zeta, lag_s, lo) <= 1.0; ++i) {
        hi = lo;
        lo *= 0.5;
    }
    for (int i = 0; i < kBisections; ++i) {
        const double mid = 0.5 * (lo + hi);
        (loop_gain(wn, zeta, lag_s, mid) > 1.0 ? lo : hi) = mid;
    }
    const double w = 0.5 * (lo + hi);
    const double phase = std::atan(2.0 * zeta * w / wn) - std::atan(lag_s * w) - (w * delay_s);
    return phase * 180.0 / std::numbers::pi;
}

}  // namespace exosuit
