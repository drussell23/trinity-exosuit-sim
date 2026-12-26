// vec3.hpp -- arithmetic on the generated exosuit_vector3 / exosuit_quaternion structs.
// Everything is constexpr or inline, allocation-free and noexcept: it runs in the
// limiter's real-time path.
#ifndef EXOSUIT_VEC3_HPP
#define EXOSUIT_VEC3_HPP

#include "exosuit/protocol_v1.h"

#include <algorithm>
#include <cmath>

// Operators live beside the global C structs they act on, so lookup finds them
// from any namespace.
[[nodiscard]] constexpr exosuit_vector3 operator+(exosuit_vector3 a, exosuit_vector3 b) noexcept {
    return {.x = a.x + b.x, .y = a.y + b.y, .z = a.z + b.z};
}
[[nodiscard]] constexpr exosuit_vector3 operator-(exosuit_vector3 a, exosuit_vector3 b) noexcept {
    return {.x = a.x - b.x, .y = a.y - b.y, .z = a.z - b.z};
}
[[nodiscard]] constexpr exosuit_vector3 operator*(exosuit_vector3 a, double s) noexcept {
    return {.x = a.x * s, .y = a.y * s, .z = a.z * s};
}
namespace exosuit {

using Vec3 = exosuit_vector3;
using Quat = exosuit_quaternion;

// World frame of the protocol: Y is up (protocol/exosuit/v1/suit.proto).
inline constexpr Vec3 kUp{.x = 0.0, .y = 1.0, .z = 0.0};
inline constexpr Vec3 kZero{.x = 0.0, .y = 0.0, .z = 0.0};

[[nodiscard]] constexpr double dot(Vec3 a, Vec3 b) noexcept { return (a.x * b.x) + (a.y * b.y) + (a.z * b.z); }
[[nodiscard]] constexpr Vec3 cross(Vec3 a, Vec3 b) noexcept {
    return {.x = (a.y * b.z) - (a.z * b.y), .y = (a.z * b.x) - (a.x * b.z), .z = (a.x * b.y) - (a.y * b.x)};
}
[[nodiscard]] inline double norm(Vec3 a) noexcept { return std::sqrt(dot(a, a)); }
// The length without overflow in its squares: exact (to rounding) whenever the length itself is a
// finite double, so a huge but finite vector measures finite. For reported measurements; the
// clamps keep norm(), whose results they were proven with.
[[nodiscard]] inline double stable_norm(Vec3 a) noexcept {
    const double scale = std::max({std::abs(a.x), std::abs(a.y), std::abs(a.z)});
    if (scale == 0.0 || !std::isfinite(scale)) {
        return scale;  // zero stays zero; infinity or NaN passes through
    }
    const Vec3 unit = {.x = a.x / scale, .y = a.y / scale, .z = a.z / scale};
    return scale * std::sqrt(dot(unit, unit));
}

// The part of `a` perpendicular to the up axis.
[[nodiscard]] constexpr Vec3 horizontal(Vec3 a) noexcept { return a - (kUp * dot(a, kUp)); }

[[nodiscard]] inline bool finite(Vec3 a) noexcept {
    return std::isfinite(a.x) && std::isfinite(a.y) && std::isfinite(a.z);
}
[[nodiscard]] inline bool finite(Quat q) noexcept {
    return std::isfinite(q.w) && std::isfinite(q.x) && std::isfinite(q.y) && std::isfinite(q.z);
}
[[nodiscard]] inline double norm(Quat q) noexcept {
    return std::sqrt((q.w * q.w) + (q.x * q.x) + (q.y * q.y) + (q.z * q.z));
}

// Rotates `v` by the unit quaternion `q` (normalised here, so a quaternion within
// the envelope's norm tolerance rotates exactly).
[[nodiscard]] inline Vec3 rotate(Quat q, Vec3 v) noexcept {
    const double n = norm(q);
    const Vec3 axis{.x = q.x / n, .y = q.y / n, .z = q.z / n};
    const Vec3 t = cross(axis, v) * 2.0;
    return v + (t * (q.w / n)) + cross(axis, t);
}

}  // namespace exosuit

#endif  // EXOSUIT_VEC3_HPP
