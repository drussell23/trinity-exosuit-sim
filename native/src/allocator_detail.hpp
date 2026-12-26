// allocator_detail.hpp -- the small helpers allocator.cpp (the stages) and authority.cpp (the authority LPs)
// share. Internal to native/src.
#ifndef EXOSUIT_ALLOCATOR_DETAIL_HPP
#define EXOSUIT_ALLOCATOR_DETAIL_HPP

#include "exosuit/allocation_geometry.hpp"
#include "exosuit/protocol_v1.h"
#include "exosuit/qp.hpp"
#include "exosuit/vec3.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>

namespace exosuit::detail {

inline constexpr Vec3 kBodyX{.x = 1.0, .y = 0.0, .z = 0.0};  // left: pitch axis
inline constexpr Vec3 kBodyY{.x = 0.0, .y = 1.0, .z = 0.0};  // up: yaw axis
inline constexpr Vec3 kBodyZ{.x = 0.0, .y = 0.0, .z = 1.0};  // forward: roll axis
inline constexpr std::array<Vec3, 3> kWorldAxes{kBodyX, kBodyY, kBodyZ};

[[nodiscard]] constexpr std::size_t at(std::size_t row, std::size_t col) noexcept { return (row * kMaxVars) + col; }

[[nodiscard]] constexpr std::uint64_t bit(std::uint64_t flag) noexcept { return std::uint64_t{1} << flag; }

[[nodiscard]] inline QpVector scaled(QpVector v, double s) noexcept {
    for (double &e : v) {
        e *= s;
    }
    return v;
}

// Zeroes the objective over the problem's variables.
inline void clear_objective(QpProblem &p) noexcept {
    for (std::size_t i = 0; i < p.vars; ++i) {
        p.gradient[i] = 0.0;
        for (std::size_t j = 0; j < p.vars; ++j) {
            p.hessian[at(i, j)] = 0.0;
        }
    }
}

// An empty problem over `vars` variables (rows are overwritten as added).
inline void reset(QpProblem &p, std::size_t vars) noexcept {
    p.vars = vars;
    p.equalities = 0;
    p.inequalities = 0;
    clear_objective(p);
}

[[nodiscard]] inline double max_abs(Vec3 v) noexcept { return std::max({std::abs(v.x), std::abs(v.y), std::abs(v.z)}); }

// The ratings the authority LPs read (and authority_valid checks), exactly equal.
[[nodiscard]] inline bool same_ratings(const exosuit_thruster_state &a, const exosuit_thruster_state &b) noexcept {
    return a.cone_half_angle_rad == b.cone_half_angle_rad && a.max_thrust_n == b.max_thrust_n &&
           a.min_thrust_n == b.min_thrust_n && a.max_thrust_slew_n_per_s == b.max_thrust_slew_n_per_s &&
           a.gimbal_rate_rad_s == b.gimbal_rate_rad_s && a.time_constant_s == b.time_constant_s;
}

[[nodiscard]] inline bool same_quat(const exosuit_quaternion &a, const exosuit_quaternion &b) noexcept {
    return a.w == b.w && a.x == b.x && a.y == b.y && a.z == b.z;
}

}  // namespace exosuit::detail

#endif  // EXOSUIT_ALLOCATOR_DETAIL_HPP
