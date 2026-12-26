// attitude_test.cpp -- the SO(3) controller (docs/specs/step3_limiter_pipeline.md §5): the desired attitude,
// the geodesic error and its antipodal axis, lock 4's inertia shield, lock 5's body-frame rates, and the phase margin
// arming rule (§5a).
#include "allocator_fixture.hpp"
#include "check.hpp"
#include "fixture.hpp"

#include "exosuit/attitude.hpp"
#include "exosuit/envelope.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <limits>
#include <numbers>

using exosuit::Mat3;
using exosuit::Vec3;
using exosuit::test::check;

namespace {

constexpr double kTol = 1e-12;
constexpr double kPi = std::numbers::pi;

exosuit::AttitudeSettings settings() { return exosuit::attitude_settings(exosuit::test::flight_config()); }

// The rotation by `angle` about unit `axis`, as a quaternion.
exosuit_quaternion about(Vec3 axis, double angle) {
    const double s = std::sin(angle / 2.0);
    return {.w = std::cos(angle / 2.0), .x = axis.x * s, .y = axis.y * s, .z = axis.z * s};
}

Mat3 rot(Vec3 axis, double angle) { return exosuit::rotation_of(about(axis, angle)); }

bool near(Vec3 a, Vec3 b, double tol) { return exosuit::norm(a - b) <= tol; }

void desired_attitude_leans_and_faces() {
    const auto s = settings();
    const Mat3 up = exosuit::desired_attitude(exosuit::kUp * 980.0, 0.0, s);
    check(near(up.col[0], {.x = 1, .y = 0, .z = 0}, kTol) && near(up.col[1], exosuit::kUp, kTol), "vertical force, heading 0: identity");
    const Mat3 east = exosuit::desired_attitude(exosuit::kUp * 980.0, kPi / 2.0, s);
    check(near(east.col[2], {.x = 1, .y = 0, .z = 0}, kTol), "heading pi/2 faces +X");
    const double tilt = 0.4;
    const Mat3 lean = exosuit::desired_attitude({.x = 1000.0 * std::sin(tilt), .y = 1000.0 * std::cos(tilt), .z = 0}, 0.0, s);
    const double leaned = std::acos(exosuit::dot(lean.col[1], exosuit::kUp));
    check(std::abs(leaned - (s.lean_fraction * tilt)) < 1e-12 && lean.col[1].x > 0.0, "leans lean_fraction of the tilt, toward the force");
    const Mat3 none = exosuit::desired_attitude({.x = 0.1, .y = 0.2, .z = 0.0}, 0.0, s);
    check(near(none.col[1], exosuit::kUp, kTol), "a force under direction_epsilon_n: no lean");
}

// The geodesic error θ u, in the body frame, at every angle the branches meet or the decision named.
void error_is_angle_times_axis() {
    const auto s = settings();
    const Vec3 axis{.x = 0.6, .y = 0.0, .z = 0.8};
    const Mat3 rd = rot({.x = 0, .y = 1, .z = 0}, 0.7);
    for (const double angle : {1e-7, 0.3, kPi / 2.0, 3.09}) {
        const Vec3 e = exosuit::attitude_error(exosuit::compose(rd, rot(axis, angle)), rd, s);
        check(near(e, axis * angle, 1e-12 * std::max(1.0, angle)), "e = theta u in the body frame");
    }
    const Vec3 zero = exosuit::attitude_error(rd, rd, s);
    check(zero.x == 0.0 && zero.y == 0.0 && zero.z == 0.0, "exactly no error at the target");
}

// Each branch boundary: the series threshold, and where tr R_e crosses antipodal_trace.
void error_is_continuous_across_branches() {
    const auto s = settings();
    const Vec3 axis{.x = 0.48, .y = 0.6, .z = 0.64};
    for (const double edge : {s.log_series_angle_rad, std::acos(0.5 * (s.antipodal_trace - 1.0))}) {
        const double step = 1e-9 * edge;
        const Vec3 below = exosuit::attitude_error(rot(axis, edge - step), exosuit::kIdentity, s);
        const Vec3 above = exosuit::attitude_error(rot(axis, edge + step), exosuit::kIdentity, s);
        check(near(below, above, 1e-8 * edge) && near(above, axis * edge, 1e-8 * edge), "continuous at a branch edge");
    }
    // Inside the antipodal zone, short of π by more than the floor, the two ways round point opposite ways.
    const Vec3 one = exosuit::attitude_error(rot(axis, kPi - 0.01), exosuit::kIdentity, s);
    const Vec3 other = exosuit::attitude_error(rot(axis, -(kPi - 0.01)), exosuit::kIdentity, s);
    check(near(one, axis * (kPi - 0.01), 1e-9) && near(other, axis * -(kPi - 0.01), 1e-9), "signed along v near pi");
}

// The part of e the sign rule reads: body up if the axis has one, else body x, else body z.
double deciding_part(Vec3 axis, Vec3 e) {
    if (axis.y != 0.0) {
        return e.y;
    }
    return axis.x != 0.0 ? e.x : e.z;
}

// Exactly 180 degrees: e = π along the eigen-axis, its sign fixed (no sin θ dead zone, no kick).
void antipodal_error_is_pi_and_deterministic() {
    const auto s = settings();
    const std::array<Vec3, 4> axes{Vec3{.x = 0, .y = 1, .z = 0}, Vec3{.x = 0, .y = 0, .z = 1}, Vec3{.x = 1, .y = 0, .z = 0},
                                   Vec3{.x = 0.48, .y = 0.6, .z = 0.64},};
    for (const Vec3 &a : axes) {
        const Mat3 r = rot(a, kPi);
        const Vec3 e = exosuit::attitude_error(r, exosuit::kIdentity, s);
        const Vec3 again = exosuit::attitude_error(r, exosuit::kIdentity, s);
        check(std::abs(exosuit::norm(e) - kPi) < 1e-12, "exactly 180 degrees: |e| = pi");
        check(std::abs(std::abs(exosuit::dot(e, a)) - kPi) < 1e-9, "along the rotation's axis");
        check(deciding_part(a, e) > 0.0 && near(e, again, 0.0), "signed positive along body up (else x), the same every time");
    }
}

void inertia_shield_refuses_the_unphysical() {
    const auto s = settings();
    const Mat3 rest = exosuit::body_inertia(exosuit::test::rest_inertia(), exosuit::kIdentity);
    check(exosuit::inertia_physical(rest, s), "the built model's inertia passes");
    exosuit_inertia bad = exosuit::test::rest_inertia();
    bad.yy = std::numeric_limits<double>::quiet_NaN();
    check(!exosuit::inertia_physical(exosuit::body_inertia(bad, exosuit::kIdentity), s), "non-finite refused");
    bad = exosuit::test::rest_inertia();
    bad.xy = 30.0;
    check(!exosuit::inertia_physical(exosuit::body_inertia(bad, exosuit::kIdentity), s), "not positive definite refused");
    const exosuit_inertia rod{.xx = 1.0, .yy = 1.0, .zz = 10.0, .xy = 0.0, .xz = 0.0, .yz = 0.0};
    check(!exosuit::inertia_physical(exosuit::body_inertia(rod, exosuit::kIdentity), s), "a moment over the other two refused");
    const exosuit_inertia tiny{.xx = 0.3, .yy = 0.3, .zz = 0.3, .xy = 0.0, .xz = 0.0, .yz = 0.0};
    check(!exosuit::inertia_physical(exosuit::body_inertia(tiny, exosuit::kIdentity), s), "a pivot under the floor refused");
}

// Lock 5: pitched and rolled, at the target, the torque is R (J(-2 zeta wn w) + w x Jw) with w the body rates; read
// as world rates it would differ.
void body_rates_are_body_frame() {
    const auto s = settings();
    const Mat3 r = exosuit::compose(rot({.x = 1, .y = 0, .z = 0}, 0.5), rot({.x = 0, .y = 0, .z = 1}, 0.3));
    const Vec3 w{.x = 0.2, .y = -0.1, .z = 0.4};
    const Mat3 j = exosuit::body_inertia(exosuit::test::rest_inertia(), exosuit::kIdentity);
    const Vec3 got = exosuit::attitude_torque(r, r, w, j, exosuit::kZero, s);
    const Vec3 damping = exosuit::apply(j, w * (-2.0 * s.damping_ratio * s.natural_frequency_rad_s));
    const Vec3 body = damping + exosuit::cross(w, exosuit::apply(j, w));
    check(near(got, exosuit::apply(r, body), 1e-9), "torque from body-frame rates, returned in the world");
    const Vec3 w_as_world = exosuit::apply_t(r, w);
    const Vec3 wrong = exosuit::apply(r, exosuit::apply(j, w_as_world * (-2.0 * s.damping_ratio * s.natural_frequency_rad_s)) +
                                             exosuit::cross(w_as_world, exosuit::apply(j, w_as_world)));
    check(exosuit::norm(got - wrong) > 1.0, "the frame matters: world-read rates give another torque");
}

void phase_margin_and_arming() {
    const double margin = exosuit::phase_margin_deg(4.0, 0.9, 0.05, 0.01);
    check(margin > 48.0 && margin < 50.0, "about 49 degrees at the approved gains");
    check(exosuit::phase_margin_deg(4.0, 0.9, 0.2, 0.01) < margin, "more lag, less margin");
    exosuit_flight_control_config c = exosuit::test::flight_config();
    const exosuit_thrusters t = exosuit::test::thrusters();
    check(exosuit::check_flight_control(c, t, 0.01).message == EXOSUIT_FAULT_NONE, "the approved gains arm");
    c.attitude_natural_frequency_rad_s = 40.0;
    const auto fast = exosuit::check_flight_control(c, t, 0.01);
    check(fast.message == EXOSUIT_FAULT_FLIGHT_CONTROL &&
              fast.field == EXOSUIT_FLIGHT_CONTROL_CONFIG_ATTITUDE_NATURAL_FREQUENCY_RAD_S_FIELD,
          "40 rad/s behind a 0.05 s lag: margin too small, refused");
    c = exosuit::test::flight_config();
    c.attitude_damping_ratio = 0.5;
    check(exosuit::check_flight_control(c, t, 0.01).field == EXOSUIT_FLIGHT_CONTROL_CONFIG_ATTITUDE_DAMPING_RATIO_FIELD,
          "damping under the floor refused");
}

// Step 4c: the tilt is atan2(|up x F|, up . F), exact near upright. acos(up . F / |F|) read every sideways force
// under about 1e-5 N on 1000 N as no lean at all, and above it in steps of about 2e-8 rad.
void lean_is_exact_near_upright() {
    const auto s = settings();
    for (const double side : {1e-9, 1e-6, 1e-3}) {
        const Mat3 lean = exosuit::desired_attitude({.x = side, .y = 1000.0, .z = 0.0}, 0.0, s);
        const double want = std::sin(s.lean_fraction * std::atan2(side, 1000.0));
        check(std::abs(std::abs(lean.col[1].x) - want) <= 1e-12 * want, "near upright: the lean is exact");
    }
}

}  // namespace

int main() {
    desired_attitude_leans_and_faces();
    error_is_angle_times_axis();
    antipodal_error_is_pi_and_deterministic();
    error_is_continuous_across_branches();
    inertia_shield_refuses_the_unphysical();
    body_rates_are_body_frame();
    phase_margin_and_arming();
    lean_is_exact_near_upright();
    return exosuit::test::finish("attitude_test");
}
