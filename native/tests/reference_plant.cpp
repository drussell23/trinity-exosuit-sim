// reference_plant.cpp -- the test-only rigid body (reference_plant.hpp): the code step 3's closed-loop gate flew.
#include "reference_plant.hpp"

#include "exosuit/allocation_geometry.hpp"

#include <algorithm>
#include <cmath>

namespace exosuit::test {

Quat about(Vec3 axis, double angle) noexcept {
    const Vec3 a = axis * (1.0 / norm(axis));
    const double s = std::sin(angle / 2.0);
    return {.w = std::cos(angle / 2.0), .x = a.x * s, .y = a.y * s, .z = a.z * s};
}

Quat multiply(Quat a, Quat b) noexcept {
    return {.w = (a.w * b.w) - (a.x * b.x) - (a.y * b.y) - (a.z * b.z),
            .x = (a.w * b.x) + (a.x * b.w) + (a.y * b.z) - (a.z * b.y),
            .y = (a.w * b.y) - (a.x * b.z) + (a.y * b.w) + (a.z * b.x),
            .z = (a.w * b.z) + (a.x * b.y) - (a.y * b.x) + (a.z * b.w),};
}

Mat3 inverse(const Mat3 &m) noexcept {
    const Vec3 &a = m.col[0];
    const Vec3 &b = m.col[1];
    const Vec3 &c = m.col[2];
    const double det = dot(a, cross(b, c));
    const Mat3 rows{.col = {cross(b, c) * (1.0 / det), cross(c, a) * (1.0 / det), cross(a, b) * (1.0 / det)}};
    return transpose(rows);
}

namespace {

// One nozzle toward its commanded body direction: instantly, or turning at most its gimbal rate over `h`.
Vec3 turn_toward(Vec3 from, Vec3 to, double max_angle) noexcept {
    const double angle = std::acos(std::clamp(dot(from, to), -1.0, 1.0));
    if (angle <= max_angle) {
        return to;
    }
    const double s = std::sin(angle);
    const Vec3 mixed = (from * (std::sin(angle - max_angle) / s)) + (to * (std::sin(max_angle) / s));
    return mixed * (1.0 / norm(mixed));
}

}  // namespace

// The command is a world direction at the tick; the gimbal holds it as an angle on the body for the whole tick.
void actuate(RigidPlant &p, const exosuit_thruster_setpoints &applied, const Mat3 &r_tick, double h) noexcept {
    for (std::size_t i = 0; i < kPlantSlots; ++i) {
        const exosuit_thruster_setpoint &c = slot_setpoint(applied, i);
        const exosuit_thruster_state &t = slot_state(p.ratings, i);
        const double wanted = p.dead[i] ? 0.0 : c.thrust_n;
        const Vec3 body_dir = apply_t(r_tick, c.direction);
        if (p.actuators == Actuators::kIdeal || p.dead[i]) {
            p.thrust[i] = wanted;
            p.nozzle[i] = body_dir;
            continue;
        }
        p.thrust[i] = wanted + ((p.thrust[i] - wanted) * std::exp(-h / t.time_constant_s));
        p.nozzle[i] = turn_toward(p.nozzle[i], body_dir, t.gimbal_rate_rad_s * h);
    }
}

void integrate(RigidPlant &p, double h) noexcept {
    const Mat3 r = rotation_of(p.q);
    Vec3 force = kUp * (-p.gravity_m_s2 * p.mass_kg);
    Vec3 torque = kZero;
    for (std::size_t i = 0; i < kPlantSlots; ++i) {
        const Vec3 f_body = p.nozzle[i] * p.thrust[i];
        force = force + apply(r, f_body);
        torque = torque + cross(p.lever[i], f_body);
    }
    p.v = p.v + (force * (h / p.mass_kg));
    p.x = p.x + (p.v * h);
    const Vec3 gyro = cross(p.w, apply(p.inertia, p.w));
    p.w = p.w + (apply(p.inertia_inv, torque - gyro) * h);
    const double rate = norm(p.w);
    if (rate > 0.0) {
        p.q = multiply(p.q, about(p.w, rate * h));
    }
    const double n = norm(p.q);
    p.q = {.w = p.q.w / n, .x = p.q.x / n, .y = p.q.y / n, .z = p.q.z / n};
}

}  // namespace exosuit::test
