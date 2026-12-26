// reference_plant.hpp -- step 3's test-only 6-DOF rigid body (docs/specs/step4_mujoco_flight.md §5.2), moved out
// of closed_loop_test.cpp so the locked-joint parity gate flies MuJoCo against this very code (DRY). No MuJoCo: one
// rigid inertia about its centre of mass, the thrusters body-fixed at their levers, semi-implicit Euler and the
// exponential-map quaternion update. Actuators are ideal (each makes its setpoint) or lagged: thrust through the
// exact first-order lag of its time constant, the nozzle turning toward its setpoint (body frame) at most its
// gimbal rate. Never linked into libexosuit_native.
#ifndef EXOSUIT_TESTS_REFERENCE_PLANT_HPP
#define EXOSUIT_TESTS_REFERENCE_PLANT_HPP

#include "exosuit/protocol_v1.h"
#include "exosuit/attitude.hpp"
#include "exosuit/vec3.hpp"

#include <array>
#include <cstddef>
#include <cstdint>

namespace exosuit::test {

enum class Actuators : std::uint8_t { kIdeal, kLagged };

inline constexpr std::size_t kPlantSlots = 4;

struct RigidPlant {
    Actuators actuators = Actuators::kIdeal;
    double mass_kg = 100.0;
    double gravity_m_s2 = 9.80665;
    Mat3 inertia{};       // about the CoM, body frame
    Mat3 inertia_inv{};
    exosuit_thrusters ratings{};      // per slot: cone, thrust range, slew, gimbal rate, time constant
    std::array<Vec3, kPlantSlots> lever{};   // body frame, from the CoM
    Vec3 x{};             // centre of mass, world
    Vec3 v{};
    Quat q{.w = 1.0, .x = 0.0, .y = 0.0, .z = 0.0};
    Vec3 w{};             // body rates
    std::array<double, kPlantSlots> thrust{};
    std::array<Vec3, kPlantSlots> nozzle{};  // body frame
    std::array<bool, kPlantSlots> dead{};
};

[[nodiscard]] Quat about(Vec3 axis, double angle) noexcept;
[[nodiscard]] Quat multiply(Quat a, Quat b) noexcept;
[[nodiscard]] Mat3 inverse(const Mat3 &m) noexcept;

// One substep's actuators: the tick's world setpoints held on the body as at the tick's start (`r_tick`).
void actuate(RigidPlant &p, const exosuit_thruster_setpoints &applied, const Mat3 &r_tick, double h) noexcept;
// One substep of the rigid body: gravity, thrust, the gyroscopic term; semi-implicit Euler.
void integrate(RigidPlant &p, double h) noexcept;

// One control tick of `substeps` substeps; `after(p)` runs after each (a floor, say).
template <class After>
void fly_tick(RigidPlant &p, const exosuit_thruster_setpoints &applied, double control_dt_s, std::uint64_t substeps,
              After after) noexcept {
    const double h = control_dt_s / static_cast<double>(substeps);
    const Mat3 r_tick = rotation_of(p.q);
    for (std::uint64_t i = 0; i < substeps; ++i) {
        actuate(p, applied, r_tick, h);
        integrate(p, h);
        after(p);
    }
}

}  // namespace exosuit::test

#endif  // EXOSUIT_TESTS_REFERENCE_PLANT_HPP
