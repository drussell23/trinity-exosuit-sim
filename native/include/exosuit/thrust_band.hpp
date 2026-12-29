// thrust_band.hpp -- what one thruster may be making, whatever its sensor says (docs/specs/step5_thruster_faults.md
// P-1, locks 1 and 2). A thruster's lag is known only within a tolerance, so its thrust is known as a band [least, most]
// along one direction. The allocator reads a thruster through its band: sensor noise moves the reading only as far as the
// band is wide, which at a steady setpoint is nothing. The raw reading is judged against the same band. Allocation-free and noexcept: runs inside SafetyLimiter::evaluate().
#ifndef EXOSUIT_THRUST_BAND_HPP
#define EXOSUIT_THRUST_BAND_HPP

#include "exosuit/attitude.hpp"
#include "exosuit/protocol_v1.h"
#include "exosuit/vec3.hpp"

namespace exosuit {

struct ThrustBand {
    Vec3 direction{};      // where the nozzle points, world, unit
    Vec3 axis{};           // the thruster's neutral axis when `direction` was last carried, world, unit
    double least_n = 0.0;  // with the lag at whichever end of its tolerance gives less...
    double most_n = 0.0;   // ...and more
    double aim_error_rad = 0.0;  // the nozzle may point this far from `direction`: only where it started is ever unknown
};

// The band's start, from a first reading: the nearest thrust the thruster could be making (its cone and T_max). A reading
// no longer than `error_n`, the most a healthy sensor may be wrong, could be of no thrust at all: it says nothing of where
// the nozzle points: it is taken as centred, and may be anywhere in its cone. (Read from noise, an idle nozzle would keep a
// random lean into takeoff.) A longer one gives the direction as closely as an error of `error_n` allows.
[[nodiscard]] ThrustBand seeded_band(const exosuit_thruster_state &t, Vec3 measured, double error_n) noexcept;

// The band `dt_s` later, the thruster told `told` all that time: each end the least or most over both ends and both
// extreme lags, T <- T_told + (T - T_told) exp(-dt / tau), tau within `lag_tolerance` of the rating; the nozzle turned toward
// the setpoint's direction by at most its gimbal's rate. No lag (tau 0): the setpoint is made at once, direction included.
// The real nozzle turns the same way at the same rate, so it never falls further behind than it began, and once the band's
// is there it catches up.
[[nodiscard]] ThrustBand advanced_band(const ThrustBand &band, const exosuit_thruster_state &t,
                                       const exosuit_thruster_setpoint &told, double lag_tolerance, double dt_s) noexcept;

// The band after the suit moved: the nozzle keeps its angle on its segment (backend/sim3d/actuators.py). Telemetry gives the
// segment's axis only, so the direction rides the torso's `turn`, then the shortest turn onto `axis`.
[[nodiscard]] ThrustBand carried_band(const ThrustBand &band, const Mat3 &turn, Vec3 axis) noexcept;

// The reading as the allocator takes it: its length along the band's direction, kept inside the band.
[[nodiscard]] exosuit_thruster_setpoint within_band(const ThrustBand &band, Vec3 measured) noexcept;

// How far the reading is from every thrust the thruster may be making, N: the distance to the segment [least, most] along
// `direction`, or along the nearest direction to the reading within aim_error_rad of it.
// Finite for any finite reading.
[[nodiscard]] double band_residual_n(const ThrustBand &band, Vec3 measured) noexcept;

}  // namespace exosuit

#endif  // EXOSUIT_THRUST_BAND_HPP
