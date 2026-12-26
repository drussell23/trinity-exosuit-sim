// verification.hpp -- the exact check every allocated setpoint passes before it reaches a thruster
// (docs/specs/multi_thruster_flight.md §6, docs/specs/step3_limiter_pipeline.md §6). It checks the true
// limits the allocator's rows encode -- the true cone (not its facets), T_min, the umbrella cap's
// |f| <= T_max, and lock 1's slew window and cone about the actual thrust -- so a solver fault cannot reach a thruster.
// The limiter and the allocator fuzzer run this same code. Allocation-free and noexcept.
#ifndef EXOSUIT_VERIFICATION_HPP
#define EXOSUIT_VERIFICATION_HPP

#include "exosuit/protocol_v1.h"

namespace exosuit {

struct VerifyLimits {
    double slew_thrust_floor_n = 0.0;  // lock 1: the lateral cone's apex sits this far behind zero thrust
    double dt_s = 0.0;                 // the control period the allocator planned
    double relative = 0.0;             // allowance for solver rounding, relative to T_max
};

[[nodiscard]] VerifyLimits verify_limits(const exosuit_flight_control_config &config, double dt_s) noexcept;

// One healthy setpoint `s` against thruster `t` and its (conditioned) actual state.
[[nodiscard]] bool setpoint_within_limits(const exosuit_thruster_state &t, const exosuit_thruster_setpoint &actual,
                                          const exosuit_thruster_setpoint &s, const VerifyLimits &limits) noexcept;

// Every slot of `s` for request `r`: finite, thrust non-negative, a unit direction; a masked or unhealthy slot
// exactly zero thrust; every other slot within its limits.
[[nodiscard]] bool setpoints_verified(const exosuit_allocation_request &r, const exosuit_thruster_setpoints &s,
                                      const VerifyLimits &limits) noexcept;

}  // namespace exosuit

#endif  // EXOSUIT_VERIFICATION_HPP
