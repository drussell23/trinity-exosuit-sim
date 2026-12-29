// allocation_geometry.hpp -- the allocator's per-tick picture of the suit, and the
// rows it builds from it (docs/specs/multi_thruster_flight.md §4, §6;
// docs/specs/step2_allocator.md §6). Internal to native/: never crosses the ABI.
//
// Variables are scaled (step2_allocator.md C6): thruster k's world force is
// f_k = T_max,k * v_k, and v_k's three entries are variables 3k..3k+2, with k
// counting only the healthy slots in slot order. A masked slot has no variables.
#ifndef EXOSUIT_ALLOCATION_GEOMETRY_HPP
#define EXOSUIT_ALLOCATION_GEOMETRY_HPP

#include "exosuit/protocol_v1.h"
#include "exosuit/qp.hpp"
#include "exosuit/vec3.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <numbers>

namespace exosuit {

inline constexpr double kUnitTolerance = 1e-9;  // |‖v‖ - 1| allowed for an axis, a direction or the attitude
inline constexpr std::uint64_t kAllSlots = (std::uint64_t{1} << kThrusterSlots) - 1;
inline constexpr std::size_t kWrenchRows = 6;                        // force and torque, three axes each
inline constexpr std::size_t kAuthorityTargets = 7;                  // no torque, +-roll, +-pitch, +-yaw
inline constexpr std::size_t kAuthorityLps = 2 * kAuthorityTargets;  // each target's upper and lower bound
inline constexpr double kSqrt3 = std::numbers::sqrt3;  // a 2-norm torque error against the infinity-norm reserve (step4 §4.1)

// The settings the rows need, fixed when the allocator is created.
// A stage pin (step 3 §12, decision 1): `full` where the earlier stage attained its target and moved by `full`
// or more; otherwise at most `relative` of what it moved, never under `floor`.
struct PinRule {
    double full = 0.0;
    double relative = 0.0;
    double floor = 0.0;
};

// The pin `rule` gives a stage that moved its quantity by `moved` (>= 0) and did or did not attain it.
[[nodiscard]] double pin_band(const PinRule &rule, double moved, bool unattained) noexcept;

struct AllocationSettings {
    std::size_t facets = 0;
    std::size_t max_iterations = 0;
    double regularization = 0.0;
    double null_space_share = 0.0;  // the share of the null-space thrust drawn down in one tick: 1 - exp(-dt / tau)
    double authority_regularization = 0.0;
    double torque_tolerance_nm = 0.0;
    double vertical_tolerance_n = 0.0;
    PinRule torque_pin{};                    // decision 1: stages 2-3 on stage 1's torque, per world axis
    PinRule vertical_pin{};                  // and stage 3 on stage 2's vertical force
    Vec3 torque_weights{};
    double slew_thrust_floor_n = 0.0;
    double direction_epsilon_n = 0.0;
    double dt_s = 0.0;
    std::array<double, kMaxConeFacets> facet_cos{};  // cos(2 pi f / N)
    std::array<double, kMaxConeFacets> facet_sin{};
    double inscribe = 0.0;                           // cos(pi / N): facets sit at tan(theta) * this
    // The certified authority deadband (step4 §4.4).
    double deadband_torque_nm = 0.0;          // rho_high, healthy mask
    double deadband_faulted_torque_nm = 0.0;  // rho_high, any slot masked
    double deadband_low_torque_nm = 0.0;      // rho_low: the lower LPs' inflation
    std::array<double, kThrusterSlots> deadband_axis_rad{};  // delta_a of each slot (boots, then palms)
    double refresh_trigger_fraction = 0.0;
    double refresh_lead_ticks = 0.0;
    std::size_t refresh_lps_per_tick = 0;
    double max_extrap_fraction = 0.0;
};

[[nodiscard]] AllocationSettings settings_from(const exosuit_flight_control_config &config, double dt_s) noexcept;

// One healthy thruster this tick.
struct Slot {
    std::size_t index = 0;      // 0 boot_l, 1 boot_r, 2 palm_l, 3 palm_r
    Vec3 lever{};
    Vec3 axis{};                // neutral axis, unit
    Vec3 held{};                // actual (lagged) direction, unit
    double max_thrust_n = 0.0;
    double min_thrust_n = 0.0;
    double tan_cone = 0.0;
    double cap_fraction = 1.0;  // the umbrella cap's apex at this share of T_max (a certificate's T_q / T_max)
    double gimbal_step_rad = 0.0;  // gimbal rate * dt
    double window_n = 0.0;         // setpoint_window_n: how far the setpoint may stand from the actual thrust
    double actual_thrust_n = 0.0;
    Vec3 previous_force{};
};

struct Plant {
    std::array<Slot, kThrusterSlots> slots{};
    std::size_t count = 0;
    std::uint64_t mask = 0;     // the effective mask: requested bits and unhealthy slots
    double force_scale = 1.0;   // sqrt(sum T_max^2) over healthy slots; 1 with none
    double torque_scale = 1.0;  // sum T_max * |lever|; 1 for a point mass (lock 2: sum <= kUnitTolerance * force_scale)
    bool finite = true;         // the scales keep every scaled row and its square inside double range
    Vec3 up{};
    Quat attitude{};
};

// Slot i of the four fixed slots, in proto order.
[[nodiscard]] const exosuit_thruster_state &slot_state(const exosuit_thrusters &t, std::size_t i) noexcept;
[[nodiscard]] exosuit_thruster_state &slot_state(exosuit_thrusters &t, std::size_t i) noexcept;
[[nodiscard]] const exosuit_thruster_setpoint &slot_setpoint(const exosuit_thruster_setpoints &s, std::size_t i) noexcept;
[[nodiscard]] exosuit_thruster_setpoint &slot_setpoint(exosuit_thruster_setpoints &s, std::size_t i) noexcept;

// Lock 1 as a limit on the thrust made (docs/specs/step4_lag_aware_landing.md L-1). A thruster closes lag_share of the
// gap to its setpoint in one tick, 1 - exp(-dt / tau), or all of it with no lag (tau 0: exactly 1).
[[nodiscard]] double lag_share(double time_constant_s, double dt_s) noexcept;
// The most a thruster's made thrust may move in one tick: its rated slew.
[[nodiscard]] double thrust_step_n(const exosuit_thruster_state &t, double dt_s) noexcept;
// So how far its setpoint may stand from its made thrust: that step over the share made of it.
[[nodiscard]] double setpoint_window_n(const exosuit_thruster_state &t, double dt_s) noexcept;
// The square inscribed in one tick of gimbal turn: |b . f| <= this * (d . f + slew_thrust_floor_n) for both tangents b
// of the direction d.
[[nodiscard]] double lateral_slope(double gimbal_step_rad) noexcept;

[[nodiscard]] bool unit(Vec3 v) noexcept;
[[nodiscard]] bool unit(Quat q) noexcept;
// A physical thruster the allocator can scale by: unit axis, cone in (0, pi/2), finite rates,
// 0 <= T_min <= T_max, T_max above direction_epsilon_n (below it no setpoint could be non-zero,
// and 1/T_max stays bounded), and one tick's gimbal step under pi/2 (where rule F1's reach and
// lock 1's lateral box are defined).
[[nodiscard]] bool thruster_valid(const exosuit_thruster_state &t, double direction_epsilon_n, double dt_s) noexcept;
// The umbrella cap's slope over facet normals: kappa = tan(theta / 2) / cos(pi / N), from tan(theta)
// and cos(pi / N) (add_thruster_rows; rule F1's cap re-entry in envelope.cpp).
[[nodiscard]] double cap_slope(double tan_cone, double inscribe) noexcept;
// The circular cone the N facets inscribe: tan(theta_in) = tan(theta) cos(pi / N) (step4 §4.1).
[[nodiscard]] double inscribed_tan(double tan_cone, double inscribe) noexcept;
// The umbrella cap's nearest plane as a share of T_max: 1 / sqrt(1 + kappa^2) (T_q / T_max, step4 §4.1).
[[nodiscard]] double cap_fraction(double tan_cone, double inscribe) noexcept;

// What a certificate may use of one thruster (step4 §4.1): the facet polytope inscribed in cone(a0, theta_q),
// theta_q = theta_in - delta_a, under a cap at T_q, with its axial floor raised to T_min / cos(theta_in). Every
// force it allows is one the thruster allows with its axis anywhere within delta_a of a0.
struct CertifiedCone {
    double tan_cone = 0.0;      // tan(theta_q)
    double half_angle = 0.0;    // theta_q
    double sin_cone = 0.0;      // sin(theta_q) and
    double cos_cone = 0.0;      // cos(theta_q), for the cone-aware deadband
    double cap_fraction = 0.0;  // T_q / T_max
    double floor_scale = 0.0;   // 1 / cos(theta_in)
};
[[nodiscard]] CertifiedCone certified_cone(double cone_half_angle_rad, double deadband_axis_rad, double inscribe) noexcept;

// Finite, a unit direction, and no more thrust than the thruster can give (T_max), to
// kUnitTolerance relative.
[[nodiscard]] bool setpoint_valid(const exosuit_thruster_setpoint &s, const exosuit_thruster_state &t) noexcept;
[[nodiscard]] std::uint64_t effective_mask(const exosuit_thrusters &t, std::uint64_t requested) noexcept;

// The deterministic tangent basis of a unit vector: b1 = normalize(k x a), b2 = a x b1, where k is
// the world axis least aligned with a (ties: x, then y, then z).
struct Basis {
    Vec3 b1;
    Vec3 b2;
};
[[nodiscard]] Basis tangent_basis(Vec3 a) noexcept;

// Fills `plant` from a request that has already been validated.
void build_plant(const exosuit_allocation_request &request, const AllocationSettings &s, Plant &plant) noexcept;
void build_authority_plant(const exosuit_authority_request &request, Plant &plant) noexcept;
// What a pose has spent of a certificate's lever budget (step4 §4.1): the upper bound's epsilon (forces bounded by
// T_q) and the low-thrust bound's slope (torque error per newton of lift: forces bounded by the lift they make).
struct LeverSpend {
    double eps_high_nm = 0.0;
    double low_slope = 0.0;  // +inf where a slot's certified cone reaches the horizontal (no low-thrust bound)
};

// The certified reserve target s holds at lift F: the segment from its lower LP's point (L_s at R + rho_low) to its
// upper LP's (U_s at R + rho_high) lies in the anchor's convex set, so the reserve rises linearly between. A
// point interval (U_s <= L_s) holds rho_low, the smaller.
[[nodiscard]] double reserve_at(const exosuit_vertical_interval &iv, double lift_n, double rho_low, double rho_high) noexcept;

// The spent share of the lever budget (<= 1: the pose is certified). The torque error at lift F is at most
// need(F) = min(eps_high, sqrt(3) F slope); against each torque target's reserve_at, reserve - need is convex in F
// (linear less concave), so the ends of [low_n, high_n] and the two bounds' crossing (clamped into it) decide.
[[nodiscard]] double reserve_share(const std::array<exosuit_vertical_interval, kAuthorityTargets - 1> &torque_targets,
                                   double low_n, double high_n, LeverSpend spent, double rho_low, double rho_high) noexcept;

// Tightens every healthy slot of an authority plant to its certified cone (certified_cone).
void certify(Plant &plant, const exosuit_thrusters &thrusters, const AllocationSettings &s) noexcept;

// A row on all variables: the scaled wrench component sum_k T_max,k (force_dir + torque_dir x lever_k) . v_k,
// i.e. force_dir . F + torque_dir . tau.
[[nodiscard]] QpVector wrench_row(const Plant &plant, Vec3 force_dir, Vec3 torque_dir) noexcept;
[[nodiscard]] double row_dot(const QpVector &row, const QpVector &x, std::size_t vars) noexcept;

// 1 / |row| over the first `vars` entries, or 1 for a zero row: what add_* scale a row by.
[[nodiscard]] double row_scale(const QpVector &row, std::size_t vars) noexcept;

// Appends rows, unit-normalized (a zero row is kept as it is: met when its rhs >= 0).
void add_inequality(QpProblem &p, const QpVector &row, double rhs) noexcept;
void add_equality(QpProblem &p, const QpVector &row, double rhs) noexcept;

// Every slot's cone facets and thrust bounds, then (with_slew) its axial and lateral slew rows.
void add_thruster_rows(QpProblem &p, const Plant &plant, const AllocationSettings &s, bool with_slew) noexcept;

// The least thrust one thruster can surely be told this tick: as far down as its window lets it go, along its held
// direction, or along the nearest one inside the inscribed cone when the held one is in the gap between the cone and its
// facets. Rule F1 puts that direction within one tick of gimbal turn, so the force meets every row of add_thruster_rows.
[[nodiscard]] Vec3 least_force(const Slot &slot, const AllocationSettings &s) noexcept;

// The lift limit a stage can always meet (step 5 §11): `limit_n`, but never under the lift of every thruster's
// least_force, with vertical_tolerance_n over it so that point is inside the rows and not on their edge.
[[nodiscard]] double reachable_lift_limit_n(const Plant &plant, const AllocationSettings &s, double limit_n) noexcept;

// The scaled variables of the previous setpoints, for the regularization.
[[nodiscard]] QpVector previous_vars(const Plant &plant) noexcept;

// An orthonormal basis of the row space of W, the plant's 6 x n wrench map (docs/specs/step4_palm_push.md §2).
struct WrenchBasis {
    std::array<QpVector, kWrenchRows> rows{};
    std::size_t rank = 0;
};
[[nodiscard]] WrenchBasis wrench_basis(const Plant &plant) noexcept;

// `x` with `share` of its null-space part, the thrust that cancels out, taken away: x - share (I - W^+ W) x. The
// force and torque of `x` are kept.
[[nodiscard]] QpVector without_null_space(const Plant &plant, const QpVector &x, double share) noexcept;

// The world force and torque of a variable vector.
struct Wrench {
    Vec3 force;
    Vec3 torque;
};
[[nodiscard]] Wrench wrench_of(const Plant &plant, const QpVector &x) noexcept;

}  // namespace exosuit

#endif  // EXOSUIT_ALLOCATION_GEOMETRY_HPP
