// allocator.hpp -- the prioritized constrained thrust allocator (docs/specs/
// multi_thruster_flight.md §4 and §6; docs/specs/step2_allocator.md).
//
// allocate(): three lexicographic stages, each a strictly convex QP on the same
// solver: attitude torque, then vertical force with the torque pinned, then
// horizontal force with both pinned. Every limit (inscribed cones, thrust bounds,
// lock 1's slew) is a constraint inside the solve; nothing is clamped afterwards.
// A capped or infeasible stage returns the last completed stage's setpoints, or
// the previous ones with every masked slot zeroed, and says so in flags_mask (C3).
//
// authority(): the seven LP pairs of §6 (lock 3): the attainable vertical force at
// no torque and at +-r about each body axis. Step 4 §4 (the certified deadband): each effective
// mask (16 slots) holds a certificate, the LPs solved at an anchor geometry on tightened cones and
// caps with the reserve inflated by rho. It is served while the live levers and axes stay within
// its deadband (epsilon <= rho, every axis within delta_a): then [L_rob, A_v,rob] lies inside the
// live pose's true interval. Before it runs out, a refresh solves the next one a few LPs a tick in
// a buffer of its own; a pose outside the deadband solves now (ALLOCATION_FLAG_AUTHORITY_FORCED).
// Where the certified LP is infeasible, the slot solves exactly at the live pose instead.
//
// No heap, no locks, no I/O after construction; one thread per allocator. The same
// construction and the same sequence of requests give bit-identical results.
#ifndef EXOSUIT_ALLOCATOR_HPP
#define EXOSUIT_ALLOCATOR_HPP

#include "exosuit/allocation_geometry.hpp"
#include "exosuit/protocol_v1.h"
#include "exosuit/qp.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>

namespace exosuit {

inline constexpr std::size_t kStages = 3;
inline constexpr std::size_t kMaskCount = kAllSlots + 1;

class Allocator {
  public:
    // `config` must already pass check_flight_control (envelope.hpp) with `control_dt_s`.
    Allocator(const exosuit_flight_control_config &config, double control_dt_s) noexcept;

    [[nodiscard]] exosuit_allocation_result allocate(const exosuit_allocation_request &request) noexcept;
    [[nodiscard]] exosuit_authority_result authority(const exosuit_authority_request &request) noexcept;
    // The exact LPs at the request's own pose: no certificate, nothing kept. A land-now verdict is confirmed
    // with it (step4 §4.1: a deadband never manufactures one).
    [[nodiscard]] exosuit_authority_result exact_authority(const exosuit_authority_request &request) noexcept;
    // The most vertical force the thrusters left by `request.mask` make with no torque and no horizontal force, exact at
    // this pose and nothing kept: 0 if they cannot, nothing if the solve was refused or capped.
    [[nodiscard]] std::optional<double> zero_torque_lift(const exosuit_authority_request &request) noexcept;
    // Solves `armed` under every mask once (arming): each mask's cache slot and warm sets start from it.
    void prime(exosuit_authority_request armed) noexcept;

  private:
    struct StageRun {
        QpOutcome outcome{};
        Wrench wrench{};
    };

    AllocationSettings settings_;
    QpSolver solver_;
    QpProblem problem_;
    Plant plant_;
    std::array<QpWarmStart, kStages> stage_warm_{};
    // The rows, factorization and plant of one family of authority LPs: a solve now's, or a refresh's (which
    // keeps its own across the ticks it takes).
    struct AuthorityWork {
        QpSolver solver;
        QpProblem problem;
        Plant plant;
        QpVector objective{};                 // the unit vertical-force row
        std::array<double, 3> torque_scale{};  // the torque rows' normalization
        double reserve_nm = 0.0;              // what the upper LPs ask: R, or R + rho_high for a certificate
        double low_reserve_nm = 0.0;          // what the lower LPs ask: R, or R + rho_low
    };
    // The 14 LPs in order (U_0, L_0, U_1, ...), solved some at a time; the first infeasible one ends them.
    struct AuthorityRun {
        std::size_t next_lp = 0;
        bool done = false;
        bool feasible = true;
        exosuit_authority_result result{};
    };
    // A mask's certificate (step4 §4.1): robust, or (the certified LP infeasible) an exact solve, served only at
    // its own geometry.
    struct Certificate {
        bool filled = false;
        bool robust = false;
        exosuit_authority_request anchor{};
        exosuit_authority_result result{};
        std::array<double, kThrusterSlots> cap_n{};     // T_q of each slot
        std::array<double, kThrusterSlots> sin_cone{};  // sin(theta_q) of each slot
        std::array<double, kThrusterSlots> cos_cone{};  // cos(theta_q) of each slot
        std::array<double, kThrusterSlots> lift{};      // cos(angle(a0, up) + theta_q): least lift per newton of force
    };
    // A pose's spend of a certificate's budgets, measured as the shift from `from` (step4 §4.1): the upper bound's
    // epsilon, the low-thrust bound's slope (epsilon per newton of lift), and the axes. Each lever term scales
    // with the shift.
    struct Spend {
        double eps_high_nm = 0.0;
        double low_slope = 0.0;
        double axis_share = 0.0;
        bool axes_inside = true;
    };
    struct Refresh {
        bool active = false;
        std::uint64_t mask = 0;
        exosuit_authority_request anchor{};
        AuthorityRun run{};
    };
    AuthorityWork now_{};
    AuthorityWork refresh_work_{};
    Refresh refresh_{};
    std::array<Certificate, kMaskCount> certificates_{};
    exosuit_authority_request last_request_{};  // the previous call's, for the anchor extrapolation
    bool have_last_ = false;
    std::array<std::array<QpWarmStart, kAuthorityLps>, kMaskCount> lp_warm_{};  // per effective mask
    std::size_t base_rows_ = 0;               // the thruster rows, and a lift limit, every stage shares
    std::uint64_t layout_ = 0;                // what those rows are, for the warm starts: the mask, and a bit for the limit
    // What a stage's regularization pulls toward: last tick's setpoints for stage 1 (less a share of the thrust that
    // cancels out, step4_palm_push.md §2), the stage before for
    // stages 2 and 3, so a later stage moves an earlier one's result (within its pin) only for its own
    // objective, never by drifting back toward last tick (step 3 finding).
    QpVector anchor_{};
    std::array<double, 3> torque_band_{};     // this tick's torque pin per world axis (set_bands)
    double vertical_band_ = 0.0;              // this tick's vertical pin (stage 3)

    [[nodiscard]] bool request_valid(const exosuit_allocation_request &request) const noexcept;
    void build_base_rows(const exosuit_allocation_request &request) noexcept;
    QpVector run_stages(const exosuit_allocation_request &request, exosuit_allocation_result &out) noexcept;
    StageRun run_stage(std::size_t stage, const exosuit_allocation_request &request, const Wrench &pinned) noexcept;
    void stage_objective(std::size_t stage, const exosuit_allocation_request &request) noexcept;
    void set_bands(std::size_t stage, const Wrench &progress, std::uint64_t flags) noexcept;
    void add_pins(std::size_t stage, const Wrench &pinned) noexcept;
    void add_objective_row(const QpVector &row, double target) noexcept;
    void finish_objective(double regularization, const QpVector &previous) noexcept;
    [[nodiscard]] std::uint64_t residual_flags(std::size_t stage, const exosuit_allocation_request &request,
                                               const Wrench &got) const noexcept;
    void write_setpoints(const exosuit_allocation_request &request, const QpVector &x, bool from_previous,
                         exosuit_allocation_result &out) const noexcept;
    void realize(exosuit_allocation_result &out) const noexcept;
    [[nodiscard]] bool authority_valid(const exosuit_authority_request &request) const noexcept;
    [[nodiscard]] double inflation_nm(const exosuit_authority_request &request, std::uint64_t mask) const noexcept;
    [[nodiscard]] double low_inflation_nm(const exosuit_authority_request &request, std::uint64_t mask) const noexcept;
    [[nodiscard]] Spend spend(const Certificate &c, const exosuit_thrusters &live, const exosuit_thrusters &from) const noexcept;
    [[nodiscard]] double lever_share(const Certificate &c, const Spend &spent,
                                     const exosuit_authority_request &request) const noexcept;
    // What a served certificate has used: epsilon (N m), and the larger share of its two limits it has spent
    // (epsilon / rho, the largest axis angle / delta_a), which the refresh trigger reads.
    struct Use {
        double nm = 0.0;
        double share = 0.0;
    };
    [[nodiscard]] bool serves(const Certificate &c, const exosuit_authority_request &request, Use &used) const noexcept;
    [[nodiscard]] bool within_deadband(const Certificate &c, const exosuit_authority_request &request,
                                       Use &used) const noexcept;
    [[nodiscard]] Certificate certificate(const exosuit_authority_request &anchor, const exosuit_authority_result &result,
                                          bool robust) const noexcept;
    [[nodiscard]] exosuit_authority_result served(const Certificate &c, const exosuit_authority_request &request,
                                                  Use used) noexcept;
    [[nodiscard]] exosuit_authority_result solve_now(const exosuit_authority_request &request) noexcept;
    exosuit_authority_result run_now(const exosuit_authority_request &request, bool robust) noexcept;
    [[nodiscard]] bool refresh_due(const exosuit_authority_request &request, Use used) const noexcept;
    void advance_refresh(const exosuit_authority_request &request, Use used, exosuit_authority_result &out) noexcept;
    void finish_refresh(const exosuit_authority_request &request, exosuit_authority_result &out) noexcept;
    void start_refresh(const exosuit_authority_request &anchor) noexcept;
    void abort_refresh() noexcept;
    [[nodiscard]] exosuit_authority_request extrapolated(const exosuit_authority_request &request) const noexcept;
    [[nodiscard]] double one_tick_life(const Certificate &c, const exosuit_authority_request &request,
                                       double &lever_step) const noexcept;
    void begin_run(AuthorityWork &w, AuthorityRun &run, const exosuit_authority_request &request, bool robust) noexcept;
    void step_run(AuthorityWork &w, AuthorityRun &run, std::size_t lps, std::uint64_t &iterations) noexcept;
    static void finish_run(AuthorityRun &run, bool robust) noexcept;
    [[nodiscard]] bool build_authority_problem(AuthorityWork &w) noexcept;
    static void set_target(AuthorityWork &w, std::size_t target, double reserve_nm) noexcept;
    double solve_lp(AuthorityWork &w, std::size_t lp, QpStatus &status, std::uint64_t &iterations) noexcept;
};

}  // namespace exosuit

#endif  // EXOSUIT_ALLOCATOR_HPP
