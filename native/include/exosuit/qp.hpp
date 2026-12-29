// qp.hpp -- a dense convex QP solver of fixed capacity for the thrust allocator.
//
//   minimize   1/2 x'Gx + g'x
//   subject to A_eq x  = b_eq   (at most kMaxEqualities rows)
//              A_in x <= b_in   (at most kMaxInequalities rows)
//
// G must be symmetric positive definite. The method is Goldfarb and Idnani's dual
// active set (Math. Programming 27, 1983), in the form of Di Gaspero's QuadProg++:
// it starts at the unconstrained minimum and adds violated constraints one at a
// time, so its iterates are dual feasible and become primal feasible only when it
// finishes (step2_allocator.md C3). Every array is fixed size: no heap, no threads,
// and the same problem and warm start give bit-identical results.
#ifndef EXOSUIT_QP_HPP
#define EXOSUIT_QP_HPP

#include <array>
#include <cstddef>
#include <cstdint>

namespace exosuit {

inline constexpr std::size_t kThrusterSlots = 4;
inline constexpr std::size_t kMaxConeFacets = 16;
inline constexpr std::size_t kMaxIterations = 256;
inline constexpr std::size_t kMaxVars = 3 * kThrusterSlots;                           // 12
inline constexpr std::size_t kSlewRowsPerThruster = 6;                                // axial 2, lateral 4
inline constexpr std::size_t kPinRows = 6 + 2;                                        // torque inf-norm, vertical
inline constexpr std::size_t kLiftLimitRows = 1;                                      // the lift limit on the ground
// Per thruster: N cone facets, N umbrella cap rows (|f| <= T_max) and the T_min row.
inline constexpr std::size_t kMaxInequalities =
    (kThrusterSlots * ((2 * kMaxConeFacets) + 1)) + (kThrusterSlots * kSlewRowsPerThruster) + kPinRows +
    kLiftLimitRows;  // 165
inline constexpr std::size_t kMaxEqualities = 5;

using QpVector = std::array<double, kMaxVars>;
using QpMatrix = std::array<double, kMaxVars * kMaxVars>;  // row-major, stride kMaxVars

// One problem. Rows are stored with stride kMaxVars; only the first `vars` entries
// of each row, and the first `equalities` / `inequalities` rows, are read.
struct QpProblem {
    std::size_t vars = 0;
    std::size_t equalities = 0;
    std::size_t inequalities = 0;
    QpMatrix hessian{};
    QpVector gradient{};
    std::array<double, kMaxEqualities * kMaxVars> eq_rows{};
    std::array<double, kMaxEqualities> eq_rhs{};
    std::array<double, kMaxInequalities * kMaxVars> in_rows{};
    std::array<double, kMaxInequalities> in_rhs{};
};

enum class QpStatus : std::uint8_t { kOptimal, kInfeasible, kCapped, kNotPositiveDefinite };

// The inequalities active at the last optimum, tried first next time. `key` names the
// problem layout they index (the caller's mask); a different key discards them.
struct QpWarmStart {
    std::uint64_t key = ~std::uint64_t{0};
    std::size_t count = 0;
    std::array<std::uint16_t, kMaxVars> rows{};
};

struct QpOutcome {
    QpStatus status = QpStatus::kInfeasible;
    std::size_t iterations = 0;
    QpVector x{};
};

class QpSolver {
  public:
    // Solves `problem`; `warm` is read and, on an optimum, rewritten. At most
    // `max_iterations` constraint additions and removals.
    [[nodiscard]] QpOutcome solve(const QpProblem &problem, QpWarmStart &warm, std::uint64_t warm_key,
                                  std::size_t max_iterations) noexcept;

    // The same in two parts, for a run of problems sharing one Hessian and one set of equality
    // rows: prepare() factors the Hessian and takes in the equality rows once (false unless the
    // Hessian is positive definite); resolve() then solves the problem as it stands, its
    // gradient, equality right-hand sides and inequalities free to change, until the next
    // prepare(). The Hessian and the equality rows themselves must not change in between.
    [[nodiscard]] bool prepare(const QpProblem &problem) noexcept;
    [[nodiscard]] QpOutcome resolve(const QpProblem &problem, QpWarmStart &warm, std::uint64_t warm_key,
                                    std::size_t max_iterations) noexcept;

  private:
    // Working state, kept here so solve() allocates nothing.
    const QpProblem *problem_ = nullptr;
    std::size_t n_ = 0;
    // The prepared state: J and R once the equality rows are in, which rows they are, and the
    // dependent rows prepare() left out (each must still hold at every resolve()).
    QpMatrix j_eq_{};
    QpMatrix r_eq_{};
    std::array<std::size_t, kMaxEqualities> active_eq_{};
    std::array<std::size_t, kMaxEqualities> dependent_{};
    std::size_t iq_eq_ = 0;
    std::size_t dependents_ = 0;
    double r_norm_eq_ = 1.0;
    bool prepared_ = false;
    bool equalities_ok_ = false;
    std::size_t prepared_vars_ = 0;
    // The warm-start rows already offered in this solve, one bit each: a hint is tried once. Offered again on every
    // pick, a hint the method drops (it conflicts) came straight back, and through a degenerate corner (a slot at
    // its cone's apex, every facet through one point) the two went round in near-zero steps (step4 §5.4).
    std::uint32_t hints_offered_ = 0;
    static_assert(kMaxVars <= 32, "one bit per warm-start row");
    QpMatrix j_{};  // J, from j_eq_, rotated as constraints enter and leave
    QpMatrix r_{};  // upper triangular R of the active constraints
    QpVector x_{};
    // Multipliers of the active set plus the candidate's at index iq_: one more than the
    // variables, as a full active set (iq_ == n) still takes dual steps.
    std::array<double, kMaxVars + 1> u_{};
    QpVector d_{};
    QpVector z_{};
    QpVector r_step_{};  // R^-1 d
    QpVector normal_{};  // the candidate constraint's normal (>= form)
    std::array<double, kMaxInequalities> slacks_{};  // b - A x of every inequality at x_
    // Each inequality row's nonzero columns [begin, end), found in prepare(): a thruster's rows touch
    // its own 3 variables only. Skipped terms are exact zeros, so every sum keeps its value.
    std::array<std::uint8_t, kMaxInequalities> row_begin_{};
    std::array<std::uint8_t, kMaxInequalities> row_end_{};
    // Consecutive rows in one 3-wide block form a run; their coefficients are copied into three columns
    // so compute_slacks() runs across rows with the block's x held (a wide row is a run of its own).
    struct RowRun {
        std::uint16_t begin = 0;
        std::uint16_t end = 0;
        std::uint8_t block = 0;  // a narrow run's first column
        bool wide = false;
    };
    std::array<RowRun, kMaxInequalities> runs_{};
    std::size_t run_count_ = 0;
    std::array<std::array<double, kMaxInequalities>, 3> run_coef_{};
    std::size_t normal_begin_ = 0;  // normal_'s nonzero columns, as its row's span
    std::size_t normal_end_ = 0;
    std::array<std::size_t, kMaxVars + 1> active_{};  // row ids: equality k is k, inequality i is kMaxEqualities + i
    std::size_t iq_ = 0;
    std::size_t equalities_active_ = 0;
    double r_norm_ = 1.0;
    std::size_t iterations_ = 0;
    bool x_fresh_ = false;   // x_ solved from the present active set, unmoved since (refresh_x)
    double doubtful_ = 0.0;  // a violation under this may be the start's rounding: sqrt(epsilon) max(1, |x0|)

    void take_in_equalities() noexcept;
    void find_row_spans() noexcept;
    void build_runs() noexcept;
    void run_slacks(const RowRun &run) noexcept;
    void equality_point() noexcept;
    [[nodiscard]] double largest_entry() const noexcept;
    void refresh_x() noexcept;
    [[nodiscard]] double active_residual(std::size_t position) const noexcept;
    [[nodiscard]] bool dependents_hold() const noexcept;
    QpStatus run(QpWarmStart &warm, std::uint64_t warm_key, std::size_t max_iterations) noexcept;
    QpStatus admit(std::size_t row, std::size_t max_iterations) noexcept;
    [[nodiscard]] std::size_t pick_confirmed(const QpWarmStart &warm, std::uint64_t warm_key) noexcept;
    [[nodiscard]] QpStatus confirm_infeasible(std::size_t row, bool moved) noexcept;
    [[nodiscard]] double full_step(std::size_t row) const noexcept;
    [[nodiscard]] double slack(std::size_t row) const noexcept;
    [[nodiscard]] std::size_t pick_violated(const QpWarmStart &warm, std::uint64_t warm_key) noexcept;
    void compute_slacks() noexcept;
    [[nodiscard]] bool is_active(std::size_t row) const noexcept;
    void load_normal(std::size_t row) noexcept;
    void compute_direction() noexcept;
    [[nodiscard]] std::size_t blocking_constraint(double &t1) const noexcept;
    void take_step(double t, bool primal) noexcept;
    bool add_constraint() noexcept;
    void drop_constraint(std::size_t position) noexcept;
    void rotate_out(std::size_t position) noexcept;
    void remember(QpWarmStart &warm, std::uint64_t warm_key) const noexcept;
};

}  // namespace exosuit

#endif  // EXOSUIT_QP_HPP
