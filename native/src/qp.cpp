// qp.cpp -- Goldfarb-Idnani dual active-set QP (see qp.hpp). Compiled with
// -ffp-contract=off so its arithmetic is strict IEEE-754 in every build.
#include "exosuit/qp.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>

namespace exosuit {
namespace {

constexpr double kInf = std::numeric_limits<double>::infinity();
constexpr double kSlackTolerance = 1e-10;   // rows are unit-normalized by the caller: a distance
constexpr double kDependentRatio = 1e-12;   // free part of J'n against all of it: linearly dependent
constexpr double kRootEpsilon = 0x1p-26;     // sqrt(epsilon): half of a double's digits
static_assert(kRootEpsilon * kRootEpsilon == std::numeric_limits<double>::epsilon());
constexpr std::size_t kNone = ~std::size_t{0};

[[nodiscard]] constexpr std::size_t at(std::size_t row, std::size_t col) noexcept { return (row * kMaxVars) + col; }

// Lower Cholesky factor of the leading n x n block of `g` into `l`; false unless positive definite.
bool cholesky(const QpMatrix &g, QpMatrix &l, std::size_t n) noexcept {
    for (std::size_t i = 0; i < n; ++i) {
        for (std::size_t k = 0; k <= i; ++k) {
            double sum = g[at(i, k)];
            for (std::size_t p = 0; p < k; ++p) {
                sum -= l[at(i, p)] * l[at(k, p)];
            }
            if (i != k) {
                l[at(i, k)] = sum / l[at(k, k)];
            } else if (sum > 0.0 && std::isfinite(sum)) {
                l[at(i, i)] = std::sqrt(sum);
            } else {
                return false;
            }
        }
    }
    return true;
}

// J = L^-T, upper triangular: column c solves L' y = e_c.
void inverse_transpose(const QpMatrix &l, QpMatrix &j, std::size_t n) noexcept {
    for (std::size_t c = 0; c < n; ++c) {
        for (std::size_t step = 0; step < n; ++step) {
            const std::size_t i = n - 1 - step;
            double sum = i == c ? 1.0 : 0.0;
            for (std::size_t p = i + 1; p < n; ++p) {
                sum -= l[at(p, i)] * j[at(p, c)];
            }
            j[at(i, c)] = sum / l[at(i, i)];
        }
    }
}

struct Givens {
    double cc;
    double ss;
    double xny;
};

// The rotation taking (a, b) to (h, 0), in QuadProg++'s convention: cc >= 0, and h carries the
// sign a had (h = -hypot when a < 0). False when a and b are both zero.
// sqrt(a^2 + b^2) without hypot's overflow guard: the rows are unit-normalized and |d| <= |J|,
// about 1 / sqrt(regularization), so the squares stay far inside double range.
bool givens(double a, double b, Givens &out, double &h) noexcept {
    h = std::sqrt((a * a) + (b * b));
    if (h == 0.0) {
        return false;
    }
    out.cc = a / h;
    out.ss = b / h;
    if (out.cc < 0.0) {
        out.cc = -out.cc;
        out.ss = -out.ss;
        h = -h;
    }
    out.xny = out.ss / (1.0 + out.cc);
    return true;
}

// Rotates columns c and c + 1 of the leading n rows of `m` (J) by `g`.
void rotate_columns(QpMatrix &m, std::size_t c, std::size_t n, const Givens &g) noexcept {
    for (std::size_t k = 0; k < n; ++k) {
        const double t1 = m[at(k, c)];
        const double t2 = m[at(k, c + 1)];
        m[at(k, c)] = (t1 * g.cc) + (t2 * g.ss);
        m[at(k, c + 1)] = (g.xny * (t1 + m[at(k, c)])) - t2;
    }
}

}  // namespace

QpOutcome QpSolver::solve(const QpProblem &problem, QpWarmStart &warm, std::uint64_t warm_key,
                          std::size_t max_iterations) noexcept {
    if (!prepare(problem)) {
        QpOutcome out;
        out.status = QpStatus::kNotPositiveDefinite;
        return out;
    }
    return resolve(problem, warm, warm_key, max_iterations);
}

bool QpSolver::prepare(const QpProblem &problem) noexcept {
    problem_ = &problem;
    n_ = problem.vars;
    prepared_vars_ = problem.vars;
    find_row_spans();
    j_ = {};
    r_ = {};
    prepared_ = cholesky(problem.hessian, r_, n_);
    if (!prepared_) {
        return false;
    }
    inverse_transpose(r_, j_, n_);
    r_ = {};
    take_in_equalities();
    j_eq_ = j_;
    r_eq_ = r_;
    iq_eq_ = iq_;
    r_norm_eq_ = r_norm_;
    for (std::size_t p = 0; p < iq_; ++p) {
        active_eq_[p] = active_[p];
    }
    return true;
}

void QpSolver::find_row_spans() noexcept {
    for (std::size_t row = 0; row < problem_->inequalities; ++row) {
        std::size_t begin = n_;
        std::size_t end = 0;
        for (std::size_t i = 0; i < n_; ++i) {
            if (problem_->in_rows[at(row, i)] != 0.0) {
                begin = std::min(begin, i);
                end = i + 1;
            }
        }
        // A row inside one aligned 3-wide block (a thruster's rows) is summed over that whole block, with
        // a fixed trip count; the extra terms are exact zeros, so the sum keeps its value.
        const std::size_t block = (std::min(begin, end) / 3) * 3;
        const bool narrow = end <= block + 3 && block + 3 <= n_;
        row_begin_[row] = static_cast<std::uint8_t>(narrow ? block : std::min(begin, end));
        row_end_[row] = static_cast<std::uint8_t>(narrow ? block + 3 : end);
    }
    build_runs();
}

void QpSolver::build_runs() noexcept {
    run_count_ = 0;
    for (std::size_t row = 0; row < problem_->inequalities; ++row) {
        const std::size_t begin = row_begin_[row];
        const bool wide = row_end_[row] - begin != 3;
        if (!wide) {
            for (std::size_t c = 0; c < 3; ++c) {
                run_coef_[c][row] = problem_->in_rows[at(row, begin + c)];
            }
        }
        RowRun *last = run_count_ > 0 ? &runs_[run_count_ - 1] : nullptr;
        if (!wide && last != nullptr && !last->wide && last->block == begin) {
            last->end = static_cast<std::uint16_t>(row + 1);
            continue;
        }
        runs_[run_count_++] = {.begin = static_cast<std::uint16_t>(row), .end = static_cast<std::uint16_t>(row + 1),
                               .block = static_cast<std::uint8_t>(begin), .wide = wide,};
    }
}

// Rotates every independent equality row into J and R (QuadProg++'s add step without the primal
// move, which depends only on the right-hand sides); a dependent row is kept aside.
void QpSolver::take_in_equalities() noexcept {
    iq_ = 0;
    dependents_ = 0;
    r_norm_ = 1.0;
    equalities_ok_ = true;
    for (std::size_t k = 0; equalities_ok_ && k < problem_->equalities; ++k) {
        for (std::size_t i = 0; i < n_; ++i) {
            normal_[i] = problem_->eq_rows[at(k, i)];
        }
        normal_begin_ = 0;
        normal_end_ = n_;
        compute_direction();
        double free_sq = 0.0;
        double all_sq = 0.0;
        for (std::size_t i = 0; i < n_; ++i) {
            all_sq += d_[i] * d_[i];
            free_sq += i >= iq_ ? d_[i] * d_[i] : 0.0;
        }
        if (free_sq <= kDependentRatio * kDependentRatio * all_sq) {
            dependent_[dependents_++] = k;
            continue;
        }
        active_[iq_] = k;
        equalities_ok_ = add_constraint();
    }
}

QpOutcome QpSolver::resolve(const QpProblem &problem, QpWarmStart &warm, std::uint64_t warm_key,
                            std::size_t max_iterations) noexcept {
    QpOutcome out;
    if (!prepared_ || problem.vars != prepared_vars_) {
        out.status = QpStatus::kNotPositiveDefinite;
        return out;
    }
    problem_ = &problem;
    n_ = problem.vars;
    iterations_ = 0;
    j_ = j_eq_;
    r_ = r_eq_;
    iq_ = iq_eq_;
    equalities_active_ = iq_eq_;
    r_norm_ = r_norm_eq_;
    u_ = {};
    for (std::size_t p = 0; p < iq_; ++p) {
        active_[p] = active_eq_[p];
    }
    hints_offered_ = 0;
    equality_point();
    x_fresh_ = false;
    doubtful_ = kRootEpsilon * std::max(1.0, largest_entry());
    out.status = equalities_ok_ && dependents_hold() ? run(warm, warm_key, max_iterations) : QpStatus::kInfeasible;
    if (out.status == QpStatus::kOptimal) {
        remember(warm, warm_key);
    }
    out.iterations = iterations_;
    out.x = x_;
    return out;
}

// The minimum on the equalities' affine set: with J = [J1 J2] and J1' N = R, J2' N = 0 and J'GJ = I,
// x = J1 R^-T b - J2 J2' g.
void QpSolver::equality_point() noexcept {
    QpVector y{};
    for (std::size_t c = 0; c < iq_; ++c) {
        double sum = problem_->eq_rhs[active_[c]];
        for (std::size_t p = 0; p < c; ++p) {
            sum -= r_[at(p, c)] * y[p];
        }
        y[c] = sum / r_[at(c, c)];
    }
    for (std::size_t c = iq_; c < n_; ++c) {
        double sum = 0.0;
        for (std::size_t k = 0; k < n_; ++k) {
            sum += j_[at(k, c)] * problem_->gradient[k];
        }
        y[c] = -sum;
    }
    for (std::size_t i = 0; i < n_; ++i) {
        double sum = 0.0;
        for (std::size_t c = 0; c < n_; ++c) {
            sum += j_[at(i, c)] * y[c];
        }
        x_[i] = sum;
    }
}

bool QpSolver::dependents_hold() const noexcept {
    for (std::size_t q = 0; q < dependents_; ++q) {
        const std::size_t k = dependent_[q];
        double residual = -problem_->eq_rhs[k];
        for (std::size_t i = 0; i < n_; ++i) {
            residual += problem_->eq_rows[at(k, i)] * x_[i];
        }
        if (std::abs(residual) > kSlackTolerance) {
            return false;
        }
    }
    return true;
}

QpStatus QpSolver::run(QpWarmStart &warm, std::uint64_t warm_key, std::size_t max_iterations) noexcept {
    for (;;) {
        const std::size_t row = pick_confirmed(warm, warm_key);
        if (row == kNone) {
            return QpStatus::kOptimal;
        }
        u_[iq_] = 0.0;
        const QpStatus status = admit(row, max_iterations);
        if (status != QpStatus::kOptimal) {
            return status;
        }
    }
}

double QpSolver::largest_entry() const noexcept {
    double most = 0.0;
    for (std::size_t i = 0; i < n_; ++i) {
        most = std::max(most, std::abs(x_[i]));
    }
    return most;
}

// x solved again from its active set: x += J1 R^-T (b - N'x), the residual taken at x itself. The method starts at
// the unconstrained minimum, about |g| / regularization (7e4 against answers near 1), and every step's rounding is
// relative to that, so x carries errors past kSlackTolerance that a redundant row reads as a violation nothing can
// mend (step4 §5.5). At most once per active set: x_fresh_ stands until x or the set changes.
void QpSolver::refresh_x() noexcept {
    QpVector w{};
    for (std::size_t c = 0; c < iq_; ++c) {
        double sum = active_residual(c);
        for (std::size_t p = 0; p < c; ++p) {
            sum -= r_[at(p, c)] * w[p];
        }
        w[c] = sum / r_[at(c, c)];
    }
    for (std::size_t i = 0; i < n_; ++i) {
        for (std::size_t c = 0; c < iq_; ++c) {
            x_[i] += j_[at(i, c)] * w[c];
        }
    }
    x_fresh_ = true;
}

// What the active constraint at `position` still misses by at x_, in the method's >= form.
double QpSolver::active_residual(std::size_t position) const noexcept {
    const std::size_t id = active_[position];
    if (position >= equalities_active_) {
        return -slack(id - kMaxEqualities);
    }
    double value = problem_->eq_rhs[id];
    for (std::size_t i = 0; i < n_; ++i) {
        value -= problem_->eq_rows[at(id, i)] * x_[i];
    }
    return value;
}

// The next violated row. One violated by less than the start's rounding could explain stands only on a fresh x:
// refreshed, then picked again (a hint offered to the stale x is offered again).
std::size_t QpSolver::pick_confirmed(const QpWarmStart &warm, std::uint64_t warm_key) noexcept {
    const std::uint32_t offered = hints_offered_;
    const std::size_t row = pick_violated(warm, warm_key);
    if (x_fresh_ || row == kNone || slack(row) < -doubtful_) {
        return row;
    }
    refresh_x();
    hints_offered_ = offered;
    return pick_violated(warm, warm_key);
}

// No step can mend `row`: its normal is in the active normals' span with no multiplier to give way. That proves the
// problem infeasible only if the row is violated at a fresh x. A row met there, with nothing moved for it yet, was
// rounding: the state is as it was picked, and the method goes on.
QpStatus QpSolver::confirm_infeasible(std::size_t row, bool moved) noexcept {
    if (!x_fresh_) {
        refresh_x();
    }
    const bool met = slack(row) >= -kSlackTolerance;
    return met && !moved ? QpStatus::kOptimal : QpStatus::kInfeasible;
}

// Step 2 of the method for one violated inequality: partial steps drop blocking
// constraints until a full step makes the row active. kOptimal here means admitted (or found met after all).
QpStatus QpSolver::admit(std::size_t row, std::size_t max_iterations) noexcept {
    load_normal(row);
    for (bool moved = false;; moved = true) {
        if (iterations_ >= max_iterations) {
            return QpStatus::kCapped;
        }
        ++iterations_;
        compute_direction();
        double t1 = kInf;
        const std::size_t blocking = blocking_constraint(t1);
        const double t2 = full_step(row);
        const bool primal = t2 != kInf;
        if (t1 == kInf && t2 == kInf) {
            return confirm_infeasible(row, moved);
        }
        if (t2 <= t1) {
            take_step(t2, true);
            active_[iq_] = kMaxEqualities + row;
            return add_constraint() ? QpStatus::kOptimal : QpStatus::kInfeasible;
        }
        take_step(t1, primal);
        drop_constraint(blocking);
    }
}

// The step that makes `row` active, or infinity when the row's normal lies (to kDependentRatio)
// in the span of the active normals: then only a dual step is possible.
double QpSolver::full_step(std::size_t row) const noexcept {
    double free_sq = 0.0;
    double all_sq = 0.0;
    double z_n = 0.0;
    for (std::size_t i = 0; i < n_; ++i) {
        all_sq += d_[i] * d_[i];
        free_sq += i >= iq_ ? d_[i] * d_[i] : 0.0;
        z_n += z_[i] * normal_[i];
    }
    const bool primal = free_sq > kDependentRatio * kDependentRatio * all_sq && z_n > 0.0;
    return primal ? -slack(row) / z_n : kInf;
}

double QpSolver::slack(std::size_t row) const noexcept {
    double value = problem_->in_rhs[row];
    const std::size_t begin = row_begin_[row];
    const std::size_t end = row_end_[row];
    if (end - begin == 3) {  // a thruster block: unrolled, the same order as the loop below
        const auto &a = problem_->in_rows;
        value -= a[at(row, begin)] * x_[begin];
        value -= a[at(row, begin + 1)] * x_[begin + 1];
        value -= a[at(row, begin + 2)] * x_[begin + 2];
        return value;
    }
    for (std::size_t i = begin; i < end; ++i) {
        value -= problem_->in_rows[at(row, i)] * x_[i];
    }
    return value;
}

// Every row's slack over its own span, in slack()'s order (bit-identical to it); an active row reads
// +infinity, so the scan for the most violated row needs no test of membership.
void QpSolver::compute_slacks() noexcept {
    for (std::size_t r = 0; r < run_count_; ++r) {
        run_slacks(runs_[r]);
    }
    for (std::size_t p = equalities_active_; p < iq_; ++p) {
        slacks_[active_[p] - kMaxEqualities] = kInf;
    }
}

// One run's slacks: a wide row as slack() sums it; a block's rows with its three x values held, each row
// subtracting in slack()'s order, so the values are the same bits.
void QpSolver::run_slacks(const RowRun &run) noexcept {
    if (run.wide) {
        slacks_[run.begin] = slack(run.begin);
        return;
    }
    const double x0 = x_[run.block];
    const double x1 = x_[run.block + 1];
    const double x2 = x_[run.block + 2];
    for (std::size_t row = run.begin; row < run.end; ++row) {
        double value = problem_->in_rhs[row];
        value -= run_coef_[0][row] * x0;
        value -= run_coef_[1][row] * x1;
        value -= run_coef_[2][row] * x2;
        slacks_[row] = value;
    }
}

bool QpSolver::is_active(std::size_t row) const noexcept {
    for (std::size_t p = equalities_active_; p < iq_; ++p) {
        if (active_[p] == kMaxEqualities + row) {
            return true;
        }
    }
    return false;
}

// The warm start's first still-violated row not yet offered in this solve, else the most violated (lowest index on
// ties).
std::size_t QpSolver::pick_violated(const QpWarmStart &warm, std::uint64_t warm_key) noexcept {
    if (warm.key == warm_key) {
        for (std::size_t w = 0; w < warm.count; ++w) {
            const std::size_t row = warm.rows[w];
            const std::uint32_t bit = std::uint32_t{1} << w;
            if ((hints_offered_ & bit) == 0U && row < problem_->inequalities && !is_active(row) &&
                slack(row) < -kSlackTolerance) {
                hints_offered_ |= bit;
                return row;
            }
        }
    }
    compute_slacks();
    std::size_t worst = kNone;
    double worst_slack = -kSlackTolerance;
    for (std::size_t row = 0; row < problem_->inequalities; ++row) {
        const double s = slacks_[row];
        if (s < worst_slack) {
            worst = row;
            worst_slack = s;
        }
    }
    return worst;
}

// The constraint's normal in the method's >= form: -A_row (A x <= b).
void QpSolver::load_normal(std::size_t row) noexcept {
    for (std::size_t i = 0; i < n_; ++i) {
        normal_[i] = -problem_->in_rows[at(row, i)];
    }
    normal_begin_ = row_begin_[row];
    normal_end_ = row_end_[row];
}

// d = J' n; z = J2 d2 (the primal direction); r = R^-1 d1 (the dual direction).
void QpSolver::compute_direction() noexcept {
    // d = J' n over the normal's span (zeros outside it), each d_i summed in ascending k as a plain dot
    // product would; J is read along its rows, so the loop over i runs side by side.
    for (std::size_t i = 0; i < n_; ++i) {
        d_[i] = 0.0;
    }
    for (std::size_t k = normal_begin_; k < normal_end_; ++k) {
        const double nk = normal_[k];
        for (std::size_t i = 0; i < n_; ++i) {
            d_[i] += j_[at(k, i)] * nk;
        }
    }
    for (std::size_t i = 0; i < n_; ++i) {
        double sum = 0.0;
        for (std::size_t c = iq_; c < n_; ++c) {
            sum += j_[at(i, c)] * d_[c];
        }
        z_[i] = sum;
    }
    for (std::size_t step = 0; step < iq_; ++step) {
        const std::size_t i = iq_ - 1 - step;
        double sum = d_[i];
        for (std::size_t c = i + 1; c < iq_; ++c) {
            sum -= r_[at(i, c)] * r_step_[c];
        }
        r_step_[i] = sum / r_[at(i, i)];
    }
}

// The active inequality whose multiplier reaches zero first along the dual step, with that step in t1.
std::size_t QpSolver::blocking_constraint(double &t1) const noexcept {
    std::size_t blocking = kNone;
    for (std::size_t p = equalities_active_; p < iq_; ++p) {
        if (r_step_[p] > 0.0) {
            const double ratio = u_[p] / r_step_[p];
            if (ratio < t1) {
                t1 = ratio;
                blocking = p;
            }
        }
    }
    return blocking;
}

void QpSolver::take_step(double t, bool primal) noexcept {
    x_fresh_ = x_fresh_ && !primal;
    if (primal) {
        for (std::size_t i = 0; i < n_; ++i) {
            x_[i] += t * z_[i];
        }
    }
    for (std::size_t p = 0; p < iq_; ++p) {
        u_[p] -= t * r_step_[p];
    }
    u_[iq_] += t;
}

// Rotates d so that only its first iq_ + 1 entries remain, then appends it to R.
bool QpSolver::add_constraint() noexcept {
    x_fresh_ = false;
    for (std::size_t c = n_ - 1; c > iq_ && c >= 1; --c) {
        Givens g{};
        double h = 0.0;
        if (!givens(d_[c - 1], d_[c], g, h)) {
            continue;
        }
        d_[c] = 0.0;
        d_[c - 1] = h;
        rotate_columns(j_, c - 1, n_, g);
    }
    ++iq_;
    for (std::size_t i = 0; i < iq_; ++i) {
        r_[at(i, iq_ - 1)] = d_[i];
    }
    const double pivot = std::abs(d_[iq_ - 1]);
    if (pivot <= std::numeric_limits<double>::epsilon() * r_norm_) {
        return false;
    }
    r_norm_ = pivot > r_norm_ ? pivot : r_norm_;
    return true;
}

// Removes the active constraint at `position`, keeping the candidate's multiplier.
void QpSolver::drop_constraint(std::size_t position) noexcept {
    x_fresh_ = false;
    for (std::size_t p = position; p + 1 < iq_; ++p) {
        active_[p] = active_[p + 1];
        u_[p] = u_[p + 1];
        for (std::size_t row = 0; row < n_; ++row) {
            r_[at(row, p)] = r_[at(row, p + 1)];
        }
    }
    active_[iq_ - 1] = active_[iq_];
    u_[iq_ - 1] = u_[iq_];
    u_[iq_] = 0.0;
    for (std::size_t row = 0; row < n_; ++row) {
        r_[at(row, iq_ - 1)] = 0.0;
    }
    --iq_;
    rotate_out(position);
}

// Restores R to upper triangular after a column left it, rotating J alike.
void QpSolver::rotate_out(std::size_t position) noexcept {
    for (std::size_t c = position; c < iq_; ++c) {
        Givens g{};
        double h = 0.0;
        if (!givens(r_[at(c, c)], r_[at(c + 1, c)], g, h)) {
            continue;
        }
        r_[at(c + 1, c)] = 0.0;
        r_[at(c, c)] = h;
        for (std::size_t k = c + 1; k < iq_; ++k) {
            const double t1 = r_[at(c, k)];
            const double t2 = r_[at(c + 1, k)];
            r_[at(c, k)] = (t1 * g.cc) + (t2 * g.ss);
            r_[at(c + 1, k)] = (g.xny * (t1 + r_[at(c, k)])) - t2;
        }
        rotate_columns(j_, c, n_, g);
    }
}

void QpSolver::remember(QpWarmStart &warm, std::uint64_t warm_key) const noexcept {
    warm.key = warm_key;
    warm.count = 0;
    for (std::size_t p = equalities_active_; p < iq_; ++p) {
        warm.rows[warm.count] = static_cast<std::uint16_t>(active_[p] - kMaxEqualities);
        ++warm.count;
    }
}

}  // namespace exosuit
