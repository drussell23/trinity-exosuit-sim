// timing_test.cpp -- evaluate() and the allocator fit their real-time budgets (release builds only).
// An allocator tick is allocate() plus authority(): three stages and the fourteen authority LPs (solved every tick:
// each tick's levers differ, so step 3's authority cache never serves it), and the
// workload includes cold fault transitions (a boot out, a palm out, each a new warm key) with demand near
// saturation (step 2, lock 5). evaluate() is the whole step 3 pipeline around them (lock 5 of step 3): the same
// cold transitions, in both geometries, near saturation and the ceiling. Those budgets are judged on the thread's
// CPU time, which a desktop scheduler's preemption (milliseconds, now and then) cannot inflate; the wall clock is
// printed beside it. The screen-only paths (stopped, a stalled clock) never reach the allocator and keep the
// 10 us budget. Each checks the 99.9th percentile and the mean, so one slow outlier from the OS cannot hide a
// regression. A slow moment of the machine can still slow twenty ticks, enough to move a p99.9, so every evaluate() tick
// that is judged against the 300 us is timed once in each of kRounds rounds, seconds apart, and judged on its fastest. The
// rounds do the same work, checked to the bit, so a tick that is slow by its own work is slow in all of them; one that
// was interrupted is not. The ticks a fault strikes on are judged again alone (799, so their p99.9 is the slowest one).
#include "allocator_fixture.hpp"
#include "check.hpp"
#include "fixture.hpp"
#include "workload.hpp"

#include "exosuit/allocation_geometry.hpp"
#include "exosuit/allocator.hpp"
#include "exosuit/safety_limiter.hpp"
#include "exosuit/stance_balance.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <ctime>
#include <iostream>
#include <memory>
#include <numeric>
#include <string_view>
#include <utility>
#include <vector>

namespace {

// This thread's CPU time in nanoseconds (POSIX; the suit's control core has no other load).
std::int64_t thread_cpu_ns() noexcept {
    timespec now{};
    clock_gettime(CLOCK_THREAD_CPUTIME_ID, &now);
    return (static_cast<std::int64_t>(now.tv_sec) * 1'000'000'000) + now.tv_nsec;
}

constexpr std::int64_t kScreenBudgetNs = 10'000;      // a tick that never reaches the allocator
constexpr std::int64_t kEvaluateBudgetNs = 300'000;   // the whole pipeline (step 3 lock 5)
constexpr std::size_t kScreenCalls = 200'000;
constexpr std::size_t kEvaluateCalls = 20'000;
constexpr std::chrono::nanoseconds kAllocatorBudget{300'000};  // 300 us per allocator tick
constexpr std::size_t kAllocatorTicks = 20'000;
constexpr std::size_t kRounds = 3;  // times each evaluate() tick is timed
using exosuit::test::kFaultPeriod;  // ticks between mask changes: every one a cold start

// The demand for tick i: near saturation, with torque, under the mask of its fault window.
exosuit_allocation_request demand(exosuit_allocation_request req, std::size_t i) noexcept {
    constexpr std::array<std::uint64_t, 4> kMasks{0U, 1U, 0U, 4U};  // healthy, boot_l out, healthy, palm_l out
    const auto phase = static_cast<double>(i);
    req.mask = kMasks[(i / kFaultPeriod) % kMasks.size()];
    req.force_n = exosuit::Vec3{.x = 60.0 * std::sin(phase * 0.05), .y = 1900.0 + (150.0 * std::sin(phase * 0.02)),
                                .z = 40.0 * std::cos(phase * 0.04)};
    req.torque_nm = exosuit::Vec3{.x = 30.0 * std::sin(phase * 0.07), .y = 10.0, .z = -20.0 * std::cos(phase * 0.03)};
    return req;
}

struct AllocatorSamples {
    std::vector<std::int64_t> ns;
    std::vector<std::int64_t> wall_ns;
    std::size_t max_iterations = 0;
    std::size_t capped = 0;  // a capped solve is fast because it gave up: never allowed here
};

AllocatorSamples measure_allocator(exosuit::Allocator &allocator) {
    AllocatorSamples out{.ns = std::vector<std::int64_t>(kAllocatorTicks),
                         .wall_ns = std::vector<std::int64_t>(kAllocatorTicks)};
    exosuit_allocation_request req = exosuit::test::hover_request();
    for (std::size_t i = 0; i < kAllocatorTicks; ++i) {
        req = demand(req, i);
        const auto start = std::chrono::steady_clock::now();
        const std::int64_t cpu_start = thread_cpu_ns();
        const exosuit_allocation_result r = allocator.allocate(req);
        exosuit_authority_request q = exosuit::test::authority_request(40.0, req.mask);
        for (std::size_t k = 0; k < exosuit::kThrusterSlots; ++k) {  // a new geometry each tick: never the cache
            exosuit::slot_state(q.thrusters, k).lever_m = exosuit::slot_state(q.thrusters, k).lever_m + exosuit::test::limb_drift(i, k);
        }
        const exosuit_authority_result a = allocator.authority(q);
        out.ns[i] = thread_cpu_ns() - cpu_start;
        out.wall_ns[i] = (std::chrono::steady_clock::now() - start).count();
        out.max_iterations = std::max<std::size_t>({out.max_iterations, r.iterations, a.iterations});
        constexpr std::uint64_t kCapped = std::uint64_t{1} << EXOSUIT_ALLOCATION_FLAG_CAPPED;
        out.capped += ((r.flags_mask | a.flags_mask) & kCapped) != 0U ? 1U : 0U;
        req.actual = r.setpoints;
        req.previous = r.setpoints;
    }
    return out;
}

std::int64_t p999_of(std::vector<std::int64_t> &samples) {
    const std::size_t index = samples.size() * 999 / 1000;
    std::nth_element(samples.begin(), samples.begin() + static_cast<std::ptrdiff_t>(index), samples.end());
    return samples[index];
}

void check_allocator() {
    auto allocator = std::make_unique<exosuit::Allocator>(exosuit::test::flight_config(), exosuit::test::kControlDt);
    AllocatorSamples s = measure_allocator(*allocator);
    const auto mean = std::accumulate(s.ns.begin(), s.ns.end(), std::int64_t{0}) / static_cast<std::int64_t>(s.ns.size());
    const auto worst = *std::max_element(s.ns.begin(), s.ns.end());
    const std::int64_t p999 = p999_of(s.ns);
    const std::int64_t wall_p999 = p999_of(s.wall_ns);
    std::cerr << "allocator tick (thread CPU): mean " << mean << " ns, p99.9 " << p999 << " ns, max " << worst
              << " ns, budget " << kAllocatorBudget.count() << " ns; wall p99.9 " << wall_p999
              << " ns; most solver iterations in a call " << s.max_iterations << '\n';
    exosuit::test::check(p999 < kAllocatorBudget.count(), "allocator p99.9 within budget");
    exosuit::test::check(s.capped == 0, "no allocator tick hit the iteration cap");
}

struct Samples {
    std::vector<std::int64_t> cpu_ns;
    std::vector<std::int64_t> wall_ns;
    double lift_sum_n = 0.0;     // of every tick's output: equal in two rounds that did the same work
    std::size_t accused = 0;     // ticks whose mask is not the slots the workload failed: it must be 0, or it times another suit
    std::size_t solved_now = 0;  // ticks whose authority was solved at the live pose (deadband used 0): forced
};

std::int64_t mean_of(const std::vector<std::int64_t> &v) {
    return std::accumulate(v.begin(), v.end(), std::int64_t{0}) / static_cast<std::int64_t>(v.size());
}

// Prints the samples' mean, p99.9 and max (thread CPU) and the wall p99.9; returns {mean, p99.9}.
std::pair<std::int64_t, std::int64_t> report(std::string_view what, Samples &s) {
    const std::int64_t mean = mean_of(s.cpu_ns);
    const std::int64_t worst = *std::max_element(s.cpu_ns.begin(), s.cpu_ns.end());
    const std::int64_t p999 = p999_of(s.cpu_ns);
    std::cerr << what << " (thread CPU): mean " << mean << " ns, p99.9 " << p999 << " ns, max " << worst
              << " ns; wall p99.9 " << p999_of(s.wall_ns) << " ns\n";
    return {mean, p999};
}

void judge(std::string_view what, Samples &s, std::int64_t budget_ns) {
    const auto [mean, p999] = report(what, s);
    std::cerr << "  budget " << budget_ns << " ns; solved at the live pose on " << s.solved_now << " of "
              << s.cpu_ns.size() << " ticks\n";
    exosuit::test::check(mean < budget_ns && p999 < budget_ns, what);
    exosuit::test::check(s.accused == 0, "the workload's healthy thrusters are never masked");
}

// The workloads evaluate() is timed on: step 3's (limbs still, or drifting), step 4's T2-T3 arm swing, and the swing with
// two thrusters lost in one tick, or on contact with the floor (step 5).
enum class Workload : std::uint8_t { kStill, kDrifting, kSwing, kSwingFaults, kSwingDoubleFaults, kLanding };

exosuit_suit_state workload(Workload w, std::size_t i, exosuit_thruster_geometry geometry) {
    switch (w) {
    case Workload::kSwing: return exosuit::test::swing_state(i, exosuit::test::Faults::kNone);
    case Workload::kSwingFaults: return exosuit::test::swing_state(i, exosuit::test::Faults::kSingle);
    case Workload::kSwingDoubleFaults: return exosuit::test::swing_state(i, exosuit::test::Faults::kDouble);
    case Workload::kLanding: return exosuit::test::landing_state(i);
    default: return exosuit::test::workload_state(i, geometry, w == Workload::kDrifting);
    }
}

std::uint64_t unhealthy(const exosuit_suit_state &s) {
    std::uint64_t mask = 0;
    for (std::size_t k = 0; k < exosuit::kThrusterSlots; ++k) {
        mask |= exosuit::slot_state(s.thrusters, k).healthy ? 0U : std::uint64_t{1} << k;
    }
    return mask;
}

Samples measure_evaluate(exosuit_thruster_geometry geometry, Workload w = Workload::kStill) {
    exosuit::test::Suit suit(exosuit::test::arming(geometry));
    Samples out{.cpu_ns = std::vector<std::int64_t>(kEvaluateCalls), .wall_ns = std::vector<std::int64_t>(kEvaluateCalls)};
    std::uint64_t now = 0;
    for (std::size_t i = 0; i < kEvaluateCalls; ++i) {
        const exosuit_suit_state s = workload(w, i, geometry);
        if (i % kFaultPeriod == 0) {
            (void)suit.reset_estop(workload(w, i - (i % (2 * kFaultPeriod)), geometry));  // healthy: unlatch
        }
        now += exosuit::test::kTickNs;
        const exosuit_thrust_command c = w == Workload::kLanding ? exosuit::test::landing_command(i) : exosuit::test::workload_command(i);
        const auto start = std::chrono::steady_clock::now();
        const std::int64_t cpu_start = thread_cpu_ns();
        const exosuit_safety_status status = suit.evaluate(s, &c, now);
        out.cpu_ns[i] = thread_cpu_ns() - cpu_start;
        out.wall_ns[i] = (std::chrono::steady_clock::now() - start).count();
        out.lift_sum_n += status.thrust_n.y;
        out.accused += status.thruster_fault_mask != unhealthy(s) ? 1U : 0U;
        out.solved_now += status.authority_deadband_used_nm == 0.0 ? 1U : 0U;
    }
    return out;
}

// A workload judged on each tick's fastest round: over every tick, and, if it has faults to judge, over its fault ticks
// alone (T3, step4 §9.1), where the new mask is solved at the live pose.
struct Gate {
    std::string_view every_tick;
    std::string_view fault_ticks;  // empty: not judged alone
    exosuit_thruster_geometry geometry = EXOSUIT_THRUSTER_GEOMETRY_LIVE;
    Workload workload = Workload::kStill;
    Samples fastest{};              // each tick's fastest round
    std::int64_t once_p999_ns = 0;  // the first round alone: printed, not judged
};

void add_round(Gate &gate, std::size_t round) {
    Samples s = measure_evaluate(gate.geometry, gate.workload);
    if (round == 0) {
        gate.fastest = s;
        gate.once_p999_ns = p999_of(s.cpu_ns);
        return;
    }
    Samples &best = gate.fastest;
    exosuit::test::check(s.lift_sum_n == best.lift_sum_n && s.accused == best.accused && s.solved_now == best.solved_now,
                         "every round does the same work");
    const auto faster = [](std::int64_t a, std::int64_t b) { return std::min(a, b); };
    std::transform(best.cpu_ns.begin(), best.cpu_ns.end(), s.cpu_ns.begin(), best.cpu_ns.begin(), faster);
    std::transform(best.wall_ns.begin(), best.wall_ns.end(), s.wall_ns.begin(), best.wall_ns.begin(), faster);
}

void judge_fault_ticks(const Gate &gate, std::int64_t budget_ns) {
    std::vector<std::int64_t> ns;  // the ticks a mask changed on
    for (std::size_t i = kFaultPeriod; i < gate.fastest.cpu_ns.size(); i += kFaultPeriod) {
        ns.push_back(gate.fastest.cpu_ns[i]);
    }
    const std::int64_t p999 = p999_of(ns);
    std::cerr << gate.fault_ticks << " (thread CPU, fastest of " << kRounds << "): " << ns.size() << " fault ticks, p99.9 "
              << p999 << " ns; budget " << budget_ns << " ns\n";
    exosuit::test::check(p999 < budget_ns, gate.fault_ticks);
}

void judge_gate(Gate &gate, std::int64_t budget_ns) {
    if (!gate.fault_ticks.empty()) {
        judge_fault_ticks(gate, budget_ns);  // first: p999_of() reorders the samples
    }
    judge(gate.every_tick, gate.fastest, budget_ns);
    std::cerr << "  fastest of " << kRounds << " rounds; first round alone, p99.9 " << gate.once_p999_ns << " ns\n";
}

// Every gate once in each round, so that a tick's rounds are seconds apart. T1 is "evaluate() live"; T2 the arm swing; T3
// the swing with the fault cycle (step4 §9.1); T4 the landing (step 5).
void check_evaluate() {
    std::array<Gate, 6> gates{{
        {.every_tick = "evaluate() live", .fault_ticks = {}},
        {.every_tick = "evaluate() point mass", .fault_ticks = {}, .geometry = EXOSUIT_THRUSTER_GEOMETRY_POINT_MASS},
        {.every_tick = "T2 evaluate() live, arm swing", .fault_ticks = {}, .workload = Workload::kSwing},
        {.every_tick = "T3 evaluate() live, arm swing with faults", .fault_ticks = "T3 fault ticks", .workload = Workload::kSwingFaults},
        {.every_tick = "T3 evaluate() live, arm swing with double faults", .fault_ticks = "T3 double fault ticks",
         .workload = Workload::kSwingDoubleFaults},
        {.every_tick = "T4 evaluate() live, touching down with faults", .fault_ticks = "T4 fault ticks", .workload = Workload::kLanding},
    }};
    for (std::size_t round = 0; round < kRounds; ++round) {
        for (Gate &gate : gates) {
            add_round(gate, round);
        }
    }
    for (Gate &gate : gates) {
        judge_gate(gate, kEvaluateBudgetNs);
    }
}

// Ticks that stop at the screen: the e-stop held, or the clock standing still.
Samples measure_screen(bool stopped) {
    exosuit::test::Suit suit;
    Samples out{.cpu_ns = std::vector<std::int64_t>(kScreenCalls), .wall_ns = std::vector<std::int64_t>(kScreenCalls)};
    const exosuit_suit_state s = exosuit::test::state_at(50.0);
    const exosuit_thrust_command c = exosuit::test::command(1, exosuit::kUp * 980.0);
    (void)suit.evaluate(s, &c, exosuit::test::kTickNs);
    if (stopped) {
        suit.request_estop();
    }
    for (std::size_t i = 0; i < kScreenCalls; ++i) {
        const auto start = std::chrono::steady_clock::now();
        const std::int64_t cpu_start = thread_cpu_ns();
        (void)suit.evaluate(s, &c, exosuit::test::kTickNs);  // the same instant: a stalled clock
        out.cpu_ns[i] = thread_cpu_ns() - cpu_start;
        out.wall_ns[i] = (std::chrono::steady_clock::now() - start).count();
    }
    return out;
}

// The balance runs in the same tick, after evaluate(): its cost is added to that tick's budget, so it must be next to nothing.
void check_stance() {
    exosuit_envelope_fault fault{};
    auto balance = exosuit::StanceBalance::create({.envelope = exosuit::test::envelope(), .vehicle = exosuit::test::vehicle(),
                                                   .params = exosuit::test::stance_params(), .control_dt_s = exosuit::test::kControlDt,}, fault);
    Samples out{.cpu_ns = std::vector<std::int64_t>(kEvaluateCalls), .wall_ns = std::vector<std::int64_t>(kEvaluateCalls)};
    for (std::size_t i = 0; i < kEvaluateCalls; ++i) {
        const exosuit::test::Standing t = exosuit::test::standing_tick(i);
        const auto start = std::chrono::steady_clock::now();
        const std::int64_t cpu_start = thread_cpu_ns();
        out.lift_sum_n += balance->step(t.state, t.status, t.stance, (i + 1) * exosuit::test::kTickNs).ankle_l.torque_nm;
        out.cpu_ns[i] = thread_cpu_ns() - cpu_start;
        out.wall_ns[i] = (std::chrono::steady_clock::now() - start).count();
    }
    const auto [mean, p999] = report("standing balance step", out);
    exosuit::test::check(mean < kScreenBudgetNs && p999 < kScreenBudgetNs && std::isfinite(out.lift_sum_n), "the balance within 10 us");
}

}  // namespace

int main() {
    check_stance();
    check_allocator();
    // Step 4's headroom (reported, not judged): moving limbs, so every tick misses the authority cache and
    // solves warm from its mask's own sets, with the same cold fault cycle.
    Samples moving = measure_evaluate(EXOSUIT_THRUSTER_GEOMETRY_LIVE, Workload::kDrifting);
    (void)report("evaluate() live, moving limbs (every tick a cache miss)", moving);
    check_evaluate();
    Samples stopped = measure_screen(true);
    judge("evaluate() stopped", stopped, kScreenBudgetNs);
    Samples stalled = measure_screen(false);
    judge("evaluate() clock stalled", stalled, kScreenBudgetNs);
    return exosuit::test::finish("timing_test");
}
