// timing_test.cpp -- evaluate() and the allocator fit their real-time budgets (release builds only).
// An allocator tick is allocate() plus authority(): three stages and the fourteen authority LPs (solved every tick:
// each tick's levers differ, so step 3's authority cache never serves it), and the
// workload includes cold fault transitions (a boot out, a palm out, each a new warm key) with demand near
// saturation (step 2, lock 5). evaluate() is the whole step 3 pipeline around them (lock 5 of step 3): the same
// cold transitions, in both geometries, near saturation and the ceiling. Those budgets are judged on the thread's
// CPU time, which a desktop scheduler's preemption (milliseconds, now and then) cannot inflate; the wall clock is
// printed beside it. The screen-only paths (stopped, a stalled clock) never reach the allocator and keep the
// 10 us budget. Each checks the 99.9th percentile and the mean, so one slow outlier from the OS cannot hide a
// regression and cannot fake one either. The ticks a fault strikes on are too few for that (799, so their p99.9 is the
// slowest one): each is timed once in every one of kFaultRounds rounds, seconds apart, and judged on its fastest. A tick
// that is slow by its own work is slow in all of them; a core that slows for a moment is not.
#include "allocator_fixture.hpp"
#include "check.hpp"
#include "fixture.hpp"
#include "workload.hpp"

#include "exosuit/allocation_geometry.hpp"
#include "exosuit/allocator.hpp"
#include "exosuit/safety_limiter.hpp"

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
constexpr std::size_t kFaultRounds = 3;  // times each fault tick is timed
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
    std::vector<std::int64_t> fault_cpu_ns;  // the ticks a mask changed on (T3)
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
    Samples out{.cpu_ns = std::vector<std::int64_t>(kEvaluateCalls), .wall_ns = std::vector<std::int64_t>(kEvaluateCalls),
                .fault_cpu_ns = {}};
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
        if (i % kFaultPeriod == 0 && i > 0) {
            out.fault_cpu_ns.push_back(out.cpu_ns[i]);
        }
    }
    return out;
}

// A workload with faults in it, judged over every tick of its first round and over its fault ticks alone (T3, step4 §9.1),
// where the new mask is solved at the live pose.
struct FaultGate {
    std::string_view every_tick;
    std::string_view fault_ticks;
    Workload workload;
    Samples first{};                         // the first round
    std::vector<std::int64_t> fastest_ns{};  // each fault tick's fastest round
};

void add_round(FaultGate &gate, std::size_t round) {
    Samples s = measure_evaluate(EXOSUIT_THRUSTER_GEOMETRY_LIVE, gate.workload);
    if (round == 0) {
        gate.fastest_ns = s.fault_cpu_ns;
        gate.first = std::move(s);
        return;
    }
    exosuit::test::check(s.lift_sum_n == gate.first.lift_sum_n && s.accused == gate.first.accused &&
                             s.fault_cpu_ns.size() == gate.fastest_ns.size(), "every round does the same work");
    std::transform(gate.fastest_ns.begin(), gate.fastest_ns.end(), s.fault_cpu_ns.begin(), gate.fastest_ns.begin(),
                   [](std::int64_t a, std::int64_t b) { return std::min(a, b); });
}

void judge_faults(FaultGate &gate, std::int64_t budget_ns) {
    judge(gate.every_tick, gate.first, budget_ns);
    const std::int64_t once = *std::max_element(gate.first.fault_cpu_ns.begin(), gate.first.fault_cpu_ns.end());
    const std::int64_t worst = *std::max_element(gate.fastest_ns.begin(), gate.fastest_ns.end());
    const std::int64_t p999 = p999_of(gate.fastest_ns);
    std::cerr << gate.fault_ticks << " (thread CPU, fastest of " << kFaultRounds << "): " << gate.fastest_ns.size()
              << " fault ticks, p99.9 " << p999 << " ns, max " << worst << " ns; first round alone, max " << once
              << " ns; budget " << budget_ns << " ns\n";
    exosuit::test::check(p999 < budget_ns, gate.fault_ticks);
}

// Every gate once in each round, so that a tick's rounds are seconds apart.
void check_faults() {
    std::array<FaultGate, 3> gates{{
        {.every_tick = "T3 evaluate() live, arm swing with faults", .fault_ticks = "T3 fault ticks", .workload = Workload::kSwingFaults},
        {.every_tick = "T3 evaluate() live, arm swing with double faults", .fault_ticks = "T3 double fault ticks",
         .workload = Workload::kSwingDoubleFaults},
        {.every_tick = "T4 evaluate() live, touching down with faults", .fault_ticks = "T4 fault ticks", .workload = Workload::kLanding},
    }};
    for (std::size_t round = 0; round < kFaultRounds; ++round) {
        for (FaultGate &gate : gates) {
            add_round(gate, round);
        }
    }
    for (FaultGate &gate : gates) {
        judge_faults(gate, kEvaluateBudgetNs);
    }
}

// Ticks that stop at the screen: the e-stop held, or the clock standing still.
Samples measure_screen(bool stopped) {
    exosuit::test::Suit suit;
    Samples out{.cpu_ns = std::vector<std::int64_t>(kScreenCalls), .wall_ns = std::vector<std::int64_t>(kScreenCalls),
                .fault_cpu_ns = {}};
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

}  // namespace

int main() {
    check_allocator();
    for (const exosuit_thruster_geometry g : {EXOSUIT_THRUSTER_GEOMETRY_LIVE, EXOSUIT_THRUSTER_GEOMETRY_POINT_MASS}) {
        Samples s = measure_evaluate(g);
        judge(g == EXOSUIT_THRUSTER_GEOMETRY_LIVE ? "evaluate() live" : "evaluate() point mass", s, kEvaluateBudgetNs);
    }
    // Step 4's headroom (reported, not judged): moving limbs, so every tick misses the authority cache and
    // solves warm from its mask's own sets, with the same cold fault cycle.
    Samples moving = measure_evaluate(EXOSUIT_THRUSTER_GEOMETRY_LIVE, Workload::kDrifting);
    (void)report("evaluate() live, moving limbs (every tick a cache miss)", moving);
    // Step 4's gates (§9.1): T1 is "evaluate() live" above; T2 the arm swing; T3 the swing with the fault cycle.
    Samples swing = measure_evaluate(EXOSUIT_THRUSTER_GEOMETRY_LIVE, Workload::kSwing);
    judge("T2 evaluate() live, arm swing", swing, kEvaluateBudgetNs);
    check_faults();
    Samples stopped = measure_screen(true);
    judge("evaluate() stopped", stopped, kScreenBudgetNs);
    Samples stalled = measure_screen(false);
    judge("evaluate() clock stalled", stalled, kScreenBudgetNs);
    return exosuit::test::finish("timing_test");
}
