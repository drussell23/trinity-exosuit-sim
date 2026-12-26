// timing_test.cpp -- evaluate() and the allocator fit their real-time budgets (release builds only).
// An allocator tick is allocate() plus authority(): three stages and the fourteen authority LPs (solved every tick:
// each tick's levers differ, so step 3's authority cache never serves it), and the
// workload includes cold fault transitions (a boot out, a palm out, each a new warm key) with demand near
// saturation (step 2, lock 5). evaluate() is the whole step 3 pipeline around them (lock 5 of step 3): the same
// cold transitions, in both geometries, near saturation and the ceiling. Those budgets are judged on the thread's
// CPU time, which a desktop scheduler's preemption (milliseconds, now and then) cannot inflate; the wall clock is
// printed beside it. The screen-only paths (stopped, a stalled clock) never reach the allocator and keep the
// 10 us budget. Each checks the 99.9th percentile and the mean, so one slow outlier from the OS cannot hide a
// regression and cannot fake one either.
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
}

// T3 (step4 §9.1): also judged over the fault ticks alone, where the new mask is solved at the live pose.
void judge_fault_ticks(std::string_view what, Samples &s, std::int64_t budget_ns) {
    const std::int64_t worst = *std::max_element(s.fault_cpu_ns.begin(), s.fault_cpu_ns.end());
    const std::int64_t p999 = p999_of(s.fault_cpu_ns);
    std::cerr << what << " (thread CPU): " << s.fault_cpu_ns.size() << " fault ticks, p99.9 " << p999 << " ns, max "
              << worst << " ns; budget " << budget_ns << " ns\n";
    exosuit::test::check(p999 < budget_ns, what);
}

// The workloads evaluate() is timed on: step 3's (limbs still, or drifting) and step 4's T2-T3 arm swing.
enum class Workload : std::uint8_t { kStill, kDrifting, kSwing, kSwingFaults };

exosuit_suit_state workload(Workload w, std::size_t i, exosuit_thruster_geometry geometry) {
    switch (w) {
    case Workload::kSwing: return exosuit::test::swing_state(i, false);
    case Workload::kSwingFaults: return exosuit::test::swing_state(i, true);
    default: return exosuit::test::workload_state(i, geometry, w == Workload::kDrifting);
    }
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
        const exosuit_thrust_command c = exosuit::test::workload_command(i);
        const auto start = std::chrono::steady_clock::now();
        const std::int64_t cpu_start = thread_cpu_ns();
        const exosuit_safety_status status = suit.evaluate(s, &c, now);
        out.cpu_ns[i] = thread_cpu_ns() - cpu_start;
        out.wall_ns[i] = (std::chrono::steady_clock::now() - start).count();
        out.solved_now += status.authority_deadband_used_nm == 0.0 ? 1U : 0U;
        if (i % kFaultPeriod == 0 && i > 0) {
            out.fault_cpu_ns.push_back(out.cpu_ns[i]);
        }
    }
    return out;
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
    Samples swing_faults = measure_evaluate(EXOSUIT_THRUSTER_GEOMETRY_LIVE, Workload::kSwingFaults);
    judge("T3 evaluate() live, arm swing with faults", swing_faults, kEvaluateBudgetNs);
    judge_fault_ticks("T3 fault ticks", swing_faults, kEvaluateBudgetNs);
    Samples stopped = measure_screen(true);
    judge("evaluate() stopped", stopped, kScreenBudgetNs);
    Samples stalled = measure_screen(false);
    judge("evaluate() clock stalled", stalled, kScreenBudgetNs);
    return exosuit::test::finish("timing_test");
}
