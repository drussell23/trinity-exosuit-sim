// alloc_test.cpp -- evaluate() and the allocator never touch the heap. Every global
// operator new in this program is counted; a burst of control ticks across every mode
// (nominal, limited, failsafe, stopped), and allocator ticks across every mask, the
// authority LPs and bad input, must not move the count.
#include "allocator_fixture.hpp"
#include "check.hpp"
#include "fixture.hpp"
#include "workload.hpp"

#include "exosuit/allocator.hpp"
#include "exosuit/safety_limiter.hpp"
#include "exosuit/stance_balance.hpp"

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cmath>
#include <cstdlib>
#include <memory>
#include <new>

// ThreadSanitizer's runtime on Linux defines operator new itself, so a second one does not link. Under it the count
// comes from the runtime's own hook, which sees every malloc as well as every new.
#ifdef __SANITIZE_THREAD__
#define EXOSUIT_COUNT_BY_HOOK 1
#elif defined(__has_feature)
#if __has_feature(thread_sanitizer)
#define EXOSUIT_COUNT_BY_HOOK 1
#endif
#endif
#ifdef EXOSUIT_COUNT_BY_HOOK
#include <sanitizer/allocator_interface.h>
#endif

namespace {
// The counter must be global: the replaced operator new is global.
std::atomic<std::size_t> g_allocations{0};  // NOLINT(cppcoreguidelines-avoid-non-const-global-variables)
}  // namespace

#ifdef EXOSUIT_COUNT_BY_HOOK
namespace {
void count_allocation(const volatile void * /*p*/, std::size_t /*size*/) {
    g_allocations.fetch_add(1, std::memory_order_relaxed);
}
void ignore_free(const volatile void * /*p*/) {}
bool start_counting() { return __sanitizer_install_malloc_and_free_hooks(count_allocation, ignore_free) != 0; }
}  // namespace
#else
// Counting replacements for the global allocation functions (test-only).
// NOLINTBEGIN(cppcoreguidelines-no-malloc,cppcoreguidelines-owning-memory,misc-new-delete-overloads,hicpp-no-malloc,misc-no-recursion,readability-inconsistent-declaration-parameter-name)
void *operator new(std::size_t size) {
    g_allocations.fetch_add(1, std::memory_order_relaxed);
    if (void *p = std::malloc(size == 0 ? 1 : size)) {
        return p;
    }
    throw std::bad_alloc();
}
void operator delete(void *p) noexcept { std::free(p); }
void operator delete(void *p, std::size_t /*size*/) noexcept { std::free(p); }
// NOLINTEND(cppcoreguidelines-no-malloc,cppcoreguidelines-owning-memory,misc-new-delete-overloads,hicpp-no-malloc,misc-no-recursion,readability-inconsistent-declaration-parameter-name)

namespace {
bool start_counting() { return true; }  // the replacements above always count
}  // namespace
#endif

namespace {

// A counter that never moved would pass every check below. Called by name: a new-expression may be optimised away.
void check_counter() {
    exosuit::test::check(start_counting(), "the allocation counter was installed");
    const std::size_t before = g_allocations.load();
    ::operator delete(::operator new(16));
    exosuit::test::check(g_allocations.load() == before + 1, "the counter sees one allocation");
}

// Allocator ticks after construction: flown feedback, every mask, authority, bad input.
void allocator_burst() {
    namespace t = exosuit::test;
    auto allocator = std::make_unique<exosuit::Allocator>(t::flight_config(), t::kControlDt);
    exosuit_allocation_request req = t::hover_request();
    const std::size_t before = g_allocations.load();
    for (std::uint64_t i = 0; i < 2'000; ++i) {
        req.mask = (i / 50) % 16;
        req.lift_limited = i % 3 == 0;
        req.lift_limit_n = t::kWeightN * static_cast<double>(i % 2);
        req.torque_nm = exosuit::Vec3{.x = 20.0 * std::sin(static_cast<double>(i) * 0.1), .y = 0.0, .z = 0.0};
        const exosuit_allocation_result r = allocator->allocate(req);
        req.actual = r.setpoints;
        req.previous = r.setpoints;
        (void)allocator->authority(t::authority_request(40.0, req.mask));
    }
    req.force_n.x = std::nan("");
    (void)allocator->allocate(req);
    exosuit::test::check(g_allocations.load() == before, "the allocator allocated on the heap");
}

// The step 3 pipeline in both geometries: allocation, A_v, the attitude loop, a cold thruster fault every
// kFaultPeriod ticks, the reset after it, and a non-finite heading that stops the suit.
void pipeline_burst(exosuit_thruster_geometry geometry) {
    namespace t = exosuit::test;
    t::Suit suit(t::arming(geometry));
    const std::size_t before = g_allocations.load();
    std::uint64_t now = 0;
    for (std::size_t i = 0; i < 4'000; ++i) {
        if (i % t::kFaultPeriod == 0) {
            (void)suit.reset_estop(t::workload_state(i - (i % (2 * t::kFaultPeriod)), geometry));
        }
        now += t::kTickNs;
        const exosuit_thrust_command c = t::workload_command(i);
        (void)suit.evaluate(t::workload_state(i, geometry), &c, now);
    }
    exosuit_thrust_command bad = t::workload_command(4'000);
    bad.heading_rad = std::nan("");
    (void)suit.evaluate(t::workload_state(4'000, geometry), &bad, now + t::kTickNs);
    t::check(g_allocations.load() == before, "evaluate() allocated on the heap in the pipeline burst");
    t::check(suit.mode() == EXOSUIT_MODE_STOPPED, "a non-finite heading stopped the suit");
}

// Touching down: every solve carries the lift limit (step 5).
void landing_burst() {
    namespace t = exosuit::test;
    t::Suit suit(t::arming(EXOSUIT_THRUSTER_GEOMETRY_LIVE));
    const std::size_t before = g_allocations.load();
    for (std::size_t i = 0; i < 2'000; ++i) {
        const exosuit_thrust_command c = t::landing_command(i);
        (void)suit.evaluate(t::landing_state(i), &c, (i + 1) * t::kTickNs);
    }
    t::check(g_allocations.load() == before, "evaluate() allocated on the heap touching down");
}

// The ankles' balance: standing, shoved about, hopping, unreadable, fallen.
void stance_burst() {
    namespace t = exosuit::test;
    exosuit_envelope_fault fault{};
    auto balance = exosuit::StanceBalance::create({.envelope = t::envelope(), .vehicle = t::vehicle(), .params = t::stance_params(),
                                                   .control_dt_s = t::kControlDt,}, fault);
    const std::size_t before = g_allocations.load();
    std::size_t released = 0;
    for (std::size_t i = 0; i < 4'000; ++i) {
        const t::Standing now = t::standing_tick(i);
        released += balance->step(now.state, now.status, now.stance, (i + 1) * t::kTickNs).released ? 1U : 0U;
    }
    t::check(g_allocations.load() == before, "the balance allocated on the heap");
    t::check(released > 1'000 && released < 4'000, "the burst both balanced and locked");
}

}  // namespace

int main() {
    check_counter();
    stance_burst();
    landing_burst();
    allocator_burst();
    pipeline_burst(EXOSUIT_THRUSTER_GEOMETRY_LIVE);
    pipeline_burst(EXOSUIT_THRUSTER_GEOMETRY_POINT_MASS);
    using exosuit::kUp;
    using exosuit::test::command;
    using exosuit::test::kTickNs;
    using exosuit::test::state_at;
    exosuit_envelope_fault fault{};
    auto limiter = exosuit::SafetyLimiter::create(exosuit::test::arming(), fault);
    exosuit_suit_state high = state_at(495.0, 15.0);
    const std::size_t before = g_allocations.load();
    std::uint64_t now = 0;
    for (std::uint64_t i = 1; i <= 20'000; ++i) {
        now += kTickNs;
        const exosuit_thrust_command c = command(i, kUp * (i % 7 == 0 ? 9000.0 : 900.0));
        const bool silent = (i / 100) % 3 == 0;
        (void)limiter->evaluate(i % 2 == 0 ? high : state_at(50.0), silent ? nullptr : &c, now);
        if (i == 15'000) {
            limiter->request_estop();
        }
    }
    high.attitude.w = 2.0;
    (void)limiter->evaluate(high, nullptr, now + kTickNs);
    exosuit::test::check(g_allocations.load() == before, "evaluate() allocated on the heap");
    exosuit::test::check(limiter->mode() == EXOSUIT_MODE_STOPPED, "the burst reached the stopped mode too");
    return exosuit::test::finish("alloc_test");
}
