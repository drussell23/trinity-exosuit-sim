// estop_thread_test.cpp -- an E-stop from another thread reaches a control loop
// running on its own thread. The tsan preset runs this to prove the only shared
// state, the lock-free stop flag, is race-free. One stop is not proof enough: with the flag made an ordinary bool,
// ThreadSanitizer saw it in 53 runs of 60 at -O0 and 24 at -O1. Asked 100 times, each of a new suit, it saw it in all 60.
#include "check.hpp"
#include "fixture.hpp"

#include "exosuit/safety_limiter.hpp"

#include <atomic>
#include <cstdint>
#include <thread>

namespace {

constexpr int kStops = 100;

// Flies until the stop latches, or far longer than any stop takes to arrive.
exosuit_mode fly_until_stopped(exosuit::SafetyLimiter &limiter, std::atomic<bool> &running) {
    std::uint64_t now = 0;
    exosuit_mode mode = EXOSUIT_MODE_UNSPECIFIED;
    for (std::uint64_t seq = 1; seq < 10'000'000 && mode != EXOSUIT_MODE_STOPPED; ++seq) {
        now += exosuit::test::kTickNs;
        const exosuit_thrust_command c = exosuit::test::command(seq, exosuit::kUp * exosuit::test::hover_n());
        mode = limiter.evaluate(exosuit::test::state_at(50.0), &c, now).mode;
        running.store(true, std::memory_order_release);
    }
    return mode;
}

exosuit_mode stop_from_another_thread() {
    exosuit_envelope_fault fault{};
    auto limiter = exosuit::SafetyLimiter::create(exosuit::test::arming(), fault);
    std::atomic<bool> running{false};
    exosuit_mode final_mode = EXOSUIT_MODE_UNSPECIFIED;
    std::thread control([&] { final_mode = fly_until_stopped(*limiter, running); });
    while (!running.load(std::memory_order_acquire)) {
        std::this_thread::yield();
    }
    limiter->request_estop();
    control.join();
    return final_mode;
}

}  // namespace

int main() {
    for (int i = 0; i < kStops; ++i) {
        exosuit::test::check(stop_from_another_thread() == EXOSUIT_MODE_STOPPED, "stop requested from another thread latched");
    }
    return exosuit::test::finish("estop_thread_test");
}
