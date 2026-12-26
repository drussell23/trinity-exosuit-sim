// estop_thread_test.cpp -- an E-stop from another thread reaches a control loop
// running on its own thread. The tsan preset runs this to prove the only shared
// state, the lock-free stop flag, is race-free.
#include "check.hpp"
#include "fixture.hpp"

#include "exosuit/safety_limiter.hpp"

#include <atomic>
#include <cstdint>
#include <thread>

int main() {
    using exosuit::kUp;
    using exosuit::test::command;
    exosuit_envelope_fault fault{};
    auto limiter = exosuit::SafetyLimiter::create(exosuit::test::arming(), fault);
    std::atomic<bool> running{false};
    exosuit_mode final_mode = EXOSUIT_MODE_UNSPECIFIED;
    std::thread control([&] {
        std::uint64_t now = 0;
        for (std::uint64_t seq = 1; seq < 10'000'000; ++seq) {
            now += exosuit::test::kTickNs;
            const exosuit_thrust_command c = command(seq, kUp * exosuit::test::hover_n());
            final_mode = limiter->evaluate(exosuit::test::state_at(50.0), &c, now).mode;
            running.store(true, std::memory_order_release);
            if (final_mode == EXOSUIT_MODE_STOPPED) {
                return;
            }
        }
    });
    while (!running.load(std::memory_order_acquire)) {
        std::this_thread::yield();
    }
    limiter->request_estop();
    control.join();
    exosuit::test::check(final_mode == EXOSUIT_MODE_STOPPED, "stop requested from another thread latched");
    return exosuit::test::finish("estop_thread_test");
}
