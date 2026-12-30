// ffi_test.cpp -- the C ABI: version, layout, null arguments, refusal to arm, handle lifecycle.
#include "check.hpp"
#include "fixture.hpp"

#include "exosuit/ffi.h"

#include <cstddef>
#include <cstdint>
#include <string_view>

using exosuit::test::check;
using exosuit::test::envelope;
using exosuit::test::vehicle;

namespace {

void version_and_names() {
    std::uint32_t major = 0;
    std::uint32_t minor = 0;
    check(exosuit_ffi_abi_version(&major, &minor) == EXOSUIT_STATUS_OK && major == EXOSUIT_FFI_ABI_MAJOR &&
              minor == EXOSUIT_FFI_ABI_MINOR, "ABI version");
    check(exosuit_ffi_abi_version(nullptr, &minor) == EXOSUIT_STATUS_INVALID_ARG, "null out");
    check(std::string_view(exosuit_status_name(EXOSUIT_STATUS_REFUSED)) == "refused", "status name");
    check(std::string_view(exosuit_status_name(99)) == "unknown", "unknown status");
}

void struct_sizes() {
    std::size_t size = 0;
    check(exosuit_abi_struct_size("exosuit_suit_state", &size) == EXOSUIT_STATUS_OK &&
              size == sizeof(exosuit_suit_state), "suit state size");
    check(exosuit_abi_struct_size("no_such_struct", &size) == EXOSUIT_STATUS_INVALID_ARG, "unknown struct");
    check(exosuit_abi_struct_size(nullptr, &size) == EXOSUIT_STATUS_INVALID_ARG, "null name");
}

void refuses_to_arm_and_names_the_field() {
    exosuit_safety_envelope bad = envelope();
    bad.watchdog_timeout_ms = -1.0;
    const exosuit_vehicle_params v = vehicle();
    const exosuit_flight_control_config fc = exosuit::test::flight_config();
    const exosuit_thrusters t = exosuit::test::point_mass_thrusters();
    exosuit_limiter *limiter = nullptr;
    exosuit_envelope_fault fault{};
    check(exosuit_limiter_create(&bad, &v, &fc, &t, exosuit::test::kControlDt, EXOSUIT_THRUSTER_GEOMETRY_POINT_MASS, &limiter, &fault) == EXOSUIT_STATUS_REFUSED && limiter == nullptr,
          "refused");
    check(fault.message == EXOSUIT_FAULT_ENVELOPE && fault.field == EXOSUIT_SAFETY_ENVELOPE_WATCHDOG_TIMEOUT_MS_FIELD,
          "fault names watchdog_timeout_ms");
    check(exosuit_envelope_check(&bad, &v, &fault) == EXOSUIT_STATUS_REFUSED, "check agrees");
}

void lifecycle() {
    const exosuit_safety_envelope e = envelope();
    const exosuit_vehicle_params v = vehicle();
    const exosuit_flight_control_config fc = exosuit::test::flight_config();
    const exosuit_thrusters t = exosuit::test::point_mass_thrusters();
    exosuit_limiter *limiter = nullptr;
    exosuit_envelope_fault fault{};
    check(exosuit_limiter_create(&e, &v, &fc, &t, exosuit::test::kControlDt, EXOSUIT_THRUSTER_GEOMETRY_POINT_MASS, &limiter, &fault) == EXOSUIT_STATUS_OK && limiter != nullptr, "armed");
    const exosuit_suit_state s = exosuit::test::state_at(10.0);
    exosuit_safety_status out{};
    check(exosuit_limiter_evaluate(limiter, &s, nullptr, 1, &out) == EXOSUIT_STATUS_OK, "evaluate");
    check(exosuit_limiter_evaluate(limiter, nullptr, nullptr, 2, &out) == EXOSUIT_STATUS_INVALID_ARG, "null state");
    check(exosuit_limiter_request_estop(limiter) == EXOSUIT_STATUS_OK, "estop");
    check(exosuit_limiter_reset_estop(limiter, &s) == EXOSUIT_STATUS_REFUSED, "reset refused while pending");
    check(exosuit_limiter_request_estop(nullptr) == EXOSUIT_STATUS_INVALID_ARG, "null limiter");
    exosuit_limiter_destroy(limiter);
    exosuit_limiter_destroy(nullptr);
}

// The standing balance across the same boundary: nulls, a refusal that names the field, one step, and destroyed twice over nothing.
void stance_lifecycle() {
    const exosuit_safety_envelope e = envelope();
    const exosuit_vehicle_params v = vehicle();
    exosuit_stance_params p = exosuit::test::stance_params();
    exosuit_stance *stance = nullptr;
    exosuit_envelope_fault fault{};
    const double dt = exosuit::test::kControlDt;
    check(exosuit_stance_create(&e, &v, nullptr, dt, &stance, &fault) == EXOSUIT_STATUS_INVALID_ARG, "null feet");
    p.max_torque_nm = 0.0;
    check(exosuit_stance_create(&e, &v, &p, dt, &stance, &fault) == EXOSUIT_STATUS_REFUSED && stance == nullptr &&
              fault.message == EXOSUIT_FAULT_STANCE && fault.field == EXOSUIT_STANCE_PARAMS_MAX_TORQUE_NM_FIELD, "no drive: refused");
    p = exosuit::test::stance_params();
    check(exosuit_stance_create(&e, &v, &p, dt, &stance, &fault) == EXOSUIT_STATUS_OK && stance != nullptr, "armed");
    const exosuit_suit_state s = exosuit::test::state_at(10.0);
    const exosuit_safety_status status{};
    const exosuit_stance_state measured{};
    exosuit_stance_command out{};
    out.released = true;
    check(exosuit_stance_step(stance, &s, &status, &measured, 1, &out) == EXOSUIT_STATUS_OK && !out.released, "in the air: locked");
    check(exosuit_stance_step(stance, &s, &status, nullptr, 2, &out) == EXOSUIT_STATUS_INVALID_ARG, "null stance");
    check(exosuit_stance_step(nullptr, &s, &status, &measured, 2, &out) == EXOSUIT_STATUS_INVALID_ARG, "null handle");
    exosuit_stance_destroy(stance);
    exosuit_stance_destroy(nullptr);
}

}  // namespace

int main() {
    stance_lifecycle();
    version_and_names();
    struct_sizes();
    refuses_to_arm_and_names_the_field();
    lifecycle();
    return exosuit::test::finish("ffi_test");
}
