// ffi.cpp -- bodies for exosuit/ffi.h. Built into exosuit_ffi with
// EXOSUIT_FFI_BUILDING defined, so Windows exports these symbols.
// Every function is noexcept: anything thrown inside becomes a status here.
#include "exosuit/ffi.h"

#include "exosuit/allocator.hpp"
#include "exosuit/envelope.hpp"
#include "exosuit/safety_limiter.hpp"
#include "exosuit/stance_balance.hpp"

#include <array>
#include <cstddef>
#include <memory>
#include <new>
#include <string_view>
#include <type_traits>
#include <utility>

// The opaque handle is a plain aggregate: it only owns the limiter.
struct exosuit_limiter {
    std::unique_ptr<exosuit::SafetyLimiter> impl;
};

struct exosuit_allocator {
    std::unique_ptr<exosuit::Allocator> impl;
};

struct exosuit_stance {
    std::unique_ptr<exosuit::StanceBalance> impl;
};

namespace {

struct StatusName {
    exosuit_status code;
    std::string_view name;
};

constexpr auto kStatusNames = std::to_array<StatusName>({
    {.code = EXOSUIT_STATUS_OK, .name = "ok"},
    {.code = EXOSUIT_STATUS_INVALID_ARG, .name = "invalid_arg"},
    {.code = EXOSUIT_STATUS_OUT_OF_MEMORY, .name = "out_of_memory"},
    {.code = EXOSUIT_STATUS_REFUSED, .name = "refused"},
    {.code = EXOSUIT_STATUS_INTERNAL, .name = "internal"},
});
constexpr std::string_view kUnknownStatusName = "unknown";

struct StructSize {
    std::string_view name;
    std::size_t size;
};

// Every [abi] struct, from the list the code generator writes.
#define EXOSUIT_STRUCT_SIZE(type) StructSize{.name = #type, .size = sizeof(type)},  // NOLINT(cppcoreguidelines-macro-usage)
constexpr auto kStructSizes = std::to_array<StructSize>({EXOSUIT_PROTOCOL_V1_STRUCTS(EXOSUIT_STRUCT_SIZE)});
#undef EXOSUIT_STRUCT_SIZE

// Every [abi] struct crosses the boundary as plain bytes: copied with memcpy semantics
// and laid out as C lays it out, or the build fails here.
// NOLINTNEXTLINE(cppcoreguidelines-macro-usage)
#define EXOSUIT_PLAIN_BYTES(type)                                                        \
    static_assert(std::is_trivially_copyable_v<type> && std::is_standard_layout_v<type>, \
                  #type " must be plain bytes to cross the C ABI");
EXOSUIT_PROTOCOL_V1_STRUCTS(EXOSUIT_PLAIN_BYTES)
#undef EXOSUIT_PLAIN_BYTES

exosuit_status arm(const exosuit::SafetyLimiter::Arming &arming, exosuit_limiter **out_limiter,
                   exosuit_envelope_fault &fault) {
    auto limiter = exosuit::SafetyLimiter::create(arming, fault);
    if (!limiter) {
        return EXOSUIT_STATUS_REFUSED;
    }
    *out_limiter = std::make_unique<exosuit_limiter>(std::move(limiter)).release();
    return EXOSUIT_STATUS_OK;
}

exosuit_status make_allocator(const exosuit_flight_control_config &config, const exosuit_thrusters &thrusters,
                              double dt_s, exosuit_allocator **out_allocator, exosuit_envelope_fault &fault) {
    fault = exosuit::check_flight_control(config, thrusters, dt_s);
    if (fault.message != EXOSUIT_FAULT_NONE) {
        return EXOSUIT_STATUS_REFUSED;
    }
    *out_allocator =
        std::make_unique<exosuit_allocator>(std::make_unique<exosuit::Allocator>(config, dt_s)).release();
    return EXOSUIT_STATUS_OK;
}

exosuit_status make_stance(const exosuit::StanceBalance::Arming &arming, exosuit_stance **out_stance,
                           exosuit_envelope_fault &fault) {
    auto balance = exosuit::StanceBalance::create(arming, fault);
    if (!balance) {
        return EXOSUIT_STATUS_REFUSED;
    }
    *out_stance = std::make_unique<exosuit_stance>(std::move(balance)).release();
    return EXOSUIT_STATUS_OK;
}

}  // namespace

extern "C" {

EXOSUIT_API const char *exosuit_status_name(exosuit_status status) noexcept {
    for (const StatusName &row : kStatusNames) {
        if (row.code == status) {
            return row.name.data();
        }
    }
    return kUnknownStatusName.data();
}

EXOSUIT_API exosuit_status exosuit_ffi_abi_version(uint32_t *out_major, uint32_t *out_minor) noexcept {
    if (out_major == nullptr || out_minor == nullptr) {
        return EXOSUIT_STATUS_INVALID_ARG;
    }
    *out_major = EXOSUIT_FFI_ABI_MAJOR;
    *out_minor = EXOSUIT_FFI_ABI_MINOR;
    return EXOSUIT_STATUS_OK;
}

EXOSUIT_API exosuit_status exosuit_abi_struct_size(const char *c_name, size_t *out_size) noexcept {
    if (c_name == nullptr || out_size == nullptr) {
        return EXOSUIT_STATUS_INVALID_ARG;
    }
    const std::string_view wanted(c_name);
    for (const StructSize &row : kStructSizes) {
        if (row.name == wanted) {
            *out_size = row.size;
            return EXOSUIT_STATUS_OK;
        }
    }
    return EXOSUIT_STATUS_INVALID_ARG;
}

EXOSUIT_API exosuit_status exosuit_envelope_check(const exosuit_safety_envelope *envelope,
                                                  const exosuit_vehicle_params *vehicle,
                                                  exosuit_envelope_fault *out_fault) noexcept {
    if (envelope == nullptr || vehicle == nullptr || out_fault == nullptr) {
        return EXOSUIT_STATUS_INVALID_ARG;
    }
    *out_fault = exosuit::check_envelope(*envelope, *vehicle);
    return out_fault->message == EXOSUIT_FAULT_NONE ? EXOSUIT_STATUS_OK : EXOSUIT_STATUS_REFUSED;
}

EXOSUIT_API exosuit_status exosuit_limiter_create(const exosuit_safety_envelope *envelope,
                                                  const exosuit_vehicle_params *vehicle,
                                                  const exosuit_flight_control_config *flight_control,
                                                  const exosuit_thrusters *thrusters, double control_dt_s,
                                                  exosuit_thruster_geometry geometry, exosuit_limiter **out_limiter,
                                                  exosuit_envelope_fault *out_fault) noexcept {
    if (envelope == nullptr || vehicle == nullptr || flight_control == nullptr || thrusters == nullptr ||
        out_limiter == nullptr || out_fault == nullptr) {
        return EXOSUIT_STATUS_INVALID_ARG;
    }
    *out_limiter = nullptr;
    try {
        return arm({.envelope = *envelope, .vehicle = *vehicle, .flight_control = *flight_control,
                    .thrusters = *thrusters, .control_dt_s = control_dt_s, .geometry = geometry,},
                   out_limiter, *out_fault);
    } catch (const std::bad_alloc &) {
        return EXOSUIT_STATUS_OUT_OF_MEMORY;
    } catch (...) {
        return EXOSUIT_STATUS_INTERNAL;
    }
}

EXOSUIT_API void exosuit_limiter_destroy(exosuit_limiter *limiter) noexcept {
    const std::unique_ptr<exosuit_limiter> owned(limiter);  // takes ownership back from the caller
}

EXOSUIT_API exosuit_status exosuit_limiter_evaluate(exosuit_limiter *limiter, const exosuit_suit_state *state,
                                                    const exosuit_thrust_command *command, uint64_t now_mono_ns,
                                                    exosuit_safety_status *out_status) noexcept {
    if (limiter == nullptr || state == nullptr || out_status == nullptr) {
        return EXOSUIT_STATUS_INVALID_ARG;
    }
    *out_status = limiter->impl->evaluate(*state, command, now_mono_ns);
    return EXOSUIT_STATUS_OK;
}

EXOSUIT_API exosuit_status exosuit_limiter_request_estop(exosuit_limiter *limiter) noexcept {
    if (limiter == nullptr) {
        return EXOSUIT_STATUS_INVALID_ARG;
    }
    limiter->impl->request_estop();
    return EXOSUIT_STATUS_OK;
}

EXOSUIT_API exosuit_status exosuit_limiter_reset_estop(exosuit_limiter *limiter,
                                                       const exosuit_suit_state *state) noexcept {
    if (limiter == nullptr || state == nullptr) {
        return EXOSUIT_STATUS_INVALID_ARG;
    }
    return limiter->impl->reset_estop(*state) ? EXOSUIT_STATUS_OK : EXOSUIT_STATUS_REFUSED;
}

EXOSUIT_API exosuit_status exosuit_flight_control_check(const exosuit_flight_control_config *config,
                                                        const exosuit_thrusters *thrusters, double control_dt_s,
                                                        exosuit_envelope_fault *out_fault) noexcept {
    if (config == nullptr || thrusters == nullptr || out_fault == nullptr) {
        return EXOSUIT_STATUS_INVALID_ARG;
    }
    *out_fault = exosuit::check_flight_control(*config, *thrusters, control_dt_s);
    return out_fault->message == EXOSUIT_FAULT_NONE ? EXOSUIT_STATUS_OK : EXOSUIT_STATUS_REFUSED;
}

EXOSUIT_API exosuit_status exosuit_allocator_create(const exosuit_flight_control_config *config,
                                                    const exosuit_thrusters *thrusters, double control_dt_s,
                                                    exosuit_allocator **out_allocator,
                                                    exosuit_envelope_fault *out_fault) noexcept {
    if (config == nullptr || thrusters == nullptr || out_allocator == nullptr || out_fault == nullptr) {
        return EXOSUIT_STATUS_INVALID_ARG;
    }
    *out_allocator = nullptr;
    try {
        return make_allocator(*config, *thrusters, control_dt_s, out_allocator, *out_fault);
    } catch (const std::bad_alloc &) {
        return EXOSUIT_STATUS_OUT_OF_MEMORY;
    } catch (...) {
        return EXOSUIT_STATUS_INTERNAL;
    }
}

EXOSUIT_API void exosuit_allocator_destroy(exosuit_allocator *allocator) noexcept {
    const std::unique_ptr<exosuit_allocator> owned(allocator);  // takes ownership back from the caller
}

EXOSUIT_API exosuit_status exosuit_allocator_allocate(exosuit_allocator *allocator,
                                                      const exosuit_allocation_request *request,
                                                      exosuit_allocation_result *out_result) noexcept {
    if (allocator == nullptr || request == nullptr || out_result == nullptr) {
        return EXOSUIT_STATUS_INVALID_ARG;
    }
    *out_result = allocator->impl->allocate(*request);
    return EXOSUIT_STATUS_OK;
}

EXOSUIT_API exosuit_status exosuit_allocator_authority(exosuit_allocator *allocator,
                                                       const exosuit_authority_request *request,
                                                       exosuit_authority_result *out_result) noexcept {
    if (allocator == nullptr || request == nullptr || out_result == nullptr) {
        return EXOSUIT_STATUS_INVALID_ARG;
    }
    *out_result = allocator->impl->authority(*request);
    return EXOSUIT_STATUS_OK;
}

EXOSUIT_API exosuit_status exosuit_allocator_exact_authority(exosuit_allocator *allocator,
                                                             const exosuit_authority_request *request,
                                                             exosuit_authority_result *out_result) noexcept {
    if (allocator == nullptr || request == nullptr || out_result == nullptr) {
        return EXOSUIT_STATUS_INVALID_ARG;
    }
    *out_result = allocator->impl->exact_authority(*request);
    return EXOSUIT_STATUS_OK;
}

EXOSUIT_API exosuit_status exosuit_stance_create(const exosuit_safety_envelope *envelope,
                                                 const exosuit_vehicle_params *vehicle,
                                                 const exosuit_stance_params *params, double control_dt_s,
                                                 exosuit_stance **out_stance, exosuit_envelope_fault *out_fault) noexcept {
    if (envelope == nullptr || vehicle == nullptr || params == nullptr || out_stance == nullptr || out_fault == nullptr) {
        return EXOSUIT_STATUS_INVALID_ARG;
    }
    *out_stance = nullptr;
    try {
        return make_stance({.envelope = *envelope, .vehicle = *vehicle, .params = *params, .control_dt_s = control_dt_s},
                           out_stance, *out_fault);
    } catch (const std::bad_alloc &) {
        return EXOSUIT_STATUS_OUT_OF_MEMORY;
    } catch (...) {
        return EXOSUIT_STATUS_INTERNAL;
    }
}

EXOSUIT_API void exosuit_stance_destroy(exosuit_stance *stance) noexcept {
    const std::unique_ptr<exosuit_stance> owned(stance);  // takes ownership back from the caller
}

EXOSUIT_API exosuit_status exosuit_stance_step(exosuit_stance *stance, const exosuit_suit_state *state,
                                               const exosuit_safety_status *status, const exosuit_stance_state *measured,
                                               uint64_t now_mono_ns, exosuit_stance_command *out_command) noexcept {
    if (stance == nullptr || state == nullptr || status == nullptr || measured == nullptr || out_command == nullptr) {
        return EXOSUIT_STATUS_INVALID_ARG;
    }
    *out_command = stance->impl->step(*state, *status, *measured, now_mono_ns);
    return EXOSUIT_STATUS_OK;
}

}  // extern "C"
