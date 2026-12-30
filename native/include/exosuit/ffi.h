/*
 * exosuit/ffi.h -- the one boundary between the suit's C++ and its callers
 * (Python via ctypes today; firmware and other languages later).
 *
 * Rules (native guardrails, rule 1):
 *   - Only plain C crosses this line: the [abi] structs generated from
 *     protocol/exosuit/v1/suit.proto, fixed-width integers, opaque handles and
 *     status codes. No C++ types, no STL, no exceptions.
 *   - Every exported function returns an exosuit_status (or nothing) and is
 *     noexcept in C++. An exception inside is caught at the boundary and becomes
 *     EXOSUIT_STATUS_INTERNAL; it never unwinds into the caller.
 *   - Whoever creates a handle owns it until exosuit_limiter_destroy.
 *   - This header changes only with an ABI version bump.
 */
#ifndef EXOSUIT_FFI_H
#define EXOSUIT_FFI_H

#include <stddef.h> /* size_t */
#include <stdint.h> /* int32_t, uint32_t, uint64_t */

#include "exosuit/protocol_v1.h"

/* NOLINTBEGIN(cppcoreguidelines-macro-to-enum,modernize-macro-to-enum,cppcoreguidelines-macro-usage,cppcoreguidelines-use-enum-class,modernize-use-using,performance-enum-size) */

#define EXOSUIT_FFI_ABI_MAJOR 12 /* bump for any incompatible change (2: the braking horizon; 3: the allocation pipeline; 4: weight-on-wheels envelope; 5: the certified authority deadband; 6: the null-space decay; 7: the contact window; 8: the thrust band; 9: the fault detector; 10: the single-fault floor barrier; 11: the fallen suit; 12: the standing balance) */
#define EXOSUIT_FFI_ABI_MINOR 0 /* bump for compatible additions */

#ifdef __cplusplus
# define EXOSUIT_EXTERN_C_BEGIN extern "C" {
# define EXOSUIT_EXTERN_C_END }
# define EXOSUIT_NOEXCEPT noexcept
#else
# define EXOSUIT_EXTERN_C_BEGIN
# define EXOSUIT_EXTERN_C_END
# define EXOSUIT_NOEXCEPT
#endif

#ifdef _WIN32
# ifdef EXOSUIT_FFI_BUILDING
#  define EXOSUIT_API __declspec(dllexport)
# else
#  define EXOSUIT_API __declspec(dllimport)
# endif
#else
# define EXOSUIT_API __attribute__((visibility("default")))
#endif

#if defined(__cplusplus) || (defined(__STDC_VERSION__) && __STDC_VERSION__ >= 202311L)
# define EXOSUIT_NODISCARD [[nodiscard]]
#else
# define EXOSUIT_NODISCARD
#endif

EXOSUIT_EXTERN_C_BEGIN

/* ---- status codes --------------------------------------------------------- */

typedef int32_t exosuit_status;
enum {
    EXOSUIT_STATUS_OK = 0,
    EXOSUIT_STATUS_INVALID_ARG = 1,   /* null pointer or unknown name */
    EXOSUIT_STATUS_OUT_OF_MEMORY = 2,
    EXOSUIT_STATUS_REFUSED = 3,       /* envelope invalid (refuse to arm) or reset refused */
    EXOSUIT_STATUS_INTERNAL = 4,      /* unexpected failure caught at the boundary */
};

/* Static, NUL-terminated name of a status; "unknown" for unknown codes. Never null. */
EXOSUIT_API const char *exosuit_status_name(exosuit_status status) EXOSUIT_NOEXCEPT;

/* Callers check this at load time and refuse a library whose MAJOR differs. */
EXOSUIT_NODISCARD EXOSUIT_API exosuit_status exosuit_ffi_abi_version(uint32_t *out_major,
                                                                     uint32_t *out_minor) EXOSUIT_NOEXCEPT;

/* sizeof the named [abi] struct ("exosuit_suit_state", ...), so a caller can prove
 * its own copy of the layout matches this library's. */
EXOSUIT_NODISCARD EXOSUIT_API exosuit_status exosuit_abi_struct_size(const char *c_name,
                                                                     size_t *out_size) EXOSUIT_NOEXCEPT;

/* ---- envelope validation ---------------------------------------------------- */

/* Which input broke a rule. `field` is that message's proto field number (0 when no fault):
 *   ENVELOPE        SafetyEnvelope            VEHICLE         VehicleParams
 *   FLIGHT_CONTROL  FlightControlConfig (rule F1 reports cone_facets)
 *   THRUSTER        Thrusters: the slot (1 boot_l .. 4 palm_r) that is not physical
 *   CONTROL_PERIOD  the control period passed beside the config (field 0)
 *   GEOMETRY        the thruster geometry is neither LIVE nor POINT_MASS (field 0) */
enum {
    EXOSUIT_FAULT_NONE = 0,
    EXOSUIT_FAULT_ENVELOPE = 1,
    EXOSUIT_FAULT_VEHICLE = 2,
    EXOSUIT_FAULT_FLIGHT_CONTROL = 3,
    EXOSUIT_FAULT_THRUSTER = 4,
    EXOSUIT_FAULT_CONTROL_PERIOD = 5,
    EXOSUIT_FAULT_GEOMETRY = 6,
    EXOSUIT_FAULT_STANCE = 7, /* field: a StanceParams field */
};
typedef struct exosuit_envelope_fault {
    int32_t message;
    int32_t field;
} exosuit_envelope_fault;

/* OK if every bound is finite and consistent and the vehicle can both hover and
 * sink inside them; REFUSED otherwise, with the first broken field in *out_fault. */
EXOSUIT_NODISCARD EXOSUIT_API exosuit_status exosuit_envelope_check(const exosuit_safety_envelope *envelope,
                                                                    const exosuit_vehicle_params *vehicle,
                                                                    exosuit_envelope_fault *out_fault) EXOSUIT_NOEXCEPT;

/* ---- the safety limiter ------------------------------------------------------ */

typedef struct exosuit_limiter exosuit_limiter;

/* Arms a limiter (docs/specs/step3_limiter_pipeline.md §8). REFUSED (with *out_fault) if the envelope fails
 * exosuit_envelope_check, the settings or thrusters fail exosuit_flight_control_check (with lock 4's damping
 * floor and phase margin), the geometry is neither LIVE nor POINT_MASS, a POINT_MASS lever is not zero, or
 * max_thrust_n exceeds the thrusters' summed max_thrust_n. Allocates here, and only here. */
EXOSUIT_NODISCARD EXOSUIT_API exosuit_status exosuit_limiter_create(const exosuit_safety_envelope *envelope,
                                                                    const exosuit_vehicle_params *vehicle,
                                                                    const exosuit_flight_control_config *flight_control,
                                                                    const exosuit_thrusters *thrusters,
                                                                    double control_dt_s,
                                                                    exosuit_thruster_geometry geometry,
                                                                    exosuit_limiter **out_limiter,
                                                                    exosuit_envelope_fault *out_fault) EXOSUIT_NOEXCEPT;

/* Destroys a limiter. Null is ignored. */
EXOSUIT_API void exosuit_limiter_destroy(exosuit_limiter *limiter) EXOSUIT_NOEXCEPT;

/* One control tick. `command` is null when the brain sent nothing new this tick.
 * `now_mono_ns` is a monotonic clock. No allocation, no lock, no I/O.
 * Call from one thread per limiter. */
EXOSUIT_NODISCARD EXOSUIT_API exosuit_status exosuit_limiter_evaluate(exosuit_limiter *limiter,
                                                                      const exosuit_suit_state *state,
                                                                      const exosuit_thrust_command *command,
                                                                      uint64_t now_mono_ns,
                                                                      exosuit_safety_status *out_status) EXOSUIT_NOEXCEPT;

/* Latches the emergency stop at the next evaluate. Safe from any thread. */
EXOSUIT_NODISCARD EXOSUIT_API exosuit_status exosuit_limiter_request_estop(exosuit_limiter *limiter) EXOSUIT_NOEXCEPT;

/* Clears a latched stop or latched failsafe. REFUSED unless every telemetry value
 * in `state` is finite and nominal and no stop request is pending. */
EXOSUIT_NODISCARD EXOSUIT_API exosuit_status exosuit_limiter_reset_estop(exosuit_limiter *limiter,
                                                                         const exosuit_suit_state *state) EXOSUIT_NOEXCEPT;

/* ---- the thrust allocator (docs/specs/step2_allocator.md) ------------------------ */

typedef struct exosuit_allocator exosuit_allocator;

/* OK if every allocation setting is finite and in range, the control period is positive, every
 * thruster is physical and rule F1 holds for each; REFUSED with the first broken rule in *out_fault. */
EXOSUIT_NODISCARD EXOSUIT_API exosuit_status exosuit_flight_control_check(const exosuit_flight_control_config *config,
                                                                          const exosuit_thrusters *thrusters,
                                                                          double control_dt_s,
                                                                          exosuit_envelope_fault *out_fault) EXOSUIT_NOEXCEPT;

/* Creates an allocator (the only allocation it makes); REFUSED as exosuit_flight_control_check. */
EXOSUIT_NODISCARD EXOSUIT_API exosuit_status exosuit_allocator_create(const exosuit_flight_control_config *config,
                                                                      const exosuit_thrusters *thrusters,
                                                                      double control_dt_s,
                                                                      exosuit_allocator **out_allocator,
                                                                      exosuit_envelope_fault *out_fault) EXOSUIT_NOEXCEPT;

/* Destroys an allocator. Null is ignored. */
EXOSUIT_API void exosuit_allocator_destroy(exosuit_allocator *allocator) EXOSUIT_NOEXCEPT;

/* One allocation: three prioritized stages. No allocation, no lock, no I/O; one thread per
 * allocator. Bad input is reported in out_result->flags_mask (ALLOCATION_FLAG_INVALID_INPUT);
 * INVALID_ARG only for a null pointer. */
EXOSUIT_NODISCARD EXOSUIT_API exosuit_status exosuit_allocator_allocate(exosuit_allocator *allocator,
                                                                        const exosuit_allocation_request *request,
                                                                        exosuit_allocation_result *out_result) EXOSUIT_NOEXCEPT;

/* The seven authority LP pairs: the attainable vertical force at no torque and at +-r about
 * each body axis. Same rules as exosuit_allocator_allocate. */
EXOSUIT_NODISCARD EXOSUIT_API exosuit_status exosuit_allocator_authority(exosuit_allocator *allocator,
                                                                         const exosuit_authority_request *request,
                                                                         exosuit_authority_result *out_result) EXOSUIT_NOEXCEPT;

/* The same LPs solved exactly at this pose, with no certificate (the deadband's oracle; step4 §4.1). Same rules
 * as exosuit_allocator_authority. */
EXOSUIT_NODISCARD EXOSUIT_API exosuit_status exosuit_allocator_exact_authority(exosuit_allocator *allocator,
                                                                               const exosuit_authority_request *request,
                                                                               exosuit_authority_result *out_result) EXOSUIT_NOEXCEPT;

/* ---- the standing balance (docs/specs/standing_balance.md) ---------------------- */

typedef struct exosuit_stance exosuit_stance;

/* Arms the ankles' balance. REFUSED (with *out_fault) if the envelope fails exosuit_envelope_check, or the feet, the weighed
 * centre or the drive in `params` cannot stand (StanceParams field). Allocates here, and only here. */
EXOSUIT_NODISCARD EXOSUIT_API exosuit_status exosuit_stance_create(const exosuit_safety_envelope *envelope,
                                                                   const exosuit_vehicle_params *vehicle,
                                                                   const exosuit_stance_params *params, double control_dt_s,
                                                                   exosuit_stance **out_stance,
                                                                   exosuit_envelope_fault *out_fault) EXOSUIT_NOEXCEPT;

/* Destroys a balance. Null is ignored. */
EXOSUIT_API void exosuit_stance_destroy(exosuit_stance *stance) EXOSUIT_NOEXCEPT;

/* One control tick, after the limiter's: the state it was given, what it answered, and the stance measured with them. No
 * allocation, no lock, no I/O. Call from one thread per balance. */
EXOSUIT_NODISCARD EXOSUIT_API exosuit_status exosuit_stance_step(exosuit_stance *stance, const exosuit_suit_state *state,
                                                                 const exosuit_safety_status *status,
                                                                 const exosuit_stance_state *measured, uint64_t now_mono_ns,
                                                                 exosuit_stance_command *out_command) EXOSUIT_NOEXCEPT;

EXOSUIT_EXTERN_C_END

/* NOLINTEND(cppcoreguidelines-macro-to-enum,modernize-macro-to-enum,cppcoreguidelines-macro-usage,cppcoreguidelines-use-enum-class,modernize-use-using,performance-enum-size) */

#endif /* EXOSUIT_FFI_H */
