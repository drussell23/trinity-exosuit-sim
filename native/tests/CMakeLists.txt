# native/tests -- one CTest executable per suite, each under the same guardrails
# (warnings, hardening, sanitizer) as the code it tests.
foreach(suite IN ITEMS envelope_test limiter_test ffi_test alloc_test estop_thread_test allocator_test authority_test attitude_test
                       pipeline_test closed_loop_test ground_idle_test)
    add_executable(${suite} ${suite}.cpp)
    exosuit_guardrails(${suite})
    target_link_libraries(${suite} PRIVATE exosuit_native exosuit_ffi)
    add_test(NAME ${suite} COMMAND ${suite})
endforeach()

# Step 3's rigid-body plant (reference_plant.hpp), flown by the closed-loop gate and, through a test-only shared
# library with a C entry point, by the locked-joint parity gate in Python (docs/specs/step4_mujoco_flight.md §5.2).
# Never linked into libexosuit_native. Built with the compiler's default floating-point contraction, exactly as
# step 3's gate flew it: the lagged exact-pi flip about x is sensitive to the last bit (overshoot 0.034 rad with
# fused multiply-add, 0.053 strict, against 0.05), a finding recorded in step4_mujoco_flight.md §5.2.
target_sources(closed_loop_test PRIVATE reference_plant.cpp)

# The flip gate is config/flight_tests.yaml's, read here so it is written once.
set(_gates "${CMAKE_SOURCE_DIR}/../config/flight_tests.yaml")
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${_gates}")
file(STRINGS "${_gates}" _line REGEX "^ +max_flip_overshoot_rad: +[0-9.]+")
string(REGEX REPLACE "^ +max_flip_overshoot_rad: +([0-9.]+).*$" "\\1" _flip "${_line}")
if(NOT _flip MATCHES "^[0-9]+\\.[0-9]+$")
    message(FATAL_ERROR "Could not read max_flip_overshoot_rad from ${_gates}")
endif()
target_compile_definitions(closed_loop_test PRIVATE EXOSUIT_MAX_FLIP_OVERSHOOT_RAD=${_flip})

add_library(exosuit_reference_plant SHARED reference_plant.cpp reference_plant_ffi.cpp)
exosuit_guardrails(exosuit_reference_plant)
target_link_libraries(exosuit_reference_plant PRIVATE exosuit_native)

# The real-time budget is a property of optimised code: measured only in an
# optimised build with no sanitizer, where a miss is a real regression.
if(CMAKE_BUILD_TYPE STREQUAL "Release" AND EXOSUIT_SANITIZER STREQUAL "none")
    add_executable(timing_test timing_test.cpp)
    exosuit_guardrails(timing_test)
    target_link_libraries(timing_test PRIVATE exosuit_native)
    add_test(NAME timing_test COMMAND timing_test)
endif()
