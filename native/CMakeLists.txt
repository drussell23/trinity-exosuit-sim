# native/CMakeLists.txt -- the suit's portable C++20 (rules in native/README.md).
# Every target calls exosuit_guardrails(): warnings as errors, hardened standard
# library, clang-tidy, and the sanitizer the preset chooses. Build only through a
# preset: cmake --preset <name>.
cmake_minimum_required(VERSION 3.25)

project(exosuit_native
    DESCRIPTION "Trinity Exo Suit native code behind one C ABI"
    LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_C_STANDARD 17)
set(CMAKE_C_STANDARD_REQUIRED ON)
set(CMAKE_C_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

get_filename_component(EXOSUIT_REPO_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/.." ABSOLUTE)

list(APPEND CMAKE_MODULE_PATH "${CMAKE_CURRENT_SOURCE_DIR}/cmake")
include(ExosuitWorkspace)   # warns loudly when the tree is in a cloud-synced folder
include(ExosuitGuardrails)  # exosuit_guardrails(<target>)
include(ExosuitFuzz)        # exosuit_add_fuzzer(<name> <source> <libs>)

# ---- ABI version: read from ffi.h, the one place it is written ---------------
set(EXOSUIT_FFI_HEADER "${CMAKE_CURRENT_SOURCE_DIR}/include/exosuit/ffi.h")
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${EXOSUIT_FFI_HEADER}")  # a new version renames the library
foreach(_part MAJOR MINOR)
    file(STRINGS "${EXOSUIT_FFI_HEADER}" _line REGEX "^#define EXOSUIT_FFI_ABI_${_part}[ \t]+[0-9]+")
    string(REGEX REPLACE "^#define EXOSUIT_FFI_ABI_${_part}[ \t]+([0-9]+).*$" "\\1" EXOSUIT_FFI_ABI_${_part} "${_line}")
endforeach()
if(NOT EXOSUIT_FFI_ABI_MAJOR MATCHES "^[0-9]+$" OR NOT EXOSUIT_FFI_ABI_MINOR MATCHES "^[0-9]+$")
    message(FATAL_ERROR "Could not read EXOSUIT_FFI_ABI_MAJOR/MINOR from ${EXOSUIT_FFI_HEADER}")
endif()

# ---- exosuit_native: the C++ (envelope rules, safety limiter) ----------------
add_library(exosuit_native STATIC
    src/allocation_geometry.cpp
    src/allocator.cpp
    src/attitude.cpp
    src/authority.cpp
    src/envelope.cpp
    src/flight_pipeline.cpp
    src/qp.cpp
    src/safety_limiter.cpp
    src/stance_balance.cpp
    src/thrust_band.cpp
    src/verification.cpp
)
# The flight arithmetic is strict IEEE-754 in every build (no fused multiply-add), so a
# debug, a sanitizer and a release build compute the same bits (step 2 lock 4; step 3).
if(NOT MSVC)
    set_source_files_properties(src/allocation_geometry.cpp src/allocator.cpp src/attitude.cpp src/authority.cpp
        src/flight_pipeline.cpp src/qp.cpp src/safety_limiter.cpp src/stance_balance.cpp src/thrust_band.cpp
        src/verification.cpp
        PROPERTIES COMPILE_OPTIONS "-ffp-contract=off")
endif()
target_include_directories(exosuit_native PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/include")
set_target_properties(exosuit_native PROPERTIES POSITION_INDEPENDENT_CODE ON)
exosuit_guardrails(exosuit_native)

# ---- exosuit_ffi: the one library Python (and later firmware) loads ----------
add_library(exosuit_ffi SHARED
    src/ffi.cpp
)
target_link_libraries(exosuit_ffi PRIVATE exosuit_native)
target_include_directories(exosuit_ffi PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/include")
target_compile_definitions(exosuit_ffi PRIVATE EXOSUIT_FFI_BUILDING)
set_target_properties(exosuit_ffi PROPERTIES
    C_VISIBILITY_PRESET       hidden
    CXX_VISIBILITY_PRESET     hidden
    VISIBILITY_INLINES_HIDDEN ON
    VERSION   "${EXOSUIT_FFI_ABI_MAJOR}.${EXOSUIT_FFI_ABI_MINOR}"
    SOVERSION "${EXOSUIT_FFI_ABI_MAJOR}"
)
exosuit_guardrails(exosuit_ffi)

enable_testing()
add_subdirectory(tests)
add_subdirectory(fuzz)
