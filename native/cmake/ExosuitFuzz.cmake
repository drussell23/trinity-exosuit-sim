# ExosuitFuzz.cmake -- libFuzzer targets, native guardrails rule 2 (native/README.md).
#
# Every parser of audio, images or any outside bytes gets a fuzzer:
#   exosuit_add_fuzzer(<name> <source> [libraries...])
# Fuzzers build only when EXOSUIT_FUZZ is ON (the fuzz preset). Each becomes a
# CTest test that fuzzes for EXOSUIT_FUZZ_SECONDS; scripts/native_check.py passes that
# number from config/native_guardrails.yaml (fuzz_seconds), so it is written there only.
include_guard(GLOBAL)
include(CheckCXXSourceCompiles)

option(EXOSUIT_FUZZ "Build the libFuzzer targets" OFF)
set(EXOSUIT_FUZZ_SECONDS "" CACHE STRING "Seconds each fuzzer runs under ctest (from config/native_guardrails.yaml)")

function(_exosuit_fuzz_preflight)
    if(NOT EXOSUIT_FUZZ_SECONDS MATCHES "^[1-9][0-9]*$")
        message(FATAL_ERROR "EXOSUIT_FUZZ is ON but EXOSUIT_FUZZ_SECONDS='${EXOSUIT_FUZZ_SECONDS}' "
                            "is not a positive whole number (scripts/native_check.py passes it from config/native_guardrails.yaml)")
    endif()
    set(CMAKE_REQUIRED_FLAGS "-fsanitize=fuzzer")
    set(CMAKE_REQUIRED_LINK_OPTIONS "-fsanitize=fuzzer")
    check_cxx_source_compiles([[
        #include <cstddef>
        #include <cstdint>
        extern "C" int LLVMFuzzerTestOneInput(const std::uint8_t *, std::size_t) { return 0; }
    ]] EXOSUIT_HAVE_LIBFUZZER)
    if(NOT EXOSUIT_HAVE_LIBFUZZER)
        message(FATAL_ERROR "${CMAKE_CXX_COMPILER} cannot build libFuzzer targets; "
                            "use the fuzz preset (it compiles with a full LLVM clang)")
    endif()
endfunction()

if(EXOSUIT_FUZZ)
    _exosuit_fuzz_preflight()
endif()

function(exosuit_add_fuzzer name source)
    if(NOT EXOSUIT_FUZZ)
        return()
    endif()
    add_executable(${name} ${source})
    exosuit_guardrails(${name})
    target_compile_options(${name} PRIVATE -fsanitize=fuzzer)
    target_link_options(${name} PRIVATE -fsanitize=fuzzer)
    target_link_libraries(${name} PRIVATE ${ARGN})
    set(corpus "${CMAKE_CURRENT_BINARY_DIR}/corpus/${name}")
    file(MAKE_DIRECTORY "${corpus}")
    add_test(NAME fuzz.${name}
             COMMAND ${name} -max_total_time=${EXOSUIT_FUZZ_SECONDS} "${corpus}")
endfunction()
