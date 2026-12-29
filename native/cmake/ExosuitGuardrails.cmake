# ExosuitGuardrails.cmake -- native guardrails, rules 1 and 2 (native/README.md).
#
# Every target in native/ calls exosuit_guardrails(<target>). What it applies is
# chosen by cache variables that the presets in CMakePresets.json set; nothing
# here names a preset, a compiler path or an OS-specific install location.
#
#   EXOSUIT_SANITIZER   none | asan-ubsan | tsan   (rule 2; required before merge)
#   EXOSUIT_CLANG_TIDY  ON | OFF                   (rule 1; fails configure if missing)
#   EXOSUIT_LLVM_ROOT   optional LLVM install to search for clang-tidy first
include_guard(GLOBAL)
include(CheckCXXSymbolExists)
include(ExosuitLlvm)

set(EXOSUIT_SANITIZERS none asan-ubsan tsan) # the one list of allowed values
set(EXOSUIT_SANITIZER "none" CACHE STRING "Sanitizer build: ${EXOSUIT_SANITIZERS}")
set_property(CACHE EXOSUIT_SANITIZER PROPERTY STRINGS ${EXOSUIT_SANITIZERS})
option(EXOSUIT_CLANG_TIDY "Run clang-tidy on every compiled file" OFF)
set(EXOSUIT_LLVM_ROOT "" CACHE PATH "LLVM install searched first for clang-tidy")

if(NOT EXOSUIT_SANITIZER IN_LIST EXOSUIT_SANITIZERS)
    message(FATAL_ERROR "EXOSUIT_SANITIZER='${EXOSUIT_SANITIZER}': use one of ${EXOSUIT_SANITIZERS}")
endif()

# ---- rule 1: every warning is an error ------------------------------------------
function(_exosuit_warnings target)
    if(MSVC)
        target_compile_options(${target} PRIVATE /W4 /WX /permissive-)
    else()
        target_compile_options(${target} PRIVATE
            -Wall -Wextra -Wpedantic -Werror
            -Wshadow -Wconversion -Wsign-conversion
            $<$<COMPILE_LANGUAGE:CXX>:-Wold-style-cast -Wnon-virtual-dtor -Woverloaded-virtual>)
    endif()
endfunction()

# ---- rule 1: bounds-checked standard library -----------------------------------
check_cxx_symbol_exists(_LIBCPP_VERSION "version" EXOSUIT_STDLIB_IS_LIBCXX)
check_cxx_symbol_exists(__GLIBCXX__ "version" EXOSUIT_STDLIB_IS_LIBSTDCXX)

function(_exosuit_hardening target)
    if(EXOSUIT_STDLIB_IS_LIBCXX)
        target_compile_definitions(${target} PRIVATE
            _LIBCPP_HARDENING_MODE=_LIBCPP_HARDENING_MODE_EXTENSIVE)
    elseif(EXOSUIT_STDLIB_IS_LIBSTDCXX)
        target_compile_definitions(${target} PRIVATE _GLIBCXX_ASSERTIONS)
    elseif(MSVC)
        target_compile_definitions(${target} PRIVATE _MSVC_STL_HARDENING=1)
    else()
        message(FATAL_ERROR "No known bounds-checking mode for this standard library")
    endif()
endfunction()

# ---- rule 2: sanitizers, one per build ------------------------------------------
function(_exosuit_sanitizer_flags out)
    if(EXOSUIT_SANITIZER STREQUAL "asan-ubsan")
        if(MSVC)
            set(flags /fsanitize=address)  # MSVC has no UBSan
        else()
            set(flags -fsanitize=address,undefined -fno-sanitize-recover=all)
        endif()
    elseif(EXOSUIT_SANITIZER STREQUAL "tsan")
        if(MSVC)
            message(FATAL_ERROR "ThreadSanitizer is not available with MSVC; use clang-cl")
        endif()
        set(flags -fsanitize=thread)
    endif()
    set(${out} "${flags}" PARENT_SCOPE)
endfunction()

function(_exosuit_sanitizers target)
    _exosuit_sanitizer_flags(flags)
    if(flags)
        # -O1: about three times as fast as -O0 with the stacks still whole. Not -O2, which may drop the undefined
        # behaviour the checks are there to see. The dev preset stays at -O0.
        if(NOT MSVC)
            list(APPEND flags -O1 -g -fno-omit-frame-pointer -fno-optimize-sibling-calls)
        endif()
        target_compile_options(${target} PRIVATE ${flags})
        target_link_options(${target} PRIVATE ${flags})
    endif()
endfunction()

# ---- rule 1: clang-tidy on every file, found once ------------------------------
if(EXOSUIT_CLANG_TIDY AND NOT EXOSUIT_CLANG_TIDY_EXE)
    exosuit_llvm_tool(_exosuit_tidy_found clang-tidy)
    set(EXOSUIT_CLANG_TIDY_EXE "${_exosuit_tidy_found}" CACHE FILEPATH "clang-tidy used by the build")
endif()

function(_exosuit_tidy target)
    if(EXOSUIT_CLANG_TIDY)
        set_target_properties(${target} PROPERTIES
            CXX_CLANG_TIDY "${EXOSUIT_CLANG_TIDY_EXE}"
            C_CLANG_TIDY   "${EXOSUIT_CLANG_TIDY_EXE}")
    endif()
endfunction()

# ---- the one entry point -------------------------------------------------------
function(exosuit_guardrails target)
    if(NOT TARGET ${target})
        message(FATAL_ERROR "exosuit_guardrails: '${target}' is not a target")
    endif()
    _exosuit_warnings(${target})
    _exosuit_hardening(${target})
    _exosuit_sanitizers(${target})
    _exosuit_tidy(${target})
endfunction()
