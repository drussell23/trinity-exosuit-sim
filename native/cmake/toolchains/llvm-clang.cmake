# llvm-clang.cmake -- compile with a full LLVM clang (the fuzz preset).
# Apple's clang has no libFuzzer, so fuzz builds use the LLVM that
# ExosuitLlvm.cmake finds on this host; on Linux and Windows that is the
# clang on PATH.
include("${CMAKE_CURRENT_LIST_DIR}/../ExosuitLlvm.cmake")

exosuit_llvm_tool(_exosuit_clang clang)
exosuit_llvm_tool(_exosuit_clangxx clang++)
set(CMAKE_C_COMPILER   "${_exosuit_clang}"   CACHE FILEPATH "C compiler (full LLVM)")
set(CMAKE_CXX_COMPILER "${_exosuit_clangxx}" CACHE FILEPATH "C++ compiler (full LLVM)")
