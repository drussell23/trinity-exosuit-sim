// check.hpp -- the one assertion the native tests use (no test framework to fetch).
// A failed check prints where and what, and is counted; main returns the count,
// so CTest sees any failure as a non-zero exit.
#ifndef EXOSUIT_TESTS_CHECK_HPP
#define EXOSUIT_TESTS_CHECK_HPP

#include <iostream>
#include <source_location>
#include <string_view>

namespace exosuit::test {

inline int &failures() noexcept {
    static int count = 0;
    return count;
}

inline void check(bool held, std::string_view what,
                  std::source_location where = std::source_location::current()) noexcept {
    if (!held) {
        ++failures();
        std::cerr << "FAILED " << where.file_name() << ':' << where.line() << ": " << what << '\n';
    }
}

inline int finish(std::string_view suite) noexcept {
    std::cerr << suite << ": " << failures() << " failure(s)\n";
    return failures() == 0 ? 0 : 1;
}

}  // namespace exosuit::test

#endif  // EXOSUIT_TESTS_CHECK_HPP
