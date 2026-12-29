// shards.hpp -- a suite as a list of named cases, so CTest can run it in parts side by side, with proof that the parts
// together ran every case once.
//
//   suite                                                  every case (shard 0 of 1)
//   suite --shard-index=k --shard-count=N [--record=DIR]   cases k, k + N, k + 2N, ...; DIR gets their names
//   suite --check-records=DIR --shard-count=N              the N records hold every case exactly once
#ifndef EXOSUIT_TESTS_SHARDS_HPP
#define EXOSUIT_TESTS_SHARDS_HPP

#include "check.hpp"

#include <algorithm>
#include <charconv>
#include <cstddef>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iostream>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <system_error>
#include <vector>

namespace exosuit::test {

struct Case {
    std::string name;  // unique in the suite
    std::function<void()> run;
};

struct ShardOptions {
    std::size_t index = 0;
    std::size_t count = 1;
    std::string record;  // folder to write this shard's record to; empty: none
    std::string check;   // folder whose records to check, instead of running; empty: run
    bool valid = true;
};

// `arg` is `flag` and then the value: true, with the value read. Anything but a whole number leaves options invalid.
inline bool read_number(std::string_view arg, std::string_view flag, std::size_t &value, bool &valid) {
    if (!arg.starts_with(flag)) {
        return false;
    }
    arg.remove_prefix(flag.size());
    const char *end = std::to_address(arg.end());
    const auto [stopped, error] = std::from_chars(std::to_address(arg.begin()), end, value);
    valid = valid && error == std::errc{} && stopped == end;
    return true;
}

inline bool read_folder(std::string_view arg, std::string_view flag, std::string &value, bool &valid) {
    if (!arg.starts_with(flag)) {
        return false;
    }
    value = arg.substr(flag.size());
    valid = valid && !value.empty();
    return true;
}

inline ShardOptions shard_options(const std::vector<std::string_view> &args) {
    ShardOptions o;
    for (const std::string_view arg : args) {
        const bool known = read_number(arg, "--shard-index=", o.index, o.valid) || read_number(arg, "--shard-count=", o.count, o.valid) ||
                           read_folder(arg, "--record=", o.record, o.valid) || read_folder(arg, "--check-records=", o.check, o.valid);
        o.valid = o.valid && known;
    }
    o.valid = o.valid && o.index < o.count;  // so a count of 0 is refused too
    return o;
}

inline std::filesystem::path record_path(const std::string &folder, std::string_view suite, std::size_t index, std::size_t count) {
    return std::filesystem::path(folder) / (std::string(suite) + "." + std::to_string(index) + "-of-" + std::to_string(count));
}

// An old record goes first: a shard that dies must leave none.
inline void run_shard(std::string_view suite, const std::vector<Case> &cases, const ShardOptions &o) {
    const auto path = record_path(o.record, suite, o.index, o.count);
    if (!o.record.empty()) {
        std::filesystem::create_directories(o.record);
        std::filesystem::remove(path);
    }
    std::string ran;
    std::size_t number = 0;
    for (std::size_t i = o.index; i < cases.size(); i += o.count) {
        cases[i].run();
        ran += cases[i].name + '\n';
        ++number;
    }
    if (!o.record.empty()) {
        std::ofstream file(path);
        file << ran << std::flush;
        check(file.good(), "the shard's record was written");
    }
    std::cerr << suite << ": ran " << number << " of " << cases.size() << " cases (shard " << o.index << " of " << o.count << ")\n";
}

inline std::vector<std::string> recorded(std::string_view suite, const ShardOptions &o) {
    std::vector<std::string> names;
    for (std::size_t k = 0; k < o.count; ++k) {
        std::ifstream file(record_path(o.check, suite, k, o.count));
        check(file.good(), "every shard left a record");
        for (std::string line; std::getline(file, line);) {
            names.push_back(line);
        }
    }
    std::ranges::sort(names);
    return names;
}

inline int run_cases(std::string_view suite, const std::vector<Case> &cases, const std::vector<std::string_view> &args) {
    const ShardOptions o = shard_options(args);
    std::vector<std::string> expected;
    expected.reserve(cases.size());
    for (const Case &c : cases) {
        expected.push_back(c.name);
    }
    std::ranges::sort(expected);
    check(o.valid, "usage: [--shard-index=k --shard-count=N, k < N] [--record=DIR | --check-records=DIR]");
    check(!cases.empty() && std::ranges::adjacent_find(expected) == expected.end(), "a suite has cases, each named once");
    if (failures() != 0) {
        return finish(suite);
    }
    if (o.check.empty()) {
        run_shard(suite, cases, o);
    } else {
        const std::vector<std::string> ran = recorded(suite, o);
        check(ran == expected, "the shards together ran every case exactly once");
        std::cerr << suite << ": " << ran.size() << " cases ran over " << o.count << " shards, of " << expected.size() << '\n';
    }
    return finish(suite);
}

// All of a sharded suite's main(): `args` as main got them. Anything thrown is a failure, not a crash.
inline int run_suite(std::string_view suite, std::vector<Case> (*every_case)(), std::span<char *> args) noexcept {
    try {
        return run_cases(suite, every_case(), {args.begin() + 1, args.end()});
    } catch (...) {
        check(false, "the suite threw");
        return finish(suite);
    }
}

}  // namespace exosuit::test

#endif  // EXOSUIT_TESTS_SHARDS_HPP
