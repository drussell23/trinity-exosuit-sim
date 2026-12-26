// byte_reader.hpp -- turns fuzzer bytes into typed values (any bit pattern,
// so NaN, infinities and subnormals all occur) without pointer arithmetic.
#ifndef EXOSUIT_FUZZ_BYTE_READER_HPP
#define EXOSUIT_FUZZ_BYTE_READER_HPP

#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <span>

namespace exosuit::fuzz {

class ByteReader {
  public:
    explicit ByteReader(std::span<const std::uint8_t> bytes) noexcept : bytes_(bytes) {}

    [[nodiscard]] bool empty() const noexcept { return bytes_.empty(); }

    // The next sizeof(T) bytes as a T; missing bytes read as zero.
    template <typename T>
    [[nodiscard]] T take() noexcept {
        std::array<std::uint8_t, sizeof(T)> raw{};
        const std::size_t n = bytes_.size() < raw.size() ? bytes_.size() : raw.size();
        for (std::size_t i = 0; i < n; ++i) {
            raw[i] = bytes_[i];
        }
        bytes_ = bytes_.subspan(n);
        return std::bit_cast<T>(raw);
    }

  private:
    std::span<const std::uint8_t> bytes_;
};

}  // namespace exosuit::fuzz

#endif  // EXOSUIT_FUZZ_BYTE_READER_HPP
