#pragma once
#include "polygnition/exact.hpp"
#include "polygnition/detail/binary_power.hpp"

namespace polygnition::polynomial {
namespace exact_detail {
consteval bool is_prime(int p) {
  if (p < 2) return false;
  for (int d = 2; d <= p / d; ++d)
    if (p % d == 0) return false;
  return true;
}
} // namespace exact_detail

// A prime field for exact polynomial arithmetic. Products fit in uint64_t
// for every supported modulus; residues stay in [0, Prime).
template <int Prime> requires (exact_detail::is_prime(Prime) && Prime <= 2147483647)
class prime_field {
  std::uint32_t residue_{};

public:
  static constexpr int characteristic = Prime;
  constexpr prime_field() = default;
  template <std::integral I> constexpr prime_field(I x) {
    if constexpr (std::signed_integral<I>) {
      auto r = static_cast<std::intmax_t>(x) % Prime;
      residue_ = static_cast<std::uint32_t>(r < 0 ? r + Prime : r);
    } else {
      residue_ = static_cast<std::uint32_t>(static_cast<std::uintmax_t>(x) % Prime);
    }
  }
  [[nodiscard]] constexpr auto residue() const { return residue_; }
  friend constexpr bool operator==(prime_field, prime_field) = default;
  friend constexpr prime_field operator+(prime_field a, prime_field b) {
    return a.residue_ + b.residue_;
  }
  friend constexpr prime_field operator-(prime_field a, prime_field b) {
    return a.residue_ + Prime - b.residue_;
  }
  friend constexpr prime_field operator-(prime_field a) { return Prime - a.residue_; }
  friend constexpr prime_field operator*(prime_field a, prime_field b) {
    return static_cast<std::uint64_t>(a.residue_) * b.residue_;
  }
  friend constexpr prime_field operator/(prime_field a, prime_field b) {
    if (b == prime_field{}) throw std::domain_error("zero prime-field divisor");
    return detail::binary_power(a, b, Prime - 2,
                                [](auto x, auto y) { return x * y; });
  }
  // Fermat's identity in the prime field (TAOCP 4.6.2, eq. (5)).
  static constexpr prime_field inverse_frobenius(prime_field x) { return x; }
};

template <int Prime>
inline constexpr bool enable_exact_field<prime_field<Prime>> = true;
template <int Prime> struct field_coefficient_traits<prime_field<Prime>> {
  static constexpr bool value = true;
};
} // namespace polygnition::polynomial
