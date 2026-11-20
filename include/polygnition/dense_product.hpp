#pragma once
#include "polygnition/arithmetic.hpp"
#include <algorithm>
#include <cstddef>

namespace polygnition::polynomial {
namespace detail {
template <int Offset, int Count, typename P>
[[nodiscard]] constexpr auto product_segment(P const &p) {
  polynomial_t<polynomial_coefficient_t<P>, Count - 1> part{};
  std::copy_n(p.begin() + Offset, Count, part.begin());
  return part;
}

template <int Cutoff, typename A, typename B>
[[nodiscard]] constexpr auto karatsuba_product(A const &a, B const &b) {
  constexpr int n = polynomial_subject_traits_t<A>::degree + 1;
  constexpr int m = polynomial_subject_traits_t<B>::degree + 1;
  constexpr int split = std::max(n, m) / 2;
  if constexpr (std::min(n, m) <= Cutoff || std::min(n, m) <= split) {
    return a * b;
  } else {
    // A = a1*x^split + a0, B = b1*x^split + b0. One product of sums
    // recovers both cross terms (TAOCP vol. 2, §4.3.3, eq. (2), p. 295).
    auto a1 = product_segment<0, n - split>(a);
    auto a0 = product_segment<n - split, split>(a);
    auto b1 = product_segment<0, m - split>(b);
    auto b0 = product_segment<m - split, split>(b);
    auto high = karatsuba_product<Cutoff>(a1, b1);
    auto low = karatsuba_product<Cutoff>(a0, b0);
    auto cross = karatsuba_product<Cutoff>(a1 + a0, b1 + b0) - high - low;
    polynomial_t<polynomial_coefficient_t<decltype(high)>, n + m - 2> result{};
    auto add_at = [&](auto const &part, int exponent) {
      auto start = result.size() - part.size() - exponent;
      for (std::size_t i = 0; i < part.size(); ++i)
        result[start + i] = result[start + i] + part[i];
    };
    add_at(high, 2 * split);
    add_at(cross, split);
    add_at(low, 0);
    return result;
  }
}
} // namespace detail

// Cutoff counts coefficients. Unbalanced products use the direct convolution.
template <int Cutoff = 32, detail::extended_polynomial_operand A,
          detail::extended_polynomial_operand B>
  requires (Cutoff > 0)
[[nodiscard]] constexpr auto multiply_karatsuba(A const &a, B const &b) {
  constexpr auto kernel = [](auto const &lhs, auto const &rhs) {
    using result_type = decltype(lhs * rhs);
    using R = typename result_type::value_type;
    if constexpr (std::integral<R> &&
                  (std::is_signed_v<R> || sizeof(R) < sizeof(unsigned))) {
      // Half-sums can exceed the signed range even for a representable final
      // product. Work modulo an unsigned word, then convert each result back.
      using U = std::make_unsigned_t<decltype(+R{})>;
      auto widen = []<typename P>(P const &p) {
        using wide_poly = polynomial_t<U, detail::polynomial_subject_traits_t<P>::degree>;
        return detail::transform_graded_value<wide_poly>(p, std::identity{});
      };
      auto product = detail::karatsuba_product<Cutoff>(widen(lhs), widen(rhs));
      return detail::transform_graded_value<result_type>(product, std::identity{});
    } else {
      return detail::karatsuba_product<Cutoff>(lhs, rhs);
    }
  };
  return detail::constexpr_lifted<kernel>(a, b);
}
} // namespace polygnition::polynomial
