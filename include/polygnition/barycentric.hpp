#pragma once
#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <type_traits>

namespace polygnition::polynomial {

// TAOCP vol. 2, §4.6.4, pp. 504–505, eqs. (45)–(46).
// Node weights depend only on the grid, so every new sample table reuses them.
template <std::floating_point T, std::size_t Count>
  requires (Count > 0)
class barycentric_nodes {
  std::array<T, Count> nodes_;
  std::array<long double, Count> weights_{};

  // Some C++23 standard libraries still provide runtime-only frexp and ldexp.
  static constexpr auto fraction(long double x, int &exponent) -> long double {
    if consteval {
      exponent = 0;
      while (x >= 1 || x <= -1) { x *= 0.5L; ++exponent; }
      while (x < 0.5L && x > -0.5L) { x *= 2; --exponent; }
      return x;
    } else {
      return std::frexp(x, &exponent);
    }
  }

  static constexpr auto scale_down(long double x, int exponent) -> long double {
    if consteval {
      while (exponent++ < 0) x *= 0.5L;
      return x;
    } else {
      return std::ldexp(x, exponent);
    }
  }

public:
  explicit constexpr barycentric_nodes(std::array<T, Count> const &nodes)
      : nodes_(nodes) {
    std::array<std::int64_t, Count> exponents{};
    for (std::size_t i = 0; i < Count; ++i) {
      if (!std::isfinite(nodes[i]))
        throw std::invalid_argument{"barycentric nodes must be finite"};
      long double product = 1;
      for (std::size_t j = 0; j < Count; ++j) {
        if (i == j) continue;
        auto difference = static_cast<long double>(nodes[i]) - nodes[j];
        if (difference == 0 || !std::isfinite(difference))
          throw std::invalid_argument{"barycentric nodes need distinct finite differences"};
        // Split off powers of two so the product of many differences stays in range.
        int factor_exponent, product_exponent;
        product *= fraction(difference, factor_exponent);
        product = fraction(product, product_exponent);
        exponents[i] -= factor_exponent + product_exponent;
      }
      weights_[i] = 1 / product;
    }
    auto largest = *std::max_element(exponents.begin(), exponents.end());
    for (std::size_t i = 0; i < Count; ++i) {
      auto delta = exponents[i] - largest;
      if (delta < std::numeric_limits<long double>::min_exponent -
                      std::numeric_limits<long double>::digits - 2)
        throw std::range_error{"barycentric weight range exceeds working precision"};
      weights_[i] = scale_down(weights_[i], static_cast<int>(delta));
      if (weights_[i] == 0)
        throw std::range_error{"barycentric weight range exceeds working precision"};
    }
  }

  template <std::floating_point Y, std::floating_point X>
  [[nodiscard]] constexpr auto operator()(std::array<Y, Count> const &values,
                                          X x) const -> std::common_type_t<T, X, Y> {
    if (!std::isfinite(x))
      throw std::invalid_argument{"barycentric evaluation needs a finite point"};
    // Each scaled weight has magnitude at most two. Only sample types close
    // to the working exponent range need a guard for the numerator sum.
    constexpr int headroom = 2 + std::bit_width(Count);
    constexpr bool guard_values = std::numeric_limits<Y>::max_exponent + headroom >=
                                  std::numeric_limits<long double>::max_exponent;
    long double value_scale = 1;
    long double nearest = std::numeric_limits<long double>::max();
    for (std::size_t i = 0; i < Count; ++i) {
      if (x == nodes_[i]) return values[i];
      if constexpr (guard_values) {
        constexpr auto factor = 1.0L / std::bit_ceil(Count) / 4;
        constexpr auto limit = std::numeric_limits<long double>::max() * factor;
        if (values[i] > limit || values[i] < -limit) value_scale = factor;
      }
      auto difference = static_cast<long double>(x) - nodes_[i];
      nearest = std::min(nearest, difference < 0 ? -difference : difference);
    }
    long double numerator = 0, denominator = 0;
    for (std::size_t i = 0; i < Count; ++i) {
      // The common nearest-distance factor cancels and avoids a huge reciprocal.
      auto term = weights_[i] * (nearest / (static_cast<long double>(x) - nodes_[i]));
      numerator += term * (values[i] * value_scale);
      denominator += term;
    }
    if (denominator == 0)
      throw std::range_error{"barycentric denominator vanished in working precision"};
    return static_cast<std::common_type_t<T, X, Y>>((numerator / denominator) / value_scale);
  }
};

template <std::floating_point T, std::size_t Count>
[[nodiscard]] constexpr auto prepare_barycentric(std::array<T, Count> const &nodes) {
  return barycentric_nodes<T, Count>{nodes};
}
} // namespace polygnition::polynomial
