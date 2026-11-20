#pragma once

#include "polygnition/taylor.hpp"
#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <type_traits>

namespace polygnition::polynomial {
namespace detail {
// Each differential identity determines the next coefficient from the prefix.
template <std::floating_point T, int Order, typename Seed, typename Weight>
constexpr auto weighted_series(taylor_series<T, Order> const &input, T constant,
                               Seed seed, Weight weight) {
  taylor_series<T, Order> result{};
  result.template coeff<0>() = constant;
  for (int n = 1; n <= Order; ++n) {
    T sum = seed(n);
    for (int k = 1; k <= n; ++k) {
      auto const fraction = static_cast<T>(k) / static_cast<T>(n);
      sum = polygnition::fma(weight(fraction) * input.coeff(k),
                             result.coeff(n - k), sum);
    }
    result[coefficient_storage_index(Order, n)] = sum;
  }
  return result;
}
} // namespace detail

// The normalized constants keep these operations purely algebraic in C++23.
// TAOCP 4.7, exercise 4: W' = V'W when W = exp(V).
template <std::floating_point T, int Order>
[[nodiscard]] constexpr auto series_exp(taylor_series<T, Order> const &v) {
  if (v.template coeff<0>() != T{0})
    throw std::domain_error("series_exp requires a zero constant");
  return detail::weighted_series(
      v, T{1}, [](int) { return T{0}; }, [](T fraction) { return fraction; });
}

// V W' = V' when W = log(V).
template <std::floating_point T, int Order>
[[nodiscard]] constexpr auto series_log(taylor_series<T, Order> const &v) {
  if (v.template coeff<0>() != T{1})
    throw std::domain_error("series_log requires a unit constant of one");
  return detail::weighted_series(
      v, T{0}, [&](int n) { return v.coeff(n); },
      [](T fraction) { return fraction - T{1}; });
}

// V W' = exponent V'W for W = V^exponent (TAOCP 4.7, equation 9).
template <std::floating_point T, int Order>
[[nodiscard]] constexpr auto series_power(taylor_series<T, Order> const &v,
                                          std::type_identity_t<T> exponent) {
  if (v.template coeff<0>() != T{1} || !std::isfinite(exponent))
    throw std::domain_error(
        "series_power requires constant one and a finite exponent");
  if (exponent == T{1})
    return v;
  if (exponent == T{0}) {
    taylor_series<T, Order> one{};
    one.template coeff<0>() = T{1};
    return one;
  }
  return detail::weighted_series(
      v, T{1}, [](int) { return T{0}; },
      [exponent](T fraction) {
        return exponent * fraction + (fraction - T{1});
      });
}

namespace detail {
// If F(W)=z through degree Known, the Newton correction starts at Known+1.
template <int Known, std::floating_point T, int Order>
constexpr void extend_inverse(taylor_series<T, Order> const &input,
                              taylor_series<T, Order> &inverse) {
  constexpr int block = Known + std::min(Known + 1, Order - Known);
  polynomial_t<T, block> forward{};
  taylor_series<T, block> estimate{};
  std::copy_n(input.end() - (block + 1), block + 1, forward.begin());
  std::copy_n(inverse.end() - (block + 1), block + 1, estimate.begin());
  auto residual = -evaluate(horner, forward, estimate);
  // The exact lower coefficients of z-F(W) vanish. Keep any rounding in
  // these solved equations from feeding back into the new coefficients.
  std::fill_n(residual.end() - (Known + 1), Known + 1, T{0});
  auto const correction =
      residual / evaluate(horner, differentiate(forward), estimate);
  std::copy_n(correction.begin(), block - Known, inverse.end() - (block + 1));
  if constexpr (block < Order)
    extend_inverse<block>(input, inverse);
}
} // namespace detail

// Local compositional inverse W with V(W(z)) = z (TAOCP 4.7, Algorithm N).
template <std::floating_point T, int Order>
  requires(Order >= 1)
[[nodiscard]] constexpr auto revert_series(taylor_series<T, Order> const &v) {
  auto const slope = v.template coeff<1>();
  if (v.template coeff<0>() != T{0} || slope == T{0} || !std::isfinite(slope))
    throw std::domain_error(
        "revert_series requires zero constant and finite nonzero slope");
  taylor_series<T, Order> inverse{};
  inverse.template coeff<1>() = T{1} / slope;
  if constexpr (Order > 1)
    detail::extend_inverse<1>(v, inverse);
  return inverse;
}
} // namespace polygnition::polynomial
