#pragma once
#include "polygnition/cyclic.hpp"
#include <algorithm>
#include <array>
#include <bit>
#include <complex>
#include <concepts>
#include <cstddef>
#include <type_traits>

namespace polygnition::polynomial {

// TAOCP vol. 2, §4.6.4, ex. 57 (p. 521).
// A full convolution needs at least degree(A) + degree(B) + 1 Fourier samples.
// Keep the canonical twiddles across similar products. T sets working precision.
template <int MaxProductDegree, std::floating_point T = double>
  requires (MaxProductDegree >= 0)
class fft_product_plan {
  static constexpr auto size = std::bit_ceil(static_cast<std::size_t>(MaxProductDegree) + 1);
  using C = std::complex<T>;
  cyclic_points_prepared_t<size, C> grid_ = prepare_cyclic_points<size, T>();

public:
  fft_product_plan() = default;
  // Supplied powers must be those of a primitive size-th root on the unit circle.
  constexpr explicit fft_product_plan(std::array<C, size> const &roots) : grid_(roots) {}

  template <detail::extended_polynomial_operand A, detail::extended_polynomial_operand B>
    requires (detail::polynomial_subject_traits_t<A>::degree +
              detail::polynomial_subject_traits_t<B>::degree <= MaxProductDegree) &&
             std::constructible_from<C, detail::polynomial_coefficient_t<A>> &&
             std::constructible_from<C, detail::polynomial_coefficient_t<B>>
  [[nodiscard]] constexpr auto operator()(A const &a, B const &b) const {
    constexpr int degree = detail::polynomial_subject_traits_t<A>::degree +
                           detail::polynomial_subject_traits_t<B>::degree;
    constexpr bool real = std::is_arithmetic_v<detail::polynomial_coefficient_t<A>> &&
                          std::is_arithmetic_v<detail::polynomial_coefficient_t<B>>;
    auto transform = [&](auto const &p) {
      std::array<split_complex<T>, size> values{};
      // Descending coefficient storage works for both inputs and their product.
      for (std::size_t i = 0; i < p.size(); ++i) values[i] = detail::lift_coefficient<split_complex<T>>(p[i]);
      detail::cyclic_transform(values, grid_.roots());
      return values;
    };
    auto spectrum = transform(a);
    auto other = transform(b);
    for (std::size_t i = 0; i < size; ++i) spectrum[i] = spectrum[i] * other[i];
    detail::inverse_cyclic_transform(spectrum, grid_.roots());
    polynomial_t<std::conditional_t<real, T, C>, degree> result{};
    for (std::size_t i = 0; i < result.size(); ++i) {
      if constexpr (real) result[i] = spectrum[i].real;
      else result[i] = detail::lift_coefficient<C>(spectrum[i]);
    }
    return result;
  }
};

template <int MaxProductDegree, std::floating_point T = double>
[[nodiscard]] auto prepare_fft_product() {
  return fft_product_plan<MaxProductDegree, T>{};
}
template <int MaxProductDegree, std::floating_point T, std::size_t Count>
  requires (MaxProductDegree >= 0 &&
            Count == std::bit_ceil(static_cast<std::size_t>(MaxProductDegree) + 1))
[[nodiscard]] constexpr auto prepare_fft_product(std::array<std::complex<T>, Count> const &roots) {
  return fft_product_plan<MaxProductDegree, T>{roots};
}
} // namespace polygnition::polynomial
