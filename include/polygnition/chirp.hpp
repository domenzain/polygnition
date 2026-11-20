#pragma once
#include "polygnition/cyclic.hpp"
#include <bit>
#include <cstdint>

namespace polygnition::polynomial {

// Bluestein, TAOCP vol. 2, §4.3.3, ex. 16 (pp. 318, 634).
// Write ω^(jk) as h(j) h(k) / h(j-k), where h(j) = exp(iπj²/N).
// Padding the symmetric kernel leaves a linear convolution in the first N bins.
template <std::size_t Count, std::floating_point T>
  requires (Count > 0 && Count <= std::bit_floor(
      static_cast<unsigned>(std::numeric_limits<int>::max())) / 2)
class chirp_points_plan {
  using C = split_complex<T>;
  static constexpr std::size_t length = std::bit_ceil(2 * Count - 1);
  std::array<C, length> roots_{};
  std::array<C, Count> chirp_{};
  std::array<C, length> kernel_{};

public:
  template <typename Root>
  constexpr chirp_points_plan(cyclic_points_prepared_t<2 * Count, Root> const &half_steps,
                              cyclic_points_prepared_t<length, Root> const &fft) {
    for (std::size_t k = 0; k < length; ++k)
      roots_[k] = detail::lift_coefficient<C>(fft.roots()[k]);
    for (std::size_t j = 0; j < Count; ++j) {
      auto phase = (std::uint64_t{j} * j) % (2 * Count);
      chirp_[j] = detail::lift_coefficient<C>(half_steps.roots()[phase]);
      kernel_[j] = C{chirp_[j].real, -chirp_[j].imag};
      if (j != 0) kernel_[length - j] = kernel_[j];
    }
    detail::cyclic_transform(kernel_, roots_);
  }

  template <detail::extended_polynomial_operand P, typename X = int>
    requires std::same_as<detail::cyclic_result_t<P, X, C>, C>
  [[nodiscard]] constexpr auto operator()(P const &p, X const &origin = 1) const {
    auto values = [&] {
      if constexpr (std::is_arithmetic_v<X> &&
                    std::is_arithmetic_v<detail::polynomial_coefficient_t<P>>)
        return detail::cyclic_coefficients<Count, C>(p, origin);
      else
        return detail::cyclic_coefficients<Count, C>(p, detail::lift_coefficient<C>(origin));
    }();
    std::array<C, length> work{};
    for (std::size_t j = 0; j < Count; ++j) work[j] = values[j] * chirp_[j];
    detail::cyclic_transform(work, roots_);
    for (std::size_t j = 0; j < length; ++j) work[j] = work[j] * kernel_[j];
    detail::inverse_cyclic_transform(work, roots_);
    std::array<std::complex<T>, Count> result{};
    for (std::size_t j = 0; j < Count; ++j)
      result[j] = detail::lift_coefficient<std::complex<T>>(work[j] * chirp_[j]);
    return result;
  }
};

// half_step is exp(iπ/Count) for the positive-exponent grid. Its conjugate
// reverses the grid. fft_root is primitive of order bit_ceil(2*Count-1).
template <std::size_t Count, std::floating_point T>
[[nodiscard]] constexpr auto prepare_chirp_points(std::complex<T> half_step,
                                                  std::complex<T> fft_root) {
  return chirp_points_plan<Count, T>{
      prepare_cyclic_points<2 * Count>(detail::lift_coefficient<split_complex<T>>(half_step)),
      prepare_cyclic_points<std::bit_ceil(2 * Count - 1)>(detail::lift_coefficient<split_complex<T>>(fft_root))};
}

template <std::size_t Count, std::floating_point T = double>
[[nodiscard]] auto prepare_chirp_points() {
  return chirp_points_plan<Count, T>{
      prepare_cyclic_points<2 * Count, T>(),
      prepare_cyclic_points<std::bit_ceil(2 * Count - 1), T>()};
}
} // namespace polygnition::polynomial
