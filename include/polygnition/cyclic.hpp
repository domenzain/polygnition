#pragma once

#include "polygnition/structured.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <concepts>
#include <cstddef>
#include <limits>
#include <numbers>
#include <type_traits>

namespace polygnition::polynomial {
namespace detail {
template <typename P, typename X, typename Root>
using cyclic_result_t = coefficient_operation_t<
    graded_binary_operation::add,
    coefficient_embedding_t<polynomial_coefficient_t<P>, X>, Root>;

// Positive-exponent DFT (TAOCP vol. 2, §4.3.3, eq. (35), p. 305).
// Power-of-two sizes use radix-two butterflies (§4.6.4, ex. 14, p. 516). Other sizes
// evaluate the already reduced polynomial with the same Horner/FMA fold.
template <typename R, typename Root, std::size_t Count>
constexpr void cyclic_transform(std::array<R, Count> &values,
                                std::array<Root, Count> const &roots) {
  if constexpr ((Count & (Count - 1)) == 0) {
    for (std::size_t i = 1, j = 0; i < Count; ++i) {
      auto bit = Count >> 1;
      for (; j & bit; bit >>= 1)
        j ^= bit;
      j ^= bit;
      if (i < j)
        std::swap(values[i], values[j]);
    }
    for (std::size_t width = 2; width <= Count; width *= 2) {
      auto const half = width / 2;
      auto const step = Count / width;
      for (std::size_t block = 0; block < Count; block += width) {
        for (std::size_t j = 0; j < half; ++j) {
          auto const even = values[block + j];
          auto const odd = j == 0 ? values[block + j + half]
                                  : values[block + j + half] *
                                        lift_coefficient<R>(roots[j * step]);
          // Materialize both outputs before overwriting either lane. This
          // also avoids a GCC 15 SLP miscompile of inlined complex scaling.
          R const sum = even + odd;
          R const difference = even - odd;
          values[block + j] = sum;
          values[block + j + half] = difference;
        }
      }
      if (width == Count)
        break; // Avoid unsigned wrap at the largest size.
    }
  } else {
    polynomial_t<R, static_cast<int>(Count - 1)> remainder{};
    for (std::size_t r = 0; r < Count; ++r)
      remainder[Count - 1 - r] = values[r];
    for (std::size_t k = 0; k < Count; ++k)
      values[k] = lift_coefficient<R>(evaluate(horner, remainder, roots[k]));
  }
}
// A second positive-exponent DFT sends index k to -k and multiplies by Count.
template <std::floating_point T, std::size_t Count, typename Root>
constexpr void inverse_cyclic_transform(std::array<split_complex<T>, Count> &values,
                                       std::array<Root, Count> const &roots) {
  cyclic_transform(values, roots);
  std::reverse(values.begin() + 1, values.end());
  for (auto &value : values) {
    value.real /= static_cast<T>(Count);
    value.imag /= static_cast<T>(Count);
  }
}

// All points on this orbit have the same Count-th power. Fold the exponent
// classes once and scale their coefficients by the powers of the origin.
template <std::size_t Count, typename R, typename P, typename X>
constexpr auto cyclic_coefficients(P const &p, X const &x) {
  auto const shared =
      shared_residue_argument<static_cast<int>(Count), P, error_scalar_t<R>>(x);
  auto const remainder =
      remainder_binomial<static_cast<int>(Count)>(p, shared);
  constexpr auto reduced_degree = decltype(remainder)::degree;
  std::array<R, Count> values{};
  values[0] = lift_coefficient<R>(remainder.coeff(0));
  if constexpr (reduced_degree > 0) {
    auto power = lift_coefficient<R>(x);
    for (int r = 1; r <= reduced_degree; ++r) {
      values[static_cast<std::size_t>(r)] =
          lift_coefficient<R>(remainder.coeff(r)) * power;
      if (r < reduced_degree)
        power = power * lift_coefficient<R>(x);
    }
  }
  return values;
}
} // namespace detail

// A caller-supplied primitive Count-th root omega defines the output order
// P(x), P(x*omega), ..., P(x*omega^(Count-1)). Its powers are retained once.
// Power-of-two sizes additionally require omega^(Count/2) = -1 (Count > 1).
// This holds for primitive roots over fields, but not over every ring.
// The caller promises the root identities; no approximate root test is imposed
// on exact rings. This also allows modular roots and Taylor coefficient
// algebras.
template <std::size_t Count, closed_ring Root>
  requires(Count > 0 &&
           Count <= static_cast<std::size_t>(std::numeric_limits<int>::max()))
class cyclic_points_prepared_t {
  std::array<Root, Count> roots_{};

public:
  constexpr explicit cyclic_points_prepared_t(Root const &omega) {
    roots_[0] = detail::lift_coefficient<Root>(1);
    for (std::size_t k = 1; k < Count; ++k)
      roots_[k] = roots_[k - 1] * omega;
  }

  // Each entry promises omega^k, with the same cyclic/half-turn identities.
  constexpr explicit cyclic_points_prepared_t(
      std::array<Root, Count> const &roots)
      : roots_(roots) {}

  [[nodiscard]] constexpr auto const &roots() const { return roots_; }

  template <typename P, typename X>
    requires detail::extended_polynomial_operand<P> &&
             requires { typename detail::cyclic_result_t<P, X, Root>; } &&
             closed_ring<detail::cyclic_result_t<P, X, Root>> &&
             requires(P const &p, X const &x) {
               remainder_binomial<static_cast<int>(Count)>(p, x);
             }
  [[nodiscard]] constexpr auto operator()(P const &p, X const &x) const {
    using R = detail::cyclic_result_t<P, X, Root>;
    auto values = detail::cyclic_coefficients<Count, R>(p, x);
    detail::cyclic_transform(values, roots_);
    return values;
  }

  template <typename P>
    requires requires(cyclic_points_prepared_t const &plan, P const &p) {
      plan(p, 1);
    }
  [[nodiscard]] constexpr auto operator()(P const &p) const {
    return (*this)(p, 1);
  }
};

template <std::size_t Count, closed_ring Root>
  requires(Count > 0 &&
           Count <= static_cast<std::size_t>(std::numeric_limits<int>::max()))
[[nodiscard]] constexpr auto prepare_cyclic_points(Root const &omega) {
  return cyclic_points_prepared_t<Count, Root>{omega};
}

// Convenience roots in the complex plane. These rounded roots satisfy the
// exact cyclic identities only to floating-point accuracy.
template <std::size_t Count, std::floating_point T = double>
  requires(Count > 0 &&
           Count <= static_cast<std::size_t>(std::numeric_limits<int>::max()))
[[nodiscard]] auto prepare_cyclic_points() {
  using C = std::complex<T>;
  std::array<C, Count> roots{};
  // Form each root independently to avoid radial drift from repeated powers
  // of one rounded root. Preserve the exactly representable cardinal points.
  for (std::size_t k = 0; k < Count; ++k) {
    if (k == 0)
      roots[k] = C{1, 0};
    else if (Count % 2 == 0 && k == Count / 2)
      roots[k] = C{-1, 0};
    else if (Count % 4 == 0 && k == Count / 4)
      roots[k] = C{0, 1};
    else if (Count % 4 == 0 && k == Count - Count / 4)
      roots[k] = C{0, -1};
    else {
      auto const angle = 2 * std::numbers::pi_v<long double> * k / Count;
      roots[k] =
          C{static_cast<T>(std::cos(angle)), static_cast<T>(std::sin(angle))};
    }
  }
  return cyclic_points_prepared_t<Count, C>{roots};
}

template <std::size_t Count, typename P, typename X, typename Root>
  requires requires(P const &p, X const &x, Root const &omega) {
    prepare_cyclic_points<Count>(omega)(p, x);
  }
[[nodiscard]] constexpr auto evaluate_cyclic_points(P const &p, X const &x,
                                                    Root const &omega) {
  return prepare_cyclic_points<Count>(omega)(p, x);
}

} // namespace polygnition::polynomial
