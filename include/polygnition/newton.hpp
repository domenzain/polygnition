#pragma once
#include "polygnition/poly.hpp"
#include <algorithm>
#include <array>
#include <concepts>
#include <limits>
#include <stdexcept>
#include <type_traits>

namespace polygnition::polynomial {

// Newton basis, with coefficients in high-to-low order:
// (...(a_n (x-node[n-1]) + a_{n-1})...) (x-node[0]) + a_0.
// Keeping this basis avoids an often ill-conditioned expansion into monomials.
template <std::floating_point T, int N>
  requires(N >= 0)
struct newton_preprocessed_t
    : evaluatable_interface<newton_preprocessed_t<T, N>> {
  using value_type = T;
  std::array<T, static_cast<std::size_t>(N)> nodes{};
  polynomial_t<T, N> coefficients{};
};

template <typename T, int N>
struct polynomial_subject_traits<newton_preprocessed_t<T, N>>
    : polynomial_subject_defaults<T, N, storage_category::runtime,
                                  subject_kind::preprocessed_evaluatable> {
  static constexpr auto native_strategy =
      algorithm_choice{strategy_category::newton, 0};
};

// Divided differences, TAOCP vol. 2, §4.6.4, eq. (44) (p. 504).
// Node order is retained; it can affect conditioning. The error_bound on the
// returned representation covers evaluation, not interpolation or data errors.
template <typename X, typename Y, std::size_t Count>
  requires(Count > 0) && std::floating_point<std::common_type_t<X, Y>> &&
          arithmetic<X> && arithmetic<Y>
[[nodiscard]] constexpr auto
preprocess_newton(std::array<X, Count> const &nodes,
                  std::array<Y, Count> const &values) {
  using R = std::common_type_t<X, Y>;
  constexpr auto finite = [](R value) {
    return value >= -std::numeric_limits<R>::max() &&
           value <= std::numeric_limits<R>::max();
  };
  auto differences = std::array<R, Count>{};
  for (std::size_t i = 0; i < Count; ++i) {
    if (!finite(static_cast<R>(nodes[i])) ||
        !finite(static_cast<R>(values[i]))) {
      throw std::invalid_argument{
          "polygnition Newton preprocessing requires finite nodes and values"};
    }
    differences[i] = static_cast<R>(values[i]);
  }
  for (std::size_t order = 1; order < Count; ++order) {
    for (std::size_t i = Count; i-- > order;) {
      auto const divisor =
          static_cast<R>(nodes[i]) - static_cast<R>(nodes[i - order]);
      if (divisor == R{} || !finite(divisor)) {
        throw std::invalid_argument{"polygnition Newton preprocessing requires "
                                    "distinct nodes with finite differences"};
      }
      differences[i] = (differences[i] - differences[i - 1]) / divisor;
      if (!finite(differences[i])) {
        throw std::invalid_argument{
            "polygnition Newton divided differences must be finite"};
      }
    }
  }
  newton_preprocessed_t<R, static_cast<int>(Count - 1)> out{};
  std::ranges::reverse_copy(differences, out.coefficients.begin());
  std::copy_n(nodes.begin(), out.nodes.size(), out.nodes.begin());
  return out;
}

namespace detail {
template <>
struct evaluation_scheme_impl<algorithm::newton_t>
    : evaluation_scheme_base<algorithm::newton_t, false> {
  using trace_domain = complex_radius_trace_domain;

  template <typename T, int N>
  [[nodiscard]] static constexpr auto
  prepare(algorithm::newton_t, newton_preprocessed_t<T, N> const &pre) noexcept
      -> newton_preprocessed_t<T, N> const & {
    return pre;
  }

  // Eq. (43) (p. 504) evaluates the Newton form with factors x - node[i].
  template <typename Compute, typename T, int N, typename Var>
  [[nodiscard]] POLYGNITION_DETAIL_ALWAYS_INLINE static constexpr auto
  eval(newton_preprocessed_t<T, N> const &pre, Var const &x) {
    if constexpr (N == 0) {
      return lift_coefficient<Compute>(pre.coefficients[0]);
    } else {
      auto const variable = recurrence_variable<Compute>(x);
      return indexed_fma_fold<Compute>(
          lift_coefficient<Compute>(pre.coefficients[0]),
          [&](auto step) {
            constexpr auto index = decltype(step)::value;
            return variable -
                   lift_coefficient<Compute>(pre.nodes[N - 1 - index]);
          },
          [&](auto step) {
            return pre.coefficients[decltype(step)::value + 1];
          },
          std::make_index_sequence<static_cast<std::size_t>(N)>{});
    }
  }
};
} // namespace detail
} // namespace polygnition::polynomial
