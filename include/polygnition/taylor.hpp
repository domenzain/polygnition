#pragma once
#include "polygnition/arithmetic.hpp"
#include <algorithm>
#include <concepts>
#include <ranges>
#include <tuple>
#include <type_traits>
#include <utility>

namespace polygnition::polynomial {
namespace detail {
template <typename T>
[[nodiscard]] constexpr auto scale_by_factorial(T value, int n) -> T {
  for (int factor = 2; factor <= n; ++factor) {
    value = derivative_coeff(value, factor);
  }
  return value;
}

} // namespace detail

// Represents a truncated Taylor series in ε:
// value + a₁ε + a₂ε² + ... + aₙεⁿ, where aₖ = f⁽ᵏ⁾(x) / k!.
// Layout follows polynomial_t's high-to-low order: [aₙ, ..., a₁, value].
template <typename T, int Order>
struct taylor_series : polynomial_t<T, Order> {
  using taylor_series_marker = void;

  // K-th derivative: f⁽ᴷ⁾ = cₖ * K!
  template <int K> [[nodiscard]] constexpr T derivative() const {
    static_assert(K >= 0, "Derivative order must be non-negative");
    return detail::scale_by_factorial((*this).template coeff<K>(), K);
  }

  // { f(x), f'(x), f''(x), ... }
  [[nodiscard]] constexpr auto jet() const {
    return make_derivatives(std::make_integer_sequence<int, Order + 1>{});
  }

private:
  // unpack sequence 0..N into derivative calls
  template <int... K>
  constexpr auto make_derivatives(std::integer_sequence<int, K...>) const {
    return std::tuple{derivative<K>()...};
  }
};

template <typename T, int Order>
struct polynomial_subject_traits<taylor_series<T, Order>>
    : polynomial_subject_defaults<T, Order,
                                  storage_category::runtime,
                                  subject_kind::graded_series> {
  template <typename R, int D> using rebind = taylor_series<R, D>;
  using grading = truncate_grading<Order>;
};

namespace detail {
template <typename T>
concept taylor_series_operand = polynomial_subject<T> && requires {
  typename std::remove_cvref_t<T>::taylor_series_marker;
  { std::remove_cvref_t<T>::degree } -> std::convertible_to<int>;
};

} // namespace detail

// NOTE: taylor_series{cₙ, …, c₀}; deduction guide
template <class T, class... U>
taylor_series(T, U...) -> taylor_series<std::common_type_t<T, U...>, sizeof...(U)>;

template <typename T> using dual = taylor_series<T, 1>;

template <typename T>
concept taylor_polynomial = detail::taylor_series_operand<T>;

static_assert(closed_ring<taylor_series<double, 2>>);
static_assert(std::is_aggregate_v<taylor_series<double, 0>>);

template <int Order, typename P, typename X>
  requires detail::graded_polynomial_operand<P> &&
           detail::horner_evaluable_at<P, X>
[[nodiscard]] constexpr auto series_expansion(P const &p, X const &x) {
  static_assert(Order >= 0, "series expansion order must be non-negative");
  using seed =
      detail::coefficient_embedding_t<detail::polynomial_coefficient_t<P>, X>;
  auto shifted = detail::truncated_shift_composition<seed, Order>(p, x);
  return taylor_series<typename decltype(shifted)::value_type, Order>{
      std::move(shifted)};
}

} // namespace polygnition::polynomial
