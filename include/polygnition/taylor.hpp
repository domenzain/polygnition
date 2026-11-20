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

namespace detail {
template <typename T>
concept series_division_coefficient =
    field_coefficient<T> &&
    ring_ops<T> && (is_lanes_v<T> || std::equality_comparable<T>) &&
    requires(T a, T b) {
      { a / b } -> std::convertible_to<T>;
    };

template <series_division_coefficient T>
constexpr auto series_division_by(T constant) {
  if constexpr (is_lanes_v<T>) {
    for (std::size_t i = 0; i < T::size(); ++i)
      if (constant[i] == 0)
        throw std::domain_error{
            "Taylor division requires a nonzero constant in every lane"};
  } else if (constant == T{}) {
    throw std::domain_error{"Taylor division requires a nonzero constant"};
  }
  return [constant](T const &value) -> T { return value / constant; };
}

// The stored coefficients of a polynomial are complete. A Taylor prefix only
// determines its own order, regardless of the values in its leading slots.
template <typename P, int Order>
concept known_through_order =
    !graded_polynomial_operand<P> || extended_polynomial_operand<P> ||
    (taylor_polynomial<P> && Order <= graded_operand_degree<P>());
} // namespace detail

// Expand A/B around zero to the requested order (TAOCP 4.7, equation 3).
template <int Order, typename A, typename B>
  requires(Order >= 0) && detail::known_through_order<A, Order> &&
          detail::graded_polynomial_operand<B> &&
          detail::known_through_order<B, Order> &&
          detail::series_division_coefficient<detail::coefficient_join_t<
              detail::graded_operand_coefficient_t<A>,
              detail::graded_operand_coefficient_t<B>>>
[[nodiscard]] constexpr auto series_quotient(A const &numerator,
                                             B const &denominator) {
  using R = detail::coefficient_join_t<detail::graded_operand_coefficient_t<A>,
                                       detail::graded_operand_coefficient_t<B>>;
  auto const divide = detail::series_division_by(
      detail::lift_coefficient<R>(denominator.template coeff<0>()));
  taylor_series<R, Order> quotient{};
  auto const &source = detail::as_graded(numerator);
  for (int k = 0; k <= Order; ++k) {
    R remainder = detail::graded_coefficient_as<R>(source, k);
    for (int j = 1; j <= std::min(k, detail::graded_operand_degree<B>()); ++j)
      remainder = remainder - quotient.coeff(k - j) *
                   detail::lift_coefficient<R>(denominator.coeff(j));
    quotient[detail::coefficient_storage_index(Order, k)] = divide(remainder);
  }
  return quotient;
}

// A Taylor denominator limits the precision of the quotient.
template <typename A, typename B, int Order>
  requires(!detail::graded_polynomial_operand<A> || taylor_polynomial<A>) &&
          detail::series_division_coefficient<detail::coefficient_join_t<
              detail::graded_operand_coefficient_t<A>, B>>
[[nodiscard]] constexpr auto
operator/(A const &numerator, taylor_series<B, Order> const &denominator) {
  constexpr int order =
      taylor_polynomial<A> ? std::min(Order, detail::graded_operand_degree<A>())
                           : Order;
  return series_quotient<order>(numerator, denominator);
}

template <typename A, int Order, typename B>
  requires(!detail::graded_polynomial_operand<B>) &&
          detail::series_division_coefficient<detail::coefficient_join_t<A, B>>
[[nodiscard]] constexpr auto operator/(taylor_series<A, Order> const &numerator,
                                       B const &denominator) {
  using R = detail::coefficient_join_t<A, B>;
  auto const divisor = detail::lift_coefficient<R>(denominator);
  return detail::transform_graded_value<taylor_series<R, Order>>(
      numerator, detail::series_division_by(divisor));
}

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
