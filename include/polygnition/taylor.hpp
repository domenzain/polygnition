#pragma once
#include "polygnition/arithmetic.hpp"
#include <algorithm>
#include <concepts>
#include <cstdint>
#include <limits>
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
    (field_coefficient<T> || (std::integral<T> && !std::same_as<T, bool>)) &&
    ring_ops<T> && (is_lanes_v<T> || std::equality_comparable<T>) &&
    requires(T a, T b) {
      { a / b } -> std::convertible_to<T>;
    };

// Keep the sign separate so the positive residual -min(T) can be divided by
// -1. Check each operation even on platforms without double-width integers.
template <typename T> struct signed_series_residual {
#ifdef __SIZEOF_INT128__
  using word = __uint128_t;
#else
  using word = std::uintmax_t;
#endif
  static constexpr word magnitude_of(T v) {
    return v < 0 ? word{0} - static_cast<word>(v) : static_cast<word>(v);
  }
  word magnitude;
  bool negative;
  constexpr signed_series_residual(T v = {})
      : magnitude(magnitude_of(v)), negative(v < 0) {}

  constexpr void subtract_product(T a, T b) {
    word const x = magnitude_of(a), y = magnitude_of(b);
    constexpr auto limit = std::numeric_limits<word>::max();
    if constexpr (std::numeric_limits<word>::digits <=
                  2 * std::numeric_limits<T>::digits) {
      if (x != 0 && y > limit / x)
        throw std::overflow_error{
            "signed Taylor residual exceeds accumulator range"};
    }
    word const term = x * y;
    if (negative != ((a < 0) != (b < 0))) {
      if (term > limit - magnitude)
        throw std::overflow_error{
            "signed Taylor residual exceeds accumulator range"};
      magnitude += term;
    } else if (term > magnitude) {
      magnitude = term - magnitude;
      negative = !negative;
    } else {
      magnitude -= term;
    }
  }
  constexpr auto divided_by(T unit) const -> T {
    bool const negate = negative != (unit < 0);
    if (magnitude > static_cast<word>(std::numeric_limits<T>::max()) + negate)
      throw std::overflow_error{"signed Taylor quotient is unrepresentable"};
    return static_cast<T>(negate ? word{0} - magnitude : magnitude);
  }
};

template <typename T>
using series_residual_t =
    std::conditional_t<std::signed_integral<T>, signed_series_residual<T>, T>;

template <series_division_coefficient T>
constexpr auto series_division_by(T constant) {
  if constexpr (std::unsigned_integral<T>) {
    if ((constant & 1u) == 0)
      throw std::domain_error{
          "unsigned Taylor division requires an odd constant"};
    // Newton iteration doubles the correct low bits of the modular inverse.
    // Work unsigned even when T would normally promote to signed int.
    using W = std::make_unsigned_t<decltype(+constant)>;
    W inverse = 1;
    for (int bits = 1; bits < std::numeric_limits<T>::digits; bits *= 2)
      inverse *= W{2} - static_cast<W>(constant) * inverse;
    return [inverse](T value) {
      return static_cast<T>(static_cast<W>(value) * inverse);
    };
  } else if constexpr (std::signed_integral<T>) {
    if (constant != T{1} && constant != T{-1})
      throw std::domain_error{
          "signed Taylor division requires a constant of +1 or -1"};
    return [constant](signed_series_residual<T> value) {
      return value.divided_by(constant);
    };
  } else {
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
}

template <typename T>
constexpr auto subtract_series_product(series_residual_t<T> residual,
                                       T const &a, T const &b)
    -> series_residual_t<T> {
  if constexpr (std::signed_integral<T>) {
    residual.subtract_product(a, b);
    return residual;
  } else if constexpr (std::unsigned_integral<T>) {
    using W = std::make_unsigned_t<decltype(+a)>;
    return static_cast<T>(static_cast<W>(residual) -
                          static_cast<W>(a) * static_cast<W>(b));
  } else {
    return residual - a * b;
  }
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
    detail::series_residual_t<R> remainder =
        detail::graded_coefficient_as<R>(source, k);
    for (int j = 1; j <= std::min(k, detail::graded_operand_degree<B>()); ++j)
      remainder = detail::subtract_series_product(
          remainder, quotient.coeff(k - j),
          detail::lift_coefficient<R>(denominator.coeff(j)));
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
