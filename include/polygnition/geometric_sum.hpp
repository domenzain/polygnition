#pragma once

#include "polygnition/arithmetic.hpp"

#include <concepts>
#include <type_traits>

namespace polygnition::polynomial {

namespace detail {

template <typename X> using geometric_value_t = std::remove_cvref_t<X>;

template <typename X, typename Coefficient>
  requires coefficient_liftable_to<constant_shape_t<geometric_value_t<X>>,
                                   Coefficient>
[[nodiscard]] constexpr auto geometric_constant(Coefficient const &coefficient)
    -> constant_shape_t<geometric_value_t<X>> {
  using result_type = constant_shape_t<geometric_value_t<X>>;
  return lift_coefficient<result_type>(coefficient);
}

template <typename Power, typename Sum> struct geometric_block {
  Power power;
  Sum sum;
};

template <typename A, typename B>
[[nodiscard]] constexpr auto compose_geometric_sum(A const &first,
                                                   B const &second) {
  return polygnition::fma(first.power, second.sum, first.sum);
}

template <typename A, typename B>
[[nodiscard]] constexpr auto compose_geometric_blocks(A const &first,
                                                      B const &second) {
  return geometric_block{first.power * second.power,
                         compose_geometric_sum(first, second)};
}

template <int Terms, typename X>
[[nodiscard]] constexpr auto geometric_block_for(X const &x) {
  static_assert(Terms > 0, "geometric blocks require a positive length");
  if constexpr (Terms == 1) {
    using value_type = geometric_value_t<X>;
    return geometric_block{static_cast<value_type>(x),
                           geometric_constant<X>(1)};
  } else if constexpr ((Terms & 1) == 0) {
    auto const half = geometric_block_for<Terms / 2>(x);
    return compose_geometric_blocks(half, half);
  } else {
    auto const lower = geometric_block_for<Terms - 1>(x);
    auto const unit = geometric_block_for<1>(x);
    return compose_geometric_blocks(lower, unit);
  }
}

template <int Terms, typename X>
[[nodiscard]] constexpr auto geometric_sum_for(X const &x) {
  static_assert(Terms >= 0, "geometric sum length must be non-negative");
  if constexpr (Terms == 0) {
    return geometric_constant<X>(0);
  } else if constexpr (Terms == 1) {
    return geometric_constant<X>(1);
  } else if constexpr ((Terms & 1) == 0) {
    auto const half = geometric_block_for<Terms / 2>(x);
    return compose_geometric_sum(half, half);
  } else {
    auto const lower = geometric_block_for<Terms - 1>(x);
    auto const unit = geometric_block_for<1>(x);
    return compose_geometric_sum(lower, unit);
  }
}

template <int Terms, typename X>
concept geometric_sum_operand = requires(X const &x) {
  typename constant_shape_t<geometric_value_t<X>>;
  {
    static_cast<geometric_value_t<X>>(x)
  } -> std::same_as<geometric_value_t<X>>;
  {
    lift_coefficient<constant_shape_t<geometric_value_t<X>>>(0)
  } -> std::same_as<constant_shape_t<geometric_value_t<X>>>;
  {
    lift_coefficient<constant_shape_t<geometric_value_t<X>>>(1)
  } -> std::same_as<constant_shape_t<geometric_value_t<X>>>;
} && (Terms <= 1 || requires(X const &x) {
                                  x * x;
                                  polygnition::fma(x, x, x);
                                });

} // namespace detail

/**
 * Return the finite geometric sum 1 + x + ... + x^(Terms - 1).
 *
 * TAOCP vol. 2, §4.6.4, ex. 43 (p. 519) relates the sum to an addition chain.
 * Binary blocks carry both x^m and 1 + x + ... + x^(m - 1). Their
 * compile-time types are allowed to grow with ordinary polynomial degrees,
 * while truncating graded subjects keep their existing grading.
 */
template <int Terms, typename X>
  requires(Terms >= 0 && detail::geometric_sum_operand<Terms, X>)
[[nodiscard]] constexpr auto geometric_sum(X const &x) {
  constexpr auto kernel = []<typename Value>(Value const &value) {
    return detail::geometric_sum_for<Terms>(value);
  };
  return detail::constexpr_lifted<kernel>(x);
}

} // namespace polygnition::polynomial
