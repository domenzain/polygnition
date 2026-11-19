#pragma once
#include "polygnition/poly.hpp"

namespace polygnition::polynomial {
namespace detail {
template <typename A, typename B>
using sum_coefficient_t =
    coefficient_join_t<polynomial_coefficient_t<A>, polynomial_coefficient_t<B>>;
} // namespace detail

template <detail::graded_polynomial_operand A, detail::graded_polynomial_operand B>
  requires detail::coefficient_liftable_to<detail::sum_coefficient_t<A, B>,
                                           detail::polynomial_coefficient_t<A>> &&
           detail::coefficient_liftable_to<detail::sum_coefficient_t<A, B>,
                                           detail::polynomial_coefficient_t<B>> &&
           requires(detail::sum_coefficient_t<A, B> lhs,
                    detail::sum_coefficient_t<A, B> rhs) {
             { lhs + rhs } -> std::convertible_to<detail::sum_coefficient_t<A, B>>;
           }
[[nodiscard]] constexpr auto operator+(A const &a, B const &b) {
  constexpr auto add = [](auto const &lhs, auto const &rhs) {
    using coefficient = detail::sum_coefficient_t<A, B>;
    constexpr int degree = std::max(detail::polynomial_subject_traits_t<A>::degree,
                                    detail::polynomial_subject_traits_t<B>::degree);
    polynomial_t<coefficient, degree> result{};
    for (int exponent = 0; exponent <= degree; ++exponent)
      result[detail::coefficient_storage_index(degree, exponent)] =
          detail::lift_coefficient<coefficient>(lhs.coeff(exponent)) +
          detail::lift_coefficient<coefficient>(rhs.coeff(exponent));
    return result;
  };
  return detail::constexpr_lifted<add>(a, b);
}
} // namespace polygnition::polynomial
