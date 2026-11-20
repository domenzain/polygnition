#pragma once

#include "polygnition/arithmetic.hpp"

namespace polygnition::polynomial {

// Return Q such that x^Residue Q(x^Stride) contains exactly the terms of P
// whose exponents equal Residue modulo Stride. Other residues are discarded.
// Owning storage follows the source's rebind policy; static sources stay
// static.
template <int Stride, int Residue, typename P>
  requires(Stride > 0 && Residue >= 0 && Residue < Stride &&
           detail::coefficient_polynomial_subject<P>)
[[nodiscard]] constexpr auto residue_coefficients(P const &p) {
  using traits = detail::polynomial_subject_traits_t<P>;
  constexpr int degree = traits::degree;
  constexpr int reduced_degree =
      degree < Residue ? 0 : (degree - Residue) / Stride;
  using result_type =
      typename traits::template rebind<typename traits::coefficient_type,
                                       reduced_degree>;
  constexpr auto kernel = []<typename Source>(Source const &source) {
    result_type result{};
    if constexpr (degree >= Residue) {
      for (int d = 0; d <= reduced_degree; ++d)
        result[detail::coefficient_storage_index(reduced_degree, d)] =
            source.coeff(Residue + Stride * d);
    }
    return result;
  };
  return detail::constexpr_lifted<kernel>(p);
}

namespace detail {
// Feed a residue directly into the shared FMA fold, without constructing a
// polynomial on each call. Owning residue_coefficients remains useful when
// the extracted coefficients will be retained for many evaluations.
template <int Stride, int Residue, typename P, typename X>
[[nodiscard]] POLYGNITION_DETAIL_ALWAYS_INLINE constexpr auto
evaluate_residue(P const &p, X const &x) {
  constexpr int degree =
      (polynomial_subject_traits_t<P>::degree - Residue) / Stride;
  using coefficient = polynomial_coefficient_t<P>;
  using seed = coefficient_embedding_t<coefficient, X>;
  auto const leading =
      lift_coefficient<seed>(p.coeff(Residue + Stride * degree));
  if constexpr (degree == 0) {
    return leading;
  } else {
    auto const variable = eval_variable<seed, coefficient>(x);
    return indexed_fma_fold<seed>(
        leading, [&](auto) { return variable; },
        [&](auto index) {
          return p.coeff(Residue + Stride * (degree - 1 - int(index)));
        },
        std::make_index_sequence<degree>{});
  }
}

template <int Stride, typename P, typename Scalar = error_scalar_t<polynomial_coefficient_t<P>>,
          typename X>
  requires(Stride == 1 || polynomial_subject_traits_t<P>::degree < Stride ||
           requires(X const &x) { x * x; })
[[nodiscard]] constexpr auto shared_residue_argument(X const &x) {
  if constexpr (polynomial_subject_traits_t<P>::degree < Stride) {
    return x;
  } else {
    return variable_power<Stride>(promote_power_argument<Scalar>(x));
  }
}

template <int Residue, typename P, typename X>
using opposite_residue_result_t = decltype(evaluate(
    horner, residue_coefficients<2, Residue>(std::declval<P const &>()),
    shared_residue_argument<2, P>(
        std::declval<X const &>())));

template <typename P, typename X>
concept opposite_points_evaluable =
    horner_evaluable_at<P, X> &&
    (polynomial_subject_traits_t<P>::degree == 0 ||
     requires(X const &x, opposite_residue_result_t<0, P, X> const &even,
              opposite_residue_result_t<1, P, X> const &odd) {
       polygnition::fma(odd, x, even);
       polygnition::fma(-odd, x, even);
     });
} // namespace detail

// Reduce P(X) modulo X^Stride - a. The coefficient of X^r is the r-th
// residue polynomial evaluated at a. Only actual residues are evaluated; the
// result degree is min(degree(P), Stride-1). The coefficient algebra must be
// closed (scalars and Taylor jets qualify; growing polynomial degrees do not).
template <int Stride, typename P, typename A>
  requires(Stride > 0 && detail::extended_polynomial_operand<P>) &&
          requires {
            typename detail::coefficient_embedding_t<
                detail::polynomial_coefficient_t<P>, A>;
          } &&
          closed_ring<detail::coefficient_embedding_t<
              detail::polynomial_coefficient_t<P>, A>> &&
          detail::horner_evaluable_at<P, A> &&
          detail::coefficient_liftable_to<
              detail::coefficient_embedding_t<
                  detail::polynomial_coefficient_t<P>, A>,
              detail::eval_result_t<P, A>>
[[nodiscard]] constexpr auto remainder_binomial(P const &p, A const &a) {
  constexpr auto kernel = []<typename Source, typename Argument>(
                              Source const &source, Argument const &argument) {
    constexpr int degree = detail::polynomial_subject_traits_t<Source>::degree;
    constexpr int reduced = degree < Stride ? degree : Stride - 1;
    using R = detail::coefficient_embedding_t<
        detail::polynomial_coefficient_t<Source>, Argument>;
    polynomial_t<R, reduced> result{};
    if constexpr (degree < Stride) {
      for (std::size_t i = 0; i < result.size(); ++i)
        result[i] = detail::lift_coefficient<R>(source[i]);
    } else {
      [&]<std::size_t... I>(std::index_sequence<I...>) {
        ((result[static_cast<std::size_t>(reduced) - I] =
              detail::lift_coefficient<R>(
                  detail::evaluate_residue<Stride, static_cast<int>(I)>(
                      source, argument))),
         ...);
      }(std::make_index_sequence<static_cast<std::size_t>(reduced + 1)>{});
    }
    return result;
  };
  return detail::constexpr_lifted<kernel>(p, a);
}

// TAOCP vol. 2, §4.6.4, eq. (4), pp. 487–488. Evaluate P(x) and P(-x),
// in that order, from shared even/odd Horner chains.
// Powers, coefficient embedding, FMA, and argument grading use the same
// fragments as ordinary evaluation. No assumption about zero coefficients.
template <typename P, typename X>
  requires detail::opposite_points_evaluable<P, X>
[[nodiscard]] constexpr auto evaluate_opposite_points(P const &p, X const &x) {
  constexpr auto kernel = []<typename Source, typename Argument>(
                              Source const &source, Argument const &argument) {
    if constexpr (detail::polynomial_subject_traits_t<Source>::degree == 0) {
      auto const value = evaluate(horner, source, argument);
      return std::pair{value, value};
    } else {
      auto const square = detail::shared_residue_argument<2, Source>(argument);
      auto const even = detail::evaluate_residue<2, 0>(source, square);
      auto const odd = detail::evaluate_residue<2, 1>(source, square);
      return std::pair{polygnition::fma(odd, argument, even),
                       polygnition::fma(-odd, argument, even)};
    }
  };
  return detail::constexpr_lifted<kernel>(p, x);
}

} // namespace polygnition::polynomial
