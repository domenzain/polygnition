#pragma once
#include "polygnition/poly.hpp"
#include <algorithm>
#include <array>
#include <complex>
#include <concepts>
#include <functional>
#include <stdexcept>
#include <type_traits>
#include <utility>

namespace polygnition::polynomial {
template <typename T> struct field_coefficient_traits {
  static constexpr bool value =
      std::floating_point<detail::scalar_component_t<std::remove_cvref_t<T>>>;
};

// Semantic gate for coefficient domains where division is accepted.
template <typename T>
concept field_coefficient =
    field_coefficient_traits<std::remove_cvref_t<T>>::value;

namespace detail {
template <field_coefficient T, typename U>
  requires requires(T const &coeff, U const &scalar) {
    typename coefficient_join_t<T, U>;
    lift_coefficient<coefficient_join_t<T, U>>(coeff);
    lift_coefficient<coefficient_join_t<T, U>>(scalar);
    lift_coefficient<coefficient_join_t<T, U>>(coeff) /
        lift_coefficient<coefficient_join_t<T, U>>(scalar);
  }
[[nodiscard]] constexpr auto divide_coeff(T const &coeff, U const &scalar)
    -> coefficient_join_t<T, U> {
  using result_t = coefficient_join_t<T, U>;
  auto const lhs = lift_coefficient<result_t>(coeff);
  auto const rhs = lift_coefficient<result_t>(scalar);

  return lhs / rhs;
}

template <typename T>
constexpr auto derivative_coeff(T const &coeff, int degree) {
  if constexpr (graded_polynomial_operand<T>) {
    return coeff * degree;
  } else {
    return coeff * lift_coefficient<std::remove_cvref_t<T>>(degree);
  }
}

template <polynomial_t P>
[[nodiscard]] consteval auto effective_degree_value() -> int {
  return representable_degree(static_polynomial_effective_degree<P>());
}

template <polynomial_t P, int NewDegree, std::size_t... I>
[[nodiscard]] consteval auto trim_static_value_impl(std::index_sequence<I...>) {
  using source_type = std::remove_cvref_t<decltype(P)>;
  using T = typename source_type::value_type;
  constexpr int source_degree = source_type::degree;
  return polynomial_t<T, NewDegree>{
      P[static_cast<std::size_t>(source_degree - NewDegree) + I]...};
}

template <polynomial_t P>
[[nodiscard]] consteval auto trim_static_value() {
  constexpr int new_degree = effective_degree_value<P>();
  return trim_static_value_impl<P, new_degree>(
      std::make_index_sequence<static_cast<std::size_t>(new_degree + 1)>{});
}

template <polynomial_t P>
using trimmed_static_poly_t = static_poly<trim_static_value<P>()>;

template <typename T>
concept extended_polynomial_operand =
    graded_polynomial_operand<T> &&
    std::same_as<typename polynomial_subject_traits_t<T>::grading,
                 extend_grading>;

template <typename T> struct scalar_graded_view {
  T const *value;

  template <int Degree>
  [[nodiscard]] constexpr decltype(auto) coeff() const noexcept {
    static_assert(Degree == 0, "scalar graded views only expose degree zero");
    return (*value);
  }

  [[nodiscard]] constexpr auto coeff(int coefficient_degree) const -> T {
    return coefficient_degree == 0 ? *value : T{};
  }

  [[nodiscard]] constexpr decltype(auto)
  operator[](std::size_t storage_index) const noexcept {
    return value[storage_index];
  }

  [[nodiscard]] constexpr auto begin() const noexcept -> T const * {
    return value;
  }

  [[nodiscard]] constexpr auto end() const noexcept -> T const * {
    return value + 1;
  }

  [[nodiscard]] static constexpr auto size() noexcept -> std::size_t {
    return 1;
  }
};

} // namespace detail

template <typename T>
struct polynomial_subject_traits<detail::scalar_graded_view<T>>
    : polynomial_subject_defaults<T, 0,
                                  storage_category::runtime> {};

namespace detail {
template <graded_polynomial_operand Operand>
[[nodiscard]] constexpr auto as_graded(Operand const &operand) noexcept
    -> Operand const & {
  return operand;
}

template <typename Scalar>
  requires(!graded_polynomial_operand<std::remove_cvref_t<Scalar>>)
[[nodiscard]] constexpr auto as_graded(Scalar const &scalar) noexcept {
  return scalar_graded_view<std::remove_cvref_t<Scalar>>{&scalar};
}

template <typename T>
using graded_view_t =
    std::remove_cvref_t<decltype(as_graded(std::declval<T const &>()))>;

template <typename T>
using graded_operand_coefficient_t = polynomial_coefficient_t<graded_view_t<T>>;

template <typename T> [[nodiscard]] consteval auto graded_operand_degree() -> int {
  return polynomial_subject_traits_t<graded_view_t<T>>::degree;
}

template <typename R, graded_polynomial_operand Operand>
[[nodiscard]] constexpr auto graded_coefficient_as(Operand const &operand,
                                                   int coefficient_degree)
    -> R {
  using operand_type = std::remove_cvref_t<Operand>;
  constexpr int static_degree = polynomial_subject_traits_t<operand_type>::degree;
  if (coefficient_degree < 0 || coefficient_degree > static_degree) {
    return R{};
  }
  return lift_coefficient<R>(operand.coeff(coefficient_degree));
}

template <typename T>
using operand_grading_t = typename polynomial_subject_traits_t<
    graded_view_t<T>>::grading;

template <typename A, typename B>
[[nodiscard]] consteval auto left_grading_wins() -> bool {
  using a_grading = operand_grading_t<A>;
  using b_grading = operand_grading_t<B>;
  if constexpr (a_grading::priority != b_grading::priority) {
    return a_grading::priority > b_grading::priority;
  } else if constexpr (truncating_grading<a_grading> &&
                       truncating_grading<b_grading>) {
    return a_grading::order <= b_grading::order;
  } else {
    return true;
  }
}

template <typename A, typename B, bool AGraded = graded_polynomial_operand<A>,
          bool BGraded = graded_polynomial_operand<B>>
struct graded_result_subject;

template <typename A, typename B>
struct graded_result_subject<A, B, true, false> {
  using type = polynomial_subject_traits_t<A>;
};

template <typename A, typename B>
struct graded_result_subject<A, B, false, true> {
  using type = polynomial_subject_traits_t<B>;
};

template <typename A, typename B>
struct graded_result_subject<A, B, true, true> {
  using type = std::conditional_t<left_grading_wins<A, B>(),
                                  polynomial_subject_traits_t<A>,
                                  polynomial_subject_traits_t<B>>;
};

template <typename A, typename B>
using graded_result_subject_t = typename graded_result_subject<
    std::remove_cvref_t<A>, std::remove_cvref_t<B>>::type;

enum class graded_binary_operation { add, subtract, multiply };

template <typename A, typename B, graded_binary_operation Operation>
[[nodiscard]] consteval auto graded_result_degree() -> int {
  using grading = typename graded_result_subject_t<A, B>::grading;
  if constexpr (truncating_grading<grading>) {
    return grading::order;
  } else if constexpr (Operation == graded_binary_operation::multiply) {
    return graded_operand_degree<A>() + graded_operand_degree<B>();
  } else {
    return std::max(graded_operand_degree<A>(), graded_operand_degree<B>());
  }
}

template <typename A, typename B, typename R, int Degree>
using graded_result_t = typename graded_result_subject_t<A, B>::template rebind<
    R, Degree>;

template <typename P, typename R, int Degree>
using subject_rebind_t =
    typename polynomial_subject_traits_t<P>::template rebind<R, Degree>;

// TAOCP vol. 2, §4.6 eq. (4) and §4.7 eq. (2). The result degree bounds the
// convolution for both full polynomial products and truncated series products.
template <typename Result, typename A, typename B, typename Initialize,
          typename Step>
[[nodiscard]] constexpr auto graded_convolution(A const &a, B const &b,
                                                Initialize const &initialize,
                                                Step const &step) -> Result {
  constexpr int degree = Result::degree;
  constexpr int lhs_degree = graded_operand_degree<A>();
  constexpr int rhs_degree = graded_operand_degree<B>();
  auto const &lhs = as_graded(a);
  auto const &rhs = as_graded(b);
  Result out{};
  // A full product can sweep each input row with the addends already in place.
  if constexpr (std::floating_point<typename Result::value_type> && lhs_degree > 0 &&
                rhs_degree > 0 && degree == lhs_degree + rhs_degree) {
    for (int d = 0; d <= degree; ++d)
      initialize(out[coefficient_storage_index(degree, d)], d);
    for (int i = 0; i <= lhs_degree; ++i) {
      for (int j = 0; j <= rhs_degree; ++j) {
        auto &slot = out[coefficient_storage_index(degree, i + j)];
        slot = step(lhs.coeff(i), rhs.coeff(j), slot);
      }
    }
    return out;
  }
  for (int d = 0; d <= degree; ++d) {
    auto &slot = out[coefficient_storage_index(degree, d)];
    initialize(slot, d);
    int const first = std::max(0, d - rhs_degree);
    int const last = std::min(d, lhs_degree);
    for (int i = first; i <= last; ++i) {
      slot = step(lhs.coeff(i), rhs.coeff(d - i), slot);
    }
  }
  return out;
}

// Algebra is closed over a family of degrees, not one storage specialization.
// Deduce coefficient results recursively before materializing the outer result.
// In particular, addition never asks coefficients to support multiplication.
template <graded_binary_operation Operation, typename A, typename B,
          typename = void>
struct coefficient_operation {};

template <graded_binary_operation Operation, typename A, typename B>
using coefficient_operation_t =
    typename coefficient_operation<Operation, std::remove_cvref_t<A>,
                                   std::remove_cvref_t<B>>::type;

template <graded_binary_operation Operation, typename T>
concept scalar_operation =
    std::semiregular<T> &&
    ((Operation == graded_binary_operation::add &&
      requires(T a, T b) {
        { a + b } -> std::convertible_to<T>;
      }) ||
     (Operation == graded_binary_operation::subtract &&
      requires(T a, T b) {
        { a - b } -> std::convertible_to<T>;
      }) ||
     (Operation == graded_binary_operation::multiply && requires(T a, T b) {
       { a * b } -> std::convertible_to<T>;
       { a + b } -> std::convertible_to<T>;
     }));

template <graded_binary_operation Operation, typename A, typename B>
  requires(!graded_polynomial_operand<A> && !graded_polynomial_operand<B>) &&
          requires { typename coefficient_join_t<A, B>; } &&
          scalar_operation<Operation, coefficient_join_t<A, B>> &&
          coefficient_liftable_to<coefficient_join_t<A, B>, A> &&
          coefficient_liftable_to<coefficient_join_t<A, B>, B>
struct coefficient_operation<Operation, A, B> {
  using type = coefficient_join_t<A, B>;
};

template <graded_binary_operation Operation, typename A, typename B>
  requires(graded_polynomial_operand<A> || graded_polynomial_operand<B>) &&
          requires {
            typename coefficient_operation_t<Operation,
                                             graded_operand_coefficient_t<A>,
                                             graded_operand_coefficient_t<B>>;
          }
struct coefficient_operation<Operation, A, B> {
  using coefficient_type =
      coefficient_operation_t<Operation, graded_operand_coefficient_t<A>,
                              graded_operand_coefficient_t<B>>;
  using type = graded_result_t<A, B, coefficient_type,
                               graded_result_degree<A, B, Operation>()>;
};

template <graded_binary_operation Operation, typename A, typename B>
  requires requires { typename coefficient_operation_t<Operation, A, B>; }
[[nodiscard]] constexpr auto coefficient_binary_value(A const &a, B const &b)
    -> coefficient_operation_t<Operation, A, B> {
  using result_t = coefficient_operation_t<Operation, A, B>;
  if constexpr (graded_polynomial_operand<A> || graded_polynomial_operand<B>) {
    constexpr int degree = result_t::degree;
    if constexpr (Operation == graded_binary_operation::multiply) {
      // Only visit actual products. Padding is a representation detail and
      // must not add arithmetic (or turn zero padding times infinity into
      // NaN). Default construction already supplies each slot's zero.
      return graded_convolution<result_t>(
          a, b, [](auto &, int) {},
          [](auto const &lhs, auto const &rhs, auto const &accum) {
            auto const product = coefficient_binary_value<Operation>(lhs, rhs);
            return coefficient_binary_value<graded_binary_operation::add>(
                accum, product);
          });
    } else {
      auto const &lhs = as_graded(a);
      auto const &rhs = as_graded(b);
      result_t out{};
      for (int d = 0; d <= degree; ++d) {
        auto &slot = out[coefficient_storage_index(degree, d)];
        slot = coefficient_binary_value<Operation>(lhs.coeff(d), rhs.coeff(d));
      }
      return out;
    }
  } else {
    auto const lhs = lift_coefficient<result_t>(a);
    auto const rhs = lift_coefficient<result_t>(b);
    if constexpr (Operation == graded_binary_operation::add) {
      return lhs + rhs;
    } else if constexpr (Operation == graded_binary_operation::subtract) {
      return lhs - rhs;
    } else {
      return lhs * rhs;
    }
  }
}

template <graded_binary_operation Operation, typename A, typename B>
concept graded_binary_operands =
    (graded_polynomial_operand<A> || graded_polynomial_operand<B>) &&
    requires { typename coefficient_operation_t<Operation, A, B>; };

template <graded_binary_operation Operation, typename A, typename B>
  requires graded_binary_operands<Operation, A, B>
[[nodiscard]] constexpr auto graded_binary(A const &a, B const &b) {
  constexpr auto kernel = []<typename Lhs, typename Rhs>(Lhs const &lhs,
                                                         Rhs const &rhs) {
    return coefficient_binary_value<Operation>(lhs, rhs);
  };
  return constexpr_lifted<kernel>(a, b);
}

template <typename A, typename B, typename C>
using graded_fma_result_t = coefficient_operation_t<
    graded_binary_operation::add,
    coefficient_operation_t<graded_binary_operation::multiply, A, B>, C>;

// A single convolution serves ordinary polynomials and truncated series.
// Multiply the source coefficient types, then accumulate in the result type;
// lifting both operands to the result degree would incorrectly double it.
template <typename A, typename B, typename C>
  requires requires { typename graded_fma_result_t<A, B, C>; }
[[nodiscard]] constexpr auto graded_fma_value(A const &a, B const &b,
                                              C const &c)
    -> graded_fma_result_t<A, B, C> {
  using result_t = graded_fma_result_t<A, B, C>;
  if constexpr (graded_polynomial_operand<A> || graded_polynomial_operand<B> ||
                graded_polynomial_operand<C>) {
    using R = typename result_t::value_type;
    auto const &addend = as_graded(c);
    return graded_convolution<result_t>(
        a, b,
        [&addend](auto &slot, int d) {
          slot = lift_coefficient<R>(addend.coeff(d));
        },
        [](auto const &lhs, auto const &rhs, auto const &accum) {
          return graded_fma_value(lhs, rhs, accum);
        });
  } else {
    return polygnition::fma(lift_coefficient<result_t>(a),
                            lift_coefficient<result_t>(b),
                            lift_coefficient<result_t>(c));
  }
}

template <typename Result, typename Source, typename Transform>
  requires graded_polynomial_operand<Source>
[[nodiscard]] constexpr auto transform_graded_value(
    Source const &source, Transform const &transform) -> Result {
  using R = typename Result::value_type;
  constexpr int degree = Result::degree;
  auto const &graded = as_graded(source);
  Result out{};
  for (int d = 0; d <= degree; ++d) {
    out[coefficient_storage_index(degree, d)] =
        transform(graded_coefficient_as<R>(graded, d));
  }
  return out;
}

template <typename Result, int SourceDegree, typename Source>
[[nodiscard]] constexpr auto derivative_graded_value(Source const &source)
    -> Result {
  using R = typename Result::value_type;
  constexpr int result_degree = Result::degree;
  Result out{};
  auto const &graded = as_graded(source);
  if constexpr (SourceDegree == 0) {
    out[0] = R{};
  } else {
    for (int d = 0; d < SourceDegree; ++d) {
      out[coefficient_storage_index(result_degree, d)] =
          derivative_coeff(graded_coefficient_as<R>(graded, d + 1), d + 1);
    }
  }
  return out;
}

template <typename Result, typename Source, typename Scalar>
[[nodiscard]] constexpr auto divide_graded_value_by_scalar(
    Source const &value, Scalar const &scalar) -> Result {
  using scalar_coeff_t = graded_operand_coefficient_t<Scalar>;
  auto const &divisor_source = as_graded(scalar);
  auto const divisor = graded_coefficient_as<scalar_coeff_t>(divisor_source, 0);
  return transform_graded_value<Result>(
      value, [&divisor](auto const &coefficient) {
        return divide_coeff(coefficient, divisor);
      });
}

template <typename P>
  requires graded_polynomial_operand<P> &&
           requires(graded_operand_coefficient_t<P> coeff) {
             { -coeff } -> std::convertible_to<graded_operand_coefficient_t<P>>;
           }
[[nodiscard]] constexpr auto negate_polynomial_like(P const &p) {
  using operand_type = std::remove_cvref_t<P>;
  using R = graded_operand_coefficient_t<operand_type>;
  constexpr int result_degree = graded_operand_degree<operand_type>();
  using result_t = subject_rebind_t<operand_type, R, result_degree>;
  constexpr auto kernel = []<typename Value>(Value const &value) {
    return transform_graded_value<result_t>(value, std::negate<>{});
  };
  return constexpr_lifted<kernel>(p);
}

template <typename P, typename Scalar>
  requires graded_polynomial_operand<P> &&
           (graded_operand_degree<Scalar>() == 0) &&
           requires(graded_operand_coefficient_t<P> coeff,
                    graded_operand_coefficient_t<Scalar> scalar) {
             divide_coeff(coeff, scalar);
           }
[[nodiscard]] constexpr auto divide_by_scalar(P const &p, Scalar const &scalar) {
  using scalar_coeff_t = graded_operand_coefficient_t<Scalar>;
  using R = decltype(divide_coeff(
      std::declval<graded_operand_coefficient_t<P> const &>(),
      std::declval<scalar_coeff_t const &>()));
  constexpr int result_degree = graded_operand_degree<P>();

  using result_t = subject_rebind_t<P, R, result_degree>;
  constexpr auto kernel = []<typename Value, typename Divisor>(
                              Value const &value, Divisor const &divisor) {
    return divide_graded_value_by_scalar<result_t>(value, divisor);
  };
  return constexpr_lifted<kernel>(p, scalar);
}

template <typename P>
  requires graded_polynomial_operand<P> &&
           requires(graded_operand_coefficient_t<P> coeff) {
             derivative_coeff(coeff, 1);
           }
[[nodiscard]] constexpr auto derivative_polynomial_like(P const &p) {
  using R = decltype(derivative_coeff(
      std::declval<graded_operand_coefficient_t<P> const &>(), 1));
  constexpr int source_degree = graded_operand_degree<P>();
  constexpr int result_degree = source_degree == 0 ? 0 : source_degree - 1;

  using result_t = subject_rebind_t<P, R, result_degree>;
  constexpr auto kernel = []<typename Value>(Value const &value) {
    return derivative_graded_value<result_t, source_degree>(value);
  };
  return constexpr_lifted<kernel>(p);
}

// TAOCP vol. 2, §4.6.1, Algorithm D (p. 421). Step D2 normalizes the
// leading term and subtracts its shifted divisor. Monic division uses the
// identity for normalization, so the reduction also works over rings.
template <typename R, bool KeepQuotient = true, typename Numerator,
          typename Divisor, typename Normalize>
[[nodiscard]] constexpr auto
reduce_polynomials(Numerator const &u, Divisor const &f, Normalize normalize) {
  constexpr int N = graded_operand_degree<Numerator>();
  constexpr int M = graded_operand_degree<Divisor>();
  polynomial_t<R, N> scratch{};
  std::ranges::transform(u, scratch.begin(), [](auto const &coefficient) {
    return lift_coefficient<R>(coefficient);
  });

  if constexpr (N < M) {
    if constexpr (KeepQuotient)
      return std::pair{polynomial_t<R, 0>{R{}}, scratch};
    else
      return scratch;
  } else {
    constexpr int quotient_degree = N - M;
    for (std::size_t k = 0; k <= quotient_degree; ++k) {
      auto const quotient_coeff = normalize(scratch[k]);
      scratch[k] = quotient_coeff;
      for (std::size_t i = 1; i <= M; ++i) {
        auto &slot = scratch[k + i];
        slot = slot - (quotient_coeff * lift_coefficient<R>(f[i]));
      }
    }

    polynomial_t<R, (M > 0 ? M - 1 : 0)> remainder{};
    if constexpr (M > 0) {
      std::ranges::copy_n(scratch.begin() + (quotient_degree + 1), M,
                          remainder.begin());
    }

    if constexpr (KeepQuotient) {
      polynomial_t<R, quotient_degree> quotient{};
      std::ranges::copy_n(scratch.begin(), quotient_degree + 1,
                          quotient.begin());
      return std::pair{quotient, remainder};
    } else {
      return remainder;
    }
  }
}

template <typename Numerator, typename Divisor>
using polynomial_division_coefficient_t = decltype(divide_coeff(
    std::declval<graded_operand_coefficient_t<Numerator> const &>(),
    std::declval<graded_operand_coefficient_t<Divisor> const &>()));

template <typename Numerator, typename Divisor>
  requires extended_polynomial_operand<Numerator> &&
           extended_polynomial_operand<Divisor> &&
           field_coefficient<graded_operand_coefficient_t<Numerator>> &&
           field_coefficient<graded_operand_coefficient_t<Divisor>> &&
           requires {
             typename polynomial_division_coefficient_t<Numerator, Divisor>;
           } &&
           std::semiregular<
               polynomial_division_coefficient_t<Numerator, Divisor>> &&
           requires(polynomial_division_coefficient_t<Numerator, Divisor> lhs,
                    polynomial_division_coefficient_t<Numerator, Divisor> rhs) {
             {
               lhs == polynomial_division_coefficient_t<Numerator, Divisor>{}
             } -> std::convertible_to<bool>;
             {
               lhs - rhs
             } -> std::convertible_to<
                 polynomial_division_coefficient_t<Numerator, Divisor>>;
             {
               lhs * rhs
             } -> std::convertible_to<
                 polynomial_division_coefficient_t<Numerator, Divisor>>;
             {
               divide_coeff(lhs, rhs)
             } -> std::convertible_to<
                 polynomial_division_coefficient_t<Numerator, Divisor>>;
           }
[[nodiscard]] constexpr auto divide_runtime_polynomials(Numerator const &u,
                                                        Divisor const &f) {
  using R = polynomial_division_coefficient_t<Numerator, Divisor>;
  auto const leading =
      graded_coefficient_as<R>(f, graded_operand_degree<Divisor>());
  if (leading == R{}) {
    throw std::invalid_argument{"polygnition polynomial division requires a "
                                "non-zero leading divisor coefficient"};
  }
  return reduce_polynomials<R>(u, f, [&](R const &coefficient) {
    return divide_coeff(coefficient, leading);
  });
}

template <bool KeepQuotient = true, typename Numerator, typename Divisor>
  requires extended_polynomial_operand<Numerator> &&
           extended_polynomial_operand<Divisor> &&
           requires {
             typename coefficient_join_t<
                 graded_operand_coefficient_t<Numerator>,
                 graded_operand_coefficient_t<Divisor>>;
           } &&
           closed_ring<
               coefficient_join_t<graded_operand_coefficient_t<Numerator>,
                                  graded_operand_coefficient_t<Divisor>>> &&
           coefficient_liftable_to<
               coefficient_join_t<graded_operand_coefficient_t<Numerator>,
                                  graded_operand_coefficient_t<Divisor>>,
               int>
[[nodiscard]] constexpr auto divide_monic_polynomials(Numerator const &u,
                                                      Divisor const &f) {
  using R = coefficient_join_t<graded_operand_coefficient_t<Numerator>,
                               graded_operand_coefficient_t<Divisor>>;
  auto const leading =
      graded_coefficient_as<R>(f, graded_operand_degree<Divisor>());
  if (leading != lift_coefficient<R>(1)) {
    throw std::invalid_argument{"polygnition monic division requires a leading "
                                "divisor coefficient of one"};
  }
  return reduce_polynomials<R, KeepQuotient>(
      u, f, [](R const &coefficient) { return coefficient; });
}

} // namespace detail

template <typename P>
  requires detail::extended_polynomial_operand<P> &&
           (!detail::static_polynomial_subject<std::remove_cvref_t<P>> ||
            requires(detail::graded_operand_coefficient_t<P> coeff) {
              { coeff == detail::graded_operand_coefficient_t<P>{} } ->
                  std::convertible_to<bool>;
            })
[[nodiscard]] constexpr auto trim(P const &p) {
  if constexpr (detail::static_polynomial_subject<std::remove_cvref_t<P>>) {
    constexpr auto value = detail::static_operand_polynomial<P>();
    return detail::trimmed_static_poly_t<value>{};
  } else {
    return p;
  }
}

template <typename P>
  requires requires(P const &p) { detail::negate_polynomial_like(p); }
[[nodiscard]] constexpr auto operator-(P const &p) {
  return detail::negate_polynomial_like(p);
}

template <typename A, typename B>
  requires detail::graded_binary_operands<detail::graded_binary_operation::add,
                                          A, B>
[[nodiscard]] constexpr auto operator+(A const &a, B const &b) {
  return detail::graded_binary<detail::graded_binary_operation::add>(a, b);
}

template <typename A, typename B>
  requires detail::graded_binary_operands<
      detail::graded_binary_operation::subtract, A, B>
[[nodiscard]] constexpr auto operator-(A const &a, B const &b) {
  return detail::graded_binary<detail::graded_binary_operation::subtract>(a, b);
}

template <typename A, typename B>
  requires detail::graded_binary_operands<
      detail::graded_binary_operation::multiply, A, B>
[[nodiscard]] constexpr auto operator*(A const &a, B const &b) {
  return detail::graded_binary<detail::graded_binary_operation::multiply>(a, b);
}

template <typename A, typename B, typename C>
  requires(detail::graded_polynomial_operand<A> ||
           detail::graded_polynomial_operand<B> ||
           detail::graded_polynomial_operand<C>) &&
          requires { typename detail::graded_fma_result_t<A, B, C>; }
[[nodiscard]] constexpr auto tag_invoke(polygnition::fma_t, A const &a,
                                        B const &b, C const &c) {
  constexpr auto kernel = []<typename X, typename Y, typename Z>(
                              X const &x, Y const &y, Z const &z) {
    return detail::graded_fma_value(x, y, z);
  };
  return detail::constexpr_lifted<kernel>(a, b, c);
}

template <typename P, typename Scalar>
  requires requires(P const &p, Scalar const &scalar) {
    detail::divide_by_scalar(p, scalar);
  }
[[nodiscard]] constexpr auto operator/(P const &p, Scalar const &scalar) {
  return detail::divide_by_scalar(p, scalar);
}

template <typename P>
  requires requires(P const &p) { detail::derivative_polynomial_like(p); }
[[nodiscard]] constexpr auto differentiate(P const &p) {
  return detail::derivative_polynomial_like(p);
}

// Long division over a field-like coefficient domain. The divisor must have
// actual degree M, so its stored leading coefficient is checked before division.
template <typename Numerator, typename Divisor>
  requires requires(Numerator const &u, Divisor const &f) {
    detail::divide_runtime_polynomials(u, f);
  }
[[nodiscard]] constexpr auto divide(Numerator const &u, Divisor const &f) {
  constexpr auto kernel = []<typename U, typename F>(U const &numerator,
                                                     F const &divisor) {
    return detail::divide_runtime_polynomials(numerator, divisor);
  };
  return detail::constexpr_lifted<kernel>(u, f);
}

// A monic divisor needs no inverse: valid over coefficient rings, including
// integers and modular rings. The stored leading coefficient must equal one.
template <typename Numerator, typename Divisor>
  requires requires(Numerator const &u, Divisor const &f) {
    detail::divide_monic_polynomials(u, f);
  }
[[nodiscard]] constexpr auto divide_monic(Numerator const &u,
                                          Divisor const &f) {
  constexpr auto kernel = []<typename U, typename F>(U const &numerator,
                                                     F const &divisor) {
    return detail::divide_monic_polynomials(numerator, divisor);
  };
  return detail::constexpr_lifted<kernel>(u, f);
}

// The same monic reduction, retaining only the remainder. No quotient object
// is constructed. Useful when the divisor describes a set of evaluation points.
template <typename Numerator, typename Divisor>
  requires requires(Numerator const &u, Divisor const &f) {
    detail::divide_monic_polynomials<false>(u, f);
  }
[[nodiscard]] constexpr auto remainder_monic(Numerator const &u,
                                             Divisor const &f) {
  constexpr auto kernel = []<typename U, typename F>(U const &numerator,
                                                     F const &divisor) {
    return detail::divide_monic_polynomials<false>(numerator, divisor);
  };
  return detail::constexpr_lifted<kernel>(u, f);
}

static_assert(::polygnition::closed_ring<polynomial_t<double, 0>>);
} // namespace polygnition::polynomial
