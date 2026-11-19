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
namespace detail {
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
  using type = polynomial_subject_traits_t<A>;
};

template <typename A, typename B>
using graded_result_subject_t = typename graded_result_subject<
    std::remove_cvref_t<A>, std::remove_cvref_t<B>>::type;

template <typename A, typename B>
[[nodiscard]] consteval auto graded_result_degree() -> int {
  return std::max(graded_operand_degree<A>(), graded_operand_degree<B>());
}

template <typename A, typename B, typename R, int Degree>
using graded_result_t = typename graded_result_subject_t<A, B>::template rebind<
    R, Degree>;

// Algebra is closed over a family of degrees, not one storage specialization.
// Deduce coefficient results recursively before materializing the outer result.
// In particular, addition never asks coefficients to support multiplication.
template <typename A, typename B,
          typename = void>
struct coefficient_operation {};

template <typename A, typename B>
using coefficient_operation_t =
    typename coefficient_operation<std::remove_cvref_t<A>,
                                   std::remove_cvref_t<B>>::type;

template <typename T>
concept scalar_operation =
    std::semiregular<T> &&
    requires(T a, T b) { { a + b } -> std::convertible_to<T>; };

template <typename A, typename B>
  requires(!graded_polynomial_operand<A> && !graded_polynomial_operand<B>) &&
          requires { typename coefficient_join_t<A, B>; } &&
          scalar_operation<coefficient_join_t<A, B>> &&
          coefficient_liftable_to<coefficient_join_t<A, B>, A> &&
          coefficient_liftable_to<coefficient_join_t<A, B>, B>
struct coefficient_operation<A, B> {
  using type = coefficient_join_t<A, B>;
};

template <typename A, typename B>
  requires(graded_polynomial_operand<A> || graded_polynomial_operand<B>) &&
          requires {
            typename coefficient_operation_t<
                                             graded_operand_coefficient_t<A>,
                                             graded_operand_coefficient_t<B>>;
          }
struct coefficient_operation<A, B> {
  using coefficient_type =
      coefficient_operation_t<graded_operand_coefficient_t<A>,
                              graded_operand_coefficient_t<B>>;
  using type = graded_result_t<A, B, coefficient_type,
                               graded_result_degree<A, B>()>;
};

template <typename A, typename B>
  requires requires { typename coefficient_operation_t<A, B>; }
[[nodiscard]] constexpr auto coefficient_binary_value(A const &a, B const &b)
    -> coefficient_operation_t<A, B> {
  using result_t = coefficient_operation_t<A, B>;
  if constexpr (graded_polynomial_operand<A> || graded_polynomial_operand<B>) {
    constexpr int degree = result_t::degree;
    auto const &lhs = as_graded(a);
    auto const &rhs = as_graded(b);
    result_t out{};
    for (int d = 0; d <= degree; ++d) {
      auto &slot = out[coefficient_storage_index(degree, d)];
      slot = coefficient_binary_value(lhs.coeff(d), rhs.coeff(d));
    }
    return out;
  } else {
    auto const lhs = lift_coefficient<result_t>(a);
    auto const rhs = lift_coefficient<result_t>(b);
    return lhs + rhs;
  }
}

template <typename A, typename B>
concept graded_binary_operands =
    (graded_polynomial_operand<A> || graded_polynomial_operand<B>) &&
    requires { typename coefficient_operation_t<A, B>; };

template <typename A, typename B>
  requires graded_binary_operands<A, B>
[[nodiscard]] constexpr auto graded_binary(A const &a, B const &b) {
  constexpr auto kernel = []<typename Lhs, typename Rhs>(Lhs const &lhs,
                                                         Rhs const &rhs) {
    return coefficient_binary_value(lhs, rhs);
  };
  return constexpr_lifted<kernel>(a, b);
}

} // namespace detail

template <typename A, typename B>
  requires detail::graded_binary_operands<A, B>
[[nodiscard]] constexpr auto operator+(A const &a, B const &b) {
  return detail::graded_binary(a, b);
}

} // namespace polygnition::polynomial
