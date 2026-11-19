#pragma once
#include "polygnition/poly.hpp"
#include <algorithm>
#include <array>
#include <concepts>
#include <cstddef>
#include <limits>
#include <stdexcept>
#include <type_traits>
#include <utility>

namespace polygnition::polynomial {
namespace detail {
template <int N>
[[nodiscard]] consteval auto knuth_eve_quadratic_count() -> int {
  static_assert(N >= 0, "Knuth-Eve source degree must be non-negative");
  if constexpr (N == 0) {
    return 0;
  } else {
    return (N - 1) / 2;
  }
}

template <int N>
inline constexpr int knuth_eve_quadratic_count_v =
    knuth_eve_quadratic_count<N>();

template <int N>
inline constexpr int knuth_eve_base_degree_v =
    N - (2 * knuth_eve_quadratic_count_v<N>);

template <std::size_t I, typename Preprocessed, typename S, typename Y>
[[nodiscard]] POLYGNITION_DETAIL_ALWAYS_INLINE constexpr auto
knuth_eve_fold(Preprocessed const &pre, S const &s, Y const &y) {
  return indexed_fma_fold<Y>(
      y,
      [&](auto step) {
        constexpr auto index = I - 1U - decltype(step)::value;
        return s - lift_coefficient<Y>(pre.alpha[index]);
      },
      [&](auto step) {
        constexpr auto index = I - 1U - decltype(step)::value;
        return pre.gamma[index];
      },
      std::make_index_sequence<I>{});
}

struct default_knuth_eve_remainder_policy {
  // The slack covers the shift-composition work feeding the residual slot.
  // Only two terms are added during the final division update, but earlier
  // shifted-coefficient composition has already accumulated roughly degree-sized
  // rounding error; the policy is intentionally auditable and replaceable. It is
  // local to that residual rather than scaled by the whole quotient, so callers
  // with unusually ill-conditioned shifted forms may pass a looser policy.
  static constexpr int rounding_slack = 8;

  template <typename R>
  [[nodiscard]] constexpr auto tolerance(R local_scale,
                                         int current_degree) const noexcept
      -> R {
    auto const local_ops = static_cast<R>(current_degree + 1);
    return static_cast<R>(rounding_slack) * local_ops *
           std::numeric_limits<R>::epsilon() * (R{1} + local_scale);
  }

  template <typename R>
  constexpr void operator()(R residual, R local_scale,
                            int current_degree) const {
    auto const inf = std::numeric_limits<R>::infinity();
    auto const residual_abs = magnitude_bound<R>(residual);
    if (!(residual == residual) || !(local_scale == local_scale) ||
        residual_abs == inf || local_scale == inf ||
        !(residual_abs <= tolerance(local_scale, current_degree))) {
      throw std::invalid_argument{
          "polygnition Knuth-Eve preprocessing requires alpha values that root the odd part"};
    }
  }
};

struct unchecked_knuth_eve_remainder_policy {
  template <typename R>
  constexpr void operator()(R, R, int) const noexcept {}
};

template <typename P, typename... Source>
using knuth_eve_scalar_t = coefficient_join_all_t<
    polynomial_coefficient_t<std::remove_cvref_t<P>>, Source...>;

template <typename P, typename... Source>
concept knuth_eve_scalar_inputs = requires {
  typename knuth_eve_scalar_t<P, Source...>;
} && std::floating_point<knuth_eve_scalar_t<P, Source...>> &&
    coefficient_liftable_to<knuth_eve_scalar_t<P, Source...>,
                            polynomial_coefficient_t<std::remove_cvref_t<P>>> &&
    (coefficient_liftable_to<knuth_eve_scalar_t<P, Source...>, Source> && ...);
} // namespace detail

using default_knuth_eve_remainder_policy =
    detail::default_knuth_eve_remainder_policy;
using unchecked_knuth_eve_remainder_policy =
    detail::unchecked_knuth_eve_remainder_policy;

// TAOCP vol. 2, §4.6.4, Theorem E, eq. (20) (p. 493). Our shift is -c.
// p(x) = (...((base(u) · (u² - αₘ) + γₘ)...) · (u² - α₁) + γ₁),
// where u = x - shift. The supplied α values must be roots of the odd part of
// p(x + shift), in the same order used during preprocessing.
template <typename T, int N>
  requires std::floating_point<T> && (N >= 0)
struct knuth_eve_preprocessed_t
    : evaluatable_interface<knuth_eve_preprocessed_t<T, N>> {
  using value_type = T;
  static constexpr int source_degree = N;
  static constexpr int quadratic_count = detail::knuth_eve_quadratic_count_v<N>;
  static constexpr int base_degree = detail::knuth_eve_base_degree_v<N>;

  T shift{};
  std::array<T, static_cast<std::size_t>(quadratic_count)> alpha{};
  std::array<T, static_cast<std::size_t>(quadratic_count)> gamma{};
  polynomial_t<T, base_degree> base{};
};

// Eq. (22) forms the odd part whose roots supply the quadratic factors in (23).
template <typename P, typename Shift>
  requires detail::graded_polynomial_operand<std::remove_cvref_t<P>> &&
           detail::knuth_eve_scalar_inputs<P, Shift>
[[nodiscard]] constexpr auto knuth_eve_odd_part(P const &p,
                                                Shift const &shift) {
  using R = detail::knuth_eve_scalar_t<P, Shift>;
  constexpr int N = detail::polynomial_subject_traits_t<P>::degree;
  constexpr int quadratic_count = detail::knuth_eve_quadratic_count_v<N>;

  auto const shifted = detail::truncated_shift_composition<R, N>(
      p, detail::lift_coefficient<R>(shift));
  polynomial_t<R, quadratic_count> odd{};
  int degree = 2 * quadratic_count + 1;
  for (auto &coefficient : odd) {
    coefficient = shifted.coeff(degree);
    degree -= 2;
  }
  return odd;
}

template <typename P>
  requires detail::graded_polynomial_operand<std::remove_cvref_t<P>> &&
           detail::knuth_eve_scalar_inputs<P>
[[nodiscard]] constexpr auto knuth_eve_odd_part(P const &p) {
  using R = detail::knuth_eve_scalar_t<P>;
  return knuth_eve_odd_part(p, R{});
}

template <typename P, typename Shift, typename Alpha, std::size_t AlphaCount,
          typename RemainderPolicy = default_knuth_eve_remainder_policy>
  requires detail::graded_polynomial_operand<std::remove_cvref_t<P>> &&
           (AlphaCount == static_cast<std::size_t>(detail::knuth_eve_quadratic_count_v<
                     detail::polynomial_subject_traits_t<P>::degree>)) &&
           detail::knuth_eve_scalar_inputs<P, Shift, Alpha>
[[nodiscard]] constexpr auto
preprocess_knuth_eve(P const &p, Shift const &shift,
                     std::array<Alpha, AlphaCount> const &alpha,
                     RemainderPolicy policy = {}) {
  using R = detail::knuth_eve_scalar_t<P, Shift, Alpha>;
  constexpr int N = detail::polynomial_subject_traits_t<P>::degree;
  knuth_eve_preprocessed_t<R, N> out{};
  out.shift = detail::lift_coefficient<R>(shift);
  auto current = detail::truncated_shift_composition<R, N>(p, out.shift);
  auto current_degree = N;

  for (std::size_t stage = 0; stage < AlphaCount; ++stage) {
    // Synthetic division leaves the quotient in the active prefix and
    // its two residual coefficients immediately after that prefix.
    auto const alpha_value = detail::lift_coefficient<R>(alpha[stage]);
    auto residual_scale = detail::magnitude_bound<R>(
        current[static_cast<std::size_t>(current_degree - 1)]);
    for (auto i = 0; i <= current_degree - 2; ++i) {
      auto const quotient_coeff = current[static_cast<std::size_t>(i)];
      auto const update = alpha_value * quotient_coeff;
      current[static_cast<std::size_t>(i + 2)] += update;
      if (i + 2 == current_degree - 1) {
        residual_scale += detail::magnitude_bound<R>(update);
      }
    }
    out.alpha[stage] = alpha_value;
    policy(current[static_cast<std::size_t>(current_degree - 1)], residual_scale,
           current_degree);
    out.gamma[stage] = current[static_cast<std::size_t>(current_degree)];
    current_degree -= 2;
  }

  std::copy_n(current.begin(), out.base.size(), out.base.begin());
  return out;
}

template <typename P, typename Alpha, std::size_t AlphaCount,
          typename RemainderPolicy = default_knuth_eve_remainder_policy>
  requires detail::graded_polynomial_operand<std::remove_cvref_t<P>> &&
           (AlphaCount == static_cast<std::size_t>(detail::knuth_eve_quadratic_count_v<
                     detail::polynomial_subject_traits_t<P>::degree>)) &&
           detail::knuth_eve_scalar_inputs<P, Alpha>
[[nodiscard]] constexpr auto
preprocess_knuth_eve(P const &p, std::array<Alpha, AlphaCount> const &alpha,
                     RemainderPolicy policy = {}) {
  using R = detail::knuth_eve_scalar_t<P, Alpha>;
  return preprocess_knuth_eve(p, R{}, alpha, policy);
}

namespace detail {
template <typename Compute, typename T, int N, typename Var>
[[nodiscard]] POLYGNITION_DETAIL_ALWAYS_INLINE constexpr auto
evaluate_knuth_eve_as(knuth_eve_preprocessed_t<T, N> const &pre,
                      Var const &x) {
  if constexpr (N == 0) {
    (void)x;
    return lift_coefficient<Compute>(pre.base[0]);
  } else {
    auto const u =
        recurrence_variable<Compute>(x) - lift_coefficient<Compute>(pre.shift);
    constexpr auto base_degree =
        knuth_eve_preprocessed_t<T, N>::base_degree;
    using variable_t = std::remove_cvref_t<decltype(u)>;
    using base_result = coefficient_embedding_t<T, variable_t>;
    auto const evaluate_base = [&] {
      return horner_indexed<decltype(pre.base), variable_t, base_result>(
          pre.base, u, std::make_index_sequence<base_degree>{});
    };
    constexpr auto stages = knuth_eve_preprocessed_t<T, N>::quadratic_count;
    if constexpr (stages == 0) {
      return evaluate_base();
    } else {
      // Form the square first to keep the base out of its live temporaries
      // when substituting a polynomial for the argument.
      auto const square = u * u;
      return knuth_eve_fold<stages>(pre, square, evaluate_base());
    }
  }
}
} // namespace detail

namespace detail {
template <typename T, int N> struct native_algorithm<knuth_eve_preprocessed_t<T, N>> { static constexpr auto value = knuth_eve; };
}

template <typename T, int N>
struct polynomial_subject_traits<knuth_eve_preprocessed_t<T, N>>
    : polynomial_subject_defaults<T, N,
                                  storage_category::runtime,
                                  subject_kind::preprocessed_evaluatable> {
};

namespace detail {
template <>
struct evaluation_scheme_impl<algorithm::knuth_eve_t>
    : evaluation_scheme_base<algorithm::knuth_eve_t, false> {
  using trace_domain = complex_radius_trace_domain;

  template <typename T, int N>
  [[nodiscard]] static constexpr auto prepare(
      algorithm::knuth_eve_t, knuth_eve_preprocessed_t<T, N> const &pre) noexcept
      -> knuth_eve_preprocessed_t<T, N> const & {
    return pre;
  }

  template <typename Compute, typename T, int N, typename Var>
    requires std::floating_point<T>
  [[nodiscard]] POLYGNITION_DETAIL_ALWAYS_INLINE static constexpr auto eval(
      knuth_eve_preprocessed_t<T, N> const &pre, Var const &x) {
    return evaluate_knuth_eve_as<Compute>(pre, x);
  }
};
} // namespace detail

} // namespace polygnition::polynomial
