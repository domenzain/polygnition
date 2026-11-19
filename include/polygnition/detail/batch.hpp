#pragma once

// Included by poly.hpp after scalar strategy implementations are available.
#include <compare>
namespace polygnition::polynomial {
namespace detail {
POLYGNITION_DETAIL_ALWAYS_INLINE constexpr void
require_equal_batch_sizes(std::size_t xs, std::size_t out) {
  if (xs != out) {
    throw std::invalid_argument{
        "polygnition batch input and output sizes differ"};
  }
}

template <typename A, typename B>
[[nodiscard]] constexpr auto batch_ranges_disjoint(A const *a, std::size_t as,
                                                   B const *b, std::size_t bs)
    -> bool {
  if (as == 0 || bs == 0)
    return true;
  auto const a_begin = static_cast<void const *>(a);
  auto const a_end = static_cast<void const *>(a + as);
  auto const b_begin = static_cast<void const *>(b);
  auto const b_end = static_cast<void const *>(b + bs);
  auto const compare = std::compare_three_way{};
  return !std::is_lt(compare(b_begin, a_end)) ||
         !std::is_lt(compare(a_begin, b_end));
}

template <typename A, typename B>
[[nodiscard]] constexpr auto batch_range_stable(A const *a, std::size_t as,
                                                B const *b, std::size_t bs)
    -> bool {
  if (batch_ranges_disjoint(a, as, b, bs))
    return true;
  return as == bs && sizeof(A) == sizeof(B) &&
         static_cast<void const *>(a) == static_cast<void const *>(b);
}
template <typename X, typename R> struct contiguous_batch_storage {
  std::span<X const> xs;
  std::span<R> out;

  using scalar_argument_type = X;
  using result_type = std::span<R>;

  template <typename Evaluator>
  static constexpr bool accepts = requires(Evaluator const &evaluator,
                                           X const &x) {
    { evaluator(x) } -> std::convertible_to<R>;
  };

  POLYGNITION_DETAIL_ALWAYS_INLINE constexpr void require_sizes() const {
    require_equal_batch_sizes(xs.size(), out.size());
  }

  [[nodiscard]] POLYGNITION_DETAIL_ALWAYS_INLINE constexpr auto
  size() const noexcept -> std::size_t {
    return xs.size();
  }

  [[nodiscard]] POLYGNITION_DETAIL_ALWAYS_INLINE constexpr auto
  result() const noexcept -> result_type {
    return out;
  }

  [[nodiscard]] POLYGNITION_DETAIL_ALWAYS_INLINE constexpr auto
  batch_inputs_stable() const noexcept -> bool {
    return batch_range_stable(xs.data(), xs.size(), out.data(), out.size());
  }

  template <typename Evaluator>
  [[nodiscard]] POLYGNITION_DETAIL_ALWAYS_INLINE constexpr auto
  map_scalars(Evaluator const &evaluator) const -> result_type {
    // GCC 15 runs the degree-80 float Dorn batch about 9.6x slower with
    // std::ranges::transform here on Coffee Lake.
    for (auto i = std::size_t{}; i < xs.size(); ++i) {
      out[i] = static_cast<R>(evaluator(xs[i]));
    }
    return out;
  }
};
} // namespace detail

template <typename T> struct batch_input_t {
  std::span<T const> values;
};

template <typename T> struct batch_output_t {
  std::span<T> values;
};

namespace detail {
template <typename Range>
concept batch_descriptor_input_range =
    polygnition::detail::sized_contiguous_range<Range>;

template <typename Range>
concept batch_descriptor_output_range =
    polygnition::detail::writable_sized_contiguous_range<Range> &&
    (std::is_lvalue_reference_v<Range> ||
     polygnition::detail::is_span_v<Range>);

} // namespace detail

template <typename Range>
  requires detail::batch_descriptor_input_range<Range>
[[nodiscard]] constexpr auto batch_input(Range &&range) {
  auto values =
      polygnition::detail::span_from_range(std::forward<Range>(range));
  using value_type =
      std::remove_const_t<typename decltype(values)::element_type>;
  return batch_input_t<value_type>{values};
}

template <typename Range>
  requires detail::batch_descriptor_output_range<Range>
[[nodiscard]] constexpr auto batch_output(Range &&range) {
  auto values =
      polygnition::detail::writable_span_from_range(std::forward<Range>(range));
  using value_type = typename decltype(values)::element_type;
  return batch_output_t<value_type>{values};
}

template <typename Algorithm, typename P, typename X, typename R>
  requires detail::executable_algorithm<Algorithm> && requires(Algorithm algorithm, P const &p, X const &x) {
    { evaluate(algorithm, p, x) } -> std::convertible_to<R>;
  }
[[nodiscard]] constexpr auto tag_invoke(evaluate_t, Algorithm algorithm, P const &p,
                                        std::span<X const> xs, std::span<R> out) {
  detail::contiguous_batch_storage<X, R> storage{xs, out};
  storage.require_sizes();
  if (!std::is_constant_evaluated() && !storage.batch_inputs_stable())
    throw std::invalid_argument{"polygnition batch ranges must be disjoint or exactly in place"};

  if constexpr (detail::has_evaluation_scheme<Algorithm> && requires { detail::scheme_prepare(algorithm, p); }) {
    decltype(auto) rep = detail::scheme_prepare(algorithm, p);
    return storage.map_scalars([&](auto const &x) {
      return detail::evaluate_prepared_via_scheme<detail::scheme_evaluation_path::checked, Algorithm>(rep, x);
    });
  } else {
    return storage.map_scalars([&](auto const &x) { return evaluate(algorithm, p, x); });
  }
}

template <typename Algorithm, typename E, typename X, typename R>
  requires requires(Algorithm algorithm, E const &e, std::span<X const> xs,
                    std::span<R> out) { evaluate(algorithm, e, xs, out); }
[[nodiscard]] POLYGNITION_DETAIL_ALWAYS_INLINE constexpr auto
tag_invoke(evaluate_t, Algorithm algorithm, E const &e, batch_input_t<X> xs,
           batch_output_t<R> out) -> std::span<R> {
  return evaluate(algorithm, e, xs.values, out.values);
}

namespace detail {
template <typename Selector, typename P, typename Var, typename... Remaining>
concept selectable_evaluation_arguments_for =
    selectable_evaluation_shape_for<Selector, P, Var, Remaining...> &&
    (sizeof...(Remaining) > 0 ||
     (coefficient_polynomial_subject<P> && horner_evaluable_at<P, Var>) ||
     (!coefficient_polynomial_subject<P> &&
      requires { typename selection_eval_result_t<P, Var>; }));

template <typename P, typename Var, typename... Remaining>
concept selectable_evaluation_arguments =
    selectable_evaluation_arguments_for<algorithm::tuned_t<target::configured>,
                                        P, Var, Remaining...>;

template <target::profile Cpu, evaluation_intent Intent, typename P,
          typename Var, typename... Remaining>
[[nodiscard]] consteval auto selectable_algorithm_choice_available() -> bool {
  if constexpr (!selectable_evaluation_arguments_for<algorithm::tuned_t<Cpu>, P,
                                                     Var, Remaining...>) {
    return false;
  } else if constexpr (sizeof...(Remaining) > 0) {
    return true;
  } else {
    using var_type = std::remove_cvref_t<Var>;
    using table = typename profile_tuning<Cpu>::table;
    using key = selection_key<P, var_type, Intent>;
    return try_select_choice<table, key, typename key::polynomial_type,
                             typename key::var_type>()
        .has_value();
  }
}

template <target::profile Cpu, evaluation_intent Intent, typename P,
          typename Var, typename... Remaining>
  requires selectable_evaluation_arguments_for<algorithm::tuned_t<Cpu>, P, Var,
                                               Remaining...> &&
           (selectable_algorithm_choice_available<Cpu, Intent, P, Var,
                                                  Remaining...>())
[[nodiscard]] consteval auto select_algorithm_for() {
  if constexpr (sizeof...(Remaining) > 0) {
    return tuned<Cpu>;
  } else {
    using var_type = std::remove_cvref_t<Var>;
    using table = typename profile_tuning<Cpu>::table;
    using key = selection_key<P, var_type, Intent>;
    return select_valid<table, key, typename key::polynomial_type,
                        typename key::var_type>();
  }
}

template <target::profile Cpu, typename P, typename Var, typename... Remaining>
  requires selectable_evaluation_arguments_for<algorithm::tuned_t<Cpu>, P, Var,
                                               Remaining...> &&
           (selectable_algorithm_choice_available<
               Cpu, default_selection_intent_for<Var, Remaining...>(), P, Var,
               Remaining...>())
[[nodiscard]] consteval auto select_algorithm_for() {
  constexpr auto intent = default_selection_intent_for<Var, Remaining...>();
  return select_algorithm_for<Cpu, intent, P, Var, Remaining...>();
}

template <target::profile Cpu, typename P, typename Var, typename... Remaining>
  requires selectable_evaluation_arguments_for<algorithm::tuned_t<Cpu>, P, Var,
                                               Remaining...> &&
           (selectable_algorithm_choice_available<
               Cpu, evaluation_intent::throughput, P, Var, Remaining...>())
[[nodiscard]] consteval auto select_throughput_algorithm_for() {
  return select_algorithm_for<Cpu, evaluation_intent::throughput, P, Var,
                              Remaining...>();
}

template <typename P, typename Var, typename... Remaining>
  requires selectable_evaluation_arguments<P, Var, Remaining...> &&
           (selectable_algorithm_choice_available<
               target::configured,
               default_selection_intent_for<Var, Remaining...>(), P, Var,
               Remaining...>())
[[nodiscard]] consteval auto select_algorithm() {
  return select_algorithm_for<target::configured, P, Var, Remaining...>();
}

} // namespace detail

template <target::profile Profile, typename P, typename... Vars>
using selected_algorithm_t_for =
    decltype(detail::select_algorithm_for<Profile, P, Vars...>());

template <typename P, typename... Vars>
using selected_algorithm_t = decltype(detail::select_algorithm<P, Vars...>());

template <target::profile Profile, typename P, typename Bound,
          typename... Bounds>
  requires(sizeof...(Bounds) > 0) &&
          requires(P const &p, Bound const &bound,
                   Bounds const &...bounds) {
            detail::multivariate_error_bound(tuned<Profile>, p, bound,
                                             bounds...);
          }
[[nodiscard]] constexpr auto
tag_invoke(error_bound_t, algorithm::tuned_t<Profile>, P const &p,
           Bound const &bound, Bounds const &...bounds) {
  return detail::multivariate_error_bound(tuned<Profile>, p, bound, bounds...);
}

template <target::profile Profile, typename P, typename Bound>
  requires detail::selectable_evaluation_arguments_for<
               algorithm::tuned_t<Profile>, P, Bound> &&
           requires(P const &p, Bound const &bound) {
             error_bound(detail::select_algorithm_for<Profile, P, Bound>(), p,
                         bound);
           }
[[nodiscard]] constexpr auto
tag_invoke(error_bound_t, algorithm::tuned_t<Profile>, P const &p,
           Bound const &bound) {
  return error_bound(detail::select_algorithm_for<Profile, P, Bound>(), p,
                     bound);
}

template <target::profile Profile, typename P, typename X, typename R>
  requires requires(P const &p, std::span<X const> xs, std::span<R> out) {
    evaluate(detail::select_throughput_algorithm_for<Profile, P, X>(), p, xs, out);
  }
[[nodiscard]] constexpr auto tag_invoke(evaluate_t, algorithm::tuned_t<Profile>,
                                        P const &p, std::span<X const> xs, std::span<R> out) {
  return evaluate(detail::select_throughput_algorithm_for<Profile, P, X>(), p, xs, out);
}

template <target::profile Profile, typename P, typename Var,
          typename... Remaining>
  requires(sizeof...(Remaining) > 0) &&
          detail::supports_selected_multivariate_evaluation<
              algorithm::tuned_t<Profile>, P, std::remove_cvref_t<Var>,
              std::remove_cvref_t<Remaining>...>
[[nodiscard]] POLYGNITION_DETAIL_ALWAYS_INLINE constexpr auto
tag_invoke(evaluate_t, algorithm::tuned_t<Profile>, P const &p, Var &&x,
           Remaining &&...remaining) {
  return detail::evaluate_multivariate(tuned<Profile>, p, x, remaining...);
}

template <target::profile Profile, typename P, typename Var>
  requires requires(P const &p, Var &&var) {
    evaluate(detail::select_algorithm_for<Profile, P, Var>(), p,
             std::forward<Var>(var));
  }
[[nodiscard]] POLYGNITION_DETAIL_ALWAYS_INLINE constexpr auto
tag_invoke(evaluate_t, algorithm::tuned_t<Profile>, P const &p,
           Var &&var) {
  return evaluate(detail::select_algorithm_for<Profile, P, Var>(), p,
                  std::forward<Var>(var));
}
} // namespace polygnition::polynomial
