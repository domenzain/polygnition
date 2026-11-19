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

template <typename Transport>
concept batch_transport = requires(Transport const &transport, std::size_t i) {
  typename Transport::scalar_argument_type;
  typename Transport::result_type;
  transport.require_sizes();
  { transport.size() } -> std::convertible_to<std::size_t>;
  {
    transport.result()
  } -> std::convertible_to<typename Transport::result_type>;
  transport.load_scalar(i);
  transport.store_scalar(i, transport.load_scalar(i));
};

template <typename Evaluator, typename Transport>
concept batch_mappable =
    batch_transport<Transport> &&
    requires {
      requires Transport::template accepts<Evaluator>;
    };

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

  template <typename Lane>
  [[nodiscard]] POLYGNITION_DETAIL_ALWAYS_INLINE constexpr auto
  load_lane(std::size_t i) const {
    if constexpr (split_complex_like<Lane>) {
      return polygnition::detail::load_split_complex_aos<
          typename Lane::value_type>(xs.data() + i);
    } else if constexpr (requires { Lane::load(xs.data() + i); }) {
      return Lane::load(xs.data() + i);
    } else {
      return static_cast<Lane>(xs[i]);
    }
  }

  template <typename Value>
    requires requires(Value const &v, R *dst) { v.store(dst); } ||
             requires(Value const &v, R *dst) {
               polygnition::detail::store_split_complex_aos(v, dst);
             }
  POLYGNITION_DETAIL_ALWAYS_INLINE constexpr void
  store_lane(std::size_t i, Value const &value) const {
    if constexpr (split_complex_like<Value>)
      polygnition::detail::store_split_complex_aos(value, out.data() + i);
    else
      value.store(out.data() + i);
  }

  [[nodiscard]] POLYGNITION_DETAIL_ALWAYS_INLINE constexpr auto
  load_scalar(std::size_t i) const -> X {
    return xs[i];
  }

  template <typename Value>
  POLYGNITION_DETAIL_ALWAYS_INLINE constexpr void
  store_scalar(std::size_t i, Value const &value) const {
    out[i] = static_cast<R>(value);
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

template <typename Algorithm, typename E, bool Prepared>
struct batch_evaluator {
  [[no_unique_address]] Algorithm algorithm;
  E const &e;

  template <typename X>
    requires(Prepared && has_evaluation_scheme<Algorithm> &&
             requires(E const &prepared, X const &x) {
               evaluate_prepared_via_scheme<scheme_evaluation_path::checked,
                                            Algorithm>(prepared, x);
             }) ||
            ((!Prepared || !has_evaluation_scheme<Algorithm>) &&
             requires(Algorithm chosen, E const &subject, X const &x) {
               evaluate(chosen, subject, x);
             })
  [[nodiscard]] POLYGNITION_DETAIL_ALWAYS_INLINE constexpr decltype(auto)
  operator()(X const &x) const {
    if constexpr (Prepared && has_evaluation_scheme<Algorithm>) {
      return evaluate_prepared_via_scheme<scheme_evaluation_path::checked,
                                          Algorithm>(e, x);
    } else {
      return evaluate(algorithm, e, x);
    }
  }

  template <typename X>
    requires requires(Algorithm chosen, E const &subject, X const &x) {
      {
        scheme_argument_in_range(chosen, subject, x)
      } -> std::convertible_to<bool>;
    }
  [[nodiscard]] POLYGNITION_DETAIL_ALWAYS_INLINE constexpr auto
  batch_input_in_range(X const &x) const -> bool {
    return scheme_argument_in_range(algorithm, e, x);
  }

  template <typename X>
    requires(Prepared && has_evaluation_scheme<Algorithm> &&
             requires(E const &prepared, X const &x) {
               evaluate_prepared_via_scheme<
                   scheme_evaluation_path::unchecked, Algorithm>(prepared, x);
             }) ||
            (!Prepared &&
             requires(Algorithm chosen, E const &subject, X const &x) {
               evaluate_via_scheme<scheme_evaluation_path::unchecked>(
                   chosen, subject, x);
             })
  [[nodiscard]] POLYGNITION_DETAIL_ALWAYS_INLINE constexpr decltype(auto)
  unchecked(X const &x) const {
    if constexpr (Prepared) {
      return evaluate_prepared_via_scheme<scheme_evaluation_path::unchecked,
                                          Algorithm>(e, x);
    } else {
      return evaluate_via_scheme<scheme_evaluation_path::unchecked>(
          algorithm, e, x);
    }
  }

  template <typename X>
    requires(Prepared && has_evaluation_scheme<Algorithm> &&
             requires(E const &prepared, X const &x) {
               evaluate_prepared_via_scheme<scheme_evaluation_path::batch,
                                            Algorithm>(prepared, x);
             }) ||
            (!Prepared &&
             requires(Algorithm chosen, E const &subject, X const &x) {
               evaluate_via_scheme<scheme_evaluation_path::batch>(chosen,
                                                                  subject, x);
             })
  [[nodiscard]] POLYGNITION_DETAIL_ALWAYS_INLINE constexpr decltype(auto)
  batch_safe(X const &x) const {
    if constexpr (Prepared) {
      return evaluate_prepared_via_scheme<scheme_evaluation_path::batch,
                                          Algorithm>(e, x);
    } else {
      return evaluate_via_scheme<scheme_evaluation_path::batch>(algorithm, e,
                                                                x);
    }
  }
};

template <typename Algorithm, typename E>
using subject_evaluator = batch_evaluator<Algorithm, E, false>;

template <typename Algorithm, typename Rep>
using prepared_evaluator = batch_evaluator<Algorithm, Rep, true>;

template <typename Evaluator, scheme_evaluation_path Path>
struct batch_path_evaluator {
  [[no_unique_address]] Evaluator evaluator;

  template <typename X>
    requires(Path == scheme_evaluation_path::unchecked &&
             requires(Evaluator const &chosen, X const &x) {
               chosen.unchecked(x);
             }) ||
            (Path == scheme_evaluation_path::batch &&
             requires(Evaluator const &chosen, X const &x) {
               chosen.batch_safe(x);
             })
  [[nodiscard]] POLYGNITION_DETAIL_ALWAYS_INLINE constexpr decltype(auto)
  operator()(X const &x) const {
    if constexpr (Path == scheme_evaluation_path::unchecked) {
      return evaluator.unchecked(x);
    } else {
      return evaluator.batch_safe(x);
    }
  }
};

template <typename Evaluator, batch_transport Transport, std::size_t LaneCount>
struct transported_batch_io {
  [[no_unique_address]] Evaluator evaluator;
  Transport transport;

  template <std::size_t J>
  POLYGNITION_DETAIL_ALWAYS_INLINE constexpr void lane(std::size_t i) const {
    using lane_t = batch_argument_t<typename Transport::scalar_argument_type,
                                    static_cast<int>(LaneCount)>;
    auto const x = transport.template load_lane<lane_t>(i + (J * LaneCount));
    auto const y = evaluator(x);
    transport.store_lane(i + (J * LaneCount), y);
  }

  POLYGNITION_DETAIL_ALWAYS_INLINE constexpr void scalar(std::size_t i) const {
    auto const y = evaluator(transport.load_scalar(i));
    transport.store_scalar(i, y);
  }
};

template <typename Evaluator, batch_transport Transport>
[[nodiscard]] POLYGNITION_DETAIL_ALWAYS_INLINE constexpr auto
evaluate_transport_scalars(Evaluator const &evaluator,
                           Transport const &transport) ->
    typename Transport::result_type {
  if constexpr (requires { transport.map_scalars(evaluator); }) {
    return transport.map_scalars(evaluator);
  } else {
    for (auto i = std::size_t{}; i < transport.size(); ++i) {
      auto const y = evaluator(transport.load_scalar(i));
      transport.store_scalar(i, y);
    }
    return transport.result();
  }
}

template <typename Batch, std::size_t... J>
POLYGNITION_DETAIL_ALWAYS_INLINE constexpr void
evaluate_batch_unrolled_block(Batch const &batch, std::size_t i,
                              std::index_sequence<J...>) {
  (batch.template lane<J>(i), ...);
}

template <std::size_t LaneCount, std::size_t Unroll, typename Batch>
POLYGNITION_DETAIL_ALWAYS_INLINE constexpr void
evaluate_batch_blocks(std::size_t size, Batch const &batch) {
  static_assert(LaneCount > 0, "batch evaluation needs at least one lane");
  static_assert(Unroll > 0, "batch evaluation needs positive unroll");
  auto i = std::size_t{};
  constexpr auto block = LaneCount * Unroll;
  for (; i + block <= size; i += block) {
    evaluate_batch_unrolled_block(batch, i, std::make_index_sequence<Unroll>{});
  }
  for (; i + LaneCount <= size; i += LaneCount) {
    batch.template lane<0>(i);
  }
  for (; i < size; ++i) {
    batch.scalar(i);
  }
}

template <typename Evaluator, typename Transport>
concept batch_domain_guarded =
    batch_transport<Transport> &&
    requires(Evaluator const &evaluator, Transport const &transport) {
      {
        evaluator.batch_input_in_range(transport.load_scalar(std::size_t{}))
      } -> std::convertible_to<bool>;
      evaluator.unchecked(transport.load_scalar(std::size_t{}));
    };

template <typename Evaluator, batch_transport Transport>
[[nodiscard]] POLYGNITION_DETAIL_ALWAYS_INLINE constexpr auto
all_batch_inputs_in_range(Evaluator const &evaluator,
                          Transport const &transport) -> bool {
  for (auto i = std::size_t{}; i < transport.size(); ++i) {
    if (!evaluator.batch_input_in_range(transport.load_scalar(i)))
      return false;
  }
  return true;
}

// An output-only store without a compile-time extent must write one result
// per input lane. Reject a known mismatch before entering the packed loop.
template <typename Value>
using batch_store_extent = std::integral_constant<
    std::size_t, value_component_storage_t<Value>::size()>;

template <typename Value, std::size_t Width>
concept compatible_store_extent = !requires { typename batch_store_extent<Value>; } ||
                                  batch_store_extent<Value>::value == Width;

template <std::size_t LaneCount, std::size_t Unroll, typename Evaluator,
          batch_transport Transport>
  requires batch_mappable<Evaluator, Transport>
[[nodiscard]] POLYGNITION_DETAIL_ALWAYS_INLINE constexpr auto
map_batch_transport_impl(Evaluator evaluator, Transport transport) ->
    typename Transport::result_type {
  using argument = typename Transport::scalar_argument_type;
  using scalar_result = decltype(evaluator(transport.load_scalar(0)));
  using lane_t = batch_argument_t<argument, static_cast<int>(LaneCount)>;
  // Input objects and per-point results can already carry independent lanes.
  if constexpr (LaneCount <= 1 || lane_count_for<argument>() != 1 ||
                lane_count_for<scalar_result>() != 1) {
    return evaluate_transport_scalars(evaluator, transport);
  } else if constexpr (requires(Transport const &io, Evaluator const &eval) {
                         requires compatible_store_extent<decltype(eval(
                             io.template load_lane<lane_t>(std::size_t{}))), LaneCount>;
                         io.store_lane(std::size_t{}, eval(
                             io.template load_lane<lane_t>(std::size_t{})));
                       }) {
    if (std::is_constant_evaluated()) {
      return evaluate_transport_scalars(evaluator, transport);
    }
    auto const batch = transported_batch_io<Evaluator, Transport, LaneCount>{
        evaluator, transport};
    evaluate_batch_blocks<LaneCount, Unroll>(transport.size(), batch);
    return transport.result();
  } else {
    return evaluate_transport_scalars(evaluator, transport);
  }
}

template <std::size_t LaneCount, std::size_t Unroll, typename Evaluator,
          batch_transport Transport>
  requires batch_mappable<Evaluator, Transport>
[[nodiscard]] POLYGNITION_DETAIL_ALWAYS_INLINE constexpr auto
map_batch_transport(Evaluator evaluator, Transport transport) ->
    typename Transport::result_type {
  transport.require_sizes();
  if constexpr (requires(Transport const &io) {
                  { io.batch_inputs_stable() } -> std::convertible_to<bool>;
                }) {
    // Constant evaluation follows the same storage precondition, but cannot
    // order pointers into unrelated arrays to validate it.
    if (!std::is_constant_evaluated() && !transport.batch_inputs_stable()) {
      throw std::invalid_argument{
          "polygnition batch ranges must be disjoint or exactly in place"};
    }
  }
  if constexpr (batch_domain_guarded<Evaluator, Transport>) {
    if constexpr (requires(Evaluator const &chosen,
                           typename Transport::scalar_argument_type const &x) {
                    chosen.batch_safe(x);
                  }) {
      if constexpr (requires(Transport const &io) {
                      { io.batch_inputs_stable() } -> std::convertible_to<bool>;
                    }) {
        if (!std::is_constant_evaluated() && transport.batch_inputs_stable()) {
          if (all_batch_inputs_in_range(evaluator, transport)) {
            return map_batch_transport_impl<LaneCount, Unroll>(
                batch_path_evaluator<
                    Evaluator, scheme_evaluation_path::unchecked>{
                    std::move(evaluator)},
                transport);
          }
        }
      }
      return map_batch_transport_impl<LaneCount, Unroll>(
          batch_path_evaluator<Evaluator, scheme_evaluation_path::batch>{
              std::move(evaluator)},
          transport);
    } else {
      if (!std::is_constant_evaluated()) {
        if (all_batch_inputs_in_range(evaluator, transport)) {
          return map_batch_transport_impl<LaneCount, Unroll>(
              batch_path_evaluator<
                  Evaluator, scheme_evaluation_path::unchecked>{
                  std::move(evaluator)},
              transport);
        }
      }
      return map_batch_transport_impl<LaneCount, Unroll>(std::move(evaluator),
                                                         transport);
    }
  } else {
    return map_batch_transport_impl<LaneCount, Unroll>(std::move(evaluator),
                                                       transport);
  }
}

template <typename Algorithm, typename E, batch_transport Transport,
          std::size_t LaneCount, std::size_t Unroll>
[[nodiscard]] POLYGNITION_DETAIL_ALWAYS_INLINE constexpr auto
evaluate_batch_with_transport(Algorithm algorithm, E const &e,
                              Transport transport) ->
    typename Transport::result_type {
  if constexpr (has_evaluation_scheme<Algorithm> &&
                requires(Algorithm chosen, E const &subject) {
                  scheme_prepare(chosen, subject);
                }) {
    decltype(auto) rep = scheme_prepare(algorithm, e);
    return map_batch_transport<LaneCount, Unroll>(
        prepared_evaluator<Algorithm, std::remove_reference_t<decltype(rep)>>{
            algorithm, rep},
        transport);
  } else {
    return map_batch_transport<LaneCount, Unroll>(
        subject_evaluator<Algorithm, E>{algorithm, e}, transport);
  }
}

template <typename Evaluator, batch_transport Transport>
  requires batch_mappable<Evaluator, Transport>
[[nodiscard]] POLYGNITION_DETAIL_ALWAYS_INLINE constexpr auto
map_batch(Evaluator evaluator, Transport transport) ->
    typename Transport::result_type {
  constexpr auto lanes = static_cast<std::size_t>(
      default_batch_lane_count<typename Transport::scalar_argument_type>());
  return map_batch_transport<lanes,
                             static_cast<std::size_t>(default_batch_unroll)>(
      evaluator, transport);
}

template <typename Plan, typename Evaluator, batch_transport Transport>
  requires batch_mappable<Evaluator, Transport> &&
           requires {
             typename Plan::argument_type;
             Plan::lanes;
             Plan::unroll;
           } &&
           std::same_as<typename Plan::argument_type,
                        typename Transport::scalar_argument_type>
[[nodiscard]] POLYGNITION_DETAIL_ALWAYS_INLINE constexpr auto
map_batch(Plan, Evaluator evaluator, Transport transport) ->
    typename Transport::result_type {
  return map_batch_transport<static_cast<std::size_t>(Plan::lanes),
                             static_cast<std::size_t>(Plan::unroll)>(evaluator,
                                                                     transport);
}

} // namespace detail

template <typename T> struct batch_input_t {
  std::span<T const> values;
};

template <typename T> struct batch_output_t {
  std::span<T> values;
};

template <typename T> struct split_complex_input_t {
  std::span<T const> real;
  std::span<T const> imag;
};

template <typename T> struct split_complex_output_t {
  std::span<T> real;
  std::span<T> imag;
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

template <typename A, typename B>
concept same_batch_descriptor_value =
    std::same_as<std::ranges::range_value_t<A>, std::ranges::range_value_t<B>>;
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

template <typename RealRange, typename ImagRange>
  requires detail::batch_descriptor_input_range<RealRange> &&
           detail::batch_descriptor_input_range<ImagRange> &&
           detail::same_batch_descriptor_value<RealRange, ImagRange>
[[nodiscard]] constexpr auto split_complex_input(RealRange &&real,
                                                 ImagRange &&imag) {
  auto real_values =
      polygnition::detail::span_from_range(std::forward<RealRange>(real));
  auto imag_values =
      polygnition::detail::span_from_range(std::forward<ImagRange>(imag));
  using value_type =
      std::remove_const_t<typename decltype(real_values)::element_type>;
  return split_complex_input_t<value_type>{real_values, imag_values};
}

template <typename RealRange, typename ImagRange>
  requires detail::batch_descriptor_output_range<RealRange> &&
           detail::batch_descriptor_output_range<ImagRange> &&
           detail::same_batch_descriptor_value<RealRange, ImagRange>
[[nodiscard]] constexpr auto split_complex_output(RealRange &&real,
                                                  ImagRange &&imag) {
  auto real_values = polygnition::detail::writable_span_from_range(
      std::forward<RealRange>(real));
  auto imag_values = polygnition::detail::writable_span_from_range(
      std::forward<ImagRange>(imag));
  using value_type = typename decltype(real_values)::element_type;
  return split_complex_output_t<value_type>{real_values, imag_values};
}

template <typename Algorithm, typename E, typename X, typename R>
  requires detail::executable_algorithm<Algorithm> &&
           requires(Algorithm algorithm, E const &e, X const &x) {
             { evaluate(algorithm, e, x) } -> std::convertible_to<R>;
           }
[[nodiscard]] POLYGNITION_DETAIL_ALWAYS_INLINE constexpr auto
tag_invoke(evaluate_t, Algorithm algorithm, E const &e, std::span<X const> xs,
           std::span<R> out) -> std::span<R> {
  return detail::evaluate_batch_with_transport<
      Algorithm, E, detail::contiguous_batch_storage<X, R>,
      static_cast<std::size_t>(detail::default_batch_lane_count<X>()),
      static_cast<std::size_t>(detail::default_batch_unroll)>(
      algorithm, e, {.xs = xs, .out = out});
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

template <typename P, typename X>
concept selectable_batch_argument =
    (coefficient_polynomial_subject<P> && horner_evaluable_at<P, X>) ||
    (!coefficient_polynomial_subject<P> && selectable_univariate_subject<P> &&
     requires { typename selection_eval_result_t<P, X>; });

template <target::profile Profile, typename Argument, typename Algorithm,
          int Lanes, int Unroll>
struct tuned_batch_plan_t {
  static_assert(Lanes > 0, "batch plan needs at least one lane");
  static_assert(Unroll > 0, "batch plan needs positive unroll");

  using batch_plan_marker = void;
  using argument_type = std::remove_cvref_t<Argument>;
  using algorithm_type = Algorithm;
  static constexpr auto target_profile = Profile;
  static constexpr int lanes = Lanes;
  static constexpr int unroll = Unroll;
};

template <target::profile Cpu, typename P, typename X>
  requires selectable_batch_argument<P, X>
[[nodiscard]] consteval auto selectable_batch_choice_available() -> bool {
  using key = batch_selection_key<P, std::remove_cvref_t<X>,
                                  evaluation_intent::throughput>;
  using table = typename profile_tuning<Cpu>::table;
  return try_select_batch_or_native_choice<table, key, P, X>().has_value();
}

template <target::profile Cpu, typename P, typename X>
  requires selectable_batch_argument<P, X> &&
           (selectable_batch_choice_available<Cpu, P, X>())
[[nodiscard]] consteval auto select_batch_for() {
  using key = batch_selection_key<P, std::remove_cvref_t<X>,
                                  evaluation_intent::throughput>;
  using table = typename profile_tuning<Cpu>::table;
  constexpr auto choice = select_batch_choice<table, key, P, X>();
  return tuned_batch_plan_t<Cpu, X,
                            decltype(strategy_constant<choice.algorithm>()),
                            choice.lanes, choice.unroll>{};
}

template <target::profile Cpu, typename P, typename X>
using selected_batch_t_for = decltype(select_batch_for<Cpu, P, X>());

template <typename P, typename X>
using selected_batch_t = selected_batch_t_for<target::configured, P, X>;

template <typename Plan>
concept retained_batch_plan = requires {
  typename Plan::batch_plan_marker;
  typename Plan::argument_type;
  typename Plan::algorithm_type;
  Plan::target_profile;
  Plan::lanes;
  Plan::unroll;
};

template <target::profile Cpu, typename P, typename X, typename R>
concept selectable_batch_output =
    selectable_batch_argument<P, X> &&
    (selectable_batch_choice_available<Cpu, P, X>()) &&
    requires(P const &p, X const &x) {
      {
        evaluate(typename selected_batch_t_for<Cpu, P, X>::algorithm_type{}, p,
                 x)
      } -> std::convertible_to<R>;
    };

} // namespace detail

template <target::profile Profile, typename P, typename... Vars>
using selected_algorithm_t_for =
    decltype(detail::select_algorithm_for<Profile, P, Vars...>());

template <typename P, typename... Vars>
using selected_algorithm_t = decltype(detail::select_algorithm<P, Vars...>());

template <target::profile Profile, typename P, typename X>
using selected_batch_t_for = detail::selected_batch_t_for<Profile, P, X>;

template <typename P, typename X>
using selected_batch_t = selected_batch_t_for<target::configured, P, X>;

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
  requires detail::selectable_batch_output<Profile, P, X, R>
[[nodiscard]] POLYGNITION_DETAIL_ALWAYS_INLINE constexpr auto
tag_invoke(evaluate_t, algorithm::tuned_t<Profile>, P const &p,
           std::span<X const> xs, std::span<R> out) -> std::span<R> {
  using plan = detail::selected_batch_t_for<Profile, P, X>;
  return detail::evaluate_batch_with_transport<
      typename plan::algorithm_type, P,
      detail::contiguous_batch_storage<X, R>,
      static_cast<std::size_t>(plan::lanes),
      static_cast<std::size_t>(plan::unroll)>(typename plan::algorithm_type{},
                                              p, {.xs = xs, .out = out});
}

template <typename R> struct complex_split_span {
  std::span<R> real;
  std::span<R> imag;
};

namespace detail {
template <typename Algorithm, typename P, typename X, typename R>
concept complex_split_batch_evaluable =
    executable_algorithm<Algorithm> && selectable_univariate_subject<P> &&
    std::floating_point<X> && std::floating_point<R> &&
    requires(Algorithm algorithm, P const &p, split_complex<X> z) {
      requires split_complex_like<decltype(evaluate(algorithm, p, z))>;
      { evaluate(algorithm, p, z).real } -> std::convertible_to<R>;
      { evaluate(algorithm, p, z).imag } -> std::convertible_to<R>;
    };

template <typename X, typename R> struct split_complex_soa_batch_storage {
  std::span<X const> real;
  std::span<X const> imag;
  std::span<R> out_real;
  std::span<R> out_imag;

  using scalar_argument_type = split_complex<X>;
  using result_type = complex_split_span<R>;

  template <typename Evaluator>
  static constexpr bool accepts = requires(Evaluator const &evaluator,
                                           split_complex<X> const &z) {
    requires split_complex_like<decltype(evaluator(z))>;
    { evaluator(z).real } -> std::convertible_to<R>;
    { evaluator(z).imag } -> std::convertible_to<R>;
  };

  POLYGNITION_DETAIL_ALWAYS_INLINE constexpr void require_sizes() const {
    require_equal_batch_sizes(real.size(), imag.size());
    require_equal_batch_sizes(real.size(), out_real.size());
    require_equal_batch_sizes(real.size(), out_imag.size());
  }

  [[nodiscard]] POLYGNITION_DETAIL_ALWAYS_INLINE constexpr auto
  size() const noexcept -> std::size_t {
    return real.size();
  }

  [[nodiscard]] POLYGNITION_DETAIL_ALWAYS_INLINE constexpr auto
  result() const noexcept -> result_type {
    return {.real = out_real, .imag = out_imag};
  }

  [[nodiscard]] POLYGNITION_DETAIL_ALWAYS_INLINE constexpr auto
  batch_inputs_stable() const noexcept -> bool {
    return batch_range_stable(real.data(), real.size(), out_real.data(),
                              out_real.size()) &&
           batch_range_stable(imag.data(), imag.size(), out_imag.data(),
                              out_imag.size()) &&
           batch_ranges_disjoint(real.data(), real.size(), out_imag.data(),
                                 out_imag.size()) &&
           batch_ranges_disjoint(imag.data(), imag.size(), out_real.data(),
                                  out_real.size()) &&
           batch_ranges_disjoint(out_real.data(), out_real.size(),
                                  out_imag.data(), out_imag.size());
  }

  template <typename Lane>
  [[nodiscard]] POLYGNITION_DETAIL_ALWAYS_INLINE constexpr auto
  load_lane(std::size_t i) const {
    static_assert(split_complex_like<Lane>,
                  "split-complex batches need split-complex lane arguments");
    using component_t = typename Lane::value_type;
    if constexpr (simd_like<component_t>) {
      return polygnition::detail::load_split_complex_soa<component_t>(
          real.data() + i, imag.data() + i);
    } else {
      return Lane{real[i], imag[i]};
    }
  }

  template <typename Value>
    requires requires(Value const &v, R *dst) {
      polygnition::detail::store_split_complex_soa(v, dst, dst);
    }
  POLYGNITION_DETAIL_ALWAYS_INLINE constexpr void
  store_lane(std::size_t i, Value const &value) const {
    polygnition::detail::store_split_complex_soa(value, out_real.data() + i,
                                                 out_imag.data() + i);
  }

  [[nodiscard]] POLYGNITION_DETAIL_ALWAYS_INLINE constexpr auto
  load_scalar(std::size_t i) const -> split_complex<X> {
    return {real[i], imag[i]};
  }

  template <typename Value>
  POLYGNITION_DETAIL_ALWAYS_INLINE constexpr void
  store_scalar(std::size_t i, Value const &value) const {
    out_real[i] = static_cast<R>(value.real);
    out_imag[i] = static_cast<R>(value.imag);
  }
};

template <typename X, typename R>
[[nodiscard]] constexpr auto make_batch_transport(batch_input_t<X> input,
                                                  batch_output_t<R> output) {
  return contiguous_batch_storage<X, R>{input.values, output.values};
}

template <typename X, typename R>
[[nodiscard]] constexpr auto make_batch_transport(std::span<X const> input,
                                                  std::span<R> output) {
  return make_batch_transport(batch_input_t<X>{input}, batch_output_t<R>{output});
}

template <typename X, typename R>
[[nodiscard]] constexpr auto
make_batch_transport(split_complex_input_t<X> input,
                     split_complex_output_t<R> output) {
  return split_complex_soa_batch_storage<X, R>{
      input.real, input.imag, output.real, output.imag};
}

template <typename X, typename R>
[[nodiscard]] constexpr auto
make_batch_transport(std::span<X const> real, std::span<X const> imag,
                     std::span<R> out_real, std::span<R> out_imag) {
  return make_batch_transport(split_complex_input_t<X>{real, imag},
                              split_complex_output_t<R>{out_real, out_imag});
}

template <typename... Args>
concept batch_transport_arguments = requires(Args... args) {
  requires batch_transport<decltype(make_batch_transport(args...))>;
};

template <typename Evaluator, typename... Args>
  requires batch_transport_arguments<Args...> &&
           requires(Evaluator evaluator, Args... args) {
             map_batch(evaluator, make_batch_transport(args...));
           }
[[nodiscard]] POLYGNITION_DETAIL_ALWAYS_INLINE constexpr decltype(auto)
map_batch(Evaluator evaluator, Args... args) {
  return map_batch(evaluator, make_batch_transport(args...));
}

template <retained_batch_plan Plan, typename Evaluator, typename... Args>
  requires batch_transport_arguments<Args...> &&
           requires(Plan plan, Evaluator evaluator, Args... args) {
             map_batch(plan, evaluator, make_batch_transport(args...));
           }
[[nodiscard]] POLYGNITION_DETAIL_ALWAYS_INLINE constexpr decltype(auto)
map_batch(Plan plan, Evaluator evaluator, Args... args) {
  return map_batch(plan, evaluator, make_batch_transport(args...));
}

} // namespace detail

template <typename Algorithm, typename P, typename X, typename R>
  requires detail::complex_split_batch_evaluable<Algorithm, P, X, R>
[[nodiscard]] POLYGNITION_DETAIL_ALWAYS_INLINE constexpr auto
tag_invoke(evaluate_t, Algorithm algorithm, P const &p, std::span<X const> real,
           std::span<X const> imag, std::span<R> out_real,
           std::span<R> out_imag) -> complex_split_span<R> {
  return detail::evaluate_batch_with_transport<
      Algorithm, P, detail::split_complex_soa_batch_storage<X, R>,
      static_cast<std::size_t>(detail::default_batch_lane_count<X>()),
      static_cast<std::size_t>(detail::default_batch_unroll)>(
      algorithm, p,
      {.real = real,
       .imag = imag,
       .out_real = out_real,
       .out_imag = out_imag});
}

template <typename Algorithm, typename P, typename X, typename R>
  requires requires(Algorithm algorithm, P const &p, std::span<X const> real,
                    std::span<X const> imag, std::span<R> out_real,
                    std::span<R> out_imag) {
    evaluate(algorithm, p, real, imag, out_real, out_imag);
  }
[[nodiscard]] POLYGNITION_DETAIL_ALWAYS_INLINE constexpr auto
tag_invoke(evaluate_t, Algorithm algorithm, P const &p,
           split_complex_input_t<X> input, split_complex_output_t<R> output)
    -> complex_split_span<R> {
  return evaluate(algorithm, p, input.real, input.imag, output.real,
                  output.imag);
}

namespace detail {
template <target::profile Profile, typename P, typename X, typename R>
concept selectable_complex_split_batch_output =
    selectable_univariate_subject<P> && std::floating_point<X> &&
    std::floating_point<R> && selectable_batch_argument<P, split_complex<X>> &&
    (selectable_batch_choice_available<Profile, P, split_complex<X>>()) &&
    requires(P const &p, split_complex<X> const &z) {
      requires split_complex_like<decltype(evaluate(
          typename selected_batch_t_for<Profile, P,
                                        split_complex<X>>::algorithm_type{},
          p, z))>;
      {
        evaluate(
            typename selected_batch_t_for<Profile, P,
                                          split_complex<X>>::algorithm_type{},
            p, z)
            .real
      } -> std::convertible_to<R>;
      {
        evaluate(
            typename selected_batch_t_for<Profile, P,
                                          split_complex<X>>::algorithm_type{},
            p, z)
            .imag
      } -> std::convertible_to<R>;
    };
} // namespace detail

template <target::profile Profile, typename P, typename X, typename R>
  requires detail::selectable_complex_split_batch_output<Profile, P, X, R>
[[nodiscard]] POLYGNITION_DETAIL_ALWAYS_INLINE constexpr auto
tag_invoke(evaluate_t, algorithm::tuned_t<Profile>, P const &p,
           std::span<X const> real, std::span<X const> imag,
           std::span<R> out_real, std::span<R> out_imag)
    -> complex_split_span<R> {
  using split_x = split_complex<X>;
  using plan = detail::selected_batch_t_for<Profile, P, split_x>;
  return detail::evaluate_batch_with_transport<
      typename plan::algorithm_type, P,
      detail::split_complex_soa_batch_storage<X, R>,
      static_cast<std::size_t>(plan::lanes),
      static_cast<std::size_t>(plan::unroll)>(
      typename plan::algorithm_type{}, p,
      {.real = real, .imag = imag, .out_real = out_real, .out_imag = out_imag});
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
