#pragma once
#include "polygnition/detail/motzkin.hpp"
#include "polygnition/target.hpp"
#include "polygnition/util.hpp"
#include <algorithm>
#include <array>
#include <climits>
#include <concepts>
#include <optional>
#include <type_traits>

namespace polygnition::polynomial::detail {
enum class value_category : unsigned {
  any,
  floating_real,
  integral_real,
  complex_floating,
  other,
};

using ::polygnition::polynomial::evaluation_intent;

enum class coefficient_shape : unsigned {
  any,
  leading_nonzero,
  motzkin_safe,
};

inline constexpr auto default_batch_unroll = 4;

struct batch_algorithm_choice {
  algorithm_choice algorithm{};
  int lanes = 1;
  int unroll = default_batch_unroll;

  friend constexpr auto operator==(batch_algorithm_choice,
                                   batch_algorithm_choice) -> bool = default;
};

struct tuning_row {
  value_category coeff;
  value_category var;
  storage_category storage;
  evaluation_intent intent;
  int first_degree;
  int last_degree;
  strategy_category strategy;
  int stride;
  int coeff_bits = 0;
  int var_bits = 0;
  int lanes = 0;
  coefficient_shape shape = coefficient_shape::any;
  subject_kind subject = subject_kind::any;
  int unroll = default_batch_unroll;
};

inline constexpr auto any_degree = 1'000'000;
inline constexpr auto any_bits = 0;
inline constexpr auto any_lanes = 0;

template <typename T> [[nodiscard]] consteval auto value_category_for() {
  using raw_type = std::remove_cvref_t<T>;
  using shape = value_shape_t<raw_type>;
  using scalar = typename shape::scalar_type;
  if constexpr (coefficient_polynomial_subject<raw_type>) {
    // Scalar tuning measurements do not describe symbolic convolution costs.
    return value_category::other;
  } else if constexpr (shape::complex != complex_structure::real) {
    if constexpr (std::floating_point<scalar>) {
      return value_category::complex_floating;
    } else {
      return value_category::other;
    }
  } else if constexpr (std::floating_point<scalar>) {
    return value_category::floating_real;
  } else if constexpr (arithmetic<scalar>) {
    return value_category::integral_real;
  } else {
    return value_category::other;
  }
}

template <typename T> [[nodiscard]] consteval auto element_bits_for() -> int {
  using raw_type = std::remove_cvref_t<T>;
  using scalar = typename value_shape_t<raw_type>::scalar_type;
  if constexpr (arithmetic<scalar>) {
    return static_cast<int>(sizeof(scalar) * CHAR_BIT);
  } else {
    return 0;
  }
}

template <typename T> [[nodiscard]] consteval auto lane_count_for() -> int {
  using raw_type = std::remove_cvref_t<T>;
  return static_cast<int>(value_shape_t<raw_type>::lane_count);
}

template <typename T>
concept packed_selection_argument =
    (value_shape_t<std::remove_cvref_t<T>>::lane_count > 1);

template <typename... Vars>
[[nodiscard]] consteval auto default_selection_intent_for()
    -> evaluation_intent {
  if constexpr ((packed_selection_argument<Vars> || ...)) {
    return evaluation_intent::throughput;
  } else {
    return evaluation_intent::latency;
  }
}

template <typename P> [[nodiscard]] consteval auto motzkin_polynomial_is_safe() {
  using polynomial_type = std::remove_cvref_t<P>;
  if constexpr (!static_polynomial_subject<polynomial_type> ||
                !motzkin_polynomial_is_preprocessable_v<polynomial_type>) {
    return false;
  } else {
    constexpr auto safe = [] {
      constexpr auto c = static_operand_polynomial<polynomial_type>();
      // The widened cancellation estimate alone cannot establish that the
      // representation is computable in the coefficient type. In particular,
      // a tiny leading coefficient can overflow the normalization reciprocal.
      auto const beta =
          motzkin_beta_chain_unchecked(c[0], c[1], c[2], c[3], c[4]);
      using scalar = polynomial_coefficient_t<polynomial_type>;
      auto const finite = [](scalar value) {
        return value >= -std::numeric_limits<scalar>::max() &&
               value <= std::numeric_limits<scalar>::max();
      };
      return finite(beta.leading) && finite(beta.beta0) && finite(beta.beta1) &&
             finite(beta.beta2) && finite(beta.beta3) &&
             motzkin_coefficients_are_safe(
                 static_cast<long double>(c[0]), static_cast<long double>(c[1]),
                 static_cast<long double>(c[2]), static_cast<long double>(c[3]),
                 static_cast<long double>(c[4]));
    };
    // A constant-expression overflow sends this quartic to the general evaluator.
    // Clang 18 needs the stateless closure constructed inside the requirement.
    if constexpr (requires { typename std::bool_constant<decltype(safe){}()>; }) {
      return safe();
    } else {
      return false;
    }
  }
}

// Static coefficients can support arithmetic without a constexpr zero test.
template <typename P>
concept static_degree_classifiable = static_polynomial_subject<P> &&
    requires(polynomial_coefficient_t<P> const &v) {
      { v == polynomial_coefficient_t<P>{} } -> std::convertible_to<bool>;
    } && requires {
      typename std::integral_constant<
          int, effective_degree_from_coefficients(
                   static_operand_polynomial<P>(), polynomial_subject_traits_t<P>::degree)>;
    };

template <typename P> [[nodiscard]] consteval auto coefficient_shape_for() {
  using polynomial_type = std::remove_cvref_t<P>;
  if constexpr (!static_degree_classifiable<polynomial_type>) {
    return coefficient_shape::any;
  } else {
    using coeff_type = polynomial_coefficient_t<polynomial_type>;
    constexpr auto leading = static_operand_polynomial<polynomial_type>()[0];
    if constexpr (leading == coeff_type{}) {
      return coefficient_shape::any;
    } else if constexpr (motzkin_polynomial_is_safe<polynomial_type>()) {
      return coefficient_shape::motzkin_safe;
    } else {
      return coefficient_shape::leading_nonzero;
    }
  }
}

template <typename P> [[nodiscard]] consteval auto selection_degree_for() -> int {
  using subject_type = std::remove_cvref_t<P>;
  using identity = polynomial_subject_traits_t<subject_type>;
  if constexpr (static_degree_classifiable<subject_type>) {
    return effective_degree_from_coefficients(identity::static_polynomial(),
                                              identity::degree);
  } else {
    return identity::degree;
  }
}

template <typename P> struct selection_subject_traits;

template <typename P> [[nodiscard]] consteval auto subject_shape_for() {
  using subject_type = std::remove_cvref_t<P>;
  if constexpr (coefficient_polynomial_subject<subject_type>) {
    return coefficient_shape_for<subject_type>();
  } else {
    return coefficient_shape::any;
  }
}

template <typename P>
  requires selectable_univariate_subject<std::remove_cvref_t<P>>
struct selection_subject_traits<P> {
  using subject_type = std::remove_cvref_t<P>;
  using identity = polynomial_subject_traits_t<subject_type>;
  using coefficient_type = typename identity::coefficient_type;

  static constexpr auto degree = selection_degree_for<subject_type>();
  static constexpr auto storage = identity::storage;
  static constexpr auto shape = subject_shape_for<subject_type>();
  static constexpr auto subject = identity::kind;
  static constexpr auto native_strategy = identity::native_strategy;
};

template <typename P, typename Var>
using selection_eval_result_t =
    eval_result_t<std::remove_cvref_t<P>, std::remove_cvref_t<Var>>;

template <strategy_category Strategy, int Stride>
[[nodiscard]] consteval auto strategy_constant() {
  if constexpr (Strategy == strategy_category::horner) {
    return horner;
  } else if constexpr (Strategy == strategy_category::knuth) {
    return knuth;
  } else if constexpr (Strategy == strategy_category::motzkin) {
    return motzkin;
  } else if constexpr (Strategy == strategy_category::multivariate_horner) {
    return multivariate_horner;
  } else if constexpr (Strategy == strategy_category::estrin) {
    return estrin;
  } else if constexpr (Strategy == strategy_category::compensated) {
    return compensated;
  } else if constexpr (Strategy == strategy_category::knuth_eve) {
    return knuth_eve;
  } else if constexpr (Strategy == strategy_category::newton) {
    return newton;
  } else if constexpr (Strategy == strategy_category::dorn) {
    return dorn<Stride>;
  } else {
    static_assert(Strategy == strategy_category::horner,
                  "unknown polynomial evaluation strategy");
  }
}

template <typename P, typename Var, evaluation_intent Intent>
struct selection_key {
  using subject_type = std::remove_cvref_t<P>;
  using subject_traits = selection_subject_traits<subject_type>;
  using polynomial_type = subject_type;
  using coeff_type = typename subject_traits::coefficient_type;
  using var_type = std::remove_cvref_t<Var>;

  static constexpr auto degree = subject_traits::degree;
  static constexpr auto coeff_kind = value_category_for<coeff_type>();
  static constexpr auto var_kind = value_category_for<var_type>();
  static constexpr auto storage = subject_traits::storage;
  static constexpr auto intent = Intent;
  static constexpr auto coeff_bits = element_bits_for<coeff_type>();
  static constexpr auto var_bits = element_bits_for<var_type>();
  static constexpr auto lanes = lane_count_for<var_type>();
  static constexpr auto shape = subject_traits::shape;
  static constexpr auto subject = subject_traits::subject;
};

template <typename Key>
[[nodiscard]] constexpr auto row_matches(tuning_row const &row,
                                         bool match_lanes) -> bool {
  auto const coeff_matches =
      row.coeff == value_category::any || row.coeff == Key::coeff_kind;
  auto const var_matches =
      row.var == value_category::any || row.var == Key::var_kind;
  auto const storage_matches = row.storage == storage_category::any ||
                               row.storage == Key::storage;
  auto const coeff_bits_match =
      row.coeff_bits == 0 || row.coeff_bits == Key::coeff_bits;
  auto const var_bits_match =
      row.var_bits == 0 || row.var_bits == Key::var_bits;
  auto const lanes_match =
      !match_lanes || row.lanes == 0 || row.lanes == Key::lanes;
  auto const shape_matches =
      row.shape == coefficient_shape::any || row.shape == Key::shape ||
      (row.shape == coefficient_shape::leading_nonzero &&
       Key::shape == coefficient_shape::motzkin_safe);
  auto const subject_matches =
      row.subject == subject_kind::any || row.subject == Key::subject;
  return coeff_matches && var_matches && storage_matches && coeff_bits_match &&
         var_bits_match && lanes_match && shape_matches && subject_matches &&
         row.intent == Key::intent &&
         row.first_degree <= Key::degree && Key::degree < row.last_degree;
}

template <algorithm_choice Choice>
[[nodiscard]] consteval auto strategy_constant() {
  return strategy_constant<Choice.strategy, Choice.stride>();
}

template <algorithm_choice Choice, typename P, typename Var>
[[nodiscard]] consteval auto strategy_conforms() -> bool {
  return requires(P const &p, Var const &x) {
    typename selection_eval_result_t<P, Var>;
    requires std::same_as<materialized_value_t<decltype(evaluate(
                              strategy_constant<Choice>(), p, x))>,
                          selection_eval_result_t<P, Var>>;
  };
}

struct scalar_row_selection {
  using choice_type = algorithm_choice;
  static constexpr bool match_lanes = true;

  template <tuning_row Row, typename P, typename Var>
  [[nodiscard]] static consteval auto try_row() -> std::optional<choice_type> {
    constexpr auto choice = choice_type{Row.strategy, Row.stride};
    if constexpr (strategy_conforms<choice, P, Var>())
      return choice;
    return std::nullopt;
  }
};

template <typename P, typename Var>
[[nodiscard]] consteval auto try_select_native_choice()
    -> std::optional<algorithm_choice> {
  using subject_type = std::remove_cvref_t<P>;
  if constexpr (requires {
                  selection_subject_traits<subject_type>::native_strategy;
                }) {
    constexpr auto choice =
        selection_subject_traits<subject_type>::native_strategy;
    if constexpr (strategy_conforms<choice, P, Var>()) {
      return choice;
    }
  }
  return std::nullopt;
}

template <typename X, int LaneCount> struct batch_argument {};

template <typename X, int LaneCount>
  requires(LaneCount == 1)
struct batch_argument<X, LaneCount> {
  using type = std::remove_cvref_t<X>;
};

template <typename X, int LaneCount>
  requires(LaneCount > 1 && lane_composable<X, static_cast<std::size_t>(LaneCount)>)
struct batch_argument<X, LaneCount> {
  using shape = value_shape_t<X>;
  using type = compose_value_shape_t<shape::complex, typename shape::scalar_type,
                                     static_cast<std::size_t>(LaneCount)>;
};

template <typename X, int LaneCount>
using batch_argument_t = typename batch_argument<X, LaneCount>::type;

template <typename X, int LaneCount>
concept batch_argument_available = requires {
  typename batch_argument<std::remove_cvref_t<X>, LaneCount>::type;
};

template <typename X> [[nodiscard]] consteval auto native_batch_lane_count() {
  using raw_type = std::remove_cvref_t<X>;
  if constexpr (split_complex_like<raw_type>) {
    return native_batch_lane_count<typename raw_type::value_type>();
  } else if constexpr (simd_like<raw_type>) {
    return static_cast<int>(raw_type::size());
  } else if constexpr (numeric<raw_type>) {
    if constexpr (polygnition::detail::use_native_lane_storage_v<raw_type, 16>) {
      return 16;
    } else if constexpr (polygnition::detail::use_native_lane_storage_v<raw_type, 8>) {
      return 8;
    } else if constexpr (polygnition::detail::use_native_lane_storage_v<raw_type, 4>) {
      return 4;
    } else if constexpr (polygnition::detail::use_native_lane_storage_v<raw_type, 2>) {
      return 2;
    } else {
      return 1;
    }
  } else {
    return 1;
  }
}

template <typename X>
[[nodiscard]] consteval auto clamp_batch_lane_count(int requested) -> int {
  auto const native = native_batch_lane_count<X>();
  auto const positive_request = requested > 0 ? requested : 1;
  return positive_request < native ? positive_request : native;
}

template <typename X> [[nodiscard]] consteval auto default_batch_lane_count() {
  using raw_type = std::remove_cvref_t<X>;
  auto const requested = [] {
    if constexpr (split_complex_like<raw_type>) {
      return default_batch_lane_count<typename raw_type::value_type>();
    } else if constexpr (std::same_as<raw_type, float>) {
      return 8;
    } else if constexpr (std::same_as<raw_type, double>) {
      return 4;
    } else {
      return 1;
    }
  }();
  return clamp_batch_lane_count<raw_type>(requested);
}

template <typename P, typename X>
  requires requires { typename selection_eval_result_t<P, X>; }
[[nodiscard]] consteval auto default_batch_lane_count_for() {
  return default_batch_lane_count<selection_eval_result_t<P, X>>();
}

template <typename P, typename Var, evaluation_intent Intent>
struct batch_selection_key : selection_key<P, Var, Intent> {
  using scalar_result_type = selection_eval_result_t<P, Var>;

  static constexpr auto coeff_bits = element_bits_for<scalar_result_type>();
  static constexpr auto var_bits = element_bits_for<scalar_result_type>();
};

template <algorithm_choice Choice, typename P, typename X, int LaneCount>
[[nodiscard]] consteval auto batch_strategy_conforms() -> bool {
  if constexpr (lane_count_for<X>() != 1 || !requires {
                  typename selection_eval_result_t<P, X>;
                }) {
    return false;
  } else if constexpr (LaneCount == 1) {
    // One batch element can itself produce several coefficient lanes.
    return strategy_conforms<Choice, P, X>();
  } else if constexpr (lane_count_for<selection_eval_result_t<P, X>>() != 1 ||
                       !batch_argument_available<X, LaneCount>) {
    return false;
  } else if constexpr (!requires {
                         typename selection_eval_result_t<
                             P, batch_argument_t<X, LaneCount>>;
                       }) {
    return false;
  } else {
    using argument_t = batch_argument_t<X, LaneCount>;
    if constexpr (lane_count_for<selection_eval_result_t<P, argument_t>>() !=
                  LaneCount) {
      return false;
    } else {
      return strategy_conforms<Choice, P, argument_t>();
    }
  }
}

struct batch_row_selection {
  using choice_type = batch_algorithm_choice;

  // A batch row supplies the lane count that will be validated below.
  static constexpr bool match_lanes = false;

  template <tuning_row Row, typename P, typename X>
  [[nodiscard]] static consteval auto try_row() -> std::optional<choice_type> {
    constexpr auto choice = algorithm_choice{Row.strategy, Row.stride};
    constexpr auto requested_lanes =
        Row.lanes > 0 ? Row.lanes : default_batch_lane_count_for<P, X>();
    constexpr auto lanes =
        clamp_batch_lane_count<selection_eval_result_t<P, X>>(requested_lanes);
    static_assert(lanes > 0, "batch tuning rows must use a positive lane count");
    if constexpr (batch_strategy_conforms<choice, P, X, lanes>())
      return choice_type{choice, lanes, Row.unroll};
    return std::nullopt;
  }
};

template <tuning_row... Rows> struct tuning_table {
private:
  static constexpr std::array<tuning_row, sizeof...(Rows)> rows{Rows...};

  // Scan metadata as values. Only a matching row instantiates an evaluator.
  template <typename Selection, typename Key, typename P, typename X,
            std::size_t Start = 0>
  [[nodiscard]] static consteval auto try_select()
      -> std::optional<typename Selection::choice_type> {
    constexpr auto match = std::find_if(
        rows.begin() + Start, rows.end(),
        [](auto const &row) { return row_matches<Key>(row, Selection::match_lanes); });
    if constexpr (match == rows.end()) {
      return std::nullopt;
    } else {
      constexpr auto choice = Selection::template try_row<*match, P, X>();
      if constexpr (choice.has_value())
        return choice;
      else
        return try_select<Selection, Key, P, X, match - rows.begin() + 1>();
    }
  }

public:
  template <typename Key, typename P, typename Var>
  [[nodiscard]] static consteval auto try_select_valid_choice()
      -> std::optional<algorithm_choice> {
    return try_select<scalar_row_selection, Key, P, Var>();
  }

  template <typename Key, typename P, typename X>
  [[nodiscard]] static consteval auto try_select_batch_choice()
      -> std::optional<batch_algorithm_choice> {
    return try_select<batch_row_selection, Key, P, X>();
  }
};

template <typename Table, typename Key, typename P, typename Var>
[[nodiscard]] consteval auto try_select_choice()
    -> std::optional<algorithm_choice> {
  constexpr auto tuned = Table::template try_select_valid_choice<Key, P, Var>();
  if constexpr (tuned.has_value()) {
    return tuned;
  } else {
    return try_select_native_choice<P, Var>();
  }
}

template <typename Table, typename Key, typename P, typename Var>
[[nodiscard]] consteval auto select_valid_choice() -> algorithm_choice {
  constexpr auto choice = try_select_choice<Table, Key, P, Var>();
  static_assert(choice.has_value(),
                "no tuned row or native subject strategy can evaluate this "
                "subject/key with the documented eval_result_t");
  return *choice;
}

template <typename Table, typename Key, typename P, typename Var>
[[nodiscard]] consteval auto select_valid() {
  return strategy_constant<select_valid_choice<Table, Key, P, Var>()>();
}

template <typename Table, typename Key, typename P, typename X>
[[nodiscard]] consteval auto try_select_batch_or_native_choice()
    -> std::optional<batch_algorithm_choice> {
  constexpr auto choice = Table::template try_select_batch_choice<Key, P, X>();
  if constexpr (choice.has_value()) {
    return choice;
  } else {
    constexpr auto fallback = try_select_choice<Table, Key, P, X>();
    if constexpr (!fallback.has_value()) {
      return std::nullopt;
    } else {
      constexpr auto fallback_lanes = default_batch_lane_count_for<P, X>();
      if constexpr (
          batch_strategy_conforms<*fallback, P, X, fallback_lanes>()) {
        return batch_algorithm_choice{*fallback, fallback_lanes,
                                      default_batch_unroll};
      } else if constexpr (batch_strategy_conforms<*fallback, P, X, 1>()) {
        return batch_algorithm_choice{*fallback, 1, default_batch_unroll};
      } else {
        return std::nullopt;
      }
    }
  }
}

template <typename Table, typename Key, typename P, typename X>
[[nodiscard]] consteval auto select_batch_choice() -> batch_algorithm_choice {
  constexpr auto choice =
      try_select_batch_or_native_choice<Table, Key, P, X>();
  static_assert(choice.has_value(),
                "no tuned row or native subject strategy can batch-evaluate "
                "this subject/key with the documented eval_result_t");
  return *choice;
}

[[nodiscard]] consteval auto floating_throughput_row(
    int element_bits, int first_degree, int last_degree,
    strategy_category strategy, int stride, int lanes, int unroll)
    -> tuning_row {
  return tuning_row{.coeff = value_category::floating_real,
                    .var = value_category::floating_real,
                    .storage = storage_category::any,
                    .intent = evaluation_intent::throughput,
                    .first_degree = first_degree,
                    .last_degree = last_degree,
                    .strategy = strategy,
                    .stride = stride,
                    .coeff_bits = element_bits,
                    .var_bits = element_bits,
                    .lanes = lanes,
                    .subject = subject_kind::ring_polynomial,
                    .unroll = unroll};
}

[[nodiscard]] consteval auto floating_latency_row(
    int first_degree, int last_degree, strategy_category strategy, int stride)
    -> tuning_row {
  return tuning_row{.coeff = value_category::floating_real,
                    .var = value_category::floating_real,
                    .storage = storage_category::any,
                    .intent = evaluation_intent::latency,
                    .first_degree = first_degree,
                    .last_degree = last_degree,
                    .strategy = strategy,
                    .stride = stride,
                    .coeff_bits = any_bits,
                    .var_bits = any_bits,
                    .lanes = any_lanes,
                    .subject = subject_kind::ring_polynomial};
}

[[nodiscard]] consteval auto complex_latency_row(
    int first_degree, int last_degree, strategy_category strategy, int stride)
    -> tuning_row {
  return tuning_row{.coeff = value_category::complex_floating,
                    .var = value_category::complex_floating,
                    .storage = storage_category::any,
                    .intent = evaluation_intent::latency,
                    .first_degree = first_degree,
                    .last_degree = last_degree,
                    .strategy = strategy,
                    .stride = stride,
                    .coeff_bits = any_bits,
                    .var_bits = any_bits,
                    .lanes = any_lanes,
                    .subject = subject_kind::ring_polynomial};
}


[[nodiscard]] consteval auto static_motzkin_row(
    evaluation_intent intent, int lanes) -> tuning_row {
  return tuning_row{.coeff = value_category::floating_real,
                    .var = value_category::floating_real,
                    .storage = storage_category::static_pack,
                    .intent = intent,
                    .first_degree = 4,
                    .last_degree = 5,
                    .strategy = strategy_category::motzkin,
                    .stride = 0,
                    .coeff_bits = any_bits,
                    .var_bits = any_bits,
                    .lanes = lanes,
                    .shape = coefficient_shape::motzkin_safe,
                    .subject = subject_kind::ring_polynomial};
}

[[nodiscard]] consteval auto floating_complex_row(
    evaluation_intent intent, int first_degree, int last_degree,
    strategy_category strategy, int lanes,
    int unroll = default_batch_unroll) -> tuning_row {
  return tuning_row{.coeff = value_category::floating_real,
                    .var = value_category::complex_floating,
                    .storage = storage_category::any,
                    .intent = intent,
                    .first_degree = first_degree,
                    .last_degree = last_degree,
                    .strategy = strategy,
                    .stride = 0,
                    .coeff_bits = any_bits,
                    .var_bits = any_bits,
                    .lanes = lanes,
                    .subject = subject_kind::ring_polynomial,
                    .unroll = unroll};
}

[[nodiscard]] consteval auto integral_complex_row(
    evaluation_intent intent, int first_degree, int last_degree,
    strategy_category strategy) -> tuning_row {
  auto row = floating_complex_row(intent, first_degree, last_degree, strategy,
                                   any_lanes);
  row.coeff = value_category::integral_real;
  return row;
}

// Small complex polynomials do too little work to amortize Knuth's norm-domain
// validation. Keep Horner through cubics for both scalar and batch selection.
using semantic_tuning_table = tuning_table<
    static_motzkin_row(evaluation_intent::latency, any_lanes),
    static_motzkin_row(evaluation_intent::throughput, any_lanes),
    floating_complex_row(evaluation_intent::latency, 0, 4,
                         strategy_category::horner, any_lanes),
    floating_complex_row(evaluation_intent::throughput, 0, 4,
                         strategy_category::horner, any_lanes),
    floating_complex_row(evaluation_intent::latency, 4, any_degree,
                         strategy_category::knuth, any_lanes),
    floating_complex_row(evaluation_intent::throughput, 4, any_degree,
                         strategy_category::knuth, any_lanes, 1),
    integral_complex_row(evaluation_intent::latency, 0, 4,
                         strategy_category::horner),
    integral_complex_row(evaluation_intent::throughput, 0, 4,
                         strategy_category::horner),
    integral_complex_row(evaluation_intent::latency, 4, any_degree,
                         strategy_category::knuth),
    integral_complex_row(evaluation_intent::throughput, 4, any_degree,
                         strategy_category::knuth)>;

template <typename First, typename Second> struct concatenate_tables;

template <tuning_row... FirstRows, tuning_row... SecondRows>
struct concatenate_tables<tuning_table<FirstRows...>, tuning_table<SecondRows...>>
    : tuning_table<FirstRows..., SecondRows...> {};

template <tuning_row... ProfileRows>
struct profile_table
    : concatenate_tables<semantic_tuning_table, tuning_table<ProfileRows...>> {
  using semantic_table = semantic_tuning_table;
  using measured_table = tuning_table<ProfileRows...>;
};

template <target::profile Profile> struct profile_tuning;

#include "polygnition/detail/profile_tuning.inc"
} // namespace polygnition::polynomial::detail
