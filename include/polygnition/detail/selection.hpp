#pragma once
#include "polygnition/detail/motzkin.hpp"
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
    // An overflowing constant expression rejects this optimization; it must
    // not make an otherwise evaluable polynomial ill-formed.
    if constexpr (requires { typename std::bool_constant<safe()>; }) {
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
  } else if constexpr (Strategy == strategy_category::dorn) {
    return dorn<Stride>;
  } else {
    static_assert(Strategy == strategy_category::horner,
                  "unknown polynomial evaluation strategy");
  }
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


// Known representations have an evaluator of their own. Dense coefficients
// also permit two cheaper forms whose validity can be decided from the type.
template <typename P, typename X>
[[nodiscard]] consteval auto semantic_choice() -> std::optional<algorithm_choice> {
  using subject = std::remove_cvref_t<P>;
  using identity = polynomial_subject_traits_t<subject>;
  constexpr auto native = identity::native_strategy;
  if constexpr (coefficient_polynomial_subject<subject> &&
                identity::kind == subject_kind::ring_polynomial) {
    constexpr auto coeff = value_category_for<typename identity::coefficient_type>();
    constexpr auto point = value_category_for<X>();
    constexpr auto quartic = algorithm_choice{strategy_category::motzkin, 0};
    constexpr auto complex_point = algorithm_choice{strategy_category::knuth, 0};
    if constexpr (point == value_category::floating_real &&
                  motzkin_polynomial_is_safe<subject>()) {
      if constexpr (strategy_conforms<quartic, subject, X>())
        return quartic;
    }
    if constexpr (point == value_category::complex_floating &&
                  (coeff == value_category::floating_real ||
                   coeff == value_category::integral_real) &&
                  selection_degree_for<subject>() >= 4) {
      if constexpr (strategy_conforms<complex_point, subject, X>())
        return complex_point;
    }
  }
  if constexpr (strategy_conforms<native, subject, X>())
    return native;
  return std::nullopt;
}
} // namespace polygnition::polynomial::detail
