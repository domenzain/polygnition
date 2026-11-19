#pragma once
#include "polygnition/poly.hpp"
#include <functional>
#include <memory>

namespace polygnition::polynomial {
namespace detail {
template <typename P>
using default_selection_argument_t =
    typename selection_subject_traits<std::remove_cvref_t<P>>::coefficient_type;

template <target::profile Profile, evaluation_intent Intent, typename P,
          typename Var>
concept selector_can_prepare_for =
    selectable_evaluation_arguments_for<algorithm::tuned_t<Profile>, P, Var> &&
    (selectable_algorithm_choice_available<Profile, Intent, P, Var>());

template <target::profile Profile, typename P, typename Var>
concept selector_can_prepare_batch_for =
    (value_shape_t<std::remove_cvref_t<Var>>::lane_count == 1) &&
    selectable_batch_argument<std::remove_cvref_t<P>,
                              std::remove_cvref_t<Var>> &&
    (selectable_batch_choice_available<Profile, std::remove_cvref_t<P>,
                                       std::remove_cvref_t<Var>>());

struct direct_prepared_plan_t {};

template <typename Plan, typename Evaluator, typename... Args>
  requires requires(Evaluator evaluator, Args &&...args) {
    evaluator(std::forward<Args>(args)...);
  } || (retained_batch_plan<Plan> &&
        requires(Plan plan, Evaluator evaluator, Args &&...args) {
             map_batch(plan, evaluator, std::forward<Args>(args)...);
           }) ||
           (!retained_batch_plan<Plan> &&
            requires(Evaluator evaluator, Args &&...args) {
             map_batch(evaluator, std::forward<Args>(args)...);
           })
[[nodiscard]] POLYGNITION_DETAIL_ALWAYS_INLINE constexpr decltype(auto)
invoke_prepared(Plan plan, Evaluator evaluator, Args &&...args) {
  if constexpr (requires { evaluator(std::forward<Args>(args)...); }) {
    return evaluator(std::forward<Args>(args)...);
  } else if constexpr (retained_batch_plan<Plan>) {
    return map_batch(plan, evaluator, std::forward<Args>(args)...);
  } else {
    return map_batch(evaluator, std::forward<Args>(args)...);
  }
}
} // namespace detail

// Binding and ownership are independent of preparation.  A bound evaluator
// retains a subject and follows the ordinary evaluate() customization path.
template <typename Algorithm, typename Subject> struct bound_t {
  using algorithm_type = Algorithm;
  using subject_type = Subject;

  [[no_unique_address]] Algorithm algorithm;
  [[no_unique_address]] Subject subject;

  template <typename... Args>
    requires evaluatable<Algorithm, Subject, Args...>
  [[nodiscard]] POLYGNITION_DETAIL_ALWAYS_INLINE constexpr decltype(auto)
  operator()(Args &&...args) const {
    return evaluate(algorithm, subject, std::forward<Args>(args)...);
  }
};

template <typename Algorithm, typename Subject>
bound_t(Algorithm, Subject) -> bound_t<Algorithm, Subject>;

// A prepared evaluator always retains the representation consumed by the
// scheme.  Scalar and batch calls therefore share one unary evaluator and
// never invoke scheme preparation again.
template <typename Algorithm, typename Representation,
          typename Plan = detail::direct_prepared_plan_t>
struct prepared_t {
  using algorithm_type = Algorithm;
  using representation_type = Representation;
  using plan_type = Plan;
  using evaluator_type =
      detail::prepared_evaluator<Algorithm,
                                 std::remove_reference_t<Representation>>;

  [[no_unique_address]] Algorithm algorithm;
  [[no_unique_address]] Representation representation;
  [[no_unique_address]] Plan plan{};

  template <typename... Args>
    requires requires(Plan retained_plan, evaluator_type evaluator,
                      Args &&...args) {
      detail::invoke_prepared(retained_plan, evaluator,
                              std::forward<Args>(args)...);
    }
  [[nodiscard]] POLYGNITION_DETAIL_ALWAYS_INLINE constexpr decltype(auto)
  operator()(Args &&...args) const {
    return detail::invoke_prepared(plan,
                                   evaluator_type{algorithm, representation},
                                   std::forward<Args>(args)...);
  }
};

template <typename Algorithm, typename Representation>
prepared_t(Algorithm, Representation) -> prepared_t<Algorithm, Representation>;

template <typename Algorithm, typename Representation, typename Plan>
prepared_t(Algorithm, Representation, Plan)
    -> prepared_t<Algorithm, Representation, Plan>;

namespace detail {
struct own_representation {
  template <typename T>
  [[nodiscard]] constexpr auto operator()(T &&value) const {
    return std::remove_cvref_t<T>{std::forward<T>(value)};
  }
};

struct borrow_representation {
  template <typename T>
  [[nodiscard]] constexpr decltype(auto) operator()(T &&value) const {
    if constexpr (std::is_lvalue_reference_v<T &&>) {
      return std::forward<T>(value);
    } else {
      return std::remove_cvref_t<T>{std::forward<T>(value)};
    }
  }
};

template <typename Plan, typename Storage, typename Algorithm, typename P>
  requires(!algorithm_selector<Algorithm>) &&
          ((has_evaluation_scheme<Algorithm> &&
            requires(Algorithm algorithm, P &&p) {
              scheme_prepare(algorithm, std::forward<P>(p));
            }) ||
           (!has_evaluation_scheme<Algorithm> &&
            executable_algorithm<Algorithm>))
[[nodiscard]] constexpr auto make_prepared(Algorithm algorithm, P &&p,
                                           Plan plan, Storage storage) {
  auto const capture = [&]<typename Rep>(Rep &&representation) {
    using stored_t = decltype(storage(std::forward<Rep>(representation)));
    return prepared_t<Algorithm, stored_t, Plan>{
        algorithm, storage(std::forward<Rep>(representation)), plan};
  };
  if constexpr (has_evaluation_scheme<Algorithm>) {
    return capture(scheme_prepare(algorithm, std::forward<P>(p)));
  } else {
    return capture(std::forward<P>(p));
  }
}
} // namespace detail

template <typename P> struct borrowed_t {
  P const *value;

  [[nodiscard]] constexpr auto get() const noexcept -> P const & {
    return *value;
  }
};

template <typename P>
[[nodiscard]] constexpr auto borrowed(P const &p) noexcept -> borrowed_t<P> {
  return borrowed_t<P>{std::addressof(p)};
}

template <typename P>
auto borrowed(P const &&) -> borrowed_t<P> = delete;

template <typename Algorithm, typename P>
  requires detail::algorithm_selector<Algorithm> ||
           detail::executable_algorithm<Algorithm>
[[nodiscard]] constexpr auto bind(Algorithm algorithm, P &&p) {
  using subject_t = std::remove_cvref_t<P>;
  return bound_t<Algorithm, subject_t>{algorithm, std::forward<P>(p)};
}

template <typename Algorithm, typename P>
  requires requires(Algorithm algorithm, P &&p) {
    detail::make_prepared(algorithm, std::forward<P>(p),
                          detail::direct_prepared_plan_t{},
                          detail::own_representation{});
  }
[[nodiscard]] constexpr auto prepare(Algorithm algorithm, P &&p) {
  return detail::make_prepared(algorithm, std::forward<P>(p),
                               detail::direct_prepared_plan_t{},
                               detail::own_representation{});
}

template <typename Algorithm, typename P>
  requires requires(Algorithm algorithm, P const &p) {
    detail::make_prepared(algorithm, p, detail::direct_prepared_plan_t{},
                          detail::borrow_representation{});
  }
[[nodiscard]] constexpr auto prepare(Algorithm algorithm, borrowed_t<P> p) {
  return detail::make_prepared(algorithm, p.get(),
                               detail::direct_prepared_plan_t{},
                               detail::borrow_representation{});
}

template <typename Algorithm, typename P>
  requires requires(Algorithm algorithm, P const &p) {
    detail::make_prepared(algorithm, p, detail::direct_prepared_plan_t{},
                          detail::borrow_representation{});
  }
[[nodiscard]] constexpr auto prepare(Algorithm algorithm,
                                     std::reference_wrapper<P> p) {
  return prepare(algorithm, borrowed(static_cast<P const &>(p.get())));
}

template <target::profile Profile, typename P, typename Var,
          evaluation_intent Intent>
  requires(Intent == evaluation_intent::latency) &&
          detail::selector_can_prepare_for<Profile, Intent, P, Var>
[[nodiscard]] constexpr auto prepare(algorithm::tuned_t<Profile>, P &&p,
                                     evaluation_context<Var, Intent>) {
  constexpr auto selected =
      detail::select_algorithm_for<Profile, Intent, P, Var>();
  return prepare(selected, std::forward<P>(p));
}

template <target::profile Profile, typename P, typename Var>
  requires detail::selector_can_prepare_batch_for<Profile, P, Var>
[[nodiscard]] constexpr auto
prepare(algorithm::tuned_t<Profile>, P &&p,
        evaluation_context<Var, evaluation_intent::throughput>) {
  using subject_t = std::remove_cvref_t<P>;
  using argument_t = std::remove_cvref_t<Var>;
  using plan_t = detail::selected_batch_t_for<Profile, subject_t, argument_t>;
  using algorithm_t = typename plan_t::algorithm_type;
  return detail::make_prepared(algorithm_t{}, std::forward<P>(p), plan_t{},
                               detail::own_representation{});
}

template <target::profile Profile, typename P>
  requires requires {
    typename detail::default_selection_argument_t<P>;
  } && detail::selector_can_prepare_for<Profile, evaluation_intent::latency, P,
                                        detail::default_selection_argument_t<P>>
[[nodiscard]] constexpr auto prepare(algorithm::tuned_t<Profile>, P &&p) {
  using argument_t = detail::default_selection_argument_t<P>;
  return prepare(tuned<Profile>, std::forward<P>(p),
                 evaluation_context<argument_t, evaluation_intent::latency>{});
}

template <typename Algorithm, typename P>
  requires std::is_lvalue_reference_v<P &&> &&
           (detail::algorithm_selector<Algorithm> ||
            detail::executable_algorithm<Algorithm>)
[[nodiscard]] constexpr auto borrow(Algorithm algorithm, P &&p) noexcept {
  using subject_t = std::remove_reference_t<P> const &;
  return bound_t<Algorithm, subject_t>{algorithm, p};
}

template <target::profile Profile, typename Algorithm, typename Representation,
          typename Plan, typename X>
  requires requires(Algorithm algorithm, Representation const &representation,
                    X const &xmax) {
    detail::scheme_error_bound(algorithm, representation, xmax);
  } || requires(Algorithm algorithm, Representation const &representation,
                X const &xmax) { error_bound(algorithm, representation, xmax); }
[[nodiscard]] constexpr auto
tag_invoke(error_bound_t, algorithm::tuned_t<Profile>,
           prepared_t<Algorithm, Representation, Plan> const &prepared,
           X const &xmax) {
  if constexpr (requires {
                  detail::scheme_error_bound(
                      prepared.algorithm, prepared.representation, xmax);
                }) {
    return detail::scheme_error_bound(prepared.algorithm,
                                      prepared.representation, xmax);
  } else {
    return error_bound(prepared.algorithm, prepared.representation, xmax);
  }
}
} // namespace polygnition::polynomial
