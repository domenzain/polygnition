#pragma once
#include "polygnition/poly.hpp"

namespace polygnition::polynomial {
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

template <typename Algorithm, typename P>
  requires detail::algorithm_selector<Algorithm> ||
           detail::executable_algorithm<Algorithm>
[[nodiscard]] constexpr auto bind(Algorithm algorithm, P &&p) {
  using subject_t = std::remove_cvref_t<P>;
  return bound_t<Algorithm, subject_t>{algorithm, std::forward<P>(p)};
}

template <typename Algorithm, typename P>
  requires std::is_lvalue_reference_v<P &&> &&
           (detail::algorithm_selector<Algorithm> ||
            detail::executable_algorithm<Algorithm>)
[[nodiscard]] constexpr auto borrow(Algorithm algorithm, P &&p) noexcept {
  using subject_t = std::remove_reference_t<P> const &;
  return bound_t<Algorithm, subject_t>{algorithm, p};
}

} // namespace polygnition::polynomial
