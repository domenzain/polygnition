#pragma once
#include "polygnition/detail/motzkin.hpp"
#include "polygnition/target.hpp"
#include "polygnition/util.hpp"
#include <algorithm>
#include <array>
#include <complex>
#include <concepts>
#include <cstddef>
#include <initializer_list>
#include <limits>
#include <ranges>
#include <tuple>
#include <type_traits>
#include <utility>

namespace polygnition::polynomial {
template <typename Bound, typename T>
[[nodiscard]] constexpr auto magnitude_bound(T const &value) -> Bound {
  return detail::magnitude_bound<Bound>(value);
}

namespace algorithm {
struct horner_t {};
struct knuth_t {};
struct knuth_unit_circle_t {};
struct motzkin_t {};
struct multivariate_horner_t {};
struct estrin_t {};
struct compensated_t {};
struct knuth_eve_t {};

template <target::profile Profile> struct tuned_t {
  static constexpr auto profile = Profile;
};

template <int K> struct dorn_t {
  static_assert(K > 1, "Dorn decomposition needs at least two residue classes");
  static constexpr int stride = K;
};
} // namespace algorithm

inline constexpr algorithm::horner_t horner{};
inline constexpr algorithm::knuth_t knuth{};
inline constexpr algorithm::knuth_unit_circle_t knuth_unit_circle{};
inline constexpr algorithm::motzkin_t motzkin{};
inline constexpr algorithm::multivariate_horner_t multivariate_horner{};
inline constexpr algorithm::estrin_t estrin{};
inline constexpr algorithm::compensated_t compensated{};
inline constexpr algorithm::knuth_eve_t knuth_eve{};

// Public selection intent used by tuned evaluation and selection-aware
// preparation.  The detail tables consume the same enum; exposing it keeps the
// latency/throughput choice a user-visible policy rather than an implementation
// guess hidden behind SIMD-ness.
enum class evaluation_intent : unsigned {
  latency,
  throughput,
};

template <int K> inline constexpr algorithm::dorn_t<K> dorn{};
template <target::profile Profile> inline constexpr algorithm::tuned_t<Profile> tuned{};
inline constexpr auto automatic = tuned<target::configured>;

template <typename T> struct polynomial_subject_traits;
template <typename T>
using polynomial_subject_traits_t = polynomial_subject_traits<std::remove_cvref_t<T>>;

template <typename Return> struct coefficient_lift_traits { static constexpr bool custom = false; };
namespace detail {
template <typename Coeff, typename Var, typename = void>
struct coefficient_embedding_impl;
template <typename Algorithm> struct evaluation_scheme_impl {};
} // namespace detail

// Choose the constant used to start evaluation in the argument's algebra.
// The evaluation operations determine the subsequent accumulator types.
template <typename Coeff, typename Var>
struct coefficient_embedding_traits
    : detail::coefficient_embedding_impl<Coeff, Var> {};

template <typename Algorithm>
struct evaluation_scheme : detail::evaluation_scheme_impl<std::remove_cvref_t<Algorithm>> {};
template <typename Like, typename Scalar> struct rebind_value_storage_like { using type = Scalar; };
namespace detail {
[[nodiscard]] constexpr auto coefficient_storage_index(
    int polynomial_degree, int coefficient_degree) noexcept -> std::size_t {
  return static_cast<std::size_t>(polynomial_degree - coefficient_degree);
}

template <typename... T>
concept common_with_all = requires {
  typename std::common_type_t<std::remove_cvref_t<T>...>;
};

template <typename... T>
  requires common_with_all<T...>
using common_with_all_t = std::common_type_t<std::remove_cvref_t<T>...>;

} // namespace detail

struct evaluate_t {
  template <typename P, typename... Vars>
    requires requires(evaluate_t const &self, P const &p, Vars &&...vars) {
      polygnition::tag_invoke(self, tuned<target::configured>, p,
                              std::forward<Vars>(vars)...);
    }
  [[nodiscard]] POLYGNITION_DETAIL_ALWAYS_INLINE constexpr auto
  operator()(P const &p, Vars &&...vars) const {
    return polygnition::tag_invoke(*this, tuned<target::configured>, p,
                                   std::forward<Vars>(vars)...);
  }

  template <typename Algorithm, typename P, typename... Vars>
    requires requires(evaluate_t const &self, Algorithm algorithm, P const &p,
                      Vars &&...vars) {
      polygnition::tag_invoke(self, algorithm, p, std::forward<Vars>(vars)...);
    }
  [[nodiscard]] POLYGNITION_DETAIL_ALWAYS_INLINE constexpr auto
  operator()(Algorithm algorithm, P const &p, Vars &&...vars) const {
    return polygnition::tag_invoke(*this, algorithm, p,
                                   std::forward<Vars>(vars)...);
  }
};

inline constexpr evaluate_t evaluate{};

template <typename Algorithm, typename Subject, typename... Vars>
concept evaluatable = requires(Algorithm algorithm, Subject const &subject,
                               Vars &&...vars) {
  evaluate(algorithm, subject, std::forward<Vars>(vars)...);
};

template <typename Subject, typename... Vars>
concept automatically_evaluatable = requires(Subject const &subject,
                                             Vars &&...vars) {
  evaluate(subject, std::forward<Vars>(vars)...);
};

struct error_bound_t {
  template <typename P, typename... Bounds>
    requires requires(error_bound_t const &self, P const &p,
                      Bounds &&...bounds) {
      polygnition::tag_invoke(self, tuned<target::configured>, p,
                              std::forward<Bounds>(bounds)...);
    }
  [[nodiscard]] constexpr auto operator()(P const &p,
                                          Bounds &&...bounds) const {
    return polygnition::tag_invoke(*this, tuned<target::configured>, p,
                                   std::forward<Bounds>(bounds)...);
  }

  template <typename Algorithm, typename P, typename... Bounds>
    requires requires(error_bound_t const &self, Algorithm algorithm, P const &p,
                      Bounds &&...bounds) {
      polygnition::tag_invoke(self, algorithm, p,
                              std::forward<Bounds>(bounds)...);
    }
  [[nodiscard]] constexpr auto operator()(Algorithm algorithm, P const &p,
                                          Bounds &&...bounds) const {
    return polygnition::tag_invoke(*this, algorithm, p,
                                   std::forward<Bounds>(bounds)...);
  }
};

inline constexpr error_bound_t error_bound{};

// A distinct empty base per tag preserves dense layout for nested polynomials.
// The explicit object parameter supplies the actual evaluation subject.
template <typename Tag> struct evaluatable_interface {
  template <target::profile Profile = target::configured, typename Self,
            typename... Vars>
    requires evaluatable<algorithm::tuned_t<Profile>, std::remove_cvref_t<Self>,
                         Vars...>
  [[nodiscard]] POLYGNITION_DETAIL_ALWAYS_INLINE constexpr auto
  operator()(this Self const &self, Vars &&...x) {
    return evaluate(tuned<Profile>, self, std::forward<Vars>(x)...);
  }
};

// cₙxⁿ + cₙ₋₁xⁿ⁻¹ + … + c₀x⁰, stored as [cₙ, …, c₀].
template <typename T, int N>
  requires(N >= 0)
struct polynomial_t : std::array<T, static_cast<std::size_t>(N + 1)>,
                      evaluatable_interface<polynomial_t<T, N>> {
  using value_type = T;
  static constexpr int degree = N;

  template <int Degree>
  [[nodiscard]] constexpr auto coeff() noexcept -> T & {
    static_assert(Degree >= 0, "coefficient degree must be non-negative");
    static_assert(Degree <= N, "coefficient degree exceeds polynomial degree");
    return (*this)[detail::coefficient_storage_index(N, Degree)];
  }

  template <int Degree>
  [[nodiscard]] constexpr auto coeff() const noexcept -> T {
    static_assert(Degree >= 0, "coefficient degree must be non-negative");
    static_assert(Degree <= N, "coefficient degree exceeds polynomial degree");
    return (*this)[detail::coefficient_storage_index(N, Degree)];
  }

  [[nodiscard]] constexpr auto coeff(int const degree_index) const noexcept -> T {
    if (degree_index < 0 || degree_index > N) {
      return T{};
    }
    return (*this)[detail::coefficient_storage_index(N, degree_index)];
  }
};

template <polynomial_t P>
struct static_poly : evaluatable_interface<static_poly<P>> {
  using polynomial_type = std::remove_cvref_t<decltype(P)>;
  using value_type = typename polynomial_type::value_type;
  static constexpr int degree = polynomial_type::degree;
  static inline constexpr polynomial_type value = P;

  template <int Degree>
  [[nodiscard]] constexpr auto coeff() const noexcept -> value_type {
    return value.template coeff<Degree>();
  }

  [[nodiscard]] constexpr auto coeff(int const degree_index) const noexcept
      -> value_type {
    return value.coeff(degree_index);
  }

  [[nodiscard]] constexpr auto operator[](std::size_t i) const noexcept
      -> value_type {
    return value[i];
  }

  [[nodiscard]] static constexpr auto size() noexcept -> std::size_t {
    return static_cast<std::size_t>(degree + 1);
  }

  [[nodiscard]] static constexpr auto empty() noexcept -> bool { return false; }

  [[nodiscard]] constexpr auto begin() const noexcept { return value.begin(); }
  [[nodiscard]] constexpr auto end() const noexcept { return value.end(); }
  [[nodiscard]] constexpr auto cbegin() const noexcept { return value.cbegin(); }
  [[nodiscard]] constexpr auto cend() const noexcept { return value.cend(); }
};

// User-facing compile-time constants are ordinary static degree-0 polynomials,
// so compile-time constants and ordinary polynomials stay in the same operator
// algebra with the same ADL behavior.
template <auto V>
inline constexpr auto constant = static_poly<
    polynomial_t<std::remove_cvref_t<decltype(V)>, 0>{
        static_cast<std::remove_cvref_t<decltype(V)>>(V)}>{};

template <typename T, int N>
[[nodiscard]] constexpr auto degree(polynomial_t<T, N> const &) noexcept -> int {
  return N;
}

template <polynomial_t P>
[[nodiscard]] constexpr auto degree(static_poly<P> const &) noexcept -> int {
  return static_poly<P>::degree;
}

namespace detail {
enum class storage_category : unsigned {
  any,
  runtime,
  static_pack,
};

enum class subject_kind : unsigned {
  any,
  ring_polynomial,
  graded_series,
  preprocessed_evaluatable,
};

enum class strategy_category : unsigned {
  horner,
  knuth,
  motzkin,
  multivariate_horner,
  estrin,
  compensated,
  knuth_eve,
  dorn,
};

struct algorithm_choice {
  strategy_category strategy{};
  int stride{};

  friend constexpr auto operator==(algorithm_choice, algorithm_choice)
      -> bool = default;
};

struct extend_grading {
  static constexpr int priority = 0;
};

template <int Order> struct truncate_grading {
  static_assert(Order >= 0, "truncated grading order must be non-negative");
  static constexpr int priority = 1;
  static constexpr int order = Order;
};

template <typename Grading>
concept truncating_grading = requires {
  { Grading::order } -> std::convertible_to<int>;
};

template <typename Coefficient, int Degree, storage_category Storage,
          subject_kind Kind = subject_kind::ring_polynomial>
struct polynomial_subject_defaults {
  using coefficient_type = Coefficient;

  static constexpr int degree = Degree;
  static constexpr auto storage = Storage;
  template <typename R, int D> using rebind = polynomial_t<R, D>;
  using grading = extend_grading;

  static constexpr auto kind = Kind;
  static constexpr auto native_strategy =
      algorithm_choice{strategy_category::horner, 0};
};

} // namespace detail

using detail::algorithm_choice, detail::extend_grading,
    detail::polynomial_subject_defaults, detail::storage_category,
    detail::strategy_category, detail::subject_kind, detail::truncate_grading;

template <typename T, int N>
struct polynomial_subject_traits<polynomial_t<T, N>>
    : polynomial_subject_defaults<T, N, storage_category::runtime> {};

template <polynomial_t P>
struct polynomial_subject_traits<static_poly<P>>
    : polynomial_subject_defaults<typename static_poly<P>::value_type,
                                  static_poly<P>::degree,
                                  storage_category::static_pack> {
  [[nodiscard]] static consteval auto static_polynomial() { return P; }
};

namespace detail {
template <typename T>
using polynomial_subject_traits = ::polygnition::polynomial::polynomial_subject_traits<T>;

template <typename T>
using polynomial_subject_traits_t = ::polygnition::polynomial::polynomial_subject_traits_t<T>;

template <typename T>
concept polynomial_subject = requires {
  typename polynomial_subject_traits_t<T>::coefficient_type;
  typename polynomial_subject_traits_t<T>::grading;
  typename polynomial_subject_traits_t<T>::template rebind<
      typename polynomial_subject_traits_t<T>::coefficient_type,
      polynomial_subject_traits_t<T>::degree>;
  { polynomial_subject_traits_t<T>::degree } ->
      std::convertible_to<int>;
  { polynomial_subject_traits_t<T>::storage } ->
      std::convertible_to<storage_category>;
  { polynomial_subject_traits_t<T>::kind } -> std::convertible_to<subject_kind>;
};

template <typename T>
concept coefficient_polynomial_subject =
    polynomial_subject<T> &&
    polynomial_subject_traits_t<T>::kind !=
        subject_kind::preprocessed_evaluatable &&
    polynomial_subject_traits_t<T>::degree >= 0 &&
    std::ranges::random_access_range<std::remove_cvref_t<T> const> &&
    std::ranges::sized_range<std::remove_cvref_t<T> const> &&
    std::same_as<
        std::ranges::range_value_t<std::remove_cvref_t<T> const>,
        typename polynomial_subject_traits_t<T>::coefficient_type> &&
    std::same_as<std::remove_cvref_t<std::ranges::range_reference_t<
                     std::remove_cvref_t<T> const>>,
                 typename polynomial_subject_traits_t<T>::coefficient_type> &&
    requires(std::remove_cvref_t<T> const &p, std::size_t storage_index,
             int coefficient_degree) {
      p[storage_index];
      p.coeff(coefficient_degree);
      requires std::same_as<
          std::remove_cvref_t<decltype(p[storage_index])>,
          typename polynomial_subject_traits_t<T>::coefficient_type>;
      requires std::same_as<
          std::remove_cvref_t<decltype(p.coeff(coefficient_degree))>,
          typename polynomial_subject_traits_t<T>::coefficient_type>;
    };

template <typename T>
concept static_polynomial_subject =
    coefficient_polynomial_subject<T> &&
    polynomial_subject_traits_t<T>::storage ==
        storage_category::static_pack;

template <typename T>
  requires static_polynomial_subject<std::remove_cvref_t<T>>
[[nodiscard]] consteval auto static_operand_polynomial() {
  return polynomial_subject_traits_t<T>::static_polynomial();
}

template <typename T> struct materialized_value {
  using type = T;
};
template <polynomial_t P> struct materialized_value<static_poly<P>> {
  using type = typename static_poly<P>::polynomial_type;
};
template <typename T>
using materialized_value_t =
    typename materialized_value<std::remove_cvref_t<T>>::type;

template <typename T> struct dense_polynomial_value : std::false_type {};
template <typename T, int N>
struct dense_polynomial_value<polynomial_t<T, N>> : std::true_type {};

template <typename T>
inline constexpr bool dense_polynomial_value_v =
    dense_polynomial_value<std::remove_cvref_t<T>>::value;

template <typename T> struct pair_of_dense_polynomial_values : std::false_type {};
template <typename First, typename Second>
struct pair_of_dense_polynomial_values<std::pair<First, Second>>
    : std::bool_constant<dense_polynomial_value_v<First> &&
                         dense_polynomial_value_v<Second>> {};

template <typename T>
inline constexpr bool pair_of_dense_polynomial_values_v =
    pair_of_dense_polynomial_values<std::remove_cvref_t<T>>::value;

// Route dense-polynomial algebra kernels through this to propagate static_poly.
template <auto Kernel, typename... Ops>
[[nodiscard]] constexpr auto constexpr_lifted(Ops const &...ops) {
  if constexpr ((static_polynomial_subject<std::remove_cvref_t<Ops>> && ...)) {
    constexpr auto result = Kernel(static_operand_polynomial<Ops>()...);
    using result_type = std::remove_cvref_t<decltype(result)>;
    if constexpr (dense_polynomial_value_v<result_type>) {
      return static_poly<result>{};
    } else if constexpr (pair_of_dense_polynomial_values_v<result_type>) {
      return std::pair{static_poly<result.first>{},
                       static_poly<result.second>{}};
    } else {
      return result;
    }
  } else {
    return Kernel(ops...);
  }
}

template <typename T>
concept graded_polynomial_operand = coefficient_polynomial_subject<T>;

template <typename T>
concept selectable_univariate_subject =
    polynomial_subject<T> && requires {
      { polynomial_subject_traits_t<T>::native_strategy } ->
          std::convertible_to<algorithm_choice>;
    };

template <typename P>
using polynomial_coefficient_t =
    typename polynomial_subject_traits_t<P>::coefficient_type;

template <typename Coefficients>
[[nodiscard]] constexpr auto
effective_degree_from_coefficients(Coefficients const &coefficients,
                                   int static_degree) noexcept -> int {
  auto const zero = []<typename T>(T const &value)
      noexcept(noexcept(value == T{})) { return value == T{}; };
  auto const first_nonzero = std::ranges::find_if_not(coefficients, zero);
  return static_degree -
         static_cast<int>(first_nonzero - std::ranges::begin(coefficients));
}

template <polynomial_t P>
[[nodiscard]] consteval auto static_polynomial_effective_degree() -> int {
  using source_type = std::remove_cvref_t<decltype(P)>;
  return effective_degree_from_coefficients(P, source_type::degree);
}

[[nodiscard]] consteval auto representable_degree(int degree) -> int {
  return degree < 0 ? 0 : degree;
}
template <typename P>
[[nodiscard]] consteval auto motzkin_polynomial_is_preprocessable() -> bool {
  using polynomial_type = std::remove_cvref_t<P>;
  if constexpr (!coefficient_polynomial_subject<polynomial_type>) {
    return false;
  } else {
    using traits = polynomial_subject_traits_t<polynomial_type>;
    if constexpr (traits::degree != 4 ||
                  !std::floating_point<typename traits::coefficient_type>) {
      return false;
    } else if constexpr (static_polynomial_subject<polynomial_type>) {
      using coeff_type = typename traits::coefficient_type;
      return static_operand_polynomial<polynomial_type>()[0] != coeff_type{};
    } else {
      return true;
    }
  }
}

template <typename P>
inline constexpr bool motzkin_polynomial_is_preprocessable_v =
    motzkin_polynomial_is_preprocessable<P>();

template <typename T>
concept algorithm_selector = requires {
  std::remove_cvref_t<T>::profile;
};

template <typename T>
concept executable_algorithm = !algorithm_selector<T>;
template <typename> struct is_lanes : std::false_type {};
template <typename T, std::size_t W>
struct is_lanes<lanes<T, W>> : std::true_type {};
template <typename T>
inline constexpr bool is_lanes_v = is_lanes<std::remove_cvref_t<T>>::value;

enum class complex_structure : unsigned {
  real,
  std_complex,
  split_complex,
};

template <typename T> struct value_shape {
  using type = std::remove_cvref_t<T>;
  using scalar_type = scalar_value_type_t<type>;
  static constexpr auto lane_count = std::size_t{1};
  static constexpr auto complex = complex_structure::real;
};

template <typename T, std::size_t W> struct value_shape<lanes<T, W>> {
  using type = lanes<T, W>;
  using scalar_type = T;
  static constexpr auto lane_count = W;
  static constexpr auto complex = complex_structure::real;
};

template <simd_like T>
  requires(!is_lanes_v<T>)
struct value_shape<T> {
  using type = std::remove_cvref_t<T>;
  using scalar_type = typename type::value_type;
  static constexpr auto lane_count = type::size();
  static constexpr auto complex = complex_structure::real;
};

template <typename T> struct value_shape<std::complex<T>> {
  using type = std::complex<T>;
  using scalar_type = T;
  static constexpr auto lane_count = std::size_t{1};
  static constexpr auto complex = complex_structure::std_complex;
};

template <typename T> struct value_shape<split_complex<T>> {
  using type = split_complex<T>;
  using component_shape = value_shape<std::remove_cvref_t<T>>;
  using scalar_type = typename component_shape::scalar_type;
  static constexpr auto lane_count = component_shape::lane_count;
  static constexpr auto complex = complex_structure::split_complex;
};

template <typename T, int N>
struct value_shape<polynomial_t<T, N>> : value_shape<T> {};

template <polynomial_t P>
struct value_shape<static_poly<P>> : value_shape<typename static_poly<P>::value_type> {};

template <typename T>
using value_shape_t = value_shape<std::remove_cvref_t<T>>;

template <typename T>
using scalar_component_t = typename value_shape_t<T>::scalar_type;

template <typename T, bool = coefficient_polynomial_subject<
                          std::remove_cvref_t<T>>>
struct error_scalar {
  using type = scalar_component_t<T>;
};

template <typename T>
struct error_scalar<T, true> {
  using type = typename error_scalar<polynomial_coefficient_t<T>>::type;
};

template <typename T>
using error_scalar_t = typename error_scalar<std::remove_cvref_t<T>>::type;

// Error envelopes join scalar bounds, not coefficient domains.
template <typename... T>
  requires common_with_all<double, error_scalar_t<T>...>
using bound_scalar_join_t = common_with_all_t<double, error_scalar_t<T>...>;

template <typename T>
concept lattice_value = arithmetic<T> || simd_like<T> || complex<T> ||
                        split_complex_like<T>;

template <typename T> struct value_component_storage {
  using type = std::remove_cvref_t<T>;
};

template <typename T> struct value_component_storage<std::complex<T>> {
  using type = T;
};

template <typename T> struct value_component_storage<split_complex<T>> {
  using type = std::remove_cvref_t<T>;
};

template <typename T>
using value_component_storage_t =
    typename value_component_storage<std::remove_cvref_t<T>>::type;

} // namespace detail

template <typename Old, std::size_t W, typename Scalar>
struct rebind_value_storage_like<lanes<Old, W>, Scalar> {
  using type = lanes<Scalar, W>;
};

template <simd_like Like, typename Scalar>
  requires(!detail::is_lanes_v<Like>)
struct rebind_value_storage_like<Like, Scalar> {
  // User SIMD wrappers are not structurally rebindable unless they opt into a
  // dedicated specialization.  Preserve the wrapper instead of collapsing the
  // joined shape to a scalar; that keeps previously-supported custom SIMD
  // variables evaluable even when coefficients promote the scalar type.
  using type = std::remove_cvref_t<Like>;
};

namespace detail {
template <typename Like, typename Scalar>
using rebind_value_storage_like =
    ::polygnition::polynomial::rebind_value_storage_like<Like, Scalar>;

template <typename Like, typename Scalar>
using rebind_value_storage_like_t = typename ::polygnition::polynomial::
    rebind_value_storage_like<std::remove_cvref_t<Like>, Scalar>::type;

template <complex_structure A, complex_structure B, std::size_t LaneCount>
[[nodiscard]] consteval auto join_complex_structure() -> complex_structure {
  if constexpr (A == complex_structure::split_complex ||
                B == complex_structure::split_complex) {
    return complex_structure::split_complex;
  } else if constexpr (A == complex_structure::std_complex ||
                       B == complex_structure::std_complex) {
    // std::complex remains the scalar boundary representation. Once a joined
    // shape needs lanes, the compute representation is canonical split-complex
    // SoA so lanes can be transported structurally.
    if constexpr (LaneCount > 1) {
      return complex_structure::split_complex;
    } else {
      return complex_structure::std_complex;
    }
  } else {
    return complex_structure::real;
  }
}

template <typename A, typename B, typename = void> struct joined_value_shape {};

template <typename A, typename B>
  requires lattice_value<A> && lattice_value<B> &&
           common_with_all<scalar_component_t<A>, scalar_component_t<B>>
struct joined_value_shape<A, B, void> {
  using a_shape = value_shape_t<A>;
  using b_shape = value_shape_t<B>;
  using scalar_type = common_with_all_t<typename a_shape::scalar_type,
                                        typename b_shape::scalar_type>;
  static constexpr auto lane_count = a_shape::lane_count > b_shape::lane_count
                                         ? a_shape::lane_count
                                         : b_shape::lane_count;
  static constexpr auto complex = join_complex_structure<a_shape::complex,
                                                         b_shape::complex,
                                                         lane_count>();
  // Equal lane counts deliberately keep the coefficient-side wrapper.  That
  // preserves an explicit compute storage choice from the coefficient shape;
  // callers that need a different mixed-SIMD tie-break can specialize the
  // rebinding traits above.
  using lane_source = std::conditional_t<
      (a_shape::lane_count >= b_shape::lane_count), value_component_storage_t<A>,
      value_component_storage_t<B>>;
  using type = joined_value_shape<A, B, void>;
};

template <typename A, typename B>
using joined_value_shape_t = typename joined_value_shape<
    std::remove_cvref_t<A>, std::remove_cvref_t<B>>::type;

template <typename Scalar, std::size_t LaneCount>
struct lane_count_storage {
  using type = lanes<Scalar, LaneCount>;
};

template <typename Scalar>
struct lane_count_storage<Scalar, 1> {
  using type = Scalar;
};

template <typename Scalar, std::size_t LaneCount>
using lane_count_storage_t =
    typename lane_count_storage<Scalar, LaneCount>::type;

template <complex_structure Structure, typename Scalar, std::size_t LaneCount,
          typename LaneSource = void>
struct compose_value_shape {
  using type = std::conditional_t<
      std::same_as<LaneSource, void>,
      lane_count_storage_t<Scalar, LaneCount>,
      rebind_value_storage_like_t<LaneSource, Scalar>>;
};

template <complex_structure Structure, std::size_t LaneCount>
concept composable_value_shape =
    Structure != complex_structure::std_complex || LaneCount == 1;

template <typename X, std::size_t LaneCount>
concept lane_composable =
    lattice_value<X> &&
    composable_value_shape<value_shape_t<X>::complex, LaneCount>;

template <typename Scalar, std::size_t LaneCount, typename LaneSource>
  requires(LaneCount == 1)
struct compose_value_shape<complex_structure::std_complex, Scalar, LaneCount,
                           LaneSource> {
  using type = std::complex<Scalar>;
};

template <typename Scalar, std::size_t LaneCount, typename LaneSource>
struct compose_value_shape<complex_structure::split_complex, Scalar, LaneCount,
                           LaneSource> {
  using component = std::conditional_t<
      std::same_as<LaneSource, void>,
      lane_count_storage_t<Scalar, LaneCount>,
      rebind_value_storage_like_t<LaneSource, Scalar>>;
  using type = split_complex<component>;
};

template <complex_structure Structure, typename Scalar, std::size_t LaneCount,
          typename LaneSource = void>
using compose_value_shape_t =
    typename compose_value_shape<Structure, Scalar, LaneCount, LaneSource>::type;

template <typename Coeff, typename Var, typename>
struct coefficient_embedding_impl {};

template <typename Coeff, typename Var>
  requires(!coefficient_polynomial_subject<Var>) &&
          requires { typename joined_value_shape_t<Coeff, Var>; } &&
          composable_value_shape<joined_value_shape_t<Coeff, Var>::complex,
                                 joined_value_shape_t<Coeff, Var>::lane_count>
struct coefficient_embedding_impl<Coeff, Var, void> {
  using joined_shape = joined_value_shape_t<Coeff, Var>;
  using type = compose_value_shape_t<joined_shape::complex,
                                     typename joined_shape::scalar_type,
                                     joined_shape::lane_count,
                                     typename joined_shape::lane_source>;
};

template <typename Coeff, typename Var>
  requires(!coefficient_polynomial_subject<Var>) &&
          (!requires { typename joined_value_shape_t<Coeff, Var>; }) &&
          requires { std::declval<Coeff>() * std::declval<Var>(); }
struct coefficient_embedding_impl<Coeff, Var, void> {
  using type = decltype(std::declval<Coeff>() * std::declval<Var>());
};

template <typename A, typename B>
[[nodiscard]] consteval auto coefficient_lattice_joinable() -> bool {
  if constexpr (lattice_value<A> && lattice_value<B> &&
                requires { typename joined_value_shape_t<A, B>; }) {
    using joined_shape = joined_value_shape_t<A, B>;
    return composable_value_shape<joined_shape::complex,
                                  joined_shape::lane_count>;
  } else {
    return false;
  }
}

template <typename A, typename B, typename = void> struct coefficient_join {};

template <typename A, typename B>
  requires(coefficient_lattice_joinable<A, B>())
struct coefficient_join<A, B, void> {
  using joined_shape = joined_value_shape_t<A, B>;
  using type = compose_value_shape_t<joined_shape::complex,
                                     typename joined_shape::scalar_type,
                                     joined_shape::lane_count,
                                     typename joined_shape::lane_source>;
};

template <typename A, typename B>
  requires(!coefficient_lattice_joinable<A, B>() && common_with_all<A, B>)
struct coefficient_join<A, B, void> {
  using type = common_with_all_t<A, B>;
};

template <typename A, typename B>
using coefficient_join_t = typename coefficient_join<
    std::remove_cvref_t<A>, std::remove_cvref_t<B>>::type;

template <typename... T> struct coefficient_join_all {};

template <typename T> struct coefficient_join_all<T> {
  using type = std::remove_cvref_t<T>;
};

template <typename A, typename B, typename... Rest>
  requires requires {
    typename coefficient_join_all<coefficient_join_t<A, B>, Rest...>::type;
  }
struct coefficient_join_all<A, B, Rest...> {
  using type = typename coefficient_join_all<coefficient_join_t<A, B>,
                                             Rest...>::type;
};

template <typename... T>
using coefficient_join_all_t = typename coefficient_join_all<T...>::type;

// A substitution starts with a constant in the argument's algebra. Ordinary
// degrees can grow; a quotient algebra keeps its truncation order, recursively.
template <typename T, bool = coefficient_polynomial_subject<T>>
struct constant_shape {
  using type = std::remove_cvref_t<T>;
};

template <typename T> struct constant_shape<T, true> {
  using traits = polynomial_subject_traits_t<T>;
  static constexpr int degree = [] {
    if constexpr (requires { traits::grading::order; })
      return traits::grading::order;
    else
      return 0;
  }();
  using type = typename traits::template rebind<
      typename constant_shape<typename traits::coefficient_type>::type, degree>;
};

template <typename T> using constant_shape_t = typename constant_shape<T>::type;

template <typename Coeff, typename Var>
  requires coefficient_polynomial_subject<Var> &&
           (!requires { polynomial_subject_traits_t<Var>::grading::order; })
struct coefficient_embedding_impl<
    Coeff, Var,
    std::void_t<decltype(std::declval<Coeff>() *
                         std::declval<constant_shape_t<Var>>())>> {
  using type =
      decltype(std::declval<Coeff>() * std::declval<constant_shape_t<Var>>());
};

template <typename Coeff, typename Var>
  requires coefficient_polynomial_subject<Var> &&
           requires { polynomial_subject_traits_t<Var>::grading::order; }
struct coefficient_embedding_impl<
    Coeff, Var,
    std::void_t<typename coefficient_embedding_traits<
        Coeff, polynomial_coefficient_t<Var>>::type>> {
  using traits = polynomial_subject_traits_t<Var>;
  using type = typename traits::template rebind<
      typename coefficient_embedding_traits<
          Coeff, polynomial_coefficient_t<Var>>::type,
      traits::degree>;
};

template <typename Coeff, typename Var>
using coefficient_embedding_t =
    typename coefficient_embedding_traits<std::remove_cvref_t<Coeff>,
                                          std::remove_cvref_t<Var>>::type;

template <typename P, typename Var, typename = void>
struct subject_eval_result {};

template <typename P, typename Var>
using eval_result_t = typename subject_eval_result<P, Var>::type;
template <typename Selector, typename Coeff, typename... Remaining>
  requires requires(Selector const &selector, Coeff const &coeff,
                   Remaining const &...remaining) {
            evaluate(selector, coeff, remaining...);
          }
[[nodiscard]] constexpr decltype(auto) evaluate_multivariate_coefficient(
    Selector const &selector, Coeff const &coeff,
    Remaining const &...remaining) {
  return evaluate(selector, coeff, remaining...);
}

template <typename Selector, typename Coeff, typename... Remaining>
  requires(!requires(Selector const &selector, Coeff const &coeff,
                     Remaining const &...remaining) {
            evaluate(selector, coeff, remaining...);
          }) && requires(Coeff const &coeff,
                         Remaining const &...remaining) {
            coeff(remaining...);
          }
[[nodiscard]] constexpr decltype(auto) evaluate_multivariate_coefficient(
    Selector const &, Coeff const &coeff, Remaining const &...remaining) {
  return coeff(remaining...);
}

template <typename Selector, typename Coeff, typename... Remaining>
using selected_multivariate_inner_result_t = decltype(
    evaluate_multivariate_coefficient(std::declval<Selector const &>(),
                                      std::declval<Coeff const &>(),
                                      std::declval<Remaining const &>()...));

template <typename Selector, typename P, typename... Remaining>
using multivariate_coefficients_t =
    polynomial_t<selected_multivariate_inner_result_t<
                     Selector, polynomial_coefficient_t<P>, Remaining...>,
                 polynomial_subject_traits_t<P>::degree>;

template <typename Selector, typename P, typename Var, typename... Remaining>
using selected_multivariate_polynomial_result_t =
    eval_result_t<multivariate_coefficients_t<Selector, P, Remaining...>, Var>;

template <typename Selector, typename P, typename Var, typename... Remaining>
concept supports_selected_multivariate_evaluation =
    coefficient_polynomial_subject<P> && (sizeof...(Remaining) > 0) &&
    requires {
      typename selected_multivariate_polynomial_result_t<Selector, P, Var,
                                                         Remaining...>;
    } &&
    requires(multivariate_coefficients_t<Selector, P, Remaining...> const
                 &coefficients,
             Var const &x) { evaluate(horner, coefficients, x); };

using configured_coefficient_selector =
    algorithm::tuned_t<target::configured>;
template <typename P, typename Var, typename... Remaining>
concept supports_multivariate_evaluation =
    supports_selected_multivariate_evaluation<
        configured_coefficient_selector, P, Var, Remaining...>;
template <typename Selector, typename P, typename Var,
          typename... Remaining>
concept selectable_evaluation_shape_for =
    (sizeof...(Remaining) == 0 && selectable_univariate_subject<P>) ||
    (coefficient_polynomial_subject<P> &&
     supports_selected_multivariate_evaluation<Selector, P, Var,
                                               Remaining...>);

template <typename P, typename Var, typename... Remaining>
concept selectable_evaluation_shape =
    selectable_evaluation_shape_for<configured_coefficient_selector, P, Var,
                                    Remaining...>;
template <typename P, typename Var>
concept horner_evaluable_at = coefficient_polynomial_subject<P> &&
                              requires { typename eval_result_t<P, Var>; };
template <int Degree, typename P>
  requires coefficient_polynomial_subject<P>
[[nodiscard]] constexpr auto coefficient_by_degree(P const &p) noexcept
    -> polynomial_coefficient_t<P> {
  constexpr int degree = polynomial_subject_traits_t<P>::degree;
  static_assert(Degree >= 0, "coefficient degree must be non-negative");
  static_assert(Degree <= degree,
                "coefficient degree exceeds polynomial degree");
  return p.coeff(Degree);
}
template <typename T>
concept complex_lattice_value = complex<T> || split_complex_like<T>;

template <typename T>
[[nodiscard]] constexpr decltype(auto) value_real_part(T const &value) noexcept {
  using value_type = std::remove_cvref_t<T>;
  if constexpr (split_complex_like<value_type>) {
    return (value.real);
  } else if constexpr (complex<value_type>) {
    return value.real();
  } else {
    return (value);
  }
}

template <typename T>
[[nodiscard]] constexpr auto value_imag_part(T const &value) noexcept {
  using value_type = std::remove_cvref_t<T>;
  if constexpr (split_complex_like<value_type>) {
    return value.imag;
  } else if constexpr (complex<value_type>) {
    return value.imag();
  } else {
    (void)value;
    return scalar_component_t<value_type>{};
  }
}

template <typename T>
using value_real_part_t =
    std::remove_cvref_t<decltype(value_real_part(std::declval<T const &>()))>;

template <typename T>
using value_imag_part_t =
    std::remove_cvref_t<decltype(value_imag_part(std::declval<T const &>()))>;

template <typename Return, typename Source>
[[nodiscard]] consteval auto real_storage_liftable_to_impl() -> bool {
  using return_type = std::remove_cvref_t<Return>;
  using source_type = std::remove_cvref_t<Source>;
  if constexpr (complex_lattice_value<return_type> ||
                complex_lattice_value<source_type>) {
    return false;
  } else if constexpr (simd_like<return_type> && !simd_like<source_type>) {
    return std::convertible_to<Source const &, scalar_value_type_t<return_type>>;
  } else if constexpr (std::convertible_to<Source const &, Return>) {
    return true;
  } else {
    return requires(Source const &source) {
      { Return{} + source } -> std::convertible_to<Return>;
    };
  }
}

template <typename Return, typename Source>
concept real_storage_liftable_to =
    real_storage_liftable_to_impl<Return, Source>();

template <typename Return, typename Source>
  requires real_storage_liftable_to<Return, Source>
[[nodiscard]] constexpr auto lift_real_storage(Source const &source) -> Return {
  using return_type = std::remove_cvref_t<Return>;
  using source_type = std::remove_cvref_t<Source>;
  if constexpr (simd_like<return_type> && !simd_like<source_type> &&
                std::convertible_to<Source const &,
                                    scalar_value_type_t<return_type>>) {
    return return_type{static_cast<scalar_value_type_t<return_type>>(source)};
  } else if constexpr (std::convertible_to<Source const &, Return>) {
    return static_cast<Return>(source);
  } else {
    return Return{} + source;
  }
}

template <typename Return>
using coefficient_lift_traits = ::polygnition::polynomial::coefficient_lift_traits<Return>;

template <typename Return>
concept custom_coefficient_lift =
    coefficient_lift_traits<std::remove_cvref_t<Return>>::custom;

template <typename A, typename B>
concept same_grading_family =
    coefficient_polynomial_subject<A> && coefficient_polynomial_subject<B> &&
    (std::same_as<typename polynomial_subject_traits_t<A>::grading,
                  typename polynomial_subject_traits_t<B>::grading> ||
     (truncating_grading<typename polynomial_subject_traits_t<A>::grading> &&
      truncating_grading<typename polynomial_subject_traits_t<B>::grading>));

template <typename Return, typename Coeff>
[[nodiscard]] consteval auto coefficient_liftable_to_impl() -> bool {
  using return_type = std::remove_cvref_t<Return>;
  using coeff_type = std::remove_cvref_t<Coeff>;
  if constexpr (custom_coefficient_lift<return_type>) {
    return coefficient_lift_traits<return_type>::template liftable<coeff_type>();
  } else if constexpr (coefficient_polynomial_subject<return_type>) {
    using target_traits = polynomial_subject_traits_t<return_type>;
    using component_t = typename target_traits::coefficient_type;
    if constexpr (same_grading_family<return_type, coeff_type>) {
      constexpr int source_degree =
          polynomial_subject_traits_t<coeff_type>::degree;
      constexpr bool degree_fits =
          truncating_grading<typename target_traits::grading>
              ? source_degree >= target_traits::degree
              : source_degree <= target_traits::degree;
      return degree_fits &&
             coefficient_liftable_to_impl<
                 component_t, polynomial_coefficient_t<coeff_type>>();
    } else {
      return coefficient_liftable_to_impl<component_t, coeff_type>();
    }
  } else if constexpr (complex_lattice_value<return_type>) {
    using component_t = typename return_type::value_type;
    return coefficient_liftable_to_impl<component_t,
                                        value_real_part_t<coeff_type>>() &&
           coefficient_liftable_to_impl<component_t,
                                        value_imag_part_t<coeff_type>>();
  } else if constexpr (complex_lattice_value<coeff_type>) {
    return false;
  } else {
    return real_storage_liftable_to_impl<return_type, coeff_type>();
  }
}

template <typename Return, typename Coeff>
concept coefficient_liftable_to =
    coefficient_liftable_to_impl<Return, Coeff>();

template <typename Return, typename Coeff>
  requires coefficient_liftable_to<Return, Coeff>
[[nodiscard]] constexpr auto lift_coefficient(Coeff const &coeff) -> Return {
  using return_type = std::remove_cvref_t<Return>;
  if constexpr (custom_coefficient_lift<return_type>) {
    return coefficient_lift_traits<return_type>::lift(coeff);
  } else if constexpr (coefficient_polynomial_subject<return_type>) {
    using traits = polynomial_subject_traits_t<return_type>;
    using component_t = typename traits::coefficient_type;
    return_type out{};
    if constexpr (same_grading_family<return_type, Coeff>) {
      constexpr int last =
          std::min(traits::degree, polynomial_subject_traits_t<Coeff>::degree);
      for (int d = 0; d <= last; ++d) {
        out[coefficient_storage_index(traits::degree, d)] =
            lift_coefficient<component_t>(coeff.coeff(d));
      }
    } else {
      out[coefficient_storage_index(traits::degree, 0)] =
          lift_coefficient<component_t>(coeff);
    }
    return out;
  } else if constexpr (complex_lattice_value<return_type>) {
    using component_t = typename return_type::value_type;
    return return_type{lift_coefficient<component_t>(value_real_part(coeff)),
                       lift_coefficient<component_t>(value_imag_part(coeff))};
  } else {
    return lift_real_storage<Return>(coeff);
  }
}

// Join the scalar precision of a power without changing its variable algebra.
template <typename Scalar, typename X>
[[nodiscard]] constexpr auto promote_power_argument(X const &x) {
  if constexpr (std::same_as<Scalar, error_scalar_t<X>>) {
    return x;
  } else if constexpr (arithmetic<Scalar> && lattice_value<X> &&
                       requires { lift_coefficient<coefficient_join_t<Scalar, X>>(x); }) {
    return lift_coefficient<coefficient_join_t<Scalar, X>>(x);
  } else if constexpr (arithmetic<Scalar> && coefficient_polynomial_subject<X> &&
                       arithmetic<error_scalar_t<X>> &&
                       requires { lift_coefficient<decltype(x * Scalar{1})>(x); }) {
    // The result of scalar multiplication preserves every stored degree and
    // Taylor order. Only its type is used; lifting copies exact coefficients.
    return lift_coefficient<decltype(x * Scalar{1})>(x);
  } else {
    return x;
  }
}

template <typename Return, typename Var>
[[nodiscard]] constexpr auto recurrence_variable(Var const &x) {
  if constexpr (coefficient_polynomial_subject<Var> ||
                coefficient_polynomial_subject<Return>)
    return promote_power_argument<error_scalar_t<Return>>(x);
  else
    return lift_coefficient<Return>(x);
}

// A flat fold avoids template-depth growth for fixed-size accumulators. Check
// every step before using it; type-changing recurrences need the recursive path.
// Both paths derive their result type and execution from the same steps.
template <typename Accum, typename Step, typename Indices>
  requires std::is_object_v<Accum>
struct indexed_fold_impl {};

template <typename Accum, typename Step, std::size_t I>
using indexed_step_t =
    std::remove_cvref_t<decltype(std::declval<Step const &>()(
        std::declval<Accum &>(), std::integral_constant<std::size_t, I>{}))>;

template <typename Accum, typename Step, std::size_t I>
concept preserving_step =
    std::same_as<Accum, indexed_step_t<Accum, Step, I>> &&
    requires(Accum &accum, Step const &step) {
      {
        accum = step(accum, std::integral_constant<std::size_t, I>{})
      } -> std::same_as<Accum &>;
    };

template <typename Accum, typename Step, std::size_t... I>
inline constexpr bool preserves_accumulator = std::ranges::all_of(
    std::initializer_list<bool>{preserving_step<Accum, Step, I>...}, std::identity{});

template <typename Accum, typename Step, std::size_t... I>
  requires preserves_accumulator<Accum, Step, I...>
struct indexed_fold_impl<Accum, Step, std::index_sequence<I...>> {
  using type = Accum;
  [[nodiscard]] POLYGNITION_DETAIL_ALWAYS_INLINE static constexpr auto
  run(Accum accum, Step const &step) -> type {
    // Braced expansion sequences the steps without nesting one expression per index.
    (void)std::initializer_list<int>{
        (static_cast<void>(accum = step(accum, std::integral_constant<std::size_t, I>{})),
         0)...};
    return accum;
  }
};

template <typename Accum, typename Step, std::size_t I, std::size_t... Rest>
  requires(!preserves_accumulator<Accum, Step, I, Rest...>) &&
          requires {
            typename indexed_fold_impl<indexed_step_t<Accum, Step, I>, Step,
                                       std::index_sequence<Rest...>>::type;
          }
struct indexed_fold_impl<Accum, Step, std::index_sequence<I, Rest...>> {
  using next = indexed_fold_impl<indexed_step_t<Accum, Step, I>, Step,
                                 std::index_sequence<Rest...>>;
  using type = typename next::type;
  [[nodiscard]] POLYGNITION_DETAIL_ALWAYS_INLINE static constexpr auto
  run(Accum accum, Step const step) -> type {
    return next::run(step(accum, std::integral_constant<std::size_t, I>{}),
                     step);
  }
};

template <typename Accum, typename Step, std::size_t... I>
[[nodiscard]] POLYGNITION_DETAIL_ALWAYS_INLINE constexpr auto
indexed_fold(Accum accum, Step step, std::index_sequence<I...>) ->
    typename indexed_fold_impl<Accum, Step, std::index_sequence<I...>>::type {
  return indexed_fold_impl<Accum, Step, std::index_sequence<I...>>::run(accum,
                                                                        step);
}

template <typename P, typename Step>
[[nodiscard]] constexpr auto coefficient_step(P const &p, Step const &step) {
  return [&]<typename Accum, typename Index>(
             Accum const &accum,
             Index) -> decltype(step(accum, p[Index::value + 1])) {
    return step(accum, p[Index::value + 1]);
  };
}

// Every polynomial subject is nonempty: seed c_n and take degree(p) steps.
template <typename P, typename Seed, typename Step, std::size_t... I>
[[nodiscard]] POLYGNITION_DETAIL_ALWAYS_INLINE constexpr auto
coefficient_horner_fold(P const &p, Seed seed, Step step,
                        std::index_sequence<I...> indices)
    -> decltype(indexed_fold(seed(p[0]), coefficient_step(p, step), indices)) {
  return indexed_fold(seed(p[0]), coefficient_step(p, step), indices);
}

template <typename P, typename Seed, typename Step>
[[nodiscard]] POLYGNITION_DETAIL_ALWAYS_INLINE constexpr auto
coefficient_horner_fold(P const &p, Seed seed, Step step) {
  return coefficient_horner_fold(
      p, seed, step,
      std::make_index_sequence<static_cast<std::size_t>(
          polynomial_subject_traits_t<P>::degree)>{});
}

template <typename Selector, typename P, typename Var, typename... Remaining>
  requires supports_selected_multivariate_evaluation<Selector, P, Var,
                                                     Remaining...>
[[nodiscard]] constexpr auto
evaluate_multivariate(Selector const &, P const &p, Var const &x,
                      Remaining const &...remaining) {
  // TAOCP vol. 2, §4.6.4, ex. 3 (p. 515) nests univariate evaluation.
  constexpr auto kernel = []<typename Source, typename X, typename... Inner>(
                              Source const &source, X const &outer,
                              Inner const &...inner) {
    auto const coefficients =
        [&]<std::size_t... I>(std::index_sequence<I...>) {
          return multivariate_coefficients_t<Selector, Source, Inner...>{
              evaluate_multivariate_coefficient(Selector{}, source[I],
                                                inner...)...};
        }(std::make_index_sequence<static_cast<std::size_t>(
              polynomial_subject_traits_t<Source>::degree + 1)>{});
    return evaluate(horner, coefficients, outer);
  };
  return constexpr_lifted<kernel>(p, x, remaining...);
}

// Horner substitution at shift + ε gives the shift of TAOCP vol. 2,
// §4.6.4, eq. (7) (p. 489), as in ex. 2 (p. 515). Taylor expansion and
// Knuth-Eve preparation share this recurrence, truncated to OutputOrder.
template <typename R, int OutputOrder, typename P, typename X>
  requires(OutputOrder >= 0) && coefficient_polynomial_subject<P>
[[nodiscard]] constexpr auto truncated_shift_composition(P const &p,
                                                         X const &shift) {
  auto const variable = recurrence_variable<R>(shift);
  return coefficient_horner_fold(
      p,
      [](auto const &leading) {
        auto const value = lift_coefficient<R>(leading);
        polynomial_t<std::remove_cvref_t<decltype(value)>, OutputOrder> out{};
        out.back() = value;
        return out;
      },
      [&](auto const &accum, auto const &coeff) {
        auto const addend = lift_coefficient<R>(coeff);
        using result_coeff =
            decltype(polygnition::fma(accum.back(), variable, addend));
        polynomial_t<result_coeff, OutputOrder> out{};
        for (int i = 0; i < OutputOrder; ++i) {
          out[i] = polygnition::fma(accum[i], variable, accum[i + 1]);
        }
        out.back() = polygnition::fma(accum.back(), variable, addend);
        return out;
      });
}

template <typename Seed, typename Accum, typename Var, typename Coeff>
[[nodiscard]] POLYGNITION_DETAIL_ALWAYS_INLINE constexpr auto
fma_step(Accum accum, Var const &x, Coeff const &coeff)
    -> std::decay_t<decltype(polygnition::fma(accum, x,
                                              lift_coefficient<Seed>(coeff)))> {
  return polygnition::fma(accum, x, lift_coefficient<Seed>(coeff));
}

// Factor successive Horner steps by the shared square minus each quadratic root.
template <typename Seed, typename Accum, typename Factor, typename Coefficient,
          std::size_t... I>
[[nodiscard]] POLYGNITION_DETAIL_ALWAYS_INLINE constexpr auto
indexed_fma_fold(Accum accum, Factor factor, Coefficient coefficient,
                 std::index_sequence<I...> indices) {
  return indexed_fold(
      accum,
      [&](auto const &value, auto index) {
        return fma_step<Seed>(value, factor(index), coefficient(index));
      },
      indices);
}

template <typename Seed, typename Coeff, typename Var>
  requires requires(Seed accum, Var const &raw, Coeff const &coeff) {
    fma_step<Seed>(accum, raw, coeff);
  } || coefficient_liftable_to<Seed, Var>
[[nodiscard]] POLYGNITION_DETAIL_ALWAYS_INLINE constexpr auto
eval_variable(Var const &x) {
  if constexpr (requires(Seed accum, Var const &raw, Coeff const &coeff) {
                  fma_step<Seed>(accum, raw, coeff);
                })
    return x;
  else
    return lift_coefficient<Seed>(x);
}

template <typename Seed, typename Var>
[[nodiscard]] constexpr auto horner_step(Var const &x) {
  return [&]<typename Accum, typename Coeff>(
             Accum accum,
             Coeff const &coeff) -> decltype(fma_step<Seed>(accum, x, coeff)) {
    return fma_step<Seed>(accum, x, coeff);
  };
}

template <typename Seed> struct coefficient_embedding {
  template <typename Coeff>
  [[nodiscard]] constexpr auto operator()(Coeff const &coeff) const
      -> decltype(lift_coefficient<Seed>(coeff)) {
    return lift_coefficient<Seed>(coeff);
  }
};

// Seeded Horner, TAOCP vol. 2, §4.6.4, eq. (2) (p. 486).
// The recurrence determines the result type, including degree growth.
template <typename P, typename Var, typename Seed, std::size_t... I>
  requires(sizeof...(I) > 0)
[[nodiscard]] POLYGNITION_DETAIL_ALWAYS_INLINE constexpr auto
horner_indexed(P const &p, Var const &x, std::index_sequence<I...> indices)
    -> decltype(coefficient_horner_fold(
        p, coefficient_embedding<Seed>{},
        horner_step<Seed>(eval_variable<Seed, polynomial_coefficient_t<P>>(x)),
        indices)) {
  auto const variable = eval_variable<Seed, polynomial_coefficient_t<P>>(x);
  return coefficient_horner_fold(p, coefficient_embedding<Seed>{},
                                 horner_step<Seed>(variable), indices);
}

template <typename P, typename Var, typename Seed>
[[nodiscard]] POLYGNITION_DETAIL_ALWAYS_INLINE constexpr auto
horner_indexed(P const &p, Var const &, std::index_sequence<>)
    -> decltype(lift_coefficient<Seed>(p[0])) {
  return lift_coefficient<Seed>(p[0]);
}

template <typename Seed, typename P, typename Var>
concept horner_evaluable_as =
    coefficient_polynomial_subject<P> && requires(P const &p, Var const &x) {
      horner_indexed<P, Var, Seed>(
          p, x,
          std::make_index_sequence<polynomial_subject_traits_t<P>::degree>{});
    };

template <typename P, typename Var>
  requires horner_evaluable_as<
      coefficient_embedding_t<polynomial_coefficient_t<P>, Var>, P, Var>
struct subject_eval_result<P, Var, void>
    : std::type_identity<
          decltype(horner_indexed<
                   P, Var,
                   coefficient_embedding_t<polynomial_coefficient_t<P>, Var>>(
              std::declval<P const &>(), std::declval<Var const &>(),
              std::make_index_sequence<
                  polynomial_subject_traits_t<P>::degree>{}))> {};

// Prepared representations retain the source degree and coefficient algebra.
template <typename P, typename Var>
  requires polynomial_subject<P> && (!coefficient_polynomial_subject<P>)
struct subject_eval_result<P, Var, void>
    : subject_eval_result<polynomial_t<polynomial_coefficient_t<P>,
                                       polynomial_subject_traits_t<P>::degree>,
                          Var> {};

template <typename Return>
concept polynomial_recurrence_accumulator =
    std::default_initializable<Return> &&
    requires(Return accum, Return const &raw, Return const &addend) {
      fma_step<Return>(accum, raw, addend);
    } && requires(Return lhs, Return rhs) {
      { lhs * rhs } -> std::convertible_to<Return>;
      { lhs + rhs } -> std::convertible_to<Return>;
    };

template <typename Return, typename P, typename Var>
concept dorn_evaluable_as =
    horner_evaluable_as<Return, P, Var> &&
    (coefficient_polynomial_subject<Return> ||
     (coefficient_liftable_to<Return, int> &&
      coefficient_liftable_to<Return, std::remove_cvref_t<Var>> &&
      polynomial_recurrence_accumulator<Return>));

template <typename Return, typename P, typename Var>
[[nodiscard]] consteval auto estrin_evaluable_as_impl() -> bool {
  if constexpr (coefficient_polynomial_subject<Return>) {
    return horner_evaluable_as<Return, P, Var>;
  } else if constexpr (!horner_evaluable_as<Return, P, Var> ||
                       !coefficient_liftable_to<Return,
                                                std::remove_cvref_t<Var>>) {
    return false;
  } else {
    using coefficient_t = polynomial_coefficient_t<P>;
    using variable_t = Return;
    constexpr auto degree = polynomial_subject_traits_t<P>::degree;

    if constexpr (degree == 0) {
      return true;
    } else {
      return requires(variable_t const &x) {
        { x * x } -> std::convertible_to<variable_t>;
      } && requires(Return accum, variable_t const &raw,
                    coefficient_t const &coeff) {
        fma_step<Return>(accum, raw, coeff);
      };
    }
  }
}

template <typename Return, typename P, typename Var>
concept estrin_evaluable_as = estrin_evaluable_as_impl<Return, P, Var>();

} // namespace detail
} // namespace polygnition::polynomial
#include "polygnition/detail/selection.hpp"
namespace polygnition::polynomial {
namespace detail {

// Binary powering by squaring and multiplying, TAOCP vol. 2, §4.6.3 (p. 461).
template <int Exponent, typename Var>
  requires(Exponent > 0)
[[nodiscard]] POLYGNITION_DETAIL_ALWAYS_INLINE constexpr auto
variable_power(Var const &x) {
  if constexpr (Exponent == 1) {
    return x;
  } else if constexpr (Exponent % 2 == 0) {
    auto const half = variable_power<Exponent / 2>(x);
    return half * half;
  } else {
    return variable_power<Exponent - 1>(x) * x;
  }
}

template <int J, int I, int K, typename Seed, typename P, typename Y,
          typename Accum>
[[nodiscard]] POLYGNITION_DETAIL_ALWAYS_INLINE constexpr auto
dorn_fold(P const &p, Y const &y, Accum const &accum) {
  if constexpr (J < I) {
    return accum;
  } else {
    return dorn_fold<J - K, I, K, Seed>(
        p, y,
        polygnition::fma(accum, y,
                         lift_coefficient<Seed>(coefficient_by_degree<J>(p))));
  }
}

template <int I, int K, typename Return, typename P, typename Var, typename Y>
[[nodiscard]] POLYGNITION_DETAIL_ALWAYS_INLINE constexpr auto
dorn_partial(P const &p, Var const &x, Y const &y) {
  constexpr int degree = polynomial_subject_traits_t<P>::degree;
  constexpr int j_max = degree - ((degree - I) % K);
  auto const partial = dorn_fold<j_max - K, I, K, Return>(
      p, y, lift_coefficient<Return>(coefficient_by_degree<j_max>(p)));
  if constexpr (I == 0) {
    return partial;
  } else {
    return variable_power<I>(x) * partial;
  }
}

template <int I, int K, typename Return, typename P, typename Var, typename Y>
[[nodiscard]] POLYGNITION_DETAIL_ALWAYS_INLINE constexpr auto
dorn_sum(P const &p, Var const &x, Y const &y) {
  if constexpr (I == K || I > polynomial_subject_traits_t<P>::degree) {
    // The empty sum has degree zero. Its addition also keeps the last product
    // independent of the other residue chains under floating-point contraction.
    return constant_shape_t<Return>{};
  } else {
    return dorn_partial<I, K, Return>(p, x, y) +
           dorn_sum<I + 1, K, Return>(p, x, y);
  }
}

// TAOCP vol. 2, §4.6.4, eq. (3) (p. 487). For real coefficients at z = x + iy,
// reduce modulo the conjugate-pair quadratic, then reconstruct p(z) = a*z + b.
// The unit-circle specialization uses |z|² = 1 in the same tail update.
template <typename P, typename Component, typename Tail, std::size_t... I>
[[nodiscard]] POLYGNITION_DETAIL_ALWAYS_INLINE constexpr auto
knuth_split_components_indexed(P const &p, Component const &x,
                               Component const &y, Tail tail,
                               std::index_sequence<I...> indices)
    -> split_complex<Component> {
  auto const two_x = x + x;
  auto const [a, b] = indexed_fold(
      std::pair{lift_coefficient<Component>(p[0]),
                lift_coefficient<Component>(p[1])},
      [&](auto const &remainder, auto index) {
        return std::pair{
            polygnition::fma(two_x, remainder.first, remainder.second),
            tail(remainder.first,
                 lift_coefficient<Component>(p[decltype(index)::value + 2]))};
      },
      indices);
  return {polygnition::fma(x, a, b), y * a};
}

template <std::floating_point T>
[[nodiscard]] constexpr auto knuth_component_in_range(T value) -> bool {
  // Each square is at most 2^(max_exponent-2), so their sum is representable.
  // An exact power-of-two threshold also works during constant evaluation.
  constexpr T limit = [] {
    T bound{1};
    for (int exponent = 1; exponent < std::numeric_limits<T>::max_exponent / 2;
         ++exponent)
      bound *= T{2};
    return bound;
  }();
  return value >= -limit && value <= limit;
}

template <typename Component>
[[nodiscard]] constexpr auto knuth_components_in_range(Component const &x,
                                                       Component const &y)
    -> bool {
  if constexpr (std::floating_point<Component>) {
    return knuth_component_in_range(x) && knuth_component_in_range(y);
  } else if constexpr (simd_like<Component>) {
    using scalar = typename Component::value_type;
    if constexpr (std::integral<scalar>) {
      // Integer lanes retain the coefficient ring's arithmetic contract.
      return true;
    } else if constexpr (
        std::floating_point<scalar> &&
        requires(Component const &value, std::size_t i) {
          { value[i] } -> std::convertible_to<scalar>;
        }) {
      for (std::size_t i = 0; i < Component::size(); ++i) {
        if (!knuth_component_in_range(static_cast<scalar>(x[i])) ||
            !knuth_component_in_range(static_cast<scalar>(y[i])))
          return false;
      }
      return true;
    } else {
      // A custom floating SIMD type without lane access cannot be checked
      // component-wise. Force the checked Horner fallback rather than
      // forming a potentially overflowing SIMD norm.
      return false;
    }
  } else {
    // Custom scalar algebras and roundoff traces define their own arithmetic.
    return true;
  }
}

template <typename P, typename Component, bool UnitNorm = false>
[[nodiscard]] POLYGNITION_DETAIL_ALWAYS_INLINE constexpr auto
knuth_split_components_unchecked(P const &p, Component const &x,
                                 Component const &y)
    -> split_complex<Component> {
  constexpr auto degree = polynomial_subject_traits_t<P>::degree;
  if constexpr (degree == 0) {
    return {lift_coefficient<Component>(coefficient_by_degree<0>(p)),
            Component{}};
  } else if constexpr (degree == 1) {
    // No quadratic relation is needed for a linear polynomial. Forming its
    // norm would introduce both extra work and avoidable overflow/0*infinity.
    auto const leading = lift_coefficient<Component>(p[0]);
    return {polygnition::fma(x, leading, lift_coefficient<Component>(p[1])),
            y * leading};
  } else {
    auto const indices =
        std::make_index_sequence<static_cast<std::size_t>(degree - 1)>{};
    if constexpr (UnitNorm) {
      return knuth_split_components_indexed(
          p, x, y,
          [](auto const &a, auto const &coefficient) {
            return coefficient - a;
          },
          indices);
    } else {
      auto const minus_norm = Component{} - polygnition::fma(x, x, y * y);
      return knuth_split_components_indexed(
          p, x, y,
          [&](auto const &a, auto const &coefficient) {
            return polygnition::fma(minus_norm, a, coefficient);
          },
          indices);
    }
  }
}

template <typename P, typename Component, bool UnitNorm = false>
[[nodiscard]] [[gnu::noinline, gnu::cold]] constexpr auto
knuth_split_components_horner_fallback(P const &p, Component const &x,
                                       Component const &y)
    -> split_complex<Component> {
  using argument = split_complex<Component>;
  constexpr auto degree = polynomial_subject_traits_t<P>::degree;
  return horner_indexed<P, argument, argument>(
      p, argument{x, y},
      std::make_index_sequence<static_cast<std::size_t>(degree)>{});
}

template <typename P, typename Component>
[[nodiscard]] POLYGNITION_DETAIL_ALWAYS_INLINE constexpr auto
knuth_split_components_horner_fallback_inline(P const &p, Component const &x,
                                              Component const &y)
    -> split_complex<Component> {
  using argument = split_complex<Component>;
  constexpr auto degree = polynomial_subject_traits_t<P>::degree;
  return horner_indexed<P, argument, argument>(
      p, argument{x, y},
      std::make_index_sequence<static_cast<std::size_t>(degree)>{});
}

template <typename P, typename Component, bool UnitNorm = false,
          bool OutlineFallback = true>
[[nodiscard]] POLYGNITION_DETAIL_ALWAYS_INLINE constexpr auto
knuth_split_components(P const &p, Component const &x, Component const &y)
    -> split_complex<Component> {
  constexpr auto degree = polynomial_subject_traits_t<P>::degree;
  if constexpr (degree < 2 || UnitNorm) {
    return knuth_split_components_unchecked<P, Component, UnitNorm>(p, x, y);
  } else if (!knuth_components_in_range(x, y)) {
    if constexpr (OutlineFallback) {
      return knuth_split_components_horner_fallback<P, Component, UnitNorm>(
          p, x, y);
    } else {
      return knuth_split_components_horner_fallback_inline<P>(p, x, y);
    }
  } else {
    return knuth_split_components_unchecked<P, Component, UnitNorm>(p, x, y);
  }
}
template <int Degree, typename P>
[[nodiscard]] constexpr auto coefficient_by_degree_or_zero(P const &p) noexcept
    -> polynomial_coefficient_t<P> {
  using value_type = polynomial_coefficient_t<P>;
  if constexpr (Degree > polynomial_subject_traits_t<P>::degree) {
    return value_type{};
  } else {
    return coefficient_by_degree<Degree>(p);
  }
}

template <typename A, typename B>
concept same_coefficient_grading =
    coefficient_polynomial_subject<A> && coefficient_polynomial_subject<B> &&
    std::same_as<typename polynomial_subject_traits_t<A>::grading,
                 typename polynomial_subject_traits_t<B>::grading>;

} // namespace detail

template <std::size_t I, typename T, int N>
[[nodiscard]] constexpr decltype(auto) get(polynomial_t<T, N> &p) noexcept {
  static_assert(I < static_cast<std::size_t>(N + 1),
                "coefficient index exceeds polynomial storage");
  return (p[I]);
}

template <std::size_t I, typename T, int N>
[[nodiscard]] constexpr decltype(auto) get(polynomial_t<T, N> const &p) noexcept {
  static_assert(I < static_cast<std::size_t>(N + 1),
                "coefficient index exceeds polynomial storage");
  return (p[I]);
}

template <std::size_t I, typename T, int N>
[[nodiscard]] constexpr decltype(auto) get(polynomial_t<T, N> &&p) noexcept {
  static_assert(I < static_cast<std::size_t>(N + 1),
                "coefficient index exceeds polynomial storage");
  return std::move(p[I]);
}

template <std::size_t I, typename T, int N>
[[nodiscard]] constexpr decltype(auto) get(polynomial_t<T, N> const &&p) noexcept {
  static_assert(I < static_cast<std::size_t>(N + 1),
                "coefficient index exceeds polynomial storage");
  return std::move(p[I]);
}

template <std::size_t I, polynomial_t P>
[[nodiscard]] constexpr auto get(static_poly<P>) noexcept
    -> typename static_poly<P>::value_type {
  static_assert(I < static_poly<P>::size(),
                "coefficient index exceeds polynomial storage");
  return static_poly<P>::value[I];
}

// Equality is structural: the static degree and every coefficient must match.
// Use same_polynomial where leading-zero storage should be ignored.
template <typename A, typename B>
  requires detail::coefficient_polynomial_subject<A> && detail::coefficient_polynomial_subject<B>
[[nodiscard]] constexpr auto operator==(A const &a, B const &b) -> bool {
  constexpr auto a_degree = detail::polynomial_subject_traits_t<A>::degree;
  constexpr auto b_degree = detail::polynomial_subject_traits_t<B>::degree;
  if constexpr (a_degree != b_degree) {
    return false;
  } else {
    return std::ranges::equal(a, b);
  }
}

template <typename A, typename B>
  requires detail::coefficient_polynomial_subject<A> && detail::coefficient_polynomial_subject<B>
[[nodiscard]] constexpr auto operator!=(A const &a, B const &b) -> bool {
  return !(a == b);
}

template <typename A, typename B>
  requires detail::coefficient_polynomial_subject<A> && detail::coefficient_polynomial_subject<B>
[[nodiscard]] constexpr auto same_polynomial(A const &a, B const &b) -> bool {
  constexpr int max_degree = std::max<int>(
      detail::polynomial_subject_traits_t<A>::degree,
      detail::polynomial_subject_traits_t<B>::degree);
  using detail::coefficient_by_degree_or_zero;
  return [&]<int... D>(std::integer_sequence<int, D...>) {
    // Sequence the short-circuit checks without nesting an expression per degree.
    bool equal = true;
    if constexpr (detail::same_coefficient_grading<
                      detail::polynomial_coefficient_t<A>,
                      detail::polynomial_coefficient_t<B>>) {
      (void)std::initializer_list<bool>{
          (equal = equal && polynomial::same_polynomial(
                                coefficient_by_degree_or_zero<D>(a),
                                coefficient_by_degree_or_zero<D>(b)))...};
    } else {
      (void)std::initializer_list<bool>{
          (equal = equal &&
                   static_cast<bool>(coefficient_by_degree_or_zero<D>(a) ==
                                     coefficient_by_degree_or_zero<D>(b)))...};
    }
    return equal;
  }(std::make_integer_sequence<int, max_degree + 1>{});
}

template <typename P>
  requires detail::coefficient_polynomial_subject<P>
[[nodiscard]] constexpr auto effective_degree(P const &p) noexcept -> int {
  constexpr auto degree = detail::polynomial_subject_traits_t<P>::degree;
  return detail::effective_degree_from_coefficients(p, degree);
}

// preprocessed Motzkin coefficients for degree-4 monic normalization
template <typename T>
  requires std::floating_point<T>
struct motzkin_preprocessed_t
    : evaluatable_interface<motzkin_preprocessed_t<T>> {
  using value_type = T;

  T leading{};
  T beta0{};
  T beta1{};
  T beta2{};
  T beta3{};
};

template <typename T>
struct polynomial_subject_traits<motzkin_preprocessed_t<T>>
    : polynomial_subject_defaults<T, 4,
                                  storage_category::runtime,
                                  subject_kind::preprocessed_evaluatable> {
  static constexpr auto native_strategy =
      algorithm_choice{strategy_category::motzkin, 0};
};

namespace detail {
template <typename T>
[[nodiscard]] POLYGNITION_DETAIL_ALWAYS_INLINE constexpr auto
preprocess_motzkin_coeffs(T const &leading, T const &c3, T const &c2,
                          T const &c1, T const &c0) {
  auto const beta = motzkin_beta_chain(leading, c3, c2, c1, c0);
  return motzkin_preprocessed_t<T>{{}, beta.leading, beta.beta0, beta.beta1,
                                  beta.beta2, beta.beta3};
}

} // namespace detail

template <typename P>
  requires detail::motzkin_polynomial_is_preprocessable_v<P>
[[nodiscard]] POLYGNITION_DETAIL_ALWAYS_INLINE constexpr auto
preprocess_motzkin(P const &p) {
  return detail::preprocess_motzkin_coeffs(p[0], p[1], p[2], p[3], p[4]);
}

namespace detail {
// Evaluate the adapted quartic of TAOCP vol. 2, §4.6.4, eq. (9) (p. 490).
template <typename Compute, typename T, typename Var>
[[nodiscard]] POLYGNITION_DETAIL_ALWAYS_INLINE constexpr auto
evaluate_motzkin_as(motzkin_preprocessed_t<T> const &pre, Var const &x) {
  auto const xc = recurrence_variable<Compute>(x);
  auto const b0 = lift_coefficient<Compute>(pre.beta0);
  auto const b1 = lift_coefficient<Compute>(pre.beta1);
  auto const b2 = lift_coefficient<Compute>(pre.beta2);
  auto const b3 = lift_coefficient<Compute>(pre.beta3);
  auto const lead = lift_coefficient<Compute>(pre.leading);

  auto const y = polygnition::fma(xc + b0, xc, b1);
  return polygnition::fma(y + xc + b2, y, b3) * lead;
}
} // namespace detail

// TAOCP vol. 2, §4.6.4, eq. (4) and its kth-order extension (pp. 487–488).
// P(x) = Σᵢ xⁱ Pᵢ(xᴷ), where Pᵢ holds coefficients with degree ≡ i mod K.
namespace detail {
template <int K, typename Return, typename P, typename Var>
[[nodiscard]] POLYGNITION_DETAIL_ALWAYS_INLINE constexpr auto
evaluate_dorn_as(P const &p, Var const &x) {
  constexpr auto degree = polynomial_subject_traits_t<P>::degree;
  if constexpr (degree == 0) {
    (void)x;
    return lift_coefficient<Return>(coefficient_by_degree<0>(p));
  } else {
    auto const variable = recurrence_variable<Return>(x);
    if constexpr (degree < K)
      return dorn_sum<0, K, Return>(p, variable, variable);
    else
      return dorn_sum<0, K, Return>(p, variable, variable_power<K>(variable));
  }
}

// Estrin's tree, TAOCP vol. 2, §4.6.4 (p. 488). Pair adjacent blocks and
// square the argument at each level. Only the reduced blocks materialize.
// Tuples retain each block's actual degree when composition makes them differ.
template <std::size_t Count, typename Coefficient, typename Var>
[[nodiscard]] constexpr auto estrin_blocks(Coefficient coefficient,
                                           Var const &x) {
  if constexpr (Count == 1) {
    return coefficient(std::integral_constant<std::size_t, 0>{});
  } else {
    auto const paired = [&]<std::size_t... I>(std::index_sequence<I...>) {
      if constexpr (Count % 2 == 1)
        return std::tuple{
            coefficient(std::integral_constant<std::size_t, 0>{}),
            polygnition::fma(
                coefficient(std::integral_constant<std::size_t, 2 * I + 1>{}),
                x,
                coefficient(
                    std::integral_constant<std::size_t, 2 * I + 2>{}))...};
      else
        return std::tuple{polygnition::fma(
            coefficient(std::integral_constant<std::size_t, 2 * I>{}), x,
            coefficient(std::integral_constant<std::size_t, 2 * I + 1>{}))...};
    }(std::make_index_sequence<Count / 2>{});
    if constexpr (Count <= 2)
      return std::get<0>(paired);
    else
      return estrin_blocks<(Count + 1) / 2>(
          [&](auto index) -> decltype(auto) {
            return std::get<index.value>(paired);
          },
          x *x);
  }
}

template <typename Return, typename P, typename Var>
[[nodiscard]] constexpr auto estrin_eval_as(P const &p, Var const &x) {
  return estrin_blocks<polynomial_subject_traits_t<P>::degree + 1>(
      [&](auto index) { return lift_coefficient<Return>(p[index.value]); },
      recurrence_variable<Return>(x));
}

template <typename P, typename... Bounds>
using error_bound_value_t =
    bound_scalar_join_t<polynomial_coefficient_t<P>, Bounds...>;

template <typename Bound, typename P, typename... Bounds>
[[nodiscard]] constexpr auto polynomial_value_bound(P const &p,
                                                    Bounds const &...bounds)
    -> Bound;

template <typename Bound, typename Coeff, typename... Bounds>
[[nodiscard]] constexpr auto coefficient_value_bound(
    Coeff const &coeff, Bounds const &...bounds) -> Bound {
  if constexpr (sizeof...(Bounds) == 0) {
    return magnitude_bound<Bound>(coeff);
  } else {
    return polynomial_value_bound<Bound>(coeff, bounds...);
  }
}

template <typename Bound, typename P, typename X, typename... Remaining>
  requires coefficient_polynomial_subject<P>
[[nodiscard]] constexpr auto polynomial_value_bound(
    P const &p, X const &xmax, Remaining const &...remaining) -> Bound {
  auto const ax = magnitude_bound<Bound>(xmax);
  return coefficient_horner_fold(
      p,
      [&](auto const &leading) {
        return coefficient_value_bound<Bound>(leading, remaining...);
      },
      [&](Bound sum, auto const &coeff) {
        return (sum * ax) +
               coefficient_value_bound<Bound>(coeff, remaining...);
      });
}

template <typename Bound, typename Roundoff>
[[nodiscard]] constexpr auto gamma(std::size_t ops) -> Bound {
  using roundoff_t = std::remove_cvref_t<Roundoff>;
  auto const u = static_cast<Bound>(std::numeric_limits<roundoff_t>::epsilon()) /
                 Bound{2};
  auto const scaled = static_cast<Bound>(ops) * u;
  return scaled < Bound{1}
             ? scaled / (Bound{1} - scaled)
             : std::numeric_limits<Bound>::infinity();
}

template <typename Bound, typename Roundoff>
[[nodiscard]] constexpr auto unit_roundoff() -> Bound {
  using roundoff_t = std::remove_cvref_t<Roundoff>;
  return static_cast<Bound>(std::numeric_limits<roundoff_t>::epsilon()) /
         Bound{2};
}

template <typename From, typename To>
[[nodiscard]] consteval auto lossless_numeric_conversion() -> bool {
  using source_t = scalar_value_type_t<std::remove_cvref_t<From>>;
  using target_t = std::remove_cvref_t<To>;
  if constexpr (!arithmetic<source_t> || !std::floating_point<target_t>) {
    return false;
  } else if constexpr (std::integral<source_t>) {
    constexpr auto sign_bit = std::is_signed_v<source_t> ? 1 : 0;
    return std::numeric_limits<target_t>::radix ==
               std::numeric_limits<source_t>::radix &&
           std::numeric_limits<target_t>::digits >=
               std::numeric_limits<source_t>::digits &&
           std::numeric_limits<target_t>::max_exponent >=
               std::numeric_limits<source_t>::digits + sign_bit;
  } else {
    return std::numeric_limits<target_t>::radix ==
               std::numeric_limits<source_t>::radix &&
           std::numeric_limits<target_t>::digits >=
               std::numeric_limits<source_t>::digits &&
           std::numeric_limits<target_t>::max_exponent >=
               std::numeric_limits<source_t>::max_exponent &&
           std::numeric_limits<target_t>::min_exponent <=
               std::numeric_limits<source_t>::min_exponent;
  }
}

template <typename Bound, typename Roundoff>
struct roundoff_trace {
  using bound_type = Bound;
  using roundoff_type = Roundoff;

  Bound magnitude{};
  std::size_t operations{};

  constexpr roundoff_trace() = default;
  constexpr roundoff_trace(Bound value_bound, std::size_t operation_count)
      : magnitude(value_bound), operations(operation_count) {}

  [[nodiscard]] constexpr auto error_bound() const -> Bound {
    return gamma<Bound, Roundoff>(operations) * magnitude;
  }

  template <typename T>
    requires(!std::same_as<std::remove_cvref_t<T>, roundoff_trace>) &&
            (!complex<std::remove_cvref_t<T>>) &&
            (!split_complex_like<std::remove_cvref_t<T>>) &&
            (!coefficient_polynomial_subject<std::remove_cvref_t<T>>) &&
            ((simd_like<std::remove_cvref_t<T>> &&
              requires(T const &lanes) { lanes[std::size_t{}]; }) ||
             requires(T const &scalar) { static_cast<Bound>(scalar); })
  constexpr explicit(false) roundoff_trace(T const &value)
      : magnitude(magnitude_bound<Bound>(value)),
        operations(lossless_numeric_conversion<T, Roundoff>()
                       ? std::size_t{}
                       : std::size_t{1}) {}

  [[nodiscard]] friend constexpr auto operator+(roundoff_trace a,
                                                roundoff_trace b)
      -> roundoff_trace {
    auto const prior = a.operations < b.operations ? b.operations
                                                   : a.operations;
    return {a.magnitude + b.magnitude, prior + std::size_t{1}};
  }

  [[nodiscard]] friend constexpr auto operator-(roundoff_trace a,
                                                roundoff_trace b)
      -> roundoff_trace {
    auto const prior = a.operations < b.operations ? b.operations
                                                   : a.operations;
    return {a.magnitude + b.magnitude, prior + std::size_t{1}};
  }

  [[nodiscard]] friend constexpr auto operator-(roundoff_trace a)
      -> roundoff_trace {
    return a;
  }

  [[nodiscard]] friend constexpr auto operator*(roundoff_trace a,
                                                roundoff_trace b)
      -> roundoff_trace {
    return {a.magnitude * b.magnitude,
            a.operations + b.operations + std::size_t{1}};
  }
};

template <typename Bound, typename Roundoff>
[[nodiscard]] constexpr auto
summarize_trace(roundoff_trace<Bound, Roundoff> const &value)
    -> roundoff_trace<Bound, Roundoff> {
  return value;
}

template <split_complex_like T>
  requires requires(typename std::remove_cvref_t<T>::value_type const &part) {
    summarize_trace(part);
  }
[[nodiscard]] constexpr auto summarize_trace(T const &value) {
  auto const real = summarize_trace(value.real);
  auto const imag = summarize_trace(value.imag);
  auto const operations =
      real.operations < imag.operations ? imag.operations : real.operations;
  using summary_t = std::remove_cvref_t<decltype(real)>;
  return summary_t{real.magnitude + imag.magnitude, operations};
}

template <coefficient_polynomial_subject T>
  requires requires(polynomial_coefficient_t<T> const &coefficient) {
    summarize_trace(coefficient);
  }
[[nodiscard]] constexpr auto summarize_trace(T const &value) {
  using summary_t = decltype(summarize_trace(value[0]));
  auto summary = summary_t{};
  for (auto const &coefficient : value) {
    auto const next = summarize_trace(coefficient);
    summary.magnitude += next.magnitude;
    summary.operations = summary.operations < next.operations
                             ? next.operations
                             : summary.operations;
  }
  return summary;
}

template <typename ScalarTrace, typename X>
  requires complex<std::remove_cvref_t<X>> ||
           split_complex_like<std::remove_cvref_t<X>> ||
           coefficient_polynomial_subject<std::remove_cvref_t<X>> ||
           requires(X const &leaf) { ScalarTrace{leaf}; }
[[nodiscard]] constexpr auto trace_envelope(X const &value) {
  using value_type = std::remove_cvref_t<X>;
  if constexpr (coefficient_polynomial_subject<value_type>) {
    using coefficient_t = polynomial_coefficient_t<value_type>;
    using trace_coefficient_t = std::remove_cvref_t<decltype(
        trace_envelope<ScalarTrace>(std::declval<coefficient_t const &>()))>;
    using envelope_t =
        typename polynomial_subject_traits_t<value_type>::template rebind<
            trace_coefficient_t, polynomial_subject_traits_t<value_type>::degree>;
    auto envelope = envelope_t{};
    std::ranges::transform(value, std::ranges::begin(envelope),
                           [](auto const &coefficient) {
                             return trace_envelope<ScalarTrace>(coefficient);
                           });
    return envelope;
  } else if constexpr (complex<value_type>) {
    return split_complex{trace_envelope<ScalarTrace>(value.real()),
                         trace_envelope<ScalarTrace>(value.imag())};
  } else if constexpr (split_complex_like<value_type>) {
    return split_complex{trace_envelope<ScalarTrace>(value.real),
                         trace_envelope<ScalarTrace>(value.imag)};
  } else {
    return ScalarTrace{value};
  }
}

template <typename Value, typename ScalarTrace>
using trace_envelope_t = std::remove_cvref_t<decltype(
    trace_envelope<ScalarTrace>(std::declval<Value const &>()))>;

struct complex_radius_trace_domain {};

template <typename T>
concept scalar_radius_domain_value =
    arithmetic<std::remove_cvref_t<T>> ||
    (simd_like<std::remove_cvref_t<T>> &&
     !coefficient_polynomial_subject<std::remove_cvref_t<T>>);

template <typename ScalarTrace, scalar_radius_domain_value X>
[[nodiscard]] constexpr auto complex_radius_trace_argument(X const &xmax) {
  auto const radius = trace_envelope<ScalarTrace>(xmax);
  return split_complex<ScalarTrace>{radius, radius};
}

template <int Degree, typename Return, typename Coefficient, typename Bound,
          typename Roundoff, typename X>
  requires(Degree >= 0)
[[nodiscard]] constexpr auto outer_horner_rounding_ops(X const &xmax)
    -> std::size_t {
  using scalar_trace_t = roundoff_trace<Bound, Roundoff>;
  using trace_compute_t = trace_envelope_t<Return, scalar_trace_t>;
  using trace_coefficient_t = trace_envelope_t<Coefficient, scalar_trace_t>;
  auto const argument = trace_envelope<scalar_trace_t>(xmax);
  auto const coefficients = polynomial_t<trace_coefficient_t, Degree>{};
  auto const traced =
      horner_indexed<decltype(coefficients), decltype(argument),
                     trace_compute_t>(
          coefficients, argument,
          std::make_index_sequence<static_cast<std::size_t>(Degree)>{});
  return summarize_trace(traced).operations;
}

template <std::floating_point T>
[[nodiscard]] constexpr auto inflate_nonnegative_bound(T value,
                                                       int operation_budget)
    -> T {
  if (!(value >= T{})) {
    return std::numeric_limits<T>::infinity();
  }
  auto const slack = static_cast<T>(operation_budget) *
                     std::numeric_limits<T>::epsilon();
  if (!(slack < T{1})) {
    return std::numeric_limits<T>::infinity();
  }
  return (value + std::numeric_limits<T>::denorm_min()) / (T{1} - slack);
}

template <typename Value>
[[nodiscard]] constexpr auto motzkin_coefficient_residuals(
    Value leading, Value beta0, Value beta1, Value beta2, Value beta3,
    Value source_leading, Value c3, Value c2, Value c1, Value c0)
    -> std::array<Value, 5> {
  auto const two_beta0_plus_one = Value{2} * beta0 + Value{1};
  auto const x3 = leading * two_beta0_plus_one;
  auto const x2 =
      leading * (beta0 * (beta0 + Value{1}) + Value{2} * beta1 + beta2);
  auto const x1 =
      leading * (beta1 * two_beta0_plus_one + beta0 * beta2);
  auto const x0 = leading * (beta1 * (beta1 + beta2) + beta3);
  return {leading - source_leading, x3 - c3, x2 - c2, x1 - c1,
          x0 - c0};
}

template <std::floating_point T>
[[nodiscard]] constexpr auto motzkin_coefficient_error_certificate(
    T leading, T beta0, T beta1, T beta2, T beta3, T source_leading, T c3,
    T c2, T c1, T c0) -> std::array<T, 5> {
  auto const rounded = motzkin_coefficient_residuals(
      leading, beta0, beta1, beta2, beta3, source_leading, c3, c2, c1, c0);
  using trace_t = roundoff_trace<T, T>;
  auto const traced = motzkin_coefficient_residuals(
      trace_t{leading}, trace_t{beta0}, trace_t{beta1}, trace_t{beta2},
      trace_t{beta3}, trace_t{source_leading}, trace_t{c3}, trace_t{c2},
      trace_t{c1}, trace_t{c0});

  auto certificate = std::array<T, 5>{};
  for (auto i = std::size_t{}; i < certificate.size(); ++i) {
    auto const raw = magnitude_bound<T>(rounded[i]) +
                     traced[i].error_bound();
    // Account conservatively for construction of the trace magnitude, gamma,
    // residual addition, and the certificate arithmetic itself.
    certificate[i] = inflate_nonnegative_bound(raw, 32);
  }
  return certificate;
}

template <typename Algorithm>
using evaluation_scheme = ::polygnition::polynomial::evaluation_scheme<Algorithm>;

template <typename Algorithm, bool IdentityPrepare = true>
struct evaluation_scheme_base {
  using scheme_marker = void;
  static constexpr bool identity_prepare = IdentityPrepare;

  template <typename P>
    requires identity_prepare &&
             coefficient_polynomial_subject<std::remove_cvref_t<P>>
  [[nodiscard]] static constexpr decltype(auto) prepare(Algorithm,
                                                        P &&p) noexcept {
    return std::forward<P>(p);
  }

  // Compute names the coefficient embedding, not the final accumulator size.
  template <typename Rep, typename Var>
  using compute_type =
      coefficient_embedding_t<polynomial_coefficient_t<Rep>, Var>;
};

template <typename Algorithm>
concept has_evaluation_scheme = requires {
  typename evaluation_scheme<std::remove_cvref_t<Algorithm>>::scheme_marker;
};

template <typename Algorithm, typename P>
  requires has_evaluation_scheme<Algorithm> &&
           requires(Algorithm algorithm, P &&p) {
             evaluation_scheme<std::remove_cvref_t<Algorithm>>::prepare(
                 algorithm, std::forward<P>(p));
           }
[[nodiscard]] POLYGNITION_DETAIL_ALWAYS_INLINE constexpr decltype(auto)
scheme_prepare(Algorithm algorithm, P &&p) {
  return evaluation_scheme<std::remove_cvref_t<Algorithm>>::prepare(
      algorithm, std::forward<P>(p));
}

template <typename Algorithm, typename Rep, typename Var>
using scheme_compute_t =
    typename evaluation_scheme<std::remove_cvref_t<Algorithm>>::template
        compute_type<std::remove_cvref_t<Rep>, std::remove_cvref_t<Var>>;

enum class scheme_evaluation_path { checked };
template <scheme_evaluation_path, typename Algorithm, typename Compute, typename Rep, typename Var>
[[nodiscard]] consteval auto scheme_path_evaluable() -> bool {
  return requires(Rep &&rep, Var const &var) {
    evaluation_scheme<Algorithm>::template eval<Compute>(std::forward<Rep>(rep), var);
  };
}
template <scheme_evaluation_path, typename Algorithm, typename Compute, typename Rep, typename Var>
[[nodiscard]] constexpr decltype(auto) evaluate_scheme_path(Rep &&rep, Var const &var) {
  return evaluation_scheme<Algorithm>::template eval<Compute>(std::forward<Rep>(rep), var);
}

template <scheme_evaluation_path Path, typename Algorithm, typename Rep,
          typename Var>
  requires has_evaluation_scheme<Algorithm> &&
           requires { typename scheme_compute_t<Algorithm, Rep, Var>; } &&
           (scheme_path_evaluable<
                Path, Algorithm, scheme_compute_t<Algorithm, Rep, Var>, Rep,
                Var>())
[[nodiscard]] POLYGNITION_DETAIL_ALWAYS_INLINE constexpr auto
evaluate_prepared_via_scheme(Rep &&rep, Var const &var) {
  if constexpr (static_polynomial_subject<std::remove_cvref_t<Rep>> &&
                static_polynomial_subject<std::remove_cvref_t<Var>>) {
    constexpr auto kernel = []<typename Representation, typename Argument>(
                                Representation const &representation,
                                Argument const &argument) {
      using compute_t = scheme_compute_t<Algorithm, Representation, Argument>;
      return evaluate_scheme_path<Path, Algorithm, compute_t>(representation,
                                                               argument);
    };
    return constexpr_lifted<kernel>(rep, var);
  } else {
    using compute_t = scheme_compute_t<Algorithm, Rep, Var>;
    return evaluate_scheme_path<Path, Algorithm, compute_t>(
        std::forward<Rep>(rep), var);
  }
}

template <typename Algorithm, typename Subject, typename Var>
concept evaluation_scheme_for = has_evaluation_scheme<Algorithm> &&
    requires(Algorithm algorithm, Subject const &subject, Var const &var) {
      evaluate_prepared_via_scheme<scheme_evaluation_path::checked, Algorithm>(
          scheme_prepare(algorithm, subject), var);
    };

template <scheme_evaluation_path Path, typename Algorithm, typename Subject,
          typename Var>
  requires has_evaluation_scheme<Algorithm> && requires {
    evaluate_prepared_via_scheme<Path, Algorithm>(
        scheme_prepare(std::declval<Algorithm>(),
                       std::declval<Subject const &>()),
        std::declval<Var const &>());
  }
[[nodiscard]] POLYGNITION_DETAIL_ALWAYS_INLINE constexpr auto
evaluate_via_scheme(Algorithm algorithm, Subject const &subject,
                    Var const &var) {
  return evaluate_prepared_via_scheme<Path, Algorithm>(
      scheme_prepare(algorithm, subject), var);
}

template <>
struct evaluation_scheme_impl<algorithm::horner_t>
    : evaluation_scheme_base<algorithm::horner_t> {
  template <typename Compute, typename P, typename Var>
    requires horner_evaluable_as<Compute, P, Var>
  [[nodiscard]] POLYGNITION_DETAIL_ALWAYS_INLINE static constexpr auto
  eval(P const &p, Var const &x) {
    constexpr auto degree = polynomial_subject_traits_t<P>::degree;
    return horner_indexed<P, Var, Compute>(
        p, x, std::make_index_sequence<static_cast<std::size_t>(degree)>{});
  }
};

template <int K>
struct evaluation_scheme_impl<algorithm::dorn_t<K>>
    : evaluation_scheme_base<algorithm::dorn_t<K>> {
  template <typename Compute, typename P, typename Var>
    requires(K > 1) && dorn_evaluable_as<Compute, P, Var>
  [[nodiscard]] POLYGNITION_DETAIL_ALWAYS_INLINE static constexpr auto
  eval(P const &p, Var const &x) {
    return evaluate_dorn_as<K, Compute>(p, x);
  }
};

template <>
struct evaluation_scheme_impl<algorithm::estrin_t>
    : evaluation_scheme_base<algorithm::estrin_t> {
  template <typename Compute, typename P, typename Var>
    requires estrin_evaluable_as<Compute, P, Var>
  [[nodiscard]] POLYGNITION_DETAIL_ALWAYS_INLINE static constexpr auto
  eval(P const &p, Var const &x) {
    return estrin_eval_as<Compute>(p, x);
  }
};

template <>
struct evaluation_scheme_impl<algorithm::motzkin_t>
    : evaluation_scheme_base<algorithm::motzkin_t, false> {
  using trace_domain = complex_radius_trace_domain;

  template <typename P>
    requires motzkin_polynomial_is_preprocessable_v<std::remove_cvref_t<P>>
  [[nodiscard]] static constexpr auto prepare(algorithm::motzkin_t, P &&p) {
    constexpr auto kernel = []<typename Value>(Value const &value) {
      return ::polygnition::polynomial::preprocess_motzkin(value);
    };
    return constexpr_lifted<kernel>(p);
  }

  template <typename T>
  [[nodiscard]] static constexpr auto prepare(
      algorithm::motzkin_t, motzkin_preprocessed_t<T> const &pre) noexcept
      -> motzkin_preprocessed_t<T> const & {
    return pre;
  }

  template <typename Compute, typename T, typename Var>
    requires std::floating_point<T>
  [[nodiscard]] POLYGNITION_DETAIL_ALWAYS_INLINE static constexpr auto
  eval(motzkin_preprocessed_t<T> const &pre, Var const &x) {
    return evaluate_motzkin_as<Compute>(pre, x);
  }

  template <typename P, typename T, typename X>
    requires motzkin_polynomial_is_preprocessable_v<std::remove_cvref_t<P>>
  [[nodiscard]] static constexpr auto preparation_error_bound(
      P const &source, motzkin_preprocessed_t<T> const &pre, X const &xmax) {
    using bound_t = bound_scalar_join_t<T, X>;
    auto const coefficient_error = motzkin_coefficient_error_certificate(
        pre.leading, pre.beta0, pre.beta1, pre.beta2, pre.beta3, source[0],
        source[1], source[2], source[3], source[4]);
    using magnitude_trace_t = roundoff_trace<bound_t, bound_t>;
    auto const envelope = [&] {
      if constexpr (scalar_radius_domain_value<X>) {
        return complex_radius_trace_argument<magnitude_trace_t>(xmax);
      } else {
        return trace_envelope<magnitude_trace_t>(xmax);
      }
    }();
    auto const ax = summarize_trace(envelope).magnitude;
    auto error = static_cast<bound_t>(coefficient_error[0]);
    for (auto i = std::size_t{1}; i < coefficient_error.size(); ++i) {
      error = error * ax + static_cast<bound_t>(coefficient_error[i]);
    }
    return inflate_nonnegative_bound(error, 16);
  }
};

template <typename Algorithm, bool UnitNorm>
struct knuth_evaluation_scheme : evaluation_scheme_base<Algorithm> {
  using trace_domain = complex_radius_trace_domain;

  template <typename P>
    requires coefficient_polynomial_subject<std::remove_cvref_t<P>> &&
             arithmetic<polynomial_coefficient_t<std::remove_cvref_t<P>>>
  [[nodiscard]] static constexpr decltype(auto) prepare(Algorithm,
                                                        P &&p) noexcept {
    return std::forward<P>(p);
  }

  template <typename Compute, typename P, typename Var>
    requires coefficient_polynomial_subject<P> &&
             arithmetic<polynomial_coefficient_t<P>> &&
             complex_lattice_value<std::remove_cvref_t<Compute>> &&
             complex_lattice_value<std::remove_cvref_t<Var>>
  [[nodiscard]] POLYGNITION_DETAIL_ALWAYS_INLINE static constexpr auto
  eval(P const &p, Var const &z) {
    using component_t = typename Compute::value_type;
    auto const y = knuth_split_components<P, component_t, UnitNorm, true>(
        p, lift_coefficient<component_t>(value_real_part(z)),
        lift_coefficient<component_t>(value_imag_part(z)));
    return Compute{y.real, y.imag};
  }
};

template <>
struct evaluation_scheme_impl<algorithm::knuth_t>
    : knuth_evaluation_scheme<algorithm::knuth_t, false> {};

// Explicit domain promise: the argument satisfies real(z)² + imag(z)² = 1.
// Rounded off-circle coordinates introduce a separate model/input error.
template <>
struct evaluation_scheme_impl<algorithm::knuth_unit_circle_t>
    : knuth_evaluation_scheme<algorithm::knuth_unit_circle_t, true> {};

template <typename Algorithm>
concept complex_radius_trace_scheme = std::same_as<
    typename evaluation_scheme<std::remove_cvref_t<Algorithm>>::trace_domain,
    complex_radius_trace_domain>;

template <typename Algorithm, typename ScalarTrace, typename X>
[[nodiscard]] constexpr auto trace_argument(X const &xmax) {
  if constexpr (complex_radius_trace_scheme<Algorithm> &&
                scalar_radius_domain_value<X>) {
    return complex_radius_trace_argument<ScalarTrace>(xmax);
  } else {
    return trace_envelope<ScalarTrace>(xmax);
  }
}

template <typename Algorithm, typename Rep, typename X>
  requires has_evaluation_scheme<Algorithm> && requires {
    typename scheme_compute_t<Algorithm, Rep, X>;
    typename error_scalar_t<scheme_compute_t<Algorithm, Rep, X>>;
    typename bound_scalar_join_t<scheme_compute_t<Algorithm, Rep, X>, X>;
  } && std::floating_point<
           error_scalar_t<scheme_compute_t<Algorithm, Rep, X>>>
struct scheme_trace_context {
  using compute_type = scheme_compute_t<Algorithm, Rep, X>;
  using bound_type = bound_scalar_join_t<compute_type, X>;
  using roundoff_type = error_scalar_t<compute_type>;
  using scalar_trace_type = roundoff_trace<bound_type, roundoff_type>;
  using trace_compute_type = std::conditional_t<
      complex_radius_trace_scheme<Algorithm> &&
          scalar_radius_domain_value<X>,
      split_complex<scalar_trace_type>,
      trace_envelope_t<compute_type, scalar_trace_type>>;
  using trace_argument_type = decltype(
      trace_argument<Algorithm, scalar_trace_type>(std::declval<X const &>()));
};

template <typename Rep>
concept constant_representation =
    polynomial_subject<std::remove_cvref_t<Rep>> &&
    (polynomial_subject_traits_t<std::remove_cvref_t<Rep>>::degree == 0);

template <typename Algorithm, typename Rep, typename X>
  requires has_evaluation_scheme<Algorithm> && requires {
    typename scheme_trace_context<Algorithm, Rep, X>::trace_compute_type;
    typename scheme_trace_context<Algorithm, Rep, X>::trace_argument_type;
  } &&
  requires(Rep const &rep,
           typename scheme_trace_context<Algorithm, Rep, X>::trace_argument_type
               &trace) {
    {
      summarize_trace(
          evaluation_scheme<std::remove_cvref_t<Algorithm>>::template eval<
              typename scheme_trace_context<
                  Algorithm, Rep, X>::trace_compute_type>(rep, trace))
    } -> std::same_as<typename scheme_trace_context<
        Algorithm, Rep, X>::scalar_trace_type>;
  }
[[nodiscard]] constexpr auto scheme_trace_error_bound(Algorithm,
                                                      Rep const &rep,
                                                      X const &xmax) {
  using context_t = scheme_trace_context<Algorithm, Rep, X>;
  using scheme_t = evaluation_scheme<std::remove_cvref_t<Algorithm>>;
  auto const argument = [&] {
    if constexpr (constant_representation<Rep>) {
      return typename context_t::trace_argument_type{};
    } else {
      return trace_argument<Algorithm,
                            typename context_t::scalar_trace_type>(xmax);
    }
  }();
  auto const traced =
      scheme_t::template eval<typename context_t::trace_compute_type>(rep,
                                                                       argument);
  return summarize_trace(traced).error_bound();
}

template <typename Algorithm, typename Rep, typename X>
  requires has_evaluation_scheme<Algorithm> &&
           (requires(Algorithm algorithm, Rep const &rep, X const &xmax) {
             evaluation_scheme<std::remove_cvref_t<Algorithm>>::error_bound(
                 algorithm, rep, xmax);
           } || requires(Algorithm algorithm, Rep const &rep, X const &xmax) {
             scheme_trace_error_bound(algorithm, rep, xmax);
           })
[[nodiscard]] constexpr auto scheme_error_bound(Algorithm algorithm,
                                                Rep const &rep,
                                                X const &xmax) {
  using scheme_t = evaluation_scheme<std::remove_cvref_t<Algorithm>>;
  if constexpr (requires { scheme_t::error_bound(algorithm, rep, xmax); }) {
    return scheme_t::error_bound(algorithm, rep, xmax);
  } else {
    return scheme_trace_error_bound(algorithm, rep, xmax);
  }
}

template <typename Algorithm, typename Subject>
[[nodiscard]] consteval auto scheme_prepare_is_identity() -> bool {
  using scheme_t = evaluation_scheme<std::remove_cvref_t<Algorithm>>;
  if constexpr (requires { scheme_t::identity_prepare; }) {
    if constexpr (scheme_t::identity_prepare) {
      return true;
    }
  }
  if constexpr (requires(Algorithm algorithm, Subject const &subject) {
                  scheme_prepare(algorithm, subject);
                }) {
    using prepared_result_t = decltype(
        scheme_prepare(std::declval<Algorithm>(),
                       std::declval<Subject const &>()));
    return std::is_lvalue_reference_v<prepared_result_t> &&
           std::same_as<std::remove_cvref_t<prepared_result_t>,
                        std::remove_cvref_t<Subject>>;
  } else {
    return false;
  }
}

template <typename Algorithm, typename Subject, typename X>
concept bounded_scheme_for = has_evaluation_scheme<Algorithm> &&
    requires(Algorithm algorithm, Subject const &subject, X const &xmax) {
      scheme_error_bound(algorithm, scheme_prepare(algorithm, subject), xmax);
    } &&
    (scheme_prepare_is_identity<Algorithm, Subject>() ||
     requires(Algorithm algorithm, Subject const &subject, X const &xmax) {
       evaluation_scheme<std::remove_cvref_t<Algorithm>>::
           preparation_error_bound(subject,
                                   scheme_prepare(algorithm, subject), xmax);
     });

template <typename Algorithm, typename Subject, typename X>
  requires bounded_scheme_for<Algorithm, Subject, X>
[[nodiscard]] constexpr auto bound_via_scheme(Algorithm algorithm,
                                              Subject const &subject,
                                              X const &xmax) {
  return [&]<typename Rep>(Rep &&rep) {
    using scheme_t = evaluation_scheme<std::remove_cvref_t<Algorithm>>;
    auto const execution_error = scheme_error_bound(algorithm, rep, xmax);
    if constexpr (requires {
                    scheme_t::preparation_error_bound(subject, rep, xmax);
                  }) {
      auto const combined = execution_error +
                            scheme_t::preparation_error_bound(subject, rep,
                                                              xmax);
      return inflate_nonnegative_bound(combined, 4);
    } else {
      static_assert(scheme_prepare_is_identity<Algorithm, Subject>());
      return execution_error;
    }
  }(scheme_prepare(algorithm, subject));
}

template <typename P, typename X>
  requires coefficient_polynomial_subject<P> && horner_evaluable_at<P, X> &&
           std::floating_point<scalar_component_t<eval_result_t<P, X>>>
[[nodiscard]] constexpr auto compensated_error_bound(P const &p,
                                                     X const &xmax) {
  using bound_t = error_bound_value_t<P, X>;
  using roundoff_t = error_scalar_t<eval_result_t<P, X>>;
  constexpr auto degree = polynomial_subject_traits_t<P>::degree;
  if constexpr (degree == 0) {
    (void)xmax;
    return roundoff_trace<bound_t, roundoff_t>{coefficient_by_degree<0>(p)}
        .error_bound();
  } else {
    auto const gamma_2n = gamma<bound_t, roundoff_t>(
        static_cast<std::size_t>(2 * degree));
    return (unit_roundoff<bound_t, roundoff_t>() + (gamma_2n * gamma_2n)) *
           polynomial_value_bound<bound_t>(p, xmax);
  }
}

template <typename Bound> struct value_and_error_bound {
  Bound value{};
  Bound error{};
};

template <typename Bound, typename Selector, typename P, typename X,
          typename... Remaining>
[[nodiscard]] constexpr auto multivariate_coefficient_bounds(
    Selector const &coefficient_selector, P const &p, X const &xmax,
    Remaining const &...remaining)
    -> value_and_error_bound<Bound> {
  auto const ax = magnitude_bound<Bound>(xmax);
  auto const coefficient_bounds = [&](auto const &coeff) {
    return value_and_error_bound<Bound>{
        .value = polynomial_value_bound<Bound>(coeff, remaining...),
        .error = static_cast<Bound>(
            error_bound(coefficient_selector, coeff, remaining...))};
  };
  return coefficient_horner_fold(
      p, coefficient_bounds,
      [&](value_and_error_bound<Bound> accum, auto const &coeff) {
        auto const next = coefficient_bounds(coeff);
        return value_and_error_bound<Bound>{
            .value = (accum.value * ax) + next.value,
            .error = (accum.error * ax) + next.error};
      });
}

template <typename Selector, typename P, typename X, typename... Remaining>
  requires supports_selected_multivariate_evaluation<Selector, P, X,
                                                     Remaining...> &&
           std::floating_point<scalar_component_t<
               selected_multivariate_polynomial_result_t<
                   Selector, P, X, Remaining...>>>
[[nodiscard]] constexpr auto multivariate_error_bound(
    Selector const &coefficient_selector, P const &p, X const &xmax,
    Remaining const &...remaining) {
  constexpr auto degree = polynomial_subject_traits_t<P>::degree;
  if constexpr (degree == 0) {
    (void)xmax;
    return error_bound(coefficient_selector, coefficient_by_degree<0>(p),
                       remaining...);
  } else {
    using return_t = selected_multivariate_polynomial_result_t<
        Selector, P, X, Remaining...>;
    using coefficient_t = selected_multivariate_inner_result_t<
        Selector, polynomial_coefficient_t<P>, Remaining...>;
    using roundoff_t = error_scalar_t<return_t>;
    using bound_t = error_bound_value_t<P, X, Remaining...>;
    auto const ops = outer_horner_rounding_ops<degree, return_t, coefficient_t,
                                                bound_t, roundoff_t>(xmax);
    auto const bounds = multivariate_coefficient_bounds<bound_t>(
        coefficient_selector, p, xmax, remaining...);
    return bounds.error +
           (gamma<bound_t, roundoff_t>(ops) * (bounds.value + bounds.error));
  }
}

template <typename T> struct eft_pair {
  T value;
  T error;
};

template <typename T> [[nodiscard]] constexpr auto splitter() -> T {
  static_assert(std::numeric_limits<T>::radix == 2,
                "two_prod splitting requires a binary floating-point type");
  constexpr auto split_bits = (std::numeric_limits<T>::digits + 1) / 2;
  auto value = T{1};
  for (auto i = 0; i < split_bits; ++i) {
    value *= T{2};
  }
  return value + T{1};
}

template <typename T> [[nodiscard]] constexpr auto split(T a) -> eft_pair<T> {
  auto const c = splitter<T>() * a;
  auto const abig = c - a;
  auto const high = c - abig;
  auto const low = a - high;
  return {.value = high, .error = low};
}

template <typename T>
[[nodiscard]] constexpr auto two_sum(T a, T b) -> eft_pair<T> {
  auto const s = a + b;
  auto const bb = s - a;
  auto const err = (a - (s - bb)) + (b - bb);
  return {.value = s, .error = err};
}

template <typename T>
[[nodiscard]] constexpr auto two_prod(T a, T b) -> eft_pair<T> {
  auto const p = a * b;
  if constexpr (polygnition::fma_is_fused_v<T>) {
    if (!std::is_constant_evaluated()) {
      return {.value = p, .error = polygnition::fma(a, b, -p)};
    }
  }

  auto const as = split(a);
  auto const bs = split(b);
  auto const err = ((as.value * bs.value - p) + as.value * bs.error +
                    as.error * bs.value) +
                   as.error * bs.error;
  return {.value = p, .error = err};
}

template <typename P, typename Var, typename Return, std::size_t... I>
[[nodiscard]] constexpr auto compensated_horner_indexed(
    P const &p, Var const &x, std::index_sequence<I...>) -> Return {
  if constexpr (sizeof...(I) == 0) {
    (void)x;
    return lift_coefficient<Return>(p[0]);
  } else {
    auto r = lift_coefficient<Return>(p[0]);
    auto e = Return{};
    auto const xc = lift_coefficient<Return>(x);
    ([&] {
      auto const product = two_prod(r, xc);
      auto const sum = two_sum(product.value,
                               lift_coefficient<Return>(p[I + 1]));
      e = polygnition::fma(e, xc, product.error + sum.error);
      r = sum.value;
    }(),
     ...);
    return r + e;
  }
}

template <>
struct evaluation_scheme_impl<algorithm::compensated_t>
    : evaluation_scheme_base<algorithm::compensated_t> {
  template <typename Compute, typename P, typename Var>
    requires coefficient_polynomial_subject<P> && arithmetic<Var> &&
             std::floating_point<Compute>
  [[nodiscard]] static constexpr auto eval(P const &p, Var const &x) {
    constexpr auto degree = polynomial_subject_traits_t<P>::degree;
    return compensated_horner_indexed<P, Var, Compute>(
        p, x, std::make_index_sequence<static_cast<std::size_t>(degree)>{});
  }

  template <typename P, typename X>
    requires requires(P const &p, X const &xmax) {
      compensated_error_bound(p, xmax);
    }
  [[nodiscard]] static constexpr auto error_bound(algorithm::compensated_t,
                                                  P const &p, X const &xmax) {
    return compensated_error_bound(p, xmax);
  }
};

} // namespace detail

template <typename Algorithm, typename P, typename X>
  requires detail::executable_algorithm<Algorithm> &&
           detail::bounded_scheme_for<Algorithm, P, X>
[[nodiscard]] constexpr auto tag_invoke(error_bound_t, Algorithm algorithm,
                                        P const &p, X const &xmax) {
  return detail::bound_via_scheme(algorithm, p, xmax);
}

template <typename P, typename X, typename... Remaining>
  requires requires(P const &p, X const &xmax, Remaining const &...remaining) {
    detail::multivariate_error_bound(tuned<target::configured>, p, xmax,
                                    remaining...);
  }
[[nodiscard]] constexpr auto tag_invoke(error_bound_t,
                                        algorithm::multivariate_horner_t,
                                        P const &p, X const &xmax,
                                        Remaining const &...remaining) {
  return detail::multivariate_error_bound(tuned<target::configured>, p, xmax,
                                          remaining...);
}

template <typename Algorithm, typename P, typename V>
  requires detail::executable_algorithm<Algorithm> &&
           detail::evaluation_scheme_for<Algorithm, P,
                                         std::remove_cvref_t<V>>
[[nodiscard]] POLYGNITION_DETAIL_ALWAYS_INLINE constexpr auto
tag_invoke(evaluate_t, Algorithm algorithm, P const &p, V &&v) {
  return detail::evaluate_via_scheme<detail::scheme_evaluation_path::checked>(
      algorithm, p, std::forward<V>(v));
}

template <typename P, typename Var, typename... Remaining>
  requires detail::supports_multivariate_evaluation<
      P, std::remove_cvref_t<Var>, std::remove_cvref_t<Remaining>...>
[[nodiscard]] constexpr auto
tag_invoke(evaluate_t, algorithm::multivariate_horner_t, P const &p, Var &&x,
           Remaining &&...remaining) {
  return detail::evaluate_multivariate(tuned<target::configured>, p, x,
                                       remaining...);
}

} // namespace polygnition::polynomial

namespace polygnition::polynomial {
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

namespace polygnition::polynomial {

// NOTE: polynomial_t{cₙ, …, c₀}; deduction guide
template <class T, class... U>
polynomial_t(T, U...) -> polynomial_t<std::common_type_t<T, U...>, sizeof...(U)>;

template <auto... Cs>
  requires(sizeof...(Cs) > 0)
[[nodiscard]] consteval auto literal() {
  using value_type = std::common_type_t<decltype(Cs)...>;
  return static_poly<polynomial_t<value_type, sizeof...(Cs) - 1>{
      static_cast<value_type>(Cs)...}>{};
}
} // namespace polygnition::polynomial

// Keep the Knuth-Eve tag, scheme, and selection traits visible together in every
// translation unit that includes the core header.  The header includes this file
// when used directly; #pragma once makes the cycle harmless.
#include "polygnition/knuth_eve.hpp"

namespace std {

template <typename T, int N>
struct tuple_size<::polygnition::polynomial::polynomial_t<T, N>>
    : integral_constant<size_t, N + 1> {};

template <size_t I, typename T, int N>
struct tuple_element<I, ::polygnition::polynomial::polynomial_t<T, N>> {
  using type = T;
};

template <::polygnition::polynomial::polynomial_t P>
struct tuple_size<::polygnition::polynomial::static_poly<P>>
    : integral_constant<
          size_t,
          static_cast<size_t>(
              ::polygnition::polynomial::static_poly<P>::degree + 1)> {};

template <size_t I, ::polygnition::polynomial::polynomial_t P>
struct tuple_element<I, ::polygnition::polynomial::static_poly<P>> {
  using type = typename ::polygnition::polynomial::static_poly<P>::value_type;
};
} // namespace std
