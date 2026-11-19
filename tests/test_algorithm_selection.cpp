#include <array>
#include <boost/ut.hpp>
#include <climits>
#include <cmath>
#include <complex>
#include <cstdint>
#include <iterator>
#include <limits>
#include <numeric>
#include <polygnition/dev/helpers.hpp>
#include <polygnition/poly.hpp>
#include <ranges>
#include <type_traits>
#include <utility>

namespace poly = polygnition::polynomial;
namespace dev = polygnition::dev;
namespace ut = boost::ut;

namespace {
template <int N, std::size_t... I>
[[nodiscard]] consteval auto static_floating_poly_impl(std::index_sequence<I...>) {
  return poly::literal<static_cast<double>(I + 1)...>();
}

template <int N> [[nodiscard]] consteval auto static_floating_poly() {
  return static_floating_poly_impl<N>(std::make_index_sequence<static_cast<std::size_t>(N + 1)>{});
}

template <typename P, typename V, typename Expected>
inline constexpr bool selects = std::is_same_v<poly::selected_algorithm_t<P, V>, Expected>;

template <int N>
using floating_t = poly::polynomial_t<double, N>;
template <int N>
using complex_t = poly::polynomial_t<std::complex<double>, N>;

using safe_quartic_t = decltype(poly::literal<1.0, 2.0, 3.0, 4.0, 5.0>());
static_assert(poly::detail::polynomial_subject<safe_quartic_t>);
static_assert(poly::detail::coefficient_polynomial_subject<safe_quartic_t>);
static_assert(poly::detail::graded_polynomial_operand<safe_quartic_t>);
static_assert(poly::detail::polynomial_subject_traits_t<safe_quartic_t>::kind ==
              poly::detail::subject_kind::ring_polynomial);
static_assert(std::same_as<typename poly::detail::polynomial_subject_traits_t<
                              safe_quartic_t>::grading,
                           poly::detail::extend_grading>);
static_assert(
    poly::detail::motzkin_polynomial_is_preprocessable_v<safe_quartic_t>);
static_assert(poly::detail::motzkin_polynomial_is_safe<safe_quartic_t>());

// A widened conditioning estimate must not hide overflow while preparing the
// actual coefficient type, nor make the automatic call ill-formed itself.
constexpr auto subnormal_quartic =
    poly::literal<1.621e-43f, -9.271e-43f, 2.6731e-42f, -4.1442e-42f,
                  1.0e-40f>();
static_assert(
    !selects<decltype(subnormal_quartic), float, poly::algorithm::motzkin_t>);
static_assert(subnormal_quartic(0.0f) == subnormal_quartic.coeff<0>());

template <std::floating_point T>
consteval auto overflowing_quartic_preparation_falls_back() -> bool {
  constexpr auto p =
      poly::literal<std::numeric_limits<T>::min(),
                    std::numeric_limits<T>::max() / T{2}, T{3}, T{4}, T{5}>();
  return !selects<decltype(p), T, poly::algorithm::motzkin_t> && p(T{}) == T{5};
}
static_assert(overflowing_quartic_preparation_falls_back<float>());
static_assert(overflowing_quartic_preparation_falls_back<double>());
static_assert(overflowing_quartic_preparation_falls_back<long double>());

constexpr auto safe_quartic_beta =
    poly::detail::motzkin_beta_chain(1.0, 2.0, 3.0, 4.0, 5.0);
constexpr auto safe_quartic_preprocessed =
    poly::preprocess_motzkin(safe_quartic_t{});
static_assert(safe_quartic_preprocessed.beta0 == safe_quartic_beta.beta0);
static_assert(safe_quartic_preprocessed.beta1 == safe_quartic_beta.beta1);
static_assert(safe_quartic_preprocessed.beta2 == safe_quartic_beta.beta2);
static_assert(safe_quartic_preprocessed.beta3 == safe_quartic_beta.beta3);
static_assert(poly::detail::polynomial_subject<
              decltype(safe_quartic_preprocessed)>);
static_assert(!poly::detail::coefficient_polynomial_subject<
              decltype(safe_quartic_preprocessed)>);
static_assert(!poly::detail::graded_polynomial_operand<
              decltype(safe_quartic_preprocessed)>);
static_assert(poly::detail::polynomial_subject_traits_t<
                  decltype(safe_quartic_preprocessed)>::kind ==
              poly::detail::subject_kind::preprocessed_evaluatable);
static_assert(std::is_same_v<
              poly::selected_algorithm_t<decltype(safe_quartic_preprocessed), double>,
              poly::algorithm::motzkin_t>);
using zero_leading_quartic_t =
    decltype(poly::literal<0.0, 1.0, 2.0, 3.0, 4.0>());
static_assert(!poly::detail::motzkin_polynomial_is_preprocessable_v<
              zero_leading_quartic_t>);
static_assert(!poly::detail::motzkin_polynomial_is_safe<zero_leading_quartic_t>());
static_assert(selects<decltype(poly::literal<0.0, 1.0, 2.0, 3.0, 4.0>()),
                      double,
                      poly::selected_algorithm_t<floating_t<3>, double>>);
static_assert(selects<decltype(poly::literal<1.0, 2.0, 3.0, 4.0, 5.0>()),
                      double, poly::algorithm::motzkin_t>);
static_assert(selects<decltype(poly::literal<1.0, 3.0, 2.0, -100000000.0,
                                             -20000000000000000.0>()),
                      double,
                      poly::selected_algorithm_t<floating_t<4>, double>>);
static_assert(poly::detail::motzkin_polynomial_is_preprocessable_v<floating_t<4>>);
static_assert(!poly::detail::motzkin_polynomial_is_safe<floating_t<4>>());
static_assert(selects< floating_t<1>,
                          std::complex<double>, poly::algorithm::horner_t>);
static_assert(selects< floating_t<2>,
                          std::complex<double>, poly::algorithm::horner_t>);
static_assert(selects< floating_t<2>,
                          std::complex<float>, poly::algorithm::horner_t>);
static_assert(selects< floating_t<3>,
                          std::complex<double>, poly::algorithm::horner_t>);
static_assert(selects< floating_t<4>,
                          std::complex<double>, poly::algorithm::knuth_t>);
static_assert(selects<
                          poly::polynomial_t<std::int64_t, 3>,
                          std::complex<double>, poly::algorithm::horner_t>);
static_assert(std::is_same_v<
              poly::detail::eval_result_t<floating_t<2>, std::complex<float>>,
              std::complex<double>>);
static_assert(requires(floating_t<2> p, std::complex<float> z) {
  { p(z) } -> std::same_as<std::complex<double>>;
});
static_assert(selects<
                          poly::polynomial_t<std::int64_t, 4>,
                          std::complex<double>, poly::algorithm::knuth_t>);
static_assert(selects<decltype(poly::literal<1.0f, 2.0f, 3.0f, 4.0f, 5.0f>()),
                      float, poly::algorithm::motzkin_t>);
// The first matching Knuth row cannot evaluate a real argument. Continue to
// Horner, then stop before instantiating the invalid strategy after it.
namespace lazy_selection {
namespace d = poly::detail;
using subject = floating_t<4>;
constexpr auto invalid_strategy = static_cast<d::strategy_category>(999);
using scalar_key = d::selection_key<subject, double, poly::evaluation_intent::latency>;
static_assert(!d::tuning_table<>::try_select_valid_choice<scalar_key, subject, double>());
using scalar_table = d::tuning_table<
    d::floating_latency_row(0, d::any_degree, d::strategy_category::knuth, 0),
    d::floating_latency_row(0, d::any_degree, d::strategy_category::horner, 0),
    d::floating_latency_row(0, d::any_degree, invalid_strategy, 0)>;
static_assert(scalar_table::try_select_valid_choice<scalar_key, subject, double>()
                  ->strategy == d::strategy_category::horner);
} // namespace lazy_selection


// A scalar point uses the latency bands. Four independent points use the
// throughput bands even though both arguments contain the same scalar type.
static_assert(selects<floating_t<12>, double, poly::algorithm::horner_t>);
static_assert(selects<floating_t<12>, polygnition::lanes<double, 4>,
                      poly::algorithm::dorn_t<4>>);
static_assert(selects<floating_t<20>, double, poly::algorithm::dorn_t<4>>);
template <int N> [[nodiscard]] consteval auto check_degree_selection() {
  using static_floating_t = decltype(static_floating_poly<N>());
  using runtime_floating_t = poly::polynomial_t<double, N>;
  using integral_t = poly::polynomial_t<std::int64_t, N>;
  using modular_t = poly::polynomial_t<std::uint32_t, N>;
  using complex_t = poly::polynomial_t<std::complex<double>, N>;
  using z_t = std::complex<double>;

  if constexpr (N == 4) {
    static_assert(selects<static_floating_t, double, poly::algorithm::motzkin_t>);
  }

  static_assert(selects<integral_t, std::int64_t, poly::algorithm::horner_t>);
  static_assert(selects<modular_t, std::uint32_t, poly::algorithm::horner_t>);
  static_assert(selects<complex_t, double, poly::algorithm::horner_t>);

  using expected_complex = std::conditional_t<
      (N < 4), poly::algorithm::horner_t, poly::algorithm::knuth_t>;
  static_assert(selects<runtime_floating_t, z_t, expected_complex>);
  static_assert(selects<static_floating_t, z_t, expected_complex>);
  static_assert(selects<integral_t, z_t, expected_complex>);
  static_assert(selects<modular_t, z_t, expected_complex>);
  return true;
}

template <int... N>
[[nodiscard]] consteval auto check_selection(std::integer_sequence<int, N...>) {
  return (check_degree_selection<N>() and ...);
}
static_assert(check_selection(std::make_integer_sequence<int, 15>{}));

template <std::size_t I, typename Return, typename P, typename Var>
[[nodiscard]] constexpr auto reference_horner_impl(P const &p, Var const &x,
                                                   Return const &accum)
    -> Return {
  if constexpr (I == static_cast<std::size_t>(P::degree + 1)) {
    return accum;
  } else {
    return reference_horner_impl<I + 1, Return>(
        p, x,
        (accum * x) + static_cast<Return>(p[I]));
  }
}

template <typename Return, typename P, typename Var>
  requires poly::detail::coefficient_polynomial_subject<P>
[[nodiscard]] constexpr auto reference_horner(P const &p, Var const &x)
    -> Return {
  return reference_horner_impl<1, Return>(p, x,
                                          static_cast<Return>(p[0]));
}

template <typename T>
[[nodiscard]] constexpr auto close_enough(T const &a, T const &b) -> bool { return a == b; }
[[nodiscard]] auto close_enough(double a, double b) -> bool { return std::abs(a - b) <= 1e-10; }
[[nodiscard]] auto close_enough(std::complex<double> a, std::complex<double> b) -> bool { return std::abs(a - b) <= 1e-9; }

template <int N> [[nodiscard]] constexpr auto check_degree_values() -> bool {
  auto const static_floating = static_floating_poly<N>();
  auto const runtime_floating = dev::iota_poly<double, N>();
  auto const integral = dev::iota_poly<std::int64_t, N>();
  auto const modular = dev::iota_poly<std::uint32_t, N>();
  auto const complex_coeff = dev::iota_poly<std::complex<double>, N>({1.0, -0.25}, {0.5, 0.125});
  auto const x = 0.875;
  auto const i = std::int64_t{2};
  auto const u = std::uint32_t{7};
  auto const z = std::complex<double>{0.75, -0.3125};
  return close_enough(static_floating(x), reference_horner<double>(static_floating, x)) and
         close_enough(runtime_floating(x), reference_horner<double>(runtime_floating, x)) and
         close_enough(integral(i), reference_horner<std::int64_t>(integral, i)) and
         close_enough(modular(u), reference_horner<std::uint32_t>(modular, u)) and
         close_enough(complex_coeff(x), reference_horner<std::complex<double>>(complex_coeff, x)) and
         close_enough(static_floating(z), reference_horner<std::complex<double>>(static_floating, z)) and
         close_enough(runtime_floating(z), reference_horner<std::complex<double>>(runtime_floating, z)) and
         close_enough(integral(z), reference_horner<std::complex<double>>(integral, z)) and
         close_enough(modular(z), reference_horner<std::complex<double>>(modular, z)) and
         close_enough(complex_coeff(z), reference_horner<std::complex<double>>(complex_coeff, z));
}

template <int... N>
[[nodiscard]] constexpr auto check_values(std::integer_sequence<int, N...>) { return (check_degree_values<N>() and ...); }
} // namespace

int main() {
  ut::test("automatic_low_degree_selection_matrix") = [] {
    ut::expect(check_values(std::make_integer_sequence<int, 15>{}));
  };
}
