#include <algorithm>
#include <boost/ut.hpp>
#include <complex>
#include <polygnition/arithmetic.hpp>
#include <limits>
#include <polygnition/poly.hpp>
#include <span>
#include <type_traits>

namespace poly = polygnition::polynomial;
namespace ut = boost::ut;

template <typename P>
concept coefficient_assignable = requires(P p) {
  p[std::size_t{}] = typename P::value_type{};
};

// make sure it remains lightweight
static_assert(std::is_aggregate_v<poly::polynomial_t<double, 0>>);
static_assert(coefficient_assignable<poly::polynomial_t<double, 2>>);
static_assert(!coefficient_assignable<decltype(poly::literal<1.0, 2.0>())>);
static_assert(std::is_empty_v<decltype(poly::literal<1.0, 2.0, 3.0>())>);
static_assert(sizeof(decltype(poly::literal<1.0, 2.0, 3.0>())) == 1);
// Reusing one empty interface base would add padding at each nested level.
using dense_linear = poly::polynomial_t<double, 1>;
using dense_bilinear = poly::polynomial_t<dense_linear, 1>;
using dense_trilinear = poly::polynomial_t<dense_bilinear, 1>;
static_assert(sizeof(dense_bilinear) == 4 * sizeof(double));
static_assert(sizeof(dense_trilinear) == 8 * sizeof(double));
static_assert(polygnition::is_complex_v<std::complex<double> const &>);
static_assert(polygnition::complex<std::complex<double>>);
static_assert(polygnition::complex<std::complex<double> const &>);
static_assert(!polygnition::is_complex_v<double>);
static_assert(!polygnition::complex<double>);
static_assert(poly::literal<1.0, 2.0, 3.0>()[1] == 2.0);
static_assert(poly::literal<1.0, 2.0, 3.0>().coeff<2>() == 1.0);
static_assert(poly::literal<1.0, 2.0, 3.0>().coeff<0>() == 3.0);
static_assert(poly::literal<1.0, 2.0, 3.0>().coeff(1) == 2.0);
static_assert(poly::literal<1.0, 2.0, 3.0>().coeff(3) == 0.0);
static_assert(poly::literal<1.0, 2.0, 3.0>().coeff(99) == 0.0);
static_assert(std::is_same_v<poly::selected_algorithm_t<
                                 poly::polynomial_t<double, 2>, double>,
                             poly::algorithm::horner_t>);
static_assert(std::is_same_v<std::remove_cvref_t<decltype(poly::automatic)>,
                             poly::algorithm::tuned_t<
                                 polygnition::target::configured>>);
static_assert(std::is_same_v<
              poly::selected_algorithm_t<
                  decltype(poly::literal<1.0, 2.0, 3.0, 4.0, 5.0>()), double>,
              poly::algorithm::motzkin_t>);
static_assert(
    std::is_same_v<poly::selected_algorithm_t<
                       poly::polynomial_t<double, 2>, std::complex<double>>,
                   poly::algorithm::horner_t>);
// These are generic-profile tuning choices, not cross-profile API guarantees.
static_assert(std::is_same_v<poly::selected_algorithm_t_for<
                                 polygnition::target::profile::generic,
                                 poly::polynomial_t<double, 12>, double>,
                             poly::algorithm::horner_t>);
static_assert(
    std::is_same_v<
        poly::selected_algorithm_t<poly::polynomial_t<int, 64>, int>,
        poly::algorithm::horner_t>);
static_assert(std::is_same_v<poly::selected_algorithm_t_for<
                                 polygnition::target::profile::generic,
                                 poly::polynomial_t<std::complex<double>, 5>,
                                 std::complex<double>>,
                             poly::algorithm::horner_t>);
static_assert(poly::literal<0.0>().degree == 0);
static_assert(poly::degree(poly::literal<1.0, 2.0, 3.0>()) == 2);

using scalar_quadratic_t = poly::polynomial_t<double, 2>;
using inner_quadratic_t = poly::polynomial_t<double, 2>;
using multivariate_quadratic_t = poly::polynomial_t<inner_quadratic_t, 2>;
using runtime_quartic_t = poly::polynomial_t<double, 4>;
using static_quadratic_t = decltype(poly::literal<1.0, 2.0, 3.0>());
using static_quartic_t = decltype(poly::literal<1.0, -2.0, 3.0, -4.0, 5.0>());
using static_zero_leading_quartic_t =
    decltype(poly::literal<0.0, -2.0, 3.0, -4.0, 5.0>());
using complex_coeff_quadratic_t =
    poly::polynomial_t<std::complex<double>, 2>;

struct unsupported_argument {};

struct multiply_only_argument {};
struct multiply_only_product {};
struct multiply_only_coefficient {};

[[nodiscard]] constexpr auto operator*(multiply_only_coefficient,
                                       multiply_only_argument)
    -> multiply_only_product {
  return {};
}

using multiply_only_polynomial_t =
    poly::polynomial_t<multiply_only_coefficient, 2>;

struct incompatible_callable {
  [[nodiscard]] constexpr auto operator()(double) const -> unsupported_argument {
    return {};
  }
};

using incompatible_multivariate_t =
    poly::polynomial_t<incompatible_callable, 2>;

template <typename P, typename... Vars>
concept has_selected_algorithm = requires {
  typename poly::selected_algorithm_t<P, Vars...>;
};

template <typename P, typename X>
concept has_selected_batch = requires {
  typename poly::selected_batch_t<P, X>;
};

template <typename P, typename... Vars>
concept can_call_polynomial = requires(P const &p, Vars... vars) {
  p(vars...);
};

template <typename P, typename... Vars>
concept can_call_automatic = poly::automatically_evaluatable<P, Vars...>;

template <typename P, typename X, typename R>
concept can_call_tuned_batch =
    poly::evaluatable<decltype(poly::automatic), P, std::span<X const>,
                      std::span<R>>;

template <typename Algorithm, typename P, typename... Vars>
concept can_call_explicit = poly::evaluatable<Algorithm, P, Vars...>;

template <typename P>
concept can_preprocess_motzkin = requires(P const &p) {
  poly::preprocess_motzkin(p);
};

static_assert(!has_selected_algorithm<scalar_quadratic_t, double, double>);
static_assert(!has_selected_algorithm<scalar_quadratic_t, unsupported_argument>);
static_assert(!has_selected_algorithm<multiply_only_polynomial_t,
                                      multiply_only_argument>);
static_assert(has_selected_batch<scalar_quadratic_t, double>);
static_assert(!has_selected_batch<scalar_quadratic_t, unsupported_argument>);
static_assert(!has_selected_batch<multiply_only_polynomial_t,
                                  multiply_only_argument>);
static_assert(can_call_polynomial<scalar_quadratic_t, double>);
static_assert(can_call_polynomial<static_quadratic_t, double>);
static_assert(!can_call_polynomial<scalar_quadratic_t, unsupported_argument>);
static_assert(!can_call_polynomial<static_quadratic_t, unsupported_argument>);
static_assert(!can_call_automatic<scalar_quadratic_t, double, double>);
static_assert(!can_call_automatic<scalar_quadratic_t, unsupported_argument>);
static_assert(can_call_tuned_batch<scalar_quadratic_t, double, double>);
static_assert(!can_call_tuned_batch<scalar_quadratic_t, unsupported_argument,
                                    unsupported_argument>);
static_assert(!can_call_tuned_batch<scalar_quadratic_t, double,
                                    unsupported_argument>);
static_assert(std::is_same_v<
              poly::selected_algorithm_t<multivariate_quadratic_t, double,
                                         double>,
              poly::algorithm::tuned_t<polygnition::target::configured>>);
static_assert(!has_selected_algorithm<incompatible_multivariate_t, double,
                                      double>);
static_assert(can_call_automatic<multivariate_quadratic_t, double, double>);
static_assert(!can_call_automatic<incompatible_multivariate_t, double, double>);
static_assert(can_call_explicit<poly::algorithm::horner_t, scalar_quadratic_t,
                                double>);
static_assert(!can_call_explicit<poly::algorithm::horner_t, scalar_quadratic_t,
                                 unsupported_argument>);
static_assert(!can_call_explicit<poly::algorithm::horner_t, scalar_quadratic_t,
                                 double, double>);
static_assert(!can_call_explicit<poly::algorithm::dorn_t<2>,
                                 scalar_quadratic_t, unsupported_argument>);
static_assert(!can_call_explicit<poly::algorithm::dorn_t<2>,
                                 multiply_only_polynomial_t,
                                 multiply_only_argument>);
static_assert(!can_call_explicit<poly::algorithm::estrin_t,
                                 scalar_quadratic_t, unsupported_argument>);
static_assert(!can_call_explicit<poly::algorithm::estrin_t,
                                 multiply_only_polynomial_t,
                                 multiply_only_argument>);
static_assert(!can_call_explicit<poly::algorithm::multivariate_horner_t,
                                 scalar_quadratic_t, double, double>);
static_assert(!can_call_explicit<poly::algorithm::multivariate_horner_t,
                                 incompatible_multivariate_t, double, double>);
static_assert(can_call_explicit<poly::algorithm::multivariate_horner_t,
                                multivariate_quadratic_t, double, double>);
static_assert(can_call_explicit<poly::algorithm::motzkin_t, runtime_quartic_t,
                                double>);
static_assert(can_call_explicit<poly::algorithm::motzkin_t, static_quartic_t,
                                double>);
static_assert(!can_call_explicit<poly::algorithm::motzkin_t,
                                 static_zero_leading_quartic_t, double>);
static_assert(!can_call_explicit<poly::algorithm::motzkin_t, scalar_quadratic_t,
                                 double>);
static_assert(can_preprocess_motzkin<runtime_quartic_t>);
static_assert(can_preprocess_motzkin<static_quartic_t>);
static_assert(!can_preprocess_motzkin<static_zero_leading_quartic_t>);
static_assert(!can_preprocess_motzkin<scalar_quadratic_t>);
static_assert(!can_call_explicit<poly::algorithm::knuth_t, scalar_quadratic_t,
                                 double>);
static_assert(can_call_explicit<poly::algorithm::knuth_t, scalar_quadratic_t,
                                std::complex<double>>);
static_assert(!can_call_explicit<poly::algorithm::knuth_t,
                                 complex_coeff_quadratic_t,
                                 std::complex<double>>);

struct sentinel_algorithm {};

constexpr auto tag_invoke(poly::evaluate_t, sentinel_algorithm,
                          poly::polynomial_t<int, 1> const &, int) {
  return 42;
}

struct derived_callable_polynomial : poly::polynomial_t<int, 0> {};

constexpr auto tag_invoke(
    poly::evaluate_t,
    poly::algorithm::tuned_t<polygnition::target::configured>,
    derived_callable_polynomial const &, int) -> int {
  return 17;
}

int main() {
  ut::test("construction") = [] {
    auto const p = poly::polynomial_t{1., 2, 3};
    static_assert(std::is_same_v<typename decltype(p)::value_type, double>);
    ut::expect(poly::degree(p) == 2);
    ut::expect(p[0] == 1.);
  };

  ut::test("coefficients_are_indexed_by_degree") = [] {
    auto p = poly::polynomial_t{2, 5, 7};
    p.coeff<0>() = 11;
    auto const &value = p;
    ut::expect(value.coeff<2>() == 2);
    ut::expect(value.coeff(1) == 5);
    ut::expect(value[2] == 11);
    ut::expect(value.coeff(-1) == 0);
    ut::expect(value.coeff(3) == 0);
  };

  ut::test("bindings") = [] {
    auto const f = poly::polynomial_t{1., 2, 3};
    static_assert(std::is_same_v<decltype(poly::get<0>(f)), double const &>);
    static_assert(std::is_same_v<decltype(poly::get<0>(std::move(f))),
                                 double const &&>);
    auto const [a, b, c] = f;
    ut::expect(a == 1.);
    ut::expect(b == 2.);
    ut::expect(c == 3.);
  };

  ut::test("evaluation") = [] {
    auto const f = poly::polynomial_t{3., 0, 0};
    auto const [a, b, c] = f;
    auto const x = 2;
    auto const y = f(x);
    ut::expect(y == a * (x * x) + b * x + c);
  };

  ut::test("a_wider_point_preserves_fractional_terms") = [] {
    constexpr auto f = poly::polynomial_t{1, 1, 1};
    static_assert(std::is_same_v<decltype(f(0.5)), double>);
    ut::expect(f(0.5) == 1.75);
    static_assert(poly::polynomial_t{7}(std::numeric_limits<double>::quiet_NaN())
                  == 7.0);
  };

  ut::test("explicit_profile_evaluation") = [] {
    constexpr auto f = poly::literal<1.0, -2.0, 3.0>();
    auto const y = poly::evaluate(
        poly::tuned<polygnition::target::profile::generic>, f, 0.25);

    ut::expect(y == f(0.25));
  };

  ut::test("multivariate_evaluation") = [] {
    auto const f = poly::polynomial_t{2., 0, 0};
    using f_t = decltype(f);
    auto const g = poly::polynomial_t{f, f_t{}};
    auto const x = 2.;
    auto const y = 3.;
    auto const v = g(y, x);
    ut::expect(v == y * 2. * (x * x));
  };

  ut::test("default_construction") = [] {
    ut::expect(std::ranges::all_of(
        poly::polynomial_t<double, 3>{},
        [](auto coefficient) { return coefficient == 0.0; }));
  };

  ut::test("compile_time_coeffs") = [] {
    using expected_t = poly::static_poly<
        poly::polynomial_t<double, 4>{1.0, 2.0, 3.0, 4.0, 5.0}>;

    constexpr auto lit = poly::literal<1.0, 2.0, 3.0, 4.0, 5.0>();
    static_assert(
        std::is_same_v<std::remove_cvref_t<decltype(lit)>, expected_t>);
    static_assert(expected_t::value ==
                  poly::polynomial_t{1.0, 2.0, 3.0, 4.0, 5.0});

    auto const eval_lit = lit(2.0);
    auto const eval_value = poly::polynomial_t{1.0, 2.0, 3.0, 4.0, 5.0}(2.0);
    auto const [a, b, c, d, e] = lit;

    ut::expect(eval_lit == eval_value);
    ut::expect(a == 1.0);
    ut::expect(b == 2.0);
    ut::expect(c == 3.0);
    ut::expect(d == 4.0);
    ut::expect(e == 5.0);
  };

  ut::test("mixed_static_coefficients") = [] {
    constexpr auto p = poly::literal<1, 2.0>();
    ut::expect(p(2.0) == 4.0);
  };

  ut::test("static_polynomial_value_is_semantic") = [] {
    using p_t = decltype(poly::literal<1.0, 2.0, 3.0>());
    auto const p = p_t{};
    auto const shifted = p + poly::literal<1.0>();
    ut::expect(p(2.0) == 11.0);
    ut::expect(p == poly::literal<1.0, 2.0, 3.0>());
    ut::expect(shifted == poly::polynomial_t{1.0, 2.0, 4.0});
  };

  ut::test("degree_zero_zero_polynomial_is_valid_static_pack") = [] {
    constexpr auto zero = poly::literal<0.0>();
    auto const f = poly::polynomial_t{2.0, 3.0, 4.0};
    auto const sum = f + zero;
    ut::expect(sum == f);
    ut::expect(zero(123.0) == 0.0);
  };

  ut::test("explicit_tag_invoke_customization") = [] {
    auto const p = poly::polynomial_t{1, 2};
    ut::expect(poly::evaluate(sentinel_algorithm{}, p, 9) == 42);
  };

  ut::test("inherited_call_keeps_derived_subject") = [] {
    auto const p = derived_callable_polynomial{{1}};

    ut::expect(p(0) == 17);
    ut::expect(poly::evaluate(poly::automatic, p, 0) == 17);
  };
}
