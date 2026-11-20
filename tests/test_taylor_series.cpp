#include <boost/ut.hpp>
#include <complex>
#include <concepts>
#include <polygnition/dev/helpers.hpp>
#include <polygnition/taylor.hpp>
#include <type_traits>
#include <utility>

namespace poly = polygnition::polynomial;
namespace dev = polygnition::dev;
namespace ut = boost::ut;

using dense_pair = poly::polynomial_t<double, 1>;
using taylor_pair = poly::dual<double>;
constexpr dense_pair explicit_bases{std::array<double, 2>{1., 2.}, {}};
static_assert(taylor_pair{{{1., 2.}, {}}} == taylor_pair{1., 2.});
static_assert(taylor_pair{{std::array<double, 2>{1., 2.}, {}}} == taylor_pair{explicit_bases});
static_assert(taylor_pair{}.coeff(0) == 0);
using callable_pair = poly::evaluatable_interface<dense_pair>;
static_assert(std::is_aggregate_v<callable_pair>);
struct converts_to_callable {
  constexpr operator callable_pair() const noexcept { return {}; }
};
static_assert(taylor_pair{{{1., 2.}, converts_to_callable{}}} == taylor_pair{explicit_bases});
static_assert(noexcept(dense_pair{std::array<double, 2>{}, callable_pair{}}));
static_assert(std::is_standard_layout_v<taylor_pair>);
static_assert(std::is_trivially_default_constructible_v<taylor_pair>);
using nested_pair = poly::polynomial_t<dense_pair, 1>;
static_assert(sizeof(nested_pair) == sizeof(std::array<dense_pair, 2>));
template <auto> struct structural_value {};
using structural_dual = structural_value<taylor_pair{1., 2.}>;
static_assert(std::is_trivially_copyable_v<taylor_pair>);
static_assert(sizeof(taylor_pair) == sizeof(dense_pair) && alignof(taylor_pair) == alignof(dense_pair));
static_assert(std::is_aggregate_v<poly::taylor_series<double, 0>>);
static_assert(poly::detail::polynomial_subject<poly::dual<double>>);
static_assert(poly::detail::coefficient_polynomial_subject<poly::dual<double>>);
static_assert(poly::detail::graded_polynomial_operand<poly::dual<double>>);
static_assert(poly::detail::polynomial_subject_traits_t<
                  poly::dual<double>>::kind ==
              poly::detail::subject_kind::graded_series);
static_assert(std::same_as<typename poly::detail::polynomial_subject_traits_t<
                              poly::dual<double>>::grading,
                           poly::detail::truncate_grading<1>>);
static_assert(poly::detail::selectable_univariate_subject<poly::dual<double>>);

namespace {
template <int Order, typename P, typename X>
concept can_expand_at = requires(P p, X x) {
  poly::series_expansion<Order>(p, x);
};

template <typename A, typename B>
concept can_add = requires(A a, B b) { a + b; };

template <typename P, typename X>
concept can_call_at = requires(P p, X x) { p(x); };

template <typename A, typename B>
concept can_long_divide = requires(A a, B b) { poly::divide(a, b); };

template <typename... T>
concept coefficients_have_join = requires {
  typename poly::detail::coefficient_join_all_t<T...>;
};

struct unrelated_center {};

using counted = dev::counted_scalar;
constexpr auto order_21_series = [] {
  auto value = poly::taylor_series<double, 21>{};
  value.template coeff<21>() = 1.0;
  return value;
}();
static_assert(order_21_series.derivative<21>() == 51090942171709440000.0);
using runtime_quadratic = poly::polynomial_t<double, 2>;
using static_quadratic = decltype(poly::literal<1.0, 2.0, 3.0>());
using counted_complex_quadratic =
    poly::polynomial_t<std::complex<counted>, 2>;
static_assert(std::is_same_v<
              poly::selected_algorithm_t<runtime_quadratic, poly::dual<double>>,
              poly::algorithm::horner_t>);
static_assert(std::is_same_v<
              poly::selected_algorithm_t<counted_complex_quadratic,
                                         poly::dual<counted>>,
              poly::algorithm::horner_t>);
static_assert(std::is_same_v<
              poly::selected_algorithm_t<
                  counted_complex_quadratic,
                  poly::dual<std::complex<counted>>>,
              poly::algorithm::horner_t>);
static_assert(can_expand_at<1, runtime_quadratic, double>);
static_assert(can_expand_at<1, static_quadratic, double>);
static_assert(!can_expand_at<1, runtime_quadratic, unrelated_center>);
static_assert(!can_expand_at<1, static_quadratic, unrelated_center>);
static_assert(can_add<poly::taylor_series<double, 2>,
                      poly::taylor_series<double, 3>>);
static_assert(std::same_as<decltype(std::declval<poly::taylor_series<double, 2>>() +
                                    std::declval<poly::taylor_series<double, 3>>()),
                           poly::taylor_series<double, 2>>);
static_assert(can_add<poly::polynomial_t<double, 5>, poly::dual<double>>);
static_assert(std::same_as<decltype(std::declval<poly::polynomial_t<double, 5>>() +
                                    std::declval<poly::dual<double>>()),
                           poly::dual<double>>);
static_assert(can_add<poly::polynomial_t<double, 1>, poly::dual<double>>);
static_assert(can_call_at<poly::taylor_series<double, 2>, double>);
static_assert(poly::automatically_evaluatable<poly::taylor_series<double, 2>,
                                             double>);
static_assert(!can_long_divide<poly::dual<double>, poly::dual<double>>);
static_assert(!can_long_divide<poly::polynomial_t<double, 2>,
                               poly::dual<double>>);
static_assert(!coefficients_have_join<double, double, poly::dual<double>>);
} // namespace

int main() {
  ut::test("derivatives") = [] {
    auto const f = poly::taylor_series<double, 2>{3.0, 2.0, 1.0}; // d2, d1, value
    ut::expect(f.derivative<0>() == 1.0);
    ut::expect(f.derivative<1>() == 2.0);
    ut::expect(f.derivative<2>() == 6.0);

    auto const [v0, v1, v2] = f.jet();
    ut::expect(v0 == 1.0);
    ut::expect(v1 == 2.0);
    ut::expect(v2 == 6.0);
  };

  ut::test("call_evaluates_the_local_epsilon_polynomial") = [] {
    auto constexpr f = poly::taylor_series<double, 2>{3.0, 2.0, 1.0};

    ut::expect(f(0.5) == 2.75);
    ut::expect(poly::evaluate(poly::automatic, f, 0.5) == 2.75);
    static_assert(poly::literal<3.0, 2.0, 1.0>() == f);
    static_assert(f == poly::polynomial_t<double, 2>{3.0, 2.0, 1.0});
  };

  ut::test("multiply_order2") = [] {
    auto const a = poly::taylor_series<double, 2>{3.0, 2.0, 1.0};
    auto const b = poly::taylor_series<double, 2>{5.0, 4.0, 2.0};
    auto const c = a * b;
    ut::expect(c[2] == 2.0);  // value
    ut::expect(c[1] == 8.0);  // d1 = a0*b1 + a1*b0
    ut::expect(c[0] == 19.0); // d2 = a0*b2 + a1*b1 + a2*b0
  };

  ut::test("multiply_order3") = [] {
    auto const a = poly::taylor_series<int, 3>{1, 2, 3, 4}; // e^3..value
    auto const b = poly::taylor_series<int, 3>{2, 1, 0, 1};
    auto const c = a * b;
    ut::expect(c[3] == 4);  // value
    ut::expect(c[2] == 3);  // d1
    ut::expect(c[1] == 6);  // d2
    ut::expect(c[0] == 12); // d3
  };

  ut::test("fma_dual_uses_direct_truncated_multiply_add") = [] {
    auto const a = poly::dual<counted>{2, 1};
    auto const b = poly::dual<counted>{4, 3};
    auto const c = poly::dual<counted>{6, 5};

    counted::reset_counts();
    auto const got = polygnition::fma(a, b, c);

    ut::expect(got[1].value == 8);
    ut::expect(got[0].value == 16);
    ut::expect(counted::multiplications == 3);
    ut::expect(counted::additions == 3);
  };

  ut::test("fma_order2_uses_direct_truncated_multiply_add") = [] {
    auto const a = poly::taylor_series<counted, 2>{3, 2, 1};
    auto const b = poly::taylor_series<counted, 2>{6, 5, 4};
    auto const c = poly::taylor_series<counted, 2>{9, 8, 7};

    counted::reset_counts();
    auto const got = polygnition::fma(a, b, c);

    ut::expect(got[2].value == 11);
    ut::expect(got[1].value == 21);
    ut::expect(got[0].value == 37);
    ut::expect(counted::multiplications == 6);
    ut::expect(counted::additions == 6);
  };

  ut::test("series_expansion_uses_sparse_seed_recurrence") = [] {
    auto const p = poly::polynomial_t<counted, 7>{
        64, 0, -112, 0, 56, 0, -7, 0};

    counted::reset_counts();
    auto const got = poly::series_expansion<2>(p, counted{2});

    ut::expect(counted::multiplications == 21);
    ut::expect(counted::additions == 21);
    ut::expect(got.derivative<0>().value == 5042);
    ut::expect(got.derivative<1>().value == 20377);
    ut::expect(got.derivative<2>().value == 68768);
  };

  ut::test("automatic_evaluate_dispatches_horner_for_taylor_seed") = [] {
    auto const p = poly::polynomial_t<counted, 7>{
        64, 0, -112, 0, 56, 0, -7, 0};
    auto const seed = poly::taylor_series<counted, 2>{0, 1, 2};

    counted::reset_counts();
    auto const got = poly::evaluate(poly::automatic, p, seed);

    ut::expect(counted::multiplications == 42);
    ut::expect(counted::additions == 42);
    ut::expect(got[2].value == 5042);
    ut::expect(got[1].value == 20377);
    ut::expect(got[0].value == 34384);
  };

  ut::test("automatic_evaluate_accepts_counted_complex_taylor_seed") = [] {
    auto const p = poly::polynomial_t<std::complex<counted>, 2>{
        std::complex<counted>{1, -1}, std::complex<counted>{2, 3},
        std::complex<counted>{-4, 5}};
    auto const seed =
        poly::dual<std::complex<counted>>{std::complex<counted>{1, 0},
                                          std::complex<counted>{2, -1}};

    counted::reset_counts();
    auto const got = poly::evaluate(poly::automatic, p, seed);
    auto const ops = counted::additions + counted::multiplications;
    auto const expected = poly::evaluate(poly::horner, p, seed);

    ut::expect(got == expected);
    ut::expect(ops > 0);
  };

  ut::test("scalar_expressions_return_taylor_series_values") = [] {
    auto const x = poly::dual<double>{1.0, 2.0};

    // Preserve the value category as well as the inferred Taylor policy.
    static_assert(std::same_as<decltype((3 * x) + 4), poly::dual<double>>);
    static_assert(std::same_as<decltype(4 - x), poly::dual<double>>);
  };

  ut::test("scalar_operations_preserve_taylor_series") = [] {
    auto const x = poly::dual<double>{1.0, 2.0};
    auto const y = (3 * x) + 4;
    auto const z = 4 - x;
    auto const q = x / poly::polynomial_t<double, 0>{2.0};

    static_assert(std::is_same_v<decltype(y), poly::dual<double> const>);
    static_assert(std::is_same_v<decltype(z), poly::dual<double> const>);
    static_assert(std::is_same_v<decltype(q), poly::dual<double> const>);
    ut::expect(y[1] == 10.0);
    ut::expect(y[0] == 3.0);
    ut::expect(z[1] == 2.0);
    ut::expect(z[0] == -1.0);
    ut::expect(q[1] == 1.0);
    ut::expect(q[0] == 0.5);
  };

  ut::test("derivative_preserves_taylor_policy_at_reduced_order") = [] {
    auto const f = poly::taylor_series<double, 2>{3.0, 2.0, 1.0};
    auto const df = poly::differentiate(f);

    static_assert(std::is_same_v<decltype(df), poly::dual<double> const>);
    ut::expect(df[0] == 6.0);
    ut::expect(df[1] == 2.0);
  };

  ut::test("deduction_guide_promotes_mixed_coefficients") = [] {
    auto const mixed = poly::taylor_series{1, 2.5};

    static_assert(std::is_same_v<decltype(mixed),
                                 poly::taylor_series<double, 1> const>);
    ut::expect(mixed[1] == 2.5);
    ut::expect(mixed[0] == 1.0);
  };

  ut::test("series_expansion") = [] {
    auto constexpr cubic = poly::literal<1.0, 0.0, 0.0, 0.0>();
    auto constexpr expansion = poly::series_expansion<2>(cubic, 3.0);
    auto constexpr derivatives = expansion.jet();

    static_assert(std::is_same_v<decltype(expansion),
                                 poly::taylor_series<double, 2> const>);
    static_assert(std::get<0>(derivatives) == 27.0);
    static_assert(std::get<1>(derivatives) == 27.0);
    static_assert(std::get<2>(derivatives) == 18.0);
  };

  ut::test("series_expansion_lifts_integral_coefficients") = [] {
    auto constexpr p = poly::literal<1, 2, 3>();
    auto constexpr expansion = poly::series_expansion<1>(p, 2.0);
    auto constexpr derivatives = expansion.jet();

    static_assert(std::is_same_v<decltype(expansion),
                                 poly::taylor_series<double, 1> const>);
    static_assert(std::get<0>(derivatives) == 11.0);
    static_assert(std::get<1>(derivatives) == 6.0);
  };
}
