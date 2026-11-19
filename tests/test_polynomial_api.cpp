#include <algorithm>
#include <boost/ut.hpp>
#include <limits>
#include <polygnition/poly.hpp>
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
using scalar_quadratic_t = poly::polynomial_t<double, 2>;
struct unsupported_argument {};

template <typename P, typename... Vars>
concept can_call_polynomial = requires(P const &p, Vars... vars) {
  p(vars...);
};

static_assert(can_call_polynomial<scalar_quadratic_t, double>);
static_assert(!can_call_polynomial<scalar_quadratic_t, unsupported_argument>);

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

  ut::test("default_construction") = [] {
    ut::expect(std::ranges::all_of(
        poly::polynomial_t<double, 3>{},
        [](auto coefficient) { return coefficient == 0.0; }));
  };
}
