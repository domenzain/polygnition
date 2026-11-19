#include <array>
#include <boost/ut.hpp>
#include <cmath>
#include <complex>
#include <limits>
#include <polygnition/prepared.hpp>
#include <polygnition/structured.hpp>
#include <polygnition/taylor.hpp>
#include <type_traits>

namespace poly = polygnition::polynomial;
namespace ut = boost::ut;

namespace {
struct nonsquare_argument {
  double value;
};
constexpr auto operator*(double value, nonsquare_argument x) -> double {
  return value * x.value;
}
struct nonnegative_ring {
  double value{};
  constexpr nonnegative_ring() = default;
  constexpr nonnegative_ring(double v) : value(v) {}
  friend constexpr auto operator+(nonnegative_ring a, nonnegative_ring b)
      -> nonnegative_ring {
    return a.value + b.value;
  }
  friend constexpr auto operator*(nonnegative_ring a, nonnegative_ring b)
      -> nonnegative_ring {
    return a.value * b.value;
  }
};
template <typename P, typename X>
concept can_evaluate_pair =
    requires(P p, X x) { poly::evaluate_opposite_points(p, x); };
static_assert(poly::detail::horner_evaluable_at<poly::polynomial_t<double, 2>,
                                                nonsquare_argument>);
static_assert(
    !can_evaluate_pair<poly::polynomial_t<double, 2>, nonsquare_argument>);
static_assert(poly::detail::horner_evaluable_at<
              poly::polynomial_t<nonnegative_ring, 1>, nonnegative_ring>);
static_assert(!can_evaluate_pair<poly::polynomial_t<nonnegative_ring, 1>,
                                 nonnegative_ring>);

constexpr auto p = poly::literal<1, 2, 3, 4, 5>();
constexpr auto even = poly::residue_coefficients<2, 0>(p);
constexpr auto odd = poly::residue_coefficients<2, 1>(p);
static_assert(std::is_empty_v<decltype(even)>);
static_assert(even == poly::literal<1, 3, 5>());
static_assert(odd == poly::literal<2, 4>());
static_assert(poly::residue_coefficients<1, 0>(p) == p);
static_assert(poly::residue_coefficients<99, 98>(p) == poly::literal<0>());
static_assert(poly::residue_coefficients<99, 4>(p) == poly::literal<1>());
constexpr auto pair = poly::evaluate_opposite_points(p, 2);
static_assert(pair.first == 57 && pair.second == 9);
constexpr auto constant = poly::evaluate_opposite_points(
    poly::literal<3.0>(), std::numeric_limits<double>::max());
static_assert(constant.first == 3.0 && constant.second == 3.0);
constexpr auto linear =
    poly::evaluate_opposite_points(poly::literal<1e-200, 2e-200>(), 1e308);
static_assert(linear.first == 1e108 && linear.second == -1e108);

template <int Degree> auto check_pairs() -> bool {
  poly::polynomial_t<double, Degree> polynomial{};
  for (int i = 0; i <= Degree; ++i)
    polynomial[i] = ((i * 7) % 11 - 5) / 16.0;
  for (int sample = -32; sample <= 32; ++sample) {
    auto const z = std::complex<double>{sample / 32.0, 0.125};
    auto const pair = poly::evaluate_opposite_points(polynomial, z);
    auto const positive = std::complex<long double>{z.real(), z.imag()};
    auto const reference = [&](auto x) {
      auto value = std::complex<long double>{};
      auto power = std::complex<long double>{1.0L};
      for (int d = 0; d <= Degree; ++d) {
        value += static_cast<long double>(polynomial.coeff(d)) * power;
        power *= x;
      }
      return value;
    };
    if (std::abs(std::complex<long double>{pair.first} - reference(positive)) >
            1e-12L ||
        std::abs(std::complex<long double>{pair.second} -
                 reference(-positive)) > 1e-12L)
      return false;
  }
  return true;
}
} // namespace

namespace binomial {
template <typename P, typename A>
concept binomial_reducible =
    requires(P const &p, A const &a) { poly::remainder_binomial<2>(p, a); };
using quadratic = decltype(poly::literal<1, 2, 3>());
using growing_argument = decltype(poly::literal<1, 0>());
static_assert(!binomial_reducible<quadratic, growing_argument>);
static_assert(binomial_reducible<quadratic, poly::taylor_series<double, 2>>);

constexpr auto p = poly::literal<1, 2, 3, 4, 5>();
constexpr auto r = poly::remainder_binomial<2>(p, 4);
static_assert(r == poly::literal<12, 33>());
constexpr auto static_r = poly::remainder_binomial<2>(p, poly::constant<4>);
static_assert(std::is_empty_v<decltype(static_r)>);
static_assert(poly::remainder_monic(p, poly::literal<1, 0, -4>()) == r);
static_assert(poly::remainder_monic(p, poly::literal<1>()) ==
              poly::literal<0>());
static_assert(poly::remainder_binomial<1>(p, 2).coeff(0) == 57);
static_assert([] {
  poly::polynomial_t<int, 520> q{};
  q.front() = 1;
  q.back() = 2;
  return poly::remainder_binomial<1>(q, 1).coeff(0) == 3;
}());
static_assert(poly::remainder_binomial<9>(p, 1e308) == p);
} // namespace binomial

int main() {
  ut::test("opposite_points_match_independent_power_sums") = [] {
    ut::expect(check_pairs<0>() && check_pairs<1>() && check_pairs<2>() &&
               check_pairs<7>() && check_pairs<16>() && check_pairs<31>());
  };

  ut::test("residues_reconstruct_and_retain_owned_preparation") = [] {
    auto source = poly::polynomial_t<double, 8>{1, 2, 3, 4, 5, 6, 7, 8, 9};
    auto const r0 = poly::residue_coefficients<3, 0>(source);
    auto const r1 = poly::residue_coefficients<3, 1>(source);
    auto const r2 = poly::residue_coefficients<3, 2>(source);
    for (double x : {-1.0, -0.5, 0.0, 0.5, 1.0}) {
      auto const cube = x * x * x;
      ut::expect(r0(cube) + x * r1(cube) + x * x * r2(cube) == source(x));
    }
    auto evaluator = [] {
      auto local = poly::polynomial_t<double, 3>{2, 3, 4, 5};
      return poly::prepare(poly::horner,
                           poly::residue_coefficients<2, 1>(local));
    }();
    ut::expect(evaluator(4.0) == 12.0);
  };

  ut::test("opposite_points_use_argument_grading") = [] {
    constexpr auto variable = poly::literal<1, 0>();
    constexpr auto forms = poly::evaluate_opposite_points(p, variable);
    static_assert(std::is_empty_v<decltype(forms.first)>);
    static_assert(std::is_empty_v<decltype(forms.second)>);
    static_assert(poly::same_polynomial(forms.first, p));
    static_assert(
        poly::same_polynomial(forms.second, poly::literal<1, -2, 3, -4, 5>()));
    static_assert(decltype(forms.first)::degree == 4);
    constexpr auto series = poly::taylor_series<double, 2>{0.0, 1.0, 0.5};
    constexpr auto jets = poly::evaluate_opposite_points(p, series);
    static_assert(decltype(jets.first)::degree == 2);
    static_assert(jets.first == poly::evaluate(poly::horner, p, series));
    static_assert(jets.second == poly::evaluate(poly::horner, p, -series));
    constexpr auto source = poly::taylor_series<double, 4>{1, 2, 3, 4, 5};
    constexpr auto reduced = poly::residue_coefficients<2, 0>(source);
    static_assert(
        std::same_as<decltype(reduced), poly::taylor_series<double, 2> const>);
    static_assert(reduced.coeff(2) == 1 && reduced.coeff(1) == 3 &&
                  reduced.coeff(0) == 5);
  };
  ut::test("binomial_reduction_matches_monic_reduction") = [] {
    poly::polynomial_t<int, 7> p{1, -2, 0, 3, -1, 2, 0, 4};
    for (int a : {-2, 0, 1, 3}) {
      auto const divisor = poly::polynomial_t{1, 0, 0, -a};
      auto const specialized = poly::remainder_binomial<3>(p, a);
      auto const division = poly::divide_monic(p, divisor);
      ut::expect(poly::same_polynomial(specialized, division.second));
      ut::expect(poly::same_polynomial(poly::remainder_monic(p, divisor),
                                       specialized));
      ut::expect(
          poly::same_polynomial(division.first * divisor + specialized, p));
    }
    ut::expect(ut::throws<std::invalid_argument>(
        [&] { (void)poly::remainder_monic(p, poly::literal<2, 0, 1>()); }));
  };
}
