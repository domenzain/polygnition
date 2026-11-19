#include <array>
#include <boost/ut.hpp>
#include <complex>
#include <cstdint>
#include <limits>
#include <polygnition/cyclic.hpp>
#include <polygnition/taylor.hpp>
#include <type_traits>

namespace poly = polygnition::polynomial;
namespace ut = boost::ut;

namespace {
struct mod17 {
  int value{};
  constexpr mod17() = default;
  constexpr mod17(int x) : value((x % 17 + 17) % 17) {}
  friend constexpr bool operator==(mod17, mod17) = default;
  friend constexpr mod17 operator+(mod17 a, mod17 b) {
    return a.value + b.value;
  }
  friend constexpr mod17 operator-(mod17 a, mod17 b) {
    return a.value - b.value;
  }
  friend constexpr mod17 operator-(mod17 a) { return -a.value; }
  friend constexpr mod17 operator*(mod17 a, mod17 b) {
    return a.value * b.value;
  }
};
static_assert(polygnition::closed_ring<mod17>);

template <std::size_t Count>
concept valid_cycle_size = requires { poly::prepare_cyclic_points<Count>(); };
static_assert(!valid_cycle_size<0>);
static_assert(!valid_cycle_size<std::numeric_limits<std::size_t>::max()>);

template <typename P, typename A>
concept binomial_reducible =
    requires(P const &p, A const &a) { poly::remainder_binomial<2>(p, a); };
template <typename P, typename A>
concept cyclic_evaluable = requires(P const &p, A const &a) {
  poly::evaluate_cyclic_points<2>(p, a, -1);
};
using quadratic = decltype(poly::literal<1, 2, 3>());
using growing_argument = decltype(poly::literal<1, 0>());
static_assert(!binomial_reducible<quadratic, growing_argument>);
static_assert(!cyclic_evaluable<quadratic, growing_argument>);
static_assert(binomial_reducible<quadratic, poly::taylor_series<double, 2>>);

// Both residue evaluators must promote before raising the origin to a power.
constexpr auto square = poly::literal<1.0, 0.0, 0.0>();
template <typename X> constexpr bool promoted_square_agrees(X x) {
  auto const expected = static_cast<double>(x) * static_cast<double>(x);
  auto const pair = poly::evaluate_opposite_points(square, x);
  auto const cycle = poly::evaluate_cyclic_points<2>(square, x, -1.0);
  return pair.first == expected && pair.second == expected &&
         cycle[0] == expected && cycle[1] == expected;
}
static_assert(promoted_square_agrees(std::uint32_t{65536}));
static_assert(promoted_square_agrees(50000));
static_assert(promoted_square_agrees(0x1p80f));
static_assert(promoted_square_agrees(0x1p-80f));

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
constexpr auto pair = poly::evaluate_cyclic_points<2>(p, 2, -1);
static_assert(pair[0] == 57 && pair[1] == 9);
constexpr auto one = poly::evaluate_cyclic_points<1>(p, 2, 1);
static_assert(one[0] == 57);
constexpr auto constant = poly::evaluate_cyclic_points<2>(
    poly::literal<3.0>(), std::numeric_limits<double>::max(), -1.0);
static_assert(constant[0] == 3 && constant[1] == 3);
constexpr auto linear = poly::evaluate_cyclic_points<2>(
    poly::literal<1e-200, 2e-200>(), 1e308, -1.0);
static_assert(linear[0] == 1e108 && linear[1] == -1e108);

template <int Count> constexpr bool modular_grid() {
  poly::polynomial_t<mod17, 31> p{};
  for (int i = 0; i <= 31; ++i)
    p[i] = mod17{i * i + 7};
  auto const root = Count == 2 ? mod17{-1} : Count == 4 ? mod17{4} : mod17{2};
  auto const cycle = poly::prepare_cyclic_points<Count>(root);
  for (int x = 0; x < 17; ++x) {
    auto const values = cycle(p, mod17{x});
    for (int k = 0; k < Count; ++k)
      if (values[k] !=
          poly::evaluate(poly::horner, p, mod17{x} * cycle.roots()[k]))
        return false;
  }
  return true;
}
static_assert(modular_grid<2>() && modular_grid<4>() && modular_grid<8>());

template <int Count, int Degree, typename T, bool ComplexCoefficients = false>
bool numerical_grid() {
  using C = std::complex<T>;
  using Coefficient = std::conditional_t<ComplexCoefficients, C, T>;
  poly::polynomial_t<Coefficient, Degree> p{};
  for (int d = 0; d <= Degree; ++d) {
    auto const a = T((d * 7) % 19 - 9) / T(32);
    if constexpr (ComplexCoefficients)
      p[d] = C{a, T((d * 11) % 17 - 8) / T(32)};
    else
      p[d] = a;
  }
  auto const cycle = poly::prepare_cyclic_points<Count, T>();
  for (int sample = 0; sample < 25; ++sample) {
    auto const x = C{T(sample - 12) / T(16), T(0.125)};
    auto const values = cycle(p, x);
    for (int k = 0; k < Count; ++k) {
      auto const point = x * cycle.roots()[k];
      auto const z = std::complex<long double>{point};
      auto power = std::complex<long double>{1};
      auto reference = std::complex<long double>{};
      for (int d = 0; d <= Degree; ++d) {
        reference += std::complex<long double>{p.coeff(d)} * power;
        power *= z;
      }
      auto const error =
          std::abs(std::complex<long double>{values[k]} - reference);
      if (!std::isfinite(error) ||
          error > 16 * std::numeric_limits<T>::epsilon() * (Degree + 1) *
                      (1 + std::abs(reference)))
        return false;
    }
  }
  return true;
}
} // namespace

int main() {
  ut::test("cyclic_points_match_independent_power_sums") = [] {
    ut::expect(
        numerical_grid<1, 0, double>() && numerical_grid<2, 1, double>() &&
        numerical_grid<2, 8, double>() && numerical_grid<3, 2, double>() &&
        numerical_grid<3, 16, double>() && numerical_grid<4, 31, double>() &&
        numerical_grid<8, 64, double>() && numerical_grid<16, 65, double>() &&
        numerical_grid<5, 31, float>() && numerical_grid<8, 64, float>() &&
        numerical_grid<8, 31, double, true>());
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
  ut::test("cyclic_evaluation_retains_taylor_grading") = [] {
    auto const cycle = poly::prepare_cyclic_points<8>();
    auto const jet = poly::taylor_series<double, 2>{0.125, 1.0, 0.5};
    auto const values = cycle(p, jet);
    static_assert(decltype(values)::value_type::degree == 2);
    for (std::size_t k = 0; k < values.size(); ++k) {
      auto const expected =
          poly::evaluate(poly::horner, p, jet * cycle.roots()[k]);
      for (int d = 0; d <= 2; ++d)
        ut::expect(std::abs(values[k].coeff(d) - expected.coeff(d)) < 1e-11);
    }
  };
  ut::test("origin_one_and_coefficient_jets_use_the_same_fragments") = [] {
    auto const cycle = poly::prepare_cyclic_points<4>();
    auto const values = cycle(p);
    for (std::size_t k = 0; k < values.size(); ++k)
      ut::expect(std::abs(values[k] -
                          poly::evaluate(poly::horner, p, cycle.roots()[k])) <
                 1e-12);
    using Jet = poly::dual<double>;
    auto const coefficients =
        poly::polynomial_t{Jet{1, 2}, Jet{3, 4}, Jet{5, 6}};
    auto const jets = cycle(coefficients, 0.5);
    for (std::size_t k = 0; k < jets.size(); ++k) {
      auto const expected =
          poly::evaluate(poly::horner, coefficients, 0.5 * cycle.roots()[k]);
      ut::expect(std::abs(jets[k].derivative<0>() - expected.derivative<0>()) <
                 1e-12);
      ut::expect(std::abs(jets[k].derivative<1>() - expected.derivative<1>()) <
                 1e-12);
    }
  };
  ut::test("two_point_generalization_agrees_with_opposite_points") = [] {
    for (double x : {-1.0, -0.5, 0.0, 0.5, 1.0}) {
      auto const values = poly::evaluate_cyclic_points<2>(p, x, -1.0);
      auto const pair = poly::evaluate_opposite_points(p, x);
      ut::expect(values[0] == pair.first && values[1] == pair.second);
    }
  };

  ut::test("shared powers use the result component precision") = [] {
    constexpr auto square = poly::literal<1., 0., 0.>();
    constexpr auto x = poly::dual<float>{1.f, 0x1p80f};
    constexpr auto exact = poly::evaluate(poly::horner, square, x);
    static_assert(exact.coeff(0) == 0x1p160 && exact.coeff(1) == 0x1p81);
    static_assert(poly::evaluate(poly::estrin, square, x) == exact);
    static_assert(poly::evaluate(poly::dorn<2>, square, x) == exact);
    static_assert(poly::evaluate_opposite_points(square, x).first == exact);
    constexpr auto u = std::uint32_t{65536};
    constexpr auto p = poly::polynomial_t<std::uint32_t, 2>{1, 0, 0};
    constexpr auto orbit = poly::evaluate_cyclic_points<2>(p, u, -1.);
    static_assert(orbit[0] == 0x1p32 && orbit[1] == 0x1p32);
  };
}
