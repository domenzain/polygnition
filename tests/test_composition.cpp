#include <array>
#include <boost/ut.hpp>
#include <complex>
#include <limits>
#include <polygnition/dev/helpers.hpp>
#include <polygnition/prepared.hpp>
#include <polygnition/taylor.hpp>
#include <type_traits>

namespace poly = polygnition::polynomial;
namespace ut = boost::ut;

namespace {
constexpr auto t2 = poly::literal<2, 0, -1>();
constexpr auto t3 = poly::literal<4, 0, -3, 0>();
constexpr auto t6 = poly::literal<32, 0, -48, 0, 18, 0, -1>();
static_assert(t3(t2) == t6 && t2(t3) == t6);
static_assert(std::is_empty_v<decltype(t3(t2))>);
static_assert(std::is_empty_v<decltype(poly::evaluate(poly::estrin, t3, t2))>);
static_assert(std::is_empty_v<decltype(poly::prepare(poly::horner, t3)(t2))>);
static_assert(
    std::same_as<poly::selected_algorithm_t<decltype(t3), decltype(t2)>,
                 poly::algorithm::horner_t>);

static_assert(
    std::same_as<poly::selected_algorithm_t<poly::polynomial_t<double, 20>,
                                            poly::polynomial_t<double, 2>>,
                 poly::algorithm::horner_t>);

// No operator* or operator-: addition must not demand either operation.
struct additive {
  int value{};
  friend constexpr auto operator+(additive a, additive b) -> additive {
    return {a.value + b.value};
  }
  friend constexpr bool operator==(additive, additive) = default;
};
template <typename T>
concept subtractable = requires(T x) { x - x; };
template <typename T>
concept multipliable = requires(T x) { x * x; };
using additive_poly = poly::polynomial_t<additive, 1>;
constexpr additive_poly additive_value{additive{2}, additive{3}};
static_assert((additive_value + additive_value)[0].value == 4);
static_assert(!subtractable<additive_poly> && !multipliable<additive_poly>);

template <int N, int M, typename T = int> constexpr bool check_composition() {
  poly::polynomial_t<T, N> p{};
  poly::polynomial_t<T, M> q{};
  for (int i = 0; i <= N; ++i)
    p[i] = (i % 3) - 1;
  for (int i = 0; i <= M; ++i)
    q[i] = (i % 2) + 1;
  auto const composed = p(q);
  static_assert(decltype(composed)::degree == N * M);
  if (poly::evaluate(poly::estrin, p, q) != composed ||
      poly::evaluate(poly::dorn<2>, p, q) != composed ||
      poly::evaluate(poly::dorn<4>, p, q) != composed ||
      poly::evaluate(poly::dorn<9>, p, q) != composed)
    return false;
  for (int x : {-1, 0, 1}) {
    if (composed(x) != p(q(x)))
      return false;
  }
  auto const chain = poly::differentiate(p)(q) * poly::differentiate(q);
  return poly::same_polynomial(poly::differentiate(composed), chain);
}

template <int N> constexpr bool check_inner_degrees() {
  return check_composition<N, 0>() && check_composition<N, 1>() &&
         check_composition<N, 2>() && check_composition<N, 3>();
}
// Keep independent grid rows within each compiler's per-expression step limit.
static_assert(check_inner_degrees<0>());
static_assert(check_inner_degrees<1>());
static_assert(check_inner_degrees<2>());
static_assert(check_inner_degrees<3>());
static_assert(check_inner_degrees<4>());
static_assert(check_inner_degrees<5>());
static_assert(check_inner_degrees<6>());
static_assert(check_inner_degrees<7>());
static_assert(check_composition<7, 3, double>());

using line = poly::polynomial_t<int, 1>;
constexpr auto x =
    poly::static_poly<poly::polynomial_t<line, 1>{line{0, 1}, line{0, 0}}>{};
constexpr auto y =
    poly::static_poly<poly::polynomial_t<line, 1>{line{0, 0}, line{1, 0}}>{};
constexpr auto energy = x * x + x * y + poly::constant<2> * y * y;
static_assert(decltype(energy)::degree == 2);
static_assert(decltype(energy)::value_type::degree == 2);
static_assert(energy(2, 3) == 28);
static_assert(energy(2)(3) == 28);
static_assert(t3(energy)(2, 3) == t3(28));
static_assert(poly::evaluate(poly::estrin, t3, energy) == t3(energy));

static_assert(poly::evaluate(poly::estrin, energy, 2)(3) == 28);
static_assert(poly::evaluate(poly::dorn<2>, energy, 2)(3) == 28);
static_assert(poly::same_polynomial(energy(t2, t3),
                                    t2 *t2 + t2 * t3 +
                                        poly::constant<2> * t3 * t3));
static_assert(polygnition::fma(x, y, energy) == x * y + energy);
static_assert(poly::differentiate(energy)(2, 3) == 7);

// Expanding around a symbolic point produces polynomial-valued derivatives.
constexpr auto expansion = poly::series_expansion<2>(t3, t2);
static_assert(expansion.coeff(0) == t6);
static_assert(poly::same_polynomial(expansion.derivative<1>(),
                                    poly::differentiate(t3)(t2)));
static_assert(
    poly::same_polynomial(expansion.derivative<2>(),
                          poly::differentiate(poly::differentiate(t3))(t2)));
constexpr poly::dual<line> symbolic_seed{line{0, 1}, line{1, 0}};
constexpr auto symbolic_jet = t3(symbolic_seed);
static_assert(symbolic_jet.coeff(0) == t3);
static_assert(poly::same_polynomial(symbolic_jet.derivative<1>(),
                                    poly::differentiate(t3)));
static_assert(poly::evaluate(poly::estrin, t3, symbolic_seed) == symbolic_jet);
static_assert(poly::evaluate(poly::dorn<2>, t3, symbolic_seed) == symbolic_jet);
static_assert(poly::same_polynomial(energy(symbolic_seed).coeff(0),
                                    energy(line{1, 0})));

// Truncation is an algebraic rule; inner polynomial degrees still grow.
constexpr poly::taylor_series<line, 2> a{line{1, 0}, line{0, 1}, line{1, 1}};
constexpr poly::dual<line> b{line{2, 1}, line{1, 0}};
static_assert(std::same_as<std::remove_cvref_t<decltype(a * b)>,
                           poly::dual<poly::polynomial_t<int, 2>>>);
static_assert(polygnition::fma(a, b, b) == a * b + b);
static_assert(polygnition::fma(b, b, a) == b * b + a);
static_assert(!poly::detail::coefficient_liftable_to<
              poly::taylor_series<double, 2>, poly::dual<double>>);
static_assert(poly::detail::coefficient_liftable_to<
              poly::dual<double>, poly::taylor_series<double, 2>>);
} // namespace

int main() {
  ut::test("runtime_and_static_storage_mix_without_losing_precision") = [] {
    auto const inner = poly::polynomial_t{2.0F, 1.0F};
    auto const p = poly::polynomial_t{1.0, -2.0, 3.0};
    auto const r = p(inner);
    static_assert(
        std::same_as<decltype(r), poly::polynomial_t<double, 2> const>);
    ut::expect(r == poly::polynomial_t{4.0, 0.0, 2.0});
    ut::expect(t3(inner)(0.25) == t3(inner(0.25)));
    ut::expect(p(t2)(0.25) == p(t2(0.25)));
    ut::expect(poly::prepare(poly::automatic, p,
                             poly::for_argument<decltype(inner)>)(inner) == r);
  };

  ut::test("leading_zero_storage_and_degree_zero_substitution") = [] {
    constexpr auto p = poly::literal<0, 2, 1>();
    constexpr auto raw = p(t2);
    static_assert(decltype(raw)::degree == 4);
    static_assert(decltype(poly::trim(raw))::degree == 2);
    static_assert(poly::trim(raw) == poly::literal<4, 0, -1>());
    static_assert(poly::literal<7>()(t3) == poly::literal<7>());
    static_assert(t3(poly::literal<2>()) == poly::literal<26>());
    ut::expect(true);
  };

  ut::test("complex_coefficients_and_lanes_compose") = [] {
    auto const p = poly::polynomial_t<std::complex<double>, 2>{
        std::complex<double>{1.0, 2.0}, std::complex<double>{-2.0, 1.0},
        std::complex<double>{3.0, -1.0}};
    auto const q = poly::polynomial_t{2.0F, -0.5F};
    auto const r = p(q);
    static_assert(
        std::same_as<decltype(r),
                     poly::polynomial_t<std::complex<double>, 2> const>);
    auto const xs = std::array{-0.5F, 0.0F, 0.25F, 0.5F};
    auto const lanes = polygnition::lanes<float, 4>::load(xs.data());
    auto const values = r(lanes);
    for (std::size_t i = 0; i < xs.size(); ++i) {
      auto const expected = p(q(xs[i]));
      ut::expect(ut::approx(values.real[i], expected.real(), 1e-12));
      ut::expect(ut::approx(values.imag[i], expected.imag(), 1e-12));
    }
    auto const jet = p(poly::dual<float>{1.0F, 0.5F});
    static_assert(
        std::same_as<decltype(jet), poly::dual<std::complex<double>> const>);
    ut::expect(jet.coeff(0) == p(0.5));
    ut::expect(jet.coeff(1) == poly::differentiate(p)(0.5));
  };

  ut::test("preprocessed_forms_accept_polynomial_substitution") = [] {
    constexpr auto quartic = poly::literal<1.0, 2.0, 3.0, 4.0, 5.0>();
    constexpr auto motzkin = poly::prepare(poly::motzkin, quartic);
    constexpr auto quintic = poly::literal<2.0, 3.0, 4.0, -7.0, -70.0, -29.0>();
    constexpr auto eve =
        poly::preprocess_knuth_eve(quintic, std::array{5.0, -7.0});
    constexpr auto from_motzkin = motzkin(t2);
    constexpr auto from_eve = eve(t2);
    static_assert(decltype(from_motzkin)::degree == 8);
    static_assert(decltype(from_eve)::degree == 10);
    for (double t : {-0.5, 0.0, 0.5}) {
      ut::expect(ut::approx(from_motzkin(t), quartic(t2(t)), 1e-10));
      ut::expect(ut::approx(from_eve(t), quintic(t2(t)), 1e-10));
    }
  };

  ut::test("convolution_visits_only_existing_products") = [] {
    using counted = polygnition::dev::counted_scalar;
    auto const p = poly::polynomial_t<counted, 3>{4, 0, -3, 0};
    auto const q = poly::polynomial_t<counted, 2>{2, 0, -1};
    counted::reset_counts();
    auto const r = p(q);
    ut::expect(counted::multiplications == 27);
    ut::expect(counted::additions == 27);
    ut::expect(r[0].value == 32 && r.back().value == -1);
    auto const infinity = std::numeric_limits<double>::infinity();
    auto const scaled = poly::polynomial_t{infinity, 0.0} * 2.0;
    ut::expect(scaled[0] == infinity && scaled[1] == 0.0);
  };
}
