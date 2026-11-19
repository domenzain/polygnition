#include <array>
#include <boost/ut.hpp>
#include <cmath>
#include <complex>
#include <limits>
#include <polygnition/newton.hpp>
#include <polygnition/prepared.hpp>
#include <polygnition/taylor.hpp>
#include <type_traits>

namespace poly = polygnition::polynomial;
namespace ut = boost::ut;

namespace {
struct opaque_argument {};
struct opaque_result {
  double value{};
  constexpr opaque_result() = default;
  constexpr opaque_result(double v) : value(v) {}
  friend constexpr auto operator==(opaque_result, opaque_result)
      -> bool = default;
};
constexpr auto operator*(double value, opaque_argument) -> opaque_result {
  return value;
}
constexpr auto operator+(opaque_result result, double value) -> opaque_result {
  return result.value + value;
}
constexpr auto opaque_constant =
    poly::preprocess_newton(std::array{3.0}, std::array{7.0});
static_assert(opaque_constant(opaque_argument{}).value == 7.0);

constexpr auto shifted = poly::preprocess_newton(
    std::array{999999.0, 1000000.0, 1000001.0, 1000002.0},
    std::array{-1.0, 1.0, 3.0, 11.0});
static_assert(shifted(1000000.125) == 1.126953125);
constexpr auto jet = shifted(poly::dual<double>{1.0, 1000000.125});
static_assert(jet.derivative<0>() == 1.126953125);
static_assert(jet.derivative<1>() == 1.046875);
static_assert(
    std::same_as<poly::selected_algorithm_t<decltype(shifted), double>,
                 poly::algorithm::newton_t>);
constexpr auto selected = poly::prepare(poly::automatic, shifted);
static_assert(selected(1000000.125) == 1.126953125);

template <typename X, typename Y>
concept can_interpolate = requires(X x, Y y) { poly::preprocess_newton(x, y); };
static_assert(!can_interpolate<std::array<int, 2>, std::array<int, 2>>);
static_assert(!can_interpolate<std::array<double, 0>, std::array<double, 0>>);
static_assert(!can_interpolate<std::array<double, 1>, std::array<double, 2>>);

template <std::size_t Count> auto interpolation_matches_lagrange() -> bool {
  auto nodes = std::array<double, Count>{};
  auto values = std::array<double, Count>{};
  for (std::size_t i = 0; i < Count; ++i) {
    nodes[i] = -1.0 + 2.0 * i / Count;
    values[i] = std::sin(nodes[i]) + (i % 3) * 0.125;
  }
  auto const form = poly::preprocess_newton(nodes, values);
  for (int sample = 0; sample <= 40; ++sample) {
    double const x = -1.0 + sample / 20.0;
    long double reference{};
    long double scale{};
    for (std::size_t i = 0; i < Count; ++i) {
      auto term = static_cast<long double>(values[i]);
      for (std::size_t j = 0; j < Count; ++j) {
        if (i != j)
          term *= (static_cast<long double>(x) - nodes[j]) /
                  (static_cast<long double>(nodes[i]) - nodes[j]);
      }
      reference += term;
      scale += std::abs(term);
    }
    if (std::abs(form(x) - reference) > 1e-12L * (1.0L + scale))
      return false;
  }
  return true;
}
} // namespace

int main() {
  ut::test("newton_matches_independent_lagrange_basis") = [] {
    ut::expect(interpolation_matches_lagrange<1>());
    ut::expect(interpolation_matches_lagrange<2>());
    ut::expect(interpolation_matches_lagrange<5>());
    ut::expect(interpolation_matches_lagrange<9>());
    ut::expect(interpolation_matches_lagrange<13>());
  };

  ut::test("newton_retains_shifted_basis") = [] {
    // Independent centered expression, including the represented double input.
    for (int i = -512; i <= 1024; ++i) {
      double const x = 1000000.0 + i / 512.0;
      long double const t = static_cast<long double>(x) - 1000000.0L;
      auto const expected = 1.0L + t + t * t * t;
      ut::expect(std::abs(static_cast<long double>(shifted(x)) - expected) <
                 1e-14L);
    }
  };

  ut::test("newton_uses_the_same_graded_fold") = [] {
    constexpr auto form = poly::preprocess_newton(
        std::array{-1.0, 0.0, 1.0, 2.0}, std::array{-1.0, 1.0, 3.0, 11.0});
    constexpr auto variable = poly::literal<1.0, 0.0>();
    constexpr auto expanded = form(variable);
    static_assert(
        poly::same_polynomial(expanded, poly::literal<1.0, 0.0, 1.0, 1.0>()));
    constexpr auto series = form(poly::taylor_series<double, 2>{0.0, 1.0, 0.5});
    static_assert(series.derivative<0>() == 1.625);
    static_assert(series.derivative<1>() == 1.75);
    static_assert(series.derivative<2>() == 3.0);
    static_assert(decltype(series)::degree == 2);

    auto const z = std::complex<double>{0.25, 0.5};
    ut::expect(std::abs(form(z) - (z * z * z + z + 1.0)) < 1e-14);
    auto const bound = poly::error_bound(form, 2.0);
    ut::expect(bound > 0.0 && std::isfinite(bound));
    for (int i = -64; i <= 64; ++i) {
      double const x = i / 32.0;
      long double const reference =
          1.0L + x + static_cast<long double>(x) * x * x;
      ut::expect(std::abs(form(x) - reference) <= bound);
    }
  };

  ut::test("newton_prepared_batches_and_ownership") = [] {
    auto evaluator = [] {
      auto nodes = std::array{-1.0, 0.0, 1.0, 2.0};
      auto values = std::array{-1.0, 1.0, 3.0, 11.0};
      return poly::prepare(poly::automatic,
                           poly::preprocess_newton(nodes, values),
                           poly::for_throughput_argument<double>);
    }();
    auto xs = std::array{-1.0, -0.5, 0.0, 0.5, 1.0, 1.5, 2.0};
    auto ys = std::array<double, xs.size()>{};
    (void)evaluator(poly::batch_input(xs), poly::batch_output(ys));
    for (std::size_t i = 0; i < xs.size(); ++i) {
      ut::expect(ys[i] == 1.0 + xs[i] + xs[i] * xs[i] * xs[i]);
    }
  };

  ut::test("newton_constant_and_node_order") = [] {
    constexpr auto constant =
        poly::preprocess_newton(std::array{3}, std::array{7.0});
    static_assert(constant(99.0) == 7.0);
    constexpr auto reverse = poly::preprocess_newton(
        std::array{2, 1, 0, -1}, std::array{11.0, 3.0, 1.0, -1.0});
    static_assert(reverse(0.5) == 1.625);
  };

  ut::test("newton_rejects_invalid_nodes_and_values") = [] {
    auto const inf = std::numeric_limits<double>::infinity();
    auto const nan = std::numeric_limits<double>::quiet_NaN();
    for (auto nodes :
         {std::array{0.0, 0.0}, std::array{0.0, inf}, std::array{0.0, nan}}) {
      ut::expect(ut::throws<std::invalid_argument>(
          [&] { (void)poly::preprocess_newton(nodes, std::array{1.0, 2.0}); }));
    }
    ut::expect(ut::throws<std::invalid_argument>([&] {
      (void)poly::preprocess_newton(std::array{0.0, 1.0}, std::array{1.0, nan});
    }));
  };
}
