#include <boost/ut.hpp>
#include <array>
#include <cmath>
#include <complex>
#include <limits>
#include <polygnition/knuth_eve.hpp>
#include <polygnition/prepared.hpp>
#include <span>
#include <type_traits>

namespace poly = polygnition::polynomial;
namespace ut = boost::ut;

namespace {
template <typename P>
[[nodiscard]] auto long_double_horner(P const &p, long double x) -> long double {
  auto y = 0.0L;
  for (auto const &coeff : p) {
    y = (y * x) + static_cast<long double>(coeff);
  }
  return y;
}

template <typename P>
[[nodiscard]] auto complex_long_double_horner(
    P const &p, std::complex<long double> z) -> std::complex<long double> {
  auto y = std::complex<long double>{};
  for (auto const &coeff : p) {
    y = (y * z) + static_cast<long double>(coeff);
  }
  return y;
}

template <typename Algorithm, typename P>
void check_real_strategy(Algorithm algorithm, P const &p,
                         std::span<double const> xs, double tolerance) {
  auto radius = 0.0;
  for (auto const x : xs) {
    radius = std::max(radius, std::abs(x));
  }
  auto const bound = poly::error_bound(algorithm, p, radius);
  ut::expect(bound >= 0.0);
  for (auto const x : xs) {
    auto const got = static_cast<long double>(poly::evaluate(algorithm, p, x));
    auto const oracle = long_double_horner(p, static_cast<long double>(x));
    auto const error = std::abs(got - oracle);
    ut::expect(error <= static_cast<long double>(bound) + tolerance)
        << "strategy error bound should cover long-double oracle";
  }
}

template <typename P>
void check_real_scheme_grid(P const &p, std::span<double const> xs) {
  check_real_strategy(poly::horner, p, xs, 4.0e-16);
  check_real_strategy(poly::estrin, p, xs, 8.0e-16);
  check_real_strategy(poly::dorn<2>, p, xs, 8.0e-16);
  check_real_strategy(poly::automatic, p, xs, 8.0e-16);
  check_real_strategy(poly::compensated, p, xs, 4.0e-16);
}

template <typename P>
void check_complex_knuth_grid(P const &p) {
  for (auto const z : std::array{std::complex<double>{0.25, -0.75},
                                 std::complex<double>{-0.5, 0.125},
                                 std::complex<double>{0.875, 0.375}}) {
    auto const got = poly::evaluate(poly::knuth, p, z);
    auto const oracle = complex_long_double_horner(
        p, {static_cast<long double>(z.real()), static_cast<long double>(z.imag())});
    auto const err = std::abs(std::complex<long double>{got.real(), got.imag()} -
                              oracle);
    auto const bound = poly::error_bound(poly::knuth, p, z);
    ut::expect(err <= static_cast<long double>(bound) + 4.0e-16L);
  }
}

using safe_static_quartic =
    decltype(poly::literal<1.0, 2.0, 3.0, 4.0, 5.0>());
using runtime_quartic = poly::polynomial_t<double, 4>;
using runtime_degree20 = poly::polynomial_t<double, 20>;
using runtime_quadratic = poly::polynomial_t<double, 2>;

static_assert(poly::detail::coefficient_liftable_to<
              polygnition::split_complex<polygnition::lanes<double, 4>>,
              std::complex<float>>);
static_assert(poly::detail::coefficient_liftable_to<
              polygnition::split_complex<polygnition::lanes<double, 4>>,
              float>);
static_assert(!poly::detail::coefficient_liftable_to<
              double, std::complex<double>>);

constexpr auto lifted_complex_lane = poly::detail::lift_coefficient<
    polygnition::split_complex<polygnition::lanes<double, 4>>>(
    std::complex<float>{1.5F, -0.25F});
static_assert(lifted_complex_lane.real[0] == 1.5);
static_assert(lifted_complex_lane.imag[3] == -0.25);

[[nodiscard]] consteval auto split_lane_magnitude_bound_round_trips() -> bool {
  constexpr auto real = std::array{1.0, -4.0, 2.0};
  constexpr auto imag = std::array{0.5, 3.0, -8.0};
  auto const z = polygnition::split_complex<polygnition::lanes<double, 3>>{
      polygnition::lanes<double, 3>::load(real.data()),
      polygnition::lanes<double, 3>::load(imag.data())};
  return poly::magnitude_bound<double>(z) == 12.0;
}

static_assert(split_lane_magnitude_bound_round_trips());

static_assert(poly::detail::has_evaluation_scheme<poly::algorithm::compensated_t>);
static_assert(requires(runtime_quartic p) {
  poly::error_bound(poly::compensated, p, 1.0);
});
} // namespace

int main() {
  ut::test("scheme_grid_real_polynomials_match_long_double_reference") = [] {
    auto const xs = std::array{-0.875, -0.25, 0.0, 0.375, 0.9};
    check_real_scheme_grid(poly::polynomial_t<double, 6>{
                               0.125, -1.75, 3.5, -0.0625, 8.0, -11.0, 0.5},
                           xs);
    check_real_scheme_grid(poly::polynomial_t<double, 12>{
                               1.0, -0.5, 0.25, -0.125, 0.0625, -0.03125,
                               0.015625, -0.0078125, 0.00390625, -0.001953125,
                               0.0009765625, -0.00048828125, 0.000244140625},
                           xs);
  };

  ut::test("preprocessed_subjects_match_their_source_polynomial") = [] {
    constexpr auto quartic = poly::literal<1.0, 2.0, 3.0, 4.0, 5.0>();
    constexpr auto motzkin_pre = poly::preprocess_motzkin(quartic);
    constexpr auto eve_source = poly::literal<2.0, 3.0, 4.0, -7.0, -70.0, -29.0>();
    constexpr auto eve_pre = poly::preprocess_knuth_eve(eve_source,
                                                        std::array{5.0, -7.0});
    constexpr auto motzkin_selected = poly::prepare(poly::automatic, motzkin_pre);
    constexpr auto eve_selected = poly::prepare(poly::automatic, eve_pre);
    static_assert(std::is_same_v<decltype(motzkin_selected.algorithm),
                                 poly::algorithm::motzkin_t>);
    static_assert(std::is_same_v<decltype(eve_selected.algorithm),
                                 poly::algorithm::knuth_eve_t>);

    for (auto const x : std::array{-0.5, 0.25, 1.0}) {
      ut::expect(ut::approx(poly::evaluate(poly::automatic, motzkin_pre, x),
                            poly::evaluate(poly::horner, quartic, x), 1e-12));
      ut::expect(ut::approx(poly::evaluate(poly::automatic, eve_pre, x),
                            poly::evaluate(poly::horner, eve_source, x), 1e-12));
      ut::expect(poly::error_bound(poly::automatic, motzkin_pre, 1.0) > 0.0);
      ut::expect(poly::error_bound(poly::automatic, eve_pre, 1.0) > 0.0);
    }
  };

  ut::test("complex_knuth_grid_matches_long_double_reference") = [] {
    check_complex_knuth_grid(poly::polynomial_t<double, 2>{
        0.206572083826147, 0.413144167652294, 0.206572083826147});
    check_complex_knuth_grid(poly::polynomial_t<double, 8>{
        0.03125, -0.125, 0.25, -0.5, 1.0, -1.5, 2.0, -2.5, 3.0});
  };

  ut::test("selection_prepare_resolves_to_the_selected_strategy") = [] {
    constexpr auto static_prepared = poly::prepare(poly::automatic,
                                                   safe_static_quartic{});
    constexpr auto wide_prepared = poly::prepare(poly::automatic,
                                                 runtime_degree20{});

    static_assert(std::is_same_v<decltype(static_prepared.algorithm),
                                 poly::algorithm::motzkin_t>);
    static_assert(std::is_same_v<
                  std::remove_cvref_t<decltype(static_prepared.representation)>,
                  poly::motzkin_preprocessed_t<double>>);
    static_assert(std::is_same_v<decltype(wide_prepared.algorithm),
                                 poly::algorithm::dorn_t<4>>);
    ut::expect(ut::approx(static_prepared(0.25),
                          poly::evaluate(poly::automatic,
                                         safe_static_quartic{}, 0.25),
                          1e-12));
  };
}
