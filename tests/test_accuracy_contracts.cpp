#include <boost/ut.hpp>
#include <array>
#include <bit>
#include <cfenv>
#include <cmath>
#include <complex>
#include <cstdint>
#include <limits>
#include <polygnition/poly.hpp>
#include <polygnition/taylor.hpp>
#include <type_traits>

namespace poly = polygnition::polynomial;
namespace ut = boost::ut;

namespace {
struct scalar_wrapper {
  double value;

  [[nodiscard]] constexpr operator double() const noexcept { return value; }
};

[[nodiscard]] auto long_double_horner(auto const &p, long double x)
    -> long double {
  auto accum = 0.0L;
  for (auto const coeff : p) {
    accum = (accum * x) + static_cast<long double>(coeff);
  }
  return accum;
}

[[nodiscard]] auto complex_long_double_horner(
    auto const &p, std::complex<long double> z) -> std::complex<long double> {
  auto accum = std::complex<long double>{};
  for (auto const coeff : p) {
    accum = (accum * z) + static_cast<long double>(coeff);
  }
  return accum;
}

[[nodiscard]] auto bivariate_long_double_horner(auto const &p, long double x,
                                                long double y) -> long double {
  auto accum = 0.0L;
  for (auto const &coeff : p) {
    accum = (accum * x) + long_double_horner(coeff, y);
  }
  return accum;
}

template <typename P, typename X>
concept can_compute_error_bound = requires(P const &p, X xmax) {
  poly::error_bound(p, xmax);
};

template <typename Algorithm, typename P, typename... Bounds>
concept can_compute_algorithm_error_bound =
    requires(Algorithm algorithm, P const &p, Bounds const &...bounds) {
      poly::error_bound(algorithm, p, bounds...);
    };

static_assert(can_compute_error_bound<poly::polynomial_t<double, 2>, double>);
static_assert(can_compute_error_bound<poly::polynomial_t<int, 2>, double>);
static_assert(!can_compute_error_bound<poly::polynomial_t<int, 2>, int>);
static_assert(can_compute_error_bound<poly::polynomial_t<double, 2>,
                                      std::complex<double>>);
static_assert(can_compute_algorithm_error_bound<
              poly::algorithm::horner_t, poly::polynomial_t<double, 4>, double>);
static_assert(can_compute_algorithm_error_bound<
              poly::algorithm::horner_t,
              poly::polynomial_t<scalar_wrapper, 1>, double>);
static_assert(can_compute_algorithm_error_bound<
              poly::algorithm::horner_t,
              poly::polynomial_t<std::complex<double>, 4>, double>);
static_assert(can_compute_algorithm_error_bound<
              poly::algorithm::estrin_t, poly::polynomial_t<double, 4>, double>);
static_assert(can_compute_algorithm_error_bound<
              poly::algorithm::dorn_t<2>, poly::polynomial_t<double, 4>, double>);
static_assert(can_compute_algorithm_error_bound<
              poly::algorithm::motzkin_t, poly::polynomial_t<double, 4>, double>);
static_assert(can_compute_algorithm_error_bound<
              poly::algorithm::knuth_t, poly::polynomial_t<double, 4>, double>);
static_assert(can_compute_algorithm_error_bound<
              poly::algorithm::horner_t, poly::polynomial_t<double, 4>,
              poly::dual<double>>);
static_assert(can_compute_algorithm_error_bound<
              poly::algorithm::motzkin_t, poly::polynomial_t<double, 4>,
              poly::dual<double>>);
static_assert(can_compute_algorithm_error_bound<
              poly::algorithm::horner_t, poly::polynomial_t<double, 4>,
              poly::dual<polygnition::split_complex<double>>>);
static_assert(can_compute_algorithm_error_bound<
              poly::algorithm::horner_t,
              poly::polynomial_t<polygnition::split_complex<double>, 4>,
              poly::dual<double>>);
static_assert(std::is_aggregate_v<poly::motzkin_preprocessed_t<double>>);
static_assert(std::is_aggregate_v<poly::motzkin_preprocessed_t<float>>);
static_assert(sizeof(poly::motzkin_preprocessed_t<double>) ==
              5 * sizeof(double));
static_assert(sizeof(poly::motzkin_preprocessed_t<float>) == 5 * sizeof(float));
static_assert(
    std::is_trivially_copyable_v<poly::motzkin_preprocessed_t<double>>);

} // namespace

int main() {
  ut::test("constexpr_horner_error_bound") = [] {
    constexpr auto p = poly::literal<1.0, -2.0, 3.0, -4.0, 5.0>();
    constexpr auto bound = poly::error_bound(p, 1.0);
    static_assert(bound > 0.0);
    static_assert(std::isfinite(bound));
    auto const x = 0.625;
    auto const got = poly::evaluate(poly::horner, p, x);
    auto const oracle = long_double_horner(p, x);
    ut::expect(std::abs(got - oracle) <= bound);
  };

  ut::test("degree-zero evaluators project coefficients") = [] {
    auto const p = poly::polynomial_t<double, 0>{7.0};
    auto const unused = std::numeric_limits<double>::signaling_NaN();
    auto const check_real = [&]<typename Algorithm>(Algorithm algorithm) {
      std::feclearexcept(FE_ALL_EXCEPT);
      ut::expect(poly::evaluate(algorithm, p, unused) == 7.0);
      ut::expect(poly::error_bound(algorithm, p, unused) == 0.0);
      ut::expect((std::fetestexcept(FE_INVALID) & FE_INVALID) == 0);
    };

    check_real(poly::horner);
    check_real(poly::estrin);
    check_real(poly::dorn<2>);

    std::feclearexcept(FE_ALL_EXCEPT);
    auto const got = poly::evaluate(
        poly::knuth, p, std::complex<double>{unused, unused});
    ut::expect(got == std::complex<double>{7.0, 0.0});
    ut::expect(poly::error_bound(poly::knuth, p, unused) == 0.0);
    ut::expect((std::fetestexcept(FE_INVALID) & FE_INVALID) == 0);

    using inner = poly::polynomial_t<double, 2>;
    auto const inner_p = inner{1.0, -2.0, 3.0};
    auto const outer = poly::polynomial_t<inner, 0>{inner_p};
    std::feclearexcept(FE_ALL_EXCEPT);
    auto const outer_value =
        poly::evaluate(poly::multivariate_horner, outer, unused, 0.25);
    auto const outer_bound =
        poly::error_bound(poly::multivariate_horner, outer, unused, 1.0);
    ut::expect(outer_value == poly::evaluate(inner_p, 0.25));
    ut::expect(outer_bound == poly::error_bound(inner_p, 1.0));
    ut::expect((std::fetestexcept(FE_INVALID) & FE_INVALID) == 0);
  };

  ut::test("bounds include inexact scalar lifts") = [] {
    static_assert(std::numeric_limits<double>::digits < 64);
    constexpr auto first_inexact =
        (std::uint64_t{1} << std::numeric_limits<double>::digits) + 1;
    constexpr auto conversion_error = [](std::uint64_t source, double result) {
      auto const rounded = static_cast<std::uint64_t>(result);
      return source < rounded ? rounded - source : source - rounded;
    };
    constexpr auto source = first_inexact;
    auto const constant = poly::polynomial_t<std::uint64_t, 0>{source};
    auto const got = poly::evaluate(poly::horner, constant, 0.0);
    auto const bound = poly::error_bound(poly::horner, constant, 0.0);
    auto const error = conversion_error(source, got);

    ut::expect(error > 0);
    ut::expect(std::isfinite(bound));
    ut::expect(static_cast<double>(error) <= bound);

    auto const identity = poly::polynomial_t<double, 1>{1.0, 0.0};
    auto const identity_got = poly::evaluate(poly::horner, identity, source);
    auto const argument_bound =
        poly::error_bound(poly::horner, identity, source);
    ut::expect(std::isfinite(argument_bound));
    ut::expect(static_cast<double>(conversion_error(source, identity_got)) <=
               argument_bound);
  };

  ut::test("scalar wrappers inherit trace bounds") = [] {
    auto const p = poly::polynomial_t<scalar_wrapper, 1>{scalar_wrapper{0.1},
                                                         scalar_wrapper{-0.2}};
    auto const x = 0.37;
    auto const got = poly::evaluate(poly::horner, p, x);
    auto const oracle = static_cast<long double>(p[0].value) *
                            static_cast<long double>(x) +
                        static_cast<long double>(p[1].value);
    auto const bound = poly::error_bound(poly::horner, p, x);

    ut::expect(std::isfinite(bound));
    ut::expect(std::abs(static_cast<long double>(got) - oracle) <= bound);

  };

  ut::test("structured_dual_bound_covers_projected_norm") = [] {
    auto const expect_covered = [](auto const &got, auto const &oracle,
                                   double bound) {
      auto error = 0.0L;
      for (auto i = std::size_t{}; i < got.size(); ++i) {
        error += std::abs(static_cast<long double>(got[i].real) -
                          oracle[i].real);
        error += std::abs(static_cast<long double>(got[i].imag) -
                          oracle[i].imag);
      }
      ut::expect(error <= bound);
    };

    constexpr auto real_p = poly::literal<1.0, -2.0, 3.0, -4.0, 5.0>();
    auto const split_dual = poly::dual<polygnition::split_complex<double>>{
        polygnition::split_complex<double>{0.25, -0.125},
        polygnition::split_complex<double>{0.625, -0.5}};
    auto const split_dual_oracle =
        poly::dual<polygnition::split_complex<long double>>{
            polygnition::split_complex<long double>{0.25L, -0.125L},
            polygnition::split_complex<long double>{0.625L, -0.5L}};
    auto const split_dual_bounds =
        poly::dual<polygnition::split_complex<double>>{
            polygnition::split_complex<double>{1.0, 1.0},
            polygnition::split_complex<double>{1.0, 1.0}};
    auto const bound =
        poly::error_bound(poly::horner, real_p, split_dual_bounds);
    ut::expect(std::isfinite(bound));
    expect_covered(poly::evaluate(poly::horner, real_p, split_dual),
                   poly::evaluate(poly::horner, real_p, split_dual_oracle),
                   bound);
  };

  ut::test("complex_coefficient_bound_accepts_real_envelope") = [] {
    auto const p = poly::polynomial_t<std::complex<double>, 4>{
        std::complex<double>{0.125, -0.25},
        std::complex<double>{-1.75, 0.5},
        std::complex<double>{3.5, -0.75},
        std::complex<double>{-0.0625, 1.0},
        std::complex<double>{8.0, -1.25}};
    auto const x = 0.625;
    auto const got = poly::evaluate(poly::horner, p, x);
    auto oracle = std::complex<long double>{};
    for (auto const coefficient : p) {
      oracle = oracle * static_cast<long double>(x) +
               std::complex<long double>{coefficient.real(),
                                         coefficient.imag()};
    }
    auto const delta =
        std::complex<long double>{got.real(), got.imag()} - oracle;
    auto const bound = poly::error_bound(poly::horner, p, 1.0);

    ut::expect(std::isfinite(bound));
    ut::expect(std::abs(delta.real()) + std::abs(delta.imag()) <= bound);
  };

  ut::test("explicit_real_strategy_error_bounds_cover_oracle") = [] {
    constexpr auto p = poly::literal<0.125, -1.75, 3.5, -0.0625,
                                     8.0, -11.0, 0.5>();
    auto const x = 0.625;
    auto const oracle = long_double_horner(p, x);

    auto const check = [&]<typename Algorithm>(Algorithm algorithm) {
      auto const got = poly::evaluate(algorithm, p, x);
      auto const bound = poly::error_bound(algorithm, p, 1.0);
      ut::expect(bound > 0.0);
      ut::expect(std::isfinite(bound));
      ut::expect(std::abs(got - oracle) <= bound);
    };

    check(poly::horner);
    check(poly::estrin);
    check(poly::dorn<2>);
  };

  ut::test("mixed_precision_strategy_error_bounds_cover_oracle") = [] {
    constexpr auto p = poly::literal<1.0, 0.0, 0.0>();
    auto const x = 1.1F;
    auto const exact_x = static_cast<long double>(x);
    auto const oracle = exact_x * exact_x;

    auto const check = [&]<typename Algorithm>(Algorithm algorithm) {
      auto const got = poly::evaluate(algorithm, p, x);
      auto const bound = poly::error_bound(algorithm, p, x);
      ut::expect(bound > 0.0);
      ut::expect(std::isfinite(bound));
      ut::expect(std::abs(static_cast<long double>(got) - oracle) <= bound);
    };

    check(poly::horner);
    check(poly::estrin);
    check(poly::dorn<2>);
  };

  ut::test("motzkin_and_automatic_error_bounds_cover_oracle") = [] {
    constexpr auto p = poly::literal<1.0, 2.0, 3.0, 4.0, 5.0>();
    constexpr auto pre = poly::preprocess_motzkin(p);
    auto const x = 0.25;
    auto const oracle = long_double_horner(p, x);

    auto const motzkin_bound = poly::error_bound(poly::motzkin, p, 1.0);
    auto const preprocessed_bound = poly::error_bound(poly::motzkin, pre, 1.0);

    ut::expect(std::isfinite(motzkin_bound));
    ut::expect(std::isfinite(preprocessed_bound));
    ut::expect(motzkin_bound >= preprocessed_bound);
    ut::expect(std::abs(poly::evaluate(poly::motzkin, p, x) - oracle) <=
               motzkin_bound);
  };

  ut::test("motzkin source and representation bounds keep distinct contracts") =
      [] {
    constexpr auto p = poly::literal<1.1, 2.2, -3.3, 4.4, -5.5>();
    constexpr auto pre = poly::preprocess_motzkin(p);
    auto const source_bound = poly::error_bound(poly::motzkin, p, 1.0);
    auto const representation_bound =
        poly::error_bound(poly::motzkin, pre, 1.0);

    ut::expect(source_bound >= representation_bound);
    for (auto const x : std::array{-0.875, -0.25, 0.25, 0.875}) {
      auto const source_value = poly::evaluate(poly::motzkin, p, x);
      auto const source_oracle = long_double_horner(p, x);
      ut::expect(std::abs(static_cast<long double>(source_value) -
                          source_oracle) <= source_bound);

      auto const representation_value = poly::evaluate(poly::motzkin, pre, x);
      auto const representation_oracle =
          poly::evaluate(poly::motzkin, pre, static_cast<long double>(x));
      ut::expect(std::abs(static_cast<long double>(representation_value) -
                          representation_oracle) <= representation_bound);
    }
  };

  ut::test("complex envelopes obey layout and radius contracts") = [] {
    constexpr auto motzkin_source =
        poly::literal<1.1, 2.2, -3.3, 4.4, -5.5>();
    constexpr auto knuth_source =
        poly::literal<0.206572083826147, 0.413144167652294,
                      0.206572083826147>();
    constexpr auto radius = 1.5;
    auto const diagonal = radius / std::sqrt(2.0);
    auto const points =
        std::array{std::complex<double>{radius, 0.0},
                   std::complex<double>{0.0, -radius},
                   std::complex<double>{diagonal, diagonal},
                   std::complex<double>{0.625, -0.875},
                   std::complex<double>{-0.5, 0.75}};

    auto const check = [&]<typename Algorithm, typename Subject,
                          typename Source>(Algorithm algorithm,
                                           Subject const &subject,
                                           Source const &source,
                                           bool scalar_radius) {
      auto const radius_bound = poly::error_bound(algorithm, subject, radius);
      ut::expect(std::isfinite(radius_bound));
      for (auto const z : points) {
        auto const envelope = std::complex<double>{std::abs(z.real()),
                                                   std::abs(z.imag())};
        auto const split_envelope = polygnition::split_complex<double>{
            envelope.real(), envelope.imag()};
        auto const complex_bound =
            poly::error_bound(algorithm, subject, envelope);
        auto const split_bound =
            poly::error_bound(algorithm, subject, split_envelope);
        auto const got = poly::evaluate(algorithm, subject, z);
        auto const oracle = complex_long_double_horner(
            source, {static_cast<long double>(z.real()),
                     static_cast<long double>(z.imag())});
        auto const delta =
            std::complex<long double>{got.real(), got.imag()} - oracle;
        auto const component_error =
            std::abs(delta.real()) + std::abs(delta.imag());

        ut::expect(std::isfinite(complex_bound));
        ut::expect(std::isfinite(split_bound));
        if (scalar_radius) {
          ut::expect(radius_bound >= complex_bound);
        }
        ut::expect(complex_bound == split_bound);
        ut::expect(component_error <= complex_bound);
      }
    };

    check(poly::horner, knuth_source, knuth_source, false);
    check(poly::estrin, knuth_source, knuth_source, false);
    check(poly::dorn<2>, knuth_source, knuth_source, false);
    check(poly::motzkin, motzkin_source, motzkin_source, true);
    check(poly::knuth, knuth_source, knuth_source, true);
  };

  ut::test("multivariate_horner_error_bound_covers_nested_oracle") = [] {
    using inner = poly::polynomial_t<double, 1>;
    constexpr auto surface =
        poly::polynomial_t<inner, 2>{inner{0.125, -0.5}, inner{1.5, 2.0},
                                     inner{-3.0, 4.0}};
    auto const x = 0.25;
    auto const y = -0.5;
    auto const got = poly::evaluate(poly::multivariate_horner, surface, x, y);
    auto const oracle = bivariate_long_double_horner(surface, x, y);
    auto const explicit_bound =
        poly::error_bound(poly::multivariate_horner, surface, 1.0, 1.0);
    ut::expect(explicit_bound > 0.0);
    ut::expect(std::abs(static_cast<long double>(got) - oracle) <=
               explicit_bound);
  };

  ut::test("degree-zero multivariate bound projects to its coefficient") = [] {
    constexpr auto coefficient = poly::literal<1.0, -2.0, 3.0>();
    constexpr auto constant_outer = poly::polynomial_t{coefficient};
    constexpr auto inner_radius = 0.75;
    auto const coefficient_bound =
        poly::error_bound(poly::horner, coefficient, inner_radius);

    ut::expect(poly::error_bound(
                   poly::multivariate_horner, constant_outer,
                   std::numeric_limits<double>::infinity(), inner_radius) ==
               coefficient_bound);
    ut::expect(poly::error_bound(
                   poly::multivariate_horner, constant_outer,
                   std::numeric_limits<double>::quiet_NaN(), inner_radius) ==
               coefficient_bound);
  };

}
