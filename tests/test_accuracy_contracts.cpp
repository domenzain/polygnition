#include <boost/ut.hpp>
#include <array>
#include <bit>
#include <cfenv>
#include <cmath>
#include <complex>
#include <cstdint>
#include <limits>
#include <polygnition/poly.hpp>
#include <polygnition/knuth_eve.hpp>
#include <polygnition/taylor.hpp>
#include <type_traits>

namespace poly = polygnition::polynomial;
namespace ut = boost::ut;

namespace {
struct double_double {
  double hi;
  double lo;
};

struct scalar_wrapper {
  double value;

  [[nodiscard]] constexpr operator double() const noexcept { return value; }
};

[[nodiscard]] constexpr auto renormalize(double hi, double lo)
    -> double_double {
  auto const sum = poly::detail::two_sum(hi, lo);
  return {.hi = sum.value, .lo = sum.error};
}

[[nodiscard]] constexpr auto dd_add(double_double a, double b)
    -> double_double {
  auto const sum = poly::detail::two_sum(a.hi, b);
  auto const correction = poly::detail::two_sum(a.lo, sum.error);
  return renormalize(sum.value, correction.value + correction.error);
}

[[nodiscard]] constexpr auto dd_mul(double_double a, double b)
    -> double_double {
  auto const product = poly::detail::two_prod(a.hi, b);
  return renormalize(product.value, (a.lo * b) + product.error);
}

[[nodiscard]] constexpr auto dd_horner(auto const &p, double x) -> double {
  auto accum = double_double{.hi = 0.0, .lo = 0.0};
  for (auto const coeff : p) {
    accum = dd_add(dd_mul(accum, x), static_cast<double>(coeff));
  }
  return accum.hi + accum.lo;
}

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

[[nodiscard]] auto ordered_bits(double value) -> std::uint64_t {
  auto bits = std::bit_cast<std::uint64_t>(value);
  if ((bits >> 63U) != 0U) {
    bits = ~bits + 1U;
  } else {
    bits |= (std::uint64_t{1} << 63U);
  }
  return bits;
}

[[nodiscard]] auto ulp_distance(double a, double b) -> std::uint64_t {
  auto const ai = ordered_bits(a);
  auto const bi = ordered_bits(b);
  return ai > bi ? ai - bi : bi - ai;
}

template <std::floating_point T>
[[nodiscard]] consteval auto two_prod_recovers_rounding_error() -> bool {
  auto offset = T{1};
  constexpr auto offset_bits = (std::numeric_limits<T>::digits / 2) + 1;
  for (auto i = 0; i < offset_bits; ++i) {
    offset /= T{2};
  }
  auto const residual = offset * offset;
  auto const product = poly::detail::two_prod(T{1} + offset, T{1} - offset);
  return product.value == T{1} && product.error == -residual;
}

static_assert(two_prod_recovers_rounding_error<float>());
static_assert(two_prod_recovers_rounding_error<double>());
static_assert(two_prod_recovers_rounding_error<long double>());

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
              poly::algorithm::compensated_t,
              poly::polynomial_t<scalar_wrapper, 0>, double>);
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
              poly::algorithm::compensated_t, poly::polynomial_t<double, 4>,
              double>);
static_assert(can_compute_algorithm_error_bound<
              decltype(poly::automatic), poly::polynomial_t<double, 4>, double>);
static_assert(can_compute_algorithm_error_bound<
              poly::algorithm::horner_t, poly::polynomial_t<double, 4>,
              poly::dual<double>>);
static_assert(can_compute_algorithm_error_bound<
              decltype(poly::automatic), poly::polynomial_t<double, 4>,
              poly::dual<double>>);
static_assert(can_compute_algorithm_error_bound<
              poly::algorithm::motzkin_t, poly::polynomial_t<double, 4>,
              poly::dual<double>>);
static_assert(can_compute_algorithm_error_bound<
              poly::algorithm::knuth_eve_t,
              poly::knuth_eve_preprocessed_t<double, 5>, poly::dual<double>>);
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

template <typename Algorithm, typename P>
void expect_ulp(Algorithm algorithm, P const &p, double x,
                std::uint64_t max_ulp) {
  auto const got = poly::evaluate(algorithm, p, x);
  auto const oracle = dd_horner(p, x);
  ut::expect(ulp_distance(got, oracle) <= max_ulp);
}

template <typename Algorithm, typename P>
void expect_abs(Algorithm algorithm, P const &p, double x, double max_abs) {
  auto const got = poly::evaluate(algorithm, p, x);
  auto const oracle = dd_horner(p, x);
  ut::expect(std::abs(got - oracle) <= max_abs);
}
} // namespace

int main() {
  ut::test("constexpr_horner_error_bound") = [] {
    constexpr auto p = poly::literal<1.0, -2.0, 3.0, -4.0, 5.0>();
    constexpr auto bound = poly::error_bound(p, 1.0);
    static_assert(bound > 0.0);
    static_assert(std::isfinite(bound));
    auto const x = 0.625;
    auto const got = poly::evaluate(poly::horner, p, x);
    auto const oracle = dd_horner(p, x);
    ut::expect(std::abs(got - oracle) <= bound);
    ut::expect(bound == poly::error_bound(poly::automatic, p, 1.0));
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
    check_real(poly::compensated);

    std::feclearexcept(FE_ALL_EXCEPT);
    auto const got = poly::evaluate(
        poly::knuth, p, std::complex<double>{unused, unused});
    ut::expect(got == std::complex<double>{7.0, 0.0});
    ut::expect(poly::error_bound(poly::knuth, p, unused) == 0.0);
    ut::expect((std::fetestexcept(FE_INVALID) & FE_INVALID) == 0);

    auto const eve = poly::preprocess_knuth_eve(p, std::array<double, 0>{});
    std::feclearexcept(FE_ALL_EXCEPT);
    ut::expect(poly::evaluate(poly::knuth_eve, eve, unused) == 7.0);
    ut::expect(poly::error_bound(poly::knuth_eve, eve, unused) == 0.0);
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

    auto const compensated_got =
        poly::evaluate(poly::compensated, constant, 0.0);
    auto const compensated_bound =
        poly::error_bound(poly::compensated, constant, 0.0);
    ut::expect(static_cast<double>(conversion_error(source, compensated_got)) <=
               compensated_bound);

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

    auto const constant = poly::polynomial_t<scalar_wrapper, 0>{p[1]};
    auto const constant_got =
        poly::evaluate(poly::compensated, constant, x);
    auto const constant_bound =
        poly::error_bound(poly::compensated, constant, x);
    ut::expect(std::isfinite(constant_bound));
    ut::expect(std::abs(constant_got - p[1].value) <= constant_bound);
  };

  ut::test("default_error_bound_uses_configured_selection") = [] {
    constexpr auto p = poly::literal<
        1.0, -2.0, 3.0, -4.0, 5.0, -6.0, 7.0, -8.0, 9.0, -10.0, 11.0,
        -12.0, 13.0, -14.0, 15.0, -16.0, 17.0, -18.0, 19.0, -20.0,
        21.0>();

    auto const implicit = poly::error_bound(p, 1.0);
    auto const selected = poly::error_bound(poly::automatic, p, 1.0);
    using selected_algorithm =
        poly::selected_algorithm_t<decltype(p), double>;
    auto const direct = poly::error_bound(selected_algorithm{}, p, 1.0);

    ut::expect(implicit == selected);
    ut::expect(selected == direct);
  };

  ut::test("taylor_error_bound_uses_selected_strategy") = [] {
    constexpr auto p = poly::literal<0.125, -1.75, 3.5, -0.0625,
                                     8.0, -11.0, 0.5>();
    auto const x = poly::dual<double>{0.75, 0.625};
    auto const got = poly::evaluate(poly::automatic, p, x);
    auto const oracle =
        poly::evaluate(poly::horner, p, poly::dual<long double>{0.75L, 0.625L});
    auto const bounds = poly::dual<double>{1.0, 1.0};
    auto const selected = poly::error_bound(poly::automatic, p, bounds);
    using selected_algorithm =
        poly::selected_algorithm_t<decltype(p), poly::dual<double>>;
    auto const direct = poly::error_bound(selected_algorithm{}, p, bounds);

    ut::expect(selected == direct);
    ut::expect(selected > 0.0);
    ut::expect(std::isfinite(selected));
    ut::expect(std::abs(static_cast<long double>(got[0]) - oracle[0]) <=
               selected);
    ut::expect(std::abs(static_cast<long double>(got[1]) - oracle[1]) <=
               selected);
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
    auto const oracle = dd_horner(p, x);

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
    check(poly::compensated);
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
    auto const oracle = dd_horner(p, x);

    auto const motzkin_bound = poly::error_bound(poly::motzkin, p, 1.0);
    auto const preprocessed_bound = poly::error_bound(poly::motzkin, pre, 1.0);
    auto const automatic_bound = poly::error_bound(poly::automatic, p, 1.0);

    ut::expect(std::isfinite(motzkin_bound));
    ut::expect(std::isfinite(preprocessed_bound));
    ut::expect(std::isfinite(automatic_bound));
    ut::expect(motzkin_bound >= preprocessed_bound);
    ut::expect(std::abs(poly::evaluate(poly::motzkin, p, x) - oracle) <=
               motzkin_bound);
    ut::expect(std::abs(poly::evaluate(poly::automatic, p, x) - oracle) <=
               automatic_bound);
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
    constexpr auto eve_source =
        poly::literal<2.0, 3.0, 4.0, -7.0, -70.0, -29.0>();
    constexpr auto eve_preprocessed =
        poly::preprocess_knuth_eve(eve_source, std::array{5.0, -7.0});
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
    check(poly::knuth_eve, eve_preprocessed, eve_source, true);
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
    auto const automatic_bound =
        poly::error_bound(poly::automatic, surface, 1.0, 1.0);

    ut::expect(explicit_bound > 0.0);
    ut::expect(std::abs(static_cast<long double>(got) - oracle) <=
               explicit_bound);
    ut::expect(std::abs(static_cast<long double>(surface(x, y)) - oracle) <=
               automatic_bound);
  };

  ut::test("degree-zero multivariate bound projects to its coefficient") = [] {
    constexpr auto coefficient = poly::literal<1.0, -2.0, 3.0>();
    constexpr auto constant_outer = poly::polynomial_t{coefficient};
    constexpr auto inner_radius = 0.75;
    auto const coefficient_bound =
        poly::error_bound(poly::automatic, coefficient, inner_radius);

    ut::expect(poly::error_bound(
                   poly::multivariate_horner, constant_outer,
                   std::numeric_limits<double>::infinity(), inner_radius) ==
               coefficient_bound);
    ut::expect(poly::error_bound(
                   poly::multivariate_horner, constant_outer,
                   std::numeric_limits<double>::quiet_NaN(), inner_radius) ==
               coefficient_bound);
  };

  ut::test("multivariate bounds preserve the coefficient profile") = [] {
    using inner = poly::polynomial_t<double, 14>;
    constexpr auto coefficient = inner{
        -66.0, 45.0, 95.0, -84.0, -35.0, -70.0, 26.0,  94.0,
        15.0,  20.0, 66.0, -3.0,  -47.0, -76.0, 24.0};
    constexpr auto outer = poly::polynomial_t<inner, 0>{coefficient};
    constexpr auto radius = 1.1;
    constexpr auto generic_inner = poly::error_bound(
        poly::tuned<polygnition::target::profile::generic>, coefficient,
        radius);
    constexpr auto zen3_inner = poly::error_bound(
        poly::tuned<polygnition::target::profile::x86_amd_zen3>, coefficient,
        radius);
    constexpr auto generic_outer = poly::error_bound(
        poly::tuned<polygnition::target::profile::generic>, outer, 1.0,
        radius);
    constexpr auto zen3_outer = poly::error_bound(
        poly::tuned<polygnition::target::profile::x86_amd_zen3>, outer, 1.0,
        radius);
    constexpr auto generic_value = poly::evaluate(
        poly::tuned<polygnition::target::profile::generic>, outer, 1.0,
        radius);
    constexpr auto zen3_value = poly::evaluate(
        poly::tuned<polygnition::target::profile::x86_amd_zen3>, outer, 1.0,
        radius);
    using generic_algorithm = poly::selected_algorithm_t_for<
        polygnition::target::profile::generic, inner, double>;
    using zen3_algorithm = poly::selected_algorithm_t_for<
        polygnition::target::profile::x86_amd_zen3, inner, double>;

    static_assert(generic_outer == generic_inner);
    static_assert(zen3_outer == zen3_inner);
    static_assert(generic_inner ==
                  poly::error_bound(generic_algorithm{}, coefficient, radius));
    static_assert(zen3_inner ==
                  poly::error_bound(zen3_algorithm{}, coefficient, radius));
    static_assert(generic_value ==
                  poly::evaluate(generic_algorithm{}, coefficient, radius));
    static_assert(zen3_value ==
                  poly::evaluate(zen3_algorithm{}, coefficient, radius));
  };

  ut::test("compensated_mixed_precision_lifts_inputs") = [] {
    constexpr auto p = poly::literal<1.0, -100000000.0, 100000000.0>();
    static_assert(std::is_same_v<decltype(poly::evaluate(poly::compensated, p,
                                                         1.0F)),
                                 double>);

    auto const got = poly::evaluate(poly::compensated, p, 1.0F);

    ut::expect(got == 1.0);
    ut::expect(got == poly::evaluate(poly::horner, p, 1.0F));
  };

  ut::test("automatic dispatch and bound share the selected algorithm") = [] {
    constexpr auto safe = poly::literal<1.0, 2.0, 3.0, 4.0, 5.0>();
    constexpr auto unsafe = poly::literal<1.0, 3.0, 2.0, -100000000.0,
                                          -20000000000000000.0>();
    auto const check_dispatch = []<typename P>(P const &p) {
      using selected_algorithm = poly::selected_algorithm_t<P, double>;
      ut::expect(poly::evaluate(poly::automatic, p, 0.25) ==
                 poly::evaluate(selected_algorithm{}, p, 0.25));
      ut::expect(poly::error_bound(poly::automatic, p, 1.0) ==
                 poly::error_bound(selected_algorithm{}, p, 1.0));
    };
    check_dispatch(safe);
    check_dispatch(unsafe);
    expect_ulp(poly::automatic, safe, 0.25, 4);
    expect_ulp(poly::automatic, unsafe, 0.25, 4);
  };

  ut::test("documented_strategy_ulp_envelopes") = [] {
    constexpr auto randomish = poly::literal<0.125, -1.75, 3.5, -0.0625,
                                             8.0, -11.0, 0.5>();
    constexpr auto wilkinson5 = poly::literal<1.0, -15.0, 85.0, -225.0,
                                              274.0, -120.0>();
    constexpr auto clustered = poly::literal<1.0, -4.00000000000001,
                                             6.00000000000003,
                                             -4.00000000000003,
                                             1.00000000000001>();

    for (auto const x : std::array{-0.875, -0.125, 0.125, 0.875}) {
      expect_ulp(poly::horner, randomish, x, 4);
      expect_ulp(poly::dorn<2>, randomish, x, 8);
      expect_ulp(poly::estrin, randomish, x, 8);
      expect_ulp(poly::compensated, randomish, x, 2);
    }
    for (auto const x : std::array{0.875, 1.125, 1.5, 2.25}) {
      expect_ulp(poly::horner, wilkinson5, x, 64);
      expect_ulp(poly::dorn<2>, wilkinson5, x, 128);
      expect_ulp(poly::estrin, wilkinson5, x, 128);
      expect_ulp(poly::compensated, wilkinson5, x, 16);
    }
    // Around clustered roots the correctly rounded value is close enough to zero
    // that ULP counts mostly measure exponent-bin changes.  Keep those cases in
    // the corpus, but assert absolute forward-error envelopes instead.
    for (auto const x : std::array{0.999, 1.0, 1.001}) {
      expect_abs(poly::horner, clustered, x, 2.0e-16);
      expect_abs(poly::motzkin, clustered, x, 5.0e-16);
      expect_abs(poly::automatic, clustered, x, 5.0e-16);
      expect_abs(poly::compensated, clustered, x, 5.0e-20);
    }
  };
}
