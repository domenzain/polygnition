#include <array>
#include <boost/ut.hpp>
#include <cmath>
#include <complex>
#include <polygnition/prepared.hpp>
#include <polygnition/taylor.hpp>
#include <span>

namespace poly = polygnition::polynomial;
namespace ut = boost::ut;
using complex_t = std::complex<double>;

namespace {
struct indexed_simd {
  using value_type = double;
  std::array<double, 2> value{};

  constexpr indexed_simd() = default;
  constexpr indexed_simd(double scalar) : value{scalar, scalar} {}
  constexpr indexed_simd(double first, double second)
      : value{first, second} {}

  [[nodiscard]] static constexpr auto size() -> std::size_t { return 2; }

  [[nodiscard]] constexpr auto operator[](std::size_t i) const -> double {
    return value[i];
  }

  friend constexpr auto operator+(indexed_simd a, indexed_simd b)
      -> indexed_simd {
    return {a[0] + b[0], a[1] + b[1]};
  }
  friend constexpr auto operator-(indexed_simd a, indexed_simd b)
      -> indexed_simd {
    return {a[0] - b[0], a[1] - b[1]};
  }
  friend constexpr auto operator-(indexed_simd a) -> indexed_simd {
    return {-a[0], -a[1]};
  }
  friend constexpr auto operator*(indexed_simd a, indexed_simd b)
      -> indexed_simd {
    return {a[0] * b[0], a[1] * b[1]};
  }
};

struct opaque_simd {
  using value_type = double;
  double value{};

  constexpr opaque_simd() = default;
  constexpr opaque_simd(double scalar) : value{scalar} {}

  [[nodiscard]] static constexpr auto size() -> std::size_t { return 2; }

  friend constexpr auto operator+(opaque_simd a, opaque_simd b)
      -> opaque_simd {
    return {a.value + b.value};
  }
  friend constexpr auto operator-(opaque_simd a, opaque_simd b)
      -> opaque_simd {
    return {a.value - b.value};
  }
  friend constexpr auto operator-(opaque_simd a) -> opaque_simd {
    return {-a.value};
  }
  friend constexpr auto operator*(opaque_simd a, opaque_simd b)
      -> opaque_simd {
    return {a.value * b.value};
  }
};

static_assert(polygnition::simd_like<indexed_simd>);
static_assert(polygnition::simd_like<opaque_simd>);

constexpr auto linear = poly::polynomial_t{1e-200, 2e-200};
constexpr auto linear_value = poly::evaluate(
    poly::knuth, linear, polygnition::split_complex<double>{1e308, -1e308});
static_assert(linear_value.real == 1e108 && linear_value.imag == -1e108);
constexpr auto quadratic = poly::polynomial_t{1e-308, -2e-154, 3e-308};
constexpr auto large = polygnition::split_complex<double>{1e154, 1e154};
constexpr auto quadratic_value = poly::evaluate(poly::knuth, quadratic, large);
static_assert(quadratic_value.real < -1.99 && quadratic_value.real > -2.01);
constexpr auto unit =
    poly::prepare(poly::knuth_unit_circle, poly::literal<1., 2., 3., 4.>());
static_assert(unit(polygnition::split_complex<double>{0., 1.}).real == 2.);
static_assert(!poly::evaluatable<poly::algorithm::knuth_unit_circle_t,
                                 decltype(quadratic), poly::dual<complex_t>>);

template <int Degree> auto unit_values_match_reference() -> bool {
  poly::polynomial_t<double, Degree> p{};
  for (int i = 0; i <= Degree; ++i)
    p[i] = ((i * 7) % 11 - 5) / 16.0;
  for (int sample = 0; sample < 256; ++sample) {
    double const angle = sample / 256.0 * 2.0 * std::acos(-1.0);
    auto const z = complex_t{std::cos(angle), std::sin(angle)};
    auto const wide = std::complex<long double>{z.real(), z.imag()};
    auto reference = std::complex<long double>{};
    for (double c : p)
      reference = reference * wide + static_cast<long double>(c);
    auto const value = poly::evaluate(poly::knuth_unit_circle, p, z);
    // sin/cos points have a rounded norm: this includes the small input-domain
    // error as well as recurrence rounding, with a scale for cancellation.
    if (std::abs(std::complex<long double>{value} - reference) >
        1e-10L * (1.0L + std::abs(reference)))
      return false;
  }
  return true;
}
} // namespace

int main() {
  ut::test("unit_circle_matches_independent_complex_arithmetic") = [] {
    ut::expect(
        unit_values_match_reference<0>() && unit_values_match_reference<1>() &&
        unit_values_match_reference<2>() && unit_values_match_reference<7>() &&
        unit_values_match_reference<32>() &&
        unit_values_match_reference<128>());
  };

  ut::test("knuth_handles_norm_overflow_in_mixed_batches") = [] {
    auto const xs = std::array<complex_t, 7>{
        complex_t{0.25, 0.5},  complex_t{1e154, 1e154},
        complex_t{0.0, 1.0},   complex_t{-1e154, 1e154},
        complex_t{0.5, -0.25}, complex_t{1e154, -1e154},
        complex_t{1.0, 0.0}};
    auto out = std::array<complex_t, xs.size()>{};
    auto const evaluator = poly::prepare(poly::knuth, quadratic);
    (void)evaluator(poly::batch_input(xs), poly::batch_output(out));
    for (std::size_t i = 0; i < xs.size(); ++i) {
      auto const z = std::complex<long double>{xs[i].real(), xs[i].imag()};
      auto const reference = (static_cast<long double>(quadratic[0]) * z +
                              static_cast<long double>(quadratic[1])) *
                                 z +
                             static_cast<long double>(quadratic[2]);
      ut::expect(std::isfinite(out[i].real()) && std::isfinite(out[i].imag()));
      ut::expect(std::abs(std::complex<long double>{out[i]} - reference) <
                 1e-14L);
    }
    using lane = polygnition::lanes<double, 4>;
    auto const result = poly::evaluate(
        poly::knuth, quadratic,
        polygnition::split_complex<lane>{lane{1e154}, lane{1e154}});
    ut::expect(std::abs(result.real[0] + 2.0) < 1e-14);
  };

  ut::test("knuth_guards_custom_simd_lanes") = [] {
    auto const indexed = poly::evaluate(
        poly::knuth, quadratic,
        polygnition::split_complex<indexed_simd>{
            indexed_simd{1e154, 1e154}, indexed_simd{1e154, 1e154}});
    ut::expect(std::abs(indexed.real[0] + 2.0) < 1e-14);
    ut::expect(std::abs(indexed.real[1] + 2.0) < 1e-14);
    ut::expect(std::abs(indexed.imag[0]) < 1e-14);
    ut::expect(std::abs(indexed.imag[1]) < 1e-14);

    // A simd_like wrapper may intentionally hide lane access. Its norm cannot
    // be checked component-wise, so Knuth must conservatively use Horner.
    auto const opaque = poly::evaluate(
        poly::knuth, quadratic,
        polygnition::split_complex<opaque_simd>{opaque_simd{1e154},
                                                opaque_simd{1e154}});
    ut::expect(std::abs(opaque.real.value + 2.0) < 1e-14);
    ut::expect(std::abs(opaque.imag.value) < 1e-14);
  };

  ut::test("knuth_accepts_integer_lanes") = [] {
    using lane = polygnition::lanes<int, 2>;
    constexpr auto p = poly::polynomial_t{1, 2, 3};
    auto const value = poly::evaluate(
        poly::knuth, p, polygnition::split_complex<lane>{lane{1}, lane{1}});
    for (std::size_t i = 0; i < lane::size(); ++i) {
      ut::expect(value.real[i] == 5);
      ut::expect(value.imag[i] == 4);
    }
  };

  ut::test("unit_circle_prepared_aos_and_split_batches") = [] {
    auto const p = poly::polynomial_t{1.0, -2.0, 3.0, -4.0, 5.0};
    auto const prepared = poly::prepare(poly::knuth_unit_circle, p);
    auto const real = std::array{0.6, -0.8, 1.0, 0.0};
    auto const imag = std::array{0.8, 0.6, 0.0, -1.0};
    auto const xs =
        std::array<complex_t, 4>{complex_t{0.6, 0.8}, complex_t{-0.8, 0.6},
                                 complex_t{1.0, 0.0}, complex_t{0.0, -1.0}};
    auto values = std::array<complex_t, 4>{};
    (void)prepared(poly::batch_input(xs), poly::batch_output(values));
    auto out_real = std::array<double, 4>{};
    auto out_imag = std::array<double, 4>{};
    (void)prepared(poly::split_complex_input(real, imag),
                   poly::split_complex_output(out_real, out_imag));
    for (std::size_t i = 0; i < xs.size(); ++i) {
      ut::expect(std::abs(values[i] - poly::evaluate(poly::horner, p, xs[i])) <
                 1e-12);
      ut::expect(std::abs(complex_t{out_real[i], out_imag[i]} - values[i]) <
                 1e-12);
    }
    auto const bound = poly::error_bound(poly::knuth_unit_circle, p, 1.0);
    ut::expect(bound >= 0.0 && std::isfinite(bound));
  };
}
