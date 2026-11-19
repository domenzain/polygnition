#include <boost/ut.hpp>
#include <array>
#include <cmath>
#include <complex>
#include <polygnition/knuth_eve.hpp>
#include <polygnition/poly.hpp>
#include <type_traits>

namespace poly = polygnition::polynomial;
namespace ut = boost::ut;

namespace {
constexpr auto p = poly::literal<2.0, -3.0, 0.5, 7.0>();
static_assert(p(2.0) == 12.0);

constexpr auto same_value = poly::evaluate(poly::horner, p, 2.0);
static_assert(same_value == p(2.0));

struct normalized_xy {
  double x;
  double y;
};

struct distorted_xy {
  double x;
  double y;
};

[[nodiscard]] constexpr auto distort(normalized_xy const p) -> distorted_xy {
  constexpr auto radial_scale = poly::literal<0.001621, -0.009271, 0.026731,
                                              -0.041442, 1.0>();
  auto const q = (p.x * p.x) + (p.y * p.y);
  auto const s = radial_scale(q);
  return {.x = p.x * s, .y = p.y * s};
}

struct response_t {
  std::complex<double> h;
  double magnitude_db;
};

[[nodiscard]] auto response_at(double const radians_per_sample) -> response_t {
  constexpr auto b = poly::literal<0.206572083826147, 0.413144167652294,
                                   0.206572083826147>();
  constexpr auto a = poly::literal<0.195815712655833, -0.369527377351241,
                                   1.0>();

  auto const u = std::complex<double>{std::cos(radians_per_sample),
                                      -std::sin(radians_per_sample)};
  auto const h = b(u) / a(u);
  return {.h = h, .magnitude_db = 20.0 * std::log10(std::abs(h))};
}
} // namespace

int main() {
  ut::test("readme_lens_model") = [] {
    constexpr auto xy = distort({0.25, -0.5});
    ut::expect(std::isfinite(xy.x));
    ut::expect(std::isfinite(xy.y));

  };

  ut::test("readme_filter_response") = [] {
    auto const response = response_at(0.25);
    ut::expect(std::isfinite(response.h.real()));
    ut::expect(std::isfinite(response.h.imag()));
    ut::expect(std::isfinite(response.magnitude_db));
  };

  ut::test("readme_error_bound_examples") = [] {
    constexpr auto residual = poly::literal<1.0, -3.0, 3.0, -1.0>();
    auto const horner_residual_error =
        poly::error_bound(poly::horner, residual, 1.01);
    auto const compensated_residual_error =
        poly::error_bound(poly::compensated, residual, 1.01);

    constexpr auto tone_curve = poly::literal<0.0125, -0.08, 0.21, -0.19,
                                              0.92, 0.04>();
    auto const estrin_tone_error =
        poly::error_bound(poly::estrin, tone_curve, 1.0);
    auto const dorn_tone_error =
        poly::error_bound(poly::dorn<2>, tone_curve, 1.0);

    constexpr auto radial_scale = poly::literal<0.001621, -0.009271, 0.026731,
                                                -0.041442, 1.0>();
    auto const selected_scale_error =
        poly::error_bound(poly::automatic, radial_scale, 1.0);
    auto const motzkin_scale_error =
        poly::error_bound(poly::motzkin, radial_scale, 1.0);

    constexpr auto b = poly::literal<0.206572083826147, 0.413144167652294,
                                     0.206572083826147>();
    auto const numerator_error = poly::error_bound(poly::knuth, b, 1.0);

    using line_t = poly::polynomial_t<double, 1>;
    constexpr auto saddle =
        poly::polynomial_t<line_t, 1>{line_t{0.25, -0.5},
                                      line_t{1.5, 2.0}};
    auto const saddle_error =
        poly::error_bound(poly::multivariate_horner, saddle, 1.0, 1.0);

    ut::expect(horner_residual_error > 0.0);
    ut::expect(compensated_residual_error > 0.0);
    ut::expect(estrin_tone_error > 0.0);
    ut::expect(dorn_tone_error > 0.0);
    ut::expect(selected_scale_error > 0.0);
    ut::expect(motzkin_scale_error > 0.0);
    ut::expect(numerator_error > 0.0);
    ut::expect(saddle_error > 0.0);
  };

  ut::test("readme_knuth_eve") = [] {
    constexpr auto p =
        poly::literal<2.0, 3.0, 4.0, -7.0, -70.0, -29.0>();
    constexpr auto odd = poly::knuth_eve_odd_part(p);
    static_assert(odd == poly::literal<2.0, 4.0, -70.0>());

    constexpr auto pre = poly::preprocess_knuth_eve(p, std::array{5.0, -7.0});
    static_assert(pre(0.25) == poly::evaluate(poly::horner, p, 0.25));

    constexpr auto eve_error = poly::error_bound(poly::knuth_eve, pre, 1.0);
    static_assert(eve_error > 0.0);
  };

}
