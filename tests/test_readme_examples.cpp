#include <boost/ut.hpp>
#include <array>
#include <cmath>
#include <complex>
#include <polygnition/arithmetic.hpp>
#include <polygnition/knuth_eve.hpp>
#include <polygnition/poly.hpp>
#include <polygnition/prepared.hpp>
#include <polygnition/taylor.hpp>
#include <span>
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

[[nodiscard]] constexpr auto make_radial_model(double const k1, double const k2,
                                               double const k3,
                                               double const k4) {
  return poly::prepare(poly::motzkin,
                       poly::polynomial_t{k4, k3, k2, k1, 1.0});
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

    auto const model = make_radial_model(-0.041442, 0.026731, -0.009271,
                                         0.001621);
    auto const q = 0.25;
    auto const expected = poly::evaluate(
        poly::horner,
        poly::polynomial_t{0.001621, -0.009271, 0.026731, -0.041442, 1.0},
        q);
    ut::expect(ut::approx(model(q), expected, 1e-12));
  };

  ut::test("readme_filter_response") = [] {
    auto const response = response_at(0.25);
    ut::expect(std::isfinite(response.h.real()));
    ut::expect(std::isfinite(response.h.imag()));
    ut::expect(std::isfinite(response.magnitude_db));
  };

  ut::test("readme_api_sketch") = [] {
    constexpr auto static_p = poly::literal<1.0, -2.0, 3.0>();
    auto const runtime_p = poly::polynomial_t{1.0, -2.0, 3.0};

    auto const automatic_value = static_p(0.25);
    auto const zen3_value = poly::evaluate(
        poly::tuned<polygnition::target::profile::x86_amd_zen3>, static_p,
        0.25);
    auto const horner_value = poly::evaluate(poly::horner, static_p, 0.25);
    auto const dorn_value = poly::evaluate(poly::dorn<4>, static_p, 0.25);
    auto const estrin_value = poly::evaluate(poly::estrin, static_p, 0.25);
    auto const compensated_value =
        poly::evaluate(poly::compensated, static_p, 0.25);

    static_assert(static_p.coeff<2>() == 1.0);
    auto const c1 = static_p.coeff(1);
    auto const forward_error_bound = poly::error_bound(static_p, 1.0);
    auto const selected_error_bound =
        poly::error_bound(poly::automatic, static_p, 1.0);

    auto const sum = static_p + runtime_p;
    auto const product = static_p * runtime_p;
    auto const derivative = poly::differentiate(static_p);

    auto xs = std::array{0.0, 0.25, 0.5, 0.75};
    auto ys = std::array<double, xs.size()>{};
    auto zs = std::array<double, xs.size()>{};
    auto const produced = poly::evaluate(
        poly::automatic, static_p, std::span<double const>{xs},
        std::span<double>{ys});
    auto const descriptor_produced = poly::evaluate(
        poly::automatic, static_p, poly::batch_input(xs),
        poly::batch_output(zs));

    auto const dividend = poly::polynomial_t{1.0, 0.0, -1.0};
    auto const divisor = poly::polynomial_t{1.0, -1.0};
    auto const [quotient, rem] = poly::divide(dividend, divisor);

    constexpr auto expansion =
        poly::series_expansion<1>(poly::literal<1, 2, 3>(), 2.0);
    static_assert(std::is_same_v<decltype(expansion),
                                 poly::taylor_series<double, 1> const>);
    static_assert(expansion.derivative<0>() == 11.0);
    static_assert(expansion.derivative<1>() == 6.0);

    ut::expect(ut::approx(automatic_value, horner_value, 1e-12));
    ut::expect(ut::approx(zen3_value, horner_value, 1e-12));
    ut::expect(ut::approx(dorn_value, horner_value, 1e-12));
    ut::expect(ut::approx(estrin_value, horner_value, 1e-12));
    ut::expect(ut::approx(compensated_value, horner_value, 1e-12));
    ut::expect(c1 == -2.0);
    ut::expect(forward_error_bound > 0.0);
    ut::expect(selected_error_bound > 0.0);
    ut::expect(produced.size() == xs.size());
    ut::expect(descriptor_produced.size() == xs.size());
    ut::expect(ys[2] == static_p(xs[2]));
    ut::expect(zs[2] == static_p(xs[2]));
    ut::expect(quotient == poly::polynomial_t{1.0, 1.0});
    ut::expect(rem == poly::polynomial_t{0.0});
    ut::expect(poly::degree(sum) == 2);
    ut::expect(poly::degree(product) == 4);
    ut::expect(poly::degree(derivative) == 1);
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

  ut::test("readme_bound_evaluator") = [] {
    auto p = poly::polynomial_t{1.0, -2.0, 3.0};
    auto owned = poly::prepare(poly::horner, p);
    auto view = poly::prepare(poly::horner, poly::borrowed(p));

    auto const x = 0.25;
    auto xs = std::array{0.0, 0.25, 0.5};
    auto out = std::array<double, xs.size()>{};

    auto const y = owned(x);
    auto const produced = owned(poly::batch_input(xs), poly::batch_output(out));

    ut::expect(produced.size() == xs.size());
    ut::expect(ut::approx(y, view(x), 1e-12));
    ut::expect(ut::approx(out[1], view(xs[1]), 1e-12));
  };

  ut::test("readme_split_complex_soa") = [] {
    constexpr auto b = poly::literal<0.206572083826147, 0.413144167652294,
                                     0.206572083826147>();
    auto wr = std::array<double, 1024>{};
    auto wi = std::array<double, 1024>{};
    auto hr = std::array<double, 1024>{};
    auto hi = std::array<double, 1024>{};

    auto const produced = poly::evaluate(
        poly::knuth, b, poly::split_complex_input(wr, wi),
        poly::split_complex_output(hr, hi));

    ut::expect(produced.real.size() == wr.size());
    ut::expect(produced.imag.size() == wi.size());
    auto const expected =
        poly::evaluate(poly::knuth, b, std::complex<double>{wr[0], wi[0]});
    ut::expect(ut::approx(hr[0], expected.real(), 1e-12));
    ut::expect(ut::approx(hi[0], expected.imag(), 1e-12));
  };
}
