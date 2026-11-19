#include "codegen_bridge.hpp"
#include <algorithm>
#include <cmath>
#include <complex>
#include <polygnition/arithmetic.hpp>
#include <utility>

namespace poly = polygnition::polynomial;
using polygnition_codegen::make_literal;

static_assert(sizeof(static_degree20_t) == 1);

// Substitution must disappear just like hand-written literal coefficients.
extern "C" __attribute__((noinline)) double
polygnition_codegen_composed_chebyshev(double x) {
  constexpr auto composed =
      poly::literal<4, 0, -3, 0>()(poly::literal<2, 0, -1>());
  static_assert(std::is_empty_v<decltype(composed)>);
  return poly::evaluate(poly::horner, composed, x);
}

extern "C" __attribute__((noinline)) double
polygnition_codegen_literal_chebyshev(double x) {
  return poly::evaluate(poly::horner, poly::literal<32, 0, -48, 0, 18, 0, -1>(),
                        x);
}

[[nodiscard]] auto close_relative(double a, double b, double tolerance)
    -> bool {
  auto const scale = std::max(1.0, std::max(std::abs(a), std::abs(b)));
  return std::abs(a - b) <= tolerance * scale;
}

extern "C" [[gnu::noinline, gnu::used]] double
polygnition_codegen_automatic_degree12(double x) {
  constexpr auto p = make_literal<12>();
  return p(x);
}

extern "C" [[gnu::noinline, gnu::used]] double
polygnition_codegen_horner_degree20(double x) {
  constexpr auto p = make_literal<20>();
  return poly::evaluate(poly::horner, p, x);
}

extern "C" [[gnu::noinline, gnu::used]] void
polygnition_codegen_complex_coeff_real_horner(double x, double *out) {
  constexpr auto p = poly::polynomial_t<std::complex<double>, 6>{
      std::complex<double>{1.0, -0.25}, std::complex<double>{-2.0, 0.5},
      std::complex<double>{3.0, -0.75}, std::complex<double>{-4.0, 1.0},
      std::complex<double>{5.0, -1.25}, std::complex<double>{-6.0, 1.5},
      std::complex<double>{7.0, -1.75}};
  auto const y = poly::evaluate(poly::horner, p, x);
  out[0] = y.real();
  out[1] = y.imag();
}

extern "C" [[gnu::noinline, gnu::used]] void
polygnition_codegen_complex_fma(double accum_real, double accum_imag,
                                double raw_real, double raw_imag,
                                double coeff_real, double coeff_imag,
                                double *out) {
  auto const y = polygnition::fma(
      std::complex<double>{accum_real, accum_imag},
      std::complex<double>{raw_real, raw_imag},
      std::complex<double>{coeff_real, coeff_imag});
  out[0] = y.real();
  out[1] = y.imag();
}

extern "C" [[gnu::noinline, gnu::used]] double
polygnition_codegen_static_bridge_degree20(double x) {
  return polygnition_codegen_static_bridge_target(make_literal<20>(), x);
}

extern "C" [[gnu::noinline, gnu::used]] double
polygnition_codegen_dorn2_degree20(double x) {
  constexpr auto p = make_literal<20>();
  return poly::evaluate(poly::dorn<2>, p, x);
}

extern "C" [[gnu::noinline, gnu::used]] double
polygnition_codegen_dorn6_degree48(double x) {
  constexpr auto p = make_literal<48>();
  return poly::evaluate(poly::dorn<6>, p, x);
}

extern "C" [[gnu::noinline, gnu::used]] double
polygnition_codegen_estrin_degree20(double x) {
  constexpr auto p = make_literal<20>();
  return poly::evaluate(poly::estrin, p, x);
}

int main() {
  double const xs[6]{-1.25, -0.5, 0.0, 0.25, 0.875, 1.5};
  double complex_coeff_out[2]{};
  polygnition_codegen_complex_coeff_real_horner(0.875, complex_coeff_out);
  auto const complex_coeff_expected = poly::evaluate(
      poly::horner,
      poly::polynomial_t<std::complex<double>, 6>{
          std::complex<double>{1.0, -0.25}, std::complex<double>{-2.0, 0.5},
          std::complex<double>{3.0, -0.75}, std::complex<double>{-4.0, 1.0},
          std::complex<double>{5.0, -1.25}, std::complex<double>{-6.0, 1.5},
          std::complex<double>{7.0, -1.75}},
      0.875);
  if (!close_relative(complex_coeff_out[0], complex_coeff_expected.real(),
                      1e-12) ||
      !close_relative(complex_coeff_out[1], complex_coeff_expected.imag(),
                      1e-12)) {
    return 14;
  }
  for (auto const x : xs) {
    if (polygnition_codegen_composed_chebyshev(x) !=
        polygnition_codegen_literal_chebyshev(x))
      return 20;
    auto const automatic_degree12 = polygnition_codegen_automatic_degree12(x);
    auto const horner_degree20 = polygnition_codegen_horner_degree20(x);
    auto const static_bridge_degree20 =
        polygnition_codegen_static_bridge_degree20(x);
    auto const horner_degree48 = poly::evaluate(poly::horner, make_literal<48>(), x);
    if (std::abs(automatic_degree12 -
                 poly::evaluate(poly::horner, make_literal<12>(), x)) >
        1e-8) {
      return 2;
    }
    if (std::abs(static_bridge_degree20 - horner_degree20) > 1e-7) {
      return 9;
    }
    if (!close_relative(polygnition_codegen_dorn2_degree20(x), horner_degree20,
                        1e-12)) {
      return 5;
    }
    if (!close_relative(polygnition_codegen_dorn6_degree48(x), horner_degree48,
                        1e-12)) {
      return 6;
    }
    if (!close_relative(polygnition_codegen_estrin_degree20(x), horner_degree20,
                        1e-12)) {
      return 7;
    }
  }
  return 0;
}
