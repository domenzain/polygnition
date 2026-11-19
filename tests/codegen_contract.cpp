#include "codegen_bridge.hpp"
#include <algorithm>
#include <cmath>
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
