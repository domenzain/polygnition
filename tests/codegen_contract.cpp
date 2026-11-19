#include "codegen_bridge.hpp"
#include <cmath>
#include <utility>

namespace poly = polygnition::polynomial;
using polygnition_codegen::make_literal;

static_assert(sizeof(static_degree20_t) == 1);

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

int main() {
  double const xs[6]{-1.25, -0.5, 0.0, 0.25, 0.875, 1.5};
  for (auto const x : xs) {
    auto const automatic_degree12 = polygnition_codegen_automatic_degree12(x);
    auto const horner_degree20 = polygnition_codegen_horner_degree20(x);
    auto const static_bridge_degree20 =
        polygnition_codegen_static_bridge_degree20(x);
    if (std::abs(automatic_degree12 -
                 poly::evaluate(poly::horner, make_literal<12>(), x)) >
        1e-8) {
      return 2;
    }
    if (std::abs(static_bridge_degree20 - horner_degree20) > 1e-7) {
      return 9;
    }
  }
  return 0;
}
