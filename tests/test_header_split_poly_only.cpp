#include <array>
#include <polygnition/poly.hpp>

namespace poly = polygnition::polynomial;

extern "C" double polygnition_poly_only_knuth_eve_eval(double x) {
  constexpr auto p = poly::literal<2.0, 3.0, 4.0, -7.0, -70.0, -29.0>();
  constexpr auto pre = poly::preprocess_knuth_eve(p, std::array{5.0, -7.0});
  return poly::evaluate(poly::automatic, pre, x);
}
