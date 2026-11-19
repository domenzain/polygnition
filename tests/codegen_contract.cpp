#include <polygnition/poly.hpp>

namespace poly = polygnition::polynomial;
extern "C" [[gnu::noinline, gnu::used]] double
polygnition_codegen_automatic_degree12(double x) {
  constexpr auto p = poly::polynomial_t{1., 2., 3., 4., 5., 6., 7., 8., 9., 10., 11., 12., 13.};
  return p(x);
}

int main() {
  return polygnition_codegen_automatic_degree12(1.0) == 91.0 ? 0 : 1;
}
